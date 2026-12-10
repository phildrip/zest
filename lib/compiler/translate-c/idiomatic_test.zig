const std = @import("std");
const testing = std.testing;
const aro = @import("aro");
const Translator = @import("Translator.zig");

pub const TestOpts = struct {
    idiomatic: bool = true,
    export_abi: bool = false,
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
        .export_abi = opts.export_abi,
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
        \\int is_nonnull(const struct Node *p) {
        \\    return p != (void*)0;
        \\}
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
    try testing.expect(std.mem.indexOf(u8, out, "if (p) |") != null);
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

// ============================================================================
// Phase 2 TDD tests: Analysis, param/local cleanup, forward goto, for-ranges
// ============================================================================

test "phase2: idiomatic eliminates arg_x shadows and _ = &x clutter for immutable params" {
    const out = try translateSnippet(testing.allocator,
        \\int add(int a, int b) {
        \\    return a + b;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "arg_a") == null);
    try testing.expect(std.mem.indexOf(u8, out, "arg_b") == null);
    try testing.expect(std.mem.indexOf(u8, out, "_ = &") == null);
    try testing.expect(std.mem.indexOf(u8, out, "(a: c_int, b: c_int)") != null);
}

test "phase2: mutated or addr-taken params keep mutable shadow copy" {
    const out = try translateSnippet(testing.allocator,
        \\int bump(int x) {
        \\    x += 1;
        \\    return x;
        \\}
        \\int take_addr(int y) {
        \\    int *p = &y;
        \\    *p = 7;
        \\    return y;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "arg_x") != null);
    try testing.expect(std.mem.indexOf(u8, out, "var x") != null);
    try testing.expect(std.mem.indexOf(u8, out, "arg_y") != null);
    try testing.expect(std.mem.indexOf(u8, out, "var y") != null);
}

test "phase2: infers const for immutable locals and keeps var for mutated/field/elem/addr/volatile" {
    const out = try translateSnippet(testing.allocator,
        \\struct Pair { int a; int b; };
        \\int locals_test(int x) {
        \\    int imm = x + 1;
        \\    int mut = x;
        \\    mut += 2;
        \\    struct Pair p = { 1, 2 };
        \\    p.a = 3;
        \\    int arr[2] = { 1, 2 };
        \\    arr[0] = 4;
        \\    volatile int vol = x;
        \\    return imm + mut + p.a + arr[0] + vol;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "const imm: c_int") != null);
    try testing.expect(std.mem.indexOf(u8, out, "var mut: c_int") != null);
    try testing.expect(std.mem.indexOf(u8, out, "var p:") != null);
    try testing.expect(std.mem.indexOf(u8, out, "var arr:") != null);
    try testing.expect(std.mem.indexOf(u8, out, "var vol:") != null);
    try testing.expect(std.mem.indexOf(u8, out, "_ = &imm") == null);
}

test "phase2: merges split declaration and immediate assignment" {
    const out = try translateSnippet(testing.allocator,
        \\int merged(int a, int b) {
        \\    int sum;
        \\    sum = a + b;
        \\    return sum;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "= undefined") == null);
    try testing.expect(std.mem.indexOf(u8, out, "const sum: c_int = a + b") != null);
}

test "phase2: structured forward goto lowers to labeled block instead of extern demotion" {
    const out = try translateSnippet(testing.allocator,
        \\int check_and_cleanup(int a, int b) {
        \\    int rc = 0;
        \\    if (a < 0) {
        \\        rc = -1;
        \\        goto cleanup;
        \\    }
        \\    if (b < 0) {
        \\        rc = -2;
        \\        goto err_b;
        \\    }
        \\    rc = a + b;
        \\    goto cleanup;
        \\err_b:
        \\    rc -= 10;
        \\cleanup:
        \\    return rc;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // Must NOT demote to extern fn!
    try testing.expect(std.mem.indexOf(u8, out, "extern fn check_and_cleanup") == null);
    try testing.expect(std.mem.indexOf(u8, out, "fn check_and_cleanup") != null);
    try testing.expect(std.mem.indexOf(u8, out, "break :") != null);
}

test "phase2: backward goto lowers to labeled switch state machine instead of extern demotion" {
    const out = try translateSnippet(testing.allocator,
        \\int backward_loop(int n) {
        \\    int acc = 0;
        \\again:
        \\    if (n <= 0) return acc;
        \\    acc += n;
        \\    n -= 1;
        \\    goto again;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "extern fn backward_loop") == null);
    try testing.expect(std.mem.indexOf(u8, out, "fn backward_loop(") != null);
    try testing.expect(std.mem.indexOf(u8, out, ": switch (") != null);
    try testing.expect(std.mem.indexOf(u8, out, "continue :") != null);
}

test "phase2: canonical counting for loops lower to Zig for (start..end) ranges" {
    const out = try translateSnippet(testing.allocator,
        \\typedef unsigned char uint8_t;
        \\typedef unsigned int uint32_t;
        \\typedef unsigned long size_t;
        \\uint32_t crc32_loop(const uint8_t *data, size_t len) {
        \\    uint32_t crc = 0xFFFFFFFFu;
        \\    for (size_t i = 0; i < len; i++) {
        \\        crc ^= data[i];
        \\        for (int b = 0; b < 8; b++) {
        \\            uint32_t mask = -(crc & 1u);
        \\            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        \\        }
        \\    }
        \\    return ~crc;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "pub fn crc32_loop(data: []const u8) u32") != null);
    try testing.expect(std.mem.indexOf(u8, out, "for (0..data.len) |i|") != null);
    try testing.expect(std.mem.indexOf(u8, out, "for (0..8) |_|") != null);
    try testing.expect(std.mem.indexOf(u8, out, "const mask: u32") != null);
    try testing.expect(std.mem.indexOf(u8, out, "while (") == null);
}

test "phase2: unsafe counting loops stay while loops" {
    const out = try translateSnippet(testing.allocator,
        \\typedef unsigned long size_t;
        \\int signed_bound(int n) {
        \\    int s = 0;
        \\    for (int i = 0; i < n; i++) {
        \\        s += i;
        \\    }
        \\    return s;
        \\}
        \\size_t mutated_bound(size_t n) {
        \\    size_t s = 0;
        \\    for (size_t i = 0; i < n; i++) {
        \\        s += i;
        \\        if (i == 2) n = 3;
        \\    }
        \\    return s;
        \\}
        \\size_t mutated_iv(size_t n) {
        \\    size_t s = 0;
        \\    for (size_t i = 0; i < n; i++) {
        \\        s += i;
        \\        i += 1;
        \\    }
        \\    return s;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // None of these 3 loops may be converted to `for (0..`
    try testing.expect(std.mem.indexOf(u8, out, "for (") == null);
}

test "phase2: shadowed locals, array decay, pointer writes, unused params, and static locals" {
    const out = try translateSnippet(testing.allocator,
        \\struct S { int a; };
        \\void fill(int *p);
        \\int shadowed_locals(void) {
        \\    int x = 1;
        \\    {
        \\        int x = 2;
        \\        x = 3;
        \\    }
        \\    return x;
        \\}
        \\int array_decay(void) {
        \\    int a[4] = { 0 };
        \\    fill(a);
        \\    return a[0];
        \\}
        \\void set_ptr(int *p) {
        \\    *p = 5;
        \\}
        \\void set_field(struct S *s) {
        \\    s->a = 1;
        \\}
        \\int ignore_param(int a, int b) {
        \\    return a;
        \\}
        \\int static_local(void) {
        \\    static int counter = 0;
        \\    counter += 1;
        \\    return counter;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const sh_start = std.mem.indexOf(u8, out, "fn shadowed_locals") orelse return error.MissingSh;
    const arr_start = std.mem.indexOf(u8, out, "fn array_decay") orelse return error.MissingArr;
    const ptr_start = std.mem.indexOf(u8, out, "fn set_ptr") orelse return error.MissingPtr;
    const fld_start = std.mem.indexOf(u8, out, "fn set_field") orelse return error.MissingFld;
    const ign_start = std.mem.indexOf(u8, out, "fn ignore_param") orelse return error.MissingIgn;
    const st_start = std.mem.indexOf(u8, out, "fn static_local") orelse return error.MissingSt;

    // Shadowed locals: outer `x` is const, inner shadowed `x_1` is var.
    try testing.expect(std.mem.indexOf(u8, out[sh_start..arr_start], "const x: c_int = 1;") != null);
    try testing.expect(std.mem.indexOf(u8, out[sh_start..arr_start], "var x_1: c_int = 2;") != null);

    // Array decay to pointer must stay `var a` (not `const a`).
    try testing.expect(std.mem.indexOf(u8, out[arr_start..ptr_start], "var a: [4]c_int") != null);

    // Writing through pointer (`*p = 5` and `s->a = 1`) does NOT mutate `p`/`s` themselves.
    try testing.expect(std.mem.indexOf(u8, out[ptr_start..fld_start], "arg_p") == null);
    try testing.expect(std.mem.indexOf(u8, out[fld_start..ign_start], "arg_s") == null);

    // Unused immutable param emits clean `_ = b;` without `arg_b` or `_ = &b`.
    try testing.expect(std.mem.indexOf(u8, out[ign_start..st_start], "arg_a") == null);
    try testing.expect(std.mem.indexOf(u8, out[ign_start..st_start], "arg_b") == null);
    try testing.expect(std.mem.indexOf(u8, out[ign_start..st_start], "_ = b;") != null);
    try testing.expect(std.mem.indexOf(u8, out[ign_start..st_start], "_ = &") == null);

    // Static local stays wrapped in `struct { var counter ... }` and skips discard when used.
    try testing.expect(std.mem.indexOf(u8, out[st_start..], "struct") != null);
    try testing.expect(std.mem.indexOf(u8, out[st_start..], "var counter: c_int") != null);
}

test "phase2: structured forward goto works in default mode and out of nested loops/switch" {
    const c_src =
        \\typedef unsigned long size_t;
        \\int goto_nested(const int *arr, size_t n, int mode) {
        \\    int rc = 0;
        \\    for (size_t i = 0; i < n; i++) {
        \\        switch (mode) {
        \\            case 1:
        \\                if (arr[i] < 0) {
        \\                    rc = -1;
        \\                    goto cleanup;
        \\                }
        \\                break;
        \\            default:
        \\                rc += arr[i];
        \\                break;
        \\        }
        \\    }
        \\cleanup:
        \\    return rc;
        \\}
    ;

    // Works in idiomatic mode AND default mode.
    const out_idio = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out_idio);
    try testing.expect(std.mem.indexOf(u8, out_idio, "extern fn goto_nested") == null);
    try testing.expect(std.mem.indexOf(u8, out_idio, "break :cleanup;") != null);
    try testing.expect(std.mem.indexOf(u8, out_idio, "for (0..arr.len) |i|") != null);

    const out_def = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = false });
    defer testing.allocator.free(out_def);
    try testing.expect(std.mem.indexOf(u8, out_def, "extern fn goto_nested") == null);
    try testing.expect(std.mem.indexOf(u8, out_def, "break :cleanup;") != null);
}

test "phase2: goto stacked labels, trailing label, label/var name collision, and unsafe demotions" {
    const out = try translateSnippet(testing.allocator,
        \\int stacked_and_trailing(int a, int b) {
        \\    int rc = 0;
        \\    if (a < 0) { rc = -1; goto err1; }
        \\    if (b < 0) { rc = -2; goto err2; }
        \\    rc = 1;
        \\err1:
        \\err2:
        \\    if (rc == 0) goto done;
        \\    rc += 10;
        \\done: ;
        \\    return rc;
        \\}
        \\int same_name_label_var(int cleanup) {
        \\    if (cleanup < 0) goto cleanup;
        \\    cleanup += 1;
        \\cleanup:
        \\    return cleanup;
        \\}
        \\int skipped_var_used(int cond) {
        \\    if (cond) goto skip;
        \\    int x = 5;
        \\skip:
        \\    x = 1;
        \\    return x;
        \\}
        \\int crossing_spans(int a, int b) {
        \\    int rc = 0;
        \\    if (a) goto L1;
        \\    if (b) goto L2;
        \\    rc = 1;
        \\L1:
        \\    rc += 10;
        \\L2:
        \\    return rc;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const st_start = std.mem.indexOf(u8, out, "fn stacked_and_trailing") orelse return error.MissingSt;
    const sn_start = std.mem.indexOf(u8, out, "fn same_name_label_var") orelse return error.MissingSn;
    const sk_start = std.mem.indexOf(u8, out, "fn skipped_var_used") orelse return error.MissingSk;
    const cr_start = std.mem.indexOf(u8, out, "fn crossing_spans") orelse return error.MissingCr;

    // Valid stacked + trailing labels lower cleanly.
    try testing.expect(std.mem.indexOf(u8, out[st_start..sn_start], "extern fn") == null);
    try testing.expect(std.mem.indexOf(u8, out[st_start..sn_start], "break :") != null);

    // Label sharing name with variable mangles label without breaking variable.
    try testing.expect(std.mem.indexOf(u8, out[sn_start..sk_start], "extern fn") == null);
    try testing.expect(std.mem.indexOf(u8, out[sn_start..sk_start], "cleanup_1:") != null);
    try testing.expect(std.mem.indexOf(u8, out[sn_start..sk_start], "break :cleanup_1;") != null);

    // Skipped variable used after label and crossing spans are rejected by
    // structured forward-goto (`break :`) and rescued safely by labeled-switch
    // state-machine lowering (`continue :`) with hoisted locals.
    try testing.expect(std.mem.indexOf(u8, out[sk_start..cr_start], "extern fn") == null);
    try testing.expect(std.mem.indexOf(u8, out[sk_start..cr_start], "continue :") != null);
    try testing.expect(std.mem.indexOf(u8, out[cr_start..], "extern fn") == null);
    try testing.expect(std.mem.indexOf(u8, out[cr_start..], "continue :") != null);
}

test "phase2: split decl merge guards self-ref, label boundary, and mutating follow-up" {
    const out = try translateSnippet(testing.allocator,
        \\int self_ref_split(void) {
        \\    int x;
        \\    x = x + 1;
        \\    return x;
        \\}
        \\int label_boundary_split(int cond) {
        \\    int x;
        \\    if (cond) goto skip;
        \\skip:
        \\    x = 1;
        \\    return x;
        \\}
        \\int mut_after_merge(int a, int b) {
        \\    int sum;
        \\    sum = a + b;
        \\    sum += 1;
        \\    return sum;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const sr_start = std.mem.indexOf(u8, out, "fn self_ref_split") orelse return error.MissingSr;
    const lb_start = std.mem.indexOf(u8, out, "fn label_boundary_split") orelse return error.MissingLb;
    const ma_start = std.mem.indexOf(u8, out, "fn mut_after_merge") orelse return error.MissingMa;

    // Self-referential `int x; x = x + 1;` MUST NOT merge.
    try testing.expect(std.mem.indexOf(u8, out[sr_start..lb_start], "= undefined;") != null);
    // Label boundary MUST NOT merge.
    try testing.expect(std.mem.indexOf(u8, out[lb_start..ma_start], "= undefined;") != null);
    // Split decl followed by a second mutation merges into `var sum: c_int = a + b;`.
    try testing.expect(std.mem.indexOf(u8, out[ma_start..], "= undefined;") == null);
    try testing.expect(std.mem.indexOf(u8, out[ma_start..], "var sum: c_int = a + b;") != null);
}

test "phase2: for-range switch continue, step variants, IV wrap guard, and global bound guard" {
    const out = try translateSnippet(testing.allocator,
        \\typedef unsigned long size_t;
        \\size_t global_n = 10;
        \\size_t switch_continue_for(size_t len) {
        \\    size_t acc = 0;
        \\    for (size_t i = 0; i < len; i += 1) {
        \\        switch (i) {
        \\            case 1: continue;
        \\            case 3: break;
        \\            default: acc += i; break;
        \\        }
        \\        acc += 100;
        \\    }
        \\    return acc;
        \\}
        \\int const_range_nonzero(void) {
        \\    int s = 0;
        \\    for (int k = 2; 8 > k; ++k) {
        \\        s += 1;
        \\    }
        \\    return s;
        \\}
        \\int u8_wrap_loop(void) {
        \\    int s = 0;
        \\    for (unsigned char i = 0; i < 300; i++) {
        \\        s += 1;
        \\        if (s > 10) break;
        \\    }
        \\    return s;
        \\}
        \\size_t global_bound_loop(void) {
        \\    size_t s = 0;
        \\    for (size_t i = 0; i < global_n; i++) {
        \\        s += i;
        \\    }
        \\    return s;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const sw_start = std.mem.indexOf(u8, out, "fn switch_continue_for") orelse return error.MissingSw;
    const nz_start = std.mem.indexOf(u8, out, "fn const_range_nonzero") orelse return error.MissingNz;
    const u8_start = std.mem.indexOf(u8, out, "fn u8_wrap_loop") orelse return error.MissingU8;
    const gb_start = std.mem.indexOf(u8, out, "fn global_bound_loop") orelse return error.MissingGb;

    try testing.expect(std.mem.indexOf(u8, out[sw_start..nz_start], "for (0..len) |i|") != null);
    try testing.expect(std.mem.indexOf(u8, out[sw_start..nz_start], "continue;") != null);
    try testing.expect(std.mem.indexOf(u8, out[nz_start..u8_start], "for (2..8) |_|") != null);
    // uint8_t i < 300 wraps in C -> MUST stay a while loop!
    try testing.expect(std.mem.indexOf(u8, out[u8_start..gb_start], "for (") == null);
    // global_n is mutable global -> MUST stay a while loop!
    try testing.expect(std.mem.indexOf(u8, out[gb_start..], "for (") == null);
}

test "phase2 (R2-1): typeof(expr) is visible to goto, split-decl, const inference, and for-range" {
    const out = try translateSnippet(testing.allocator,
        \\int goto_typeof(int cond) {
        \\    if (cond) goto done;
        \\    int x = 1;
        \\done:
        \\    {
        \\        __typeof__(x) y = 2;
        \\        return y;
        \\    }
        \\}
        \\int split_typeof(int a) {
        \\    int x;
        \\    x = (__typeof__(x))a;
        \\    return x;
        \\}
        \\int const_typeof_mut(int a) {
        \\    int x = a;
        \\    __typeof__(x = 1) y = 2;
        \\    return x + y;
        \\}
        \\unsigned long for_typeof(unsigned long n) {
        \\    unsigned long acc = 0;
        \\    for (unsigned long i = 0; i < n; i++) {
        \\        __typeof__(i) x = i;
        \\        unsigned long *p = &x;
        \\        acc += *p;
        \\    }
        \\    return acc;
        \\}
        \\int for_typeof_unused_val(void) {
        \\    int acc = 0;
        \\    for (int i = 0; i < 4; i++) {
        \\        __typeof__(i) x = 1;
        \\        acc += x;
        \\    }
        \\    return acc;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const gt_start = std.mem.indexOf(u8, out, "fn goto_typeof") orelse return error.MissingGt;
    const st_start = std.mem.indexOf(u8, out, "fn split_typeof") orelse return error.MissingSt;
    const cm_start = std.mem.indexOf(u8, out, "fn const_typeof_mut") orelse return error.MissingCm;
    const ft_start = std.mem.indexOf(u8, out, "fn for_typeof(") orelse return error.MissingFt;
    const fu_start = std.mem.indexOf(u8, out, "fn for_typeof_unused_val") orelse return error.MissingFu;

    // goto_typeof skips over `int x` referenced in `__typeof__(x)` after `done:` ->
    // rejected by structured forward-goto (no `break :done;`) and rescued safely
    // by labeled-switch state machine (`continue :`) with hoisted `var x: c_int`.
    try testing.expect(std.mem.indexOf(u8, out[gt_start..st_start], "break :done;") == null);
    try testing.expect(std.mem.indexOf(u8, out[gt_start..st_start], "continue :") != null);
    // split_typeof references `x` in `__typeof__(x)` on RHS -> MUST NOT merge.
    try testing.expect(std.mem.indexOf(u8, out[st_start..cm_start], "= undefined;") != null);
    // const_typeof_mut mutates `x` inside `__typeof__(x = 1)` -> `x` MUST stay `var`.
    try testing.expect(std.mem.indexOf(u8, out[cm_start..ft_start], "var x: c_int = a;") != null);
    // for_typeof uses `__typeof__(i)` where `i` is `c_ulong` (not `usize`) -> MUST stay while loop.
    try testing.expect(std.mem.indexOf(u8, out[ft_start..fu_start], "for (") == null);
    // for_typeof_unused_val uses `__typeof__(i)` where `i` is `c_int` -> MUST stay while loop.
    try testing.expect(std.mem.indexOf(u8, out[fu_start..], "for (") == null);
}

test "phase2 (R2-2): for-range const bound does not emit pre-truncation literal on narrowing init" {
    const out = try translateSnippet(testing.allocator,
        \\int narrow_init_const(void) {
        \\    int s = 0;
        \\    for (unsigned char i = 256; i < 4; i++) {
        \\        s += 1;
        \\    }
        \\    return s;
        \\}
        \\int narrow_init_rt(unsigned char n) {
        \\    int s = 0;
        \\    for (unsigned char i = 256; i < n; i++) {
        \\        s += 1;
        \\    }
        \\    return s;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const nc_start = std.mem.indexOf(u8, out, "fn narrow_init_const") orelse return error.MissingNc;
    const nr_start = std.mem.indexOf(u8, out, "fn narrow_init_rt") orelse return error.MissingNr;

    try testing.expect(std.mem.indexOf(u8, out[nc_start..nr_start], "for (0..4) |_|") != null);
    try testing.expect(std.mem.indexOf(u8, out[nc_start..nr_start], "256") == null);
    try testing.expect(std.mem.indexOf(u8, out[nr_start..], "for (0..n) |_|") != null);
    try testing.expect(std.mem.indexOf(u8, out[nr_start..], "256") == null);
}

test "phase2 (R2-3): dropped do-while cond and speculative typeof/static_assert keep discards" {
    const out = try translateSnippet(testing.allocator,
        \\int do_noreturn_param(int a, int b) {
        \\    do {
        \\        return a;
        \\    } while (b);
        \\}
        \\int do_noreturn_var(int a) {
        \\    int v = 0;
        \\    do {
        \\        return a;
        \\    } while (v++);
        \\}
        \\int do_const_zero_typeof(int a, int b) {
        \\    do {
        \\        a += 1;
        \\    } while (sizeof(__typeof__(b)) - sizeof(__typeof__(b)));
        \\    return a;
        \\}
        \\int typeof_fallback_unused(int a, int b) {
        \\    __typeof__(({ int t = b; __asm__(""); t; })) y = a;
        \\    return y;
        \\}
        \\int static_assert_fallback_unused(int a, int b) {
        \\    _Static_assert(sizeof(({ (void)b; __asm__(""); 1; })) > 0, "ok");
        \\    return a;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const dp_start = std.mem.indexOf(u8, out, "fn do_noreturn_param") orelse return error.MissingDp;
    const dv_start = std.mem.indexOf(u8, out, "fn do_noreturn_var") orelse return error.MissingDv;
    const dz_start = std.mem.indexOf(u8, out, "fn do_const_zero_typeof") orelse return error.MissingDz;
    const tf_start = std.mem.indexOf(u8, out, "fn typeof_fallback_unused") orelse return error.MissingTf;
    const sa_start = std.mem.indexOf(u8, out, "fn static_assert_fallback_unused") orelse return error.MissingSa;

    // `b` is only mentioned in unreachable `while (b)` -> MUST keep `_ = b;`.
    try testing.expect(std.mem.indexOf(u8, out[dp_start..dv_start], "_ = b;") != null);
    // `v` is only mutated in unreachable `while (v++)` -> MUST keep `_ = &v;`.
    try testing.expect(std.mem.indexOf(u8, out[dv_start..dz_start], "_ = &v;") != null);
    // `b` is only mentioned in folded zero `while (...)` -> MUST keep `_ = b;`.
    try testing.expect(std.mem.indexOf(u8, out[dz_start..tf_start], "_ = b;") != null);
    // Speculative `__typeof__(({ int t = b; __asm__(""); t; }))` fails and falls back to `c_int` -> MUST keep `_ = b;`.
    try testing.expect(std.mem.indexOf(u8, out[tf_start..sa_start], "_ = b;") != null);
    // Speculative `_Static_assert` fails after touching `b` -> MUST roll back and keep `_ = b;`.
    try testing.expect(std.mem.indexOf(u8, out[sa_start..], "_ = b;") != null);
}

test "phase2 (R2-4 & R2-5): stmt_expr noreturn goto and C23 switch unused label before decl" {
    const out_stmt = try translateSnippet(testing.allocator,
        \\int stmt_expr_goto(int a) {
        \\    int x = ({
        \\        if (a) { goto cleanup; }
        \\        goto cleanup;
        \\        1;
        \\    });
        \\    return x;
        \\cleanup:
        \\    return 0;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out_stmt);

    // Must not emit unreachable `break :blk` after `break :cleanup;`.
    try testing.expect(std.mem.indexOf(u8, out_stmt, "break :cleanup;") != null);
    try testing.expect(std.mem.indexOf(u8, out_stmt, "break :blk") == null);

    const out_c23 = try translateSnippet(testing.allocator,
        \\int c23_switch_label_decl(int k) {
        \\    switch (k) {
        \\        case 1:
        \\        unused:
        \\            int x = 1;
        \\            return x;
        \\        default:
        \\        unused2:
        \\            int y = 2;
        \\            return y;
        \\    }
        \\}
    , .{ .idiomatic = true, .c_standard = "c23" });
    defer testing.allocator.free(out_c23);

    try testing.expect(std.mem.indexOf(u8, out_c23, "const x: c_int = 1;") != null);
    try testing.expect(std.mem.indexOf(u8, out_c23, "const y: c_int = 2;") != null);
}

// ============================================================================
// Phase 3 TDD tests: Native Zig pointers, slices, optional captures, indexing
// ============================================================================

test "phase3: refines (const uint8_t *data, size_t len) pair to slice []const u8 and rewrites callers" {
    const out = try translateSnippet(testing.allocator,
        \\typedef unsigned char uint8_t;
        \\typedef unsigned int uint32_t;
        \\typedef unsigned long size_t;
        \\uint32_t sum_bytes(const uint8_t *data, size_t len) {
        \\    uint32_t total = 0;
        \\    for (size_t i = 0; i < len; i++) {
        \\        total += data[i];
        \\    }
        \\    return total;
        \\}
        \\uint32_t call_sum(const uint8_t *buf, size_t n) {
        \\    return sum_bytes(buf, n);
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "pub fn sum_bytes(data: []const u8) u32") != null);
    try testing.expect(std.mem.indexOf(u8, out, "for (0..data.len) |i|") != null);
    try testing.expect(std.mem.indexOf(u8, out, "pub fn call_sum(buf: []const u8) u32") != null);
    try testing.expect(std.mem.indexOf(u8, out, "return sum_bytes(buf);") != null);
}

test "phase3: refines single-item pointer params to *T and ?*T with clean field access" {
    const out = try translateSnippet(testing.allocator,
        \\struct Point { int x; int y; };
        \\int dot(const struct Point *a, const struct Point *b) {
        \\    return a->x * b->x + a->y * b->y;
        \\}
        \\int maybe_x(const struct Point *p) {
        \\    if (p != (void*)0) {
        \\        return p->x;
        \\    }
        \\    return -1;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "pub fn dot(a: *const struct_Point, b: *const struct_Point) c_int") != null);
    try testing.expect(std.mem.indexOf(u8, out, "a.x * b.x") != null);
    try testing.expect(std.mem.indexOf(u8, out, "pub fn maybe_x(p: ?*const struct_Point) c_int") != null);
    try testing.expect(std.mem.indexOf(u8, out, "if (p) |") != null);
}

test "phase3: refines linked-list struct field to ?*Node and lowers while(cur != NULL) to while(cur) |node| : (cur = node.next)" {
    const out = try translateSnippet(testing.allocator,
        \\typedef struct Node {
        \\    int value;
        \\    struct Node *next;
        \\} Node;
        \\int sum_list(const Node *head) {
        \\    int total = 0;
        \\    const Node *cur = head;
        \\    while (cur != (void*)0) {
        \\        total += cur->value;
        \\        cur = cur->next;
        \\    }
        \\    return total;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "next: ?*") != null);
    try testing.expect(std.mem.indexOf(u8, out, "pub fn sum_list(head: ?*const Node) c_int") != null);
    try testing.expect(std.mem.indexOf(u8, out, "while (cur) |") != null);
    try testing.expect(std.mem.indexOf(u8, out, "cur = ") != null);
    try testing.expect(std.mem.indexOf(u8, out, ".*.value") == null);
}

test "phase3: refines indexed non-slice pointer to [*]T and cleans unsigned/const indexing" {
    const out = try translateSnippet(testing.allocator,
        \\typedef unsigned int uint32_t;
        \\uint32_t pick(const uint32_t *arr, uint32_t idx) {
        \\    return arr[0] + arr[idx];
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "arr: [*]const u32") != null);
    try testing.expect(std.mem.indexOf(u8, out, "@bitCast(@as(isize") == null);
}

test "phase3: keeps C-ABI signature for address-taken callback functions and nullable callers" {
    const out = try translateSnippet(testing.allocator,
        \\struct Box { int v; };
        \\int cb(const struct Box *b) {
        \\    return b->v;
        \\}
        \\int invoke(int (*f)(const struct Box *), const struct Box *b) {
        \\    return f(b);
        \\}
        \\int run_cb(const struct Box *b) {
        \\    return invoke(cb, b);
        \\}
        \\int deref_if_called_null(const struct Box *b) {
        \\    return b ? b->v : 0;
        \\}
        \\int call_with_null(void) {
        \\    return deref_if_called_null((void*)0);
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // Address-taken callback `cb` must keep C ABI (`callconv(.c)` and `[*c]`).
    const cb_pos = std.mem.indexOf(u8, out, "fn cb(") orelse return error.MissingCb;
    const inv_pos = std.mem.indexOf(u8, out, "fn invoke(") orelse return error.MissingInvoke;
    try testing.expect(std.mem.indexOf(u8, out[cb_pos..inv_pos], "callconv(.c)") != null);
    try testing.expect(std.mem.indexOf(u8, out[cb_pos..inv_pos], "[*c]") != null);
    // `deref_if_called_null` called with NULL must refine to `?*const struct_Box`.
    try testing.expect(std.mem.indexOf(u8, out, "pub fn deref_if_called_null(b: ?*const struct_Box) c_int") != null);
}

test "phase3 safety: while with continue, loop-local step, if-reassign, and if-double-null-check" {
    const out = try translateSnippet(testing.allocator,
        \\typedef struct Node { int value; struct Node *next; } Node;
        \\int sum_list_continue(const Node *head) {
        \\    int total = 0;
        \\    const Node *cur = head;
        \\    while (cur != (void*)0) {
        \\        if (cur->value < 0) {
        \\            cur = cur->next;
        \\            continue;
        \\        }
        \\        total += cur->value;
        \\        cur = cur->next;
        \\    }
        \\    return total;
        \\}
        \\const Node *step_with_arg(const Node *n, int k) {
        \\    return k > 0 ? n->next : (void*)0;
        \\}
        \\int sum_list_local_step(const Node *head) {
        \\    int total = 0;
        \\    const Node *cur = head;
        \\    while (cur != (void*)0) {
        \\        int v = cur->value;
        \\        total += v;
        \\        cur = step_with_arg(cur, v);
        \\    }
        \\    return total;
        \\}
        \\int if_reassigned(const Node *p, const Node *other) {
        \\    if (p != (void*)0) {
        \\        p = other;
        \\        return p != (void*)0 ? p->value : 0;
        \\    }
        \\    return -1;
        \\}
        \\int if_double_null(const Node *p) {
        \\    if (p != (void*)0) {
        \\        int a = p->value;
        \\        if (p != (void*)0) {
        \\            a += 1;
        \\        }
        \\        return a;
        \\    }
        \\    return 0;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const cont_pos = std.mem.indexOf(u8, out, "fn sum_list_continue") orelse return error.MissingCont;
    const step_pos = std.mem.indexOf(u8, out, "fn step_with_arg") orelse return error.MissingStep;
    const loc_pos = std.mem.indexOf(u8, out, "fn sum_list_local_step") orelse return error.MissingLoc;
    const re_pos = std.mem.indexOf(u8, out, "fn if_reassigned") orelse return error.MissingRe;
    const dbl_pos = std.mem.indexOf(u8, out, "fn if_double_null") orelse return error.MissingDbl;

    // `while (cur != NULL)` with `continue;` MUST NOT hoist `cur = cur->next;` into `: (cur = ...)`.
    try testing.expect(std.mem.indexOf(u8, out[cont_pos..step_pos], ": (cur =") == null);
    // `while (cur != NULL)` whose tail step uses a loop-body local MUST NOT hoist into `: (cur = ...)`.
    try testing.expect(std.mem.indexOf(u8, out[loc_pos..re_pos], ": (cur =") == null);
    // `if (p != NULL)` where `p` is reassigned inside `then` MUST NOT emit `if (p) |`.
    try testing.expect(std.mem.indexOf(u8, out[re_pos..dbl_pos], "if (p) |") == null);
    // `if (p != NULL)` where `p` is null-checked again inside `then` MUST NOT emit `if (p) |`.
    try testing.expect(std.mem.indexOf(u8, out[dbl_pos..], "if (p) |") == null);
}

test "phase3: stack array caller slices, mutable slices, and null-caller downgrade" {
    const out = try translateSnippet(testing.allocator,
        \\typedef unsigned char uint8_t;
        \\typedef unsigned int uint32_t;
        \\typedef unsigned long size_t;
        \\uint32_t sum_bytes(const uint8_t *data, size_t len) {
        \\    uint32_t acc = 0;
        \\    for (size_t i = 0; i < len; i++) {
        \\        acc += data[i];
        \\    }
        \\    return acc;
        \\}
        \\uint32_t call_with_array(void) {
        \\    uint8_t arr[4] = { 1, 2, 3, 4 };
        \\    return sum_bytes(arr, 4);
        \\}
        \\void fill_bytes(uint8_t *dst, size_t len, uint8_t val) {
        \\    for (size_t i = 0; i < len; i++) {
        \\        dst[i] = val;
        \\    }
        \\}
        \\uint32_t sum_nullable(const uint8_t *data, size_t len) {
        \\    uint32_t acc = 0;
        \\    for (size_t i = 0; i < len; i++) {
        \\        acc += data[i];
        \\    }
        \\    return acc;
        \\}
        \\uint32_t call_nullable(void) {
        \\    return sum_nullable((void*)0, 0);
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "pub fn sum_bytes(data: []const u8) u32") != null);
    try testing.expect(std.mem.indexOf(u8, out, "sum_bytes(arr[0..4])") != null);
    try testing.expect(std.mem.indexOf(u8, out, "pub fn fill_bytes(dst: []u8, val: u8) void") != null);
    try testing.expect(std.mem.indexOf(u8, out, "dst[i] = val;") != null);
    // `sum_nullable` called with NULL MUST NOT refine to a slice!
    try testing.expect(std.mem.indexOf(u8, out, "fn sum_nullable(data: []") == null);
}

test "phase3 safety: mixed deref+index, negative index, indexed struct field, addr-of field, and extern fn" {
    const out = try translateSnippet(testing.allocator,
        \\struct Pair { int a; int b; };
        \\struct Vec { int *items; struct Pair *owner; };
        \\void ext_take(int *p);
        \\int mixed_use(const struct Pair *p, unsigned int i) {
        \\    return p->a + p[i].b;
        \\}
        \\int neg_idx(const int *p) {
        \\    return p[-1];
        \\}
        \\int read_vec(const struct Vec *v, unsigned int i) {
        \\    return v->items[i] + v->owner->a;
        \\}
        \\int **addr_of_field(struct Vec *v) {
        \\    return &v->items;
        \\}
        \\void forward_ext(int *p) {
        \\    ext_take(p);
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // Mixed `p->a` + `p[i]` MUST keep `[*c]const struct_Pair`.
    try testing.expect(std.mem.indexOf(u8, out, "fn mixed_use(p: [*c]const struct_Pair") != null);
    // Negative index `p[-1]` MUST keep `[*c]const c_int`.
    try testing.expect(std.mem.indexOf(u8, out, "fn neg_idx(p: [*c]const c_int)") != null);
    // Indexed/addr-taken struct field `items` MUST keep `[*c]c_int`; single-item `owner` refines to `?*struct_Pair`.
    try testing.expect(std.mem.indexOf(u8, out, "items: [*c]c_int") != null);
    try testing.expect(std.mem.indexOf(u8, out, "owner: ?*struct_Pair") != null);
    // `forward_ext` passing to `extern fn` stays compatible (`[*c]c_int`).
    try testing.expect(std.mem.indexOf(u8, out, "fn forward_ext(p: [*c]c_int) void") != null);
}

test "phase3: default mode (idiomatic = false) remains 100% backwards-compatible" {
    const out = try translateSnippet(testing.allocator,
        \\typedef unsigned char uint8_t;
        \\typedef unsigned int uint32_t;
        \\typedef unsigned long size_t;
        \\struct Point { int x; int y; };
        \\uint32_t sum_bytes(const uint8_t *data, size_t len) {
        \\    uint32_t total = 0;
        \\    for (size_t i = 0; i < len; i++) total += data[i];
        \\    return total;
        \\}
        \\int dot(const struct Point *a, const struct Point *b) {
        \\    return a->x * b->x + a->y * b->y;
        \\}
    , .{ .idiomatic = false });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "pub export fn sum_bytes(arg_data: [*c]const u8, arg_len: usize) u32") != null);
    try testing.expect(std.mem.indexOf(u8, out, "pub export fn dot(arg_a: [*c]const struct_Point, arg_b: [*c]const struct_Point) c_int") != null);
    try testing.expect(std.mem.indexOf(u8, out, "[]const u8") == null);
}

test "phase3: ast.zig renders sentinel_pointer, open slice_expr, and labeled while_capture cleanly" {
    const ast = @import("ast.zig");
    var arena_inst = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_inst.deinit();
    const arena = arena_inst.allocator();

    const u8_ty = try ast.Node.Tag.type.create(arena, "u8");
    const sent_ptr = try ast.Node.Tag.sentinel_pointer.create(arena, .{
        .elem_type = u8_ty,
        .is_const = true,
        .is_volatile = false,
        .is_allowzero = false,
    });
    const sent_decl = try ast.Node.Tag.var_simple.create(arena, .{
        .name = "CStr",
        .init = sent_ptr,
    });
    const open_slice = try ast.Node.Tag.slice_expr.create(arena, .{
        .lhs = try ast.Node.Tag.identifier.create(arena, "buf"),
        .start = ast.Node.Tag.one_literal.init(),
        .end = null,
    });
    const while_lbl = try ast.Node.Tag.while_capture.create(arena, .{
        .label = "loop",
        .cond = try ast.Node.Tag.identifier.create(arena, "cur"),
        .capture = "item",
        .cont_expr = null,
        .body = ast.Node.Tag.empty_block.init(),
    });
    const stmts = try arena.dupe(ast.Node, &.{
        try ast.Node.Tag.discard.create(arena, .{ .should_skip = false, .take_addr = false, .value = open_slice }),
        while_lbl,
    });
    const body = try ast.Node.Tag.block.create(arena, .{ .label = null, .stmts = stmts });
    const func = try ast.Node.Tag.func.create(arena, .{
        .is_pub = true,
        .is_extern = false,
        .is_export = false,
        .is_inline = false,
        .is_var_args = false,
        .name = "demo",
        .linksection_string = null,
        .explicit_callconv = null,
        .params = &.{},
        .return_type = ast.Node.Tag.void_type.init(),
        .body = body,
        .alignment = null,
    });

    const nodes = [_]ast.Node{ sent_decl, func };
    var zig_ast = try ast.render(testing.allocator, &nodes);
    defer {
        testing.allocator.free(zig_ast.source);
        zig_ast.deinit(testing.allocator);
    }

    var allocating: std.Io.Writer.Allocating = .init(testing.allocator);
    defer allocating.deinit();
    try zig_ast.render(testing.allocator, &allocating.writer, .{});
    const rendered = try allocating.toOwnedSlice();
    defer testing.allocator.free(rendered);

    // Must parse with zero syntax errors.
    const z_src = try testing.allocator.dupeSentinel(u8, rendered, 0);
    defer testing.allocator.free(z_src);
    var parsed = try std.zig.Ast.parse(testing.allocator, z_src, .{ .mode = .zig });
    defer parsed.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 0), parsed.errors.len);

    try testing.expect(std.mem.indexOf(u8, rendered, "const CStr = [*:0]const u8;") != null);
    try testing.expect(std.mem.indexOf(u8, rendered, "buf[1..]") != null);
    try testing.expect(std.mem.indexOf(u8, rendered, "loop: while (cur) |item| {}") != null);
}

test "phase3 (R1-1 & R1-2): ptr-arith deref stays [*c] and void* caller downgrades non-optional param" {
    const out = try translateSnippet(testing.allocator,
        \\typedef unsigned long size_t;
        \\struct Pt { int x; };
        \\int read_at(const int *p, size_t i) {
        \\    return *(p + i);
        \\}
        \\int sum_inc(const int *p, size_t n) {
        \\    int s = 0;
        \\    for (size_t i = 0; i < n; i++) s += *p++;
        \\    return s;
        \\}
        \\int pt_offset(const struct Pt *p, size_t i) {
        \\    return (p + i)->x;
        \\}
        \\int read_val(const int *p) {
        \\    return *p;
        \\}
        \\int from_void(const void *vp) {
        \\    return read_val(vp);
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // R1-1: Dereferencing ptr arithmetic (`*(p + i)`, `*p++`, `(p + i)->x`) MUST keep `[*c]`.
    try testing.expect(std.mem.indexOf(u8, out, "fn read_at(p: [*c]const c_int") != null);
    try testing.expect(std.mem.indexOf(u8, out, "fn sum_inc(arg_p: [*c]const c_int") != null);
    try testing.expect(std.mem.indexOf(u8, out, "fn pt_offset(p: [*c]const struct_Pt") != null);
    // R1-2: `void *` (`?*const anyopaque`) passed to `read_val` MUST downgrade `p` from `*const c_int`.
    try testing.expect(std.mem.indexOf(u8, out, "fn read_val(p: *const c_int)") == null);
}

test "phase3 (R1-3 & R1-4): string literals, ptr arith, and value-used assign_expr stay compatible" {
    const out = try translateSnippet(testing.allocator,
        \\struct Entry { const char *name; int id; };
        \\struct Entry table[1] = { { "alpha", 1 } };
        \\int check_str(void) {
        \\    const char *s = "hello";
        \\    if (s != (void*)0) return s[0];
        \\    return 0;
        \\}
        \\int read_one(const int *p) { return *p; }
        \\int call_read_one(const int *arr, unsigned int i) {
        \\    return arr[i] + read_one(arr + 1);
        \\}
        \\int local_from_arith(const int *arr, unsigned int i) {
        \\    const int *cur = arr + 1;
        \\    if (cur != (void*)0) return *cur + arr[i];
        \\    return 0;
        \\}
        \\typedef struct N4 { int v; struct N4 *next; } N4;
        \\const N4 *ret_assign(const N4 *b, const N4 *c) {
        \\    const N4 *x = b;
        \\    if (c != (void*)0) return (x = c);
        \\    return (void*)0;
        \\}
        \\int deref_assign(const N4 *head) {
        \\    const N4 *cur = head;
        \\    if (cur != (void*)0) return (cur = cur->next)->v;
        \\    return 0;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // R1-3: String literal / ptr-arith targets MUST stay `[*c]` (not `?*` or `*`).
    try testing.expect(std.mem.indexOf(u8, out, "name: [*c]const u8") != null);
    try testing.expect(std.mem.indexOf(u8, out, "const s: [*c]const u8") != null);
    try testing.expect(std.mem.indexOf(u8, out, "fn read_one(p: [*c]const c_int)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "const cur: [*c]const c_int") != null);
    // R1-4: Value-used `assign_expr` MUST force `x`, `c`, `cur`, and `N4.next` to `[*c]`.
    try testing.expect(std.mem.indexOf(u8, out, "fn ret_assign(b: [*c]const N4, c: [*c]const N4)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "next: [*c]N4") != null);
}

test "phase3 (R1-5 & R1-6): non-sliceable ternary/cast addr-of and bool array index" {
    const out = try translateSnippet(testing.allocator,
        \\typedef unsigned char uint8_t;
        \\typedef unsigned long size_t;
        \\int sum_b1(const uint8_t *d, size_t n) {
        \\    int s = 0;
        \\    for (size_t i = 0; i < n; i++) s += d[i];
        \\    return s;
        \\}
        \\int sum_b2(const uint8_t *d, size_t n) {
        \\    int s = 0;
        \\    for (size_t i = 0; i < n; i++) s += d[i];
        \\    return s;
        \\}
        \\int call_ternary_addr(int c, uint8_t x, uint8_t y) {
        \\    return sum_b1(c ? &x : &y, 1);
        \\}
        \\int call_cast_addr(const uint8_t x) {
        \\    return sum_b2((const uint8_t *)&x, 1);
        \\}
        \\int bool_lut(int a, int b) {
        \\    int lut[2] = { 10, 20 };
        \\    return lut[a == b];
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // R1-5: Neither `sum_b1` nor `sum_b2` may refine to a slice.
    try testing.expect(std.mem.indexOf(u8, out, "fn sum_b1(d: []") == null);
    try testing.expect(std.mem.indexOf(u8, out, "fn sum_b2(d: []") == null);
    // R1-6: `lut[a == b]` MUST emit `@intFromBool`, NEVER `@intCast(a == b)`.
    try testing.expect(std.mem.indexOf(u8, out, "@intFromBool(a == b)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "@intCast(a == b)") == null);
}

test "phase3 (R1-7): K&R prototypes, asm-demoted callees, and block-scope extern prototypes" {
    const out = try translateSnippet(testing.allocator,
        \\typedef unsigned char uint8_t;
        \\typedef unsigned long size_t;
        \\int kr_sum();
        \\int kr_caller(const uint8_t *p, size_t n) {
        \\    return kr_sum(p, n);
        \\}
        \\int kr_sum(const uint8_t *d, size_t len) {
        \\    int s = 0;
        \\    for (size_t i = 0; i < len; i++) s += d[i];
        \\    return s;
        \\}
        \\int asm_fn(const uint8_t *d, size_t len) {
        \\    __asm__("");
        \\    return len > 0 ? d[0] : 0;
        \\}
        \\int asm_caller(const uint8_t *p, size_t n) {
        \\    return asm_fn(p, n);
        \\}
        \\int blk_ext_caller(const uint8_t *p, size_t n) {
        \\    extern int blk_ext_callee(const uint8_t *d, size_t len);
        \\    return blk_ext_callee(p, n);
        \\}
        \\int blk_ext_callee(const uint8_t *d, size_t len) {
        \\    int s = 0;
        \\    for (size_t i = 0; i < len; i++) s += d[i];
        \\    return s;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const asm_call_pos = std.mem.indexOf(u8, out, "fn asm_caller") orelse return error.MissingAsmCaller;
    const blk_call_pos = std.mem.indexOf(u8, out, "fn blk_ext_caller") orelse return error.MissingBlkCaller;
    const blk_def_pos = std.mem.indexOf(u8, out, "pub fn blk_ext_callee") orelse return error.MissingBlkDef;

    // `asm_fn` demotes to `extern fn`, so `asm_caller` MUST NOT pass a slice to it.
    try testing.expect(std.mem.indexOf(u8, out, "extern fn asm_fn") != null);
    try testing.expect(std.mem.indexOf(u8, out[asm_call_pos..blk_call_pos], "asm_fn(p, n)") != null);
    // Block-scope `extern` call MUST pass `(p, n)` matching the extern prototype, NOT a single slice.
    try testing.expect(std.mem.indexOf(u8, out[blk_call_pos..blk_def_pos], "blk_ext_callee(p, n)") != null);
}

test "phase3 (R1-8): optional capture guards noreturn while, wide-string temps, and comma null-checks" {
    const out = try translateSnippet(testing.allocator,
        \\typedef struct N8 { int v; struct N8 *next; } N8;
        \\int while_noreturn(const N8 *head) {
        \\    const N8 *cur = head;
        \\    while (cur != (void*)0) {
        \\        return cur->v;
        \\        cur = cur->next;
        \\    }
        \\    return 0;
        \\}
        \\int if_wide_str(const N8 *p) {
        \\    if (p != (void*)0)
        \\        return p->v + (int)L"pos"[0];
        \\    return 0;
        \\}
        \\int if_comma_null(const N8 *p, int *flag) {
        \\    if (p != (void*)0) {
        \\        if ((*flag = 1, p)) {
        \\            return p->v;
        \\        }
        \\    }
        \\    return 0;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const wn_pos = std.mem.indexOf(u8, out, "fn while_noreturn") orelse return error.MissingWn;
    const ws_pos = std.mem.indexOf(u8, out, "fn if_wide_str") orelse return error.MissingWs;
    const ic_pos = std.mem.indexOf(u8, out, "fn if_comma_null") orelse return error.MissingIc;

    // R1-8a: Noreturn `while` body MUST NOT emit `: (cur = ...)` (unreachable in Zig).
    try testing.expect(std.mem.indexOf(u8, out[wn_pos..ws_pos], ": (cur =") == null);
    // R1-8b: Wide string literal temporary declared in `capture_scope` MUST be preserved!
    try testing.expect(std.mem.indexOf(u8, out[ws_pos..ic_pos], "wide_string_") != null);
    // R1-8c: Comma expression `(*flag = 1, p)` null-checks `p` -> MUST NOT emit `if (p) |`.
    try testing.expect(std.mem.indexOf(u8, out[ic_pos..], "if (p) |") == null);
}

test "phase3 (R1-9 & R1-10): signed-var slice index, &data[len], and complex/atomic demoted structs" {
    const out = try translateSnippet(testing.allocator,
        \\typedef unsigned char uint8_t;
        \\typedef unsigned long size_t;
        \\int slice_signed_idx(const uint8_t *d, size_t len, int off) {
        \\    return len > 0 ? d[off] : 0;
        \\}
        \\const uint8_t *slice_end_ptr(const uint8_t *d, size_t len) {
        \\    return &d[len];
        \\}
        \\struct HasComplex { _Complex double z; };
        \\int use_complex(struct HasComplex *p, unsigned int i) {
        \\    return (p + i) != (void*)0;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // R1-9: Signed variable index and `&d[len]` MUST NOT refine to slice.
    try testing.expect(std.mem.indexOf(u8, out, "fn slice_signed_idx(d: []") == null);
    try testing.expect(std.mem.indexOf(u8, out, "fn slice_end_ptr(d: []") == null);
    // R1-10: Struct demoted to `opaque {}` (due to `_Complex`) MUST NOT refine to `[*]`.
    try testing.expect(std.mem.indexOf(u8, out, "[*]struct_HasComplex") == null);
    try testing.expect(std.mem.indexOf(u8, out, "?*struct_HasComplex") != null);
}

test "phase3 (R2-1, R2-2, R2-3): stmt-level value assign, explicit no_op casts, and comptime bool idx/len" {
    const out = try translateSnippet(testing.allocator,
        \\typedef unsigned char uint8_t;
        \\typedef unsigned long size_t;
        \\typedef struct N2 { int v; struct N2 *next; } N2;
        \\void sink_n2(const N2 *p);
        \\void stmt_call_assign(const N2 *b, const N2 *c) {
        \\    const N2 *x = b;
        \\    if (c != (void*)0) {
        \\        sink_n2(x = c);
        \\    }
        \\}
        \\void stmt_arr_assign(const N2 *head) {
        \\    const N2 *cur = head;
        \\    if (cur != (void*)0) {
        \\        (void)(cur = cur->next)[0];
        \\    }
        \\}
        \\struct Entry2 { char *name; int id; };
        \\struct Entry2 e2 = { (char *)"hello", 1 };
        \\int read_val2(const int *p) { return *p; }
        \\int from_void2(const void *vp) { return read_val2((const int *)(const int *)vp); }
        \\int sum_r2(const uint8_t *d, size_t n) {
        \\    int s = 0;
        \\    for (size_t i = 0; i < n; i++) s += d[i];
        \\    return s;
        \\}
        \\int comptime_bool_idx(void) {
        \\    int lut[2] = { 10, 20 };
        \\    uint8_t arr[2] = { 3, 4 };
        \\    return lut[1 == 1] + sum_r2(arr, 1 == 1);
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // R2-1: `sink_n2(x = c);` and `(cur = cur->next)[0]` use the assignment value -> MUST stay `[*c]`.
    try testing.expect(std.mem.indexOf(u8, out, "fn stmt_call_assign(b: [*c]const N2, c: [*c]const N2)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "fn stmt_arr_assign(head: [*c]const N2)") != null);
    // R2-2: Explicit `.no_op` casts on string literal and void* bitcast MUST be peeled.
    try testing.expect(std.mem.indexOf(u8, out, "name: [*c]u8") != null);
    try testing.expect(std.mem.indexOf(u8, out, "fn read_val2(p: *const c_int)") == null);
    // R2-3: Comptime bool comparisons in index and slice-length MUST emit `@intFromBool`.
    const cb_pos = std.mem.indexOf(u8, out, "fn comptime_bool_idx") orelse return error.MissingCb;
    try testing.expect(std.mem.indexOf(u8, out[cb_pos..], "lut[@intFromBool(") != null);
    try testing.expect(std.mem.indexOf(u8, out[cb_pos..], "@intFromBool(") != null);
}

// ============================================================================
// Phase 4 TDD tests: Struct dedup, native enums, bitfields, C stdlib lifting
// ============================================================================

test "phase4: deduplicates typedef struct Foo { ... } Foo; into a single pub const Foo" {
    const out = try translateSnippet(testing.allocator,
        \\typedef struct Node {
        \\    int value;
        \\    struct Node *next;
        \\} Node;
        \\int first_val(const Node *n) {
        \\    return n->value;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "pub const Node = extern struct") != null);
    try testing.expect(std.mem.indexOf(u8, out, "struct_Node") == null);
    try testing.expect(std.mem.indexOf(u8, out, "next: ?*Node = null") != null);
    try testing.expect(std.mem.indexOf(u8, out, "pub fn first_val(n: *const Node) c_int") != null);
}

test "phase4: promotes clean status enum to native Zig enum(c_int) and keeps bitflag enum as int" {
    const out = try translateSnippet(testing.allocator,
        \\typedef enum {
        \\    STATUS_OK = 0,
        \\    STATUS_ERR_EOF = -1,
        \\    STATUS_ERR_BAD = -2
        \\} Status;
        \\typedef enum {
        \\    FLAG_A = 1,
        \\    FLAG_B = 2
        \\} Flags;
        \\Status check_status(int x) {
        \\    if (x < 0) return STATUS_ERR_BAD;
        \\    if (x == 0) return STATUS_ERR_EOF;
        \\    return STATUS_OK;
        \\}
        \\int is_ok(Status st) {
        \\    switch (st) {
        \\        case STATUS_OK: return 1;
        \\        case STATUS_ERR_EOF: return 0;
        \\        default: return -1;
        \\    }
        \\}
        \\int combine_flags(void) {
        \\    return FLAG_A | FLAG_B;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "pub const Status = enum(c_int)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "ok = 0") != null);
    try testing.expect(std.mem.indexOf(u8, out, "err_eof = -1") != null);
    try testing.expect(std.mem.indexOf(u8, out, "return .ok;") != null);
    try testing.expect(std.mem.indexOf(u8, out, ".ok =>") != null);
    // Bitflag enum used with `|` must NOT be promoted to Zig enum.
    try testing.expect(std.mem.indexOf(u8, out, "pub const Flags = enum(") == null);
}

test "phase4: lowers layout-verified bitfield structs to packed struct instead of opaque" {
    const out = try translateSnippet(testing.allocator,
        \\typedef unsigned char uint8_t;
        \\typedef unsigned short uint16_t;
        \\typedef unsigned int uint32_t;
        \\typedef struct Reg32 {
        \\    uint32_t op : 5;
        \\    uint32_t flags : 11;
        \\    uint32_t payload : 16;
        \\} Reg32;
        \\typedef struct PacketHeader {
        \\    uint8_t version : 4;
        \\    uint8_t flags : 4;
        \\    uint16_t length;
        \\} PacketHeader;
        \\uint32_t read_reg(const Reg32 *r) {
        \\    return r->op + r->flags + r->payload;
        \\}
        \\uint32_t read_pkt(const PacketHeader *h) {
        \\    return (uint32_t)h->version + (uint32_t)h->flags + (uint32_t)h->length;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "opaque {}") == null);
    try testing.expect(std.mem.indexOf(u8, out, "pub const Reg32 = packed struct(u32)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "op: u5 = 0") != null);
    try testing.expect(std.mem.indexOf(u8, out, "pub const PacketHeader = extern struct") != null);
    try testing.expect(std.mem.indexOf(u8, out, "packed struct(u8)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "length: u16 = 0") != null);
}

test "phase4: lifts memcpy, memset, memmove, memcmp == 0, and strlen to Zig builtins / std.mem" {
    const out = try translateSnippet(testing.allocator,
        \\typedef unsigned char uint8_t;
        \\typedef unsigned long size_t;
        \\void *memcpy(void *dst, const void *src, size_t n);
        \\void *memmove(void *dst, const void *src, size_t n);
        \\void *memset(void *dst, int c, size_t n);
        \\int memcmp(const void *a, const void *b, size_t n);
        \\size_t strlen(const char *s);
        \\void buf_ops(uint8_t *dst, const uint8_t *src, size_t n) {
        \\    memcpy(dst, src, n);
        \\    memmove(dst, src, n);
        \\    memset(dst, 0, n);
        \\}
        \\int buf_eq(const uint8_t *a, const uint8_t *b, size_t n) {
        \\    return memcmp(a, b, n) == 0;
        \\}
        \\size_t str_len(const char *s) {
        \\    return strlen(s);
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "@memcpy(") != null);
    try testing.expect(std.mem.indexOf(u8, out, "@memmove(") != null);
    try testing.expect(std.mem.indexOf(u8, out, "@memset(") != null);
    try testing.expect(std.mem.indexOf(u8, out, "std.mem.eql(u8,") != null);
    try testing.expect(std.mem.indexOf(u8, out, "std.mem.len(") != null);
    try testing.expect(std.mem.indexOf(u8, out, "const std = @import(\"std\");") != null);
}

test "phase4 edge: struct/union/enum dedup collision guard, distinct alias, forward decl, and default mode unchanged" {
    const src =
        \\struct S;
        \\typedef struct S S;
        \\struct S { int x; };
        \\typedef struct Opaque Opaque;
        \\void take_opaque(Opaque *p);
        \\typedef struct Base { int y; } Alias;
        \\typedef union U { int a; float b; } U;
        \\typedef enum Color { COLOR_RED = 0, COLOR_BLUE = 1 } Color;
        \\Color pick_color(int flag) { return flag ? COLOR_RED : COLOR_BLUE; }
        \\int read_s(const S *s) { return s->x; }
        \\int read_u(const U *u) { return u->a; }
    ;

    const out = try translateSnippet(testing.allocator, src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // Forward decl + same-name typedef deduplicates cleanly into a single `pub const S`.
    try testing.expect(std.mem.indexOf(u8, out, "pub const S = extern struct") != null);
    try testing.expect(std.mem.indexOf(u8, out, "struct_S") == null);
    // Forward-only opaque typedef emits `pub const Opaque = opaque { ... };`.
    try testing.expect(std.mem.indexOf(u8, out, "pub const Opaque = opaque {") != null);
    try testing.expect(std.mem.indexOf(u8, out, "struct_Opaque") == null);
    // Distinct alias keeps `struct_Base` and emits `pub const Alias = struct_Base;`.
    try testing.expect(std.mem.indexOf(u8, out, "pub const struct_Base = extern struct") != null);
    try testing.expect(std.mem.indexOf(u8, out, "pub const Alias = struct_Base;") != null);
    // Union and named enum deduplicate cleanly.
    try testing.expect(std.mem.indexOf(u8, out, "pub const U = extern union") != null);
    try testing.expect(std.mem.indexOf(u8, out, "union_U") == null);
    try testing.expect(std.mem.indexOf(u8, out, "pub const Color = enum(c_uint)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "enum_Color") == null);

    // Default mode stays 100% unchanged (`struct_S`, `union_U`, `enum_Color`).
    const def_out = try translateSnippet(testing.allocator, src, .{ .idiomatic = false });
    defer testing.allocator.free(def_out);
    try testing.expect(std.mem.indexOf(u8, def_out, "pub const struct_S = extern struct") != null);
    try testing.expect(std.mem.indexOf(u8, def_out, "pub const union_U = extern union") != null);
    try testing.expect(std.mem.indexOf(u8, def_out, "pub const enum_Color = c_uint;") != null);

    // Macro collision guard: `#define Collide 42` prevents dedup of `typedef struct Collide { ... } Collide;`.
    const col_out = try translateSnippet(testing.allocator,
        \\typedef struct Collide { int x; } Collide;
        \\int get_c(const Collide *c) { return c->x; }
        \\#define Collide 42
    , .{ .idiomatic = true });
    defer testing.allocator.free(col_out);
    try testing.expect(std.mem.indexOf(u8, col_out, "pub const struct_Collide = extern struct") != null);
}

test "phase4 edge: native enum soundness guards (dups, arith, rel, index, array size, mixed int, macro, default init, switch else)" {
    const out = try translateSnippet(testing.allocator,
        \\typedef enum { DUP_A = 0, DUP_B = 0 } DupEnum;
        \\typedef enum { AR_A = 0, AR_B = 1 } ArithEnum;
        \\typedef enum { REL_A = 0, REL_B = 1 } RelEnum;
        \\typedef enum { IDX_A = 0, IDX_B = 1 } IdxEnum;
        \\typedef enum { CNT_A = 0, CNT_B = 1, CNT_MAX } SizeEnum;
        \\typedef enum { MIX_A = 0, MIX_B = 1 } MixEnum;
        \\typedef enum { MAC_A = 0, MAC_B = 1 } MacroEnum;
        \\#define MACRO_USE (MAC_A + 1)
        \\typedef enum { NZ_ONE = 1, NZ_TWO = 2 } NonZeroEnum;
        \\typedef enum { CLEAN_OK = 0, CLEAN_FAIL = 1 } CleanEnum;
        \\typedef struct Holder {
        \\    NonZeroEnum nz;
        \\    CleanEnum cl;
        \\} Holder;
        \\int arr_sized[CNT_MAX];
        \\int use_bad(ArithEnum a, RelEnum r, IdxEnum idx, int *p) {
        \\    int x = MIX_A;
        \\    return (a + 1) + (r < REL_B) + p[idx] + x;
        \\}
        \\int switch_no_default(CleanEnum c) {
        \\    switch (c) {
        \\        case CLEAN_OK: return 1;
        \\        case CLEAN_FAIL: return 0;
        \\    }
        \\    return -1;
        \\}
        \\int cmp_nz(NonZeroEnum a, NonZeroEnum b) {
        \\    return a == b || a == NZ_ONE;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // Every unsound enum must remain integer (NOT promoted to Zig `enum(...)`).
    try testing.expect(std.mem.indexOf(u8, out, "pub const DupEnum = enum(") == null);
    try testing.expect(std.mem.indexOf(u8, out, "pub const ArithEnum = enum(") == null);
    try testing.expect(std.mem.indexOf(u8, out, "pub const RelEnum = enum(") == null);
    try testing.expect(std.mem.indexOf(u8, out, "pub const IdxEnum = enum(") == null);
    try testing.expect(std.mem.indexOf(u8, out, "pub const SizeEnum = enum(") == null);
    try testing.expect(std.mem.indexOf(u8, out, "pub const MixEnum = enum(") == null);
    try testing.expect(std.mem.indexOf(u8, out, "pub const MacroEnum = enum(") == null);

    // Clean enums ARE promoted with proper non-exhaustive `, _` and safe default initializers.
    try testing.expect(std.mem.indexOf(u8, out, "pub const NonZeroEnum = enum(") != null);
    try testing.expect(std.mem.indexOf(u8, out, "pub const CleanEnum = enum(") != null);
    try testing.expect(std.mem.indexOf(u8, out, "nz: NonZeroEnum = @fromBackingInt(0)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "cl: CleanEnum = .ok") != null);
    try testing.expect(std.mem.indexOf(u8, out, "else => {},") != null);
    try testing.expect(std.mem.indexOf(u8, out, "a == .one") != null);
}

test "phase4 edge: bitfield read/write, signed bitfields, padding gaps, struct initializers, and union fallback" {
    const out = try translateSnippet(testing.allocator,
        \\typedef unsigned char uint8_t;
        \\typedef unsigned short uint16_t;
        \\typedef unsigned int uint32_t;
        \\typedef struct Gapped {
        \\    uint32_t a : 3;
        \\    uint32_t : 5;
        \\    uint32_t b : 8;
        \\    int s : 5;
        \\    uint32_t c : 11;
        \\} Gapped;
        \\typedef struct Mixed {
        \\    uint8_t ver : 4;
        \\    uint8_t flg : 4;
        \\    uint16_t len;
        \\} Mixed;
        \\typedef union BadUnion {
        \\    uint32_t x : 5;
        \\    uint32_t raw;
        \\} BadUnion;
        \\void write_bf(Gapped *g, Mixed *m, uint32_t v, int sv) {
        \\    g->a = 3;
        \\    g->b = v;
        \\    g->s = -3;
        \\    g->s = sv;
        \\    g->a += 1;
        \\    m->ver = (uint8_t)v;
        \\}
        \\Gapped make_gapped(uint32_t v) {
        \\    Gapped g = { 1, v, -2, 7 };
        \\    return g;
        \\}
        \\Mixed make_mixed(uint8_t v, uint16_t l) {
        \\    Mixed m = { v, 2, l };
        \\    return m;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "pub const Gapped = packed struct(u32)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "_pad0: u5 = 0") != null);
    try testing.expect(std.mem.indexOf(u8, out, "s: i5 = 0") != null);
    try testing.expect(std.mem.indexOf(u8, out, "g.a = 3;") != null);
    try testing.expect(std.mem.indexOf(u8, out, "g.b = @truncate(v);") != null);
    try testing.expect(std.mem.indexOf(u8, out, "g.s = -3;") != null);
    try testing.expect(std.mem.indexOf(u8, out, "m._bf0.ver = @truncate(") != null);
    try testing.expect(std.mem.indexOf(u8, out, "._bf0 = .{") != null);
    // Unnamed bitfields (`uint32_t : 5;`) must be skipped in positional struct initializers (C99 6.7.9p9).
    try testing.expect(std.mem.indexOf(u8, out, ".a = 1,") != null);
    try testing.expect(std.mem.indexOf(u8, out, ".b = @truncate(v),") != null);
    try testing.expect(std.mem.indexOf(u8, out, ".s = -2,") != null);
    try testing.expect(std.mem.indexOf(u8, out, ".c = 7,") != null);
    // Union with bitfield MUST fall back to `opaque {}`.
    try testing.expect(std.mem.indexOf(u8, out, "pub const BadUnion = opaque {};") != null);
}

test "phase4 edge: stdlib lifting guards (used return, non-byte ptr, memset -1, std collision, copy_and_check)" {
    const out = try translateSnippet(testing.allocator,
        \\typedef unsigned char uint8_t;
        \\typedef unsigned int uint32_t;
        \\typedef unsigned long size_t;
        \\void *memcpy(void *dst, const void *src, size_t n);
        \\void *memset(void *dst, int c, size_t n);
        \\int memcmp(const void *a, const void *b, size_t n);
        \\size_t strlen(const char *s);
        \\typedef enum {
        \\    STATUS_OK = 0,
        \\    STATUS_ERR_NULL = -1,
        \\    STATUS_ERR_BAD = -2
        \\} Status;
        \\void *used_ret_copy(uint8_t *dst, const uint8_t *src, size_t n) {
        \\    return memcpy(dst, src, n);
        \\}
        \\void int_copy(int *dst, const int *src, size_t n) {
        \\    memcpy(dst, src, n * sizeof(int));
        \\}
        \\void int_copy_raw_bytes(int *dst, const int *src, size_t byte_n) {
        \\    memcpy(dst, src, byte_n);
        \\}
        \\void fill_ff(uint8_t *dst, int c, size_t n) {
        \\    memset(dst, -1, n);
        \\    memset(dst, c, n);
        \\}
        \\int neq_and_not(const uint8_t *a, const uint8_t *b, size_t n) {
        \\    if (memcmp(a, b, n) != 0) return 0;
        \\    return !memcmp(a, b, n);
        \\}
        \\uint32_t crc32_simple(const uint8_t *data, size_t len) {
        \\    uint32_t acc = 0;
        \\    for (size_t i = 0; i < len; i++) acc += data[i];
        \\    return acc;
        \\}
        \\Status copy_and_check(uint8_t *dst, const uint8_t *src, size_t n) {
        \\    Status st = STATUS_OK;
        \\    if (!dst || !src) {
        \\        st = STATUS_ERR_NULL;
        \\        goto cleanup;
        \\    }
        \\    memcpy(dst, src, n);
        \\    if (crc32_simple(dst, n) == 0) {
        \\        st = STATUS_ERR_BAD;
        \\        goto cleanup;
        \\    }
        \\cleanup:
        \\    return st;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // Used return value and raw-byte-count non-byte `int *` must NOT lift;
    // typed `n * sizeof(int)` lifts cleanly to `@memcpy`.
    const used_pos = std.mem.indexOf(u8, out, "fn used_ret_copy") orelse return error.MissingFn;
    const int_pos = std.mem.indexOf(u8, out, "fn int_copy(") orelse return error.MissingFn;
    const raw_pos = std.mem.indexOf(u8, out, "fn int_copy_raw_bytes") orelse return error.MissingFn;
    const fill_pos = std.mem.indexOf(u8, out, "fn fill_ff") orelse return error.MissingFn;
    try testing.expect(std.mem.indexOf(u8, out[used_pos..int_pos], "return memcpy(") != null);
    try testing.expect(std.mem.indexOf(u8, out[int_pos..raw_pos], "@memcpy(") != null);
    try testing.expect(std.mem.indexOf(u8, out[raw_pos..fill_pos], "_ = memcpy(") != null);
    // `memset(dst, -1, n)` truncates cleanly to `255` and runtime `c` uses `@truncate(@as(c_uint, @bitCast(c)))`.
    try testing.expect(std.mem.indexOf(u8, out[fill_pos..], ", 255);") != null);
    try testing.expect(std.mem.indexOf(u8, out[fill_pos..], "@truncate(@as(c_uint, @bitCast(") != null);
    // `memcmp != 0` and `!memcmp(...)` lift to `!std.mem.eql(u8, ...)` and `std.mem.eql(u8, ...)`.
    try testing.expect(std.mem.indexOf(u8, out, "!std.mem.eql(u8,") != null);
    // `copy_and_check` combines `Status` enum + `cleanup:` goto block + guarded `@memcpy`.
    const cc_pos = std.mem.indexOf(u8, out, "fn copy_and_check") orelse return error.MissingFn;
    try testing.expect(std.mem.indexOf(u8, out[cc_pos..], "cleanup:") != null);
    try testing.expect(std.mem.indexOf(u8, out[cc_pos..], "@memcpy(") != null);
    try testing.expect(std.mem.indexOf(u8, out[cc_pos..], "st = .err_null;") != null);

    // C identifier named `std` (global OR local) must NOT collide with `const std = @import("std");`.
    const std_col = try translateSnippet(testing.allocator,
        \\typedef unsigned long size_t;
        \\size_t strlen(const char *s);
        \\int std = 5;
        \\size_t measure(const char *s) {
        \\    return strlen(s) + (size_t)std;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(std_col);
    try testing.expect(std.mem.indexOf(u8, std_col, "const std = @import(\"std\");") == null);
    try testing.expect(std.mem.indexOf(u8, std_col, "@import(\"std\").mem.len(") != null);

    const local_std_col = try translateSnippet(testing.allocator,
        \\typedef unsigned long size_t;
        \\size_t strlen(const char *s);
        \\size_t measure_local(const char *s) {
        \\    int std = 5;
        \\    return strlen(s) + (size_t)std;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(local_std_col);
    try testing.expect(std.mem.indexOf(u8, local_std_col, "const std = @import(\"std\");") == null);
    try testing.expect(std.mem.indexOf(u8, local_std_col, "@import(\"std\").mem.len(") != null);
}

test "phase4 (R1-1..R1-4): enum compound-assign guard, unsigned switch case, keyword variant literal, builtin_choose_expr & macro type guard" {
    // R1-1: `x += SA_B` MUST disqualify native enum promotion.
    const r1_1 = try translateSnippet(testing.allocator,
        \\typedef enum { SA_A = 0, SA_B = 1 } AddEnum;
        \\void f(AddEnum *p) {
        \\    AddEnum x = SA_A;
        \\    x += SA_B;
        \\    *p = x;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(r1_1);
    try testing.expect(std.mem.indexOf(u8, r1_1, "pub const AddEnum = enum(") == null);

    // R1-2: `switch` on unsigned native enum emits clean `.zero =>` without `@as(c_uint, .zero)`.
    const r1_2 = try translateSnippet(testing.allocator,
        \\typedef enum { U_ZERO = 0, U_ONE = 1 } UEnum;
        \\int sw_u(UEnum u) {
        \\    switch (u) {
        \\        case U_ZERO: return 1;
        \\        case U_ONE: return 2;
        \\    }
        \\    return 0;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(r1_2);
    try testing.expect(std.mem.indexOf(u8, r1_2, "pub const UEnum = enum(c_uint)") != null);
    try testing.expect(std.mem.indexOf(u8, r1_2, ".zero =>") != null);
    try testing.expect(std.mem.indexOf(u8, r1_2, "@as(c_uint, .zero)") == null);

    // R1-3: Zig keyword enum variant names must render as `.@"error"` / `.@"align"`.
    const r1_3 = try translateSnippet(testing.allocator,
        \\typedef enum { error = 0, align = 1 } KwEnum;
        \\KwEnum get_kw(int x) { return x ? error : align; }
    , .{ .idiomatic = true });
    defer testing.allocator.free(r1_3);
    try testing.expect(std.mem.indexOf(u8, r1_3, ".@\"error\"") != null);
    try testing.expect(std.mem.indexOf(u8, r1_3, ".@\"align\"") != null);

    // R1-4: `__builtin_choose_expr` on native enum and macro referencing enum type name `MacroStatus`.
    const r1_4 = try translateSnippet(testing.allocator,
        \\typedef enum { CH_A = 0, CH_B = 1 } ChooseEnum;
        \\ChooseEnum choose_it(void) { return __builtin_choose_expr(1, CH_A, CH_B); }
        \\typedef enum { MS_OK = 0, MS_BAD = 1 } MacroStatus;
        \\MacroStatus ms_id(MacroStatus s) { return s; }
        \\#define DEFAULT_MS ((MacroStatus)0)
    , .{ .idiomatic = true });
    defer testing.allocator.free(r1_4);
    try testing.expect(std.mem.indexOf(u8, r1_4, "pub const ChooseEnum = enum(") != null);
    try testing.expect(std.mem.indexOf(u8, r1_4, "return .a;") != null);
    try testing.expect(std.mem.indexOf(u8, r1_4, "pub const MacroStatus = enum(") == null);
}

test "phase4 (R1-5..R1-8): bitfield addr-of regular field, bool/signed inc/dec, synthetic name collision, typeof & comma widening" {
    const out = try translateSnippet(testing.allocator,
        \\typedef unsigned char uint8_t;
        \\typedef unsigned short uint16_t;
        \\typedef unsigned int uint32_t;
        \\typedef struct AddrBf {
        \\    uint16_t flags : 16;
        \\    uint16_t length;
        \\} AddrBf;
        \\uint16_t *get_len(AddrBf *r) { return &r->length; }
        \\typedef struct IncBf {
        \\    _Bool b : 1;
        \\    int s : 5;
        \\    uint32_t pad : 26;
        \\} IncBf;
        \\int inc_test(IncBf *r) {
        \\    r->b++;
        \\    r->b--;
        \\    r->s++;
        \\    return ++r->s;
        \\}
        \\typedef struct CollidePacked {
        \\    uint32_t _pad0 : 3;
        \\    uint32_t : 5;
        \\    uint32_t a : 24;
        \\} CollidePacked;
        \\typedef struct CollideMix {
        \\    uint8_t _bf0 : 4;
        \\    uint8_t x : 4;
        \\    uint16_t _pad0;
        \\} CollideMix;
        \\uint32_t read_collide(const CollidePacked *p, const CollideMix *m) {
        \\    return p->_pad0 + p->a + m->_bf0 + m->_pad0;
        \\}
        \\typedef struct WidenBf {
        \\    uint32_t op : 5;
        \\    uint32_t rest : 27;
        \\} WidenBf;
        \\uint32_t comma_and_typeof(const WidenBf *r) {
        \\    __typeof__(r->op) x = (1, r->op) + (1, r->op);
        \\    return x;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // R1-5: `&r->length` forces `AddrBf` to `extern struct` (not `packed struct(u32)`).
    try testing.expect(std.mem.indexOf(u8, out, "pub const AddrBf = extern struct") != null);
    try testing.expect(std.mem.indexOf(u8, out, "pub const AddrBf = packed struct") == null);

    // R1-6: `_Bool` bitfield inc/dec uses `= 1` / `^= 1`, signed `i5` uses wrapping `+%=`.
    const inc_pos = std.mem.indexOf(u8, out, "fn inc_test") orelse return error.MissingIncTest;
    const col_pos = std.mem.indexOf(u8, out, "fn read_collide") orelse return error.MissingReadCollide;
    const inc_body = out[inc_pos..col_pos];
    try testing.expect(std.mem.indexOf(u8, inc_body, "= 1;") != null);
    try testing.expect(std.mem.indexOf(u8, inc_body, "^= 1;") != null);
    try testing.expect(std.mem.indexOf(u8, inc_body, "+%= 1") != null);

    // R1-7: Synthetic `_padN` and `_bfN` must skip existing C field names.
    try testing.expect(std.mem.indexOf(u8, out, "_pad1: u5 = 0") != null);
    try testing.expect(std.mem.indexOf(u8, out, "_bf1: packed struct(u8)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "m._bf1._bf0") != null);

    // R1-8: `__typeof__(r->op)` resolves to `u32` (not `@TypeOf(r.op)`), and comma RHS widens `r.op`.
    const wt_pos = std.mem.indexOf(u8, out, "fn comma_and_typeof") orelse return error.MissingWiden;
    const wt_body = out[wt_pos..];
    try testing.expect(std.mem.indexOf(u8, wt_body, "@TypeOf(r.op)") == null);
    try testing.expect(std.mem.indexOf(u8, wt_body, "const x: u32 =") != null);
    try testing.expect(std.mem.indexOf(u8, wt_body, "@as(u32, r.op)") != null);
}

test "phase4 (R1-9..R1-13): stdlib single-eval & opt side effects, strlen &s[i], enum std collision, const-first dedup, union unnamed bitfield" {
    // R1-9: non-pure/volatile length hoisted to single evaluation; non-pure arg under opt guard hoisted before `if`.
    const r1_9 = try translateSnippet(testing.allocator,
        \\typedef unsigned char uint8_t;
        \\typedef unsigned long size_t;
        \\void *memcpy(void *dst, const void *src, size_t n);
        \\size_t next_len(void);
        \\const uint8_t *next_src(void);
        \\extern volatile size_t vlen;
        \\void copy_dyn(uint8_t *dst, const uint8_t *src) {
        \\    memcpy(dst, src, next_len());
        \\}
        \\void copy_vol(uint8_t *dst, const uint8_t *src) {
        \\    memcpy(dst, src, vlen);
        \\}
        \\void copy_opt_se(uint8_t *dst, size_t n) {
        \\    if (!dst) return;
        \\    memcpy(dst, next_src(), n);
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(r1_9);
    const dyn_pos = std.mem.indexOf(u8, r1_9, "fn copy_dyn") orelse return error.MissingDyn;
    const vol_pos = std.mem.indexOf(u8, r1_9, "fn copy_vol") orelse return error.MissingVol;
    const opt_pos = std.mem.indexOf(u8, r1_9, "fn copy_opt_se") orelse return error.MissingOpt;
    // `next_len()` must appear only ONCE in `copy_dyn`!
    const dyn_body = r1_9[dyn_pos..vol_pos];
    const first_nl = std.mem.indexOf(u8, dyn_body, "next_len()") orelse return error.MissingNextLen;
    try testing.expect(std.mem.indexOf(u8, dyn_body[first_nl + 10 ..], "next_len()") == null);
    // `vlen` must appear only ONCE in `copy_vol`!
    const vol_body = r1_9[vol_pos..opt_pos];
    const first_vl = std.mem.indexOf(u8, vol_body, "vlen") orelse return error.MissingVlen;
    try testing.expect(std.mem.indexOf(u8, vol_body[first_vl + 4 ..], "vlen") == null);
    // `next_src()` must NOT be gated inside `if (n != 0)` (must execute unconditionally before `if`)!
    const opt_body = r1_9[opt_pos..];
    const ns_pos = std.mem.indexOf(u8, opt_body, "next_src()") orelse return error.MissingNextSrc;
    if (std.mem.indexOf(u8, opt_body, "if (n != 0)")) |if_pos| {
        try testing.expect(ns_pos < if_pos);
    }

    // R1-10: `strlen(&s[i])` must coerce `&s[i]` to `[*c]const u8` (or keep `strlen`), never raw `std.mem.len(&s[i])`.
    const r1_10 = try translateSnippet(testing.allocator,
        \\typedef unsigned long size_t;
        \\size_t strlen(const char *s);
        \\size_t tail_len(const char *s, size_t i) {
        \\    return strlen(&s[i]);
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(r1_10);
    try testing.expect(std.mem.indexOf(u8, r1_10, "std.mem.len(&s[i])") == null);

    // R1-11: Enum constant named `std` declared AFTER `strlen` must prevent `const std = @import("std");`.
    const r1_11 = try translateSnippet(testing.allocator,
        \\typedef unsigned long size_t;
        \\size_t strlen(const char *s);
        \\size_t sl(const char *s) { return strlen(s); }
        \\enum Mode { std = 0 };
    , .{ .idiomatic = true });
    defer testing.allocator.free(r1_11);
    try testing.expect(std.mem.indexOf(u8, r1_11, "const std = @import(\"std\");") == null);
    try testing.expect(std.mem.indexOf(u8, r1_11, "@import(\"std\").mem.len(") != null);

    // R1-12: `extern const struct CFoo g_cfoo;` before `typedef struct CFoo CFoo; struct CFoo { int x; };` deduplicates cleanly.
    const r1_12 = try translateSnippet(testing.allocator,
        \\extern const struct CFoo g_cfoo;
        \\typedef struct CFoo CFoo;
        \\struct CFoo { int x; };
        \\int get_cfoo(const CFoo *f) { return f->x; }
    , .{ .idiomatic = true });
    defer testing.allocator.free(r1_12);
    try testing.expect(std.mem.indexOf(u8, r1_12, "pub const CFoo = extern struct") != null);
    try testing.expect(std.mem.indexOf(u8, r1_12, "struct_CFoo") == null);

    // R1-13: Union with leading unnamed bitfield `union UBf { int : 4; int x; } u = { 42 };` parses cleanly without error.
    const r1_13 = try translateSnippet(testing.allocator,
        \\typedef union UBf { int : 4; int x; } UBf;
        \\int init_ubf(void) {
        \\    UBf u = { 42 };
        \\    return u.x;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(r1_13);
    try testing.expect(std.mem.indexOf(u8, r1_13, "pub const UBf = opaque") != null);
}

test "phase4 (R2-1): hoisted decayed fixed-size array under optional guard stays pointer (not value copy)" {
    const out = try translateSnippet(testing.allocator,
        \\typedef unsigned char uint8_t;
        \\typedef unsigned long size_t;
        \\void *memcpy(void *dst, const void *src, size_t n);
        \\int memcmp(const void *a, const void *b, size_t n);
        \\typedef struct Box { uint8_t buf[16]; } Box;
        \\Box *get_box(void);
        \\void copy_into_box(const uint8_t *opt_src, size_t n) {
        \\    if (!opt_src) return;
        \\    memcpy(get_box()->buf, opt_src, n);
        \\}
        \\int cmp_box(const uint8_t *opt_src, size_t n) {
        \\    if (!opt_src) return 0;
        \\    return memcmp(get_box()->buf, opt_src, n) == 0;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // Must decay `get_box()->buf` to a mutable pointer (not `const dst = get_box().*.buf;` by value!).
    try testing.expect(std.mem.indexOf(u8, out, "const dst = get_box().*.buf;") == null);
    try testing.expect(std.mem.indexOf(u8, out, "const lhs = get_box().*.buf;") == null);
    try testing.expect(std.mem.indexOf(u8, out, "@ptrCast(@alignCast(&get_box().*.buf))") != null);
    // Hoisted/guarded `memcmp(...) == 0` returning `c_int` must wrap the bool block in `@intFromBool`.
    try testing.expect(std.mem.indexOf(u8, out, "return @intFromBool(") != null);
}

// ============================================================================
// Phase 4.5 TDD tests: Real-world C library stress-test bugfix & polish
// ============================================================================

test "phase4.5: never pairs (ptr, idx) into slice when second param indexes ptr (chacha_qr)" {
    const out = try translateSnippet(testing.allocator,
        \\typedef unsigned int uint32_t;
        \\typedef unsigned long size_t;
        \\static void qr(uint32_t *s, size_t a, size_t b, size_t c, size_t d) {
        \\    s[a] += s[b];
        \\    s[d] ^= s[a];
        \\    s[c] += s[d];
        \\    s[b] ^= s[c];
        \\}
        \\uint32_t get_at(const uint32_t *arr, size_t idx) {
        \\    return arr[idx];
        \\}
        \\void run_qr(uint32_t *state) {
        \\    qr(state, 0, 4, 8, 12);
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // Neither `qr` nor `get_at` may swallow an index param into `[]u32`!
    try testing.expect(std.mem.indexOf(u8, out, "s: []u32") == null);
    try testing.expect(std.mem.indexOf(u8, out, "s[s.len]") == null);
    try testing.expect(std.mem.indexOf(u8, out, "arr: []const u32") == null);
    try testing.expect(std.mem.indexOf(u8, out, "arr[arr.len]") == null);
    try testing.expect(std.mem.indexOf(u8, out, "fn qr(s: [*]u32, a: usize, b: usize, c: usize, d: usize)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "fn get_at(arr: [*]const u32, idx: usize)") != null);
}

test "phase4.5: idiomatic bool literals, !(p != null) -> p == null, u8 memset, and clean bitfield widening" {
    const out = try translateSnippet(testing.allocator,
        \\#define true 1
        \\#define false 0
        \\typedef unsigned char uint8_t;
        \\typedef unsigned int uint32_t;
        \\typedef unsigned long size_t;
        \\void *memset(void *dst, int c, size_t n);
        \\typedef struct Flags32 {
        \\    uint32_t kind : 4;
        \\    uint32_t prio : 4;
        \\    uint32_t rest : 24;
        \\} Flags32;
        \\_Bool check_null(const uint8_t *p) {
        \\    if (!p) return false;
        \\    return true;
        \\}
        \\void fill_byte(uint8_t *dst, uint8_t b, size_t n) {
        \\    memset(dst, b, n);
        \\}
        \\uint32_t sum_flags(const Flags32 *f) {
        \\    return f->kind + f->prio * 17u;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "@\"false\" != 0") == null);
    try testing.expect(std.mem.indexOf(u8, out, "@\"true\" != 0") == null);
    try testing.expect(std.mem.indexOf(u8, out, "return false;") != null);
    try testing.expect(std.mem.indexOf(u8, out, "return true;") != null);
    try testing.expect(std.mem.indexOf(u8, out, "!(p != null)") == null);
    try testing.expect(std.mem.indexOf(u8, out, "p == null") != null);
    try testing.expect(std.mem.indexOf(u8, out, "@memset(dst[0..n], b)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "@bitCast(@as(c_int, @bitCast(@as(c_uint, @truncate(") == null);
}

test "phase4.5 edge: signed bitfield sign-extension, int8_t memset bitcast, bsearch slice, index guards, and !(p == NULL)" {
    const src =
        \\#define true 1
        \\#define false 0
        \\typedef signed char int8_t;
        \\typedef unsigned char uint8_t;
        \\typedef int int32_t;
        \\typedef unsigned int uint32_t;
        \\typedef unsigned long size_t;
        \\void *memset(void *dst, int c, size_t n);
        \\typedef struct SignedBf {
        \\    int s : 5;
        \\    uint32_t rest : 27;
        \\} SignedBf;
        \\uint32_t read_signed_bf(const SignedBf *p) {
        \\    return (uint32_t)p->s;
        \\}
        \\uint32_t add_signed_bf(const SignedBf *p) {
        \\    return p->s + 1u;
        \\}
        \\void fill_i8(uint8_t *dst, int8_t sb, size_t n) {
        \\    memset(dst, sb, n);
        \\}
        \\size_t clib_bsearch(const int32_t *arr, size_t len, int32_t target) {
        \\    size_t lo = 0, hi = len;
        \\    while (lo < hi) {
        \\        size_t mid = lo + (hi - lo) / 2;
        \\        if (arr[mid] == target) return mid;
        \\        if (arr[mid] < target) lo = mid + 1;
        \\        else hi = mid;
        \\    }
        \\    return len;
        \\}
        \\_Bool clib_has_prefix(const uint8_t *buf, size_t buf_len, const uint8_t *pfx, size_t pfx_len) {
        \\    if (pfx_len > buf_len) return false;
        \\    for (size_t i = 0; i < pfx_len; i++) {
        \\        if (buf[i] != pfx[i]) return false;
        \\    }
        \\    return true;
        \\}
        \\uint32_t get_checked(const uint32_t *arr, size_t idx) {
        \\    if (idx < 16) return arr[idx];
        \\    return 0;
        \\}
        \\uint32_t get_next(const uint32_t *arr, size_t idx) {
        \\    return arr[idx + 1];
        \\}
        \\uint32_t get_alias_checked(const uint32_t *arr, size_t idx) {
        \\    size_t k = idx;
        \\    if (k < 16) return arr[k];
        \\    return 0;
        \\}
        \\_Bool is_non_null(const uint8_t *p) {
        \\    return !(p == (void *)0);
        \\}
    ;

    const out = try translateSnippet(testing.allocator, src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const rsb_pos = std.mem.indexOf(u8, out, "fn read_signed_bf") orelse return error.MissingRsb;
    const asb_pos = std.mem.indexOf(u8, out, "fn add_signed_bf") orelse return error.MissingAsb;
    const fi8_pos = std.mem.indexOf(u8, out, "fn fill_i8") orelse return error.MissingFi8;
    const bs_pos = std.mem.indexOf(u8, out, "fn clib_bsearch") orelse return error.MissingBs;
    const inn_pos = std.mem.indexOf(u8, out, "fn is_non_null") orelse return error.MissingInn;

    // Signed bitfield `int s : 5` -> `uint32_t` MUST keep sign extension + `@bitCast` (`-1` -> `0xFFFFFFFF`).
    try testing.expect(std.mem.indexOf(u8, out[rsb_pos..asb_pos], "@bitCast(") != null);
    try testing.expect(std.mem.indexOf(u8, out[asb_pos..fi8_pos], "@bitCast(") != null);

    // `memset` with signed `int8_t` MUST keep `@bitCast` (must NOT emit raw `sb` to `@memset`).
    try testing.expect(std.mem.indexOf(u8, out[fi8_pos..bs_pos], "@memset(dst[0..n], sb)") == null);
    try testing.expect(std.mem.indexOf(u8, out[fi8_pos..bs_pos], "@bitCast(") != null);

    // Genuine length params (`clib_bsearch` via `hi = len`, `clib_has_prefix`) still refine to slices.
    try testing.expect(std.mem.indexOf(u8, out, "fn clib_bsearch(arr: []const i32, target: i32)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "fn clib_has_prefix(buf: []const u8, pfx: []const u8) bool") != null);

    // Checked index, `arr[idx + 1]`, and unmutated local index alias MUST NOT pair into slices.
    try testing.expect(std.mem.indexOf(u8, out, "fn get_checked(arr: [*]const u32, idx: usize)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "fn get_next(arr: [*]const u32, idx: usize)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "fn get_alias_checked(arr: [*]const u32, idx: usize)") != null);

    // `!(p == NULL)` folds to `p != null`.
    try testing.expect(std.mem.indexOf(u8, out[inn_pos..], "!(p == null)") == null);
    try testing.expect(std.mem.indexOf(u8, out[inn_pos..], "p != null") != null);

    // Default mode stays 100% unchanged.
    const def_out = try translateSnippet(testing.allocator, src, .{ .idiomatic = false });
    defer testing.allocator.free(def_out);
    try testing.expect(std.mem.indexOf(u8, def_out, "@\"false\" != 0") != null);
    try testing.expect(std.mem.indexOf(u8, def_out, "p != null") == null);
    try testing.expect(std.mem.indexOf(u8, def_out, "[]const") == null);
}

test "phase4.5 (R1-1..R1-4): index exprs, assigned_single_ptr, per-fn local alias scope, and recursive/multi-hop many_ptr forwarding" {
    const out = try translateSnippet(testing.allocator,
        \\typedef unsigned int uint32_t;
        \\typedef unsigned long size_t;
        \\// R1-1: Index expressions `arr[idx + 1]` under guard and `arr[idx < 16 ? idx : 15]`
        \\uint32_t checked_next(const uint32_t *arr, size_t idx) {
        \\    if (idx < 15) return arr[idx + 1];
        \\    return 0;
        \\}
        \\uint32_t ternary_idx(const uint32_t *arr, size_t idx) {
        \\    return arr[idx < 16 ? idx : 15];
        \\}
        \\uint32_t last_elem(const uint32_t *arr, size_t len) {
        \\    if (len > 0) return arr[len - 1];
        \\    return 0;
        \\}
        \\// R1-2: Assigning `&x` to a pointer param forwarded to a `[*]u32` callee
        \\static void qr1(uint32_t *s, size_t a) {
        \\    s[a] += 1;
        \\}
        \\void assign_addr_and_qr(uint32_t *state) {
        \\    uint32_t x = 42;
        \\    state = &x;
        \\    qr1(state, 0);
        \\}
        \\// R1-3: Global variable must NOT leak length role or index poisoning across functions,
        \\// and mutated local alias (`a--; size_t b = a; arr[b]`) must NOT poison `len`.
        \\static size_t g_saved;
        \\uint32_t fn_a(const uint32_t *arr, size_t idx) {
        \\    g_saved = idx;
        \\    return arr[0];
        \\}
        \\int fn_b(void) {
        \\    return g_saved < 10;
        \\}
        \\static size_t g_len;
        \\uint32_t poison_a(const uint32_t *arr, size_t len) {
        \\    g_len = len;
        \\    return len > 0 ? arr[0] : 0;
        \\}
        \\uint32_t poison_b(const uint32_t *arr) {
        \\    return arr[g_len];
        \\}
        \\uint32_t mutated_alias_ok(const uint32_t *arr, size_t len) {
        \\    if (len == 0) return 0;
        \\    size_t a = len;
        \\    a--;
        \\    size_t b = a;
        \\    return arr[b];
        \\}
        \\// R1-4: Self-recursive and forward-declared multi-hop pure forwarders to `[*]u32`
        \\void rec_qr(uint32_t *state, int depth) {
        \\    if (depth > 0) rec_qr(state, depth - 1);
        \\    qr1(state, 0);
        \\}
        \\void fwd1(uint32_t *p);
        \\void fwd2(uint32_t *p);
        \\void top_fwd(uint32_t *p) {
        \\    fwd1(p);
        \\    fwd2(p);
        \\}
        \\void fwd1(uint32_t *p) { qr1(p, 0); }
        \\void fwd2(uint32_t *p) { qr1(p, 1); }
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // R1-1: Neither `checked_next` nor `ternary_idx` may pair into a slice; `last_elem` (`arr[len - 1]`) still does.
    try testing.expect(std.mem.indexOf(u8, out, "fn checked_next(arr: [*]const u32, idx: usize)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "fn ternary_idx(arr: [*]const u32, idx: usize)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "fn last_elem(arr: []const u32)") != null);

    // R1-2: `assign_addr_and_qr` assigns `state = &x` so `state` MUST stay `[*c]u32` (never `[*]u32`).
    try testing.expect(std.mem.indexOf(u8, out, "fn assign_addr_and_qr(arg_state: [*]u32)") == null);
    try testing.expect(std.mem.indexOf(u8, out, "fn assign_addr_and_qr(state: [*]u32)") == null);
    try testing.expect(std.mem.indexOf(u8, out, "fn assign_addr_and_qr(arg_state: [*c]u32)") != null);

    // R1-3: No cross-function global leak, no cross-function poisoning, and mutated alias doesn't poison `len`.
    try testing.expect(std.mem.indexOf(u8, out, "fn fn_a(arr: [*]const u32, idx: usize)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "fn poison_a(arr: []const u32)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "fn mutated_alias_ok(arr: []const u32)") != null);

    // R1-4: Self-recursive `rec_qr` and multi-hop `top_fwd` refine cleanly to `[*]u32` (not `[*c]u32`).
    try testing.expect(std.mem.indexOf(u8, out, "fn qr1(s: [*]u32, a: usize)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "fn rec_qr(state: [*]u32, depth: c_int)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "fn top_fwd(p: [*]u32)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "fn fwd1(p: [*]u32)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "fn fwd2(p: [*]u32)") != null);
}

test "phase4.5 (R2-1): split-decl local index alias (`size_t k; k = idx; if (k < 16) return arr[k]`) must not pair" {
    const out = try translateSnippet(testing.allocator,
        \\typedef unsigned int uint32_t;
        \\typedef unsigned long size_t;
        \\uint32_t split_idx_alias(const uint32_t *arr, size_t idx) {
        \\    size_t k;
        \\    k = idx;
        \\    if (k < 16) return arr[k];
        \\    return 0;
        \\}
        \\uint32_t split_len_countdown(const uint32_t *arr, size_t len) {
        \\    size_t k;
        \\    k = len;
        \\    if (k > 0) {
        \\        k--;
        \\        return arr[k];
        \\    }
        \\    return 0;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "fn split_idx_alias(arr: [*]const u32, idx: usize)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "fn split_len_countdown(arr: []const u32)") != null);
}

// ============================================================================
// Translate-C v2 TDD tests
// ============================================================================

test "v2 gap5: Aro K&R C definitions preceded by ANSI prototypes (zlib style) and 24-bit _IO_FILE guard" {
    const c_src =
        \\unsigned long adler32_z(unsigned long adler, const unsigned char *buf, unsigned long len);
        \\unsigned long adler32_z(adler, buf, len)
        \\    unsigned long adler;
        \\    const unsigned char *buf;
        \\    unsigned long len;
        \\{
        \\    unsigned long sum = adler;
        \\    for (unsigned long i = 0; i < len; i++) {
        \\        sum += buf[i];
        \\    }
        \\    return sum;
        \\}
        \\
        \\/* K&R with default argument promotions matching ANSI prototype (C99 6.7.5.3p15) */
        \\int kr_promoted(int a, double b);
        \\int kr_promoted(a, b)
        \\    char a;
        \\    float b;
        \\{
        \\    return (int)a + (int)b;
        \\}
        \\
        \\/* Glibc _IO_FILE pattern: 24-bit bitfield immediately followed by 1-byte array
        \\   at offset 3 cannot be represented in Zig `extern struct` (since @sizeOf(u24) == 4)
        \\   and MUST safely remain `opaque {}` rather than emitting a broken layout. */
        \\struct GlibcLikeFile {
        \\    int _flags2 : 24;
        \\    char _short_backupbuf[1];
        \\};
    ;

    // Must translate cleanly in BOTH idiomatic and default modes with zero Aro errors.
    const out_idio = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out_idio);
    try testing.expect(std.mem.indexOf(u8, out_idio, "fn adler32_z(") != null);
    try testing.expect(std.mem.indexOf(u8, out_idio, "extern fn adler32_z") == null);
    try testing.expect(std.mem.indexOf(u8, out_idio, "fn kr_promoted(") != null);
    try testing.expect(std.mem.indexOf(u8, out_idio, "struct_GlibcLikeFile = opaque {}") != null);

    const out_def = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = false });
    defer testing.allocator.free(out_def);
    try testing.expect(std.mem.indexOf(u8, out_def, "export fn adler32_z(") != null);
    try testing.expect(std.mem.indexOf(u8, out_def, "export fn kr_promoted(") != null);
}

test "v2 gap1: C89 outer-declared for loop induction vars lower to for-range with dead var cleanup and guards" {
    const c_src =
        \\typedef unsigned long size_t;
        \\extern size_t side_effect(void);
        \\
        \\size_t c89_single(const size_t *buf, size_t n) {
        \\    size_t i;
        \\    size_t sum = 0;
        \\    for (i = 0; i < n; i++) {
        \\        sum += buf[i];
        \\    }
        \\    return sum;
        \\}
        \\
        \\size_t c89_reused(const size_t *a, size_t n, const size_t *b, size_t m) {
        \\    size_t i;
        \\    size_t sum = 0;
        \\    for (i = 0; i < n; i++) {
        \\        sum += a[i];
        \\    }
        \\    for (i = 0; i < m; i++) {
        \\        sum += b[i];
        \\    }
        \\    return sum;
        \\}
        \\
        \\size_t c89_nested_multidecl(size_t h, size_t w) {
        \\    size_t i, j, acc = 0;
        \\    for (i = 0; i < h; i++) {
        \\        for (j = 0; j < w; j++) {
        \\            acc += i + j;
        \\        }
        \\    }
        \\    return acc;
        \\}
        \\
        \\int c89_unused_int(int x) {
        \\    int i;
        \\    for (i = 0; i < 8; i++) {
        \\        x += 1;
        \\    }
        \\    return x;
        \\}
        \\
        \\/* Guard 1: post-loop read of `i` -> MUST NOT convert or elide `var i` */
        \\size_t c89_post_read(const size_t *buf, size_t n, size_t target) {
        \\    size_t i;
        \\    for (i = 0; i < n; i++) {
        \\        if (buf[i] == target) break;
        \\    }
        \\    return i;
        \\}
        \\
        \\/* Guard 2: second loop uses step `i += 2` -> `var i` MUST be kept and no shadowing */
        \\size_t c89_mixed_step(const size_t *buf, size_t n) {
        \\    size_t i;
        \\    size_t s = 0;
        \\    for (i = 0; i < n; i++) {
        \\        s += buf[i];
        \\    }
        \\    for (i = 0; i < n; i += 2) {
        \\        s += buf[i];
        \\    }
        \\    return s;
        \\}
        \\
        \\/* Guard 3: side-effecting initializer on `i` -> MUST NOT elide `var i` */
        \\size_t c89_side_effect_init(const size_t *buf, size_t n) {
        \\    size_t i = side_effect();
        \\    size_t s = 0;
        \\    for (i = 0; i < n; i++) {
        \\        s += buf[i];
        \\    }
        \\    return s;
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const p_single = std.mem.indexOf(u8, out, "fn c89_single(") orelse return error.MissingFn;
    const p_reused = std.mem.indexOf(u8, out, "fn c89_reused(") orelse return error.MissingFn;
    const p_nested = std.mem.indexOf(u8, out, "fn c89_nested_multidecl(") orelse return error.MissingFn;
    const p_unused = std.mem.indexOf(u8, out, "fn c89_unused_int(") orelse return error.MissingFn;
    const p_post = std.mem.indexOf(u8, out, "fn c89_post_read(") orelse return error.MissingFn;
    const p_mixed = std.mem.indexOf(u8, out, "fn c89_mixed_step(") orelse return error.MissingFn;
    const p_side = std.mem.indexOf(u8, out, "fn c89_side_effect_init(") orelse return error.MissingFn;

    // Single C89 loop converts to `for (...) |i|` and elides `var i`.
    try testing.expect(std.mem.indexOf(u8, out[p_single..p_reused], "for (0..buf.len) |i|") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_single..p_reused], "var i:") == null);

    // Reused `size_t i;` converts BOTH loops and elides `var i`.
    const reused_slice = out[p_reused..p_nested];
    try testing.expect(std.mem.indexOf(u8, reused_slice, "for (0..a.len) |i|") != null);
    try testing.expect(std.mem.indexOf(u8, reused_slice, "for (0..b.len) |i|") != null);
    try testing.expect(std.mem.indexOf(u8, reused_slice, "var i:") == null);

    // Nested multi-decl elides both `i` and `j`, keeps `acc`.
    const nested_slice = out[p_nested..p_unused];
    try testing.expect(std.mem.indexOf(u8, nested_slice, "for (0..h) |i|") != null);
    try testing.expect(std.mem.indexOf(u8, nested_slice, "for (0..w) |j|") != null);
    try testing.expect(std.mem.indexOf(u8, nested_slice, "var i:") == null);
    try testing.expect(std.mem.indexOf(u8, nested_slice, "var j:") == null);
    try testing.expect(std.mem.indexOf(u8, nested_slice, "var acc: usize = 0;") != null);

    // Unused int induction var converts to `for (0..8) |_|` and elides `var i`.
    const unused_slice = out[p_unused..p_post];
    try testing.expect(std.mem.indexOf(u8, unused_slice, "for (0..8) |_|") != null);
    try testing.expect(std.mem.indexOf(u8, unused_slice, "var i:") == null);

    // Post-loop read MUST keep `var i` and stay `while`.
    const post_slice = out[p_post..p_mixed];
    try testing.expect(std.mem.indexOf(u8, post_slice, "var i: usize = undefined;") != null);
    try testing.expect(std.mem.indexOf(u8, post_slice, "for (") == null);

    // Mixed step MUST keep `var i` (no undeclared var, no shadowing `|i|`).
    const mixed_slice = out[p_mixed..p_side];
    try testing.expect(std.mem.indexOf(u8, mixed_slice, "var i: usize = undefined;") != null);
    try testing.expect(std.mem.indexOf(u8, mixed_slice, "|i|") == null);

    // Side-effecting init MUST keep `side_effect()`.
    const side_slice = out[p_side..];
    try testing.expect(std.mem.indexOf(u8, side_slice, "side_effect()") != null);

    // Default mode MUST remain unchanged (no `for (` loops).
    const out_def = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = false });
    defer testing.allocator.free(out_def);
    try testing.expect(std.mem.indexOf(u8, out_def, "for (") == null);
}

test "v2 gap2: null-checked ?[]const T / ?[]T slice pairing and (NULL, non_zero) soundness guards" {
    const c_src =
        \\typedef unsigned char uint8_t;
        \\typedef unsigned long size_t;
        \\#define NULL ((void *)0)
        \\extern void my_abort(void) __attribute__((noreturn));
        \\
        \\/* Pattern A: early-exit null check before len use -> ?[]const u8 */
        \\static int sum_early_exit(const uint8_t *data, size_t len) {
        \\    if (data == NULL) return 0;
        \\    int s = 0;
        \\    for (size_t i = 0; i < len; i++) {
        \\        s += data[i];
        \\    }
        \\    return s;
        \\}
        \\
        \\/* Pattern A2: short-circuit `data == NULL || len == 0` -> ?[]const u8 */
        \\static int sum_or_guard(const uint8_t *data, size_t len) {
        \\    if (data == NULL || len == 0) return -1;
        \\    return (int)data[0] + (int)len;
        \\}
        \\
        \\/* Pattern A3: noreturn assert-style guard -> ?[]u8 */
        \\static void fill_assert(uint8_t *data, size_t len, uint8_t val) {
        \\    ((data != NULL) ? (void)0 : my_abort());
        \\    for (size_t i = 0; i < len; i++) {
        \\        data[i] = val;
        \\    }
        \\}
        \\
        \\/* Pattern B: scoped `if (data != NULL)` -> ?[]const u8 with `if (data) |val|` */
        \\static int sum_scoped(const uint8_t *data, size_t len) {
        \\    int s = 0;
        \\    if (data != NULL) {
        \\        for (size_t i = 0; i < len; i++) {
        \\            s += data[i];
        \\        }
        \\    }
        \\    return s;
        \\}
        \\
        \\/* Soundness guard 1: reading `len` BEFORE null check MUST NOT pair! */
        \\static int len_before_null(const uint8_t *data, size_t len) {
        \\    if (len == 0) return -1;
        \\    if (data == NULL) return -2;
        \\    return data[0];
        \\}
        \\
        \\/* Soundness guard 2: call site passing `(NULL, 5)` MUST reject ?[]const u8! */
        \\static int called_with_null_nonzero(const uint8_t *data, size_t len) {
        \\    if (data == NULL) return 0;
        \\    return len > 0 ? data[0] : 0;
        \\}
        \\
        \\int driver(const uint8_t *p, size_t n) {
        \\    uint8_t buf[4] = { 1, 2, 3, 4 };
        \\    fill_assert(buf, 4, 7);
        \\    int a = sum_early_exit(NULL, 0) + sum_early_exit(buf, 4);
        \\    int b = sum_or_guard(p, n);
        \\    int c = sum_scoped(NULL, 0) + sum_scoped(buf, 4);
        \\    int d = len_before_null(NULL, 5);
        \\    int e = called_with_null_nonzero(NULL, 5);
        \\    return a + b + c + d + e;
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "fn sum_early_exit(data: ?[]const u8)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "fn sum_or_guard(data: ?[]const u8)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "fn fill_assert(data: ?[]u8, val: u8)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "fn sum_scoped(data: ?[]const u8)") != null);

    // Scoped `if (data != NULL)` lowers cleanly to `if (data) |val|` using `val.len` & `val[i]`.
    const p_scoped = std.mem.indexOf(u8, out, "fn sum_scoped(") orelse return error.MissingFn;
    const p_lbn = std.mem.indexOf(u8, out, "fn len_before_null(") orelse return error.MissingFn;
    try testing.expect(std.mem.indexOf(u8, out[p_scoped..p_lbn], "if (data) |val|") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_scoped..p_lbn], "val.len") != null);

    // Soundness guard 1: `len_before_null` MUST NOT pair!
    try testing.expect(std.mem.indexOf(u8, out, "fn len_before_null(data: ?[]const u8)") == null);
    try testing.expect(std.mem.indexOf(u8, out, "fn len_before_null(data: ?[*]const u8, len: usize)") != null);

    // Soundness guard 2: `called_with_null_nonzero` called with `(NULL, 5)` MUST NOT pair!
    try testing.expect(std.mem.indexOf(u8, out, "fn called_with_null_nonzero(data: ?[]const u8)") == null);
    try testing.expect(std.mem.indexOf(u8, out, "fn called_with_null_nonzero(data: ?[*]const u8, len: usize)") != null);

    // Call sites: `(NULL, 0)` emits `null`, `(buf, 4)` emits `buf[0..4]`.
    const p_driver = std.mem.indexOf(u8, out, "fn driver(") orelse return error.MissingFn;
    try testing.expect(std.mem.indexOf(u8, out[p_driver..], "sum_early_exit(null)") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_driver..], "sum_scoped(null)") != null);
}

test "v2 gap3: unstructured backward and cross-case goto lowers to labeled switch while unsafe gotos demote" {
    const c_src =
        \\/* Multi-label tre-style state machine with nested loops/switch */
        \\int tre_like_sm(int n, int mode) {
        \\    int acc = 0;
        \\    int step = 0;
        \\retry:
        \\    if (n <= 0) goto error_exit;
        \\    while (step < n) {
        \\        step += 1;
        \\        if (step == 2 && mode == 1) goto backtrack;
        \\        acc += step;
        \\    }
        \\    return acc;
        \\backtrack:
        \\    mode = 0;
        \\    acc += 100;
        \\    goto retry;
        \\error_exit:
        \\    return -1;
        \\}
        \\
        \\/* Cross-case goto inside a top-level switch */
        \\int cross_case_switch(int x) {
        \\    int res = 0;
        \\    switch (x) {
        \\        case 1:
        \\            res = 10;
        \\            goto target_two;
        \\        case 2:
        \\        target_two:
        \\            res += 20;
        \\            break;
        \\        case 3:
        \\            res = 30;
        \\            /* fallthrough to default */
        \\        default:
        \\            res += 1;
        \\            break;
        \\    }
        \\    return res;
        \\}
        \\
        \\/* Unsafe 1: goto jumping INTO a nested while loop -> MUST demote to extern fn */
        \\int jump_into_loop(int a) {
        \\    if (a > 0) goto inside_loop;
        \\    while (a < 10) {
        \\        a += 1;
        \\    inside_loop:
        \\        a += 2;
        \\    }
        \\    return a;
        \\}
        \\
        \\/* Unsafe 2: computed goto -> MUST demote to extern fn */
        \\int computed_goto_fn(int a) {
        \\    void *lbl = &&done;
        \\    if (a) goto *lbl;
        \\done:
        \\    return a;
        \\}
        \\
        \\/* Unsafe 3: VLA in backward goto function -> MUST demote to extern fn */
        \\int vla_goto_fn(int n) {
        \\    int arr[n];
        \\again:
        \\    arr[0] = n;
        \\    if (n > 1) { n -= 1; goto again; }
        \\    return arr[0];
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const p_tre = std.mem.indexOf(u8, out, "fn tre_like_sm(") orelse return error.MissingFn;
    const p_cc = std.mem.indexOf(u8, out, "fn cross_case_switch(") orelse return error.MissingFn;
    const p_jil = std.mem.indexOf(u8, out, "fn jump_into_loop(") orelse return error.MissingFn;
    const p_cg = std.mem.indexOf(u8, out, "fn computed_goto_fn(") orelse return error.MissingFn;
    const p_vla = std.mem.indexOf(u8, out, "fn vla_goto_fn(") orelse return error.MissingFn;

    // tre_like_sm and cross_case_switch lower to labeled switches (no extern demotion).
    try testing.expect(std.mem.indexOf(u8, out[p_tre -| 12 .. p_tre + 20], "extern fn") == null);
    try testing.expect(std.mem.indexOf(u8, out[p_tre..p_cc], ": switch (") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_tre..p_cc], "continue :") != null);

    try testing.expect(std.mem.indexOf(u8, out[p_cc -| 12 .. p_cc + 25], "extern fn") == null);
    try testing.expect(std.mem.indexOf(u8, out[p_cc..p_jil], ": switch (") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_cc..p_jil], "continue :") != null);

    // Unsafe cases MUST safely demote to extern fn.
    try testing.expect(std.mem.indexOf(u8, out[p_jil -| 12..p_cg], "extern fn jump_into_loop") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_cg -| 12..p_vla], "extern fn computed_goto_fn") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_vla -| 12..], "extern fn vla_goto_fn") != null);

    // Also works in default mode!
    const out_def = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = false });
    defer testing.allocator.free(out_def);
    try testing.expect(std.mem.indexOf(u8, out_def, "export fn tre_like_sm(") != null);
    try testing.expect(std.mem.indexOf(u8, out_def, "export fn cross_case_switch(") != null);
}

test "v2 gap4: typed memset(p, 0, sizeof(*p)) and typed memcpy/memmove(dst, src, n * sizeof(T))" {
    const c_src =
        \\typedef unsigned long size_t;
        \\extern void *memset(void *s, int c, size_t n);
        \\extern void *memcpy(void *dst, const void *src, size_t n);
        \\extern void *memmove(void *dst, const void *src, size_t n);
        \\extern size_t get_count(void);
        \\
        \\typedef struct {
        \\    int x;
        \\    int y;
        \\} Point;
        \\
        \\void reset_point(Point *p) {
        \\    memset(p, 0, sizeof(*p));
        \\}
        \\
        \\void reset_nonzero(Point *p) {
        \\    memset(p, 1, sizeof(*p));
        \\}
        \\
        \\int zero_local_array(void) {
        \\    int arr[8];
        \\    memset(arr, 0, sizeof(arr));
        \\    return arr[0];
        \\}
        \\
        \\void copy_point(Point *dst, const Point *src) {
        \\    memcpy(dst, src, sizeof(Point));
        \\}
        \\
        \\void copy_ints(int *dst, const int *src, size_t n) {
        \\    memcpy(dst, src, n * sizeof(int));
        \\}
        \\
        \\void move_ints(int *dst, const int *src, size_t n) {
        \\    memmove(dst, src, sizeof(int) * n);
        \\}
        \\
        \\void copy_fixed_arrays(int *out) {
        \\    int src[4] = { 1, 2, 3, 4 };
        \\    int dst[4];
        \\    memcpy(dst, src, sizeof(dst));
        \\    out[0] = dst[0];
        \\}
        \\
        \\void copy_mismatched(int *dst, const float *src, size_t n) {
        \\    memcpy(dst, src, n * sizeof(int));
        \\}
        \\
        \\void copy_side_effect_n(int *dst, const int *src) {
        \\    memcpy(dst, src, get_count() * sizeof(int));
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const p_rp = std.mem.indexOf(u8, out, "fn reset_point(") orelse return error.MissingFn;
    const p_rn = std.mem.indexOf(u8, out, "fn reset_nonzero(") orelse return error.MissingFn;
    const p_zla = std.mem.indexOf(u8, out, "fn zero_local_array(") orelse return error.MissingFn;
    const p_cp = std.mem.indexOf(u8, out, "fn copy_point(") orelse return error.MissingFn;
    const p_ci = std.mem.indexOf(u8, out, "fn copy_ints(") orelse return error.MissingFn;
    const p_mi = std.mem.indexOf(u8, out, "fn move_ints(") orelse return error.MissingFn;
    const p_cfa = std.mem.indexOf(u8, out, "fn copy_fixed_arrays(") orelse return error.MissingFn;
    const p_cm = std.mem.indexOf(u8, out, "fn copy_mismatched(") orelse return error.MissingFn;
    const p_cse = std.mem.indexOf(u8, out, "fn copy_side_effect_n(") orelse return error.MissingFn;

    // reset_point: `p: *Point` + `p.* = std.mem.zeroes(Point);`
    try testing.expect(std.mem.indexOf(u8, out[p_rp..p_rn], "p: *Point") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_rp..p_rn], "p.* = std.mem.zeroes(Point);") != null);

    // reset_nonzero: MUST NOT emit std.mem.zeroes for fill != 0.
    try testing.expect(std.mem.indexOf(u8, out[p_rn..p_zla], "std.mem.zeroes") == null);
    try testing.expect(std.mem.indexOf(u8, out[p_rn..p_zla], "memset(") != null);

    // zero_local_array: `arr = std.mem.zeroes([8]c_int);`
    try testing.expect(std.mem.indexOf(u8, out[p_zla..p_cp], "arr = std.mem.zeroes([8]c_int);") != null);

    // copy_point: `dst: *Point, src: *const Point` + `dst.* = src.*;`
    try testing.expect(std.mem.indexOf(u8, out[p_cp..p_ci], "dst.* = src.*;") != null);

    // copy_ints: `@memcpy(dst[0..` (and no raw `_ = memcpy(`).
    try testing.expect(std.mem.indexOf(u8, out[p_ci..p_mi], "@memcpy(") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_ci..p_mi], "_ = memcpy(") == null);

    // move_ints: `@memmove(dst[0..` (and no raw `_ = memmove(`).
    try testing.expect(std.mem.indexOf(u8, out[p_mi..p_cfa], "@memmove(") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_mi..p_cfa], "_ = memmove(") == null);

    // copy_fixed_arrays: `@memcpy(dst[0..4], src[0..4]);`
    try testing.expect(std.mem.indexOf(u8, out[p_cfa..p_cm], "@memcpy(dst[0..4], src[0..4]);") != null);

    // copy_mismatched: int* vs float* MUST stay raw `memcpy(`.
    try testing.expect(std.mem.indexOf(u8, out[p_cm..p_cse], "@memcpy") == null);
    try testing.expect(std.mem.indexOf(u8, out[p_cm..p_cse], "memcpy(") != null);

    // copy_side_effect_n: hoists `get_count()` once before `@memcpy`.
    const cse_slice = out[p_cse..];
    try testing.expect(std.mem.indexOf(u8, cse_slice, "@memcpy(") != null);
    const first_gc = std.mem.indexOf(u8, cse_slice, "get_count()") orelse return error.MissingGc;
    try testing.expect(std.mem.indexOf(u8, cse_slice[first_gc + 11 ..], "get_count()") == null);

    // Default mode MUST stay raw `memset`/`memcpy`/`memmove`.
    const out_def = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = false });
    defer testing.allocator.free(out_def);
    try testing.expect(std.mem.indexOf(u8, out_def, "@memcpy") == null);
    try testing.expect(std.mem.indexOf(u8, out_def, "@memmove") == null);
    try testing.expect(std.mem.indexOf(u8, out_def, "std.mem.zeroes") == null);
}

test "v2 comments: preserves top-level, field, enum, and body comments with doc-comment conversion and safety guards" {
    const c_src =
        \\/**
        \\ * Represents a 2D point.
        \\ * Used in geometry routines.
        \\ */
        \\struct Vec2 {
        \\    /** Horizontal coordinate. */
        \\    int x;
        \\    /* Vertical coordinate */
        \\    int y;
        \\};
        \\
        \\/// Color channels.
        \\typedef enum {
        \\    /** Red channel */
        \\    COLOR_RED = 0,
        \\    /* Green channel */
        \\    COLOR_GREEN = 1
        \\} Color;
        \\
        \\/* Regular comment above global */
        \\static const int MAGIC = 42;
        \\
        \\/**
        \\ * Adds two integers with magic offset.
        \\
    ++ " * \tTab-indented detail \xA9 line!\n" ++
        \\ */
        \\int add_magic(int a, int b) {
        \\    /* Compute base sum */
        \\    int sum = a + b;
        \\    /** Doc-styled comment on statement MUST downgrade to regular // */
        \\    if (sum < 0) {
        \\        //! Bang comment & //// slashes MUST sanitize safely
        \\        return 0;
        \\    }
        \\    int x = 1; /* trailing comment on x MUST NOT attach to next stmt */
        \\    return sum + MAGIC + x;
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // Doxygen `/** ... */` on struct and fields converts to Zig `///`.
    try testing.expect(std.mem.indexOf(u8, out, "/// Represents a 2D point.") != null);
    try testing.expect(std.mem.indexOf(u8, out, "/// Used in geometry routines.") != null);
    try testing.expect(std.mem.indexOf(u8, out, "/// Horizontal coordinate.") != null);
    try testing.expect(std.mem.indexOf(u8, out, "// Vertical coordinate") != null);

    // Enum and variant doc/regular comments preserved.
    try testing.expect(std.mem.indexOf(u8, out, "/// Color channels.") != null);
    try testing.expect(std.mem.indexOf(u8, out, "/// Red channel") != null);
    try testing.expect(std.mem.indexOf(u8, out, "// Green channel") != null);

    // Regular comment above global preserved (not turned into ///).
    try testing.expect(std.mem.indexOf(u8, out, "// Regular comment above global") != null);

    // Function doc comment preserved with tabs & Latin-1 sanitized cleanly.
    try testing.expect(std.mem.indexOf(u8, out, "/// Adds two integers with magic offset.") != null);
    try testing.expect(std.mem.indexOf(u8, out, "Tab-indented detail") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\t") == null);

    // Statement comments inside body preserved as `//`, NEVER `///`!
    try testing.expect(std.mem.indexOf(u8, out, "// Compute base sum") != null);
    try testing.expect(std.mem.indexOf(u8, out, "// Doc-styled comment on statement MUST downgrade to regular //") != null);
    try testing.expect(std.mem.indexOf(u8, out, "/// Doc-styled comment on statement") == null);

    // No duplicate emission of struct doc comment (e.g. from typedef/struct tag).
    const first_doc = std.mem.indexOf(u8, out, "Represents a 2D point.") orelse return error.MissingComment;
    try testing.expect(std.mem.indexOf(u8, out[first_doc + 22 ..], "Represents a 2D point.") == null);

    // Trailing comment on `int x = 1;` MUST NOT be stolen as leading comment of `return`.
    try testing.expect(std.mem.indexOf(u8, out, "trailing comment on x") == null);

    // Default mode MUST remain 100% backwards-compatible (no C comments emitted).
    const out_def = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = false });
    defer testing.allocator.free(out_def);
    try testing.expect(std.mem.indexOf(u8, out_def, "Represents a 2D point.") == null);
    try testing.expect(std.mem.indexOf(u8, out_def, "Compute base sum") == null);
}

test "v2 R1-1 & R1-4: state-machine hoisting preserves outer param/global names, self-ref init, and demotes _Thread_local" {
    const c_src =
        \\int g = 10;
        \\int shadow_param_global_sm(int p) {
        \\    int before_p = p;
        \\    int before_g = g;
        \\    if (p > 0) goto L;
        \\    return before_p + before_g;
        \\L:
        \\    {
        \\        int p = 42;
        \\        int g = 7;
        \\    inner:
        \\        if (p > 40) { p -= 1; goto inner; }
        \\        return before_p + before_g + p + g;
        \\    }
        \\}
        \\int self_ref_hoisted_sm(int n) {
        \\    int x = x + 1;
        \\again:
        \\    if (n <= 0) return x;
        \\    n -= 1;
        \\    goto again;
        \\}
        \\int thread_local_sm(int n) {
        \\    static _Thread_local int tl = 0;
        \\again:
        \\    tl += n;
        \\    if (n > 0) { n -= 1; goto again; }
        \\    return tl;
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const p_spg = std.mem.indexOf(u8, out, "fn shadow_param_global_sm(") orelse return error.MissingFn;
    const p_sr = std.mem.indexOf(u8, out, "fn self_ref_hoisted_sm(") orelse return error.MissingFn;
    const p_tl = std.mem.indexOf(u8, out, "fn thread_local_sm(") orelse return error.MissingFn;

    // R1-1: `before_p = p;` and `before_g = g;` MUST read the outer param `p` and global `g`
    // (NOT the mangled inner locals `p_1` / `g_2`!).
    const spg_slice = out[p_spg..p_sr];
    try testing.expect(std.mem.indexOf(u8, spg_slice, "before_p = p;") != null);
    try testing.expect(std.mem.indexOf(u8, spg_slice, "before_g = g;") != null);
    try testing.expect(std.mem.indexOf(u8, spg_slice, "p_1 = 42;") != null);
    try testing.expect(std.mem.indexOf(u8, spg_slice, "g_2 = 7;") != null);

    // R1-4a: `int x = x + 1;` in hoisted SM must emit `x = x + 1;` (not `x = undefined;`).
    const sr_slice = out[p_sr..p_tl];
    try testing.expect(std.mem.indexOf(u8, sr_slice, "x = x + 1;") != null);

    // R1-4b: `_Thread_local` local in backward goto SM MUST demote cleanly (no local `threadlocal var`).
    try testing.expect(std.mem.indexOf(u8, out[p_tl -| 12..], "extern fn thread_local_sm") != null);
}

test "v2 R1-2: Node.isNoreturn recognizes if-else noreturn, block_single, and trailing comments/discards" {
    const out = try translateSnippet(testing.allocator,
        \\int noreturn_if_sm(int a, int b) {
        \\    if (a > 0) goto L2;
        \\L1:
        \\    if (b > 0) {
        \\        return 1;
        \\    } else {
        \\        goto L2;
        \\    }
        \\L2:
        \\    if (a < 0) goto L1;
        \\    return 2;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const p_l1 = std.mem.indexOf(u8, out, ".L1 =>") orelse return error.MissingL1;
    const p_l2 = std.mem.indexOf(u8, out, ".L2 =>") orelse return error.MissingL2;
    // Arm `.L1` already ends in noreturn `if (...) return 1 else continue :state .L2`;
    // MUST NOT emit an unreachable fallthrough `continue :state .L2;` after the `if`!
    const l1_body = out[p_l1..p_l2];
    const first_cont = std.mem.indexOf(u8, l1_body, "continue :state .L2;") orelse return error.MissingCont;
    try testing.expect(std.mem.indexOf(u8, l1_body[first_cont + 20 ..], "continue :state .L2;") == null);
}

test "v2 R1-3 & R1-8: opt-slice non-pure call args single-evaluate and labeled stmt after return rejects early-exit guard" {
    const out = try translateSnippet(testing.allocator,
        \\typedef unsigned char uint8_t;
        \\typedef unsigned long size_t;
        \\#define NULL ((void *)0)
        \\extern const uint8_t *next_buf(void);
        \\extern size_t next_len(void);
        \\
        \\static int sum_opt(const uint8_t *data, size_t len) {
        \\    if (data == NULL) return 0;
        \\    int s = 0;
        \\    for (size_t i = 0; i < len; i++) s += data[i];
        \\    return s;
        \\}
        \\
        \\/* R1-3: non-pure `next_buf()` and `next_len()` MUST each be evaluated ONCE */
        \\int call_non_pure(void) {
        \\    return sum_opt(next_buf(), next_len());
        \\}
        \\
        \\/* R1-8: `if (data == NULL) { if (c) goto skip; return 0; skip: ; }` does NOT always exit -> MUST NOT pair */
        \\static int label_bypass_guard(const uint8_t *data, size_t len, int c) {
        \\    if (data == NULL) {
        \\        if (c) goto skip;
        \\        return 0;
        \\    skip: ;
        \\    }
        \\    if (len == 0) return -1;
        \\    return data != NULL ? data[0] : -2;
        \\}
        \\int use_bypass(const uint8_t *p, size_t n) {
        \\    return label_bypass_guard(p, n, 1);
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // R1-3: `next_buf()` and `next_len()` must each appear ONCE inside `call_non_pure`.
    const p_cnp = std.mem.indexOf(u8, out, "fn call_non_pure(") orelse return error.MissingFn;
    const p_lbg = std.mem.indexOf(u8, out, "fn label_bypass_guard(") orelse return error.MissingFn;
    const cnp_slice = out[p_cnp..p_lbg];
    const nb1 = std.mem.indexOf(u8, cnp_slice, "next_buf()") orelse return error.MissingNb;
    try testing.expect(std.mem.indexOf(u8, cnp_slice[nb1 + 10 ..], "next_buf()") == null);
    const nl1 = std.mem.indexOf(u8, cnp_slice, "next_len()") orelse return error.MissingNl;
    try testing.expect(std.mem.indexOf(u8, cnp_slice[nl1 + 10 ..], "next_len()") == null);

    // R1-8: `label_bypass_guard` MUST NOT pair into `?[]const u8`.
    try testing.expect(std.mem.indexOf(u8, out, "fn label_bypass_guard(data: ?[]const u8") == null);
}

test "v2 R1-5: Aro K&R strict C99 6.7.5.3p15 prototype checks, non-proto forward decls, and promoted caller/callee parity" {
    // 1. Valid: non-prototype forward decl `int f();` followed by K&R `char a;`
    //    AND ANSI prototype `int g(int, double);` with caller + K&R `short a; float b;`.
    const valid_src =
        \\int kr_no_proto();
        \\int kr_no_proto(a)
        \\    char a;
        \\{
        \\    return (int)a + 1;
        \\}
        \\int kr_promo_fn(int a, double b);
        \\int kr_promo_caller(int x, double y) {
        \\    return kr_promo_fn(x, y);
        \\}
        \\int kr_promo_fn(a, b)
        \\    short a;
        \\    float b;
        \\{
        \\    return (int)a + (int)b;
        \\}
    ;
    const out = try translateSnippet(testing.allocator, valid_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);
    try testing.expect(std.mem.indexOf(u8, out, "fn kr_no_proto(") != null);
    // `kr_promo_fn` signature MUST use the composite prototype types (`c_int`, `f64`) so
    // `kr_promo_caller(x: c_int, y: f64)` compiles cleanly under Zig Sema!
    try testing.expect(std.mem.indexOf(u8, out, "fn kr_promo_fn(arg_a: c_int, arg_b: f64) c_int") != null);

    // 2. Invalid per C99 6.7.5.3p15: narrow prototypes (`float`/`short`), arity
    //    mismatches (`(int, int)` or `(void)` vs 1 K&R param), and incompatible
    //    promoted parameter types (`int` vs `long`) MUST produce Aro errors.
    const invalid_cases = [_][]const u8{
        "int bad_f(float a);\nint bad_f(a) float a; { return (int)a; }\n",
        "int bad_s(short a);\nint bad_s(a) short a; { return (int)a; }\n",
        "int bad_arity(int a, int b);\nint bad_arity(a) int a; { return a; }\n",
        "int bad_void(void);\nint bad_void(a) int a; { return a; }\n",
        "int bad_type(int a);\nint bad_type(a) long a; { return (int)a; }\n",
    };
    for (invalid_cases) |bad_c| {
        var arena_inst = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena_inst.deinit();
        var diagnostics: aro.Diagnostics = .{ .output = .ignore };
        defer diagnostics.deinit();
        var env_map: std.process.Environ.Map = .init(testing.allocator);
        defer env_map.deinit();
        var comp = try aro.Compilation.init(.{
            .gpa = testing.allocator,
            .arena = arena_inst.allocator(),
            .io = testing.io,
            .diagnostics = &diagnostics,
            .environ_map = &env_map,
        });
        defer comp.deinit();
        const src = try comp.addSourceFromBuffer("bad.c", bad_c);
        const bm = try comp.generateBuiltinMacros(.no_system_defines);
        var pp = try aro.Preprocessor.init(&comp, .{ .base_file = src.id });
        defer pp.deinit();
        try pp.preprocessSources(.{ .main = src, .builtin = bm });
        var c_tree = try pp.parse();
        defer c_tree.deinit();
        try testing.expect(diagnostics.errors > 0);
    }
}

test "v2 R1-7: Comments.zig handles // line splices (LF and CRLF) and CRLF string literal splices" {
    const c_src =
        "const char *s = \"hello \\\r\n/* not a comment */ world\";\r\n" ++
        "// spliced line 1 \\\r\n" ++
        "spliced line 2\r\n" ++
        "int spliced_fn(void) {\r\n" ++
        "    // body splice 1 \\\n" ++
        "    body splice 2\n" ++
        "    return 1;\r\n" ++
        "}\r\n";

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // String literal `/* not a comment */` MUST NOT be extracted as a comment.
    try testing.expect(std.mem.indexOf(u8, out, "// not a comment") == null);
    // Spliced `//` lines MUST both be preserved cleanly inside valid Zig `//` comments.
    try testing.expect(std.mem.indexOf(u8, out, "spliced line 1") != null);
    try testing.expect(std.mem.indexOf(u8, out, "spliced line 2") != null);
    try testing.expect(std.mem.indexOf(u8, out, "body splice 1") != null);
    try testing.expect(std.mem.indexOf(u8, out, "body splice 2") != null);
}

test "wave2 item1: do-while continue jumps to condition without affecting inner loops or clean do-while" {
    const c_src =
        \\int do_continue(int n) {
        \\    int i = 0, sum = 0;
        \\    do {
        \\        i++;
        \\        if (i < 5) continue;
        \\        sum += i;
        \\    } while (i < n);
        \\    return sum;
        \\}
        \\
        \\int do_switch_continue(int x) {
        \\    int sum = 0;
        \\    do {
        \\        switch (x) {
        \\            case 1:
        \\                x++;
        \\                continue;
        \\            default:
        \\                break;
        \\        }
        \\        sum += x;
        \\        x++;
        \\    } while (x < 5);
        \\    return sum;
        \\}
        \\
        \\int do_inner_for_continue(int n) {
        \\    int i = 0, sum = 0;
        \\    do {
        \\        for (int j = 0; j < n; j++) {
        \\            if (j == 2) continue;
        \\            sum += j;
        \\        }
        \\        i++;
        \\    } while (i < 3);
        \\    return sum;
        \\}
        \\
        \\int do_continue_before_return(int n) {
        \\    int i = 0;
        \\    do {
        \\        i++;
        \\        if (i < n) continue;
        \\        return i;
        \\    } while (i < 10);
        \\    return -1;
        \\}
        \\
        \\int do_plain(int n) {
        \\    int i = 0;
        \\    do {
        \\        i++;
        \\    } while (i < n);
        \\    return i;
        \\}
    ;

    for ([_]bool{ true, false }) |idiomatic| {
        const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = idiomatic });
        defer testing.allocator.free(out);

        const p1 = std.mem.indexOf(u8, out, "fn do_continue(") orelse return error.MissingFn1;
        const p2 = std.mem.indexOf(u8, out, "fn do_switch_continue(") orelse return error.MissingFn2;
        const p3 = std.mem.indexOf(u8, out, "fn do_inner_for_continue(") orelse return error.MissingFn3;
        const p4 = std.mem.indexOf(u8, out, "fn do_continue_before_return(") orelse return error.MissingFn4;
        const p5 = std.mem.indexOf(u8, out, "fn do_plain(") orelse return error.MissingFn5;

        // do_continue: `continue` MUST lower to `break :<label>;`, NOT bare `continue;`!
        const s1 = out[p1..p2];
        try testing.expect(std.mem.indexOf(u8, s1, "continue;") == null);
        try testing.expect(std.mem.indexOf(u8, s1, "break :") != null);

        // do_switch_continue: `continue` inside `switch` targets the outer do-while!
        const s2 = out[p2..p3];
        try testing.expect(std.mem.indexOf(u8, s2, "continue;") == null);
        try testing.expect(std.mem.indexOf(u8, s2, "break :") != null);

        // do_inner_for_continue: `continue` inside inner `for` stays plain `continue;`,
        // and outer do-while MUST NOT have an unnecessary labeled block!
        const s3 = out[p3..p4];
        try testing.expect(std.mem.indexOf(u8, s3, "continue;") != null);
        try testing.expect(std.mem.indexOf(u8, s3, "break :") == null);

        // do_continue_before_return: MUST still emit the loop condition check (`< 10` / `break`)!
        const s4 = out[p4..p5];
        try testing.expect(std.mem.indexOf(u8, s4, "continue;") == null);
        try testing.expect(std.mem.indexOf(u8, s4, "break :") != null);
        try testing.expect(std.mem.indexOf(u8, s4, "10") != null);
        try testing.expect(std.mem.indexOf(u8, s4, "break;") != null);

        // do_plain: no `continue` -> no unnecessary wrapper label!
        const s5 = out[p5..];
        try testing.expect(std.mem.indexOf(u8, s5, "break :") == null);
    }
}

test "wave2 item2: unsigned @Vector wrapping arithmetic (+%, -%, *%) and compound assigns" {
    const c_src =
        \\typedef unsigned char u8x16 __attribute__((vector_size(16)));
        \\typedef unsigned int u32x4 __attribute__((vector_size(16)));
        \\typedef int i32x4 __attribute__((vector_size(16)));
        \\
        \\u8x16 vec_u8_ops(u8x16 a, u8x16 b) {
        \\    u8x16 r = a + b;
        \\    r = r - b;
        \\    r = r * a;
        \\    return r;
        \\}
        \\
        \\u32x4 vec_u32_compound(u32x4 a, u32x4 b) {
        \\    a += b;
        \\    a -= b;
        \\    a *= b;
        \\    return a;
        \\}
        \\
        \\i32x4 vec_i32_ops(i32x4 a, i32x4 b) {
        \\    return (a + b) - (a * b);
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const p1 = std.mem.indexOf(u8, out, "fn vec_u8_ops(") orelse return error.MissingFn1;
    const p2 = std.mem.indexOf(u8, out, "fn vec_u32_compound(") orelse return error.MissingFn2;
    const p3 = std.mem.indexOf(u8, out, "fn vec_i32_ops(") orelse return error.MissingFn3;

    const s1 = out[p1..p2];
    try testing.expect(std.mem.indexOf(u8, s1, "+%") != null);
    try testing.expect(std.mem.indexOf(u8, s1, "-%") != null);
    try testing.expect(std.mem.indexOf(u8, s1, "*%") != null);

    const s2 = out[p2..p3];
    try testing.expect(std.mem.indexOf(u8, s2, "+%=") != null);
    try testing.expect(std.mem.indexOf(u8, s2, "-%=") != null);
    try testing.expect(std.mem.indexOf(u8, s2, "*%=") != null);

    const s3 = out[p3..];
    try testing.expect(std.mem.indexOf(u8, s3, "+%") == null);
    try testing.expect(std.mem.indexOf(u8, s3, "-%") == null);
    try testing.expect(std.mem.indexOf(u8, s3, "*%") == null);
}

test "wave2 item3: C vector comparisons lower to @select lane masks" {
    const c_src =
        \\typedef int i32x4 __attribute__((vector_size(16)));
        \\typedef unsigned int u32x4 __attribute__((vector_size(16)));
        \\typedef float f32x4 __attribute__((vector_size(16)));
        \\
        \\i32x4 cmp_signed(i32x4 a, i32x4 b) {
        \\    i32x4 m1 = (a == b);
        \\    i32x4 m2 = (a < b);
        \\    return m1 & m2;
        \\}
        \\
        \\u32x4 cmp_unsigned(u32x4 a, u32x4 b) {
        \\    return (a >= b) ^ (a != b);
        \\}
        \\
        \\i32x4 cmp_float(f32x4 a, f32x4 b) {
        \\    return (a > b) | (a <= b);
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const p1 = std.mem.indexOf(u8, out, "fn cmp_signed(") orelse return error.MissingFn1;
    const p2 = std.mem.indexOf(u8, out, "fn cmp_unsigned(") orelse return error.MissingFn2;
    const p3 = std.mem.indexOf(u8, out, "fn cmp_float(") orelse return error.MissingFn3;

    // All three functions MUST use @select with @splat and NEVER @intFromBool.
    try testing.expect(std.mem.indexOf(u8, out[p1..p2], "@select(") != null);
    try testing.expect(std.mem.indexOf(u8, out[p1..p2], "@splat(-1)") != null);
    try testing.expect(std.mem.indexOf(u8, out[p1..p2], "@splat(0)") != null);
    try testing.expect(std.mem.indexOf(u8, out[p1..p2], "@intFromBool") == null);

    try testing.expect(std.mem.indexOf(u8, out[p2..p3], "@select(") != null);
    try testing.expect(std.mem.indexOf(u8, out[p2..p3], "@splat(0)") != null);
    try testing.expect(std.mem.indexOf(u8, out[p2..p3], "@intFromBool") == null);

    try testing.expect(std.mem.indexOf(u8, out[p3..], "@select(") != null);
    try testing.expect(std.mem.indexOf(u8, out[p3..], "@splat(-1)") != null);
    try testing.expect(std.mem.indexOf(u8, out[p3..], "@intFromBool") == null);
}

test "wave2 item4: fixed 2D/1D char array and struct field string literal NUL padding" {
    const c_src =
        \\static const char months[3][4] = { "Jan", "Feb", "Mar" };
        \\static const char padded_2d[2][8] = { "hi", "a" };
        \\static const char exact_2d[2][3] = { "Jan", "Feb" };
        \\struct Label { char name[4]; char tag[8]; char exact[3]; };
        \\static const struct Label lbl = { "Jan", "hi", "abc" };
        \\static const char one_d_padded[8] = "hi";
        \\static const char one_d_exact[3] = "Jan";
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // months: `[3][4]u8` MUST pad "Jan" (len 3) with 1 zero byte to exact `[4]u8`, NOT bare `"Jan".*`!
    const p_months = std.mem.indexOf(u8, out, "months") orelse return error.MissingMonths;
    const p_pad2d = std.mem.indexOf(u8, out, "padded_2d") orelse return error.MissingPad2d;
    const p_exact2d = std.mem.indexOf(u8, out, "exact_2d") orelse return error.MissingExact2d;
    const p_lbl = std.mem.indexOf(u8, out, "const lbl") orelse return error.MissingLbl;

    try testing.expect(std.mem.indexOf(u8, out[p_months..p_pad2d], "@as([1]u8, @splat(0))") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_pad2d..p_exact2d], "@as([6]u8, @splat(0))") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_pad2d..p_exact2d], "@as([7]u8, @splat(0))") != null);
    // exact_2d: `[2][3]u8` needs NO padding!
    try testing.expect(std.mem.indexOf(u8, out[p_exact2d..p_lbl], "@splat(0)") == null);
    // struct Label: `name[4]` padded with 1 zero byte, `tag[8]` padded with 6 zero bytes!
    try testing.expect(std.mem.indexOf(u8, out[p_lbl..], "@as([1]u8, @splat(0))") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_lbl..], "@as([6]u8, @splat(0))") != null);
}

test "wave2 item5: cast of wide string literal (void*)L\"\" preserves address-of &" {
    const c_src =
        \\void *empty_wide(void) {
        \\    return (void*)L"";
        \\}
        \\void *nonempty_wide(void) {
        \\    return (void*)L"abc";
        \\}
        \\const void *const_wide(void) {
        \\    return (const void*)L"xyz";
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // Every @constCast on a wide_string_N array MUST take `&wide_string_N`, NEVER bare `wide_string_N`!
    try testing.expect(std.mem.indexOf(u8, out, "@constCast(&wide_string_") != null);
    try testing.expect(std.mem.indexOf(u8, out, "@constCast(wide_string_") == null);
}

test "wave2 item6: guard 0-len @memcpy/@memmove/@memset on nullable [*c]T pointers" {
    const c_src =
        \\typedef unsigned long size_t;
        \\void *memcpy(void *dst, const void *src, size_t n);
        \\void *memmove(void *dst, const void *src, size_t n);
        \\void *memset(void *dst, int c, size_t n);
        \\typedef struct Buf { unsigned char *data; int *ints; } Buf;
        \\unsigned char *get_dst(void);
        \\const unsigned char *get_src(void);
        \\size_t get_len(void);
        \\
        \\void copy_cptr(Buf *dst, Buf *src, size_t n) {
        \\    memcpy(dst->data, src->data, n);
        \\}
        \\void move_cptr(Buf *dst, Buf *src, size_t n) {
        \\    memmove(dst->data, src->data, n);
        \\}
        \\void fill_cptr(Buf *dst, int c, size_t n) {
        \\    memset(dst->data, c, n);
        \\}
        \\void copy_typed_cptr(Buf *dst, Buf *src, size_t n) {
        \\    memcpy(dst->ints, src->ints, n * sizeof(int));
        \\}
        \\void copy_side_effects(void) {
        \\    memcpy(get_dst(), get_src(), get_len());
        \\}
        \\void copy_const_nonzero(Buf *dst, Buf *src) {
        \\    memcpy(dst->data, src->data, 4);
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const p1 = std.mem.indexOf(u8, out, "fn copy_cptr(") orelse return error.MissingFn1;
    const p2 = std.mem.indexOf(u8, out, "fn move_cptr(") orelse return error.MissingFn2;
    const p3 = std.mem.indexOf(u8, out, "fn fill_cptr(") orelse return error.MissingFn3;
    const p4 = std.mem.indexOf(u8, out, "fn copy_typed_cptr(") orelse return error.MissingFn4;
    const p5 = std.mem.indexOf(u8, out, "fn copy_side_effects(") orelse return error.MissingFn5;
    const p6 = std.mem.indexOf(u8, out, "fn copy_const_nonzero(") orelse return error.MissingFn6;

    // Runtime-len copies/fills on nullable `[*c]` fields MUST be guarded against 0 length!
    try testing.expect(std.mem.indexOf(u8, out[p1..p2], "!= 0") != null);
    try testing.expect(std.mem.indexOf(u8, out[p1..p2], "@memcpy(") != null);
    try testing.expect(std.mem.indexOf(u8, out[p2..p3], "!= 0") != null);
    try testing.expect(std.mem.indexOf(u8, out[p2..p3], "@memmove(") != null);
    try testing.expect(std.mem.indexOf(u8, out[p3..p4], "!= 0") != null);
    try testing.expect(std.mem.indexOf(u8, out[p3..p4], "@memset(") != null);
    try testing.expect(std.mem.indexOf(u8, out[p4..p5], "!= 0") != null);
    try testing.expect(std.mem.indexOf(u8, out[p4..p5], "@memcpy(") != null);

    // Side-effecting args MUST be hoisted once before the zero-length guard!
    const s5 = out[p5..p6];
    try testing.expect(std.mem.indexOf(u8, s5, "!= 0") != null);
    const gl1 = std.mem.indexOf(u8, s5, "get_len()") orelse return error.MissingGetLen;
    try testing.expect(std.mem.indexOf(u8, s5[gl1 + 9 ..], "get_len()") == null);

    // Statically non-zero constant length (4) does NOT need a redundant `if (4 != 0)` guard.
    try testing.expect(std.mem.indexOf(u8, out[p6..], "!= 0") == null);
    try testing.expect(std.mem.indexOf(u8, out[p6..], "@memcpy(") != null);
}

test "wave2 item7: Z_NULL and integer-zero pointer casts emit null instead of @ptrFromInt(0)" {
    const c_src =
        \\#define Z_NULL 0
        \\typedef unsigned long uintptr_t;
        \\typedef void *(*alloc_fn)(void *opaque, unsigned n);
        \\typedef struct Stream { unsigned char *next_in; alloc_fn zalloc; } Stream;
        \\
        \\int check_nulls(Stream *s) {
        \\    if (s == Z_NULL) return 1;
        \\    if (s->next_in == Z_NULL) return 2;
        \\    if (s->next_in == (unsigned char *)(uintptr_t)0) return 3;
        \\    if (s->zalloc == (alloc_fn)0) return 4;
        \\    if (s->zalloc != Z_NULL) return 5;
        \\    s->next_in = (unsigned char *)(uintptr_t)0;
        \\    s->zalloc = Z_NULL;
        \\    return 0;
        \\}
        \\
        \\void *ret_null_zero(void) {
        \\    return (void *)(uintptr_t)0;
        \\}
        \\
        \\void *ret_z_null(void) {
        \\    return Z_NULL;
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "@ptrFromInt") == null);
    try testing.expect(std.mem.indexOf(u8, out, "s == null") != null);
    try testing.expect(std.mem.indexOf(u8, out, "next_in == null") != null);
    try testing.expect(std.mem.indexOf(u8, out, "zalloc == null") != null);
    try testing.expect(std.mem.indexOf(u8, out, "zalloc != null") != null);
    try testing.expect(std.mem.indexOf(u8, out, "return null;") != null);
}

test "wave2 item8: -fexport-abi exports external-linkage C functions and globals under -fidiomatic" {
    const c_src =
        \\typedef unsigned long size_t;
        \\int g_counter = 42;
        \\const int g_version = 7;
        \\extern int g_ext_def = 99;
        \\extern int g_ext_decl;
        \\static int s_internal = 1;
        \\
        \\static int helper_sum(const int *arr, size_t n) {
        \\    int s = 0;
        \\    for (size_t i = 0; i < n; i++) s += arr[i];
        \\    return s;
        \\}
        \\
        \\int api_compute(const int *arr, size_t n) {
        \\    return helper_sum(arr, n) + g_counter + g_version + g_ext_def + g_ext_decl + s_internal;
        \\}
        \\
        \\int api_call_api(const int *arr, size_t n) {
        \\    return api_compute(arr, n) + 1;
        \\}
    ;

    // With -fexport-abi + -fidiomatic: external-linkage fns export with C ABI,
    // while `static` helpers keep idiomatic non-export Zig signatures!
    const out_exp = try translateSnippet(testing.allocator, c_src, .{
        .idiomatic = true,
        .export_abi = true,
    });
    defer testing.allocator.free(out_exp);

    try testing.expect(std.mem.indexOf(u8, out_exp, "pub export var g_counter:") != null);
    try testing.expect(std.mem.indexOf(u8, out_exp, "pub export const g_version:") != null);
    try testing.expect(std.mem.indexOf(u8, out_exp, "pub export var g_ext_def:") != null);
    try testing.expect(std.mem.indexOf(u8, out_exp, "pub extern var g_ext_decl:") != null);
    try testing.expect(std.mem.indexOf(u8, out_exp, "pub export var s_internal") == null);
    try testing.expect(std.mem.indexOf(u8, out_exp, "pub export fn api_compute(arr: [*c]const c_int, n: usize) c_int") != null);
    try testing.expect(std.mem.indexOf(u8, out_exp, "pub export fn api_call_api(arr: [*c]const c_int, n: usize) c_int") != null);
    try testing.expect(std.mem.indexOf(u8, out_exp, "export fn helper_sum") == null);
    try testing.expect(std.mem.indexOf(u8, out_exp, "pub fn helper_sum(") != null);

    // Without -fexport-abi (default -fidiomatic): existing behavior stays 100% intact!
    const out_no_exp = try translateSnippet(testing.allocator, c_src, .{
        .idiomatic = true,
        .export_abi = false,
    });
    defer testing.allocator.free(out_no_exp);

    try testing.expect(std.mem.indexOf(u8, out_no_exp, "export fn api_compute") == null);
    try testing.expect(std.mem.indexOf(u8, out_no_exp, "pub fn api_compute(") != null);
}

test "wave2 r1-1: .vector_splat converts bool comparison operand via @intFromBool" {
    const c_src =
        \\typedef int v4i __attribute__((vector_size(16)));
        \\v4i add_cmp(v4i a, int x, int y) {
        \\    return a + (x == y);
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // `x == y` yields a Zig `bool`, which MUST be converted via `@intFromBool` before `@splat`!
    try testing.expect(std.mem.indexOf(u8, out, "@splat(@intFromBool(") != null);
}

test "wave2 r1-2: typedef and typeof fixed char arrays initialized with string literals pad cleanly without panic" {
    const c_src =
        \\typedef char Name4[4];
        \\typedef char Name3[3];
        \\static const Name4 months[2] = { "Jan", "Feb" };
        \\static const Name3 exact_arr[2] = { "Jan", "Feb" };
        \\struct S { Name4 name; Name3 tag; };
        \\static const struct S s = { "Jan", "abc" };
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const p_months = std.mem.indexOf(u8, out, "months") orelse return error.MissingMonths;
    const p_exact = std.mem.indexOf(u8, out, "exact_arr") orelse return error.MissingExact;
    const p_s = std.mem.indexOf(u8, out, "const s:") orelse return error.MissingS;

    // Name4 (char[4]) MUST pad "Jan" to [4]u8; Name3 (char[3]) stays unpadded [3]u8.
    try testing.expect(std.mem.indexOf(u8, out[p_months..p_exact], "@as([1]u8, @splat(0))") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_exact..p_s], "@splat(0)") == null);
    try testing.expect(std.mem.indexOf(u8, out[p_s..], "@as([1]u8, @splat(0))") != null);
}

test "wave2 r1-3: side-effecting comma zero cast to pointer is NOT treated as pure null" {
    const c_src =
        \\int side_effect(void);
        \\void *cast_with_se(void) {
        \\    return (void *)(char *)(side_effect(), (unsigned long)0);
        \\}
        \\int cmp_with_se(int *p) {
        \\    if (p == (int *)(side_effect(), (unsigned long)0)) return 1;
        \\    return 0;
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const p1 = std.mem.indexOf(u8, out, "fn cast_with_se(") orelse return error.MissingFn1;
    const p2 = std.mem.indexOf(u8, out, "fn cmp_with_se(") orelse return error.MissingFn2;

    // `side_effect()` MUST be preserved in BOTH functions (never silently dropped as `null`)!
    try testing.expect(std.mem.indexOf(u8, out[p1..p2], "side_effect()") != null);
    try testing.expect(std.mem.indexOf(u8, out[p2..], "side_effect()") != null);
}

test "wave2 r1-4: -fexport-abi exports C89/C17 empty-paren old-style function definitions" {
    const c_src =
        \\const char *zlibVersion() {
        \\    return "1.3.1";
        \\}
        \\static const char *internal_ver() {
        \\    return "0.0.1";
        \\}
    ;

    const out_exp = try translateSnippet(testing.allocator, c_src, .{
        .idiomatic = true,
        .export_abi = true,
        .c_standard = "c17",
    });
    defer testing.allocator.free(out_exp);

    try testing.expect(std.mem.indexOf(u8, out_exp, "pub export fn zlibVersion()") != null);
    try testing.expect(std.mem.indexOf(u8, out_exp, "export fn internal_ver") == null);

    // Without -fexport-abi, existing idiomatic behavior stays non-export.
    const out_no_exp = try translateSnippet(testing.allocator, c_src, .{
        .idiomatic = true,
        .export_abi = false,
        .c_standard = "c17",
    });
    defer testing.allocator.free(out_no_exp);

    try testing.expect(std.mem.indexOf(u8, out_no_exp, "export fn zlibVersion") == null);
}

test "wave2 r2-1: impure comma null_to_pointer downgrades callee param and local pointers to nullable" {
    const c_src =
        \\static int side_effect(void) { return 0; }
        \\static void take_ptr(int *p) { *p = 1; }
        \\void caller(void) {
        \\    take_ptr((side_effect(), 0));
        \\}
        \\int assign_and_cmp(int *q) {
        \\    int *p = (side_effect(), 0);
        \\    if (q == (int *)(side_effect(), 0)) return 0;
        \\    if (p) return *p;
        \\    return *q;
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const p_tp = std.mem.indexOf(u8, out, "fn take_ptr(") orelse return error.MissingTakePtr;
    const p_caller = std.mem.indexOf(u8, out, "fn caller(") orelse return error.MissingCaller;
    const p_ac = std.mem.indexOf(u8, out, "fn assign_and_cmp(") orelse return error.MissingAc;

    // `take_ptr`'s param `p` MUST NOT be non-optional `*c_int` because `caller`
    // passes an impure `.null_to_pointer` `(side_effect(), 0)` yielding `null`!
    try testing.expect(std.mem.indexOf(u8, out[p_tp..p_caller], "p: *c_int") == null);
    try testing.expect(std.mem.indexOf(u8, out[p_caller..p_ac], "side_effect()") != null);
    // `q` in `assign_and_cmp` is compared against impure null and dereferenced -> MUST NOT be `*c_int`!
    try testing.expect(std.mem.indexOf(u8, out[p_ac..], "q: *c_int") == null);
    try testing.expect(std.mem.indexOf(u8, out[p_ac..], "side_effect()") != null);
}

test "wave2b: item 1 - float/f32/f16/f64 literals preserve exact IEEE-754 round-trip precision" {
    const c_src =
        \\float dwt_alpha(void) { return -1.586134342f; }
        \\float dwt_beta(void)  { return -0.052980118f; }
        \\float dwt_gamma(void) { return  0.882911075f; }
        \\float dwt_delta(void) { return  0.443506852f; }
        \\float dwt_k1(void)    { return  1.230174105f; }
        \\float dwt_k2(void)    { return  1.625732422f; }
        \\float tiny_f(void)    { return  1.17549435e-38f; }
        \\float huge_f(void)    { return  3.40282347e+38f; }
        \\double exact_d(void)  { return  0.12345678901234568; }
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // Extract each emitted f32 literal and assert exact IEEE-754 u32 bit identity!
    const cases = [_]struct { fn_name: []const u8, expected: f32 }{
        .{ .fn_name = "fn dwt_alpha()", .expected = -1.586134342 },
        .{ .fn_name = "fn dwt_beta()", .expected = -0.052980118 },
        .{ .fn_name = "fn dwt_gamma()", .expected = 0.882911075 },
        .{ .fn_name = "fn dwt_delta()", .expected = 0.443506852 },
        .{ .fn_name = "fn dwt_k1()", .expected = 1.230174105 },
        .{ .fn_name = "fn dwt_k2()", .expected = 1.625732422 },
        .{ .fn_name = "fn tiny_f()", .expected = 1.17549435e-38 },
        .{ .fn_name = "fn huge_f()", .expected = 3.40282347e+38 },
    };
    for (cases) |c| {
        const fn_pos = std.mem.indexOf(u8, out, c.fn_name) orelse return error.MissingFn;
        const ret_pos = std.mem.indexOfPos(u8, out, fn_pos, "return ") orelse return error.MissingRet;
        const semi_pos = std.mem.indexOfScalarPos(u8, out, ret_pos, ';') orelse return error.MissingSemi;
        var expr = std.mem.trim(u8, out[ret_pos + "return ".len .. semi_pos], " \t\r\n");
        var neg = false;
        if (std.mem.startsWith(u8, expr, "-")) {
            neg = true;
            expr = expr[1..];
        }
        if (std.mem.startsWith(u8, expr, "@as(f32, ") and std.mem.endsWith(u8, expr, ")")) {
            expr = expr["@as(f32, ".len .. expr.len - 1];
        }
        const parsed_abs = try std.fmt.parseFloat(f32, expr);
        const parsed: f32 = if (neg) -parsed_abs else parsed_abs;
        try testing.expectEqual(@as(u32, @bitCast(c.expected)), @as(u32, @bitCast(parsed)));
    }
    // Extreme exponents must NOT produce invalid `e-38.0` or `e38.0` syntax.
    try testing.expect(std.mem.indexOf(u8, out, "e-38.0") == null);
    try testing.expect(std.mem.indexOf(u8, out, "e38.0") == null);
    try testing.expect(std.mem.indexOf(u8, out, "0.12345678901234568") != null);
}

test "wave2b: item 2 - @intFromBool on compound assigns, ptr arith, shifts, and array indexing" {
    const c_src =
        \\int compound_bools(int ok, int changed, int count, int x, int y, int a, int b, int flag) {
        \\    ok &= (x == y);
        \\    changed |= (a != b);
        \\    count += (flag == 0);
        \\    count -= (x < y);
        \\    ok ^= (a > b);
        \\    return ok + changed + count;
        \\}
        \\const char *ptr_bool_arith(const char *p, int size, int a, int b) {
        \\    p += (size-- > 0);
        \\    p -= (a < b);
        \\    return p + (a > b);
        \\}
        \\int arr_bool_index(const int *dq, int n) {
        \\    return dq[n > 0];
        \\}
        \\int shift_bool_rhs(int x, int a, int b) {
        \\    x <<= (a > b);
        \\    return x >> (a == b);
        \\}
    ;

    for ([_]bool{ false, true }) |idiomatic| {
        const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = idiomatic });
        defer testing.allocator.free(out);

        const p_cb = std.mem.indexOf(u8, out, "fn compound_bools(") orelse return error.MissingCb;
        const p_pa = std.mem.indexOf(u8, out, "fn ptr_bool_arith(") orelse return error.MissingPa;
        const p_ai = std.mem.indexOf(u8, out, "fn arr_bool_index(") orelse return error.MissingAi;
        const p_sb = std.mem.indexOf(u8, out, "fn shift_bool_rhs(") orelse return error.MissingSb;

        const cb_body = out[p_cb..p_pa];
        const pa_body = out[p_pa..p_ai];
        const ai_body = out[p_ai..p_sb];
        const sb_body = out[p_sb..];

        // Compound assigns MUST wrap bool comparisons in `@intFromBool`.
        try testing.expect(std.mem.indexOf(u8, cb_body, "&= @intFromBool(") != null);
        try testing.expect(std.mem.indexOf(u8, cb_body, "|= @intFromBool(") != null);
        try testing.expect(std.mem.indexOf(u8, cb_body, "+= @intFromBool(") != null);
        try testing.expect(std.mem.indexOf(u8, cb_body, "-= @intFromBool(") != null);
        try testing.expect(std.mem.indexOf(u8, cb_body, "^= @intFromBool(") != null);

        // Pointer arithmetic with bool MUST use `@intFromBool`, never `@intCast((...) > 0)`.
        try testing.expect(std.mem.indexOf(u8, pa_body, "@intFromBool(") != null);
        try testing.expect(std.mem.indexOf(u8, pa_body, "@intCast(") == null);

        // Array indexing with bool MUST use `@intFromBool(n > 0)`.
        try testing.expect(std.mem.indexOf(u8, ai_body, "@intFromBool(") != null);
        try testing.expect(std.mem.indexOf(u8, ai_body, "@intCast(") == null);

        // Shift RHS with bool MUST use `@intFromBool`, never `@intCast(a > b)`.
        try testing.expect(std.mem.indexOf(u8, sb_body, "@intFromBool(") != null);
        try testing.expect(std.mem.indexOf(u8, sb_body, "@intCast(") == null);
    }
}

test "wave2b: item 3 - idiomatic strlen on string literals and embedded NUL" {
    const c_src =
        \\typedef unsigned long size_t;
        \\size_t strlen(const char *s);
        \\size_t lit_len(void) {
        \\    return strlen("GUARD_BITS=");
        \\}
        \\size_t nul_lit_len(void) {
        \\    return strlen("a\0b");
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const p_lit = std.mem.indexOf(u8, out, "fn lit_len(") orelse return error.MissingLitLen;
    const p_nul = std.mem.indexOf(u8, out, "fn nul_lit_len(") orelse return error.MissingNulLen;

    // Must NOT emit invalid `std.mem.len("GUARD_BITS=")` on `*const [N:0]u8`.
    try testing.expect(std.mem.indexOf(u8, out[p_lit..p_nul], "std.mem.len(\"GUARD_BITS=\")") == null);
    try testing.expect(std.mem.indexOf(u8, out[p_lit..p_nul], "\"GUARD_BITS=\".len") != null);
    // Embedded NUL literal must NOT use `"a\x00b".len` (which would give 3 instead of 1)
    // and must coerce to `[*c]const u8` before passing to `std.mem.len`.
    try testing.expect(std.mem.indexOf(u8, out[p_nul..], "\"a\\x00b\".len") == null);
    try testing.expect(std.mem.indexOf(u8, out[p_nul..], "std.mem.len(\"a\\x00b\")") == null);
    try testing.expect(std.mem.indexOf(u8, out[p_nul..], "std.mem.len(@as([*c]const u8, \"a\\x00b\"))") != null);
}

test "wave2b: item 4 - int cast of comparison to unsigned int widens @intFromBool without @bitCast" {
    const c_src =
        \\typedef enum { CSP_MODE_0 = 0, CSP_ALPHA_BIT = 4 } WebPEncCSP;
        \\unsigned int ptr_is_null(const void *ptr) {
        \\    return (unsigned int)(ptr == (void *)0);
        \\}
        \\WebPEncCSP csp_from_cmp(const void *a) {
        \\    return (WebPEncCSP)(a == (void *)0);
        \\}
    ;

    for ([_]bool{ false, true }) |idiomatic| {
        const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = idiomatic });
        defer testing.allocator.free(out);

        try testing.expect(std.mem.indexOf(u8, out, "@bitCast(@intFromBool") == null);
        try testing.expect(std.mem.indexOf(u8, out, "@intFromBool(") != null);
    }
}

test "wave2b: item 5 - hoisted memcpy/memmove/memset length gets explicit usize type, never untyped @bitCast" {
    const c_src =
        \\typedef unsigned long size_t;
        \\void *memcpy(void *dst, const void *src, size_t n);
        \\void *memmove(void *dst, const void *src, size_t n);
        \\void *memset(void *dst, int c, size_t n);
        \\void copy_sum(unsigned char *dst, const unsigned char *src) {
        \\    memcpy(dst, src, 8 + 8);
        \\    memmove(dst, src, 4 + 4);
        \\    memset(dst, 0, 2 + 2);
        \\}
        \\void copy_var_expr(unsigned char *dst, const unsigned char *src, int a, int b) {
        \\    memcpy(dst, src, a + b);
        \\    memset(dst, 0, a + b);
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // Must NEVER emit untyped `const len = @bitCast(`.
    try testing.expect(std.mem.indexOf(u8, out, "const len = @bitCast(") == null);
    // Must NEVER emit naked `@bitCast(@as(c_long,` without result type.
    try testing.expect(std.mem.indexOf(u8, out, "= @bitCast(@as(c_long,") == null);
}

test "wave2b: item 6 - array indexing with signed-to-unsigned constant cast never emits 32->64 @bitCast" {
    const c_src =
        \\#define MQC_NUMCTXS 19
        \\#define MQC_CTXNO_UNI 17
        \\int get_ctx(const int *ctxs) {
        \\    return ctxs[(unsigned int)(MQC_CTXNO_UNI + 1)] + ctxs[(unsigned int)MQC_CTXNO_UNI];
        \\}
        \\int get_arr(void) {
        \\    int arr[MQC_NUMCTXS] = { 0 };
        \\    return arr[(unsigned int)(MQC_CTXNO_UNI + 1)];
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // Must NEVER emit `[@bitCast(@as(c_int, ...))]` (32-bit c_int -> 64-bit usize mismatch).
    try testing.expect(std.mem.indexOf(u8, out, "[@bitCast(@as(c_int,") == null);
}

test "wave2b: item 7 - self-referential static local initializes once inside wrapper struct" {
    const c_src =
        \\static int init_count = 0;
        \\static void real_init(void) { init_count++; }
        \\int webp_dsp_init_pattern(void) {
        \\    static void (*f_last)(void) = (void (*)(void))&f_last;
        \\    if (f_last != real_init) {
        \\        real_init();
        \\        f_last = real_init;
        \\    }
        \\    return init_count;
        \\}
    ;

    for ([_]bool{ false, true }) |idiomatic| {
        const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = idiomatic });
        defer testing.allocator.free(out);

        // Must NOT emit broken statement assignment to struct type `static_local_f_last = ...`.
        try testing.expect(std.mem.indexOf(u8, out, "\n    static_local_f_last = ") == null);
        // Must initialize `var f_last` inside `const static_local_f_last = struct { ... }` with `&f_last`.
        try testing.expect(std.mem.indexOf(u8, out, "const static_local_f_last = struct {") != null);
        try testing.expect(std.mem.indexOf(u8, out, "&f_last") != null);
        try testing.expect(std.mem.indexOf(u8, out, "var f_last: ") != null);
        try testing.expect(std.mem.indexOf(u8, out, "= undefined;") == null);
    }
}

test "wave2b: item 8 - null-guarded conditional ptr arith, &c_ptr[i] allowzero, and local struct const safety" {
    const c_src =
        \\typedef unsigned char uint8_t;
        \\static int import_yuva(const uint8_t *r_ptr, const uint8_t *a_ptr, int has_alpha, int stride) {
        \\    int sum = r_ptr[0];
        \\    if (has_alpha) {
        \\        sum += a_ptr[0];
        \\        a_ptr += stride;
        \\    }
        \\    return sum;
        \\}
        \\int import_rgb(const uint8_t *rgb, int has_alpha, int stride) {
        \\    const uint8_t *const a_ptr = has_alpha ? (rgb + 3) : (const uint8_t *)0;
        \\    return import_yuva(rgb, a_ptr, has_alpha, stride);
        \\}
        \\static int read_elem(const int *p) {
        \\    return *p;
        \\}
        \\int call_with_cptr_elem(int *c_ptr, int idx) {
        \\    // Force c_ptr to remain [*c] via negative indexing, then pass &c_ptr[idx] (*allowzero).
        \\    int prev = c_ptr[-1];
        \\    return prev + read_elem(&c_ptr[idx]);
        \\}
        \\typedef struct {
        \\    int field;
        \\    int arr[4];
        \\} Box;
        \\void mutate_int(int *p);
        \\int mutate_local_box(void) {
        \\    Box s = { 0, { 1, 2, 3, 4 } };
        \\    mutate_int(&0[s.arr]);
        \\    return s.arr[0];
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const p_yuva = std.mem.indexOf(u8, out, "fn import_yuva(") orelse return error.MissingYuva;
    const p_rgb = std.mem.indexOf(u8, out, "fn import_rgb(") orelse return error.MissingRgb;
    const p_read = std.mem.indexOf(u8, out, "fn read_elem(") orelse return error.MissingRead;
    const p_call = std.mem.indexOf(u8, out, "fn call_with_cptr_elem(") orelse return error.MissingCall;
    const p_box = std.mem.indexOf(u8, out, "fn mutate_local_box(") orelse return error.MissingBox;

    // 8a: `import_yuva`'s `a_ptr` receives a nullable `a_ptr` from `import_rgb` (`has_alpha ? ... : NULL`)
    //     and does `a_ptr += stride` -> MUST NOT be non-nullable `[*]const u8`!
    try testing.expect(std.mem.indexOf(u8, out[p_yuva..p_rgb], "a_ptr: [*]const u8") == null);

    // 8b: `read_elem` is called with `&c_ptr[idx]` (`*allowzero c_int`) -> MUST NOT be `*const c_int` or `?*const c_int`!
    try testing.expect(std.mem.indexOf(u8, out[p_read..p_call], "p: *const c_int") == null);
    try testing.expect(std.mem.indexOf(u8, out[p_read..p_call], "p: ?*const c_int") == null);

    // 8c: `mutate_local_box`'s `s` has `&0[s.arr]` passed to mutable `mutate_int` -> MUST stay `var s`, not `const s`!
    try testing.expect(std.mem.indexOf(u8, out[p_box..], "const s: Box") == null);
    try testing.expect(std.mem.indexOf(u8, out[p_box..], "var s: Box") != null);
}

test "wave2b: item 9 - UINT_MAX / ULONG_MAX / ULLONG_MAX macros use unsigned arithmetic without c_int overflow" {
    const c_src =
        \\#define MY_UINT_MAX   (__INT_MAX__ * 2U + 1U)
        \\#define MY_ULONG_MAX  (__LONG_MAX__ * 2UL + 1UL)
        \\#define MY_ULLONG_MAX (__LONG_LONG_MAX__ * 2ULL + 1ULL)
        \\unsigned int get_umax(void) { return MY_UINT_MAX; }
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // Must NOT emit overflowing `(__INT_MAX__ * @as(c_uint, 2))` directly.
    try testing.expect(std.mem.indexOf(u8, out, "__INT_MAX__ * @as(c_uint, 2)") == null);
    try testing.expect(std.mem.indexOf(u8, out, "__LONG_MAX__ * @as(c_ulong, 2)") == null);
    try testing.expect(std.mem.indexOf(u8, out, "__LONG_LONG_MAX__ * @as(c_ulonglong, 2)") == null);
    try testing.expect(std.mem.indexOf(u8, out, "MY_UINT_MAX") != null);
}

test "wave2b: item 10 - __builtin_clz/clzl/clzll and __builtin_ctz/ctzl/ctzll translate cleanly" {
    const c_src =
        \\int f_clz(unsigned int x) { return __builtin_clz(x); }
        \\int f_clzl(unsigned long x) { return __builtin_clzl(x); }
        \\int f_clzll(unsigned long long x) { return __builtin_clzll(x); }
        \\int f_ctz(unsigned int x) { return __builtin_ctz(x); }
        \\int f_ctzl(unsigned long x) { return __builtin_ctzl(x); }
        \\int f_ctzll(unsigned long long x) { return __builtin_ctzll(x); }
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "__builtin.clz(") != null);
    try testing.expect(std.mem.indexOf(u8, out, "__builtin.clzl(") != null);
    try testing.expect(std.mem.indexOf(u8, out, "__builtin.clzll(") != null);
    try testing.expect(std.mem.indexOf(u8, out, "__builtin.ctz(") != null);
    try testing.expect(std.mem.indexOf(u8, out, "__builtin.ctzl(") != null);
    try testing.expect(std.mem.indexOf(u8, out, "__builtin.ctzll(") != null);
    try testing.expect(std.mem.indexOf(u8, out, "TODO implement") == null);
}

test "wave2b: extra edge cases - default-init null struct field, commuted &idx[c_ptr], unsigned sub wrap" {
    const c_src =
        \\#define U_UNDERFLOW (0U - 1U)
        \\#define CAST_UNDERFLOW ((unsigned int)0 - 1)
        \\typedef unsigned char uint8_t;
        \\typedef struct {
        \\    const uint8_t *r;
        \\    const uint8_t *a;
        \\} Pic;
        \\static int use_alpha(const uint8_t *a, int has_alpha) {
        \\    if (has_alpha) {
        \\        a += 1;
        \\        return a[0];
        \\    }
        \\    return 0;
        \\}
        \\int init_and_call(const uint8_t *r) {
        \\    Pic p = { r };
        \\    return use_alpha(p.a, 0);
        \\}
        \\static int read_one(const int *p) { return *p; }
        \\int call_commuted_allowzero(int *cp, int idx) {
        \\    return cp[-1] + read_one(&idx[cp]);
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const p_ua = std.mem.indexOf(u8, out, "fn use_alpha(") orelse return error.MissingUa;
    const p_ic = std.mem.indexOf(u8, out, "fn init_and_call(") orelse return error.MissingIc;
    const p_ro = std.mem.indexOf(u8, out, "fn read_one(") orelse return error.MissingRo;
    const p_ca = std.mem.indexOf(u8, out, "fn call_commuted_allowzero(") orelse return error.MissingCa;

    // `p.a` was default-zero-initialized to NULL -> `use_alpha.a` MUST NOT be `[*]const u8`.
    try testing.expect(std.mem.indexOf(u8, out[p_ua..p_ic], "a: [*]const u8") == null);
    // `&idx[cp]` is `*allowzero c_int` -> `read_one.p` MUST stay `[*c]const c_int`.
    try testing.expect(std.mem.indexOf(u8, out[p_ro..p_ca], "p: *const c_int") == null);
    try testing.expect(std.mem.indexOf(u8, out[p_ro..p_ca], "p: ?*const c_int") == null);
    // Unsigned macro subtractions must route through `__helpers.sub` to wrap safely.
    try testing.expect(std.mem.indexOf(u8, out, "pub const U_UNDERFLOW = __helpers.sub(") != null);
    try testing.expect(std.mem.indexOf(u8, out, "pub const CAST_UNDERFLOW = __helpers.sub(") != null);
}

test "wave2b r1: finding 1 - helpers.add/sub/mul handle comptime_float, comptime_int, negative comptime_int, narrow unsigned, negative ptr offset, and ptr - ptr" {
    const h = std.zig.c_translation.helpers;

    // 1a: comptime_float + unsigned int -> f64 (not c_uint!)
    const f1 = h.add(1.5, @as(c_uint, 2));
    try testing.expectEqual(f64, @TypeOf(f1));
    try testing.expectEqual(@as(f64, 3.5), f1);
    const f2 = h.add(2.0, @as(c_uint, 2));
    try testing.expectEqual(f64, @TypeOf(f2));
    try testing.expectEqual(@as(f64, 4.0), f2);

    // 1b: both comptime_int or comptime_float
    try testing.expectEqual(@as(comptime_int, 7), h.add(3, 4));
    try testing.expectEqual(@as(comptime_int, -1), h.sub(3, 4));
    try testing.expectEqual(@as(comptime_int, 12), h.mul(3, 4));
    try testing.expectEqual(@as(comptime_float, 3.5), h.add(1.5, 2.0));
    try testing.expectEqual(@as(comptime_float, 3.5), h.add(1.5, 2));

    // 1c: negative comptime_int + unsigned int wraps modulo 2^N; narrow unsigned promotes to c_int
    const neg_u = h.add(-1, @as(c_uint, 2));
    try testing.expectEqual(c_uint, @TypeOf(neg_u));
    try testing.expectEqual(@as(c_uint, 1), neg_u);
    const narrow_u = h.add(1, @as(u8, 255));
    try testing.expectEqual(c_int, @TypeOf(narrow_u));
    try testing.expectEqual(@as(c_int, 256), narrow_u);

    // 1d: pointer arithmetic with negative signed offset and ptr - ptr
    var arr = [_]c_int{ 10, 20, 30, 40 };
    const p2: [*c]c_int = &arr[2];
    const p1 = h.add(p2, @as(c_int, -1));
    try testing.expectEqual(@as(c_int, 20), p1.*);
    const p3 = h.sub(p2, @as(c_int, -1));
    try testing.expectEqual(@as(c_int, 40), p3.*);
    const diff = h.sub(@as([*c]c_int, &arr[3]), @as([*c]c_int, &arr[1]));
    try testing.expectEqual(isize, @TypeOf(diff));
    try testing.expectEqual(@as(isize, 2), diff);
}

test "wave2b r1: finding 2 - unsigned macro add/mul wrap and recursive unsigned detection (~0U, chains)" {
    const c_src =
        \\#define U_ADD_WRAP (0xffffffffU + 1U)
        \\#define U_MUL_WRAP (0x80000000U * 2U)
        \\#define BITNOT_WRAP (~0U + 1)
        \\#define CHAIN_MIX ((__INT_MAX__ * 2U) + (-1))
        \\#define SHL_UNSIGNED ((1U << 31) + 1)
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "pub const U_ADD_WRAP = __helpers.add(") != null);
    try testing.expect(std.mem.indexOf(u8, out, "pub const U_MUL_WRAP = __helpers.mul(") != null);
    try testing.expect(std.mem.indexOf(u8, out, "pub const BITNOT_WRAP = __helpers.add(") != null);
    try testing.expect(std.mem.indexOf(u8, out, "pub const CHAIN_MIX = __helpers.add(") != null);
    try testing.expect(std.mem.indexOf(u8, out, "pub const SHL_UNSIGNED = __helpers.add(") != null);
}

test "wave2b r1: finding 3 - canExprYieldNull does NOT short-circuit pointer-shape compatibility at call sites" {
    const c_src =
        \\static int take_many(int *p) {
        \\    return p ? p[0] : 0;
        \\}
        \\static int take_single(const int *p) {
        \\    return p ? *p : 0;
        \\}
        \\static char take_single_char(const char *p) {
        \\    return p ? *p : 0;
        \\}
        \\int caller(int cond, int x, const int *arr) {
        \\    int a = take_many(cond ? &x : (int *)0);
        \\    int b = take_single(cond ? (arr + 1) : (const int *)0);
        \\    char c = take_single_char(cond ? "abc" : (char *)0);
        \\    return a + b + (int)c;
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const p_tm = std.mem.indexOf(u8, out, "fn take_many(") orelse return error.MissingTm;
    const p_ts = std.mem.indexOf(u8, out, "fn take_single(") orelse return error.MissingTs;
    const p_tc = std.mem.indexOf(u8, out, "fn take_single_char(") orelse return error.MissingTc;
    const p_cl = std.mem.indexOf(u8, out, "fn caller(") orelse return error.MissingCl;

    // `take_many` receives `cond ? &x : NULL` (`?*c_int`) -> MUST downgrade to `[*c]c_int` (never `?[*]c_int`).
    try testing.expect(std.mem.indexOf(u8, out[p_tm..p_ts], "p: ?[*]c_int") == null);
    try testing.expect(std.mem.indexOf(u8, out[p_tm..p_ts], "p: [*c]c_int") != null);
    // `take_single` receives `cond ? arr + 1 : NULL` -> MUST downgrade to `[*c]const c_int` (never `?*const c_int`).
    try testing.expect(std.mem.indexOf(u8, out[p_ts..p_tc], "p: ?*const c_int") == null);
    try testing.expect(std.mem.indexOf(u8, out[p_ts..p_tc], "p: [*c]const c_int") != null);
    // `take_single_char` receives `cond ? "abc" : NULL` (`?*const [3:0]u8`) -> MUST downgrade to `[*c]const u8` (never `?*const u8`).
    try testing.expect(std.mem.indexOf(u8, out[p_tc..p_cl], "p: ?*const u8") == null);
    try testing.expect(std.mem.indexOf(u8, out[p_tc..p_cl], "p: [*c]const u8") != null);
}

test "wave2b r1: finding 4 - nullable [*c]T local is NOT treated as provably sliceable for non-optional []T" {
    const c_src =
        \\typedef unsigned char uint8_t;
        \\typedef unsigned long size_t;
        \\static int sum_bytes(const uint8_t *p, size_t n) {
        \\    int acc = 0;
        \\    for (size_t i = 0; i < n; ++i) acc += p[i];
        \\    return acc;
        \\}
        \\int caller(const uint8_t *src, size_t n, int has_alpha) {
        \\    const uint8_t *a = has_alpha ? (src + 3) : (const uint8_t *)0;
        \\    return sum_bytes(a, has_alpha ? n : 0);
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const p_sb = std.mem.indexOf(u8, out, "fn sum_bytes(") orelse return error.MissingSb;
    const p_cl = std.mem.indexOf(u8, out, "fn caller(") orelse return error.MissingCl;

    // `sum_bytes` receives nullable `a` (`has_alpha ? src + 3 : NULL`) -> MUST NOT stay non-optional `[]const u8` or `[*]const u8`!
    try testing.expect(std.mem.indexOf(u8, out[p_sb..p_cl], "p: []const u8") == null);
    try testing.expect(std.mem.indexOf(u8, out[p_sb..p_cl], "p: [*]const u8") == null);
}

test "wave2b r1: finding 5 - parenthesized &(arr)[i] refines to *T while explicit &((const int *)arr)[i] stays [*c]" {
    const c_src =
        \\static int read_single_paren(const int *p) {
        \\    return *p;
        \\}
        \\static int read_single_explicit(const int *p) {
        \\    return *p;
        \\}
        \\int caller(int i) {
        \\    const int arr[4] = { 10, 20, 30, 40 };
        \\    int a = read_single_paren(&(arr)[i]);
        \\    int b = read_single_explicit(&((const int *)arr)[i]);
        \\    return a + b;
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const p_rp = std.mem.indexOf(u8, out, "fn read_single_paren(") orelse return error.MissingRp;
    const p_re = std.mem.indexOf(u8, out, "fn read_single_explicit(") orelse return error.MissingRe;
    const p_cl = std.mem.indexOf(u8, out, "fn caller(") orelse return error.MissingCl;

    // `&(arr)[i]` unwraps in `transArrayAccess` to `&arr[i]` (`*const c_int`), NOT `*allowzero`.
    try testing.expect(std.mem.indexOf(u8, out[p_rp..p_re], "p: *const c_int") != null);
    // `&((const int *)arr)[i]` preserves the explicit cast (`@as([*c]const c_int, ...)[i]` -> `*allowzero`),
    // so `read_single_explicit` MUST stay `[*c]const c_int` to compile cleanly in Zig.
    try testing.expect(std.mem.indexOf(u8, out[p_re..p_cl], "p: [*c]const c_int") != null);
}

test "vwl 1: C (&array)[1] pointer-to-array indexing casts to many-ptr instead of auto-deref" {
    const c_src =
        \\long *end_of_buf(void) {
        \\    static long buffer[2048];
        \\    return (long *)(&buffer)[1];
        \\}
        \\const long *end_of_const_buf(void) {
        \\    static const long cbuf[4] = { 1, 2, 3, 4 };
        \\    return (const long *)(&cbuf)[1];
        \\}
        \\long read_via_addr(int idx) {
        \\    long buffer[8] = { 10, 20, 30, 40, 50, 60, 70, 80 };
        \\    return (&buffer)[0][idx];
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // Must cast `*[N]T` to `[*][N]T` / `[*]const [N]T` before indexing so `[1]`
    // steps by the entire array rather than auto-dereferencing into element 1.
    try testing.expect(std.mem.indexOf(u8, out, "[*][2048]c_long") != null);
    try testing.expect(std.mem.indexOf(u8, out, "[*]const [4]c_long") != null);
    try testing.expect(std.mem.indexOf(u8, out, "(&buffer)[1]") == null);
    try testing.expect(std.mem.indexOf(u8, out, "(&cbuf)[1]") == null);
}

test "vwl 2: high-bit signed char literals do not read uninitialized memory or panic" {
    const c_src =
        \\static const char af_blue_strings[] = { '\xF0', '\x9F', '\x80', '\x7F', '\x00', 'A' };
        \\int get_neg_char(void) {
        \\    return '\xF0';
        \\}
        \\unsigned char first_byte(void) {
        \\    return (unsigned char)af_blue_strings[0];
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "2863311530") == null);
    // On targets with signed char (x86_64 Linux), `'\xF0'` has int value -16;
    // on unsigned-char targets, 240. Either way it must be valid and exact.
    try testing.expect(std.mem.indexOf(u8, out, "-16") != null or std.mem.indexOf(u8, out, "240") != null or std.mem.indexOf(u8, out, "'\\xf0'") != null);
}

test "vwl 3: empty C function body containing only comments emits valid closing brace" {
    const c_src =
        \\void ft_debug_init(void) {
        \\    /* nothing */
        \\}
        \\void ft_empty_do(void) {
        \\    /* nothing */
        \\    do { } while (0);
        \\}
        \\void ft_unused_only(int x) {
        \\    /* nothing */
        \\    (void)x;
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // translateSnippet already asserts 0 std.zig.Ast parse errors; also confirm
    // every function body renders cleanly.
    try testing.expect(std.mem.indexOf(u8, out, "fn ft_debug_init") != null);
    try testing.expect(std.mem.indexOf(u8, out, "fn ft_empty_do") != null);
    try testing.expect(std.mem.indexOf(u8, out, "fn ft_unused_only") != null);
}

test "vwl 4: negative integer cast to pointer uses isize->usize bitCast" {
    const c_src =
        \\typedef long ptrdiff_t;
        \\#define MAP_FAILED ((void *)-1)
        \\void *get_map_failed(void) {
        \\    return (void *)-1;
        \\}
        \\void *get_masked_ptr(void) {
        \\    return (void *)~(ptrdiff_t)1;
        \\}
        \\void *from_signed(int x) {
        \\    return (void *)x;
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // Signed-to-pointer must sign-extend to `isize` and `@bitCast` to `usize`
    // rather than `@as(usize, @intCast(-...))` which fails comptime.
    try testing.expect(std.mem.indexOf(u8, out, "@as(usize, @intCast(-") == null);
    try testing.expect(std.mem.indexOf(u8, out, "@as(usize, @bitCast(@as(isize, @intCast(") != null);
}

test "vwl 5: commutative int + ptr swaps operands and preserves side-effect order" {
    const c_src =
        \\extern unsigned long ft_stream_pos(void *stream);
        \\unsigned char *add_call_lhs(void *stream, unsigned char *p) {
        \\    return ft_stream_pos(stream) + p;
        \\}
        \\unsigned char *add_ulong_lhs(unsigned long n, unsigned char *p) {
        \\    return n + p;
        \\}
        \\unsigned char *add_signed_lhs(int n, unsigned char *p) {
        \\    return n + p;
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // Zig only supports `ptr + int`, never `int + ptr`.
    try testing.expect(std.mem.indexOf(u8, out, "ft_stream_pos(stream) + p") == null);
    try testing.expect(std.mem.indexOf(u8, out, "n + p") == null);
    try testing.expect(std.mem.indexOf(u8, out, "p + ") != null);
}

test "vwl 6: relational pointer comparisons on void* and single/optional pointers use @intFromPtr" {
    const c_src =
        \\int cmp_void(void *a, void *b) {
        \\    return a > b;
        \\}
        \\int cmp_const_void(const void *a, const void *b) {
        \\    return a <= b;
        \\}
        \\int cmp_void_null(void *a) {
        \\    return a > (void *)0;
        \\}
        \\int cmp_addr(int *arr, int *p) {
        \\    return p < &arr[4];
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "@intFromPtr(a) > @intFromPtr(b)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "@intFromPtr(a) <= @intFromPtr(b)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "@intFromPtr(a) > 0") != null);
    try testing.expect(std.mem.indexOf(u8, out, "@intFromPtr(null)") == null);
    try testing.expect(std.mem.indexOf(u8, out, "@intFromPtr(p) < @intFromPtr(") != null);
}

test "vwl 7: idiomatic strlen on non-sentinel [*]u8 casts to [*:0]const u8" {
    const c_src =
        \\typedef unsigned long size_t;
        \\extern size_t strlen(const char *s);
        \\static size_t cff_len_offset(char *name, size_t idx) {
        \\    name[0] = 'a';
        \\    return strlen(name + idx);
        \\}
        \\static size_t cff_len_direct(const char *name) {
        \\    char c = name[0];
        \\    return (size_t)c + strlen(name);
        \\}
        \\size_t entry(char *buf, size_t i) {
        \\    return cff_len_offset(buf, i) + cff_len_direct(buf);
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // Must never emit bare `std.mem.len(name + idx)` when `name` is promoted to `[*]u8`.
    try testing.expect(std.mem.indexOf(u8, out, "std.mem.len(name + idx)") == null);
    try testing.expect(std.mem.indexOf(u8, out, "std.mem.len(@as([*:0]const u8, @ptrCast(name + idx)))") != null);
}

test "vwl 8: pointer casts discarding volatile insert @volatileCast" {
    const c_src =
        \\typedef struct { int buf[4]; } jmp_buf_tag;
        \\typedef jmp_buf_tag jmp_buf[1];
        \\extern int my_setjmp(jmp_buf_tag *env);
        \\extern int my_setjmp_void(void *env);
        \\struct Valid {
        \\    volatile jmp_buf jump_buffer;
        \\};
        \\int run_valid(volatile struct Valid *v) {
        \\    return my_setjmp((jmp_buf_tag *)v->jump_buffer) +
        \\           my_setjmp_void((void *)&v->jump_buffer);
        \\}
        \\int *strip_vol(volatile int *vp) {
        \\    return (int *)vp;
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const p_run = std.mem.indexOf(u8, out, "fn run_valid(") orelse return error.MissingRun;
    const p_strip = std.mem.indexOf(u8, out, "fn strip_vol(") orelse return error.MissingStrip;

    // Both `run_valid` casts and `strip_vol` must emit `@volatileCast`.
    try testing.expect(std.mem.indexOf(u8, out[p_run..p_strip], "@volatileCast(") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_strip..], "@volatileCast(") != null);
}

test "vwl 9: array-to-pointer decay emits & in struct literal initializers including forward-declared arrays" {
    const c_src =
        \\typedef struct { int a; int b; } Range;
        \\typedef struct { const Range *uni_ranges; } Script;
        \\static const Range fixed_ranges[2] = { { 1, 2 }, { 0, 0 } };
        \\static const Script s_fixed = { .uni_ranges = fixed_ranges };
        \\static const Range fwd_static[];
        \\static const Script s_fwd_static = { .uni_ranges = fwd_static };
        \\static const Range fwd_static[] = { { 3, 4 }, { 0, 0 } };
        \\extern const Range fwd_extern[];
        \\static const Script s_fwd_extern = { .uni_ranges = fwd_extern };
        \\const Range fwd_extern[] = { { 5, 6 }, { 0, 0 } };
        \\extern const Range true_extern[];
        \\static const Script s_true_extern = { .uni_ranges = true_extern };
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "&fixed_ranges") != null);
    try testing.expect(std.mem.indexOf(u8, out, "&fwd_static") != null);
    try testing.expect(std.mem.indexOf(u8, out, "&fwd_extern") != null);
    // True extern incomplete array is `@extern([*c]const Range, ...)` so must NOT take `&`.
    try testing.expect(std.mem.indexOf(u8, out, "&true_extern") == null);
    try testing.expect(std.mem.indexOf(u8, out, ".uni_ranges = true_extern") != null);
}

test "vwl 10: __builtin_va_arg lowers to @cVaArg instead of demoting function to extern" {
    const c_src =
        \\typedef __builtin_va_list va_list;
        \\int sum_va(int n, va_list ap) {
        \\    int total = 0;
        \\    for (int i = 0; i < n; i++) {
        \\        total += __builtin_va_arg(ap, int);
        \\    }
        \\    return total;
        \\}
        \\double get_double_va(va_list ap) {
        \\    return __builtin_va_arg(ap, double);
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "demoted to extern") == null);
    try testing.expect(std.mem.indexOf(u8, out, "@cVaArg(") != null);
    try testing.expect(std.mem.indexOf(u8, out, "callconv(.c)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "const std = @import(\"std\");") != null);
    // On x86_64 SysV (`va_list` is `[1]struct __va_list_tag`), `ap` parameter is
    // already a pointer to the tag struct; must NEVER take `&ap` (double pointer!).
    if (@import("builtin").cpu.arch == .x86_64 and @import("builtin").os.tag == .linux) {
        try testing.expect(std.mem.indexOf(u8, out, "@alignCast(ap)") != null);
        try testing.expect(std.mem.indexOf(u8, out, "@alignCast(&ap)") == null);
    }
}

test "vwl 11: string literals in C ternary expressions coerce to C pointer type" {
    const c_src =
        \\extern int my_printf(const char *fmt, ...);
        \\char *pick_str(int cond) {
        \\    return cond ? "a" : "bb";
        \\}
        \\char *fallback_str(char *ptr) {
        \\    return ptr ? ptr : "lit";
        \\}
        \\const char *const_pick(int cond) {
        \\    return cond ? (const char *)"short" : "much longer";
        \\}
        \\char *gnu_fallback(char *ptr) {
        \\    return ptr ?: "lit";
        \\}
        \\int log_pick(int cond) {
        \\    return my_printf("%s", cond ? "yes" : "no way");
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // Every string-literal branch in a pointer ternary must be explicitly typed
    // as `[*c]u8` / `[*c]const u8` so peer-type resolution never fails or yields `[:0]u8`.
    try testing.expect(std.mem.indexOf(u8, out, "@as([*c]u8, @constCast(\"a\"))") != null);
    try testing.expect(std.mem.indexOf(u8, out, "@as([*c]u8, @constCast(\"bb\"))") != null);
    try testing.expect(std.mem.indexOf(u8, out, "@as([*c]u8, @constCast(\"lit\"))") != null);
    try testing.expect(std.mem.indexOf(u8, out, "@as([*c]const u8, \"short\")") != null);
    try testing.expect(std.mem.indexOf(u8, out, "@as([*c]const u8, \"much longer\")") != null);
}

test "vwl 12: idiomatic struct typedef dedup applies inside translated inline macro functions" {
    const c_src =
        \\typedef struct jpeg_decompress_struct jpeg_decompress_struct;
        \\struct jpeg_decompress_struct {
        \\    int image_width;
        \\};
        \\#define GET_W(p) (((struct jpeg_decompress_struct *)(p))->image_width)
        \\typedef union MyUnion MyUnion;
        \\union MyUnion {
        \\    int a;
        \\    float b;
        \\};
        \\#define AS_U(p) ((union MyUnion *)(p))
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "pub const jpeg_decompress_struct = extern struct") != null);
    try testing.expect(std.mem.indexOf(u8, out, "struct_jpeg_decompress_struct") == null);
    try testing.expect(std.mem.indexOf(u8, out, "pub inline fn GET_W") != null);
    try testing.expect(std.mem.indexOf(u8, out, "union_MyUnion") == null);
    try testing.expect(std.mem.indexOf(u8, out, "pub inline fn AS_U") != null);
}

test "vwl r1: finding 1 - ternary and comma pointer-to-array indexing cast to many/c ptr" {
    const c_src =
        \\long *ternary_arr_end(int c) {
        \\    static long a[4];
        \\    static long b[4];
        \\    return (long *)(c ? &a : &b)[1];
        \\}
        \\long *comma_arr_end(void) {
        \\    static long a[4];
        \\    return (long *)(0, &a)[1];
        \\}
        \\long *nullable_arr_end(int c) {
        \\    static long a[4];
        \\    return (long *)(c ? &a : (long (*)[4])0)[1];
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const p_ter = std.mem.indexOf(u8, out, "fn ternary_arr_end(") orelse return error.MissingTer;
    const p_com = std.mem.indexOf(u8, out, "fn comma_arr_end(") orelse return error.MissingCom;
    const p_nul = std.mem.indexOf(u8, out, "fn nullable_arr_end(") orelse return error.MissingNul;

    try testing.expect(std.mem.indexOf(u8, out[p_ter..p_com], "[*][4]c_long") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_com..p_nul], "[*][4]c_long") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_nul..], "[*c][4]c_long") != null);
}

test "vwl r1: finding 2 - _Bool var and call cast to pointer uses @intFromBool" {
    const c_src =
        \\extern _Bool get_flag(void);
        \\void *bool_var_to_ptr(_Bool b) {
        \\    return (void *)b;
        \\}
        \\void *bool_call_to_ptr(void) {
        \\    return (void *)get_flag();
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "@ptrFromInt(@intFromBool(b))") != null);
    try testing.expect(std.mem.indexOf(u8, out, "@ptrFromInt(@intFromBool(get_flag()))") != null);
}

test "vwl r1: finding 3 - _Bool var and call in pointer arithmetic uses @intFromBool" {
    const c_src =
        \\extern _Bool get_flag(void);
        \\unsigned char *ptr_plus_bool(unsigned char *p, _Bool b) {
        \\    return p + b;
        \\}
        \\unsigned char *bool_plus_ptr(_Bool b, unsigned char *p) {
        \\    return b + p;
        \\}
        \\unsigned char *ptr_minus_bool(unsigned char *p, _Bool b) {
        \\    return p - b;
        \\}
        \\unsigned char *call_bool_plus_ptr(unsigned char *p) {
        \\    return get_flag() + p;
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "@intFromBool(b)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "@intFromBool(get_flag())") != null);
    try testing.expect(std.mem.indexOf(u8, out, "b + p") == null);
    try testing.expect(std.mem.indexOf(u8, out, "get_flag() + p") == null);
}

test "vwl r1: finding 4 - relational comparison on optional slice unwraps to @intFromPtr(s.ptr) else 0" {
    const c_src =
        \\typedef unsigned long size_t;
        \\static int cmp_opt_slice(const int *p, size_t n, const int *end) {
        \\    int acc = 0;
        \\    if (p) {
        \\        for (size_t i = 0; i < n; ++i) acc += p[i];
        \\    }
        \\    return acc + (p < end);
        \\}
        \\int caller(const int *arr, size_t n, int flag) {
        \\    return cmp_opt_slice(flag ? arr : (const int *)0, flag ? n : 0, arr + n);
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // Must never emit invalid `@intFromPtr(p)` on `?[]const c_int` or `[]const c_int`.
    if (std.mem.indexOf(u8, out, "p: ?[]const c_int") != null) {
        try testing.expect(std.mem.indexOf(u8, out, "@intFromPtr(p)") == null);
        try testing.expect(std.mem.indexOf(u8, out, ".ptr) else 0") != null);
    } else if (std.mem.indexOf(u8, out, "p: []const c_int") != null) {
        try testing.expect(std.mem.indexOf(u8, out, "@intFromPtr(p)") == null);
        try testing.expect(std.mem.indexOf(u8, out, "@intFromPtr(p.ptr)") != null);
    }
}

test "vwl r1: finding 5 - relational comparison on narrow and wide string literals uses @intFromPtr" {
    const c_src =
        \\int cmp_narrow_lits(void) {
        \\    return "abc" < "def";
        \\}
        \\int cmp_wide_lits(void) {
        \\    return L"a" < L"b";
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "@intFromPtr(@constCast(\"abc\")) < @intFromPtr(@constCast(\"def\"))") != null);
    // Wide string literals also use `@intFromPtr(...) < @intFromPtr(...)`.
    const p_wide = std.mem.indexOf(u8, out, "fn cmp_wide_lits(") orelse return error.MissingWide;
    try testing.expect(std.mem.indexOf(u8, out[p_wide..], "@intFromPtr(") != null);
}

test "vwl r1: finding 6 - explicit no-op cast preserves refined pointer kind in getExprPtrKind" {
    const c_src =
        \\typedef unsigned long size_t;
        \\extern size_t strlen(const char *s);
        \\static size_t len_explicit_same_type(const char *name, size_t idx) {
        \\    char c = name[0];
        \\    return (size_t)c + strlen((const char *)(name + idx));
        \\}
        \\size_t entry(const char *buf, size_t i) {
        \\    return len_explicit_same_type(buf, i);
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // Explicit same-type `(const char *)(name + idx)` is an explicit `.no_op` cast
    // on `name: [*]const u8`; `getExprPtrKind` must follow it so `strlen` emits
    // `std.mem.len(@as([*:0]const u8, @ptrCast(name + idx)))`, never bare `std.mem.len(name + idx)`.
    try testing.expect(std.mem.indexOf(u8, out, "std.mem.len(name + idx)") == null);
    try testing.expect(std.mem.indexOf(u8, out, "std.mem.len(@as([*:0]const u8, @ptrCast(name + idx)))") != null);
}

test "vwl r1: finding 7 - _Generic wrapping __builtin_va_arg keeps callconv(.c)" {
    const c_src =
        \\typedef __builtin_va_list va_list;
        \\int generic_va(va_list ap) {
        \\    return _Generic(0, int: __builtin_va_arg(ap, int), default: 0);
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "demoted to extern") == null);
    try testing.expect(std.mem.indexOf(u8, out, "callconv(.c)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "@cVaArg(") != null);
}

test "vwl r1: finding 8 - GNU binary conditional with string literal LHS coerces LHS to C pointer type" {
    const c_src =
        \\char *gnu_lit_lhs_ptr_rhs(char *ptr) {
        \\    return "a" ?: ptr;
        \\}
        \\char *gnu_lit_both(void) {
        \\    return "a" ?: "bb";
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const p1 = std.mem.indexOf(u8, out, "fn gnu_lit_lhs_ptr_rhs(") orelse return error.MissingP1;
    const p2 = std.mem.indexOf(u8, out, "fn gnu_lit_both(") orelse return error.MissingP2;
    try testing.expect(std.mem.indexOf(u8, out[p1..p2], "@as([*c]u8, @constCast(\"a\"))") != null);
    try testing.expect(std.mem.indexOf(u8, out[p2..], "@as([*c]u8, @constCast(\"a\"))") != null);
    try testing.expect(std.mem.indexOf(u8, out[p2..], "@as([*c]u8, @constCast(\"bb\"))") != null);
}

test "zest-34a: const-struct array-field decay preserves const in variadic, pointer, nested, 2D, and volatile accesses" {
    const c_src =
        \\extern int snprintf(char *buf, unsigned long n, const char *fmt, ...);
        \\extern int puts(const char *s);
        \\extern void take_mut(char *s);
        \\struct GenAssoc {
        \\    char type[16];
        \\    char memreader[20];
        \\};
        \\struct Outer {
        \\    struct GenAssoc inner;
        \\    struct {
        \\        char anon_buf[12];
        \\    };
        \\    char matrix[2][16];
        \\};
        \\static const struct GenAssoc assoc[] = { { "a", "b" } };
        \\static const struct Outer g_outer = { { "c", "d" }, { "e" }, { "f", "g" } };
        \\static volatile struct GenAssoc g_vol = { "v", "w" };
        \\
        \\int fmt_variadic(char *buf, unsigned long n, int i) {
        \\    return snprintf(buf, n, "%s", assoc[i].memreader);
        \\}
        \\int call_const_arg(int i) {
        \\    return puts(assoc[i].memreader);
        \\}
        \\int fmt_const_ptr(char *buf, unsigned long n, const struct GenAssoc *p) {
        \\    return snprintf(buf, n, "%s", p->memreader);
        \\}
        \\int fmt_nested_and_anon(char *buf, unsigned long n, int row) {
        \\    return snprintf(buf, n, "%s %s %s", g_outer.inner.memreader, g_outer.anon_buf, g_outer.matrix[row]);
        \\}
        \\void call_mut_discards_const(int i) {
        \\    take_mut(assoc[i].memreader);
        \\}
        \\char *explicit_cast_discards_const(int i) {
        \\    return (char *)assoc[i].memreader;
        \\}
        \\volatile char *volatile_struct_field(void) {
        \\    return g_vol.memreader;
        \\}
        \\int fmt_volatile_variadic(char *buf, unsigned long n) {
        \\    return snprintf(buf, n, "%p", g_vol.memreader);
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const p_var = std.mem.indexOf(u8, out, "fn fmt_variadic(") orelse return error.MissingFmtVariadic;
    const p_const_arg = std.mem.indexOf(u8, out, "fn call_const_arg(") orelse return error.MissingCallConstArg;
    const p_ptr = std.mem.indexOf(u8, out, "fn fmt_const_ptr(") orelse return error.MissingFmtConstPtr;
    const p_nested = std.mem.indexOf(u8, out, "fn fmt_nested_and_anon(") orelse return error.MissingFmtNested;
    const p_mut = std.mem.indexOf(u8, out, "fn call_mut_discards_const(") orelse return error.MissingCallMut;
    const p_explicit = std.mem.indexOf(u8, out, "fn explicit_cast_discards_const(") orelse return error.MissingExplicit;
    const p_vol = std.mem.indexOf(u8, out, "fn volatile_struct_field(") orelse return error.MissingVol;
    const p_vol_var = std.mem.indexOf(u8, out, "fn fmt_volatile_variadic(") orelse return error.MissingVolVar;

    // Variadic arg: must decay to `[*c]const u8`, never non-const `[*c]u8` or `@constCast`.
    try testing.expect(std.mem.indexOf(u8, out[p_var..p_const_arg], "@as([*c]const u8, @ptrCast(@alignCast(&assoc[") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_var..p_const_arg], "@as([*c]u8,") == null);
    try testing.expect(std.mem.indexOf(u8, out[p_var..p_const_arg], "@constCast") == null);

    // Regular `const char *` arg: RLS infers `[*c]const u8` directly with no non-const intermediate or `@constCast`.
    try testing.expect(std.mem.indexOf(u8, out[p_const_arg..p_ptr], "puts(@ptrCast(@alignCast(&assoc[") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_const_arg..p_ptr], "@as([*c]u8,") == null);
    try testing.expect(std.mem.indexOf(u8, out[p_const_arg..p_ptr], "@constCast") == null);

    // Const struct pointer `p->memreader`: decays to `[*c]const u8`.
    try testing.expect(std.mem.indexOf(u8, out[p_ptr..p_nested], "@as([*c]const u8, @ptrCast(@alignCast(&p") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_ptr..p_nested], "@as([*c]u8,") == null);

    // Nested struct, anonymous inner struct, and 2D array member all preserve `const`.
    try testing.expect(std.mem.indexOf(u8, out[p_nested..p_mut], "@as([*c]u8,") == null);
    try testing.expect(std.mem.indexOf(u8, out[p_nested..p_mut], "@as([*c]const u8, @ptrCast(@alignCast(&g_outer.inner.memreader)))") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_nested..p_mut], "@as([*c]const u8, @ptrCast(@alignCast(&g_outer.unnamed_0.anon_buf)))") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_nested..p_mut], "@as([*c]const u8, @ptrCast(@alignCast(&g_outer.matrix[") != null);

    // Implicit and explicit const-discarding uses must emit `@constCast` rather than invalid `@ptrCast`.
    try testing.expect(std.mem.indexOf(u8, out[p_mut..p_explicit], "@constCast(") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_explicit..p_vol], "@constCast(") != null);

    // Volatile struct member decay preserves `volatile` both via RLS return and explicit variadic `@as`.
    try testing.expect(std.mem.indexOf(u8, out[p_vol..p_vol_var], "return @ptrCast(@alignCast(&g_vol.memreader));") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_vol_var..], "@as([*c]volatile u8, @ptrCast(@alignCast(&g_vol.memreader)))") != null);

    // Non-idiomatic mode must also preserve `const` on const-struct array-field decay.
    const raw_out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = false });
    defer testing.allocator.free(raw_out);
    const p_raw_var = std.mem.indexOf(u8, raw_out, "fn fmt_variadic(") orelse return error.MissingRawFmtVariadic;
    const p_raw_const_arg = std.mem.indexOf(u8, raw_out, "fn call_const_arg(") orelse return error.MissingRawCallConstArg;
    try testing.expect(std.mem.indexOf(u8, raw_out[p_raw_var..p_raw_const_arg], "@as([*c]const u8, @ptrCast(@alignCast(&assoc[") != null);
    try testing.expect(std.mem.indexOf(u8, raw_out[p_raw_var..p_raw_const_arg], "@as([*c]u8,") == null);
}

test "zest-34a: idiomatic implicit native enum-to-bool conditions use @backingInt" {
    const c_src =
        \\typedef enum { VP8_STATUS_OK = 0, VP8_STATUS_ERR = 1 } VP8StatusCode;
        \\extern VP8StatusCode get_status(void);
        \\struct Holder { VP8StatusCode st; };
        \\
        \\int check_if(void) {
        \\    if (get_status()) return 1;
        \\    return 0;
        \\}
        \\int check_not(void) {
        \\    if (!get_status()) return 1;
        \\    return 0;
        \\}
        \\int check_double_not(void) {
        \\    if (!!get_status()) return 1;
        \\    return 0;
        \\}
        \\int check_while(void) {
        \\    int n = 0;
        \\    while (get_status()) {
        \\        n += 1;
        \\        if (n > 3) break;
        \\    }
        \\    return n;
        \\}
        \\int check_do_while(void) {
        \\    int n = 0;
        \\    do {
        \\        n += 1;
        \\    } while (get_status() && n < 3);
        \\    return n;
        \\}
        \\int check_logical_and_ternary(int x) {
        \\    int a = (get_status() && x) ? 10 : 20;
        \\    int b = get_status() ? 1 : 2;
        \\    return a + b;
        \\}
        \\int check_var_and_field(VP8StatusCode st, const struct Holder *h) {
        \\    if (st) return 1;
        \\    if (!h->st) return 2;
        \\    return 0;
        \\}
        \\int check_assign_in_if(void) {
        \\    VP8StatusCode st;
        \\    if ((st = get_status())) return 1;
        \\    return 0;
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // VP8StatusCode must remain a promoted native Zig enum.
    try testing.expect(std.mem.indexOf(u8, out, "pub const VP8StatusCode = enum(c_uint)") != null);
    // Must never compare a native Zig enum directly against `0`.
    try testing.expect(std.mem.indexOf(u8, out, "get_status() != 0") == null);
    try testing.expect(std.mem.indexOf(u8, out, "get_status() == 0") == null);
    try testing.expect(std.mem.indexOf(u8, out, "st != 0") == null);
    try testing.expect(std.mem.indexOf(u8, out, "st == 0") == null);

    const p_if = std.mem.indexOf(u8, out, "fn check_if(") orelse return error.MissingCheckIf;
    const p_not = std.mem.indexOf(u8, out, "fn check_not(") orelse return error.MissingCheckNot;
    const p_dnot = std.mem.indexOf(u8, out, "fn check_double_not(") orelse return error.MissingCheckDNot;
    const p_while = std.mem.indexOf(u8, out, "fn check_while(") orelse return error.MissingCheckWhile;
    const p_do = std.mem.indexOf(u8, out, "fn check_do_while(") orelse return error.MissingCheckDo;
    const p_log = std.mem.indexOf(u8, out, "fn check_logical_and_ternary(") orelse return error.MissingCheckLog;
    const p_var = std.mem.indexOf(u8, out, "fn check_var_and_field(") orelse return error.MissingCheckVar;
    const p_asgn = std.mem.indexOf(u8, out, "fn check_assign_in_if(") orelse return error.MissingCheckAsgn;

    try testing.expect(std.mem.indexOf(u8, out[p_if..p_not], "if (@backingInt(get_status()) != 0)") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_not..p_dnot], "if (@backingInt(get_status()) == 0)") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_dnot..p_while], "if (@backingInt(get_status()) != 0)") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_while..p_do], "while (@backingInt(get_status()) != 0)") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_do..p_log], "@backingInt(get_status()) != 0") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_log..p_var], "@backingInt(get_status()) != 0") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_var..p_asgn], "if (@backingInt(st) != 0)") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_var..p_asgn], "if (@backingInt(h.st) == 0)") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_asgn..], "@backingInt(") != null);
}

test "zest-34a: explicit enum == 0 and enum != 0 safely fall back to integer enum" {
    const c_src =
        \\typedef enum { VP8_STATUS_OK = 0, VP8_STATUS_ERR = 1 } VP8StatusCode;
        \\extern VP8StatusCode get_status(void);
        \\int check_eq_zero(void) {
        \\    if (get_status() == 0) return 0;
        \\    if (get_status() != 0) return 1;
        \\    return 2;
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // Comparing an enum directly against integer `0` disqualifies native enum lifting.
    try testing.expect(std.mem.indexOf(u8, out, "pub const VP8StatusCode = enum(") == null);
    try testing.expect(std.mem.indexOf(u8, out, "get_status() == 0") != null);
    try testing.expect(std.mem.indexOf(u8, out, "get_status() != 0") != null);
}

test "zest-34a r1: finding 1 - pointer-to-const/volatile-array types, incomplete 2D arrays, slice const guard, and mutable pointee" {
    const c_src =
        \\typedef unsigned long size_t;
        \\struct S {
        \\    char buf[20];
        \\    char matrix[2][16];
        \\};
        \\struct PtrHolder {
        \\    int *p;
        \\};
        \\static const struct S g_s = { "hello", { "r0", "r1" } };
        \\static volatile struct S g_vs = { "vol", { "v0", "v1" } };
        \\extern const char g_ext_rows[][16];
        \\extern volatile char g_ext_vol_rows[][16];
        \\
        \\const char (*get_buf_ptr(void))[20] {
        \\    return &g_s.buf;
        \\}
        \\const char (*get_matrix(void))[16] {
        \\    return g_s.matrix;
        \\}
        \\volatile char (*get_vol_buf_ptr(void))[20] {
        \\    return &g_vs.buf;
        \\}
        \\volatile char (*get_vol_matrix(void))[16] {
        \\    return g_vs.matrix;
        \\}
        \\static char read_row(const char (*row)[16]) {
        \\    return (*row)[0];
        \\}
        \\char call_read_row(void) {
        \\    return read_row(&g_s.matrix[0]);
        \\}
        \\static void fill_mut(char *p, size_t n) {
        \\    for (size_t i = 0; i < n; ++i) p[i] = 'x';
        \\}
        \\void pass_const_struct_buf_to_mut_slice_candidate(void) {
        \\    fill_mut(g_s.buf, 4);
        \\}
        \\static int sum_rows(const char (*rows)[16], size_t n) {
        \\    int acc = 0;
        \\    for (size_t i = 0; i < n; ++i) acc += rows[i][0];
        \\    return acc;
        \\}
        \\int call_sum_rows(void) {
        \\    return sum_rows(g_s.matrix, 2);
        \\}
        \\void write_thru_const_holder(const struct PtrHolder h) {
        \\    *h.p = 42;
        \\}
        \\char use_ext_rows(int i) {
        \\    return g_ext_rows[i][0] + g_ext_vol_rows[i][0];
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // Pointers to const/volatile arrays must carry `const`/`volatile` on the Zig pointer.
    try testing.expect(std.mem.indexOf(u8, out, "pub fn get_buf_ptr() [*c]const [20]u8") != null);
    try testing.expect(std.mem.indexOf(u8, out, "pub fn get_matrix() [*c]const [16]u8") != null);
    try testing.expect(std.mem.indexOf(u8, out, "pub fn get_vol_buf_ptr() [*c]volatile [20]u8") != null);
    try testing.expect(std.mem.indexOf(u8, out, "pub fn get_vol_matrix() [*c]volatile [16]u8") != null);

    // Extern incomplete 2D arrays must preserve nested element `const`/`volatile`.
    try testing.expect(std.mem.indexOf(u8, out, "pub const g_ext_rows: [*c]const [16]u8 = @extern([*c]const [16]u8,") != null);
    try testing.expect(std.mem.indexOf(u8, out, "pub const g_ext_vol_rows: [*c]volatile [16]u8 = @extern([*c]volatile [16]u8,") != null);

    // Refined single pointer and slice of const arrays must emit `*const [16]u8` and `[]const [16]u8`.
    try testing.expect(std.mem.indexOf(u8, out, "fn read_row(row: *const [16]u8)") != null);
    try testing.expect(std.mem.indexOf(u8, out, "fn sum_rows(rows: []const [16]u8)") != null);

    // Passing const-struct array field `g_s.buf` to mutable `fill_mut` must go through
    // `@constCast(...)` and never slice `&g_s.buf` directly as mutable `[]u8`.
    const p_pass = std.mem.indexOf(u8, out, "fn pass_const_struct_buf_to_mut_slice_candidate(") orelse return error.MissingPass;
    const p_sum = std.mem.indexOf(u8, out, "fn sum_rows(") orelse return error.MissingSum;
    try testing.expect(std.mem.indexOf(u8, out[p_pass..p_sum], "@constCast(") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_pass..p_sum], "g_s.buf[0..4]") == null);

    // `const struct PtrHolder` makes `h.p` a const pointer to MUTABLE `int`, so `*h.p = 42` compiles cleanly.
    const p_holder = std.mem.indexOf(u8, out, "fn write_thru_const_holder(") orelse return error.MissingHolder;
    const p_ext = std.mem.indexOf(u8, out, "fn use_ext_rows(") orelse return error.MissingExt;
    try testing.expect(std.mem.indexOf(u8, out[p_holder..p_ext], "= 42;") != null);
    try testing.expect(std.mem.indexOf(u8, out[p_holder..p_ext], "@constCast") == null);
}

test "zest-34a r1: finding 2 - signed native enum assignment and ternary in bool conditions keep concrete enum type" {
    const c_src =
        \\typedef enum { ERR_NEG = -1, ERR_OK = 0, ERR_POS = 1 } SignedStatus;
        \\
        \\int check_signed_assign(int flag) {
        \\    SignedStatus st = ERR_OK;
        \\    if ((st = ERR_OK)) return 1;
        \\    if (!(st = ERR_POS)) return 2;
        \\    if (flag ? (st = ERR_OK) : ERR_POS) return 3;
        \\    if ((st = (flag ? ERR_OK : ERR_POS))) return 4;
        \\    return 0;
        \\}
    ;

    const out = try translateSnippet(testing.allocator, c_src, .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "pub const SignedStatus = enum(c_int)") != null);
    // Must NEVER emit untyped `const tmp = .ok;` or `const tmp = .pos;` inside `@backingInt(blk: { ... })`.
    try testing.expect(std.mem.indexOf(u8, out, "const tmp = .ok;") == null);
    try testing.expect(std.mem.indexOf(u8, out, "const tmp = .pos;") == null);
    try testing.expect(std.mem.indexOf(u8, out, "const tmp = @as(SignedStatus, .ok);") != null);
    try testing.expect(std.mem.indexOf(u8, out, "const tmp = @as(SignedStatus, .pos);") != null);
    try testing.expect(std.mem.indexOf(u8, out, "const tmp = @as(SignedStatus, if (flag != 0) .ok else .pos);") != null);
}
