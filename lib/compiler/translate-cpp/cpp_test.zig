//! Unit & end-to-end runtime parity tests for the C++ -> idiomatic Zig spike.
//!
//! Covers:
//! 1. Fast pre-dumped JSON unit tests (zero subprocess overhead):
//!    - Streaming user-file / system-header filtering with Clang's stateful
//!      `LastLocFilename` compression.
//!    - Nested namespaces, `enum class`, `struct`/`class` with constructors,
//!      `const` vs mutable methods, references, destructors, RAII `defer`.
//!    - Graceful `// TODO(...)` emission for C++ exceptions (`try`/`catch`/`throw`)
//!      and pure virtual methods.
//! 2. Live `zig c++ -Xclang -ast-dump=json` -> Zig translation + `std.zig.Ast`
//!    zero-syntax-error verification.
//! 3. Full end-to-end runtime parity test: compiles & executes a realistic
//!    multi-feature C++20 program with `zig c++`, translates it to Zig with
//!    `CppTranslator`, compiles & executes the generated Zig with `zig test`,
//!    and proves bit-for-bit identical runtime results (including RAII `defer`
//!    destructor side effects).

const std = @import("std");
const testing = std.testing;
const Io = std.Io;
const ClangAst = @import("ClangAst.zig");
const CppTranslator = @import("CppTranslator.zig");
const main_cli = @import("main.zig");

test "streaming JSON filter skips implicit decls and system headers while preserving stateful file inheritance" {
    const synthetic_json =
        \\{
        \\  "id": "0x1",
        \\  "kind": "TranslationUnitDecl",
        \\  "inner": [
        \\    {
        \\      "id": "0x2",
        \\      "kind": "TypedefDecl",
        \\      "isImplicit": true,
        \\      "name": "__int128_t",
        \\      "type": { "qualType": "__int128" }
        \\    },
        \\    {
        \\      "id": "0x3",
        \\      "kind": "FunctionDecl",
        \\      "loc": { "file": "/usr/include/math.h", "line": 10 },
        \\      "name": "sin",
        \\      "type": { "qualType": "double (double)" }
        \\    },
        \\    {
        \\      "id": "0x4",
        \\      "kind": "FunctionDecl",
        \\      "loc": { "line": 12 },
        \\      "name": "cos",
        \\      "type": { "qualType": "double (double)" }
        \\    },
        \\    {
        \\      "id": "0x5",
        \\      "kind": "FunctionDecl",
        \\      "loc": { "file": "/proj/foo.cpp", "line": 1 },
        \\      "name": "user_fn_1",
        \\      "type": { "qualType": "int ()" },
        \\      "inner": [
        \\        { "id": "0x6", "kind": "CompoundStmt", "inner": [
        \\          { "id": "0x7", "kind": "ReturnStmt", "inner": [
        \\            { "id": "0x8", "kind": "IntegerLiteral", "type": { "qualType": "int" }, "value": "7" }
        \\          ]}
        \\        ]}
        \\      ]
        \\    },
        \\    {
        \\      "id": "0x9",
        \\      "kind": "FunctionDecl",
        \\      "loc": { "line": 2 },
        \\      "name": "user_fn_2",
        \\      "type": { "qualType": "int ()" },
        \\      "inner": [
        \\        { "id": "0xa", "kind": "CompoundStmt", "inner": [
        \\          { "id": "0xb", "kind": "ReturnStmt", "inner": [
        \\            { "id": "0xc", "kind": "IntegerLiteral", "type": { "qualType": "int" }, "value": "9" }
        \\          ]}
        \\        ]}
        \\      ]
        \\    }
        \\  ]
        \\}
    ;

    var parsed = try ClangAst.extractUserDecls(testing.allocator, synthetic_json, .{
        .source_file = "/proj/foo.cpp",
    });
    defer parsed.deinit();

    try testing.expectEqual(@as(usize, 2), parsed.decls.len);
    try testing.expectEqualStrings("user_fn_1", ClangAst.getStr(parsed.decls[0], "name").?);
    try testing.expectEqualStrings("user_fn_2", ClangAst.getStr(parsed.decls[1], "name").?);

    const res = try CppTranslator.translateDecls(testing.allocator, parsed.decls, .{});
    defer testing.allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub fn user_fn_1() i32") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub fn user_fn_2() i32") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "sin") == null);
    try testing.expect(std.mem.find(u8, res.zig_source, "__int128_t") == null);
}

test "pre-dumped JSON: nested namespaces, enum class, and graceful try/catch TODO" {
    const synthetic_json =
        \\{
        \\  "id": "0x1",
        \\  "kind": "TranslationUnitDecl",
        \\  "inner": [
        \\    {
        \\      "id": "0x10",
        \\      "kind": "NamespaceDecl",
        \\      "name": "outer",
        \\      "inner": [
        \\        {
        \\          "id": "0x11",
        \\          "kind": "NamespaceDecl",
        \\          "name": "inner",
        \\          "inner": [
        \\            {
        \\              "id": "0x12",
        \\              "kind": "EnumDecl",
        \\              "name": "Status",
        \\              "scopedEnumTag": "class",
        \\              "fixedUnderlyingType": { "qualType": "int32_t" },
        \\              "inner": [
        \\                {
        \\                  "id": "0x13",
        \\                  "kind": "EnumConstantDecl",
        \\                  "name": "Ok",
        \\                  "inner": [{ "id": "0x14", "kind": "ConstantExpr", "value": "0" }]
        \\                },
        \\                {
        \\                  "id": "0x15",
        \\                  "kind": "EnumConstantDecl",
        \\                  "name": "Err",
        \\                  "inner": [{ "id": "0x16", "kind": "ConstantExpr", "value": "-1" }]
        \\                }
        \\              ]
        \\            },
        \\            {
        \\              "id": "0x17",
        \\              "kind": "FunctionDecl",
        \\              "name": "risky",
        \\              "type": { "qualType": "void (bool)" },
        \\              "inner": [
        \\                { "id": "0x18", "kind": "ParmVarDecl", "name": "fail", "isUsed": true, "type": { "qualType": "bool" } },
        \\                { "id": "0x19", "kind": "CompoundStmt", "inner": [
        \\                  { "id": "0x1a", "kind": "CXXTryStmt", "inner": [
        \\                    { "id": "0x1b", "kind": "CompoundStmt", "inner": [
        \\                      { "id": "0x1c", "kind": "IfStmt", "inner": [
        \\                        { "id": "0x1d", "kind": "DeclRefExpr", "type": { "qualType": "bool" }, "referencedDecl": { "id": "0x18", "name": "fail" } },
        \\                        { "id": "0x1e", "kind": "CXXThrowExpr", "type": { "qualType": "void" } }
        \\                      ]}
        \\                    ]}
        \\                  ]}
        \\                ]}
        \\              ]
        \\            }
        \\          ]
        \\        }
        \\      ]
        \\    }
        \\  ]
        \\}
    ;

    const res = try CppTranslator.translateJson(testing.allocator, synthetic_json, .{}, .{});
    defer testing.allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const outer = struct {") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const inner = struct {") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const Status = enum(i32) {") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "ok = 0,") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "err = -1,") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "TODO(exceptions)") != null);
}

test "end-to-end C++20 -> idiomatic Zig translation & bit-for-bit runtime parity" {
    const allocator = testing.allocator;
    const io = testing.io;

    const work_dir = "/tmp/zest-cpp-parity-test";
    try Io.Dir.cwd().createDirPath(io, work_dir);

    const cpp_path = work_dir ++ "/sample.cpp";
    const cpp_main_path = work_dir ++ "/sample_main.cpp";
    const cpp_bin_path = work_dir ++ "/sample_cpp_bin";
    const zig_gen_path = work_dir ++ "/sample_gen.zig";
    const zig_harness_path = work_dir ++ "/sample_parity_test.zig";

    // Realistic multi-feature C++20 sample covering:
    // - Nested namespaces
    // - `enum class Status : int` + `switch`
    // - `Vec2` struct with ctor initializer list, `const` method taking `const Vec2&`, mutable method
    // - `Accumulator` class with ctor, out-of-line method, destructor (RAII `defer acc.deinit()`)
    // - Overloaded functions `add(int, int)` and `add(double, double)`
    // - Instantiated function template `clamp_val<int>` and `clamp_val<float>`
    // - Instantiated class template `Box<int>`
    // - `std::span<const int>` -> `[]const i32` + `for (0..xs.len) |i|`
    // - `auto`, `nullptr`, `bool`, `static_cast<int>`
    const sample_cpp =
        \\namespace std {
        \\    template <typename T>
        \\    struct span {
        \\        T* ptr;
        \\        unsigned long len;
        \\        unsigned long size() const { return len; }
        \\        T& operator[](unsigned long i) const { return ptr[i]; }
        \\    };
        \\    struct string_view {
        \\        const char* ptr;
        \\        unsigned long len;
        \\        unsigned long size() const { return len; }
        \\    };
        \\    template <typename T, unsigned long N>
        \\    struct array {
        \\        T data[N];
        \\    };
        \\}
        \\
        \\namespace geom {
        \\namespace detail {
        \\    inline int double_it(int x) { return x * 2; }
        \\}
        \\
        \\enum class Status : int {
        \\    Ok = 0,
        \\    Warn = 1,
        \\    Err = -1,
        \\};
        \\
        \\int status_score(Status s) {
        \\    switch (s) {
        \\        case Status::Ok: return 100;
        \\        case Status::Warn: return 50;
        \\        case Status::Err: return -10;
        \\        default: return 0;
        \\    }
        \\}
        \\
        \\struct Vec2 {
        \\    float x;
        \\    float y;
        \\
        \\    Vec2(float x_, float y_) : x(x_), y(y_) {}
        \\
        \\    float dot(const Vec2& other) const {
        \\        return x * other.x + y * other.y;
        \\    }
        \\
        \\    void scale(float factor) {
        \\        x *= factor;
        \\        y *= factor;
        \\    }
        \\};
        \\
        \\class Accumulator {
        \\public:
        \\    int total;
        \\    int* cleanup_counter;
        \\
        \\    Accumulator(int initial, int* counter) : total(initial), cleanup_counter(counter) {}
        \\    ~Accumulator() {
        \\        if (cleanup_counter != nullptr) {
        \\            *cleanup_counter += 1;
        \\        }
        \\    }
        \\
        \\    void add(int v);
        \\    int value() const { return total; }
        \\};
        \\
        \\void Accumulator::add(int v) {
        \\    this->total += v;
        \\}
        \\
        \\int add(int a, int b) { return a + b; }
        \\double add(double a, double b) { return a + b; }
        \\
        \\template <typename T>
        \\T clamp_val(T v, T lo, T hi) {
        \\    if (v < lo) return lo;
        \\    if (v > hi) return hi;
        \\    return v;
        \\}
        \\
        \\template <typename T>
        \\struct Box {
        \\    T value;
        \\    Box(T v) : value(v) {}
        \\    T get() const { return value; }
        \\};
        \\
        \\int sum_span(std::span<const int> xs) {
        \\    int s = 0;
        \\    for (unsigned long i = 0; i < xs.size(); ++i) {
        \\        s += xs[i];
        \\    }
        \\    return s;
        \\}
        \\
        \\int run_scenario(int* counter, std::span<const int> xs) {
        \\    Accumulator acc(10, counter);
        \\    acc.add(clamp_val<int>(50, 0, 20));
        \\    Box<int> bx(7);
        \\    auto x = add(1, 2);
        \\    auto y = add(1.5, 2.5);
        \\    float f = clamp_val<float>(3.5f, 0.0f, 2.0f);
        \\    Vec2 a(1.0f, 2.0f);
        \\    Vec2 b(3.0f, 4.0f);
        \\    a.scale(2.0f);
        \\    float d = a.dot(b);
        \\    int sc = status_score(Status::Ok) + status_score(Status::Err);
        \\    int sp = sum_span(xs);
        \\    return acc.value() + bx.get() + detail::double_it(x) +
        \\           static_cast<int>(y) + static_cast<int>(f) +
        \\           static_cast<int>(d) + sc + sp;
        \\}
        \\}
        \\
    ;

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = sample_cpp });

    // 1. Dump Clang AST JSON and translate to idiomatic Zig.
    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{});
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);

    // Verify idiomatic Zig patterns are present in the output!
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const geom = struct {") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const detail = struct {") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const Status = enum(i32) {") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub fn dot(self: *const Self, other: *const Vec2) f32") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub fn scale(self: *Self, factor: f32) void") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub fn deinit(self: *Self) void") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "defer acc.deinit();") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub fn sum_span(xs: []const i32) i32") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "for (0..xs.len) |i|") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "clamp_val_i32") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "clamp_val_f32") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "Box_i32") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "add_2") != null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });

    // 2. Compile & run C++ ground truth binary via `zig c++`.
    const cpp_main =
        \\#include <cstdio>
        \\#include "sample.cpp"
        \\int main() {
        \\    int counter = 0;
        \\    const int data[4] = { 3, 5, 7, 11 };
        \\    std::span<const int> xs{ data, 4 };
        \\    int res = geom::run_scenario(&counter, xs);
        \\    std::printf("%d %d\n", res, counter);
        \\    return 0;
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_main_path, .data = cpp_main });

    const cc_res = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "c++", "-std=c++20", "-I", work_dir, cpp_main_path, "-o", cpp_bin_path },
    });
    defer allocator.free(cc_res.stdout);
    defer allocator.free(cc_res.stderr);
    if (cc_res.term != .exited or cc_res.term.exited != 0) {
        std.debug.print("zig c++ failed:\n{s}\n", .{cc_res.stderr});
        return error.CppCompileFailed;
    }

    const cpp_run = try std.process.run(allocator, io, .{
        .argv = &.{cpp_bin_path},
    });
    defer allocator.free(cpp_run.stdout);
    defer allocator.free(cpp_run.stderr);
    try testing.expectEqual(@as(u8, 0), cpp_run.term.exited);

    // 3. Compile & run generated Zig via `zig test`, asserting bit-for-bit match!
    const expected_line = std.mem.trim(u8, cpp_run.stdout, " \t\r\n");
    var it = std.mem.splitScalar(u8, expected_line, ' ');
    const cpp_val = try std.fmt.parseInt(i32, it.next().?, 10);
    const cpp_dtor_count = try std.fmt.parseInt(i32, it.next().?, 10);
    try testing.expectEqual(@as(i32, 1), cpp_dtor_count);

    const zig_harness = try allocator.print(
        \\const std = @import("std");
        \\const gen = @import("sample_gen.zig");
        \\
        \\test "runtime parity with C++20 ground truth" {{
        \\    var counter: i32 = 0;
        \\    const data = [_]i32{{ 3, 5, 7, 11 }};
        \\    const actual = gen.geom.run_scenario(&counter, &data);
        \\    try std.testing.expectEqual(@as(i32, {d}), actual);
        \\    try std.testing.expectEqual(@as(i32, {d}), counter);
        \\}}
        \\
    , .{ cpp_val, cpp_dtor_count });
    defer allocator.free(zig_harness);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_harness_path, .data = zig_harness });

    const zig_test_res = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", zig_harness_path },
    });
    defer allocator.free(zig_test_res.stdout);
    defer allocator.free(zig_test_res.stderr);
    if (zig_test_res.term != .exited or zig_test_res.term.exited != 0) {
        std.debug.print("Generated Zig failed to compile/pass parity test!\n--- GENERATED ZIG ---\n{s}\n--- ZIG TEST STDERR ---\n{s}\n", .{
            res.zig_source,
            zig_test_res.stderr,
        });
        return error.ZigParityFailed;
    }
}

test "mutable reference auto-deref, STL string_view/array, sizeof, and casts" {
    const allocator = testing.allocator;
    const io = testing.io;

    const work_dir = "/tmp/zest-cpp-parity-test";
    try Io.Dir.cwd().createDirPath(io, work_dir);
    const cpp_path = work_dir ++ "/refs_and_stl.cpp";
    const zig_gen_path = work_dir ++ "/refs_and_stl_gen.zig";
    const zig_harness_path = work_dir ++ "/refs_and_stl_test.zig";

    const src =
        \\namespace std {
        \\    struct string_view {
        \\        const char* ptr;
        \\        unsigned long len;
        \\        unsigned long size() const { return len; }
        \\        bool empty() const { return len == 0; }
        \\    };
        \\    template <typename T, unsigned long N>
        \\    struct array {
        \\        T data[N];
        \\        unsigned long size() const { return N; }
        \\        T& operator[](unsigned long i) { return data[i]; }
        \\    };
        \\}
        \\
        \\void bump(int& x, int delta) {
        \\    x += delta;
        \\}
        \\
        \\int bump_twice(int start) {
        \\    int v = start;
        \\    bump(v, 3);
        \\    bump(v, 4);
        \\    return v + static_cast<int>(sizeof(double));
        \\}
        \\
        \\unsigned long view_len(std::string_view sv) {
        \\    return sv.empty() ? 0 : sv.size();
        \\}
        \\
        \\int sum_arr3(std::array<int, 3> a) {
        \\    return a[0] + a[1] + a[2];
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{ .source_path = cpp_path });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{ .source_file = cpp_path }, .{});
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub fn bump(x: *i32, delta: i32) void") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "x.* += delta;") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "bump(&v, 3);") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "@sizeOf(f64)") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub fn view_len(sv: []const u8) usize") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub fn sum_arr3(a: [3]i32) i32") != null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });

    const harness =
        \\const std = @import("std");
        \\const gen = @import("refs_and_stl_gen.zig");
        \\
        \\test "refs and lifted STL runtime parity" {
        \\    try std.testing.expectEqual(@as(i32, 10 + 3 + 4 + 8), gen.bump_twice(10));
        \\    try std.testing.expectEqual(@as(usize, 5), gen.view_len("hello"));
        \\    try std.testing.expectEqual(@as(usize, 0), gen.view_len(""));
        \\    try std.testing.expectEqual(@as(i32, 60), gen.sum_arr3(.{ 10, 20, 30 }));
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_harness_path, .data = harness });

    const zig_test_res = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", zig_harness_path },
    });
    defer allocator.free(zig_test_res.stdout);
    defer allocator.free(zig_test_res.stderr);
    if (zig_test_res.term != .exited or zig_test_res.term.exited != 0) {
        std.debug.print("refs_and_stl generated Zig failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            zig_test_res.stderr,
        });
        return error.ZigParityFailed;
    }
}

test "comment preservation: doc comments, regular comments, statement safety, zero duplicates" {
    const allocator = testing.allocator;
    const io = testing.io;

    const work_dir = "/tmp/zest-cpp-parity-test";
    try Io.Dir.cwd().createDirPath(io, work_dir);
    const cpp_path = work_dir ++ "/comments_sample.cpp";

    const src =
        \\/// Mode for computation.
        \\enum class Mode : int {
        \\    /// Fast path.
        \\    Fast = 0,
        \\    /*! Accurate path. */
        \\    Accurate = 1,
        \\};
        \\
        \\/**
        \\ * A 2D point with doc comments.
        \\ */
        \\struct Point {
        \\    /// X coordinate.
        \\    double x;
        \\    /* Regular field comment */
        \\    double y;
        \\
        \\    /// Computes squared norm.
        \\    double norm2() const;
        \\};
        \\
        \\// Out-of-line method implementation comment.
        \\double Point::norm2() const {
        \\    /// Doc-style comment before a statement MUST become regular `//`!
        \\    double a = x * x, b = y * y; // trailing comment must not bleed
        \\    /* Regular block comment before return */
        \\    return a + b;
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{ .source_path = cpp_path });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{
        .io = io,
        .preserve_comments = true,
    });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    // Lazy `std` import: this file never touches `std`, so `const std = @import("std");` must NOT appear!
    try testing.expect(std.mem.find(u8, res.zig_source, "const std = @import(\"std\");") == null);
    // Doc comments on decls, fields, enum variants -> `///`
    try testing.expect(std.mem.find(u8, res.zig_source, "/// Mode for computation.") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "/// Fast path.") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "/// Accurate path.") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "/// A 2D point with doc comments.") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "/// X coordinate.") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "// Regular field comment") != null);
    // Statement comment converted from `///` -> `//` (never `///` on a statement!)
    try testing.expect(std.mem.find(u8, res.zig_source, "// Doc-style comment before a statement MUST become regular `//`!") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "/// Doc-style comment before a statement") == null);
    try testing.expect(std.mem.find(u8, res.zig_source, "// Regular block comment before return") != null);
    // Zero duplicate comments (multi-var DeclStmt `double a = ..., b = ...;`)
    const first_pos = std.mem.find(u8, res.zig_source, "Doc-style comment before a statement").?;
    try testing.expect(std.mem.findPos(u8, res.zig_source, first_pos + 1, "Doc-style comment before a statement") == null);
    // Trailing comment must NOT bleed onto the next statement
    try testing.expect(std.mem.find(u8, res.zig_source, "trailing comment must not bleed") == null);
}

test "virtual abstract interface and derived subclasses -> Zig VTable runtime parity" {
    const allocator = testing.allocator;
    const io = testing.io;

    const work_dir = "/tmp/zest-cpp-parity-test";
    try Io.Dir.cwd().createDirPath(io, work_dir);
    const cpp_path = work_dir ++ "/vtable_shapes.cpp";
    const cpp_main_path = work_dir ++ "/vtable_shapes_main.cpp";
    const cpp_bin_path = work_dir ++ "/vtable_shapes_bin";
    const zig_gen_path = work_dir ++ "/vtable_shapes_gen.zig";
    const zig_harness_path = work_dir ++ "/vtable_shapes_test.zig";

    const src =
        \\/// Abstract geometric shape interface.
        \\class Shape {
        \\public:
        \\    virtual double area() const = 0;
        \\    virtual void scale(double factor) = 0;
        \\    virtual ~Shape() {}
        \\};
        \\
        \\class Rect : public Shape {
        \\public:
        \\    double w;
        \\    double h;
        \\    Rect(double w_, double h_) : w(w_), h(h_) {}
        \\    double area() const override { return w * h; }
        \\    void scale(double factor) override {
        \\        w *= factor;
        \\        h *= factor;
        \\    }
        \\};
        \\
        \\class Triangle : public Shape {
        \\public:
        \\    double base;
        \\    double height;
        \\    Triangle(double b, double h) : base(b), height(h) {}
        \\    double area() const override { return 0.5 * base * height; }
        \\    void scale(double factor) override {
        \\        base *= factor;
        \\        height *= factor;
        \\    }
        \\};
        \\
        \\double scale_and_measure(Shape* s, double factor) {
        \\    s->scale(factor);
        \\    return s->area();
        \\}
        \\
        \\double sum_areas(const Shape& a, const Shape& b) {
        \\    return a.area() + b.area();
        \\}
        \\
        \\double run_vtable_test() {
        \\    Rect r(3.0, 4.0);
        \\    Triangle t(6.0, 2.0);
        \\    double a1 = scale_and_measure(&r, 2.0);
        \\    double a2 = scale_and_measure(&t, 3.0);
        \\    return a1 + a2 + sum_areas(r, t);
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{ .source_path = cpp_path });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{ .source_file = cpp_path }, .{
        .io = io,
        .preserve_comments = true,
    });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const VTable = struct {") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub fn asShape(") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "/// Abstract geometric shape interface.") != null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });

    const cpp_main =
        \\#include <cstdio>
        \\#include "vtable_shapes.cpp"
        \\int main() {
        \\    std::printf("%.17g\n", run_vtable_test());
        \\    return 0;
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_main_path, .data = cpp_main });

    const cc_res = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "c++", "-std=c++20", "-I", work_dir, cpp_main_path, "-o", cpp_bin_path },
    });
    defer allocator.free(cc_res.stdout);
    defer allocator.free(cc_res.stderr);
    try testing.expectEqual(@as(u8, 0), cc_res.term.exited);

    const cpp_run = try std.process.run(allocator, io, .{ .argv = &.{cpp_bin_path} });
    defer allocator.free(cpp_run.stdout);
    defer allocator.free(cpp_run.stderr);
    const expected = try std.fmt.parseFloat(f64, std.mem.trim(u8, cpp_run.stdout, " \t\r\n"));

    const harness = try allocator.print(
        \\const std = @import("std");
        \\const gen = @import("vtable_shapes_gen.zig");
        \\
        \\test "vtable runtime parity" {{
        \\    try std.testing.expectEqual(@as(f64, {d}), gen.run_vtable_test());
        \\}}
        \\
    , .{expected});
    defer allocator.free(harness);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_harness_path, .data = harness });

    const zig_res = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", zig_harness_path },
    });
    defer allocator.free(zig_res.stdout);
    defer allocator.free(zig_res.stderr);
    if (zig_res.term != .exited or zig_res.term.exited != 0) {
        std.debug.print("vtable generated Zig failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            zig_res.stderr,
        });
        return error.ZigParityFailed;
    }
}

test "new/delete, std shadowing guard, C math/memcpy lifting, and modern C++20 STL/range-for/ops/lambdas parity" {
    const allocator = testing.allocator;
    const io = testing.io;

    const work_dir = "/tmp/zest-cpp-parity-test";
    try Io.Dir.cwd().createDirPath(io, work_dir);
    const cpp_path = work_dir ++ "/modern_cpp20.cpp";
    const cpp_main_path = work_dir ++ "/modern_cpp20_main.cpp";
    const cpp_bin_path = work_dir ++ "/modern_cpp20_bin";
    const zig_gen_path = work_dir ++ "/modern_cpp20_gen.zig";
    const zig_harness_path = work_dir ++ "/modern_cpp20_test.zig";

    const src =
        \\#include <math.h>
        \\#include <string.h>
        \\
        \\namespace std {
        \\    struct nullopt_t {};
        \\    inline constexpr nullopt_t nullopt{};
        \\
        \\    template <typename T>
        \\    class optional {
        \\        bool engaged;
        \\        T val;
        \\    public:
        \\        optional() : engaged(false), val{} {}
        \\        optional(nullopt_t) : engaged(false), val{} {}
        \\        optional(T v) : engaged(true), val(v) {}
        \\        bool has_value() const { return engaged; }
        \\        T value() const { return val; }
        \\        T value_or(T d) const { return engaged ? val : d; }
        \\    };
        \\
        \\    template <typename T>
        \\    class vector {
        \\        T buf[64];
        \\        unsigned long len;
        \\    public:
        \\        vector() : len(0) {}
        \\        void push_back(T v) { buf[len++] = v; }
        \\        unsigned long size() const { return len; }
        \\        bool empty() const { return len == 0; }
        \\        void clear() { len = 0; }
        \\        T* data() { return buf; }
        \\        T& operator[](unsigned long i) { return buf[i]; }
        \\        const T& operator[](unsigned long i) const { return buf[i]; }
        \\        T* begin() { return buf; }
        \\        T* end() { return buf + len; }
        \\        const T* begin() const { return buf; }
        \\        const T* end() const { return buf + len; }
        \\    };
        \\}
        \\
        \\struct Vec2i {
        \\    int x;
        \\    int y;
        \\    Vec2i operator+(const Vec2i& o) const { return Vec2i{ x + o.x, y + o.y }; }
        \\    bool operator==(const Vec2i& o) const { return x == o.x && y == o.y; }
        \\    int operator[](int idx) const { return idx == 0 ? x : y; }
        \\};
        \\
        \\Vec2i operator-(const Vec2i& a, const Vec2i& b) {
        \\    return Vec2i{ a.x - b.x, a.y - b.y };
        \\}
        \\
        \\std::optional<int> find_positive(const std::vector<int>& xs) {
        \\    for (int v : xs) {
        \\        if (v > 0) return v;
        \\    }
        \\    return std::nullopt;
        \\}
        \\
        \\double test_heap_and_math(int n) {
        \\    double* a = new double[n];
        \\    double* b = new double[n];
        \\    int* bonus = new int(7);
        \\    for (int i = 0; i < n; ++i) {
        \\        a[i] = static_cast<double>(i - 2);
        \\    }
        \\    memcpy(b, a, sizeof(double) * n);
        \\    // Local named `std` must not shadow `@import("std")`!
        \\    double std = 0.0;
        \\    for (int i = 0; i < n; ++i) {
        \\        std += fabs(b[i]);
        \\    }
        \\    double res = sqrt(std) + static_cast<double>(*bonus);
        \\    delete[] a;
        \\    delete[] b;
        \\    delete bonus;
        \\    return res;
        \\}
        \\
        \\int run_modern_test() {
        \\    std::vector<int> v;
        \\    v.push_back(-5);
        \\    v.push_back(10);
        \\    v.push_back(20);
        \\    // Mutable range-for doubling every element
        \\    for (int& elem : v) {
        \\        elem *= 2;
        \\    }
        \\    auto found = find_positive(v);
        \\    std::optional<int> missing = std::nullopt;
        \\    int opt_sum = (found.has_value() ? found.value() : 0) + missing.value_or(3);
        \\
        \\    Vec2i p{ 4, 9 };
        \\    Vec2i q{ 1, 2 };
        \\    Vec2i s = p + q;
        \\    Vec2i d = s - q;
        \\    int eq_bonus = (d == p) ? 100 : 0;
        \\
        \\    int base = 5;
        \\    int acc = 0;
        \\    auto add_base = [base](int x) { return x + base; };
        \\    auto accum = [&acc](int x) { acc += x; };
        \\    auto mul = [](int x, int y) { return x * y; };
        \\    accum(add_base(s[0]));
        \\    accum(mul(s[1], 2));
        \\
        \\    int vec_sum = 0;
        \\    for (unsigned long i = 0; i < v.size(); ++i) {
        \\        vec_sum += v[i];
        \\    }
        \\    return opt_sum + eq_bonus + acc + vec_sum + static_cast<int>(test_heap_and_math(5) * 100.0);
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{ .source_path = cpp_path });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{ .source_file = cpp_path }, .{
        .io = io,
        .preserve_comments = true,
    });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try testing.expect(std.mem.find(u8, res.zig_source, "@abs(") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "@sqrt(") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "@memcpy(") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "std.ArrayListUnmanaged(i32)") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "?i32") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "std.heap.c_allocator.alloc") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "std.heap.c_allocator.free") != null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });

    const cpp_main =
        \\#include <cstdio>
        \\#include "modern_cpp20.cpp"
        \\int main() {
        \\    std::printf("%d\n", run_modern_test());
        \\    return 0;
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_main_path, .data = cpp_main });

    const cc_res = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "c++", "-std=c++20", "-I", work_dir, cpp_main_path, "-o", cpp_bin_path },
    });
    defer allocator.free(cc_res.stdout);
    defer allocator.free(cc_res.stderr);
    if (cc_res.term != .exited or cc_res.term.exited != 0) {
        std.debug.print("modern_cpp20 zig c++ failed:\n{s}\n", .{cc_res.stderr});
        return error.CppCompileFailed;
    }

    const cpp_run = try std.process.run(allocator, io, .{ .argv = &.{cpp_bin_path} });
    defer allocator.free(cpp_run.stdout);
    defer allocator.free(cpp_run.stderr);
    const expected = try std.fmt.parseInt(i32, std.mem.trim(u8, cpp_run.stdout, " \t\r\n"), 10);

    const harness = try allocator.print(
        \\const std = @import("std");
        \\const gen = @import("modern_cpp20_gen.zig");
        \\
        \\test "modern C++20 runtime parity" {{
        \\    try std.testing.expectEqual(@as(i32, {d}), gen.run_modern_test());
        \\}}
        \\
    , .{expected});
    defer allocator.free(harness);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_harness_path, .data = harness });

    const zig_res = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_harness_path },
    });
    defer allocator.free(zig_res.stdout);
    defer allocator.free(zig_res.stderr);
    if (zig_res.term != .exited or zig_res.term.exited != 0) {
        std.debug.print("modern_cpp20 generated Zig failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            zig_res.stderr,
        });
        return error.ZigParityFailed;
    }
}

test "real-world C/C++ idioms: typedef struct, POD init, chained assign, tab-in-comment sanitization" {
    const allocator = testing.allocator;
    const io = testing.io;

    const work_dir = "/tmp/zest-cpp-parity-test";
    try Io.Dir.cwd().createDirPath(io, work_dir);
    const cpp_path = work_dir ++ "/c_idioms.cpp";
    const zig_gen_path = work_dir ++ "/c_idioms_gen.zig";
    const zig_harness_path = work_dir ++ "/c_idioms_test.zig";

    const src =
        "typedef struct {\n" ++
        "    int a;\n" ++
        "    int b;\n" ++
        "} Pair;\n" ++
        "\n" ++
        "// Comment containing a\ttab character must be sanitized for Zig.\n" ++
        "int test_c_idioms(int v) {\n" ++
        "    Pair p;\n" ++
        "    p.a = p.b = v + 1;\n" ++
        "    int x = 0, y = 0;\n" ++
        "    x = y = p.a + p.b;\n" ++
        "    return x + y;\n" ++
        "}\n";
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{ .source_path = cpp_path });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{ .source_file = cpp_path }, .{
        .io = io,
        .preserve_comments = true,
    });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const Pair = struct {") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "Comment containing a tab character") != null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });

    const harness =
        \\const std = @import("std");
        \\const gen = @import("c_idioms_gen.zig");
        \\
        \\test "c idioms parity" {
        \\    try std.testing.expectEqual(@as(i32, 20), gen.test_c_idioms(4));
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_harness_path, .data = harness });

    const zig_res = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", zig_harness_path },
    });
    defer allocator.free(zig_res.stdout);
    defer allocator.free(zig_res.stderr);
    if (zig_res.term != .exited or zig_res.term.exited != 0) {
        std.debug.print("c_idioms generated Zig failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            zig_res.stderr,
        });
        return error.ZigParityFailed;
    }
}

test "adversarial R1 (1.1, 1.2): tricky block comments, pointer-star comments, forward decl doc comments" {
    const allocator = testing.allocator;
    const io = testing.io;

    const work_dir = "/tmp/zest-cpp-parity-test";
    try Io.Dir.cwd().createDirPath(io, work_dir);
    const cpp_path = work_dir ++ "/r1_comments.cpp";

    const src =
        \\/// Forward declaration doc comment.
        \\int compute_with_fwd(int x);
        \\
        \\/* Note: /* inner open delimiter */
        \\int a_fn() {
        \\    /* *ptr = 5; */
        \\    int v = 1;
        \\    /*/
        \\    slash-star-slash comment
        \\    */
        \\    return v;
        \\}
        \\
        \\// Definition comment.
        \\int compute_with_fwd(int x) {
        \\    return x + 1;
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{ .source_path = cpp_path });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{ .source_file = cpp_path }, .{
        .io = io,
        .preserve_comments = true,
    });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try testing.expect(std.mem.find(u8, res.zig_source, "/// Forward declaration doc comment.") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "// Definition comment.") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "// Note: /* inner open delimiter") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "// *ptr = 5;") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "// slash-star-slash comment") != null);
}

test "adversarial R1 (2.1, 2.2, 2.3): VTable ctx param, cross-ns, multi-interface, null/this/deref parity" {
    const allocator = testing.allocator;
    const io = testing.io;

    const work_dir = "/tmp/zest-cpp-parity-test";
    try Io.Dir.cwd().createDirPath(io, work_dir);
    const cpp_path = work_dir ++ "/r1_vtable.cpp";
    const cpp_main_path = work_dir ++ "/r1_vtable_main.cpp";
    const cpp_bin_path = work_dir ++ "/r1_vtable_bin";
    const zig_gen_path = work_dir ++ "/r1_vtable_gen.zig";
    const zig_harness_path = work_dir ++ "/r1_vtable_test.zig";

    const src =
        \\namespace iface {
        \\    class IRead {
        \\    public:
        \\        virtual int read(int ctx) const = 0;
        \\        virtual ~IRead() {}
        \\    };
        \\    class IWrite {
        \\    public:
        \\        virtual void write(int ctx) = 0;
        \\        virtual ~IWrite() {}
        \\    };
        \\    class IMixed {
        \\    public:
        \\        virtual int get() const = 0;
        \\        virtual void bump(int d) = 0;
        \\        virtual ~IMixed() {}
        \\    };
        \\}
        \\
        \\namespace impl {
        \\    int read_from(const iface::IRead& r, int k) { return r.read(k); }
        \\    int read_opt(iface::IRead* r, int k) {
        \\        if (r == nullptr) return -1;
        \\        return read_from(*r, k);
        \\    }
        \\    int inspect_mixed(const iface::IMixed& m) { return m.get(); }
        \\
        \\    class Cell : public iface::IRead, public iface::IWrite {
        \\    public:
        \\        int v;
        \\        Cell(int init) : v(init) {}
        \\        int read(int ctx) const override { return v + ctx; }
        \\        void write(int ctx) override { v = ctx; }
        \\        int self_read(int k) { return read_opt(this, k); }
        \\    };
        \\
        \\    class Counter : public iface::IMixed {
        \\    public:
        \\        int n;
        \\        Counter(int init) : n(init) {}
        \\        int get() const override { return n; }
        \\        void bump(int d) override { n += d; }
        \\    };
        \\
        \\    int run_vtable_r1() {
        \\        Cell c(10);
        \\        iface::IWrite* w = &c;
        \\        w->write(25);
        \\        Cell* null_cell = nullptr;
        \\        int r_null = read_opt(null_cell, 5);
        \\        Cell* heap_cell = new Cell(100);
        \\        int r_heap = read_opt(heap_cell, 7);
        \\        delete heap_cell;
        \\        const Counter cnt(42);
        \\        int r_const = inspect_mixed(cnt);
        \\        return c.self_read(3) + r_null + r_heap + r_const;
        \\    }
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{ .source_path = cpp_path });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{ .source_file = cpp_path }, .{
        .io = io,
        .preserve_comments = true,
    });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });

    const cpp_main =
        \\#include <cstdio>
        \\#include "r1_vtable.cpp"
        \\int main() {
        \\    std::printf("%d\n", impl::run_vtable_r1());
        \\    return 0;
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_main_path, .data = cpp_main });

    const cc_res = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "c++", "-std=c++20", "-I", work_dir, cpp_main_path, "-o", cpp_bin_path },
    });
    defer allocator.free(cc_res.stdout);
    defer allocator.free(cc_res.stderr);
    if (cc_res.term != .exited or cc_res.term.exited != 0) {
        std.debug.print("r1_vtable zig c++ failed:\n{s}\n", .{cc_res.stderr});
        return error.CppCompileFailed;
    }

    const cpp_run = try std.process.run(allocator, io, .{ .argv = &.{cpp_bin_path} });
    defer allocator.free(cpp_run.stdout);
    defer allocator.free(cpp_run.stderr);
    const expected = try std.fmt.parseInt(i32, std.mem.trim(u8, cpp_run.stdout, " \t\r\n"), 10);

    const harness = try allocator.print(
        \\const std = @import("std");
        \\const gen = @import("r1_vtable_gen.zig");
        \\
        \\test "r1 vtable parity" {{
        \\    try std.testing.expectEqual(@as(i32, {d}), gen.impl.run_vtable_r1());
        \\}}
        \\
    , .{expected});
    defer allocator.free(harness);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_harness_path, .data = harness });

    const zig_res = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_harness_path },
    });
    defer allocator.free(zig_res.stdout);
    defer allocator.free(zig_res.stderr);
    if (zig_res.term != .exited or zig_res.term.exited != 0) {
        std.debug.print("r1_vtable generated Zig failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            zig_res.stderr,
        });
        return error.ZigParityFailed;
    }
}

test "adversarial R1 (3.1, 3.2, 3.3, 5.1): new-disqualify, shadowing/global-std, memcpy/memset/strlen, unique blk, chained cast" {
    const allocator = testing.allocator;
    const io = testing.io;

    const work_dir = "/tmp/zest-cpp-parity-test";
    try Io.Dir.cwd().createDirPath(io, work_dir);
    const cpp_path = work_dir ++ "/r1_mem_and_names.cpp";
    const cpp_main_path = work_dir ++ "/r1_mem_and_names_main.cpp";
    const cpp_bin_path = work_dir ++ "/r1_mem_and_names_bin";
    const zig_gen_path = work_dir ++ "/r1_mem_and_names_gen.zig";
    const zig_harness_path = work_dir ++ "/r1_mem_and_names_test.zig";

    const src =
        \\#include <string.h>
        \\
        \\int std = 7;
        \\
        \\int helper() { return 100; }
        \\
        \\struct PtrHolder {
        \\    double* p;
        \\    PtrHolder(double* p_) : p(p_) {}
        \\    double first() const { return p[0]; }
        \\};
        \\
        \\static int g_calls = 0;
        \\int next_count() {
        \\    g_calls += 1;
        \\    return 2;
        \\}
        \\
        \\int run_r1_mem_and_names() {
        \\    // 3.2: local shadowing top-level fn `helper` AND collision with `helper_val`
        \\    int helper = 5;
        \\    int helper_val = 6;
        \\
        \\    // 3.1: disqualified new[] (null-checked & reassigned) + constructor taking new[] ptr
        \\    double* ok_arr = new double[3];
        \\    ok_arr[0] = 9.0;
        \\    PtrHolder h(ok_arr);
        \\    int h_val = static_cast<int>(h.first());
        \\    delete[] ok_arr;
        \\
        \\    int* mut_arr = new int[2];
        \\    int* saved = mut_arr;
        \\    int null_check_ok = (mut_arr != nullptr) ? 1 : 0;
        \\    mut_arr = nullptr;
        \\    delete[] saved;
        \\
        \\    // 3.3: cross-type memcpy (u8 <- i32), memset with -1, side-effecting count, strlen literal, fixed array
        \\    int src_ints[2] = { 0x01020304, 0x05060708 };
        \\    unsigned char dst_bytes[8];
        \\    g_calls = 0;
        \\    memcpy(dst_bytes, src_ints, sizeof(int) * next_count());
        \\    unsigned char ff_buf[4];
        \\    memset(ff_buf, -1, 4);
        \\    unsigned long lit_len = strlen("hello");
        \\
        \\    // 5.1: nested ++ expressions (unique blk labels) + chained assignment with implicit int->double cast
        \\    int a = 1;
        \\    int b = 2;
        \\    int inc_sum = (a++) + (b++);
        \\    double d;
        \\    int ci;
        \\    d = ci = 3;
        \\
        \\    return std + helper + helper_val + h_val + null_check_ok +
        \\           g_calls + static_cast<int>(dst_bytes[0]) + static_cast<int>(ff_buf[0]) +
        \\           static_cast<int>(lit_len) + inc_sum + static_cast<int>(d) + ci;
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{ .source_path = cpp_path });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{ .source_file = cpp_path }, .{
        .io = io,
        .preserve_comments = true,
    });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });

    const cpp_main =
        \\extern "C" int printf(const char*, ...);
        \\#include "r1_mem_and_names.cpp"
        \\int main() {
        \\    printf("%d\n", run_r1_mem_and_names());
        \\    return 0;
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_main_path, .data = cpp_main });

    const cc_res = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "c++", "-std=c++20", "-I", work_dir, cpp_main_path, "-o", cpp_bin_path },
    });
    defer allocator.free(cc_res.stdout);
    defer allocator.free(cc_res.stderr);
    if (cc_res.term != .exited or cc_res.term.exited != 0) {
        std.debug.print("r1_mem_and_names zig c++ failed:\n{s}\n", .{cc_res.stderr});
        return error.CppCompileFailed;
    }

    const cpp_run = try std.process.run(allocator, io, .{ .argv = &.{cpp_bin_path} });
    defer allocator.free(cpp_run.stdout);
    defer allocator.free(cpp_run.stderr);
    const expected = try std.fmt.parseInt(i32, std.mem.trim(u8, cpp_run.stdout, " \t\r\n"), 10);

    const harness = try allocator.print(
        \\const std = @import("std");
        \\const gen = @import("r1_mem_and_names_gen.zig");
        \\
        \\test "r1 mem/names/blk/chained-cast parity" {{
        \\    try std.testing.expectEqual(@as(i32, {d}), gen.run_r1_mem_and_names());
        \\}}
        \\
    , .{expected});
    defer allocator.free(harness);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_harness_path, .data = harness });

    const zig_res = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_harness_path },
    });
    defer allocator.free(zig_res.stdout);
    defer allocator.free(zig_res.stderr);
    if (zig_res.term != .exited or zig_res.term.exited != 0) {
        std.debug.print("r1_mem_and_names generated Zig failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            zig_res.stderr,
        });
        return error.ZigParityFailed;
    }
}

test "adversarial R1 (4.1, 4.2, 4.3, 4.4): range-for edge cases, mutable/this/init lambdas, extra ops, std::move/multi-arg STL" {
    const allocator = testing.allocator;
    const io = testing.io;

    const work_dir = "/tmp/zest-cpp-parity-test";
    try Io.Dir.cwd().createDirPath(io, work_dir);
    const cpp_path = work_dir ++ "/r1_cpp20.cpp";
    const cpp_main_path = work_dir ++ "/r1_cpp20_main.cpp";
    const cpp_bin_path = work_dir ++ "/r1_cpp20_bin";
    const zig_gen_path = work_dir ++ "/r1_cpp20_gen.zig";
    const zig_harness_path = work_dir ++ "/r1_cpp20_test.zig";

    const src =
        \\namespace std {
        \\    template <typename T>
        \\    struct default_alloc {};
        \\
        \\    template <typename T, unsigned long Extent = 0>
        \\    struct span {
        \\        T* ptr;
        \\        unsigned long len;
        \\        T* begin() const { return ptr; }
        \\        T* end() const { return ptr + len; }
        \\    };
        \\
        \\    template <typename T, typename Alloc = default_alloc<T>>
        \\    class vector {
        \\        T buf[16];
        \\        unsigned long len;
        \\    public:
        \\        vector() : len(0) {}
        \\        void push_back(T v) { buf[len++] = v; }
        \\        unsigned long size() const { return len; }
        \\    };
        \\
        \\    template <typename T>
        \\    T&& move(T& x) { return static_cast<T&&>(x); }
        \\}
        \\
        \\struct Accum {
        \\    int val;
        \\    Accum(int v) : val(v) {}
        \\    Accum& operator+=(int d) {
        \\        val += d;
        \\        return *this;
        \\    }
        \\    int test_member_lambdas(int x) {
        \\        auto f_this = [this](int k) { return val + k; };
        \\        auto f_mut = [c = x + 1](int& out) mutable {
        \\            c += 2;
        \\            out += c;
        \\            return c;
        \\        };
        \\        int out = 0;
        \\        int r1 = f_this(4);
        \\        int r2 = f_mut(out);
        \\        int r3 = f_mut(out);
        \\        return r1 + r2 + r3 + out;
        \\    }
        \\};
        \\
        \\int sum_span_ref(const std::span<const int, 0>& s) {
        \\    int total = 0;
        \\    for (int x : s) {
        \\        x += 1; // mutating by-value capture
        \\        total += x;
        \\    }
        \\    return total;
        \\}
        \\
        \\int run_r1_cpp20() {
        \\    int arr[3] = { 1, 2, 3 };
        \\    // 4.1: mutable ref over by-value local fixed array
        \\    for (int& e : arr) {
        \\        e *= 10;
        \\    }
        \\    // 4.1: unused loop capture
        \\    int count = 0;
        \\    for (int unused_item : arr) {
        \\        count += 1;
        \\    }
        \\
        \\    // 4.4: multi-arg std::vector<T, Alloc> + std::move
        \\    std::vector<int, std::default_alloc<int>> v;
        \\    int moved_in = 7;
        \\    v.push_back(std::move(moved_in));
        \\
        \\    // 4.2: lambda capturing new[] slice
        \\    int* heap_arr = new int[2];
        \\    heap_arr[0] = 11;
        \\    heap_arr[1] = 22;
        \\    auto read_heap = [heap_arr](int idx) { return heap_arr[idx]; };
        \\    int hv = read_heap(0) + read_heap(1);
        \\    delete[] heap_arr;
        \\
        \\    // 4.3: operator+= + 4.2: [this] + mutable init-capture + ref param
        \\    Accum acc(5);
        \\    acc += 3;
        \\    int lam_res = acc.test_member_lambdas(10);
        \\
        \\    const int sdata[3] = { 2, 4, 6 };
        \\    std::span<const int, 0> sp{ sdata, 3 };
        \\    int sp_sum = sum_span_ref(sp);
        \\
        \\    return arr[0] + arr[1] + arr[2] + count + static_cast<int>(v.size()) + hv + lam_res + sp_sum;
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{ .source_path = cpp_path });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{ .source_file = cpp_path }, .{
        .io = io,
        .preserve_comments = true,
    });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });

    const cpp_main =
        \\#include <cstdio>
        \\#include "r1_cpp20.cpp"
        \\int main() {
        \\    std::printf("%d\n", run_r1_cpp20());
        \\    return 0;
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_main_path, .data = cpp_main });

    const cc_res = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "c++", "-std=c++20", "-I", work_dir, cpp_main_path, "-o", cpp_bin_path },
    });
    defer allocator.free(cc_res.stdout);
    defer allocator.free(cc_res.stderr);
    if (cc_res.term != .exited or cc_res.term.exited != 0) {
        std.debug.print("r1_cpp20 zig c++ failed:\n{s}\n", .{cc_res.stderr});
        return error.CppCompileFailed;
    }

    const cpp_run = try std.process.run(allocator, io, .{ .argv = &.{cpp_bin_path} });
    defer allocator.free(cpp_run.stdout);
    defer allocator.free(cpp_run.stderr);
    const expected = try std.fmt.parseInt(i32, std.mem.trim(u8, cpp_run.stdout, " \t\r\n"), 10);

    const harness = try allocator.print(
        \\const std = @import("std");
        \\const gen = @import("r1_cpp20_gen.zig");
        \\
        \\test "r1 cpp20 parity" {{
        \\    try std.testing.expectEqual(@as(i32, {d}), gen.run_r1_cpp20());
        \\}}
        \\
    , .{expected});
    defer allocator.free(harness);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_harness_path, .data = harness });

    const zig_res = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_harness_path },
    });
    defer allocator.free(zig_res.stdout);
    defer allocator.free(zig_res.stderr);
    if (zig_res.term != .exited or zig_res.term.exited != 0) {
        std.debug.print("r1_cpp20 generated Zig failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            zig_res.stderr,
        });
        return error.ZigParityFailed;
    }
}

test "adversarial R1 (2.3, 3.3, 4.3, 4.4): concrete/non-pure bases, struct memset, extra ops, extern fn-ptr callconv" {
    const allocator = testing.allocator;
    const io = testing.io;

    const work_dir = "/tmp/zest-cpp-parity-test";
    try Io.Dir.cwd().createDirPath(io, work_dir);
    const cpp_path = work_dir ++ "/r1_edge_extras.cpp";
    const zig_gen_path = work_dir ++ "/r1_edge_extras_gen.zig";

    const src =
        \\#include <cstdlib>
        \\#include <cstring>
        \\
        \\// 2.3: Non-pure virtual base must NOT be lowered to pure VTable interface,
        \\// and concrete inheritance emits a clear TODO(inheritance) note.
        \\struct ConcreteBase {
        \\    int base_val;
        \\    virtual int compute() const { return base_val; }
        \\    virtual ~ConcreteBase() = default;
        \\};
        \\
        \\struct DerivedConcrete : public ConcreteBase {
        \\    int extra;
        \\};
        \\
        \\// 3.3: Struct array memset(..., 0, sizeof(Pod) * 2) must use byte fallback, NOT typed `@memset(..., 0)`.
        \\struct Pod { int a; int b; };
        \\void zero_pods(Pod* p) {
        \\    std::memset(p, 0, sizeof(Pod) * 2);
        \\}
        \\
        \\// 4.3: Conversion operator + bitwise/shift operators must lower to valid Zig identifiers.
        \\struct Flags {
        \\    unsigned int bits;
        \\    explicit operator bool() const { return bits != 0; }
        \\    Flags& operator|=(unsigned int m) { bits |= m; return *this; }
        \\    unsigned int operator<<(int n) const { return bits << n; }
        \\};
        \\
        \\// 4.4: Calling C stdlib `atexit` emits `callconv(.c)` on the callback fn-ptr param.
        \\extern "C" void on_exit_cb() {}
        \\
        \\int register_exit_cb() {
        \\    return std::atexit(on_exit_cb);
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{ .source_path = cpp_path });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{ .source_file = cpp_path }, .{
        .io = io,
        .preserve_comments = true,
    });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    // 2.3 checks: concrete base class is embedded as `base: ConcreteBase` (not a pure VTable)
    try testing.expect(std.mem.find(u8, res.zig_source, "base: ConcreteBase,") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const VTable") == null);
    // 3.3 struct memset byte fallback check
    try testing.expect(std.mem.find(u8, res.zig_source, "@memset(@as([*]u8, @ptrCast(") != null);
    // 4.3 operator lowering checks
    try testing.expect(std.mem.find(u8, res.zig_source, "pub fn toBool(") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub fn bitOrAssign(") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub fn shl(") != null);
    // 4.4 atexit callback fn-ptr `callconv(.c)` check
    try testing.expect(std.mem.find(u8, res.zig_source, "extern \"c\" fn atexit(") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, ") callconv(.c) void") != null);

    // Full Zig Sema check (`zig build-obj -fno-emit-bin -lc`)
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });
    const sema_res = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-obj", "-fno-emit-bin", "-lc", zig_gen_path },
    });
    defer allocator.free(sema_res.stdout);
    defer allocator.free(sema_res.stderr);
    if (sema_res.term != .exited or sema_res.term.exited != 0) {
        std.debug.print("r1_edge_extras Zig Sema failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            sema_res.stderr,
        });
        return error.ZigSemaFailed;
    }
}

test "phase 3.1: smart header scoping (paired_header, all_local, main_only, extra_headers)" {
    const synthetic_json =
        \\{
        \\  "id": "0x1",
        \\  "kind": "TranslationUnitDecl",
        \\  "inner": [
        \\    {
        \\      "id": "0x10",
        \\      "kind": "FunctionDecl",
        \\      "loc": { "file": "/proj/core/util.h", "line": 1 },
        \\      "name": "util_helper",
        \\      "type": { "qualType": "int ()" }
        \\    },
        \\    {
        \\      "id": "0x11",
        \\      "kind": "FunctionDecl",
        \\      "loc": { "file": "/proj/core/extra.h", "line": 1 },
        \\      "name": "extra_helper",
        \\      "type": { "qualType": "int ()" }
        \\    },
        \\    {
        \\      "id": "0x12",
        \\      "kind": "FunctionDecl",
        \\      "loc": { "file": "/proj/core/widget.h", "line": 1 },
        \\      "name": "widget_decl",
        \\      "type": { "qualType": "int ()" }
        \\    },
        \\    {
        \\      "id": "0x13",
        \\      "kind": "FunctionDecl",
        \\      "loc": { "file": "/proj/core/widget.cpp", "line": 1 },
        \\      "name": "widget_impl",
        \\      "type": { "qualType": "int ()" }
        \\    }
        \\  ]
        \\}
    ;

    // Default `.paired_header`: keeps ONLY widget.h + widget.cpp (skips util.h & extra.h).
    {
        var parsed = try ClangAst.extractUserDecls(testing.allocator, synthetic_json, .{
            .source_file = "/proj/core/widget.cpp",
            .header_scope = .paired_header,
        });
        defer parsed.deinit();
        try testing.expectEqual(@as(usize, 2), parsed.decls.len);
        try testing.expectEqualStrings("widget_decl", ClangAst.getStr(parsed.decls[0], "name").?);
        try testing.expectEqualStrings("widget_impl", ClangAst.getStr(parsed.decls[1], "name").?);
    }

    // `.paired_header` + `extra_headers`: also keeps extra.h.
    {
        var parsed = try ClangAst.extractUserDecls(testing.allocator, synthetic_json, .{
            .source_file = "/proj/core/widget.cpp",
            .header_scope = .paired_header,
            .extra_headers = &.{"extra.h"},
        });
        defer parsed.deinit();
        try testing.expectEqual(@as(usize, 3), parsed.decls.len);
        try testing.expectEqualStrings("extra_helper", ClangAst.getStr(parsed.decls[0], "name").?);
        try testing.expectEqualStrings("widget_decl", ClangAst.getStr(parsed.decls[1], "name").?);
        try testing.expectEqualStrings("widget_impl", ClangAst.getStr(parsed.decls[2], "name").?);
    }

    // `.main_only`: keeps ONLY widget.cpp.
    {
        var parsed = try ClangAst.extractUserDecls(testing.allocator, synthetic_json, .{
            .source_file = "/proj/core/widget.cpp",
            .header_scope = .main_only,
        });
        defer parsed.deinit();
        try testing.expectEqual(@as(usize, 1), parsed.decls.len);
        try testing.expectEqualStrings("widget_impl", ClangAst.getStr(parsed.decls[0], "name").?);
    }

    // `.all_local`: keeps all 4 local declarations.
    {
        var parsed = try ClangAst.extractUserDecls(testing.allocator, synthetic_json, .{
            .source_file = "/proj/core/widget.cpp",
            .header_scope = .all_local,
        });
        defer parsed.deinit();
        try testing.expectEqual(@as(usize, 4), parsed.decls.len);
    }
}

test "phase 3.2: reopened nested namespaces merge & anonymous namespace emits private decls" {
    const allocator = testing.allocator;
    const io = testing.io;

    const work_dir = "/tmp/zest-cpp-parity-test";
    try Io.Dir.cwd().createDirPath(io, work_dir);
    const cpp_path = work_dir ++ "/reopened_ns.cpp";
    const zig_gen_path = work_dir ++ "/reopened_ns_gen.zig";

    const src =
        \\namespace {
        \\    const int kSecret = 40;
        \\    int hidden_add(int x) { return x + kSecret; }
        \\}
        \\
        \\int call_hidden(int y) {
        \\    return hidden_add(y);
        \\}
        \\
        \\namespace outer {
        \\namespace inner {
        \\    int first(int x);
        \\}
        \\}
        \\
        \\namespace outer {
        \\namespace inner {
        \\namespace {
        \\    int helper(int v) { return v + 2; }
        \\}
        \\    int first(int x) { return helper(x); }
        \\    int second(int x) { return first(x) * 3; }
        \\}
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{ .source_path = cpp_path });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{ .source_file = cpp_path }, .{
        .io = io,
    });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    // Anonymous namespace must NOT emit `anonymous_ns` wrapper; private decls live in enclosing scope.
    try testing.expect(std.mem.find(u8, res.zig_source, "anonymous_ns") == null);
    try testing.expect(std.mem.find(u8, res.zig_source, "fn hidden_add(") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub fn hidden_add(") == null);
    // `outer` and `inner` must each appear ONCE (merged, no duplicate struct decls!).
    const first_outer = std.mem.find(u8, res.zig_source, "pub const outer = struct {").?;
    try testing.expect(std.mem.findPos(u8, res.zig_source, first_outer + 1, "pub const outer = struct {") == null);
    const first_inner = std.mem.find(u8, res.zig_source, "pub const inner = struct {").?;
    try testing.expect(std.mem.findPos(u8, res.zig_source, first_inner + 1, "pub const inner = struct {") == null);

    // Must pass Zig Sema!
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });
    const sema = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-obj", "-fno-emit-bin", zig_gen_path },
    });
    defer allocator.free(sema.stdout);
    defer allocator.free(sema.stderr);
    if (sema.term != .exited or sema.term.exited != 0) {
        std.debug.print("reopened_ns Sema failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            sema.stderr,
        });
        return error.ZigSemaFailed;
    }
}

test "phase 3.3: PDFium vocabulary (span, subspan<O,N>, Copy/Fill, Get/PutUInt32LSBFirst, StrictNumeric, CheckedNumeric, DataVector, fallback escaping)" {
    const allocator = testing.allocator;
    const io = testing.io;

    const work_dir = "/tmp/zest-cpp-parity-test";
    try Io.Dir.cwd().createDirPath(io, work_dir);
    const hdr_path = work_dir ++ "/pdfium_vocab_mock.h";
    const cpp_path = work_dir ++ "/pdfium_vocab.cpp";
    const zig_gen_path = work_dir ++ "/pdfium_vocab_gen.zig";

    // Separate mock header (skipped by `.paired_header`) mimicking PDFium's headers.
    const mock_hdr =
        \\#pragma once
        \\#include <stddef.h>
        \\#include <stdint.h>
        \\#include <array>
        \\#include <limits>
        \\#include <optional>
        \\#include <utility>
        \\#include <vector>
        \\
        \\namespace pdfium {
        \\inline constexpr size_t dynamic_extent = static_cast<size_t>(-1);
        \\template <typename T, size_t Extent = dynamic_extent>
        \\class span {
        \\public:
        \\    T* p = nullptr;
        \\    size_t n = 0;
        \\    constexpr span() = default;
        \\    template <size_t N>
        \\    constexpr span(T (&arr)[N]) : p(arr), n(N) {}
        \\    template <size_t N>
        \\    constexpr span(std::array<T, N>& arr) : p(arr.data()), n(N) {}
        \\    constexpr span(T* ptr, size_t len) : p(ptr), n(len) {}
        \\    template <typename U, size_t E>
        \\    constexpr span(const span<U, E>& other) : p(other.p), n(other.n) {}
        \\    constexpr size_t size() const { return n; }
        \\    constexpr bool empty() const { return n == 0; }
        \\    constexpr T* data() const { return p; }
        \\    constexpr T& operator[](size_t i) const { return p[i]; }
        \\    constexpr span<T> first(size_t count) const { return span<T>(p, count); }
        \\    template <size_t Count>
        \\    constexpr span<T, Count> first() const { return span<T, Count>(p, Count); }
        \\    constexpr span<T> last(size_t count) const { return span<T>(p + (n - count), count); }
        \\    constexpr span<T> subspan(size_t off) const { return span<T>(p + off, n - off); }
        \\    constexpr span<T> subspan(size_t off, size_t count) const { return span<T>(p + off, count); }
        \\    template <size_t Off, size_t Count = dynamic_extent>
        \\    constexpr span<T, Count> subspan() const { return span<T, Count>(p + Off, Count == dynamic_extent ? n - Off : Count); }
        \\};
        \\template <typename T, size_t N> span(T (&)[N]) -> span<T, N>;
        \\template <typename T, size_t N> span(std::array<T, N>&) -> span<T, N>;
        \\template <typename T> using raw_span = span<T>;
        \\
        \\template <typename T>
        \\class StrictNumeric {
        \\public:
        \\    T val;
        \\    constexpr StrictNumeric(T v) : val(v) {}
        \\    constexpr operator T() const { return val; }
        \\};
        \\
        \\namespace internal {
        \\template <typename T>
        \\class CheckedNumeric {
        \\public:
        \\    T v = 0;
        \\    bool ok = true;
        \\    constexpr CheckedNumeric() = default;
        \\    template <typename U> constexpr CheckedNumeric(U x) : v(static_cast<T>(x)) {}
        \\    constexpr bool IsValid() const { return ok; }
        \\    constexpr T ValueOrDie() const { return v; }
        \\    template <typename U> CheckedNumeric& operator+=(U rhs) { v += static_cast<T>(rhs); return *this; }
        \\    template <typename U> CheckedNumeric& operator-=(U rhs) { v -= static_cast<T>(rhs); return *this; }
        \\    template <typename U> CheckedNumeric& operator*=(U rhs) { v *= static_cast<T>(rhs); return *this; }
        \\    template <typename U> CheckedNumeric& operator/=(U rhs) { v /= static_cast<T>(rhs); return *this; }
        \\};
        \\}  // namespace internal
        \\}  // namespace pdfium
        \\
        \\using FX_SAFE_UINT32 = pdfium::internal::CheckedNumeric<uint32_t>;
        \\template <typename T> using DataVector = std::vector<T>;
        \\
        \\namespace fxcrt {
        \\template <typename Src, typename Dst> void Copy(Src, Dst) {}
        \\template <typename Dst, typename V> void Fill(Dst, V) {}
        \\inline uint32_t GetUInt32LSBFirst(pdfium::span<const uint8_t, 4> s) { return s[0]; }
        \\inline void PutUInt32LSBFirst(uint32_t v, pdfium::span<uint8_t, 4> s) { s[0] = static_cast<uint8_t>(v); }
        \\}  // namespace fxcrt
        \\
        \\template <size_t Alignment>
        \\inline size_t FxAlignToBoundary(size_t size) { return (size + Alignment - 1) & ~(Alignment - 1); }
        \\
        \\template <typename A, typename B> struct UnknownExternalPair { A a; B b; };
        \\
    ;
    const src =
        \\#include "pdfium_vocab_mock.h"
        \\
        \\struct Holder {
        \\    static constexpr size_t kBlock = 4;
        \\    std::array<uint32_t, kBlock> words;
        \\    pdfium::raw_span<const uint8_t> view;
        \\};
        \\
        \\uint32_t process_span(pdfium::span<const uint8_t> data, pdfium::span<uint8_t> out) {
        \\    if (data.empty()) return 0;
        \\    uint8_t tmp[8] = {};
        \\    auto tmp_span = pdfium::span(tmp);
        \\    fxcrt::Fill(tmp_span, static_cast<uint8_t>(0));
        \\    fxcrt::Copy(data.first(4), tmp_span.subspan<0, 4>());
        \\    uint32_t word = fxcrt::GetUInt32LSBFirst(tmp_span.subspan<0, 4>());
        \\    fxcrt::PutUInt32LSBFirst(word, out.first<4u>());
        \\    data = data.subspan<4u>();
        \\    return word + static_cast<uint32_t>(data.size());
        \\}
        \\
        \\size_t align8(pdfium::StrictNumeric<size_t> n) {
        \\    size_t max_v = std::numeric_limits<size_t>::max();
        \\    return FxAlignToBoundary<8>(n) < max_v ? FxAlignToBoundary<8>(n) : 0;
        \\}
        \\
        \\std::optional<uint32_t> safe_mul_add(uint32_t a, int b) {
        \\    FX_SAFE_UINT32 acc = a;
        \\    acc *= b;
        \\    acc += 7;
        \\    acc /= 8;
        \\    if (!acc.IsValid()) return std::nullopt;
        \\    return acc.ValueOrDie();
        \\}
        \\
        \\void swap_words(Holder* h) {
        \\    std::swap(h->words[0], h->words[1]);
        \\}
        \\
        \\DataVector<uint8_t> make_buf() {
        \\    DataVector<uint8_t> buf(16);
        \\    return buf;
        \\}
        \\
        \\// Fallback sanitization check: unknown template type must NEVER emit raw `<...>`.
        \\using WeirdAlias = UnknownExternalPair<int, float>;
        \\
    ;

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = hdr_path, .data = mock_hdr });
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", work_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{ .source_file = cpp_path }, .{
        .io = io,
    });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    // Zero raw C++ template angle brackets in emitted Zig!
    try testing.expect(std.mem.find(u8, res.zig_source, "UnknownExternalPair<") == null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pdfium::span") == null);
    try testing.expect(std.mem.find(u8, res.zig_source, "std.mem.readInt(u32,") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "std.mem.writeInt(u32,") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "@memcpy(") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "@memset(") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "std.mem.alignForward(usize,") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "std.math.maxInt(usize)") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "CheckedNumeric(u32)") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "std.mem.swap(@TypeOf(") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "std.ArrayListUnmanaged(u8)") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "data_arg: []const u8") != null);

    // Strip the intentionally-unresolved external alias line before running Sema on the rest.
    const alias_cut = std.mem.find(u8, res.zig_source, "pub const WeirdAlias") orelse res.zig_source.len;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source[0..alias_cut] });
    const sema = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-obj", "-fno-emit-bin", zig_gen_path },
    });
    defer allocator.free(sema.stdout);
    defer allocator.free(sema.stderr);
    if (sema.term != .exited or sema.term.exited != 0) {
        std.debug.print("pdfium_vocab Sema failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            sema.stderr,
        });
        return error.ZigSemaFailed;
    }
}

test "phase 3.4: C++ semantics lifting (unsigned wrap, shift casts, @intFromBool, reassigned param, CXXDefaultInitExpr, CHECK/assert, static constexpr)" {
    const allocator = testing.allocator;
    const io = testing.io;

    const work_dir = "/tmp/zest-cpp-parity-test";
    try Io.Dir.cwd().createDirPath(io, work_dir);
    const cpp_path = work_dir ++ "/semantics_p3.cpp";
    const zig_gen_path = work_dir ++ "/semantics_p3_gen.zig";

    const src =
        \\#include <assert.h>
        \\#include <stdint.h>
        \\#include <stddef.h>
        \\#include <array>
        \\
        \\namespace pdfium {
        \\inline void ImmediateCrash() { __builtin_trap(); }
        \\}
        \\#define CHECK(cond) do { if (__builtin_expect(!(cond), 0)) pdfium::ImmediateCrash(); } while (false)
        \\
        \\struct Counter {
        \\    static constexpr int32_t kStep = 16;
        \\    size_t pos_ = 0;
        \\    uint32_t limit_;
        \\    explicit Counter(uint32_t lim) : limit_(lim) {
        \\        CHECK(lim > 0);
        \\        assert(lim <= 1024);
        \\    }
        \\};
        \\
        \\struct State {
        \\    std::array<uint32_t, 2> total;
        \\};
        \\
        \\uint32_t hash_step(uint32_t a, uint8_t b, uint32_t shift_amt) {
        \\    State st;
        \\    st.total[0] = 0;
        \\    st.total[1] = 0;
        \\    a += static_cast<uint32_t>(b) << shift_amt;
        \\    uint32_t carry = (a < shift_amt);
        \\    uint32_t mask = (1 << (7 - (shift_amt & 7)));
        \\    a = a * 2654435761u - mask + carry + static_cast<uint32_t>(Counter::kStep);
        \\    st.total[0] += a;
        \\    return st.total[0];
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{ .source_path = cpp_path });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{ .source_file = cpp_path }, .{
        .io = io,
    });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    // Unsigned wrapping ops
    try testing.expect(std.mem.find(u8, res.zig_source, "+%=") != null or std.mem.find(u8, res.zig_source, "+%") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "*%") != null);
    // Bool to int via @intFromBool
    try testing.expect(std.mem.find(u8, res.zig_source, "@intFromBool(") != null);
    // Reassigned parameter `a` -> `a_arg` + `var a = a_arg;`
    try testing.expect(std.mem.find(u8, res.zig_source, "a_arg: u32") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "var a = a_arg;") != null);
    // CXXDefaultInitExpr -> `self.pos_ = 0;` (not undefined)
    try testing.expect(std.mem.find(u8, res.zig_source, "self.pos_ = 0;") != null);
    // CHECK -> @panic("CHECK failed"), assert -> std.debug.assert
    try testing.expect(std.mem.find(u8, res.zig_source, "@panic(\"CHECK failed\")") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "std.debug.assert(") != null);
    // Static member constant
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const kStep: i32 = 16;") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "Counter.kStep") != null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });
    const sema = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-obj", "-fno-emit-bin", zig_gen_path },
    });
    defer allocator.free(sema.stdout);
    defer allocator.free(sema.stderr);
    if (sema.term != .exited or sema.term.exited != 0) {
        std.debug.print("semantics_p3 Sema failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            sema.stderr,
        });
        return error.ZigSemaFailed;
    }
}

test "phase 3.5: GoogleTest TEST/EXPECT_* auto-lifting compiles and passes zig test" {
    const allocator = testing.allocator;
    const io = testing.io;

    const work_dir = "/tmp/zest-cpp-parity-test";
    try Io.Dir.cwd().createDirPath(io, work_dir);
    const shim_dir = work_dir ++ "/gtest-shim";
    const cpp_path = work_dir ++ "/sample_gtest_unittest.cpp";
    const zig_gen_path = work_dir ++ "/sample_gtest_unittest.zig";

    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    const src =
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\static int square(int x) { return x * x; }
        \\
        \\TEST(MathSuite, BasicChecks) {
        \\    EXPECT_EQ(9, square(3));
        \\    ASSERT_EQ(16, square(4));
        \\    EXPECT_NE(10, square(3));
        \\    EXPECT_TRUE(square(5) == 25);
        \\    EXPECT_FALSE(square(2) == 5);
        \\    EXPECT_LT(square(2), square(3));
        \\    EXPECT_LE(square(3), 9);
        \\    EXPECT_GT(square(4), 10);
        \\    EXPECT_GE(square(4), 16);
        \\    EXPECT_NEAR(3.14, 3.1415, 0.01);
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{ .source_file = cpp_path }, .{
        .io = io,
    });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try testing.expect(std.mem.find(u8, res.zig_source, "test \"MathSuite.BasicChecks\" {") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "try std.testing.expectEqual(") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "try std.testing.expect(") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "try std.testing.expectApproxEqAbs(") != null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });
    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("gtest auto-lift zig test failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "phase 3.6: comma-operator flattening, unused range-for capture, empty ctor, and ternary literal cast" {
    const allocator = testing.allocator;
    const io = testing.io;

    const work_dir = "/tmp/zest-cpp-parity-test";
    try Io.Dir.cwd().createDirPath(io, work_dir);
    const cpp_path = work_dir ++ "/p3_edges.cpp";
    const zig_gen_path = work_dir ++ "/p3_edges_gen.zig";

    const src =
        \\#include <stddef.h>
        \\#include <stdint.h>
        \\
        \\struct EmptyCtor {
        \\    int x;
        \\    EmptyCtor() {}
        \\};
        \\
        \\uint32_t run_edges(uint32_t n, uint8_t b) {
        \\    EmptyCtor e;
        \\    e.x = 0;
        \\    uint32_t acc = 0;
        \\    for (size_t i = 0; i < n; ++i) {
        \\        (acc ^= 1u, acc += 2u);
        \\    }
        \\    uint32_t bit = (b & 1) ? 1 : 0;
        \\    return acc + bit + static_cast<uint32_t>(e.x);
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{ .source_path = cpp_path });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{ .source_file = cpp_path }, .{
        .io = io,
    });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try testing.expect(std.mem.find(u8, res.zig_source, ") |_| {") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "return undefined;") != null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });
    const sema = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-obj", "-fno-emit-bin", zig_gen_path },
    });
    defer allocator.free(sema.stdout);
    defer allocator.free(sema.stderr);
    if (sema.term != .exited or sema.term.exited != 0) {
        std.debug.print("p3_edges Sema failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            sema.stderr,
        });
        return error.ZigSemaFailed;
    }
}

test "phase 3 R1.1-R1.4: comptime_int casts, signed/unsigned conversions, compound /= %=, unsigned literals & unary minus" {
    const allocator = testing.allocator;
    const io = testing.io;

    const work_dir = "/tmp/zest-cpp-parity-test";
    try Io.Dir.cwd().createDirPath(io, work_dir);
    const cpp_path = work_dir ++ "/r1_arith_casts.cpp";
    const zig_gen_path = work_dir ++ "/r1_arith_casts_gen.zig";
    const zig_harness_path = work_dir ++ "/r1_arith_casts_test.zig";

    const src =
        \\#include <stddef.h>
        \\#include <stdint.h>
        \\
        \\enum LimitEnum { kLimit = 16 };
        \\
        \\uint64_t sign_ext_i32_to_u64(int32_t x) {
        \\    return static_cast<uint64_t>(x);
        \\}
        \\
        \\size_t sign_ext_i32_to_usize(int32_t x) {
        \\    return static_cast<size_t>(x);
        \\}
        \\
        \\int32_t narrow_i64_to_i32(int64_t x) {
        \\    return static_cast<int32_t>(x);
        \\}
        \\
        \\uint32_t comptime_casts(uint32_t n) {
        \\    uint32_t a = static_cast<uint32_t>(kLimit);
        \\    uint32_t b = -1u;
        \\    uint32_t c = (1u + 2u) * 3u;
        \\    uint32_t d = ((1u) << (n & 7u));
        \\    uint32_t e = -n;
        \\    return a + b + c + d + e;
        \\}
        \\
        \\uint8_t compound_div_rem(uint8_t x, uint32_t d) {
        \\    x /= d;
        \\    x %= d;
        \\    return x;
        \\}
        \\
        \\int32_t signed_compound_div(int32_t x, int32_t d) {
        \\    x /= d;
        \\    x %= d;
        \\    return x;
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{ .source_path = cpp_path });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{ .source_file = cpp_path }, .{
        .io = io,
    });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    // Defect 1: enum constant must NOT emit `@bitCast(16)` on bare comptime_int!
    try testing.expect(std.mem.find(u8, res.zig_source, "@bitCast(16)") == null);
    // Defect 4: unary minus on unsigned uses `-%`
    try testing.expect(std.mem.find(u8, res.zig_source, "-%") != null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });
    const harness =
        \\const std = @import("std");
        \\const m = @import("r1_arith_casts_gen.zig");
        \\test "runtime semantics" {
        \\    // Defect 2: signed -1 -> u64 / usize must sign-extend to all-1s without trapping!
        \\    try std.testing.expectEqual(@as(u64, 0xFFFFFFFFFFFFFFFF), m.sign_ext_i32_to_u64(-1));
        \\    try std.testing.expectEqual(@as(usize, std.math.maxInt(usize)), m.sign_ext_i32_to_usize(-1));
        \\    // Defect 2: signed i64 narrowing to i32 wraps two's-complement without trapping!
        \\    try std.testing.expectEqual(@as(i32, -1), m.narrow_i64_to_i32(0x1_FFFFFFFF));
        \\    // Defect 3: uint8_t(200) /= uint32_t(256) must be 0, NOT divide by truncate(256)==0!
        \\    try std.testing.expectEqual(@as(u8, 0), m.compound_div_rem(200, 256));
        \\    try std.testing.expectEqual(@as(i32, 0), m.signed_compound_div(-10, 3));
        \\    try std.testing.expectEqual(@as(i32, -2), m.signed_compound_div(-17, 3));
        \\    // Defect 4: unsigned literal math, parenthesized literal shift, unary minus
        \\    _ = m.comptime_casts(3);
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_harness_path, .data = harness });
    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_harness_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("r1_arith_casts failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "phase 3 R1.5-R1.6: CheckedNumeric mixed-sign/INT_MIN/cross-type & RAII std::move + early return" {
    const allocator = testing.allocator;
    const io = testing.io;

    const work_dir = "/tmp/zest-cpp-parity-test";
    try Io.Dir.cwd().createDirPath(io, work_dir);
    const hdr_path = work_dir ++ "/r1_checked_mock.h";
    const cpp_path = work_dir ++ "/r1_checked_raii.cpp";
    const zig_gen_path = work_dir ++ "/r1_checked_raii_gen.zig";
    const zig_harness_path = work_dir ++ "/r1_checked_raii_test.zig";

    const mock_hdr =
        \\#pragma once
        \\#include <stddef.h>
        \\#include <stdint.h>
        \\#include <utility>
        \\#include <vector>
        \\namespace pdfium {
        \\namespace internal {
        \\template <typename T>
        \\class CheckedNumeric {
        \\public:
        \\    T v = 0;
        \\    bool ok = true;
        \\    constexpr CheckedNumeric() = default;
        \\    template <typename U> constexpr CheckedNumeric(U x) : v(static_cast<T>(x)) {}
        \\    template <typename U> constexpr CheckedNumeric(const CheckedNumeric<U>& o) : v(static_cast<T>(o.v)), ok(o.ok) {}
        \\    constexpr bool IsValid() const { return ok; }
        \\    constexpr T ValueOrDie() const { return v; }
        \\    template <typename U> CheckedNumeric& operator+=(U rhs) { return *this; }
        \\    template <typename U> CheckedNumeric& operator-=(U rhs) { return *this; }
        \\    template <typename U> CheckedNumeric& operator*=(U rhs) { return *this; }
        \\    template <typename U> CheckedNumeric& operator/=(U rhs) { return *this; }
        \\};
        \\}
        \\}
        \\using FX_SAFE_UINT32 = pdfium::internal::CheckedNumeric<uint32_t>;
        \\using FX_SAFE_INT32 = pdfium::internal::CheckedNumeric<int32_t>;
        \\using FX_SAFE_SIZE_T = pdfium::internal::CheckedNumeric<size_t>;
        \\
    ;
    const src =
        \\#include "r1_checked_mock.h"
        \\
        \\bool test_int_min_div() {
        \\    FX_SAFE_INT32 x = -2147483647 - 1;
        \\    x /= -1;
        \\    return x.IsValid();
        \\}
        \\
        \\uint32_t test_mixed_sign() {
        \\    FX_SAFE_UINT32 a = 10u;
        \\    a += -3;
        \\    a -= -2;
        \\    FX_SAFE_UINT32 z = 0u;
        \\    z *= -1;
        \\    FX_SAFE_SIZE_T s(a);
        \\    s += z;
        \\    return static_cast<uint32_t>(s.ValueOrDie());
        \\}
        \\
        \\bool test_mixed_sign_underflow() {
        \\    FX_SAFE_UINT32 a = 2u;
        \\    a += -5;
        \\    return a.IsValid();
        \\}
        \\
        \\std::vector<int> make_or_early(bool early) {
        \\    std::vector<int> v;
        \\    v.push_back(42);
        \\    if (early) {
        \\        return std::vector<int>();
        \\    }
        \\    return std::move(v);
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = hdr_path, .data = mock_hdr });
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", work_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{ .source_file = cpp_path }, .{
        .io = io,
    });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    // Defect 6: must track move flag so early return frees `v` and `return std::move(v)` does NOT UAF!
    try testing.expect(std.mem.find(u8, res.zig_source, "v_moved") != null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });
    const harness =
        \\const std = @import("std");
        \\const m = @import("r1_checked_raii_gen.zig");
        \\test "CheckedNumeric & RAII move parity" {
        \\    try std.testing.expect(!m.test_int_min_div());
        \\    try std.testing.expectEqual(@as(u32, 9), m.test_mixed_sign());
        \\    try std.testing.expect(!m.test_mixed_sign_underflow());
        \\    var v1 = m.make_or_early(false);
        \\    defer v1.deinit(std.heap.c_allocator);
        \\    try std.testing.expectEqual(@as(usize, 1), v1.items.len);
        \\    try std.testing.expectEqual(@as(i32, 42), v1.items[0]);
        \\    var v2 = m.make_or_early(true);
        \\    defer v2.deinit(std.heap.c_allocator);
        \\    try std.testing.expectEqual(@as(usize, 0), v2.items.len);
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_harness_path, .data = harness });
    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_harness_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("r1_checked_raii failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "phase 3 R1.7-R1.12: balanced template args, span copy/str-lit, bare-name guard, _arg collision, anon vis, path norm" {
    const allocator = testing.allocator;
    const io = testing.io;

    // Defect 12a: Path normalization (`./foo.h` matches `foo.cpp`; `/proj/inc` must NOT match `/proj/inc_other/a.h`).
    try testing.expect(ClangAst.isPairedHeader("./foo.h", "foo.cpp"));
    try testing.expect(ClangAst.isPairedHeader("foo.h", "./foo.cpp"));
    try testing.expect(ClangAst.isPairedHeader("./dir/foo.hpp", "dir/foo.cpp"));
    const norm_json =
        \\{
        \\  "id": "0x1",
        \\  "kind": "TranslationUnitDecl",
        \\  "inner": [
        \\    { "id": "0x2", "kind": "FunctionDecl", "loc": { "file": "/proj/inc_other/bad.h", "line": 1 }, "name": "bad_fn", "type": { "qualType": "int ()" } },
        \\    { "id": "0x3", "kind": "FunctionDecl", "loc": { "file": "/proj/inc/good.h", "line": 1 }, "name": "good_fn", "type": { "qualType": "int ()" } },
        \\    { "id": "0x4", "kind": "FunctionDecl", "loc": { "file": "/proj/src/main.cpp", "line": 1 }, "name": "main_fn", "type": { "qualType": "int ()" } }
        \\  ]
        \\}
    ;
    {
        var parsed = try ClangAst.extractUserDecls(allocator, norm_json, .{
            .source_file = "/proj/src/main.cpp",
            .header_scope = .all_local,
            .include_dirs = &.{"/proj/inc"},
        });
        defer parsed.deinit();
        try testing.expectEqual(@as(usize, 2), parsed.decls.len);
        try testing.expectEqualStrings("good_fn", ClangAst.getStr(parsed.decls[0], "name").?);
        try testing.expectEqualStrings("main_fn", ClangAst.getStr(parsed.decls[1], "name").?);
    }

    const work_dir = "/tmp/zest-cpp-parity-test";
    try Io.Dir.cwd().createDirPath(io, work_dir);
    const hdr_path = work_dir ++ "/r1_misc_mock.h";
    const cpp_path = work_dir ++ "/r1_misc.cpp";
    const zig_gen_path = work_dir ++ "/r1_misc_gen.zig";

    const mock_hdr =
        \\#pragma once
        \\#include <stddef.h>
        \\#include <stdint.h>
        \\namespace pdfium {
        \\inline constexpr size_t dynamic_extent = static_cast<size_t>(-1);
        \\template <typename T, size_t E = dynamic_extent>
        \\struct span {
        \\    T* p = nullptr; size_t n = 0;
        \\    constexpr span() = default;
        \\    template <size_t N> constexpr span(T (&a)[N]) : p(a), n(N) {}
        \\    template <size_t Off, size_t Cnt = dynamic_extent>
        \\    constexpr span<T, Cnt> subspan() const { return {}; }
        \\};
        \\template <typename T, size_t N> span(T (&)[N]) -> span<T, N>;
        \\}
        \\namespace fxcrt {
        \\template <typename Src, typename Dst> void Copy(Src, Dst) {}
        \\template <typename Dst, typename V> void Fill(Dst, V) {}
        \\}
        \\struct ExternalMetric {
        \\    static int max() { return 99; }
        \\};
        \\int Copy(int a, int b);
        \\
    ;
    const src =
        \\#include "r1_misc_mock.h"
        \\
        \\struct Cfg {
        \\    static constexpr size_t kOff = 2;
        \\    static constexpr size_t kLen = 4;
        \\};
        \\
        \\// Defect 7: nested template args + `::` inside subspan + shift expression
        \\pdfium::span<const uint8_t, 4> slice_cfg(pdfium::span<const uint8_t> s) {
        \\    return s.subspan<Cfg::kOff, (1 << 2)>();
        \\}
        \\
        \\// Defect 8: span param passed to fxcrt::Fill/Copy must NOT become `var dst = dst_arg;`
        \\// and string literal into span must NOT emit `&"abc"`.
        \\void fill_and_copy(pdfium::span<uint8_t> dst) {
        \\    fxcrt::Fill(dst, static_cast<uint8_t>(0));
        \\    fxcrt::Copy(pdfium::span<const char>("abc"), dst);
        \\}
        \\
        \\// Defect 9: unrelated `ExternalMetric::max()` and `Copy(int, int)` must NOT be hijacked!
        \\int keep_unrelated(int a, int b) {
        \\    return ExternalMetric::max() + Copy(a, b);
        \\}
        \\
        \\// Defect 10: reassigned param `x` colliding with existing param `x_arg`
        \\int param_collision(int x, int x_arg) {
        \\    x += x_arg;
        \\    return x;
        \\}
        \\
        \\// Defect 11: anonymous namespace template & abstract interface must omit `pub`
        \\namespace {
        \\template <typename T>
        \\struct AnonBox { T v; };
        \\template <typename T>
        \\T anon_id(T v) { return v; }
        \\class AnonIface {
        \\public:
        \\    virtual int get() const = 0;
        \\    virtual ~AnonIface() {}
        \\};
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = hdr_path, .data = mock_hdr });
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", work_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{ .source_file = cpp_path }, .{
        .io = io,
    });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    // Defect 7: Cfg.kOff and (1 << 2) recovered cleanly!
    try testing.expect(std.mem.find(u8, res.zig_source, "s[Cfg.kOff..][0..(1 << 2)]") != null);
    // Defect 8: span param stays immutable and string literal coerces directly.
    const res_imp = try CppTranslator.translateJson(allocator, norm_json, .{ .source_file = "/proj/src/main.cpp" }, .{
        .extra_imports = &.{.{ .symbol = "Mod", .module_path = "a\"b\\c.zig" }},
    });
    defer allocator.free(res_imp.zig_source);
    try testing.expect(std.mem.find(u8, res_imp.zig_source, "const Mod = @import(\"a\\\"b\\\\c.zig\").Mod;") != null);

    // Defect 8: `dst` stays plain param (not mutated), `"abc"` coerces without `&`!
    try testing.expect(std.mem.find(u8, res.zig_source, "pub fn fill_and_copy(dst: []u8) void") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "const _src = \"abc\";") != null);
    // Defect 9: `ExternalMetric::max()` NOT turned into `std.math.maxInt`, `Copy(a, b)` NOT turned into `@memcpy` and `b` not mutated!
    try testing.expect(std.mem.find(u8, res.zig_source, "maxInt") == null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub fn keep_unrelated(a: i32, b: i32) i32") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "Copy(a, b)") != null);
    // Defect 10: no duplicate `x_arg` param name!
    try testing.expect(std.mem.find(u8, res.zig_source, "x_arg_1: i32, x_arg: i32") != null);
    // Defect 11: anonymous namespace template & interface must NOT have `pub`!
    try testing.expect(std.mem.find(u8, res.zig_source, "pub fn AnonBox(") == null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub fn anon_id(") == null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const AnonIface = struct {") == null);

    // Verify Sema on the self-contained functions (strip `keep_unrelated` which calls external `ExternalMetric::max`).
    const cut_pos = std.mem.find(u8, res.zig_source, "pub fn keep_unrelated") orelse res.zig_source.len;
    const after_keep = std.mem.find(u8, res.zig_source, "pub fn param_collision") orelse res.zig_source.len;
    const check_src = try std.mem.concat(allocator, u8, &.{ res.zig_source[0..cut_pos], res.zig_source[after_keep..] });
    defer allocator.free(check_src);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = check_src });
    const sema = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-obj", "-fno-emit-bin", zig_gen_path },
    });
    defer allocator.free(sema.stdout);
    defer allocator.free(sema.stderr);
    if (sema.term != .exited or sema.term.exited != 0) {
        std.debug.print("r1_misc Sema failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            check_src,
            sema.stderr,
        });
        return error.ZigSemaFailed;
    }
}

test "phase 3 R2: shift RHS compound literals & mixed-sign compound /= %=" {
    const allocator = testing.allocator;
    const io = testing.io;

    const work_dir = "/tmp/zest-cpp-parity-test";
    try Io.Dir.cwd().createDirPath(io, work_dir);
    const cpp_path = work_dir ++ "/r2_shift_div.cpp";
    const zig_gen_path = work_dir ++ "/r2_shift_div_gen.zig";
    const zig_harness_path = work_dir ++ "/r2_shift_div_test.zig";

    const src =
        \\#include <stdint.h>
        \\
        \\// R2.1: compound literal expressions on shift RHS emit concrete fixed-width
        \\// types in Zig (`u32`/`i32`) and MUST be wrapped with `@intCast(...)`.
        \\uint32_t shift_compound_rhs(uint32_t x) {
        \\    uint32_t a = x >> (32u - 5u);
        \\    uint32_t b = x << (1 << 2);
        \\    return a + b;
        \\}
        \\
        \\// R2.2: mixed-sign CompoundAssignOperator `/=` and `%=` must preserve
        \\// C++20 two's-complement semantics without trapping on negative LHS
        \\// or high-bit-set unsigned quotient cast back to signed.
        \\int32_t mixed_div_i32_u32(int32_t x, uint32_t d) {
        \\    x /= d;
        \\    return x;
        \\}
        \\int32_t mixed_div_highbit(int32_t y) {
        \\    y /= 1u;
        \\    return y;
        \\}
        \\int8_t mixed_div_i8_u32(int8_t z) {
        \\    z /= 2u;
        \\    return z;
        \\}
        \\int32_t mixed_rem_i32_u32(int32_t x, uint32_t d) {
        \\    x %= d;
        \\    return x;
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{ .source_path = cpp_path });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{ .source_file = cpp_path }, .{
        .io = io,
    });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    // R2.1: compound literal RHS on shifts MUST be wrapped with `@intCast(...)`.
    try testing.expect(std.mem.find(u8, res.zig_source, "x >> @intCast((@as(u32, 32) -% 5))") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "x << @intCast((@as(i32, 1) << 2))") != null);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });

    const harness =
        \\const std = @import("std");
        \\const m = @import("r2_shift_div_gen.zig");
        \\test "R2 shift RHS and mixed-sign /= %=" {
        \\    // R2.1: (0x80000001 >> 27) + (0x80000001 << 4) == 0x10 + 0x10 == 0x20
        \\    try std.testing.expectEqual(@as(u32, 0x20), m.shift_compound_rhs(0x80000001));
        \\    // R2.2: C++20 bit-for-bit mixed-sign /= and %=
        \\    // (int32_t)((uint32_t)(-10) / 3u) == 0xFFFFFFF6 / 3 == 1431655762
        \\    try std.testing.expectEqual(@as(i32, 1431655762), m.mixed_div_i32_u32(-10, 3));
        \\    // (int32_t)((uint32_t)(-10) / 1u) == -10 (high bit set back to signed!)
        \\    try std.testing.expectEqual(@as(i32, -10), m.mixed_div_highbit(-10));
        \\    // (int8_t)((uint32_t)(int8_t)(-4) / 2u) == (int8_t)(0x7FFFFFFE) == -2
        \\    try std.testing.expectEqual(@as(i8, -2), m.mixed_div_i8_u32(-4));
        \\    // (int32_t)((uint32_t)(-10) % 3u) == 0xFFFFFFF6 % 3 == 0
        \\    try std.testing.expectEqual(@as(i32, 0), m.mixed_rem_i32_u32(-10, 3));
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_harness_path, .data = harness });
    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", zig_harness_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("r2_shift_div failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "phase 3 R3: runtime ternary of comptime numeric literals in arithmetic/bitwise" {
    const allocator = testing.allocator;
    const io = testing.io;

    const work_dir = "/tmp/zest-cpp-parity-test";
    try Io.Dir.cwd().createDirPath(io, work_dir);
    const cpp_path = work_dir ++ "/r3_ternary.cpp";
    const zig_gen_path = work_dir ++ "/r3_ternary_gen.zig";
    const zig_harness_path = work_dir ++ "/r3_ternary_test.zig";

    const src =
        \\#include <stdint.h>
        \\
        \\uint32_t aes_rconst_step(uint32_t r) {
        \\    uint32_t x = (r & 128) ? 27 : 0;
        \\    uint32_t y = ((r & 127) << 1) ^ ((r & 128) ? 27 : 0);
        \\    uint32_t z = ((r & 127) << 1) ^ ((r & 128) ? 27u : 0u);
        \\    return (x ^ x) + y + (z ^ z);
        \\}
        \\
        \\int32_t ternary_signed_neg(uint32_t r) {
        \\    return ((r & 1) ? -1 : 1) + 10;
        \\}
        \\
        \\double ternary_float_lit(uint32_t r) {
        \\    return 1.0 + ((r & 1) ? 1.5 : 2.5);
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{ .source_path = cpp_path });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{ .source_file = cpp_path }, .{
        .io = io,
    });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });

    const harness =
        \\const std = @import("std");
        \\const m = @import("r3_ternary_gen.zig");
        \\test "runtime ternary comptime numeric literals" {
        \\    // r = 0x80: ((0x80 & 0x7f) << 1) ^ 0x1b == 0x1b == 27
        \\    try std.testing.expectEqual(@as(u32, 27), m.aes_rconst_step(0x80));
        \\    // r = 0x01: ((0x01 & 0x7f) << 1) ^ 0 == 2
        \\    try std.testing.expectEqual(@as(u32, 2), m.aes_rconst_step(0x01));
        \\    try std.testing.expectEqual(@as(i32, 9), m.ternary_signed_neg(1));
        \\    try std.testing.expectEqual(@as(i32, 11), m.ternary_signed_neg(0));
        \\    try std.testing.expectApproxEqAbs(@as(f64, 2.5), m.ternary_float_lit(1), 1e-9);
        \\    try std.testing.expectApproxEqAbs(@as(f64, 3.5), m.ternary_float_lit(0), 1e-9);
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_harness_path, .data = harness });
    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", zig_harness_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("r3_ternary failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "phase 4: auto-imports across multi-file C++ headers and sources" {
    const allocator = testing.allocator;
    const io = testing.io;

    const work_dir = "/tmp/zest-cpp-phase4-autoimp";
    const inc_dir = work_dir ++ "/include";
    const src_dir = work_dir ++ "/src";
    const out_dir = work_dir ++ "/out";
    try Io.Dir.cwd().createDirPath(io, inc_dir);
    try Io.Dir.cwd().createDirPath(io, src_dir);
    try Io.Dir.cwd().createDirPath(io, out_dir ++ "/include");
    try Io.Dir.cwd().createDirPath(io, out_dir ++ "/src");

    // Local project header defining a struct and a namespaced function.
    const vec_h_path = inc_dir ++ "/vec_ops.h";
    const vec_h_src =
        \\#pragma once
        \\struct Vec3 {
        \\    int x;
        \\    int y;
        \\    int z;
        \\    int dot_self() const { return x * x + y * y + z * z; }
        \\};
        \\namespace math {
        \\inline int triple(int v) { return v * 3; }
        \\}  // namespace math
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = vec_h_path, .data = vec_h_src });

    // Pure lifted vocabulary header (`span.h`) that MUST be skipped by auto-imports.
    const span_h_path = inc_dir ++ "/span.h";
    const span_h_src =
        \\#pragma once
        \\#include <stddef.h>
        \\namespace pdfium {
        \\template <typename T>
        \\class span {
        \\public:
        \\    span(const T* p, size_t n) : p_(p), n_(n) {}
        \\    size_t size() const { return n_; }
        \\    const T& operator[](size_t i) const { return p_[i]; }
        \\private:
        \\    const T* p_;
        \\    size_t n_;
        \\};
        \\}  // namespace pdfium
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = span_h_path, .data = span_h_src });

    // Consumer .cpp referencing Vec3 (with a redundant forward declaration) and math::triple from vec_ops.h plus pdfium::span from span.h.
    const use_cpp_path = src_dir ++ "/use_vec.cpp";
    const use_cpp_src =
        \\struct Vec3;
        \\#include "include/vec_ops.h"
        \\#include "include/span.h"
        \\
        \\int compute(Vec3 v, pdfium::span<const int> xs) {
        \\    int base = v.dot_self();
        \\    int bonus = math::triple(static_cast<int>(xs.size()));
        \\    return base + bonus;
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = use_cpp_path, .data = use_cpp_src });

    // 1. Translate header `vec_ops.h` -> `out/include/vec_ops.zig`
    const vec_json = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = vec_h_path,
        .extra_args = &.{ "-I", work_dir },
    });
    defer allocator.free(vec_json);
    const vec_res = try CppTranslator.translateJson(allocator, vec_json, .{
        .source_file = vec_h_path,
        .include_dirs = &.{work_dir},
        .project_root = work_dir,
    }, .{
        .io = io,
    });
    defer allocator.free(vec_res.zig_source);
    try testing.expectEqual(@as(usize, 0), vec_res.parse_error_count);
    const vec_zig_path = out_dir ++ "/include/vec_ops.zig";
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = vec_zig_path, .data = vec_res.zig_source });

    // 2. Translate consumer `use_vec.cpp` -> `out/src/use_vec.zig` with `auto_imports = true`!
    const use_json = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = use_cpp_path,
        .extra_args = &.{ "-I", work_dir },
    });
    defer allocator.free(use_json);
    const use_zig_path = out_dir ++ "/src/use_vec.zig";
    const use_res = try CppTranslator.translateJson(allocator, use_json, .{
        .source_file = use_cpp_path,
        .include_dirs = &.{work_dir},
        .project_root = work_dir,
    }, .{
        .io = io,
        .auto_imports = true,
        .project_root = work_dir,
        .out_dir = out_dir,
        .output_file = use_zig_path,
    });
    defer use_res.deinit(allocator);
    try testing.expectEqual(@as(usize, 0), use_res.parse_error_count);

    // Must auto-import `../include/vec_ops.zig` and NOT `span.zig`!
    try testing.expect(std.mem.find(u8, use_res.zig_source, "@import(\"../include/vec_ops.zig\")") != null);
    try testing.expect(std.mem.find(u8, use_res.zig_source, "span.zig") == null);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = use_zig_path, .data = use_res.zig_source });

    // 3. Compile & execute cross-module Zig test (harness sits at `out/` root so
    // `src/use_vec.zig` -> `../include/vec_ops.zig` stays inside the module path)!
    const harness_path = out_dir ++ "/autoimp_test.zig";
    const harness =
        \\const std = @import("std");
        \\const vec = @import("include/vec_ops.zig");
        \\const use = @import("src/use_vec.zig");
        \\test "auto-imported multi-file C++ translation executes" {
        \\    const v: vec.Vec3 = .{ .x = 2, .y = 3, .z = 4 };
        \\    const arr = [_]i32{ 10, 20, 30, 40 };
        \\    // dot_self = 4 + 9 + 16 = 29; triple(4) = 12; total = 41
        \\    try std.testing.expectEqual(@as(i32, 41), use.compute(v, &arr));
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = harness_path, .data = harness });
    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", harness_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("phase 4 auto-imports failed!\n--- use_vec.zig ---\n{s}\n--- STDERR ---\n{s}\n", .{
            use_res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "phase 4: class templates -> Zig comptime generics, non-type params, member typedefs" {
    const allocator = testing.allocator;
    const io = testing.io;

    const work_dir = "/tmp/zest-cpp-phase4-templates";
    try Io.Dir.cwd().createDirPath(io, work_dir);
    const cpp_path = work_dir ++ "/templates.cpp";
    const zig_gen_path = work_dir ++ "/templates_gen.zig";
    const zig_harness_path = work_dir ++ "/templates_test.zig";

    const src =
        \\#include <stdint.h>
        \\
        \\template <class BaseType>
        \\class SizeTemplate {
        \\public:
        \\    using ValueType = BaseType;
        \\    SizeTemplate(BaseType w, BaseType h) : width(w), height(h) {}
        \\    BaseType area() const { return width * height; }
        \\    BaseType width;
        \\    BaseType height;
        \\};
        \\using SizeI = SizeTemplate<int32_t>;
        \\using SizeF = SizeTemplate<float>;
        \\
        \\template <class T, unsigned S = 6>
        \\class PodBuf {
        \\public:
        \\    typedef T value_type;
        \\    static constexpr unsigned kShift = S;
        \\    T head;
        \\};
        \\
        \\struct RectF {
        \\    using SizeType = SizeF;
        \\    SizeType sz;
        \\    RectF(const SizeType& s) : sz(s) {}
        \\    float area() const { return sz.area(); }
        \\};
        \\
        \\struct Holder {
        \\    PodBuf<int32_t> buf;
        \\};
        \\
        \\int32_t test_size_i(int32_t w, int32_t h) {
        \\    SizeI s(w, h);
        \\    return s.area();
        \\}
        \\
        \\float test_rect_f(float w, float h) {
        \\    SizeF s(w, h);
        \\    RectF r(s);
        \\    return r.area();
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{ .source_path = cpp_path });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{ .source_file = cpp_path }, .{
        .io = io,
    });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    // Comptime generic instantiations instead of undeclared mangled typedefs!
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const SizeI = SizeTemplate(i32);") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const SizeF = SizeTemplate(f32);") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub fn PodBuf(comptime T: type, comptime S: u32) type") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "buf: PodBuf(i32, 6),") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const SizeType = SizeF;") != null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });

    const harness =
        \\const std = @import("std");
        \\const m = @import("templates_gen.zig");
        \\test "comptime generic class templates execute" {
        \\    try std.testing.expectEqual(@as(i32, 42), m.test_size_i(6, 7));
        \\    try std.testing.expectApproxEqAbs(@as(f32, 12.5), m.test_rect_f(2.5, 5.0), 1e-5);
        \\    const h: m.Holder = .{ .buf = .{ .head = 99 } };
        \\    try std.testing.expectEqual(@as(i32, 99), h.buf.head);
        \\    try std.testing.expectEqual(@as(u32, 6), @TypeOf(h.buf).kShift);
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_harness_path, .data = harness });
    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", zig_harness_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("phase 4 templates failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "phase 4: lzw paren compound assign, CheckedNumeric shl/shr/or, std::size, UnownedPtr/RetainPtr, Self disambiguation" {
    const allocator = testing.allocator;
    const io = testing.io;

    const work_dir = "/tmp/zest-cpp-phase4-idioms";
    try Io.Dir.cwd().createDirPath(io, work_dir);
    const cpp_path = work_dir ++ "/idioms.cpp";
    const zig_gen_path = work_dir ++ "/idioms_gen.zig";
    const zig_harness_path = work_dir ++ "/idioms_test.zig";

    const src =
        \\#include <stdint.h>
        \\#include <iterator>
        \\
        \\namespace pdfium {
        \\namespace internal {
        \\template <typename T>
        \\class CheckedNumeric {
        \\public:
        \\    CheckedNumeric(T v) : v_(v) {}
        \\    bool IsValid() const { return true; }
        \\    T ValueOrDie() const { return v_; }
        \\    T ValueOrDefault(T d) const { return v_; }
        \\    template <typename U> CheckedNumeric& operator<<=(U s) { v_ <<= s; return *this; }
        \\    template <typename U> CheckedNumeric& operator>>=(U s) { v_ >>= s; return *this; }
        \\    template <typename U> CheckedNumeric& operator|=(U m) { v_ |= m; return *this; }
        \\private:
        \\    T v_;
        \\};
        \\}  // namespace internal
        \\template <typename T>
        \\class UnownedPtr {
        \\public:
        \\    UnownedPtr() : p_(nullptr) {}
        \\    UnownedPtr(T* p) : p_(p) {}
        \\    T* Get() const { return p_; }
        \\    T* operator->() const { return p_; }
        \\    explicit operator bool() const { return p_ != nullptr; }
        \\private:
        \\    T* p_;
        \\};
        \\template <typename T>
        \\class RetainPtr {
        \\public:
        \\    RetainPtr() : p_(nullptr) {}
        \\    RetainPtr(T* p) : p_(p) {}
        \\    T* Get() const { return p_; }
        \\    T* operator->() const { return p_; }
        \\    explicit operator bool() const { return p_ != nullptr; }
        \\private:
        \\    T* p_;
        \\};
        \\}  // namespace pdfium
        \\
        \\using FX_SAFE_UINT32 = pdfium::internal::CheckedNumeric<uint32_t>;
        \\
        \\static constexpr uint16_t kQeTable[4] = { 10, 20, 30, 40 };
        \\
        \\struct BitReader {
        \\    uint8_t cur;
        \\    uint8_t getCurByte() const { return cur; }
        \\};
        \\
        \\struct Decoder {
        \\    pdfium::UnownedPtr<BitReader> stream_;
        \\    pdfium::RetainPtr<BitReader> backup_;
        \\    Decoder(BitReader* s) : stream_(s), backup_(s) {}
        \\    uint8_t read() const {
        \\        if (stream_) {
        \\            return stream_->getCurByte();
        \\        }
        \\        return 0;
        \\    }
        \\    bool hasBackup() const { return static_cast<bool>(backup_.Get()); }
        \\};
        \\
        \\size_t table_len() {
        \\    return std::size(kQeTable);
        \\}
        \\
        \\uint32_t checked_lzw_shift(uint8_t byte_val, uint8_t bits_left, uint32_t store) {
        \\    FX_SAFE_UINT32 safe_code = byte_val;
        \\    (safe_code <<= bits_left);
        \\    (safe_code |= store);
        \\    if (!safe_code.IsValid()) return 0xFFFFFFFFu;
        \\    return safe_code.ValueOrDie();
        \\}
        \\
        \\uint32_t checked_rshift(uint32_t val, int shift) {
        \\    FX_SAFE_UINT32 s = val;
        \\    s >>= shift;
        \\    return s.ValueOrDefault(999u);
        \\}
        \\
        \\uint32_t paren_plain_assign(uint32_t a) {
        \\    uint32_t x = 0;
        \\    (x = a + 1u);
        \\    (x += 2u);
        \\    return x;
        \\}
        \\
        \\namespace fxcodec {
        \\struct BasicModule {
        \\    struct Entry { int code; };
        \\    int id;
        \\    BasicModule::Entry entry;
        \\    BasicModule(int v) : id(v), entry{v} {}
        \\    BasicModule(const BasicModule& other) : id(other.id), entry(other.entry) {}
        \\    BasicModule& operator=(const BasicModule& other) {
        \\        id = other.id;
        \\        return *this;
        \\    }
        \\};
        \\}  // namespace fxcodec
        \\using BasicModule = fxcodec::BasicModule;
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{ .source_path = cpp_path });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{ .source_file = cpp_path }, .{
        .io = io,
    });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try testing.expect(std.mem.find(u8, res.zig_source, "safe_code.shlAssign(") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "safe_code.bitOrAssign(") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "stream_: ?*BitReader,") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "backup_: ?*BitReader,") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "(kQeTable).len") != null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });

    const harness =
        \\const std = @import("std");
        \\const m = @import("idioms_gen.zig");
        \\test "lzw shifts, std::size, smart ptrs, Self disambiguation" {
        \\    try std.testing.expectEqual(@as(usize, 4), m.table_len());
        \\    // Valid shift & OR: (0x55 << 8) | 0x0A == 0x550A
        \\    try std.testing.expectEqual(@as(u32, 0x550A), m.checked_lzw_shift(0x55, 8, 0x0A));
        \\    // Overflow shift (>= 32) marks invalid -> sentinel 0xFFFFFFFF
        \\    try std.testing.expectEqual(@as(u32, 0xFFFFFFFF), m.checked_lzw_shift(0x01, 32, 0));
        \\    // Bits shifted out of u32 marks invalid -> sentinel 0xFFFFFFFF
        \\    try std.testing.expectEqual(@as(u32, 0xFFFFFFFF), m.checked_lzw_shift(0xFF, 28, 0));
        \\    // Valid rshift vs negative / >=32 rshift
        \\    try std.testing.expectEqual(@as(u32, 8), m.checked_rshift(32, 2));
        \\    try std.testing.expectEqual(@as(u32, 999), m.checked_rshift(32, -1));
        \\    try std.testing.expectEqual(@as(u32, 999), m.checked_rshift(32, 32));
        \\    // Parenthesized assignments
        \\    try std.testing.expectEqual(@as(u32, 13), m.paren_plain_assign(10));
        \\    // UnownedPtr & RetainPtr lifting
        \\    var br: m.BitReader = .{ .cur = 0xAB };
        \\    const dec = m.Decoder.init(&br);
        \\    try std.testing.expectEqual(@as(u8, 0xAB), dec.read());
        \\    try std.testing.expect(dec.hasBackup());
        \\    const empty_dec = m.Decoder.init(null);
        \\    try std.testing.expectEqual(@as(u8, 0), empty_dec.read());
        \\    try std.testing.expect(!empty_dec.hasBackup());
        \\    // BasicModule with top-level re-export compiles cleanly (Self disambiguation)
        \\    var bm1 = m.BasicModule.init(7);
        \\    const bm2 = m.BasicModule.init_2(&bm1);
        \\    try std.testing.expectEqual(@as(i32, 7), bm2.id);
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_harness_path, .data = harness });
    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", zig_harness_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("phase 4 idioms failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "phase 4: comptime GMock matchers + EXPECT_EQ stream + TEST_F fixture + TEST_P" {
    const allocator = testing.allocator;
    const io = testing.io;

    const work_dir = "/tmp/zest-cpp-phase4-gmock";
    const shim_dir = work_dir ++ "/zest-gtest-shim";
    try Io.Dir.cwd().createDirPath(io, work_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    const cpp_path = work_dir ++ "/gmock_sample_unittest.cpp";
    const zig_gen_path = work_dir ++ "/gmock_sample_unittest.zig";

    const src =
        \\#include <stdint.h>
        \\#include <optional>
        \\#include <string_view>
        \\#include <vector>
        \\#include "testing/gmock/include/gmock/gmock.h"
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\using ::testing::AllOf;
        \\using ::testing::AnyOf;
        \\using ::testing::ElementsAre;
        \\using ::testing::ElementsAreArray;
        \\using ::testing::Eq;
        \\using ::testing::Ge;
        \\using ::testing::Gt;
        \\using ::testing::HasSubstr;
        \\using ::testing::IsEmpty;
        \\using ::testing::Le;
        \\using ::testing::Lt;
        \\using ::testing::Ne;
        \\using ::testing::Not;
        \\using ::testing::Optional;
        \\using ::testing::SizeIs;
        \\
        \\TEST(GMockMatchers, ContainersAndPredicates) {
        \\    const uint8_t buf[3] = { 10, 20, 30 };
        \\    EXPECT_EQ(30, buf[2]) << "index " << 2;
        \\    EXPECT_THAT(buf, ElementsAre(10, 20, 30));
        \\    EXPECT_THAT(buf, SizeIs(3));
        \\
        \\    std::vector<int> vec;
        \\    EXPECT_THAT(vec, IsEmpty());
        \\    vec.push_back(10);
        \\    vec.push_back(20);
        \\    vec.push_back(30);
        \\    const int expected[3] = { 10, 20, 30 };
        \\    EXPECT_THAT(vec, ElementsAreArray(expected));
        \\    EXPECT_THAT(vec, Not(IsEmpty()));
        \\
        \\    int val = 12;
        \\    EXPECT_THAT(val, AllOf(Ge(5), Le(15), Ne(10)));
        \\    EXPECT_THAT(val, AnyOf(Eq(12), Lt(0)));
        \\    EXPECT_THAT(val, Not(Gt(100)));
        \\
        \\    std::string_view msg = "hello world from pdfium";
        \\    EXPECT_THAT(msg, HasSubstr("world"));
        \\
        \\    std::optional<int> opt = 42;
        \\    EXPECT_THAT(opt, Optional(Eq(42)));
        \\}
        \\
        \\static int g_teardown_count = 0;
        \\
        \\class CounterFixture : public testing::Test {
        \\protected:
        \\    void SetUp() override { count_ = 10; }
        \\    void TearDown() override { g_teardown_count += 1; }
        \\    int doubled() const { return count_ * 2; }
        \\    int count_ = 0;
        \\};
        \\
        \\TEST_F(CounterFixture, RunsSetupAndHelpers) {
        \\    EXPECT_EQ(10, count_);
        \\    count_ += 5;
        \\    EXPECT_EQ(30, doubled());
        \\}
        \\
        \\class SquareParamTest : public testing::TestWithParam<int> {};
        \\
        \\TEST_P(SquareParamTest, SquaresPositive) {
        \\    int p = GetParam();
        \\    EXPECT_THAT(p * p, Ge(4));
        \\    EXPECT_EQ(p * p, p * p);
        \\}
        \\
        \\INSTANTIATE_TEST_SUITE_P(Small, SquareParamTest, testing::Values(2, 3, 5));
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{
        .io = io,
    });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try testing.expect(std.mem.find(u8, res.zig_source, "zest_gmock") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "test \"GMockMatchers.ContainersAndPredicates\"") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "test \"CounterFixture.RunsSetupAndHelpers\"") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "test \"SquareParamTest.SquaresPositive\"") != null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });

    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("phase 4 gmock failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "phase 4 R1: incomplete template specs, bool/enum/neg non-type params, UnownedPtr<const T*>, remAssign, vector::back, i0, size guard" {
    const allocator = testing.allocator;
    const io = testing.io;

    const work_dir = "/tmp/zest-cpp-phase4-r1-core";
    try Io.Dir.cwd().createDirPath(io, work_dir);
    const cpp_path = work_dir ++ "/r1_core.cpp";
    const zig_gen_path = work_dir ++ "/r1_core_gen.zig";
    const zig_harness_path = work_dir ++ "/r1_core_test.zig";

    const src =
        \\#include <stdint.h>
        \\#include <iterator>
        \\#include <vector>
        \\
        \\// Defect 1: Forward-declared ClassTemplateDecl + uninstantiated alias specialization
        \\template <class T> class Pt;
        \\template <class T> class Pt {
        \\public:
        \\    T x = 0;
        \\    T y = 0;
        \\    Pt() = default;
        \\    Pt(T nx, T ny) : x(nx), y(ny) {}
        \\    T sum() const { return x + y; }
        \\};
        \\using Pt16 = Pt<int16_t>;  // never instantiated -> incomplete specialization!
        \\using Pt32 = Pt<int32_t>;
        \\
        \\// Defect 2: bool, enum, and negative non-type template parameters
        \\enum class Mode { Fast = 1, Safe = 2 };
        \\template <typename T, bool Flag = true, int Bias = -3, Mode M = Mode::Fast>
        \\struct ConfigBox {
        \\    T val;
        \\    static constexpr bool kFlag = Flag;
        \\    static constexpr int kBias = Bias;
        \\};
        \\struct ConfigHolder {
        \\    ConfigBox<int32_t> def_cfg;
        \\    ConfigBox<int32_t, false, 7, Mode::Safe> custom_cfg;
        \\};
        \\
        \\// Defect 3: CheckedNumeric::operator%= truncated remainder & INT32_MIN % -1
        \\namespace pdfium {
        \\namespace internal {
        \\template <typename T>
        \\class CheckedNumeric {
        \\public:
        \\    CheckedNumeric(T v) : v_(v) {}
        \\    bool IsValid() const { return true; }
        \\    T ValueOrDefault(T d) const { return v_; }
        \\    template <typename U> CheckedNumeric& operator%=(U rhs) { v_ %= rhs; return *this; }
        \\private:
        \\    T v_;
        \\};
        \\}  // namespace internal
        \\template <typename T> class UnownedPtr {
        \\public:
        \\    UnownedPtr(T* p) : p_(p) {}
        \\    T* Get() const { return p_; }
        \\private:
        \\    T* p_;
        \\};
        \\}  // namespace pdfium
        \\using FX_SAFE_INT32 = pdfium::internal::CheckedNumeric<int32_t>;
        \\
        \\int32_t checked_rem(int32_t a, int32_t b) {
        \\    FX_SAFE_INT32 s = a;
        \\    s %= b;
        \\    return s.ValueOrDefault(-9999);
        \\}
        \\
        \\// Defect 13: UnownedPtr<const int> vs UnownedPtr<const int*> vs UnownedPtr<int* const>
        \\struct PtrQuals {
        \\    pdfium::UnownedPtr<const int32_t> p_const_int;
        \\    pdfium::UnownedPtr<const int32_t*> p_ptr_to_const;
        \\    pdfium::UnownedPtr<int32_t* const> p_const_ptr;
        \\};
        \\
        \\// Defect 14a: vector::back() on non-trivial rvalue must not double-evaluate
        \\static int g_make_vec_calls = 0;
        \\std::vector<int32_t> make_vec() {
        \\    g_make_vec_calls += 1;
        \\    std::vector<int32_t> v;
        \\    v.push_back(11);
        \\    v.push_back(22);
        \\    return v;
        \\}
        \\int32_t get_last_once() {
        \\    return make_vec().back();
        \\}
        \\
        \\// Defect 14b: `i0` and `u0` parameter names shadow Zig primitives and must be escaped
        \\int32_t use_i0_u0(int32_t i0, uint32_t u0) {
        \\    return i0 + static_cast<int32_t>(u0);
        \\}
        \\
        \\// Defect 14c: unrelated external `size(CustomBox)` must NOT be hijacked into `.len`
        \\struct CustomBox { int w; };
        \\int size(CustomBox b);
        \\int call_custom_size(CustomBox b) { return size(b); }
        \\
        \\int32_t use_pt32(int32_t a, int32_t b) {
        \\    Pt32 p(a, b);
        \\    return p.sum();
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{ .source_path = cpp_path });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{ .source_file = cpp_path }, .{
        .io = io,
    });
    defer res.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    // Defect 1: Pt_i16 (incomplete spec!) must NOT be emitted as an empty struct!
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const Pt_i16 = struct") == null);
    // Defect 2: bool false & negative default -3 emitted cleanly
    try testing.expect(std.mem.find(u8, res.zig_source, "ConfigBox(i32, true, -3") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "Flag == true") != null or
        std.mem.find(u8, res.zig_source, "Flag == false") != null);
    // Defect 13: exact pointer-to-const vs const-pointer distinctions!
    try testing.expect(std.mem.find(u8, res.zig_source, "p_const_int: ?*const i32,") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "p_ptr_to_const: ?*?*const i32,") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "p_const_ptr: ?*const ?*i32,") != null);
    // Defect 14b: i0 and u0 escaped
    try testing.expect(std.mem.find(u8, res.zig_source, "@\"i0\": i32, @\"u0\": u32") != null);
    // Defect 14c: custom `size(b)` NOT hijacked into `(b).len`!
    try testing.expect(std.mem.find(u8, res.zig_source, "return size(b);") != null);

    // Strip `extern "c" fn size` / `call_custom_size` for live Zig runtime test
    const cut_pos = std.mem.find(u8, res.zig_source, "pub fn call_custom_size") orelse res.zig_source.len;
    const after_pos = std.mem.find(u8, res.zig_source, "pub fn use_pt32") orelse res.zig_source.len;
    const runnable = try std.mem.concat(allocator, u8, &.{ res.zig_source[0..cut_pos], res.zig_source[after_pos..] });
    defer allocator.free(runnable);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = runnable });

    const harness =
        \\const std = @import("std");
        \\const m = @import("r1_core_gen.zig");
        \\test "R1 core defects runtime verification" {
        \\    // Defect 1: uninstantiated Pt16 resolves to full generic struct with fields & methods!
        \\    const p16: m.Pt16 = .{ .x = 12, .y = 30 };
        \\    try std.testing.expectEqual(@as(i16, 42), p16.sum());
        \\    try std.testing.expectEqual(@as(i32, 17), m.use_pt32(8, 9));
        \\    // Defect 2: non-type bool & negative defaults execute!
        \\    const ch: m.ConfigHolder = .{ .def_cfg = .{ .val = 1 }, .custom_cfg = .{ .val = 2 } };
        \\    try std.testing.expectEqual(true, @TypeOf(ch.def_cfg).kFlag);
        \\    try std.testing.expectEqual(@as(i32, -3), @TypeOf(ch.def_cfg).kBias);
        \\    try std.testing.expectEqual(false, @TypeOf(ch.custom_cfg).kFlag);
        \\    try std.testing.expectEqual(@as(i32, 7), @TypeOf(ch.custom_cfg).kBias);
        \\    // Defect 3: CheckedNumeric remAssign C++ truncated remainder & overflow!
        \\    try std.testing.expectEqual(@as(i32, 1), m.checked_rem(7, -3));
        \\    try std.testing.expectEqual(@as(i32, -1), m.checked_rem(-7, 3));
        \\    try std.testing.expectEqual(@as(i32, -1), m.checked_rem(-7, -3));
        \\    try std.testing.expectEqual(@as(i32, -9999), m.checked_rem(7, 0));
        \\    try std.testing.expectEqual(@as(i32, -9999), m.checked_rem(std.math.minInt(i32), -1));
        \\    // Defect 14a: vector::back() evaluates make_vec() strictly once!
        \\    m.g_make_vec_calls = 0;
        \\    try std.testing.expectEqual(@as(i32, 22), m.get_last_once());
        \\    try std.testing.expectEqual(@as(i32, 1), m.g_make_vec_calls);
        \\    // Defect 14b: i0/u0 escaped params
        \\    try std.testing.expectEqual(@as(i32, 15), m.use_i0_u0(10, 5));
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_harness_path, .data = harness });
    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_harness_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("phase 4 R1 core failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            runnable,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "phase 4 R1: zest_gmock NaN, slice valueEql, HasSubstr stack/null safety, EXPECT_STREQ, TEST_F static/SetUp/deinit, helper !void" {
    const allocator = testing.allocator;
    const io = testing.io;

    const work_dir = "/tmp/zest-cpp-phase4-r1-gmock";
    const shim_dir = work_dir ++ "/zest-gtest-shim";
    try Io.Dir.cwd().createDirPath(io, work_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    const cpp_path = work_dir ++ "/r1_gmock_unittest.cpp";
    const zig_gen_path = work_dir ++ "/r1_gmock_unittest.zig";

    const src =
        \\#include <math.h>
        \\#include <stdint.h>
        \\#include <string_view>
        \\#include "testing/gmock/include/gmock/gmock.h"
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\using ::testing::Eq;
        \\using ::testing::Ge;
        \\using ::testing::Gt;
        \\using ::testing::HasSubstr;
        \\using ::testing::Le;
        \\using ::testing::Lt;
        \\using ::testing::Ne;
        \\using ::testing::Not;
        \\
        \\// Defect 6c: helper function containing EXPECT_* must become `!void` and be `try`-called!
        \\void CheckValueHelper(int expected, int actual) {
        \\    EXPECT_EQ(expected, actual);
        \\}
        \\
        \\TEST(R1Gmock, NaNAndSlicesAndStrings) {
        \\    // Defect 5a: NaN comparisons must not panic and must follow IEEE-754!
        \\    double nan_val = NAN;
        \\    EXPECT_THAT(nan_val, Not(Eq(nan_val)));
        \\    EXPECT_THAT(nan_val, Ne(nan_val));
        \\    EXPECT_THAT(nan_val, Not(Lt(1.0)));
        \\    EXPECT_THAT(nan_val, Not(Le(1.0)));
        \\    EXPECT_THAT(nan_val, Not(Gt(1.0)));
        \\    EXPECT_THAT(nan_val, Not(Ge(1.0)));
        \\
        \\    // Defect 5b: distinct runtime byte buffers must compare by VALUE, not pointer identity!
        \\    char a_buf[4] = { 'a', 'b', 'c', 0 };
        \\    char b_buf[4] = { 'a', 'b', 'c', 0 };
        \\    std::string_view sv_a(a_buf, 3);
        \\    std::string_view sv_b(b_buf, 3);
        \\    EXPECT_THAT(sv_a, Eq(sv_b));
        \\
        \\    // Defect 4: HasSubstr on stack array AND nullable C-string (no dangling ptr!)
        \\    const char stack_arr[6] = { 'h', 'e', 'l', 'l', 'o', 0 };
        \\    EXPECT_THAT(stack_arr, HasSubstr("ell"));
        \\    const char* cstr = "alpha-beta";
        \\    const char* null_cstr = nullptr;
        \\    EXPECT_THAT(cstr, HasSubstr("beta"));
        \\    EXPECT_THAT(null_cstr, Not(HasSubstr("beta")));
        \\
        \\    // Defect 7: EXPECT_STREQ / EXPECT_STRNE on nullable C-strings
        \\    EXPECT_STREQ(cstr, "alpha-beta");
        \\    EXPECT_STRNE(cstr, "gamma");
        \\    EXPECT_STRNE(cstr, null_cstr);
        \\    EXPECT_STREQ(null_cstr, null_cstr);
        \\
        \\    // Defect 6c: call helper returning `!void`
        \\    CheckValueHelper(42, 42);
        \\}
        \\
        \\// Defect 6a & 6b: TEST_F fixture with static constexpr, error-returning SetUp, and destructor!
        \\static int g_dtor_runs = 0;
        \\class RichFixture : public testing::Test {
        \\public:
        \\    static constexpr int kBase = 100;
        \\    ~RichFixture() override { g_dtor_runs += 1; }
        \\    void SetUp() override {
        \\        val_ = kBase;
        \\        EXPECT_EQ(100, val_);
        \\    }
        \\    int val_ = 0;
        \\};
        \\
        \\TEST_F(RichFixture, StaticConstAndSetupAssertAndDtor) {
        \\    EXPECT_EQ(kBase, val_);
        \\    CheckValueHelper(100, val_);
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{
        .io = io,
    });
    defer res.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });

    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("phase 4 R1 gmock failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "phase 4 R1: multi-level namespace auto-imports, scoped enum isolation, forward external template, self-import & path hardening" {
    const allocator = testing.allocator;
    const io = testing.io;

    const work_dir = "/tmp/zest-cpp-phase4-r1-autoimp";
    const inc_dir = work_dir ++ "/inc";
    const out_dir = work_dir ++ "/out";
    try Io.Dir.cwd().createDirPath(io, inc_dir);
    try Io.Dir.cwd().createDirPath(io, out_dir ++ "/inc");

    // Defect 8 & 9 & 10: nested namespaces with colliding leaf names (`ns::a::Item` & `ns::b::Item`),
    // scoped `enum class` vs unscoped `enum`, and forward-declared then defined external template
    // with a REQUIRED non-type template parameter (`template <typename T, unsigned N>`).
    const h1_path = inc_dir ++ "/mod_a.h";
    const h1_src =
        \\#pragma once
        \\namespace ns {
        \\namespace a {
        \\struct Item { int v; };
        \\template <typename T, unsigned N> class FixedBuf;
        \\enum class ScopedA { None = 0, One = 1 };
        \\enum UnscopedA { kUnscopedVal = 7 };
        \\}  // namespace a
        \\}  // namespace ns
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = h1_path, .data = h1_src });

    const h2_path = inc_dir ++ "/mod_b.h";
    const h2_src =
        \\#pragma once
        \\namespace ns {
        \\namespace a {
        \\template <typename T, unsigned N>
        \\class FixedBuf {
        \\public:
        \\    T arr[N];
        \\};
        \\}  // namespace a
        \\namespace b {
        \\struct Item { int w; };
        \\enum class ScopedB { None = 99 };
        \\}  // namespace b
        \\}  // namespace ns
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = h2_path, .data = h2_src });

    const use_path = work_dir ++ "/use_ns.cpp";
    const use_src =
        \\#include "inc/mod_a.h"
        \\#include "inc/mod_b.h"
        \\
        \\int combine(ns::a::Item a, ns::b::Item b, ns::a::FixedBuf<int, 4> buf) {
        \\    int r = a.v + b.w + buf.arr[0] + static_cast<int>(ns::a::kUnscopedVal);
        \\    return r;
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = use_path, .data = use_src });

    // Translate h1, h2, and use_ns with `--auto-imports`
    for ([_][]const u8{ h1_path, h2_path }) |hp| {
        const hj = try ClangAst.dumpClangAstJson(allocator, io, .{
            .source_path = hp,
            .extra_args = &.{ "-I", work_dir },
        });
        defer allocator.free(hj);
        const base = std.fs.path.basename(hp);
        const stem = base[0 .. base.len - 2];
        const out_f = try std.fmt.allocPrint(allocator, "{s}/inc/{s}.zig", .{ out_dir, stem });
        defer allocator.free(out_f);
        const hr = try CppTranslator.translateJson(allocator, hj, .{
            .source_file = hp,
            .include_dirs = &.{work_dir},
            .project_root = work_dir,
        }, .{
            .io = io,
            .auto_imports = true,
            .project_root = work_dir,
            .out_dir = out_dir,
            .output_file = out_f,
        });
        defer hr.deinit(allocator);
        try testing.expectEqual(@as(usize, 0), hr.parse_error_count);
        // Defect 11: must NEVER self-import itself!
        const self_imp = try std.fmt.allocPrint(allocator, "@import(\"{s}.zig\")", .{stem});
        defer allocator.free(self_imp);
        try testing.expect(std.mem.find(u8, hr.zig_source, self_imp) == null);
        try Io.Dir.cwd().writeFile(io, .{ .sub_path = out_f, .data = hr.zig_source });
    }

    const uj = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = use_path,
        .extra_args = &.{ "-I", work_dir },
    });
    defer allocator.free(uj);
    const use_out = out_dir ++ "/use_ns.zig";
    const ur = try CppTranslator.translateJson(allocator, uj, .{
        .source_file = use_path,
        .include_dirs = &.{work_dir},
        .project_root = work_dir,
    }, .{
        .io = io,
        .auto_imports = true,
        .project_root = work_dir,
        .out_dir = out_dir,
        .output_file = use_out,
    });
    defer ur.deinit(allocator);
    try testing.expectEqual(@as(usize, 0), ur.parse_error_count);
    // Defect 10: FixedBuf must be imported from `mod_b.zig` (the definition), NOT `mod_a.zig` (the forward decl)!
    try testing.expect(std.mem.find(u8, ur.zig_source, "_imp_mod_b.ns.a.FixedBuf") != null);
    // Defect 2: required non-type param `4` emitted as `FixedBuf(i32, 4)` (not `FixedBuf(i32, anyopaque)`)!
    try testing.expect(std.mem.find(u8, ur.zig_source, "ns.a.FixedBuf(i32, 4)") != null);
    // Defect 9: unscoped enum constant cast emits `@backingInt` (Zig 0.17 formatted `@intFromEnum`)!
    try testing.expect(std.mem.find(u8, ur.zig_source, "@backingInt(") != null or
        std.mem.find(u8, ur.zig_source, "@intFromEnum(") != null);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = use_out, .data = ur.zig_source });

    // Defect 12: computeRelativeZigImportPath coordinate-space & normalization checks!
    {
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const aa = arena.allocator();
        // Flat out_dir with null project_root
        const p1 = try CppTranslator.computeRelativeZigImportPath(aa, "/proj/sub/foo.h", null, "/out", "/out/bar.zig");
        try testing.expectEqualStrings("foo.zig", p1);
        // project_root set, out_dir null (same coordinate space as output_file!)
        const p2 = try CppTranslator.computeRelativeZigImportPath(aa, "/proj/inc/foo.h", "/proj", null, "/proj/src/bar.zig");
        try testing.expectEqualStrings("../inc/foo.zig", p2);
        // Path normalization collapses `..`
        const p3 = try CppTranslator.normalizePosixPath(aa, "/proj/src/../inc/./foo.h");
        try testing.expectEqualStrings("/proj/inc/foo.h", p3);
    }

    // Compile & execute multi-level auto-imported Zig module!
    const harness_path = out_dir ++ "/r1_autoimp_test.zig";
    const harness =
        \\const std = @import("std");
        \\const a = @import("inc/mod_a.zig");
        \\const b = @import("inc/mod_b.zig");
        \\const u = @import("use_ns.zig");
        \\test "multi-level namespace auto-imports and external template execute" {
        \\    const ia: a.ns.a.Item = .{ .v = 10 };
        \\    const ib: b.ns.b.Item = .{ .w = 20 };
        \\    const fb: b.ns.a.FixedBuf(i32, 4) = .{ .arr = .{ 5, 0, 0, 0 } };
        \\    // 10 + 20 + 5 + 7 == 42
        \\    try std.testing.expectEqual(@as(i32, 42), u.combine(ia, ib, fb));
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = harness_path, .data = harness });
    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", harness_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("phase 4 R1 auto-imports failed!\n--- use_ns.zig ---\n{s}\n--- STDERR ---\n{s}\n", .{
            ur.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "StreamingDeclExtractor: chunk-boundary invariance matches extractUserDecls" {
    const allocator = testing.allocator;
    const synthetic_json =
        \\{
        \\  "id": "0x1",
        \\  "kind": "TranslationUnitDecl",
        \\  "inner": [
        \\    {
        \\      "id": "0x2",
        \\      "kind": "TypedefDecl",
        \\      "isImplicit": true,
        \\      "name": "__int128_t",
        \\      "type": { "qualType": "__int128" },
        \\      "inner": [
        \\        { "id": "0x2a", "kind": "BuiltinType", "loc": { "file": "/usr/include/sys.h" } }
        \\      ]
        \\    },
        \\    {
        \\      "id": "0x3",
        \\      "kind": "NamespaceDecl",
        \\      "loc": { "file": "/usr/lib/libcxx/include/vector", "line": 10, "includedFrom": { "file": "/proj/foo.cpp" } },
        \\      "name": "std",
        \\      "inner": [
        \\        {
        \\          "id": "0x3a",
        \\          "kind": "FunctionDecl",
        \\          "loc": { "line": 12, "includedFrom": { "file": "/proj/foo.cpp" } },
        \\          "name": "file",
        \\          "value": "escaped \"file\": \"/wrong.h\" and \\\"includedFrom\\\": {}",
        \\          "inner": [
        \\            { "id": "0x3b", "kind": "CompoundStmt", "loc": { "file": "/usr/lib/libcxx/include/algorithm", "includedFrom": { "file": "/proj/foo.cpp" } } }
        \\          ]
        \\        }
        \\      ]
        \\    },
        \\    {
        \\      "id": "0x4",
        \\      "kind": "FunctionDecl",
        \\      "loc": { "line": 99 },
        \\      "name": "inherited_sys_fn",
        \\      "type": { "qualType": "void ()" }
        \\    },
        \\    {
        \\      "id": "0x5",
        \\      "kind": "NamespaceDecl",
        \\      "loc": { "file": "/proj/inc/helper.h", "line": 5 },
        \\      "name": "helper",
        \\      "inner": [
        \\        {
        \\          "id": "0x5a",
        \\          "kind": "ClassTemplateDecl",
        \\          "name": "Box",
        \\          "inner": [
        \\            { "id": "0x5b", "kind": "TemplateTypeParmDecl", "name": "T" },
        \\            {
        \\              "id": "0x5c",
        \\              "kind": "NonTypeTemplateParmDecl",
        \\              "name": "N",
        \\              "defaultArg": { "kind": "IntegerLiteral", "value": "8" }
        \\            },
        \\            { "id": "0x5d", "kind": "CXXRecordDecl", "name": "Box", "completeDefinition": true }
        \\          ]
        \\        },
        \\        {
        \\          "id": "0x5e",
        \\          "kind": "EnumDecl",
        \\          "name": "Flags",
        \\          "inner": [
        \\            { "id": "0x5f", "kind": "EnumConstantDecl", "name": "kReady" }
        \\          ]
        \\        }
        \\      ]
        \\    },
        \\    {
        \\      "id": "0x6",
        \\      "kind": "FunctionDecl",
        \\      "loc": { "file": "/proj/foo.cpp", "line": 1 },
        \\      "name": "alpha",
        \\      "type": { "qualType": "int ()" },
        \\      "inner": [
        \\        { "id": "0x6a", "kind": "CompoundStmt", "inner": [
        \\          { "id": "0x6b", "kind": "ReturnStmt", "inner": [
        \\            { "id": "0x6c", "kind": "IntegerLiteral", "type": { "qualType": "int" }, "value": "11" }
        \\          ]}
        \\        ]}
        \\      ]
        \\    },
        \\    {
        \\      "id": "0x7",
        \\      "kind": "FunctionDecl",
        \\      "loc": { "line": 2 },
        \\      "name": "beta",
        \\      "type": { "qualType": "int ()" },
        \\      "inner": [
        \\        { "id": "0x7a", "kind": "CompoundStmt", "inner": [
        \\          { "id": "0x7b", "kind": "ReturnStmt", "inner": [
        \\            { "id": "0x7c", "kind": "IntegerLiteral", "type": { "qualType": "int" }, "value": "22" }
        \\          ]}
        \\        ]}
        \\      ]
        \\    }
        \\  ]
        \\}
    ;

    const filter: ClangAst.FilterOptions = .{
        .source_file = "/proj/foo.cpp",
        .project_root = "/proj",
        .include_dirs = &.{"/proj/inc"},
    };

    var ref_parsed = try ClangAst.extractUserDecls(allocator, synthetic_json, filter);
    defer ref_parsed.deinit();
    const ref_zig = try CppTranslator.translateParsed(allocator, &ref_parsed, filter.source_file, .{});
    defer ref_zig.deinit(allocator);

    try testing.expectEqual(@as(usize, 2), ref_parsed.decls.len);
    try testing.expect(ref_parsed.external_symbols.len >= 3);

    for ([_]usize{ 1, 2, 3, 7, 17, 64, synthetic_json.len }) |chunk_sz| {
        var ext: ClangAst.StreamingDeclExtractor = .init(allocator, filter);
        defer ext.deinit();

        var off: usize = 0;
        while (off < synthetic_json.len) {
            const end = @min(off + chunk_sz, synthetic_json.len);
            try ext.feed(synthetic_json[off..end]);
            off = end;
        }
        var streamed = try ext.finish();
        defer streamed.deinit();

        try testing.expectEqual(ref_parsed.decls.len, streamed.decls.len);
        try testing.expectEqual(ref_parsed.decl_files.len, streamed.decl_files.len);
        for (ref_parsed.decl_files, streamed.decl_files) |rf, sf| {
            try testing.expectEqualStrings(rf.?, sf.?);
        }
        try testing.expectEqual(ref_parsed.external_symbols.len, streamed.external_symbols.len);
        for (ref_parsed.external_symbols, streamed.external_symbols) |rs, ss| {
            try testing.expectEqualStrings(rs.name, ss.name);
            try testing.expectEqualStrings(rs.file, ss.file);
            try testing.expectEqualStrings(rs.ns_prefix, ss.ns_prefix);
            try testing.expectEqualStrings(rs.enum_owner, ss.enum_owner);
            try testing.expectEqual(rs.is_class_template, ss.is_class_template);
            try testing.expectEqual(rs.is_definition, ss.is_definition);
            try testing.expectEqual(rs.template_params.len, ss.template_params.len);
        }

        const streamed_zig = try CppTranslator.translateParsed(allocator, &streamed, filter.source_file, .{});
        defer streamed_zig.deinit(allocator);
        try testing.expectEqualStrings(ref_zig.zig_source, streamed_zig.zig_source);
    }
}

test "streamClangAstDecls: byte-for-byte parity with dumpClangAstJson on C++20 STL + local header + auto-imports" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const ext_h = try std.fmt.allocPrint(allocator, "{s}/ext_math.h", .{work_dir});
    defer allocator.free(ext_h);
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = ext_h,
        .data =
        \\#pragma once
        \\struct ScalePair {
        \\    int factor;
        \\    int bias;
        \\};
        \\int apply_scale(ScalePair s, int x);
        \\
        ,
    });

    const paired_h = try std.fmt.allocPrint(allocator, "{s}/stream_sample.h", .{work_dir});
    defer allocator.free(paired_h);
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = paired_h,
        .data =
        \\#pragma once
        \\#include <vector>
        \\#include <algorithm>
        \\#include <cmath>
        \\#include "ext_math.h"
        \\
        \\/// Computes a scaled sum with STL includes present.
        \\int compute_stream_sum(ScalePair sp, int n);
        \\
        ,
    });

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/stream_sample.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = cpp_path,
        .data =
        \\#include "stream_sample.h"
        \\
        \\// Leading implementation comment must be preserved identically.
        \\int compute_stream_sum(ScalePair sp, int n) {
        \\    int acc = 0;
        \\    for (int i = 0; i < n; ++i) {
        \\        acc += apply_scale(sp, i);
        \\    }
        \\    return acc;
        \\}
        \\
        ,
    });

    const out_zig = try std.fmt.allocPrint(allocator, "{s}/stream_sample.zig", .{work_dir});
    defer allocator.free(out_zig);

    const dump_opts: ClangAst.DumpOptions = .{
        .source_path = cpp_path,
        .std_version = "c++20",
        .extra_args = &.{ "-I", work_dir },
    };
    const filter: ClangAst.FilterOptions = .{
        .source_file = cpp_path,
        .header_scope = .paired_header,
        .include_dirs = &.{work_dir},
        .project_root = work_dir,
    };
    const tr_opts: CppTranslator.TranslateOptions = .{
        .io = io,
        .preserve_comments = true,
        .auto_imports = true,
        .project_root = work_dir,
        .output_file = out_zig,
    };

    // 1. Buffered path
    const raw_json = try ClangAst.dumpClangAstJson(allocator, io, dump_opts);
    defer allocator.free(raw_json);
    const buffered = try CppTranslator.translateJson(allocator, raw_json, filter, tr_opts);
    defer buffered.deinit(allocator);

    // 2. Streaming pipe path
    var streamed_decls = try ClangAst.streamClangAstDecls(allocator, io, dump_opts, filter);
    defer streamed_decls.deinit();
    const streamed = try CppTranslator.translateParsed(allocator, &streamed_decls, cpp_path, tr_opts);
    defer streamed.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), buffered.parse_error_count);
    try testing.expectEqual(@as(usize, 0), streamed.parse_error_count);
    try testing.expectEqualStrings(buffered.zig_source, streamed.zig_source);
    try testing.expectEqual(buffered.referenced_headers.len, streamed.referenced_headers.len);
    for (buffered.referenced_headers, streamed.referenced_headers) |bh, sh| {
        try testing.expectEqualStrings(bh, sh);
    }
    // Verify comment preservation and auto-import actually fired.
    try testing.expect(std.mem.find(u8, streamed.zig_source, "Leading implementation comment") != null);
    try testing.expect(std.mem.find(u8, streamed.zig_source, "ext_math.zig") != null);
}

test "streamClangAstDecls: syntax error, large stderr warning burst without pipe deadlock, and isNoLlvmError" {
    const allocator = testing.allocator;
    const io = testing.io;

    // 1. Unit-test isNoLlvmError detection
    try testing.expect(ClangAst.isNoLlvmError("error: ZigCompilerNotBuiltWithLLVMExtensions\n"));
    try testing.expect(ClangAst.isNoLlvmError("foo.cpp:1:1: error: aro does not support compiling C objects yet\n"));
    try testing.expect(ClangAst.isNoLlvmError("error: `zig cc` and `zig c++` unavailable: compiler built without LLVM extensions\n"));
    try testing.expect(!ClangAst.isNoLlvmError("foo.cpp:3:5: error: use of undeclared identifier 'bar'\n"));

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    // 2. Invalid C++ syntax must fail cleanly with error.ClangFailed and real stderr diagnostic
    const bad_cpp = try std.fmt.allocPrint(allocator, "{s}/broken.cpp", .{work_dir});
    defer allocator.free(bad_cpp);
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = bad_cpp,
        .data = "int broken_fn( { return ???; }\n",
    });
    var stderr_diag: std.ArrayList(u8) = .empty;
    defer stderr_diag.deinit(allocator);
    try testing.expectError(
        error.ClangFailed,
        ClangAst.streamClangAstDecls(
            allocator,
            io,
            .{
                .source_path = bad_cpp,
                .log_errors = false,
                .stderr_out = &stderr_diag,
            },
            .{ .source_file = bad_cpp },
        ),
    );
    try testing.expect(std.mem.find(u8, stderr_diag.items, "error:") != null);

    // 3. Large stderr warning burst (>128 KB, well over Linux's 64 KB pipe buffer)
    // must drain concurrently without deadlocking and still produce valid Zig.
    const noisy_cpp = try std.fmt.allocPrint(allocator, "{s}/noisy_warnings.cpp", .{work_dir});
    defer allocator.free(noisy_cpp);
    var noisy_src: std.ArrayList(u8) = .empty;
    defer noisy_src.deinit(allocator);
    for (0..1200) |idx| {
        try noisy_src.print(
            allocator,
            "#warning \"synthetic pipe-stress warning number {d} padded to exceed sixty-four kilobytes of clang stderr output\"\n",
            .{idx},
        );
    }
    try noisy_src.appendSlice(allocator, "int ok_after_warnings(int x) { return x + 1; }\n");
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = noisy_cpp,
        .data = noisy_src.items,
    });

    var parsed = try ClangAst.streamClangAstDecls(
        allocator,
        io,
        .{ .source_path = noisy_cpp },
        .{ .source_file = noisy_cpp },
    );
    defer parsed.deinit();
    const res = try CppTranslator.translateParsed(allocator, &parsed, noisy_cpp, .{});
    defer res.deinit(allocator);
    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub fn ok_after_warnings(") != null);
}

test "translate-cpp CLI: arg parsing (--zig=, --zig-exe, --clang-zig, ZEST_CLANG_ZIG) and --help completeness" {
    const CliMain = @import("main.zig");
    var arena_inst = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_inst.deinit();
    const arena = arena_inst.allocator();

    // Verify usage text documents all required flags.
    for ([_][]const u8{
        "-I",
        "-D",
        "-o",
        "--std=",
        "--all-local-headers",
        "--main-only",
        "--emit-header",
        "--auto-imports",
        "--project-root",
        "--out-dir",
        "--follow-headers",
        "--gtest-shim",
        "--import",
        "--json",
        "--zig-exe",
        "--clang-zig",
        "ZEST_CLANG_ZIG",
    }) |flag| {
        try testing.expect(std.mem.find(u8, CliMain.usage_text, flag) != null);
    }

    // jitCmd prepends `--zig=<self_exe_path>` as args[1].
    {
        var err_msg: []const u8 = "";
        const cfg = try CliMain.parseCliArgs(arena, &.{
            "translate-cpp",
            "--zig=/opt/zest/zig",
            "foo.cpp",
            "-I",
            "inc",
            "-D",
            "FOO=1",
            "-DBAR=2",
            "-o",
            "foo.zig",
        }, null, &err_msg);
        try testing.expectEqualStrings("/opt/zest/zig", cfg.zig_exe);
        try testing.expect(!cfg.zig_exe_explicit);
        try testing.expectEqual(@as(usize, 1), cfg.input_paths.len);
        try testing.expectEqualStrings("foo.cpp", cfg.input_paths[0]);
        try testing.expectEqualStrings("foo.zig", cfg.output_path.?);
        // Two-arg `-D FOO=1` must stay in extra_args, NOT become a positional input!
        try testing.expectEqual(@as(usize, 5), cfg.extra_args.len);
        try testing.expectEqualStrings("-I", cfg.extra_args[0]);
        try testing.expectEqualStrings("inc", cfg.extra_args[1]);
        try testing.expectEqualStrings("-D", cfg.extra_args[2]);
        try testing.expectEqualStrings("FOO=1", cfg.extra_args[3]);
        try testing.expectEqualStrings("-DBAR=2", cfg.extra_args[4]);
    }

    // ZEST_CLANG_ZIG overrides jitCmd's `--zig=` AND counts as explicit.
    {
        const cfg = try CliMain.parseCliArgs(arena, &.{
            "translate-cpp",
            "--zig=/opt/zest/no-llvm-zig",
            "foo.cpp",
        }, "/usr/local/bin/llvm-zig", null);
        try testing.expectEqualStrings("/usr/local/bin/llvm-zig", cfg.zig_exe);
        try testing.expect(cfg.zig_exe_explicit);
    }

    // Explicit `--zig-exe` or `--clang-zig` overrides both jitCmd and ZEST_CLANG_ZIG.
    {
        const cfg = try CliMain.parseCliArgs(arena, &.{
            "translate-cpp",
            "--zig=/opt/zest/no-llvm-zig",
            "--zig-exe",
            "/custom/zig",
            "foo.cpp",
        }, "/usr/local/bin/llvm-zig", null);
        try testing.expectEqualStrings("/custom/zig", cfg.zig_exe);
        try testing.expect(cfg.zig_exe_explicit);
    }
    {
        const cfg = try CliMain.parseCliArgs(arena, &.{
            "translate-cpp",
            "--clang-zig=/custom/clang-zig",
            "foo.cpp",
        }, null, null);
        try testing.expectEqualStrings("/custom/clang-zig", cfg.zig_exe);
        try testing.expect(cfg.zig_exe_explicit);
    }

    // Direct invocation without `--zig=` defaults to `"zig"`.
    {
        const cfg = try CliMain.parseCliArgs(arena, &.{
            "translate-cpp",
            "--help",
        }, null, null);
        try testing.expect(cfg.show_help);
        try testing.expectEqualStrings("zig", cfg.zig_exe);
        try testing.expect(!cfg.zig_exe_explicit);
    }

    // Fallback policy: ONLY implicit non-"zig" paths fall back to PATH "zig".
    try testing.expect(CliMain.shouldFallbackToPathZig("/opt/zest/no-llvm-zig", false));
    try testing.expect(!CliMain.shouldFallbackToPathZig("/opt/zest/no-llvm-zig", true));
    try testing.expect(!CliMain.shouldFallbackToPathZig("zig", false));
    try testing.expect(!CliMain.shouldFallbackToPathZig("zig", true));

    // Reject bare trailing `-I` / `-D`, empty `-I ""` / `-D ""`, empty `--zig-exe ""` / `--clang-zig ""`, and empty `--std=`.
    const invalid_cases = [_][]const []const u8{
        &.{ "translate-cpp", "foo.cpp", "-I" },
        &.{ "translate-cpp", "foo.cpp", "-I", "" },
        &.{ "translate-cpp", "foo.cpp", "-D" },
        &.{ "translate-cpp", "foo.cpp", "-D", "" },
        &.{ "translate-cpp", "foo.cpp", "--zig-exe", "" },
        &.{ "translate-cpp", "foo.cpp", "--clang-zig", "" },
        &.{ "translate-cpp", "foo.cpp", "--zig-exe=" },
        &.{ "translate-cpp", "foo.cpp", "--clang-zig=" },
        &.{ "translate-cpp", "foo.cpp", "--std=" },
    };
    for (invalid_cases) |argv| {
        var msg: []const u8 = "";
        try testing.expectError(error.InvalidArgument, CliMain.parseCliArgs(arena, argv, null, &msg));
        try testing.expect(msg.len > 0);
    }
}

test "translate-cpp CLI fallback policy and mid-stream malformed AST stderr reporting" {
    const CliMain = @import("main.zig");
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const sample_cpp = try std.fmt.allocPrint(allocator, "{s}/sample.cpp", .{work_dir});
    defer allocator.free(sample_cpp);
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = sample_cpp,
        .data = "int ok_val() { return 7; }\n",
    });

    // 1. Fake no-LLVM `zig` script: proves explicit `--zig-exe` / `ZEST_CLANG_ZIG`
    // returns `error.CliReportedFailure` (allowing defers to unwind, NO silent fallback),
    // while implicit `jitCmd` `--zig=` transparently falls back to `"zig"` on PATH.
    const fake_nollvm = try std.fmt.allocPrint(allocator, "{s}/fake_nollvm_zig.sh", .{work_dir});
    defer allocator.free(fake_nollvm);
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = fake_nollvm,
        .data =
        \\#!/bin/sh
        \\echo "error: ZigCompilerNotBuiltWithLLVMExtensions" >&2
        \\exit 1
        \\
        ,
    });
    const chmod1 = try std.process.run(allocator, io, .{ .argv = &.{ "chmod", "+x", fake_nollvm } });
    defer allocator.free(chmod1.stdout);
    defer allocator.free(chmod1.stderr);

    // Explicit binary: MUST NOT silently fall back, MUST return error.CliReportedFailure (no exit(1)).
    {
        var active_exe: []const u8 = fake_nollvm;
        try testing.expectError(
            error.CliReportedFailure,
            CliMain.streamDeclsWithLlvmFallback(
                allocator,
                io,
                &active_exe,
                true,
                sample_cpp,
                "c++20",
                &.{},
                .{ .source_file = sample_cpp },
                false,
            ),
        );
        try testing.expectEqualStrings(fake_nollvm, active_exe);
    }

    // Implicit `jitCmd` binary: transparently falls back to `"zig"` on PATH and updates `active_exe`.
    {
        var active_exe: []const u8 = fake_nollvm;
        var parsed = try CliMain.streamDeclsWithLlvmFallback(
            allocator,
            io,
            &active_exe,
            false,
            sample_cpp,
            "c++20",
            &.{},
            .{ .source_file = sample_cpp },
            false,
        );
        defer parsed.deinit();
        try testing.expectEqualStrings("zig", active_exe);
        try testing.expect(parsed.decls.len > 0);
    }

    // 2. Fake mid-stream malformed JSON script: proves `streamClangAstDecls` returns
    // `error.InvalidAstJson` and still captures stderr diagnostics cleanly.
    const fake_badjson = try std.fmt.allocPrint(allocator, "{s}/fake_badjson_zig.sh", .{work_dir});
    defer allocator.free(fake_badjson);
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = fake_badjson,
        .data =
        \\#!/bin/sh
        \\printf '{"kind":"TranslationUnitDecl","inner":[INVALID_TOKEN'
        \\echo "mid-stream-stderr-marker" >&2
        \\exit 0
        \\
        ,
    });
    const chmod2 = try std.process.run(allocator, io, .{ .argv = &.{ "chmod", "+x", fake_badjson } });
    defer allocator.free(chmod2.stdout);
    defer allocator.free(chmod2.stderr);

    var stderr_buf: std.ArrayList(u8) = .empty;
    defer stderr_buf.deinit(allocator);
    try testing.expectError(
        error.InvalidAstJson,
        ClangAst.streamClangAstDecls(
            allocator,
            io,
            .{
                .source_path = sample_cpp,
                .zig_exe = fake_badjson,
                .log_errors = false,
                .stderr_out = &stderr_buf,
            },
            .{ .source_file = sample_cpp },
        ),
    );
    try testing.expect(std.mem.find(u8, stderr_buf.items, "mid-stream-stderr-marker") != null);
}

test "C++17 std::tuple, std::make_tuple, std::get, std::pair, and TEST_P tuple params" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/shim", .{work_dir});
    defer allocator.free(shim_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/tuple_test.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/tuple_test.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    const src =
        \\#include <tuple>
        \\#include <utility>
        \\#include <vector>
        \\#include <stdint.h>
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\using QuadParams = std::tuple<const char*, int, int, int>;
        \\
        \\TEST(TupleSuite, TupleAndPairBasics) {
        \\    auto t = std::make_tuple(10, 20, 30);
        \\    EXPECT_EQ(10, std::get<0>(t));
        \\    EXPECT_EQ(20, std::get<1>(t));
        \\    EXPECT_EQ(30, std::get<2>(t));
        \\
        \\    std::tuple<int, int> t2{4, 5};
        \\    EXPECT_EQ(9, std::get<0>(t2) + std::get<1>(t2));
        \\
        \\    auto p = std::make_pair(7, 8);
        \\    EXPECT_EQ(7, p.first);
        \\    EXPECT_EQ(8, p.second);
        \\    EXPECT_EQ(7, std::get<0>(p));
        \\    EXPECT_EQ(8, std::get<1>(p));
        \\
        \\    std::pair<int, int> p2{11, 12};
        \\    EXPECT_EQ(23, p2.first + p2.second);
        \\}
        \\
        \\class TupleParamFixture : public ::testing::TestWithParam<QuadParams> {
        \\protected:
        \\    void SetUp() override {
        \\        auto [label, a, b, expected] = GetParam();
        \\        label_ = label;
        \\        a_ = a;
        \\        b_ = b;
        \\        expected_ = expected;
        \\        history_.push_back(a);
        \\        history_.push_back(b);
        \\    }
        \\    const char* label_ = nullptr;
        \\    int a_ = 0;
        \\    int b_ = 0;
        \\    int expected_ = 0;
        \\    std::vector<int> history_;
        \\};
        \\
        \\TEST_P(TupleParamFixture, AddsUp) {
        \\    EXPECT_TRUE(label_ != nullptr);
        \\    EXPECT_EQ(expected_, a_ + b_);
        \\    EXPECT_EQ(2u, history_.size());
        \\    EXPECT_EQ(a_, history_[0]);
        \\    EXPECT_EQ(b_, history_[1]);
        \\}
        \\
        \\INSTANTIATE_TEST_SUITE_P(
        \\    Cases,
        \\    TupleParamFixture,
        \\    ::testing::Values(
        \\        QuadParams{"one", 1, 2, 3},
        \\        QuadParams{"two", 10, 25, 35}));
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });

    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("tuple test failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "C++17 structured bindings: standalone and range-for over tuple, pair, struct, and array" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/shim", .{work_dir});
    defer allocator.free(shim_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/bindings_test.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/bindings_test.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    const src =
        \\#include <tuple>
        \\#include <utility>
        \\#include <vector>
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\struct Point {
        \\    int x;
        \\    int y;
        \\};
        \\
        \\TEST(StructuredBindings, StandaloneAndRangeFor) {
        \\    // Tuple by value with an unused binding
        \\    auto t = std::make_tuple(3, 4, 999);
        \\    auto [ta, tb, unused_tc] = t;
        \\    EXPECT_EQ(7, ta + tb);
        \\
        \\    // Pair by const ref
        \\    auto p = std::make_pair(10, 20);
        \\    const auto& [px, py] = p;
        \\    EXPECT_EQ(30, px + py);
        \\
        \\    // Struct by value and mutable ref (mutating in-place!)
        \\    Point pt{5, 6};
        \\    auto [sx, sy] = pt;
        \\    EXPECT_EQ(11, sx + sy);
        \\    auto& [mx, my] = pt;
        \\    mx = 50;
        \\    EXPECT_EQ(50, pt.x);
        \\    EXPECT_EQ(6, my);
        \\
        \\    // Fixed array
        \\    int arr[2] = {100, 200};
        \\    auto [a0, a1] = arr;
        \\    EXPECT_EQ(300, a0 + a1);
        \\
        \\    // Range-for const auto& over vector<Point>
        \\    std::vector<Point> pts;
        \\    pts.push_back(Point{1, 2});
        \\    pts.push_back(Point{3, 4});
        \\    int sum = 0;
        \\    for (const auto& [x, y] : pts) {
        \\        sum += x + y;
        \\    }
        \\    EXPECT_EQ(10, sum);
        \\
        \\    // Range-for mutable auto& over vector<Point>
        \\    for (auto& [x, y] : pts) {
        \\        x += 10;
        \\        y += 20;
        \\    }
        \\    EXPECT_EQ(11, pts[0].x);
        \\    EXPECT_EQ(22, pts[0].y);
        \\    EXPECT_EQ(13, pts[1].x);
        \\    EXPECT_EQ(24, pts[1].y);
        \\
        \\    // Range-for over vector<std::tuple<int, int>>
        \\    std::vector<std::tuple<int, int>> tuples;
        \\    tuples.push_back(std::make_tuple(2, 3));
        \\    tuples.push_back(std::make_tuple(4, 5));
        \\    int prod_sum = 0;
        \\    for (auto [u, v] : tuples) {
        \\        prod_sum += u * v;
        \\    }
        \\    EXPECT_EQ(26, prod_sum);
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });

    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("structured bindings test failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "C++17 std::begin/std::end, vector range/fill/init-list ctors, algorithms, and EXPECT_EQ vector" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/shim", .{work_dir});
    defer allocator.free(shim_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/begin_end_test.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/begin_end_test.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    const src =
        \\#include <algorithm>
        \\#include <iterator>
        \\#include <stdint.h>
        \\#include <vector>
        \\#include "testing/gmock/include/gmock/gmock.h"
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\using ::testing::ElementsAre;
        \\using ::testing::ElementsAreArray;
        \\
        \\TEST(BeginEndSuite, VectorRangeAndAlgorithms) {
        \\    static const uint8_t kMsg[] = "abc";
        \\    // kMsg has 4 bytes including NUL terminator!
        \\    std::vector<uint8_t> v1(std::begin(kMsg), std::end(kMsg));
        \\    EXPECT_EQ(4u, v1.size());
        \\    EXPECT_THAT(v1, ElementsAre('a', 'b', 'c', 0));
        \\
        \\    // Pointer range constructor: (ptr, ptr + n)
        \\    const uint8_t* ptr = kMsg;
        \\    std::vector<uint8_t> v_ptr(ptr, ptr + 3);
        \\    EXPECT_THAT(v_ptr, ElementsAre('a', 'b', 'c'));
        \\
        \\    // Count + fill value constructor
        \\    std::vector<uint8_t> v_fill(3, 0x5A);
        \\    EXPECT_THAT(v_fill, ElementsAre(0x5A, 0x5A, 0x5A));
        \\
        \\    // Initializer list constructor
        \\    std::vector<uint8_t> v_init{0x5A, 0x5A, 0x5A};
        \\    EXPECT_EQ(v_fill, v_init);
        \\
        \\    // std::copy and std::fill with std::begin/std::end
        \\    uint8_t dst[4];
        \\    std::copy(std::begin(kMsg), std::end(kMsg), dst);
        \\    EXPECT_THAT(dst, ElementsAreArray(kMsg));
        \\    EXPECT_TRUE(std::equal(std::begin(kMsg), std::end(kMsg), std::begin(dst)));
        \\
        \\    std::fill(std::begin(dst), std::end(dst), 0x77);
        \\    EXPECT_THAT(dst, ElementsAre(0x77, 0x77, 0x77, 0x77));
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });

    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("begin/end test failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "C++17 std::string lifting, resize, indexing, comma for-continue, and EXPECT_EQ string" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/shim", .{work_dir});
    defer allocator.free(shim_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/string_test.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/string_test.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    const src =
        \\#include <stdint.h>
        \\#include <string>
        \\#include <vector>
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\static std::string toHex(const uint8_t* bytes, int count) {
        \\    static const char kHex[] = "0123456789abcdef";
        \\    std::string ret;
        \\    ret.resize(static_cast<size_t>(count) * 2);
        \\    for (int i = 0, j = 0; i < count; i++, j += 2) {
        \\        uint8_t a = bytes[i];
        \\        ret[j] = kHex[(a >> 4) & 0xf];
        \\        ret[j + 1] = kHex[a & 0xf];
        \\    }
        \\    return ret;
        \\}
        \\
        \\static size_t sumChars(const std::string& s) {
        \\    size_t total = 0;
        \\    for (size_t i = 0; i < s.size(); ++i) {
        \\        total += static_cast<uint8_t>(s[i]);
        \\    }
        \\    return total;
        \\}
        \\
        \\TEST(StringSuite, HexAndComparisons) {
        \\    static const uint8_t kData[] = {0x0a, 0xfe};
        \\    std::string actual = toHex(kData, 2);
        \\    std::string expected = "0afe";
        \\    EXPECT_EQ(expected, actual);
        \\    EXPECT_TRUE(actual == expected);
        \\    EXPECT_FALSE(actual != expected);
        \\    EXPECT_EQ(4u, actual.size());
        \\    EXPECT_FALSE(actual.empty());
        \\
        \\    const char* cstr = "AB";
        \\    EXPECT_EQ(131u, sumChars(cstr));
        \\    EXPECT_EQ(131u, sumChars(std::string("AB")));
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });

    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("string test failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "Neon R1 (1, 2, 3, 9): c_str NUL-termination, deep copy/move/assign, anchored types, EXPECT_NE & string_view/char[] eq" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/shim", .{work_dir});
    defer allocator.free(shim_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/neon_r1_str.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/neon_r1_str.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    const src =
        \\#include <optional>
        \\#include <stdint.h>
        \\#include <string>
        \\#include <string_view>
        \\#include <utility>
        \\#include <vector>
        \\#include "testing/gmock/include/gmock/gmock.h"
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\static const char* readConstCStr(const std::string& s) {
        \\    return s.c_str();
        \\}
        \\
        \\TEST(NeonR1Str, CStrCopyMoveAssignAnchoredEq) {
        \\    // Defect 1: c_str() returns NUL-terminated [*:0]const u8 on empty, mutable, and const strings
        \\    std::string empty_s;
        \\    const char* ep = empty_s.c_str();
        \\    EXPECT_STREQ("", ep);
        \\    EXPECT_EQ(0, ep[0]);
        \\
        \\    std::string s = "abc";
        \\    const char* p = s.c_str();
        \\    EXPECT_STREQ("abc", p);
        \\    EXPECT_STREQ("abc", readConstCStr(s));
        \\    s.push_back('!');
        \\    EXPECT_STREQ("abc!", s.c_str());
        \\    s.resize(2);
        \\    EXPECT_STREQ("ab", s.c_str());
        \\
        \\    // Defect 2: deep copy ctor, std::move ctor, copy/self/move/literal assignment (string & vector)
        \\    std::string a = "hello";
        \\    std::string b = a;
        \\    b[0] = 'H';
        \\    EXPECT_STREQ("hello", a.c_str());
        \\    EXPECT_STREQ("Hello", b.c_str());
        \\
        \\    std::string c = std::move(a);
        \\    EXPECT_TRUE(a.empty());
        \\    EXPECT_STREQ("hello", c.c_str());
        \\
        \\    b = "bye";
        \\    EXPECT_STREQ("bye", b.c_str());
        \\    b = c;
        \\    c[0] = 'X';
        \\    EXPECT_STREQ("hello", b.c_str());
        \\    EXPECT_STREQ("Xello", c.c_str());
        \\    b = b;
        \\    EXPECT_STREQ("hello", b.c_str());
        \\    c = std::move(b);
        \\    EXPECT_TRUE(b.empty());
        \\    EXPECT_STREQ("hello", c.c_str());
        \\
        \\    std::vector<int> v1{1, 2, 3};
        \\    std::vector<int> v2 = v1;
        \\    v2[0] = 99;
        \\    EXPECT_EQ(1, v1[0]);
        \\    EXPECT_EQ(99, v2[0]);
        \\    std::vector<int> v3 = std::move(v1);
        \\    EXPECT_TRUE(v1.empty());
        \\    EXPECT_EQ(3u, v3.size());
        \\    v2 = v3;
        \\    v3[1] = 77;
        \\    EXPECT_EQ(2, v2[1]);
        \\    v2 = v2;
        \\    EXPECT_EQ(2, v2[1]);
        \\    v1 = std::move(v2);
        \\    EXPECT_TRUE(v2.empty());
        \\    EXPECT_EQ(3u, v1.size());
        \\
        \\    // Defect 3: anchored isStlVectorType / isStlStringType (nested containers & arrays)
        \\    std::pair<std::vector<int>, std::string> pv;
        \\    pv.first.push_back(42);
        \\    pv.second = "ok";
        \\    EXPECT_EQ(42, pv.first[0]);
        \\    EXPECT_STREQ("ok", pv.second.c_str());
        \\    std::optional<std::vector<int>> ov;
        \\    EXPECT_FALSE(ov.has_value());
        \\    std::string s_arr[2];
        \\    s_arr[0] = "zero";
        \\    s_arr[1] = "one";
        \\    EXPECT_STREQ("zero", s_arr[0].c_str());
        \\    EXPECT_STREQ("one", s_arr[1].c_str());
        \\
        \\    // Defect 9: EXPECT_NE(str, "abc") and std::string == std::string_view / char[N]
        \\    std::string cmp_s = "bye";
        \\    EXPECT_NE(cmp_s, "other");
        \\    EXPECT_NE("other", cmp_s);
        \\    std::string_view sv = "bye";
        \\    EXPECT_TRUE(cmp_s == sv);
        \\    EXPECT_FALSE(cmp_s != sv);
        \\    static const char kBuf[] = "bye";
        \\    EXPECT_TRUE(cmp_s == kBuf);
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer allocator.free(res.zig_source);

    if (res.parse_error_count != 0) {
        std.debug.print("neon_r1_str parse error!\n{s}\n", .{res.zig_source});
        return error.ZigParseFailed;
    }
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });

    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("neon_r1_str failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "Neon R1 (4, 5, 6, 7, 10): C-array auto& bindings, escapes & signed char[], get<T> & mutable get, defaultInit & nested tuple" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/shim", .{work_dir});
    defer allocator.free(shim_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/neon_r1_tup.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/neon_r1_tup.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    const src =
        \\#include <iterator>
        \\#include <stdint.h>
        \\#include <string>
        \\#include <tuple>
        \\#include <utility>
        \\#include <vector>
        \\#include "testing/gmock/include/gmock/gmock.h"
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\using ::testing::ElementsAre;
        \\
        \\enum class NonZeroColor { Red = 5, Blue = 6 };
        \\
        \\struct NestedWithInit {
        \\    int magic;
        \\    NestedWithInit() : magic(77) {}
        \\};
        \\
        \\class RichFixture : public ::testing::Test {
        \\protected:
        \\    NonZeroColor color_;
        \\    NestedWithInit nested_;
        \\    std::string label_;
        \\};
        \\
        \\TEST_F(RichFixture, DefaultInitEnumAndNestedInit) {
        \\    EXPECT_EQ(NonZeroColor::Red, color_);
        \\    EXPECT_EQ(77, nested_.magic);
        \\    EXPECT_TRUE(label_.empty());
        \\}
        \\
        \\TEST(NeonR1Tup, ArrayRefEscapesGetAndDefaults) {
        \\    // Defect 4: mutable ref structured binding on fixed C array (`int &[2]`)
        \\    int ca[2] = {1, 2};
        \\    auto& [c0, c1] = ca;
        \\    c0 = 99;
        \\    EXPECT_EQ(99, ca[0]);
        \\    EXPECT_EQ(2, c1);
        \\
        \\    // Defect 5: Clang octal/C escapes and signed byte arrays
        \\    static const uint8_t kKey[] = "\x00\x01\xff";
        \\    EXPECT_THAT(kKey, ElementsAre(0, 1, 255, 0));
        \\    static const char kMid[] = "a\0b";
        \\    EXPECT_EQ(4u, std::size(kMid));
        \\    EXPECT_EQ('b', kMid[2]);
        \\    static const char kEsc[] = "\a\b\f\v\?";
        \\    EXPECT_EQ(7, kEsc[0]);
        \\    EXPECT_EQ(8, kEsc[1]);
        \\    EXPECT_EQ(12, kEsc[2]);
        \\    EXPECT_EQ(11, kEsc[3]);
        \\    EXPECT_EQ('?', kEsc[4]);
        \\    static const signed char kSigned[] = "abc";
        \\    EXPECT_EQ(97, kSigned[0]);
        \\    EXPECT_EQ(0, kSigned[3]);
        \\
        \\    // Defect 6: std::get<T> (get-by-type) and mutable std::get<0>(t) = 42
        \\    std::tuple<int, double> t{1, 2.5};
        \\    EXPECT_EQ(2.5, std::get<double>(t));
        \\    std::get<0>(t) = 42;
        \\    EXPECT_EQ(42, std::get<0>(t));
        \\    std::pair<int, double> pr{3, 4.5};
        \\    EXPECT_EQ(4.5, std::get<double>(pr));
        \\
        \\    // Defect 7: default-constructed tuple/pair/vector<std::string>/resize & 1-elem nested tuple
        \\    std::tuple<int, std::string> def_t;
        \\    EXPECT_EQ(0, std::get<0>(def_t));
        \\    EXPECT_TRUE(std::get<1>(def_t).empty());
        \\    std::pair<std::string, int> def_p;
        \\    EXPECT_TRUE(def_p.first.empty());
        \\    EXPECT_EQ(0, def_p.second);
        \\    std::vector<std::string> vs(3);
        \\    EXPECT_EQ(3u, vs.size());
        \\    EXPECT_TRUE(vs[0].empty());
        \\    vs.resize(5);
        \\    EXPECT_EQ(5u, vs.size());
        \\    EXPECT_TRUE(vs[4].empty());
        \\
        \\    std::tuple<int, int> inner{7, 8};
        \\    std::tuple<std::tuple<int, int>> outer(inner);
        \\    EXPECT_EQ(7, std::get<0>(std::get<0>(outer)));
        \\    EXPECT_EQ(8, std::get<1>(std::get<0>(outer)));
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer allocator.free(res.zig_source);

    if (res.parse_error_count != 0) {
        std.debug.print("neon_r1_tup parse error!\n{s}\n", .{res.zig_source});
        return error.ZigParseFailed;
    }
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });

    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("neon_r1_tup failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "Neon R1 (8, 11, 12): overlapping copy, mutable fill(arr, arr+n), equal(pred), empty null range, non-void for-continue, single-eval end" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/shim", .{work_dir});
    defer allocator.free(shim_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/neon_r1_alg.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/neon_r1_alg.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    const src =
        \\#include <algorithm>
        \\#include <array>
        \\#include <iterator>
        \\#include <stdint.h>
        \\#include <vector>
        \\#include "testing/gmock/include/gmock/gmock.h"
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\using ::testing::ElementsAre;
        \\
        \\static int bumpCounter(int* c) {
        \\    *c += 1;
        \\    return *c;
        \\}
        \\
        \\static int g_get_arr_calls = 0;
        \\static std::array<int, 2> g_shared_arr = {10, 20};
        \\static std::array<int, 2>& getSharedArr() {
        \\    g_get_arr_calls += 1;
        \\    return g_shared_arr;
        \\}
        \\
        \\TEST(NeonR1Alg, CopyFillEqualNullContinueAndSingleEval) {
        \\    // Defect 8a: overlapping left-shift std::copy -> @memmove
        \\    int ov[5] = {1, 2, 3, 4, 5};
        \\    std::copy(ov + 2, ov + 5, ov);
        \\    EXPECT_THAT(ov, ElementsAre(3, 4, 5, 4, 5));
        \\
        \\    // Defect 8b: mutable std::fill(arr, arr + n, val)
        \\    int fa[4] = {0, 0, 0, 0};
        \\    std::fill(fa, fa + 3, 9);
        \\    EXPECT_THAT(fa, ElementsAre(9, 9, 9, 0));
        \\
        \\    // Defect 8c: 4-arg std::equal with binary predicate lambda
        \\    int xs[3] = {1, 2, 3};
        \\    int ys[3] = {2, 4, 6};
        \\    EXPECT_TRUE(std::equal(std::begin(xs), std::end(xs), std::begin(ys), [](int a, int b) {
        \\        return a * 2 == b;
        \\    }));
        \\
        \\    // Defect 8d: empty (nullptr, nullptr) range -> empty vector without null deref
        \\    const uint8_t* np = nullptr;
        \\    std::vector<uint8_t> ev(np, np);
        \\    EXPECT_TRUE(ev.empty());
        \\
        \\    // Defect 11: non-void expression in comma for-continue clause
        \\    int calls = 0;
        \\    int sum = 0;
        \\    for (int i = 0; i < 4; i++, bumpCounter(&calls)) {
        \\        sum += i;
        \\    }
        \\    EXPECT_EQ(6, sum);
        \\    EXPECT_EQ(4, calls);
        \\
        \\    // Defect 12: std::end(non_trivial()) evaluates container expression only once
        \\    g_get_arr_calls = 0;
        \\    int* end_p = std::end(getSharedArr());
        \\    EXPECT_EQ(1, g_get_arr_calls);
        \\    EXPECT_EQ(20, *(end_p - 1));
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer allocator.free(res.zig_source);

    if (res.parse_error_count != 0) {
        std.debug.print("neon_r1_alg parse error!\n{s}\n", .{res.zig_source});
        return error.ZigParseFailed;
    }
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });

    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("neon_r1_alg failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "Neon R2: std::string pop_back and reserve preserve c_str trailing-NUL invariant" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/shim", .{work_dir});
    defer allocator.free(shim_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/neon_r2_str.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/neon_r2_str.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    const src =
        \\#include <string>
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\static const char* readConstCStr(const std::string& s) {
        \\    return s.c_str();
        \\}
        \\
        \\TEST(NeonR2Str, PopBackAndReservePreserveNul) {
        \\    std::string s = "abcd";
        \\    s.pop_back();
        \\    EXPECT_STREQ("abc", readConstCStr(s));
        \\    s.reserve(256);
        \\    EXPECT_STREQ("abc", readConstCStr(s));
        \\    s.pop_back();
        \\    EXPECT_STREQ("ab", readConstCStr(s));
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });

    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("neon_r2_str failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "zest-0ih (1): CXXDefaultArgExpr emits actual default values for free fns, ctors, methods, and fallback ParmVarDecl" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/shim", .{work_dir});
    defer allocator.free(shim_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    const hdr_path = try std.fmt.allocPrint(allocator, "{s}/def_args.h", .{work_dir});
    defer allocator.free(hdr_path);
    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/def_args.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/def_args.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    const hdr_src =
        \\#pragma once
        \\int add_with_defaults(int a, int b = 10, const char* tag = "ok");
        \\
    ;
    const cpp_src =
        \\#include "def_args.h"
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\int add_with_defaults(int a, int b, const char* tag) {
        \\    return a + b + (tag != nullptr ? 1 : 0);
        \\}
        \\
        \\struct Counter {
        \\    int base;
        \\    Counter(int x = 3, int y = 4) : base(x + y) {}
        \\    int scaled(int v, int mult = 5) const {
        \\        return base + v * mult;
        \\    }
        \\};
        \\
        \\static const Counter kDefaultCounter(10, 20);
        \\
        \\int read_counter(const Counter& c = kDefaultCounter) {
        \\    return c.base;
        \\}
        \\
        \\TEST(Zest0ihDefaults, AllDefaultArgForms) {
        \\    EXPECT_EQ(12, add_with_defaults(1));
        \\    EXPECT_EQ(22, add_with_defaults(1, 20));
        \\    EXPECT_EQ(21, add_with_defaults(1, 20, nullptr));
        \\
        \\    Counter c0;
        \\    Counter c1(10);
        \\    Counter c2(10, 20);
        \\    EXPECT_EQ(7, c0.base);
        \\    EXPECT_EQ(14, c1.base);
        \\    EXPECT_EQ(30, c2.base);
        \\    EXPECT_EQ(17, c0.scaled(2));
        \\    EXPECT_EQ(13, c0.scaled(2, 3));
        \\    EXPECT_EQ(30, read_counter());
        \\    EXPECT_EQ(14, read_counter(c1));
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = hdr_path, .data = hdr_src });
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = cpp_src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", work_dir, "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    // Must never emit `undefined` for defaulted arguments.
    try testing.expect(std.mem.find(u8, res.zig_source, "add_with_defaults(1, undefined") == null);
    try testing.expect(std.mem.find(u8, res.zig_source, "scaled(2, undefined") == null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });
    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("zest-0ih (1) failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }

    // Synthetic JSON test: `CXXDefaultArgExpr` with NO `inner` child falls back to
    // looking up the default initializer AST node on the callee's `ParmVarDecl`.
    const synth_json =
        \\{
        \\  "id": "0x1",
        \\  "kind": "TranslationUnitDecl",
        \\  "inner": [
        \\    {
        \\      "id": "0x10",
        \\      "kind": "FunctionDecl",
        \\      "name": "fwd_fn",
        \\      "type": { "qualType": "int (int, int)" },
        \\      "inner": [
        \\        { "id": "0x11", "kind": "ParmVarDecl", "name": "a", "type": { "qualType": "int" } },
        \\        {
        \\          "id": "0x12",
        \\          "kind": "ParmVarDecl",
        \\          "name": "b",
        \\          "type": { "qualType": "int" },
        \\          "init": "c",
        \\          "inner": [
        \\            { "id": "0x13", "kind": "IntegerLiteral", "type": { "qualType": "int" }, "value": "99" }
        \\          ]
        \\        }
        \\      ]
        \\    },
        \\    {
        \\      "id": "0x14",
        \\      "kind": "FunctionDecl",
        \\      "previousDecl": "0x10",
        \\      "name": "fwd_fn",
        \\      "type": { "qualType": "int (int, int)" },
        \\      "inner": [
        \\        { "id": "0x15", "kind": "ParmVarDecl", "isUsed": true, "name": "a", "type": { "qualType": "int" } },
        \\        { "id": "0x16", "kind": "ParmVarDecl", "isUsed": true, "name": "b", "type": { "qualType": "int" } },
        \\        { "id": "0x17", "kind": "CompoundStmt", "inner": [
        \\          { "id": "0x18", "kind": "ReturnStmt", "inner": [
        \\            { "id": "0x19", "kind": "BinaryOperator", "type": { "qualType": "int" }, "opcode": "+", "inner": [
        \\              { "id": "0x1a", "kind": "DeclRefExpr", "type": { "qualType": "int" }, "referencedDecl": { "id": "0x15", "name": "a" } },
        \\              { "id": "0x1b", "kind": "DeclRefExpr", "type": { "qualType": "int" }, "referencedDecl": { "id": "0x16", "name": "b" } }
        \\            ]}
        \\          ]}
        \\        ]}
        \\      ]
        \\    },
        \\    {
        \\      "id": "0x20",
        \\      "kind": "FunctionDecl",
        \\      "name": "caller",
        \\      "type": { "qualType": "int ()" },
        \\      "inner": [
        \\        { "id": "0x21", "kind": "CompoundStmt", "inner": [
        \\          { "id": "0x22", "kind": "ReturnStmt", "inner": [
        \\            { "id": "0x23", "kind": "CallExpr", "type": { "qualType": "int" }, "inner": [
        \\              { "id": "0x24", "kind": "DeclRefExpr", "type": { "qualType": "int (int, int)" }, "referencedDecl": { "id": "0x14", "name": "fwd_fn" } },
        \\              { "id": "0x25", "kind": "IntegerLiteral", "type": { "qualType": "int" }, "value": "1" },
        \\              { "id": "0x26", "kind": "CXXDefaultArgExpr", "type": { "qualType": "int" } }
        \\            ]}
        \\          ]}
        \\        ]}
        \\      ]
        \\    }
        \\  ]
        \\}
    ;
    const synth_res = try CppTranslator.translateJson(allocator, synth_json, .{}, .{});
    defer allocator.free(synth_res.zig_source);
    try testing.expectEqual(@as(usize, 0), synth_res.parse_error_count);
    try testing.expect(std.mem.find(u8, synth_res.zig_source, "fwd_fn(1, 99)") != null);
}

test "zest-0ih (2): switch stacked cases, early break inside while/for, inner loop break, and continue" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/shim", .{work_dir});
    defer allocator.free(shim_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/switch_loop.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/switch_loop.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    const cpp_src =
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\int run_switch_loop(int limit) {
        \\    int sum = 0;
        \\    int i = 0;
        \\    while (i < limit) {
        \\        i++;
        \\        switch (i) {
        \\            case 0:
        \\                break;
        \\            case 1:
        \\            case 2:
        \\            case 3:
        \\                sum += 10;
        \\                break;
        \\            case 4:
        \\                if (limit > 5) break;
        \\                sum += 100;
        \\                break;
        \\            case 5: {
        \\                int k = 0;
        \\                while (k < 10) {
        \\                    k++;
        \\                    if (k == 3) break;
        \\                }
        \\                sum += k;
        \\                break;
        \\            }
        \\            case 6:
        \\                sum += 1000;
        \\                continue;
        \\            case 7:
        \\            default:
        \\                sum += 1;
        \\                break;
        \\        }
        \\        sum += 2;
        \\    }
        \\    return sum;
        \\}
        \\
        \\int nested_switch_early_break(int a, int b) {
        \\    int res = 0;
        \\    for (int i = 0; i < 2; i++) {
        \\        switch (a) {
        \\            case 1:
        \\                switch (b) {
        \\                    case 10:
        \\                        if (i == 0) break;
        \\                        res += 50;
        \\                        break;
        \\                    default:
        \\                        res += 5;
        \\                        break;
        \\                }
        \\                res += 1;
        \\                break;
        \\            default:
        \\                break;
        \\        }
        \\    }
        \\    return res;
        \\}
        \\
        \\TEST(Zest0ihSwitch, StackedCasesAndLoopBreakContinue) {
        \\    // i=1,2,3 -> (10+2)*3 = 36
        \\    // i=4 (limit=8 > 5 -> early break out of switch, NOT while!) -> +2 = 38
        \\    // i=5 (inner while breaks at k=3, then sum += 3, then +2) -> 43
        \\    // i=6 (sum += 1000, continue skips +2!) -> 1043
        \\    // i=7,8 (stacked case 7 + default -> (1+2)*2 = 6) -> 1049
        \\    EXPECT_EQ(1049, run_switch_loop(8));
        \\    // i=0: inner switch early breaks, res += 1 -> 1
        \\    // i=1: inner switch adds 50, res += 1 -> 52
        \\    EXPECT_EQ(52, nested_switch_early_break(1, 10));
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = cpp_src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try testing.expect(std.mem.find(u8, res.zig_source, "1, 2, 3 =>") != null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });
    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("zest-0ih (2) failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "zest-0ih (3): propagate extern \"C\" linkage and extern struct/union from paired header" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/shim", .{work_dir});
    defer allocator.free(shim_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    const hdr_path = try std.fmt.allocPrint(allocator, "{s}/c_api.h", .{work_dir});
    defer allocator.free(hdr_path);
    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/c_api.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/c_api.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    const hdr_src =
        \\#pragma once
        \\#ifdef __cplusplus
        \\extern "C" {
        \\#endif
        \\typedef struct {
        \\    int x;
        \\    int y;
        \\} ApiPair;
        \\struct ApiBox {
        \\    int w;
        \\    int h;
        \\};
        \\union ApiBits {
        \\    int i;
        \\    float f;
        \\};
        \\int api_sum(ApiPair* p, struct ApiBox b);
        \\int api_decl_only(int x);
        \\#ifdef __cplusplus
        \\}
        \\#endif
        \\int cpp_helper(int v);
        \\
    ;
    const cpp_src =
        \\#include "c_api.h"
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\static int internal_helper(int v) {
        \\    return v * 2;
        \\}
        \\
        \\int cpp_helper(int v) {
        \\    return internal_helper(v) + 1;
        \\}
        \\
        \\int api_sum(ApiPair* p, struct ApiBox b) {
        \\    return p->x + p->y + b.w + b.h + cpp_helper(2);
        \\}
        \\
        \\TEST(Zest0ihExternC, ExportFnAndExternStructUnion) {
        \\    ApiPair p = {3, 4};
        \\    struct ApiBox b = {5, 6};
        \\    union ApiBits u;
        \\    u.i = 42;
        \\    EXPECT_EQ(23, api_sum(&p, b));
        \\    EXPECT_EQ(42, u.i);
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = hdr_path, .data = hdr_src });
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = cpp_src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", work_dir, "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const ApiPair = extern struct {") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const ApiBox = extern struct {") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const ApiBits = extern union {") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub export fn api_sum(") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "callconv(.c)") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub extern \"c\" fn api_decl_only(") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub fn cpp_helper(") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "export fn internal_helper(") == null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });
    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("zest-0ih (3) failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "zest-0ih (4): L\"...\" wide string literals and L'x' wide character literals" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/shim", .{work_dir});
    defer allocator.free(shim_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/wide_lits.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/wide_lits.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    const cpp_src =
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\static int wlen(const wchar_t* s) {
        \\    int n = 0;
        \\    while (s[n] != 0) n++;
        \\    return n;
        \\}
        \\
        \\TEST(Zest0ihWide, WideStringsAndChars) {
        \\    const wchar_t* ws_ascii = L"hello";
        \\    EXPECT_EQ(5, wlen(ws_ascii));
        \\    EXPECT_EQ(L'h', ws_ascii[0]);
        \\    EXPECT_EQ(L'o', ws_ascii[4]);
        \\
        \\    const wchar_t* ws_latin1 = L"café";
        \\    EXPECT_EQ(4, wlen(ws_latin1));
        \\    EXPECT_EQ(L'é', ws_latin1[3]);
        \\    EXPECT_EQ(0xe9, ws_latin1[3]);
        \\
        \\    // Clang splits hex escapes followed by hex digits with adjacent "" quotes.
        \\    const wchar_t* ws_unicode = L"αa😀b";
        \\    EXPECT_EQ(4, wlen(ws_unicode));
        \\    EXPECT_EQ(0x3b1, ws_unicode[0]);
        \\    EXPECT_EQ(L'a', ws_unicode[1]);
        \\    EXPECT_EQ(0x1f600, ws_unicode[2]);
        \\    EXPECT_EQ(L'b', ws_unicode[3]);
        \\
        \\    const wchar_t* ws_empty = L"";
        \\    EXPECT_EQ(0, wlen(ws_empty));
        \\
        \\    const wchar_t warr[] = L"hié";
        \\    EXPECT_EQ(L'h', warr[0]);
        \\    EXPECT_EQ(L'i', warr[1]);
        \\    EXPECT_EQ(L'é', warr[2]);
        \\    EXPECT_EQ(0, warr[3]);
        \\
        \\    wchar_t wc_nl = L'\n';
        \\    wchar_t wc_gr = L'α';
        \\    EXPECT_EQ(10, wc_nl);
        \\    EXPECT_EQ(0x3b1, wc_gr);
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = cpp_src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });
    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("zest-0ih (4) failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "zest-0ih (5): anonymous C enum constants emit top-level consts and direct refs" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/shim", .{work_dir});
    defer allocator.free(shim_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    const hdr_path = try std.fmt.allocPrint(allocator, "{s}/anon_enum.h", .{work_dir});
    defer allocator.free(hdr_path);
    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/anon_enum.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/anon_enum.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    const hdr_src =
        \\#pragma once
        \\#ifdef __cplusplus
        \\extern "C" {
        \\#endif
        \\enum { MODE_A = 1, MODE_B = 2, MODE_C };
        \\typedef enum { KIND_X = 10, KIND_Y = 20 } NamedKind;
        \\#ifdef __cplusplus
        \\}
        \\#endif
        \\
    ;
    const cpp_src =
        \\#include "anon_enum.h"
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\enum { FLAG_ZERO, FLAG_ONE, FLAG_NEG = -5, FLAG_NEXT };
        \\
        \\int mode_score(int m) {
        \\    switch (m) {
        \\        case MODE_A: return 10;
        \\        case MODE_B: return 20;
        \\        case MODE_C: return 30;
        \\        default: return -1;
        \\    }
        \\}
        \\
        \\TEST(Zest0ihAnonEnum, DirectReferencesAndTypedefEnum) {
        \\    int a = MODE_A;
        \\    int b = MODE_B;
        \\    int c = MODE_C;
        \\    EXPECT_EQ(1, a);
        \\    EXPECT_EQ(2, b);
        \\    EXPECT_EQ(3, c);
        \\    EXPECT_EQ(10, mode_score(MODE_A));
        \\    EXPECT_EQ(30, mode_score(MODE_C));
        \\    int f0 = FLAG_ZERO;
        \\    int f1 = FLAG_ONE;
        \\    int fn = FLAG_NEG;
        \\    int fx = FLAG_NEXT;
        \\    EXPECT_EQ(0, f0);
        \\    EXPECT_EQ(1, f1);
        \\    EXPECT_EQ(-5, fn);
        \\    EXPECT_EQ(-4, fx);
        \\    NamedKind k = KIND_Y;
        \\    EXPECT_EQ(20, static_cast<int>(k));
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = hdr_path, .data = hdr_src });
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = cpp_src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", work_dir, "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const MODE_A:") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "_.mode_a") == null);
    try testing.expect(std.mem.find(u8, res.zig_source, "_.MODE_A") == null);
    try testing.expect(std.mem.find(u8, res.zig_source, "*.MODE_A") == null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });
    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("zest-0ih (5) failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "zest-0ih (6): operator+=, operator+, push_back, append on std::wstring and std::string" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/shim", .{work_dir});
    defer allocator.free(shim_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/str_append.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/str_append.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    const cpp_src =
        \\#include <string>
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\static void append_wide_ref(std::wstring& text, wchar_t ch) {
        \\    text += ch;
        \\    text += L"foo";
        \\    text.push_back(L'é');
        \\    text.append(L"!");
        \\}
        \\
        \\static void append_narrow_ref(std::string& s, char ch) {
        \\    s += ch;
        \\    s += "bar";
        \\    s.push_back('!');
        \\    s.append("baz");
        \\    s.append(2, 'z');
        \\}
        \\
        \\TEST(Zest0ihStringOps, WideAndNarrowPlusEqualsAndConcat) {
        \\    std::wstring w = L"ab";
        \\    append_wide_ref(w, L'X');
        \\    // "ab" + 'X' + "foo" + 'é' + "!" -> 8 wide chars
        \\    EXPECT_EQ(8u, w.size());
        \\    EXPECT_EQ(L'a', w[0]);
        \\    EXPECT_EQ(L'X', w[2]);
        \\    EXPECT_EQ(L'é', w[6]);
        \\    EXPECT_EQ(L'!', w[7]);
        \\    EXPECT_EQ(0, w.c_str()[8]);
        \\
        \\    std::wstring w2 = L"hi";
        \\    w2 += w2;
        \\    EXPECT_EQ(4u, w2.size());
        \\    EXPECT_TRUE(w2 == L"hihi");
        \\
        \\    std::wstring w3 = w2 + L"!";
        \\    EXPECT_EQ(5u, w3.size());
        \\    EXPECT_TRUE(w3 == L"hihi!");
        \\
        \\    std::string s = "xy";
        \\    append_narrow_ref(s, 'Z');
        \\    EXPECT_STREQ("xyZbar!bazzz", s.c_str());
        \\
        \\    std::string s2 = "ab";
        \\    s2 += s2;
        \\    EXPECT_STREQ("abab", s2.c_str());
        \\
        \\    std::string s3 = s2 + "!";
        \\    EXPECT_STREQ("abab!", s3.c_str());
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = cpp_src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });
    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("zest-0ih (6) failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "zest-0ih Neon R1 (1, 2, 3): non-optional ptr subscript, wstring fields/returns/EXPECT_EQ, wstring_view" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/shim", .{work_dir});
    defer allocator.free(shim_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/neon_r1_wstr.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/neon_r1_wstr.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    const cpp_src =
        \\#include <string>
        \\#include <string_view>
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\struct WTextHolder {
        \\    std::wstring text;
        \\};
        \\
        \\static std::wstring make_wide() {
        \\    return std::wstring(L"hi");
        \\}
        \\
        \\TEST(Zest0ihNeonR1WStr, SubscriptFieldsReturnsAndViews) {
        \\    // Finding 1: non-optional pointer subscripts (`c_str()`, `data()`, `p + 1`)
        \\    std::string s = "abc";
        \\    EXPECT_EQ('a', s.c_str()[0]);
        \\    EXPECT_EQ('b', s.data()[1]);
        \\    const char* cp = "xyz";
        \\    EXPECT_EQ('y', (cp + 1)[0]);
        \\
        \\    std::wstring ws = L"def";
        \\    EXPECT_EQ(L'd', ws.c_str()[0]);
        \\    EXPECT_EQ(L'e', ws.data()[1]);
        \\    const wchar_t* wp = L"uvw";
        \\    EXPECT_EQ(L'v', (wp + 1)[0]);
        \\
        \\    // Finding 2: wstring struct field, function return, concat, EXPECT_EQ/NE
        \\    WTextHolder h;
        \\    h.text.push_back(L'Q');
        \\    h.text += L"R";
        \\    EXPECT_EQ(2u, h.text.size());
        \\    EXPECT_EQ(L'Q', h.text[0]);
        \\    EXPECT_EQ(L'R', h.text[1]);
        \\    EXPECT_TRUE(make_wide() == L"hi");
        \\    std::wstring joined = make_wide() + h.text;
        \\    EXPECT_EQ(joined, L"hiQR");
        \\    EXPECT_NE(joined, L"other");
        \\
        \\    // Finding 3: std::wstring_view / std::string_view construction and ==/!=
        \\    std::wstring_view wv_lit = L"hiQR";
        \\    std::wstring_view wv_ptr(wp);
        \\    std::wstring_view wv_from_ws(joined);
        \\    EXPECT_TRUE(joined == wv_lit);
        \\    EXPECT_TRUE(wv_lit == joined);
        \\    EXPECT_TRUE(wv_from_ws == wv_lit);
        \\    EXPECT_TRUE(wv_ptr == L"uvw");
        \\    EXPECT_TRUE(wv_ptr != L"xyz");
        \\
        \\    std::string_view sv_ptr(cp);
        \\    std::string s_xyz = "xyz";
        \\    EXPECT_TRUE(s_xyz == sv_ptr);
        \\    EXPECT_TRUE(sv_ptr == s_xyz);
        \\    EXPECT_TRUE(sv_ptr == "xyz");
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = cpp_src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });

    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("zest-0ih Neon R1 (1,2,3) failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "zest-0ih Neon R1 (4): scoped/auto/unsigned anonymous enums and cross-header typedef enum auto-import" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/shim", .{work_dir});
    defer allocator.free(shim_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    // Part A: scoped anonymous enums, `auto x = MODE_A;`, and large unsigned anonymous enums.
    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/neon_r1_enum.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/neon_r1_enum.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    const cpp_src =
        \\#include <stdint.h>
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\namespace ns_anon {
        \\enum { SCOPED_A = 5, SCOPED_B = 6 };
        \\}
        \\
        \\struct BoxAnon {
        \\    enum { K_VAL = 42 };
        \\};
        \\
        \\enum { BIG_U32 = 0x80000000U, BIG_U32_NEXT };
        \\enum { BIG_I64 = 0x100000000LL };
        \\
        \\TEST(Zest0ihNeonR1Enum, ScopedAutoAndLargeUnsigned) {
        \\    auto ax = ns_anon::SCOPED_A;
        \\    auto bx = BoxAnon::K_VAL;
        \\    int total = ax + bx + ns_anon::SCOPED_B;
        \\    EXPECT_EQ(53, total);
        \\
        \\    auto u0 = BIG_U32;
        \\    auto u1 = BIG_U32_NEXT;
        \\    EXPECT_EQ(0x80000000U, static_cast<uint32_t>(u0));
        \\    EXPECT_EQ(0x80000001U, static_cast<uint32_t>(u1));
        \\    int64_t big = BIG_I64;
        \\    EXPECT_EQ(0x100000000LL, big);
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = cpp_src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try testing.expect(std.mem.find(u8, res.zig_source, "unnamed_enum") == null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const BIG_U32: u32 = 2147483648;") != null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });
    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("zest-0ih Neon R1 (4a) failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }

    // Part B: cross-header `typedef enum { CROSS_A = 1 } CrossMode;` vs anonymous `enum { BARE_A = 7 };`
    // in a skipped local header with `--auto-imports`.
    const ext_hdr_path = try std.fmt.allocPrint(allocator, "{s}/shared_modes.h", .{work_dir});
    defer allocator.free(ext_hdr_path);
    const consumer_cpp_path = try std.fmt.allocPrint(allocator, "{s}/consumer.cpp", .{work_dir});
    defer allocator.free(consumer_cpp_path);

    const ext_hdr_src =
        \\#pragma once
        \\typedef enum { CROSS_A = 1, CROSS_B = 2 } CrossMode;
        \\enum { BARE_A = 7 };
        \\
    ;
    const consumer_src =
        \\#include "shared_modes.h"
        \\int use_cross(CrossMode m) {
        \\    return (m == CROSS_A ? 10 : 0) + BARE_A;
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = ext_hdr_path, .data = ext_hdr_src });
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = consumer_cpp_path, .data = consumer_src });

    const c_json = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = consumer_cpp_path,
        .extra_args = &.{ "-I", work_dir },
    });
    defer allocator.free(c_json);

    const c_res = try CppTranslator.translateJson(allocator, c_json, .{
        .source_file = consumer_cpp_path,
        .header_scope = .paired_header,
        .project_root = work_dir,
    }, .{
        .io = io,
        .auto_imports = true,
        .project_root = work_dir,
        .source_file = consumer_cpp_path,
    });
    defer c_res.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), c_res.parse_error_count);
    // `CROSS_A` belongs to `typedef enum ... CrossMode`, so it MUST bind to `CrossMode.cross_a`!
    try testing.expect(std.mem.find(u8, c_res.zig_source, ".CrossMode.cross_a;") != null);
    // `BARE_A` is a true anonymous enum constant, so it binds directly to `.BARE_A;`!
    try testing.expect(std.mem.find(u8, c_res.zig_source, ".BARE_A;") != null);
}

test "zest-0ih Neon R1 (5, 6, 7, 8): extern C scoping/C-ABI/variadic, switch fallthrough/single-stmt, ref literal default, embedded-NUL & long hex" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/shim", .{work_dir});
    defer allocator.free(shim_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/neon_r1_misc.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/neon_r1_misc.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    const cpp_src =
        \\#include <string>
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\// Finding 5a: global extern "C" struct vs same-named C++ struct in namespace
        \\extern "C" {
        \\struct SharedHeader {
        \\    int magic;
        \\};
        \\// Finding 5b: struct inside extern "C" with non-C-ABI std::string field
        \\struct NonAbiBox {
        \\    std::string label;
        \\};
        \\// Finding 5c: variadic extern "C" function must not emit invalid export fn(anytype)
        \\int c_variadic_fn(int base, ...) {
        \\    return base + 1;
        \\}
        \\}
        \\
        \\namespace internal {
        \\struct SharedHeader {
        \\    std::string name;
        \\};
        \\}
        \\
        \\// Finding 6a, 6b, 6c: switch [[fallthrough]], non-empty fallthrough, fallthrough to default, single-stmt body
        \\int switch_fallthrough(int x, bool early) {
        \\    int acc = 0;
        \\    switch (x) {
        \\        case 1:
        \\            [[fallthrough]];
        \\        case 2:
        \\            return 42;
        \\        case 3:
        \\            acc += 10;
        \\            if (early) break;
        \\            [[fallthrough]];
        \\        case 4:
        \\            acc += 20;
        \\            break;
        \\        case 5:
        \\            acc += 30;
        \\            [[fallthrough]];
        \\        default:
        \\            acc += 1;
        \\            break;
        \\    }
        \\    return acc;
        \\}
        \\
        \\int switch_single_default(int x) {
        \\    switch (x) default: return 99;
        \\}
        \\
        \\int switch_single_case(int x) {
        \\    switch (x) case 7: return 77;
        \\    return 0;
        \\}
        \\
        \\// Finding 7: CXXDefaultArgExpr literal default bound to `const T&`
        \\int take_int_ref(const int& x = 42) {
        \\    return x;
        \\}
        \\
        \\double take_dbl_ref(const double& d = 3.5) {
        \\    return d;
        \\}
        \\
        \\TEST(Zest0ihNeonR1Misc, AllEdgeCases) {
        \\    SharedHeader ch = {7};
        \\    EXPECT_EQ(7, ch.magic);
        \\    internal::SharedHeader ih;
        \\    ih.name = "ok";
        \\    EXPECT_STREQ("ok", ih.name.c_str());
        \\    NonAbiBox nb;
        \\    nb.label = "box";
        \\    EXPECT_STREQ("box", nb.label.c_str());
        \\    EXPECT_EQ(11, c_variadic_fn(10));
        \\
        \\    EXPECT_EQ(42, switch_fallthrough(1, false));
        \\    EXPECT_EQ(42, switch_fallthrough(2, false));
        \\    EXPECT_EQ(30, switch_fallthrough(3, false));
        \\    EXPECT_EQ(10, switch_fallthrough(3, true));
        \\    EXPECT_EQ(20, switch_fallthrough(4, false));
        \\    EXPECT_EQ(31, switch_fallthrough(5, false));
        \\    EXPECT_EQ(1, switch_fallthrough(99, false));
        \\    EXPECT_EQ(99, switch_single_default(123));
        \\    EXPECT_EQ(77, switch_single_case(7));
        \\    EXPECT_EQ(0, switch_single_case(8));
        \\
        \\    EXPECT_EQ(42, take_int_ref());
        \\    EXPECT_EQ(15, take_int_ref(15));
        \\    EXPECT_EQ(3.5, take_dbl_ref());
        \\
        \\    // Finding 8b: embedded NUL C-string semantics on 1-arg ctor & += vs 2-arg (ptr, len)
        \\    std::string s_nul("a\0b");
        \\    EXPECT_EQ(1u, s_nul.size());
        \\    s_nul += "c\0d";
        \\    EXPECT_EQ(2u, s_nul.size());
        \\    EXPECT_STREQ("ac", s_nul.c_str());
        \\    std::string s_full("a\0b", 3);
        \\    EXPECT_EQ(3u, s_full.size());
        \\
        \\    std::wstring w_nul(L"a\0b");
        \\    EXPECT_EQ(1u, w_nul.size());
        \\    w_nul += L"c\0d";
        \\    EXPECT_EQ(2u, w_nul.size());
        \\    EXPECT_EQ(L'a', w_nul[0]);
        \\    EXPECT_EQ(L'c', w_nul[1]);
        \\
        \\    // Finding 8c: long hex escape with leading zeros (> 8 hex digits)
        \\    const wchar_t* hex_long = L"\x0000000041";
        \\    EXPECT_EQ(L'A', hex_long[0]);
        \\    EXPECT_EQ(0, hex_long[1]);
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = cpp_src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer allocator.free(res.zig_source);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const SharedHeader = extern struct {") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const NonAbiBox = struct {") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "export fn c_variadic_fn") == null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });
    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("zest-0ih Neon R1 (5,6,7,8) failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "zest-0ih Neon R2 (1, 2, 3, 4): 2-arg string_view/wstring_view slicing, recursive C-ABI struct/union check, switch if/else/[[likely]] termination, narrow embedded-NUL =/==" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/shim", .{work_dir});
    defer allocator.free(shim_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/neon_r2_fixes.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/neon_r2_fixes.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    const cpp_src =
        \\#include <string>
        \\#include <string_view>
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\// Finding 2: non-extern struct inside union, and transitive non-C-ABI struct inside extern "C"
        \\struct AutoPoint {
        \\    int x;
        \\    int y;
        \\};
        \\union ShapeUnion {
        \\    AutoPoint pt;
        \\    int raw[2];
        \\};
        \\extern "C" {
        \\struct InnerBad {
        \\    std::string label;
        \\};
        \\struct OuterBad {
        \\    InnerBad inner;
        \\};
        \\struct OuterBadArr {
        \\    InnerBad items[2];
        \\};
        \\struct InnerGood {
        \\    int a;
        \\    int b;
        \\};
        \\struct OuterGood {
        \\    InnerGood g;
        \\    InnerGood arr[2];
        \\};
        \\}
        \\
        \\// Finding 3: switch case ending in exhaustive if/else return or [[likely]] return
        \\int switch_exhaustive_ret(int x, bool flag) {
        \\    switch (x) {
        \\        case 1:
        \\            if (flag) {
        \\                return 10;
        \\            } else {
        \\                return 20;
        \\            }
        \\        case 2:
        \\            [[likely]] return 30;
        \\        case 3:
        \\            return 40;
        \\        default:
        \\            return 0;
        \\    }
        \\}
        \\
        \\TEST(Zest0ihNeonR2, AllFourRound2EdgeCases) {
        \\    // Finding 1a: 2-arg std::wstring_view(L"hello", 2) precedence
        \\    std::wstring_view wv2(L"hello", 2);
        \\    EXPECT_EQ(2u, wv2.size());
        \\    EXPECT_TRUE(wv2 == L"he");
        \\
        \\    // Finding 1b: 2-arg view/string over non-optional pointers (c_str, data, ptr + 1)
        \\    std::string s = "abcdef";
        \\    std::string_view sv_cstr(s.c_str(), 2);
        \\    std::string_view sv_data(s.data(), 3);
        \\    const char* cp = "uvwxyz";
        \\    std::string_view sv_arith(cp + 1, 2);
        \\    std::string s_sub(s.c_str(), 2);
        \\    EXPECT_TRUE(sv_cstr == "ab");
        \\    EXPECT_TRUE(sv_data == "abc");
        \\    EXPECT_TRUE(sv_arith == "vw");
        \\    EXPECT_STREQ("ab", s_sub.c_str());
        \\
        \\    std::wstring ws = L"ghijkl";
        \\    std::wstring_view wv_cstr(ws.c_str(), 2);
        \\    std::wstring_view wv_data(ws.data(), 3);
        \\    const wchar_t* wp = L"mnop";
        \\    std::wstring_view wv_arith(wp + 1, 2);
        \\    EXPECT_TRUE(wv_cstr == L"gh");
        \\    EXPECT_TRUE(wv_data == L"ghi");
        \\    EXPECT_TRUE(wv_arith == L"no");
        \\
        \\    // Finding 2: union with auto-layout struct, transitive OuterBad, and valid OuterGood
        \\    ShapeUnion su;
        \\    su.pt = {3, 4};
        \\    EXPECT_EQ(3, su.pt.x);
        \\    OuterGood og = {{1, 2}, {{3, 4}, {5, 6}}};
        \\    EXPECT_EQ(5, og.arr[1].a);
        \\    OuterBad ob;
        \\    ob.inner.label = "nested";
        \\    EXPECT_STREQ("nested", ob.inner.label.c_str());
        \\
        \\    // Finding 3: exhaustive if/else and [[likely]] return inside switch
        \\    EXPECT_EQ(10, switch_exhaustive_ret(1, true));
        \\    EXPECT_EQ(20, switch_exhaustive_ret(1, false));
        \\    EXPECT_EQ(30, switch_exhaustive_ret(2, false));
        \\    EXPECT_EQ(40, switch_exhaustive_ret(3, false));
        \\
        \\    // Finding 4: narrow std::string operator= and operator== with embedded NUL literals
        \\    std::string sn = "init";
        \\    sn = "a\0b";
        \\    EXPECT_EQ(1u, sn.size());
        \\    EXPECT_TRUE(sn == "a\0c");
        \\    EXPECT_STREQ("a", sn.c_str());
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = cpp_src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer res.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const ShapeUnion = union {") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const OuterBad = struct {") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const OuterBadArr = struct {") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const OuterGood = extern struct {") != null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });
    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("zest-0ih Neon R2 failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "zest-0ih Neon R3 (1, 2): memcpy/memset ptr-arith & wide-lit slice target parens, bare union this/addressOf arrow assign" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/shim", .{work_dir});
    defer allocator.free(shim_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/neon_r3_fixes.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/neon_r3_fixes.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    const cpp_src =
        \\#include <string.h>
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\struct AutoPtR3 {
        \\    int x;
        \\    int y;
        \\};
        \\
        \\union ShapeUnionR3 {
        \\    AutoPtR3 pt;
        \\    int raw[2];
        \\    void setPt(AutoPtR3 p) {
        \\        pt = p;
        \\    }
        \\};
        \\
        \\static void copy_offset(int* dst, const int* src, size_t n) {
        \\    memcpy(dst + 1, src + 2, n * sizeof(int));
        \\}
        \\
        \\static void zero_offset(int* dst, size_t n) {
        \\    memset(dst + 1, 0, n * sizeof(int));
        \\}
        \\
        \\TEST(Zest0ihNeonR3, SliceTargetParensAndBareUnionArrowAssign) {
        \\    // Finding 1: memcpy/memset with ptr arithmetic & wide literal slice targets
        \\    int src[5] = {10, 20, 30, 40, 50};
        \\    int dst[5] = {1, 2, 3, 4, 5};
        \\    copy_offset(dst, src, 2);
        \\    EXPECT_EQ(1, dst[0]);
        \\    EXPECT_EQ(30, dst[1]);
        \\    EXPECT_EQ(40, dst[2]);
        \\    EXPECT_EQ(4, dst[3]);
        \\
        \\    zero_offset(dst, 2);
        \\    EXPECT_EQ(1, dst[0]);
        \\    EXPECT_EQ(0, dst[1]);
        \\    EXPECT_EQ(0, dst[2]);
        \\    EXPECT_EQ(4, dst[3]);
        \\
        \\    wchar_t wbuf[4] = {0, 0, 0, 0};
        \\    memcpy(wbuf, L"hello", 3 * sizeof(wchar_t));
        \\    EXPECT_EQ(L'h', wbuf[0]);
        \\    EXPECT_EQ(L'e', wbuf[1]);
        \\    EXPECT_EQ(L'l', wbuf[2]);
        \\    EXPECT_EQ(0, wbuf[3]);
        \\
        \\    // Finding 2: bare union method (`this->pt = p`), `(&su)->pt = ...`, and nullable `sp->pt = ...`
        \\    ShapeUnionR3 su;
        \\    su.setPt({3, 4});
        \\    EXPECT_EQ(3, su.pt.x);
        \\    EXPECT_EQ(4, su.pt.y);
        \\    (&su)->pt = {7, 8};
        \\    EXPECT_EQ(7, su.pt.x);
        \\    EXPECT_EQ(8, su.pt.y);
        \\    ShapeUnionR3* sp = &su;
        \\    sp->pt = {9, 10};
        \\    EXPECT_EQ(9, su.pt.x);
        \\    EXPECT_EQ(10, su.pt.y);
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = cpp_src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer res.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });
    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("zest-0ih Neon R3 failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "zest-0ih Neon R4 (1, 2, 3): readonly std::equal array decay stays const, bare union many-ptr/decayed-array arrow assign, cast-wrapped wide lit memcpy" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/shim", .{work_dir});
    defer allocator.free(shim_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/neon_r4_fixes.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/neon_r4_fixes.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    const cpp_src =
        \\#include <algorithm>
        \\#include <array>
        \\#include <string.h>
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\struct AutoPtR4 {
        \\    int x;
        \\    int y;
        \\};
        \\
        \\union ShapeUnionR4 {
        \\    AutoPtR4 pt;
        \\    int raw[2];
        \\};
        \\
        \\static void set_many_union(ShapeUnionR4* arr, AutoPtR4 a, AutoPtR4 b) {
        \\    arr->pt = a;
        \\    (arr + 1)->pt = b;
        \\}
        \\
        \\static void set_nullable_many_union(ShapeUnionR4* arr, AutoPtR4 a, AutoPtR4 b) {
        \\    if (arr != nullptr) {
        \\        arr->pt = a;
        \\        arr[1].pt = b;
        \\    }
        \\}
        \\
        \\TEST(Zest0ihNeonR4, ReadonlyArrayDecayBareUnionManyPtrAndCastWideMemcpy) {
        \\    // Finding 1: non-mutating std::equal and non-decayed std::to_array must keep fixed arrays `const`
        \\    int a[3] = {1, 2, 3};
        \\    int b[3] = {1, 2, 3};
        \\    EXPECT_TRUE(std::equal(a, a + 3, b));
        \\    auto arr_copy = std::to_array(a);
        \\    EXPECT_EQ(3, arr_copy[2]);
        \\
        \\    // Finding 2: bare union arrow-assign on `[*]T`, `?[*]T`, `(p + 1)->pt`, and decayed fixed array `uarr->pt`
        \\    ShapeUnionR4 uarr[2];
        \\    uarr->pt = {1, 2};
        \\    EXPECT_EQ(1, uarr[0].pt.x);
        \\    EXPECT_EQ(2, uarr[0].pt.y);
        \\    set_many_union(uarr, {10, 20}, {30, 40});
        \\    EXPECT_EQ(10, uarr[0].pt.x);
        \\    EXPECT_EQ(20, uarr[0].pt.y);
        \\    EXPECT_EQ(30, uarr[1].pt.x);
        \\    EXPECT_EQ(40, uarr[1].pt.y);
        \\    set_nullable_many_union(uarr, {55, 66}, {77, 88});
        \\    EXPECT_EQ(55, uarr[0].pt.x);
        \\    EXPECT_EQ(66, uarr[0].pt.y);
        \\    EXPECT_EQ(77, uarr[1].pt.x);
        \\    EXPECT_EQ(88, uarr[1].pt.y);
        \\    set_nullable_many_union(nullptr, {1, 1}, {2, 2});
        \\
        \\    // Finding 3: memcpy with static_cast/C-cast wide literal must parenthesize `&[_:0]i32{...}`
        \\    wchar_t wbuf[4] = {0, 0, 0, 0};
        \\    memcpy(wbuf, static_cast<const wchar_t*>(L"hello"), 3 * sizeof(wchar_t));
        \\    EXPECT_EQ(L'h', wbuf[0]);
        \\    EXPECT_EQ(L'e', wbuf[1]);
        \\    EXPECT_EQ(L'l', wbuf[2]);
        \\    EXPECT_EQ(0, wbuf[3]);
        \\    memcpy(wbuf, (const wchar_t*)(L"xyz"), 2 * sizeof(wchar_t));
        \\    EXPECT_EQ(L'x', wbuf[0]);
        \\    EXPECT_EQ(L'y', wbuf[1]);
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = cpp_src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer res.deinit(allocator);

    if (res.parse_error_count != 0) {
        std.debug.print("zest-0ih Neon R4 parse errors ({d}):\n{s}\n", .{ res.parse_error_count, res.zig_source });
        return error.ZigParseFailed;
    }

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });
    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("zest-0ih Neon R4 failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "zest-66z (1): concrete base-class inheritance flattening, base ctor init, inherited member/method routing, DerivedToBase casts" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/shim", .{work_dir});
    defer allocator.free(shim_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/wave4_inherit.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/wave4_inherit.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    const cpp_src =
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\class Base {
        \\public:
        \\    int x;
        \\    explicit Base(int v) : x(v) {}
        \\    int get() const { return x; }
        \\    void bump(int d) { x += d; }
        \\};
        \\
        \\class Derived : public Base {
        \\public:
        \\    int y;
        \\    Derived(int v, int w) : Base(v), y(w) {}
        \\    Derived(int v, int w, int extra) : Base(v) {
        \\        y = w + extra;
        \\    }
        \\    int sum() const { return x + get() + y; }
        \\    void bump_both(int d) {
        \\        bump(d);
        \\        y += d;
        \\    }
        \\};
        \\
        \\class GrandChild : public Derived {
        \\public:
        \\    int z;
        \\    GrandChild(int a, int b, int c) : Derived(a, b), z(c) {}
        \\    int total() const { return x + y + z + get(); }
        \\};
        \\
        \\struct BaseA {
        \\    int a;
        \\    BaseA(int v) : a(v) {}
        \\    int getA() const { return a; }
        \\};
        \\
        \\struct BaseB {
        \\    int b;
        \\    BaseB(int v) : b(v) {}
        \\    int getB() const { return b; }
        \\};
        \\
        \\struct Combo : public BaseA, public BaseB {
        \\    int c;
        \\    Combo(int av, int bv, int cv) : BaseA(av), BaseB(bv), c(cv) {}
        \\    int all() const { return a + b + c + getA() + getB(); }
        \\};
        \\
        \\static int read_base_ptr(const Base* b) { return b ? b->get() : -1; }
        \\static int read_base_ref(const Base& b) { return b.get(); }
        \\static void mut_base_ref(Base& b, int d) { b.bump(d); }
        \\static int read_a_ptr(const BaseA* pa) { return pa ? pa->getA() : -1; }
        \\static int read_b_ref(const BaseB& rb) { return rb.getB(); }
        \\
        \\TEST(Zest66zInherit, ConcreteSingleMultiAndDeepInheritance) {
        \\    Derived d(10, 5);
        \\    EXPECT_EQ(10, d.get());
        \\    EXPECT_EQ(25, d.sum());
        \\    d.bump_both(3);
        \\    EXPECT_EQ(13, d.get());
        \\    EXPECT_EQ(8, d.y);
        \\    EXPECT_EQ(34, d.sum());
        \\    EXPECT_EQ(13, read_base_ptr(&d));
        \\    EXPECT_EQ(13, read_base_ref(d));
        \\    mut_base_ref(d, 7);
        \\    EXPECT_EQ(20, d.get());
        \\
        \\    Derived* dp = &d;
        \\    EXPECT_EQ(20, read_base_ptr(dp));
        \\    Derived* null_dp = nullptr;
        \\    EXPECT_EQ(-1, read_base_ptr(null_dp));
        \\    const Base* bp = static_cast<const Base*>(&d);
        \\    EXPECT_EQ(20, read_base_ptr(bp));
        \\    Base sliced = d;
        \\    EXPECT_EQ(20, sliced.get());
        \\
        \\    Derived d2(4, 5, 6);
        \\    EXPECT_EQ(4, d2.get());
        \\    EXPECT_EQ(11, d2.y);
        \\
        \\    GrandChild gc(2, 3, 4);
        \\    EXPECT_EQ(2, gc.get());
        \\    EXPECT_EQ(11, gc.total());
        \\    EXPECT_EQ(2, read_base_ptr(&gc));
        \\    EXPECT_EQ(2, read_base_ref(gc));
        \\
        \\    Combo combo(10, 20, 30);
        \\    EXPECT_EQ(10, combo.getA());
        \\    EXPECT_EQ(20, combo.getB());
        \\    EXPECT_EQ(90, combo.all());
        \\    EXPECT_EQ(10, read_a_ptr(&combo));
        \\    EXPECT_EQ(20, read_b_ref(combo));
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = cpp_src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer res.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try testing.expect(std.mem.find(u8, res.zig_source, "TODO(inheritance)") == null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });
    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("zest-66z (1) failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "zest-66z (2): user overloaded & conversion operators without raw @\"operator...\" identifiers" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/shim", .{work_dir});
    defer allocator.free(shim_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    // Skipped external header declaring operator->, operator bool, operator T*, operator+
    // so we also prove ZERO raw @"operator..." identifiers even when decl_zig_names lacks the ID.
    const ext_hdr_path = try std.fmt.allocPrint(allocator, "{s}/ext_ops.h", .{work_dir});
    defer allocator.free(ext_hdr_path);
    const ext_hdr_src =
        \\#pragma once
        \\struct ExtPayload { int val; };
        \\struct ExtHandle {
        \\    ExtPayload* p;
        \\    ExtPayload* operator->() const { return p; }
        \\    explicit operator bool() const { return p != nullptr; }
        \\    operator ExtPayload*() const { return p; }
        \\    ExtHandle operator+(int delta) const { return ExtHandle{ p }; }
        \\};
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = ext_hdr_path, .data = ext_hdr_src });

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/wave4_ops.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/wave4_ops.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    const cpp_src =
        \\#include <string>
        \\#include <vector>
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\struct Target {
        \\    int value;
        \\    int doubled() const { return value * 2; }
        \\};
        \\
        \\struct Handle {
        \\    Target* ptr;
        \\    explicit Handle(Target* p) : ptr(p) {}
        \\    Target* operator->() const { return ptr; }
        \\    Target& operator*() const { return *ptr; }
        \\    explicit operator bool() const { return ptr != nullptr; }
        \\    operator Target*() const { return ptr; }
        \\};
        \\
        \\struct Vec {
        \\    int x;
        \\    int y;
        \\    Vec(int a, int b) : x(a), y(b) {}
        \\    Vec operator+(const Vec& o) const { return Vec(x + o.x, y + o.y); }
        \\    Vec operator-(const Vec& o) const { return Vec(x - o.x, y - o.y); }
        \\    Vec operator*(int s) const { return Vec(x * s, y * s); }
        \\    bool operator==(const Vec& o) const { return x == o.x && y == o.y; }
        \\    bool operator!=(const Vec& o) const { return !(*this == o); }
        \\    bool operator<(const Vec& o) const { return (x + y) < (o.x + o.y); }
        \\    int operator[](int i) const { return i == 0 ? x : y; }
        \\    int operator()(int scale) const { return (x + y) * scale; }
        \\    operator int() const { return x + y; }
        \\};
        \\
        \\static Vec operator/(const Vec& v, int d) {
        \\    return Vec(v.x / d, v.y / d);
        \\}
        \\
        \\static int take_target_ptr(Target* t) {
        \\    return t ? t->value : -1;
        \\}
        \\
        \\TEST(Zest66zOps, OverloadedAndConversionOperators) {
        \\    Target t = {21};
        \\    Handle h(&t);
        \\    EXPECT_TRUE(static_cast<bool>(h));
        \\    EXPECT_EQ(42, h->doubled());
        \\    EXPECT_EQ(21, (*h).value);
        \\    EXPECT_EQ(21, take_target_ptr(h));
        \\
        \\    Handle empty_h(nullptr);
        \\    EXPECT_FALSE(static_cast<bool>(empty_h));
        \\
        \\    Vec a(3, 4);
        \\    Vec b(1, 2);
        \\    Vec c = a + b;
        \\    EXPECT_TRUE(c == Vec(4, 6));
        \\    EXPECT_TRUE(c != a);
        \\    EXPECT_TRUE(b < a);
        \\    Vec d = c - b;
        \\    EXPECT_TRUE(d == a);
        \\    Vec e = a * 2;
        \\    EXPECT_EQ(6, e[0]);
        \\    EXPECT_EQ(8, e[1]);
        \\    Vec f = e / 2;
        \\    EXPECT_TRUE(f == a);
        \\    EXPECT_EQ(21, a(3));
        \\    int total = a;
        \\    EXPECT_EQ(7, total);
        \\
        \\    // Existing STL string lifting (including dereferenced std::string*) stays intact.
        \\    std::string s = "true";
        \\    std::string* sp = &s;
        \\    EXPECT_TRUE(*sp == "true");
        \\    EXPECT_TRUE(s == "true");
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = cpp_src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer res.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try testing.expect(std.mem.find(u8, res.zig_source, "@\"operator") == null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });
    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("zest-66z (2) failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }

    // Also verify skipped-header operator calls emit ZERO raw @"operator..." identifiers.
    const ext_cpp_path = try std.fmt.allocPrint(allocator, "{s}/wave4_ext_ops.cpp", .{work_dir});
    defer allocator.free(ext_cpp_path);
    const ext_cpp_src =
        \\#include "ext_ops.h"
        \\int use_ext(ExtHandle h) {
        \\    if (h) {
        \\        ExtPayload* p = h;
        \\        ExtHandle h2 = h + 1;
        \\        return h->val + h2->val + (p ? p->val : 0);
        \\    }
        \\    return 0;
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = ext_cpp_path, .data = ext_cpp_src });
    const ext_json = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = ext_cpp_path,
        .extra_args = &.{ "-I", work_dir },
    });
    defer allocator.free(ext_json);

    const ext_res = try CppTranslator.translateJson(allocator, ext_json, .{
        .source_file = ext_cpp_path,
        .include_dirs = &.{work_dir},
    }, .{ .io = io });
    defer ext_res.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), ext_res.parse_error_count);
    try testing.expect(std.mem.find(u8, ext_res.zig_source, "@\"operator") == null);
}

test "zest-66z (3): split-directory paired header matching and --follow-included-sources" {
    const allocator = testing.allocator;
    const io = testing.io;
    const CliMain = @import("main.zig");

    // 3a. Unit checks on split-dir paired headers & system-header rejection.
    try testing.expect(ClangAst.isPairedHeader("include/tesseract/unichar.h", "src/ccutil/unichar.cpp"));
    try testing.expect(ClangAst.isPairedHeader("/proj/include/foo/bar_inl.h", "/proj/src/bar.cpp"));
    try testing.expect(ClangAst.isPairedHeader("/proj/src/hb-buffer-private.hh", "/proj/src/hb-buffer.cc"));
    try testing.expect(!ClangAst.isPairedHeader("/usr/include/unichar.h", "src/ccutil/unichar.cpp"));
    try testing.expect(!ClangAst.isPairedHeader("include/tesseract/other.h", "src/ccutil/unichar.cpp"));

    // 3b. CLI flag `--follow-included-sources` parsing.
    {
        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        var msg: []const u8 = "";
        const cfg = try CliMain.parseCliArgs(arena_state.allocator(), &.{
            "translate-cpp",
            "harfbuzz.cc",
            "--follow-included-sources",
        }, null, &msg);
        try testing.expect(cfg.follow_included_sources);
    }

    // 3c. End-to-end split-dir paired header (`include/pkg/unichar.h` + `src/util/unichar.cpp`).
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const inc_pkg_dir = try std.fmt.allocPrint(allocator, "{s}/include/pkg", .{work_dir});
    defer allocator.free(inc_pkg_dir);
    const inc_dir = try std.fmt.allocPrint(allocator, "{s}/include", .{work_dir});
    defer allocator.free(inc_dir);
    const src_dir = try std.fmt.allocPrint(allocator, "{s}/src/util", .{work_dir});
    defer allocator.free(src_dir);
    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/shim", .{work_dir});
    defer allocator.free(shim_dir);
    try Io.Dir.cwd().createDirPath(io, inc_pkg_dir);
    try Io.Dir.cwd().createDirPath(io, src_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    const hdr_path = try std.fmt.allocPrint(allocator, "{s}/unichar.h", .{inc_pkg_dir});
    defer allocator.free(hdr_path);
    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/unichar.cpp", .{src_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/unichar.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = hdr_path,
        .data =
        \\#pragma once
        \\class UniChar {
        \\public:
        \\    int code;
        \\    explicit UniChar(int c);
        \\    int doubled() const;
        \\};
        \\
        ,
    });
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = cpp_path,
        .data =
        \\#include "pkg/unichar.h"
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\UniChar::UniChar(int c) : code(c) {}
        \\int UniChar::doubled() const { return code * 2; }
        \\
        \\TEST(Zest66zSplitHeader, OutOfLineMethodsEmitted) {
        \\    UniChar u(21);
        \\    EXPECT_EQ(42, u.doubled());
        \\}
        \\
        ,
    });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", inc_dir, "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
        .include_dirs = &.{inc_dir},
    }, .{ .io = io });
    defer res.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const UniChar = struct") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub fn doubled(") != null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });
    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("zest-66z (3 split header) failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }

    // 3d. End-to-end amalgamated TU with `--follow-included-sources`.
    const amalg_dir = try std.fmt.allocPrint(allocator, "{s}/amalg", .{work_dir});
    defer allocator.free(amalg_dir);
    try Io.Dir.cwd().createDirPath(io, amalg_dir);
    const part_a_path = try std.fmt.allocPrint(allocator, "{s}/part_a.cc", .{amalg_dir});
    defer allocator.free(part_a_path);
    const part_b_path = try std.fmt.allocPrint(allocator, "{s}/part_b.cpp", .{amalg_dir});
    defer allocator.free(part_b_path);
    const amalg_path = try std.fmt.allocPrint(allocator, "{s}/amalg.cc", .{amalg_dir});
    defer allocator.free(amalg_path);
    const amalg_zig_path = try std.fmt.allocPrint(allocator, "{s}/amalg.zig", .{work_dir});
    defer allocator.free(amalg_zig_path);

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = part_a_path,
        .data = "static int part_a_val() { return 19; }\n",
    });
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = part_b_path,
        .data = "static int part_b_val() { return 23; }\n",
    });
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = amalg_path,
        .data =
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\#include "part_a.cc"
        \\#include "part_b.cpp"
        \\
        \\TEST(Zest66zAmalg, IncludedSourcesEmitted) {
        \\    EXPECT_EQ(42, part_a_val() + part_b_val());
        \\}
        \\
        ,
    });

    const amalg_json = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = amalg_path,
        .extra_args = &.{ "-I", amalg_dir, "-I", shim_dir },
    });
    defer allocator.free(amalg_json);

    // Without follow_included_sources, included .cc/.cpp definitions are omitted.
    {
        var parsed_off = try ClangAst.extractUserDecls(allocator, amalg_json, .{
            .source_file = amalg_path,
            .follow_included_sources = false,
        });
        defer parsed_off.deinit();
        var saw_part_a = false;
        for (parsed_off.decls) |d| {
            if (std.mem.eql(u8, ClangAst.getStr(d, "name") orelse "", "part_a_val")) saw_part_a = true;
        }
        try testing.expect(!saw_part_a);
    }

    // With follow_included_sources = true, included .cc/.cpp definitions ARE emitted and run!
    const amalg_res = try CppTranslator.translateJson(allocator, amalg_json, .{
        .source_file = amalg_path,
        .follow_included_sources = true,
    }, .{ .io = io });
    defer amalg_res.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), amalg_res.parse_error_count);
    try testing.expect(std.mem.find(u8, amalg_res.zig_source, "fn part_a_val(") != null);
    try testing.expect(std.mem.find(u8, amalg_res.zig_source, "fn part_b_val(") != null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = amalg_zig_path, .data = amalg_res.zig_source });
    const run_amalg = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", amalg_zig_path },
    });
    defer allocator.free(run_amalg.stdout);
    defer allocator.free(run_amalg.stderr);
    if (run_amalg.term != .exited or run_amalg.term.exited != 0) {
        std.debug.print("zest-66z (3 amalg) failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            amalg_res.zig_source,
            run_amalg.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "zest-66z (4): statement & template codegen: no _ = on assignments, comma-op in for continue, dependent template range-for bindings" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/shim", .{work_dir});
    defer allocator.free(shim_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/wave4_stmt_tmpl.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/wave4_stmt_tmpl.zig", .{work_dir});
    defer allocator.free(zig_gen_path);
    const zig_harness_path = try std.fmt.allocPrint(allocator, "{s}/wave4_stmt_tmpl_harness.zig", .{work_dir});
    defer allocator.free(zig_harness_path);

    const cpp_src =
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\// Uninstantiated FunctionTemplateDecl with dependent +=, auto local, and range-for loop var!
        \\template <typename T, typename U>
        \\U sum_slice_with_bias(const T& items, U halfrange) {
        \\    U acc = 0;
        \\    acc += halfrange;
        \\    auto saved = acc;
        \\    for (auto elem : items) {
        \\        acc += elem;
        \\    }
        \\    return acc + saved;
        \\}
        \\
        \\static int comma_for_continue(int n) {
        \\    int sum = 0;
        \\    int a = 0;
        \\    int b = n * 2;
        \\    for (; a < n; a = a + 1, b = b - 2) {
        \\        sum += a + b;
        \\    }
        \\    int x = 1;
        \\    int y = 2;
        \\    (x = 5, y += 3);
        \\    (void)(x += 2);
        \\    return sum + x + y;
        \\}
        \\
        \\TEST(Zest66zStmtTmpl, CommaForContinueAndAssignments) {
        \\    // a=0,b=8 -> 8; a=1,b=6 -> 7; a=2,b=4 -> 6; a=3,b=2 -> 5 => sum=26; x=7, y=5 => 38
        \\    EXPECT_EQ(38, comma_for_continue(4));
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = cpp_src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer res.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    // Must never emit `_ = ... += ...` or drop template range-for binding to `|_|`.
    try testing.expect(std.mem.find(u8, res.zig_source, "_ = acc +=") == null);
    try testing.expect(std.mem.find(u8, res.zig_source, "_ = x +=") == null);
    try testing.expect(std.mem.find(u8, res.zig_source, "|elem|") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "|_|") == null);
    // Comma-operator continue clause must emit plain assignments, not `blk_N: { a = ...; break :blk_N a; }`.
    try testing.expect(std.mem.find(u8, res.zig_source, "break :blk_") == null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });

    // Also compile & execute the generic `sum_slice_with_bias` function via a harness!
    const harness_src =
        \\const std = @import("std");
        \\const gen = @import("wave4_stmt_tmpl.zig");
        \\test {
        \\    _ = gen;
        \\    const arr = [_]i32{ 1, 2, 3, 4 };
        \\    const slice: []const i32 = &arr;
        \\    const got = gen.sum_slice_with_bias([]const i32, i32, &slice, 5);
        \\    // acc starts 5, saved=5, +1+2+3+4 = 15, return 15 + 5 = 20
        \\    try std.testing.expectEqual(@as(i32, 20), got);
        \\    const got_arr = gen.sum_slice_with_bias([4]i32, i32, &arr, 5);
        \\    try std.testing.expectEqual(@as(i32, 20), got_arr);
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_harness_path, .data = harness_src });

    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_harness_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("zest-66z (4) failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "zest-66z (5): anonymous callable functor globals and std::map / std::unordered_map lifting" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/shim", .{work_dir});
    defer allocator.free(shim_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/wave4_functor_map.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/wave4_functor_map.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    const cpp_src =
        \\#include <map>
        \\#include <unordered_map>
        \\#include <string>
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\static constexpr struct {
        \\    int operator()(int a, int b) const { return a > b ? a : b; }
        \\} hb_max{};
        \\
        \\static constexpr struct {
        \\    int bias;
        \\    int operator()(int x) const { return x + bias; }
        \\} add_ten{10};
        \\
        \\TEST(Zest66zFunctorMap, AnonFunctorsAndStdMaps) {
        \\    EXPECT_EQ(9, hb_max(3, 9));
        \\    EXPECT_EQ(12, hb_max(12, 4));
        \\    EXPECT_EQ(15, add_ten(5));
        \\
        \\    std::map<int, int> m;
        \\    EXPECT_TRUE(m.empty());
        \\    m[1] = 10;
        \\    m[2] = 20;
        \\    m.insert({2, 999}); // existing key must not overwrite
        \\    m.insert({3, 30});
        \\    EXPECT_FALSE(m.empty());
        \\    EXPECT_EQ(3u, m.size());
        \\    EXPECT_TRUE(m.contains(1));
        \\    EXPECT_FALSE(m.contains(99));
        \\    EXPECT_EQ(1u, m.count(2));
        \\    EXPECT_EQ(0u, m.count(99));
        \\    EXPECT_EQ(10, m[1]);
        \\    EXPECT_EQ(20, m[2]);
        \\    EXPECT_EQ(30, m[3]);
        \\    m.erase(2);
        \\    EXPECT_EQ(2u, m.size());
        \\    EXPECT_FALSE(m.contains(2));
        \\    m.clear();
        \\    EXPECT_TRUE(m.empty());
        \\
        \\    std::unordered_map<std::string, int> sm;
        \\    sm["alpha"] = 7;
        \\    sm["beta"] = 35;
        \\    EXPECT_EQ(2u, sm.size());
        \\    EXPECT_TRUE(sm.contains("alpha"));
        \\    EXPECT_EQ(42, sm["alpha"] + sm["beta"]);
        \\    sm.erase("alpha");
        \\    EXPECT_EQ(1u, sm.size());
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = cpp_src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer res.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try testing.expect(std.mem.find(u8, res.zig_source, "unnamed_at_") == null);
    try testing.expect(std.mem.find(u8, res.zig_source, "extern \"c\" var hb_max") == null);
    try testing.expect(std.mem.find(u8, res.zig_source, "fromCStr(\"alpha\")") == null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });
    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("zest-66z (5) failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "zest-66z Neon R1 (1, 2, 3): std::map owned string keys (no UAF), owned values (0 leaks), mutable m[k]/at(k) lvalues, ptr-to-map, map arrays" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/shim", .{work_dir});
    defer allocator.free(shim_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/wave4_neon_r1_map.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/wave4_neon_r1_map.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    const cpp_src =
        \\#include <map>
        \\#include <unordered_map>
        \\#include <string>
        \\#include <vector>
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\struct MapHolder {
        \\    std::map<int, int> m;
        \\    std::map<int, int> arr[2];
        \\};
        \\
        \\static size_t map_ptr_size(const std::map<int, int>* mp) {
        \\    return mp ? mp->size() : 999;
        \\}
        \\
        \\static int read_and_bump(std::map<int, int> m, int k) {
        \\    m[k] += 10;
        \\    return m[k];
        \\}
        \\
        \\TEST(Zest66zNeonR1Map, OwnedKeysValuesLvaluesPtrAndArrays) {
        \\    // Finding 1a: string key mutated & destroyed after insertion must NOT UAF!
        \\    std::unordered_map<std::string, int> sm;
        \\    {
        \\        std::string key = "ephemeral_key_0123456789";
        \\        sm[key] = 42;
        \\        key = "mutated_completely_different_buffer_9876543210";
        \\    }
        \\    EXPECT_TRUE(sm.contains("ephemeral_key_0123456789"));
        \\    EXPECT_EQ(42, sm["ephemeral_key_0123456789"]);
        \\    // Overwriting existing string key must not leak old key!
        \\    sm["ephemeral_key_0123456789"] = 99;
        \\    EXPECT_EQ(99, sm["ephemeral_key_0123456789"]);
        \\    sm.erase("ephemeral_key_0123456789");
        \\    EXPECT_FALSE(sm.contains("ephemeral_key_0123456789"));
        \\
        \\    // Finding 1b: owned values (std::string, std::vector<int>) must free cleanly on erase/clear/deinit!
        \\    std::map<std::string, std::string> ms;
        \\    ms["a"] = "hello";
        \\    ms["b"] = "world";
        \\    ms["a"] = "updated";
        \\    EXPECT_TRUE(ms["a"] == "updated");
        \\    ms.erase("b");
        \\    EXPECT_EQ(1u, ms.size());
        \\    ms.clear();
        \\    EXPECT_TRUE(ms.empty());
        \\
        \\    std::map<int, std::vector<int>> mv;
        \\    mv[1].push_back(7);
        \\    mv[1].push_back(8);
        \\    EXPECT_EQ(2u, mv[1].size());
        \\    EXPECT_EQ(7, mv[1][0]);
        \\    EXPECT_EQ(8, mv[1][1]);
        \\
        \\    // Finding 2: m[k] must be a mutable lvalue (no outer parens breaking += / ++)
        \\    std::map<int, int> m;
        \\    m[1] = 10;
        \\    m[1] += 5;
        \\    m[1]++;
        \\    EXPECT_EQ(16, m[1]);
        \\
        \\    // Finding 3a: m.at(k) = v mutable lvalue + ptr-to-map mp->size()
        \\    m.at(1) = 77;
        \\    EXPECT_EQ(77, m.at(1));
        \\    EXPECT_EQ(1u, map_ptr_size(&m));
        \\    EXPECT_EQ(999u, map_ptr_size(nullptr));
        \\
        \\    // Finding 3b: struct-field map mutation (`h.m[1]`), by-val map param, and map fixed array init
        \\    MapHolder h;
        \\    h.m[3] = 30;
        \\    h.arr[0][1] = 100;
        \\    h.arr[1][2] = 200;
        \\    EXPECT_EQ(30, h.m[3]);
        \\    EXPECT_EQ(100, h.arr[0][1]);
        \\    EXPECT_EQ(200, h.arr[1][2]);
        \\    h.m.clear();
        \\    h.arr[0].clear();
        \\    h.arr[1].clear();
        \\
        \\    std::map<int, int> local_arr[2];
        \\    local_arr[0][5] = 55;
        \\    EXPECT_EQ(55, local_arr[0][5]);
        \\    local_arr[0].clear();
        \\    local_arr[1].clear();
        \\
        \\    std::map<int, int> empty_m;
        \\    EXPECT_EQ(10, read_and_bump(empty_m, 9));
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = cpp_src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer res.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });
    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("zest-66z Neon R1 (1, 2, 3) failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "zest-66z Neon R1 (4-10): inherited default/owned init, chained/many-ptr DerivedToBase, user operator=, templated functor, anon arrays/typedefs, desugared forwarding, uppercase ext" {
    const allocator = testing.allocator;
    const io = testing.io;

    // Finding 10: uppercase C++ source extensions recognized by `isCppSourcePath`.
    try testing.expect(ClangAst.isCppSourcePath("foo.CC"));
    try testing.expect(ClangAst.isCppSourcePath("foo.CPP"));
    try testing.expect(ClangAst.isCppSourcePath("foo.CXX"));

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/shim", .{work_dir});
    defer allocator.free(shim_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/wave4_neon_r1_misc.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/wave4_neon_r1_misc.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    const cpp_src =
        \\#include <vector>
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\// Finding 4a: Base with owned std::vector + Derived without user ctor -> Derived d; must initialize base!
        \\struct OwnedBase {
        \\    std::vector<int> items;
        \\};
        \\struct DerivedOwned : public OwnedBase {
        \\    int tag;
        \\};
        \\
        \\// Finding 4b: Base with user default ctor + Derived without user ctor -> Derived d; must run Base()!
        \\struct DefaultCtorBase {
        \\    int magic;
        \\    DefaultCtorBase() : magic(42) {}
        \\    using Val = int;
        \\    // Finding 9: desugared return type (`using Val = int; Val get() const;`) in forwarding method!
        \\    Val getMagic() const { return magic; }
        \\};
        \\struct DerivedDefault : public DefaultCtorBase {
        \\    int extra;
        \\};
        \\
        \\// Finding 5: chained DerivedToBase (`static_cast<Base*>(static_cast<Mid*>(&leaf))`),
        \\// `new Leaf(...)` non-optional ptr, and indexed many-pointer `Leaf* arr`!
        \\struct ChainBase {
        \\    int v;
        \\    explicit ChainBase(int x) : v(x) {}
        \\    int getV() const { return v; }
        \\};
        \\struct ChainMid : public ChainBase {
        \\    int m;
        \\    ChainMid(int x, int y) : ChainBase(x), m(y) {}
        \\};
        \\struct ChainLeaf : public ChainMid {
        \\    int l;
        \\    ChainLeaf(int x, int y, int z) : ChainMid(x, y), l(z) {}
        \\};
        \\static int read_chain_base(const ChainBase* b) {
        \\    return b ? b->getV() : -1;
        \\}
        \\static int sum_many_leaves(ChainLeaf* arr, int n) {
        \\    int s = read_chain_base(arr);
        \\    for (int i = 0; i < n; ++i) {
        \\        s += arr[i].getV();
        \\    }
        \\    return s;
        \\}
        \\
        \\// Finding 6: user-defined `Box& operator=(const Box&)` returning non-void!
        \\struct AssignBox {
        \\    int n;
        \\    AssignBox& operator=(const AssignBox& o) {
        \\        n = o.n + 1;
        \\        return *this;
        \\    }
        \\};
        \\
        \\// Finding 7: templated anonymous functor with 2+ instantiations and `const T&` params!
        \\static constexpr struct {
        \\    template <typename T>
        \\    T operator()(const T& a, const T& b) const {
        \\        return a > b ? a : b;
        \\    }
        \\} poly_max{};
        \\
        \\// Finding 8: anonymous struct array global + typedef clearing + namespace-scoped anon functor!
        \\typedef struct {
        \\    int k;
        \\} TypedefAnon;
        \\static constexpr struct {
        \\    int x;
        \\} pair_arr[2] = { { 11 }, { 22 } };
        \\namespace ns_fun {
        \\static constexpr struct {
        \\    int operator()(int x) const { return x * 3; }
        \\} triple{};
        \\}
        \\
        \\TEST(Zest66zNeonR1Misc, AllRemainingFindings) {
        \\    // Finding 4a & 4b & 9
        \\    DerivedOwned dov;
        \\    dov.items.push_back(9);
        \\    EXPECT_EQ(1u, dov.items.size());
        \\    EXPECT_EQ(9, dov.items[0]);
        \\    dov.items.clear();
        \\
        \\    DerivedDefault ddef;
        \\    EXPECT_EQ(42, ddef.getMagic());
        \\
        \\    // Finding 5: chained static_cast, direct `new`, and indexed many-pointer
        \\    ChainLeaf leaf(7, 8, 9);
        \\    const ChainBase* cb = static_cast<const ChainBase*>(static_cast<const ChainMid*>(&leaf));
        \\    EXPECT_EQ(7, read_chain_base(cb));
        \\    ChainLeaf* heap_leaf = new ChainLeaf(13, 14, 15);
        \\    EXPECT_EQ(13, read_chain_base(heap_leaf));
        \\    delete heap_leaf;
        \\    ChainLeaf leaves[2] = { ChainLeaf(3, 0, 0), ChainLeaf(5, 0, 0) };
        \\    EXPECT_EQ(11, sum_many_leaves(leaves, 2));
        \\
        \\    // Finding 6: non-void user-defined `operator=`
        \\    AssignBox a = { 1 };
        \\    AssignBox b = { 10 };
        \\    a = b;
        \\    EXPECT_EQ(11, a.n);
        \\
        \\    // Finding 7: templated functor with int AND double instantiations
        \\    EXPECT_EQ(9, poly_max(4, 9));
        \\    EXPECT_EQ(3.5, poly_max(1.25, 3.5));
        \\
        \\    // Finding 8: typedef anon + anon array + namespaced anon functor
        \\    TypedefAnon ta = { 5 };
        \\    EXPECT_EQ(5, ta.k);
        \\    EXPECT_EQ(11, pair_arr[0].x);
        \\    EXPECT_EQ(22, pair_arr[1].x);
        \\    EXPECT_EQ(18, ns_fun::triple(6));
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = cpp_src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer res.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try testing.expect(std.mem.find(u8, res.zig_source, "unnamed_at_") == null);
    try testing.expect(std.mem.find(u8, res.zig_source, "@\"operator") == null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });
    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("zest-66z Neon R1 (4-10) failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "zest-66z Neon R2 (1, 2, 3, 4): std::map operator= (copy/move/self/prvalue), move-ctor NRVO return, emplace/insert owned values, emitStringArgAsBytes uses_string_helpers" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/shim", .{work_dir});
    defer allocator.free(shim_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    // Part A: Findings 1, 2, 3 (map operator=, move-ctor return without clone, emplace/insert owned values)
    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/wave4_neon_r2_map.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/wave4_neon_r2_map.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    const cpp_src =
        \\#include <map>
        \\#include <unordered_map>
        \\#include <string>
        \\#include <utility>
        \\#include <vector>
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\struct MapBox {
        \\    std::map<int, int> m;
        \\};
        \\
        \\// Finding 2: returning local map must use O(1) move transfer, NOT zest_map.clone(&m)!
        \\static std::map<int, int> make_map(int v) {
        \\    std::map<int, int> m;
        \\    m[1] = v;
        \\    m[2] = v * 2;
        \\    return m;
        \\}
        \\
        \\TEST(Zest66zNeonR2, MapAssignMoveReturnAndOwnedInsert) {
        \\    // Finding 1: copy-assign, self-assign, move-assign (incl. struct field), prvalue-assign
        \\    std::map<std::string, int> a;
        \\    a["x"] = 10;
        \\    std::map<std::string, int> b;
        \\    b["old"] = 999;
        \\    b = a;
        \\    a["x"] = 20;
        \\    EXPECT_EQ(10, b["x"]);
        \\    EXPECT_FALSE(b.contains("old"));
        \\
        \\    // Self copy-assign must preserve contents cleanly
        \\    std::map<std::string, int>& b_ref = b;
        \\    b = b_ref;
        \\    EXPECT_EQ(10, b["x"]);
        \\
        \\    // Move-assign & struct-field std::move(h.m)
        \\    std::map<std::string, int> c;
        \\    c["stale"] = 1;
        \\    c = std::move(b);
        \\    EXPECT_EQ(10, c["x"]);
        \\    EXPECT_TRUE(b.empty());
        \\
        \\    MapBox box;
        \\    box.m[7] = 70;
        \\    std::map<int, int> moved_out;
        \\    moved_out = std::move(box.m);
        \\    EXPECT_EQ(70, moved_out[7]);
        \\    EXPECT_TRUE(box.m.empty());
        \\
        \\    // Finding 2 + prvalue-assign
        \\    moved_out = make_map(21);
        \\    EXPECT_EQ(21, moved_out[1]);
        \\    EXPECT_EQ(42, moved_out[2]);
        \\    EXPECT_FALSE(moved_out.contains(7));
        \\
        \\    // Finding 3: emplace & insert(make_pair) with lvalue & moved owned vectors (no double-free / aliasing!)
        \\    std::map<int, std::vector<int>> mv;
        \\    std::vector<int> v1;
        \\    v1.push_back(11);
        \\    mv.emplace(1, v1);
        \\    v1[0] = 999; // mutating source must NOT affect mv[1]
        \\    EXPECT_EQ(11, mv[1][0]);
        \\
        \\    std::vector<int> v2;
        \\    v2.push_back(22);
        \\    mv.insert(std::make_pair(2, v2));
        \\    v2[0] = 888;
        \\    EXPECT_EQ(22, mv[2][0]);
        \\
        \\    std::vector<int> v3;
        \\    v3.push_back(33);
        \\    mv.emplace(3, std::move(v3));
        \\    EXPECT_TRUE(v3.empty());
        \\    EXPECT_EQ(33, mv[3][0]);
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = cpp_src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer res.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    // Finding 2: make_map's `return m;` must NOT call `zest_map.clone(&m)`!
    const make_map_start = std.mem.find(u8, res.zig_source, "fn make_map(") orelse return error.TestUnexpectedResult;
    const make_map_end = std.mem.findPos(u8, res.zig_source, make_map_start, "test ") orelse res.zig_source.len;
    try testing.expect(std.mem.find(u8, res.zig_source[make_map_start..make_map_end], "zest_map.clone") == null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });
    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("zest-66z Neon R2 (1-3) failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }

    // Part B: Finding 4 — standalone TU where ONLY `emitStringArgAsBytes` references `zest_str`!
    const cstr_cpp_path = try std.fmt.allocPrint(allocator, "{s}/wave4_neon_r2_cstr_key.cpp", .{work_dir});
    defer allocator.free(cstr_cpp_path);
    const cstr_zig_path = try std.fmt.allocPrint(allocator, "{s}/wave4_neon_r2_cstr_key.zig", .{work_dir});
    defer allocator.free(cstr_zig_path);

    const cstr_src =
        \\#include <unordered_map>
        \\#include <string>
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\static void set_cstr_key(std::unordered_map<std::string, int>& sm, const char* k, int v) {
        \\    sm[k] = v;
        \\}
        \\
        \\TEST(Zest66zNeonR2CStrKey, EmitsZestStrHelper) {
        \\    std::unordered_map<std::string, int> sm;
        \\    const char* key = "solo_cstr";
        \\    set_cstr_key(sm, key, 123);
        \\    EXPECT_EQ(123, sm[key]);
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cstr_cpp_path, .data = cstr_src });
    const cstr_json = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cstr_cpp_path,
        .extra_args = &.{ "-I", shim_dir },
    });
    defer allocator.free(cstr_json);

    const cstr_res = try CppTranslator.translateJson(allocator, cstr_json, .{
        .source_file = cstr_cpp_path,
    }, .{ .io = io });
    defer cstr_res.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), cstr_res.parse_error_count);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cstr_zig_path, .data = cstr_res.zig_source });
    const cstr_run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", cstr_zig_path },
    });
    defer allocator.free(cstr_run.stdout);
    defer allocator.free(cstr_run.stderr);
    if (cstr_run.term != .exited or cstr_run.term.exited != 0) {
        std.debug.print("zest-66z Neon R2 (4) failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            cstr_res.zig_source,
            cstr_run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "zest-7gg: nested struct Self alias disambiguation (2-level, 3-level, same-name, out-of-line methods)" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/shim", .{work_dir});
    defer allocator.free(shim_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/nested_self.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/nested_self.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    const cpp_src =
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\class Outer {
        \\public:
        \\    class Inner {
        \\    public:
        \\        int val;
        \\        Inner(int v) : val(v) {}
        \\        int get() const { return val; }
        \\        int bump(int d);
        \\        static Inner make(int v) { return Inner(v); }
        \\    };
        \\    int x;
        \\    Outer(int v) : x(v) {}
        \\    int getX() const { return x; }
        \\};
        \\
        \\int Outer::Inner::bump(int d) {
        \\    val += d;
        \\    return val;
        \\}
        \\
        \\// 3-level nesting + repeated inner class name (`Node::Node`)
        \\class A {
        \\public:
        \\    class B {
        \\    public:
        \\        class C {
        \\        public:
        \\            int v;
        \\            C(int init_v) : v(init_v) {}
        \\            int read() const { return v; }
        \\            void add(int d) { v += d; }
        \\        };
        \\        class B_dup {
        \\        public:
        \\            int k;
        \\            int getK() const { return k; }
        \\        };
        \\        int b;
        \\        int getB() const { return b; }
        \\    };
        \\    int a;
        \\    int getA() const { return a; }
        \\};
        \\
        \\class Root {
        \\public:
        \\    class Node {
        \\    public:
        \\        class Wrap {
        \\        public:
        \\            class Node {
        \\            public:
        \\                int z;
        \\                Node(int v) : z(v) {}
        \\                int getZ() const { return z; }
        \\            };
        \\            int m;
        \\            int getM() const { return m; }
        \\        };
        \\        int w;
        \\        int getW() const { return w; }
        \\    };
        \\    int r;
        \\    int getR() const { return r; }
        \\};
        \\
        \\TEST(Zest7ggNestedSelf, MultiLevelNestedRecords) {
        \\    Outer o(10);
        \\    EXPECT_EQ(10, o.getX());
        \\    Outer::Inner in = Outer::Inner::make(25);
        \\    EXPECT_EQ(25, in.get());
        \\    EXPECT_EQ(30, in.bump(5));
        \\
        \\    A::B::C c(7);
        \\    c.add(35);
        \\    EXPECT_EQ(42, c.read());
        \\
        \\    Root::Node::Wrap::Node rr(99);
        \\    EXPECT_EQ(99, rr.getZ());
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = cpp_src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer res.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    // Top-level records MUST keep `const Self = @This();` for backwards compatibility.
    try testing.expect(std.mem.find(u8, res.zig_source, "const Self = @This();") != null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });
    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("zest-7gg nested Self test failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "zest-7gg: enclosing container declaration shadowing (struct methods/types/consts, outer structs, namespaces, out-of-line, range-for, forwarding, _arg)" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/shim", .{work_dir});
    defer allocator.free(shim_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/container_shadow.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/container_shadow.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    const cpp_src =
        \\#include <array>
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\// 1. LLSQ-style inline + out-of-line method param & local shadowing sibling methods
        \\class LLSQ {
        \\public:
        \\    double m() const { return 1.0; }
        \\    double c(double m) const;
        \\    double rms(double m, double c) const;
        \\    int sum_with_range(const std::array<int, 3>& arr) const {
        \\        int total = 0;
        \\        for (int m : arr) {
        \\            total += m;
        \\        }
        \\        return total;
        \\    }
        \\};
        \\
        \\double LLSQ::c(double m) const {
        \\    return m + 1.0;
        \\}
        \\
        \\double LLSQ::rms(double m, double c) const {
        \\    double m_copy = m;
        \\    double c_val = c;
        \\    return m_copy + c_val;
        \\}
        \\
        \\// 2. Unichar-style constructor + static method + local + nested class shadowing outer struct decls
        \\class Unichar {
        \\public:
        \\    static constexpr int kMaxLen = 4;
        \\    enum { kFlag = 7 };
        \\    int len_stored;
        \\    Unichar(const char* utf8_str, int len);
        \\    const char* utf8_str() const { return nullptr; }
        \\    static int utf8_step(const char* utf8_str) { return utf8_str ? 1 : 0; }
        \\    int helper() const {
        \\        int utf8_str = 5;
        \\        int kMaxLen = 2;
        \\        int kFlag = 3;
        \\        return utf8_str + kMaxLen + kFlag;
        \\    }
        \\    int x_arg() const { return 11; }
        \\    int mutate_x(int x) const {
        \\        x += 1;
        \\        return x + x_arg();
        \\    }
        \\    int nested_block_shadow(int v) const {
        \\        int acc = v;
        \\        {
        \\            int v = 10;
        \\            acc += v;
        \\        }
        \\        return acc;
        \\    }
        \\    class Iter {
        \\    public:
        \\        int pos;
        \\        Iter(int p) : pos(p) {}
        \\        // Shadows BOTH outer `Unichar::utf8_str`, `Unichar::kMaxLen`, AND `Iter::step`!
        \\        int step(int utf8_str, int kMaxLen) const {
        \\            int step = pos + utf8_str + kMaxLen;
        \\            return step;
        \\        }
        \\    };
        \\};
        \\
        \\Unichar::Unichar(const char* utf8_str, int len) {
        \\    if (len < 0) len = 0;
        \\    len_stored = (utf8_str ? 1 : 0) + len;
        \\}
        \\
        \\// 3. Reopened namespace declaration shadowing
        \\namespace ns_shadow {
        \\int ns_helper() { return 100; }
        \\class Widget {
        \\public:
        \\    int compute(int ns_helper, int ns_later) const;
        \\};
        \\} // namespace ns_shadow
        \\
        \\namespace ns_shadow {
        \\int ns_later() { return 200; }
        \\int Widget::compute(int ns_helper, int ns_later) const {
        \\    return ns_helper + ns_later;
        \\}
        \\} // namespace ns_shadow
        \\
        \\// 4. Concrete inheritance forwarding method whose Base param shadows Derived method
        \\class FwdBase {
        \\public:
        \\    int base_v;
        \\    FwdBase(int v) : base_v(v) {}
        \\    int add_to_base(int bonus) const { return base_v + bonus; }
        \\};
        \\
        \\class FwdDerived : public FwdBase {
        \\public:
        \\    FwdDerived(int v) : FwdBase(v) {}
        \\    int bonus() const { return 50; }
        \\};
        \\
        \\TEST(Zest7ggContainerShadow, AllShadowingCasesCompileAndRun) {
        \\    LLSQ llsq;
        \\    EXPECT_EQ(1.0, llsq.m());
        \\    EXPECT_EQ(4.0, llsq.c(3.0));
        \\    EXPECT_EQ(7.0, llsq.rms(2.5, 4.5));
        \\    std::array<int, 3> arr = {10, 20, 30};
        \\    EXPECT_EQ(60, llsq.sum_with_range(arr));
        \\
        \\    Unichar u("a", 3);
        \\    EXPECT_EQ(4, u.len_stored);
        \\    EXPECT_EQ(1, Unichar::utf8_step("x"));
        \\    EXPECT_EQ(0, Unichar::utf8_step(nullptr));
        \\    EXPECT_EQ(10, u.helper());
        \\    EXPECT_EQ(17, u.mutate_x(5));
        \\    EXPECT_EQ(13, u.nested_block_shadow(3));
        \\    Unichar::Iter it(2);
        \\    EXPECT_EQ(12, it.step(4, 6));
        \\
        \\    ns_shadow::Widget w;
        \\    EXPECT_EQ(30, w.compute(12, 18));
        \\
        \\    FwdDerived d(7);
        \\    EXPECT_EQ(50, d.bonus());
        \\    EXPECT_EQ(15, d.add_to_base(8));
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = cpp_src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer res.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });
    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("zest-7gg container shadow test failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "zest-7gg Neon R1 (1-6): field/Self collision, class template record_stack, shadowed ancestor statics, unnamed arg0, ns nested self-alias, lambda _arg outer local" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/shim", .{work_dir});
    defer allocator.free(shim_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/neon_r1.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/neon_r1.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    const cpp_src =
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\// Finding 1: nested struct field literally named `<Name>Self` must not collide with `const InnerSelf = @This();`
        \\class FieldCollideOuter {
        \\public:
        \\    class Inner {
        \\    public:
        \\        int InnerSelf;
        \\        Inner(int v) : InnerSelf(v) {}
        \\        int get() const { return InnerSelf; }
        \\    };
        \\    int dummy;
        \\};
        \\
        \\// Finding 2: class template referencing own `static constexpr` + reassigned param colliding with `comptime T_arg`
        \\template <typename T>
        \\class ShiftBox {
        \\public:
        \\    static constexpr int kBias = 10;
        \\    T val;
        \\    ShiftBox(T v) : val(v) {}
        \\    int shifted() const { return static_cast<int>(val) + kBias; }
        \\};
        \\
        \\template <typename T_arg>
        \\class TParamShadowBox {
        \\public:
        \\    T_arg marker;
        \\    int bump(int T) const {
        \\        T += 1;
        \\        return T;
        \\    }
        \\};
        \\
        \\// Finding 3: nested struct shadowing outer static member const & static method
        \\class AncestorOuter {
        \\public:
        \\    static constexpr int kVal = 10;
        \\    static int make() { return 7; }
        \\    class Inner {
        \\    public:
        \\        static constexpr int kVal = 20;
        \\        static int make() { return AncestorOuter::make() + 5; }
        \\        static int sum_both() { return AncestorOuter::kVal + kVal; }
        \\    };
        \\};
        \\
        \\// Finding 4: unnamed parameters synthesized as `arg0` colliding with struct method `arg0()` or named param `arg0`
        \\class UnnamedParamCls {
        \\public:
        \\    int arg0() const { return 100; }
        \\    int bar(int, int x) const { return x + arg0(); }
        \\    int baz(int, int arg0) const { return arg0 + 1; }
        \\};
        \\
        \\// Finding 5: namespaced nested structs with file-scope `using` alias shadowing outer name
        \\namespace ns_alias {
        \\class Outer {
        \\public:
        \\    int x;
        \\    Outer(int v) : x(v) {}
        \\    class Inner {
        \\    public:
        \\        int y;
        \\        Inner(int v) : y(v) {}
        \\        int read_outer(const Outer* o) const { return o->x + y; }
        \\        static Inner make(int v) { return Inner(v); }
        \\    };
        \\};
        \\
        \\class Node {
        \\public:
        \\    int id;
        \\    Node(int i) : id(i) {}
        \\    class Wrap {
        \\    public:
        \\        class Node {
        \\        public:
        \\            int inner_id;
        \\            Node(int i) : inner_id(i) {}
        \\            int sum_outer(const ns_alias::Node* outer_n) const { return outer_n->id + inner_id; }
        \\        };
        \\    };
        \\};
        \\} // namespace ns_alias
        \\
        \\using Outer = ns_alias::Outer;
        \\using Node = ns_alias::Node;
        \\
        \\// Finding 6: reassigned lambda parameter `_arg` must not shadow outer function's local `y_arg`
        \\static int lambda_reassigned_param_outer_local() {
        \\    int y_arg = 10;
        \\    auto lam = [](int y) {
        \\        y += 1;
        \\        return y;
        \\    };
        \\    return y_arg + lam(5);
        \\}
        \\
        \\TEST(Zest7ggNeonR1, AllSixFindings) {
        \\    // Finding 1
        \\    FieldCollideOuter::Inner fi(33);
        \\    EXPECT_EQ(33, fi.get());
        \\
        \\    // Finding 2 (verify template compiles cleanly & works when instantiated)
        \\    ShiftBox<int> sb(5);
        \\    EXPECT_EQ(15, sb.shifted());
        \\
        \\    // Finding 3 (MUST be 30 and 12, NOT 40 or infinite recursion!)
        \\    EXPECT_EQ(30, AncestorOuter::Inner::sum_both());
        \\    EXPECT_EQ(12, AncestorOuter::Inner::make());
        \\
        \\    // Finding 4
        \\    UnnamedParamCls up;
        \\    EXPECT_EQ(107, up.bar(999, 7));
        \\    EXPECT_EQ(42, up.baz(999, 41));
        \\
        \\    // Finding 5
        \\    ns_alias::Outer o(10);
        \\    ns_alias::Outer::Inner in = ns_alias::Outer::Inner::make(25);
        \\    EXPECT_EQ(35, in.read_outer(&o));
        \\    ns_alias::Node outer_n(100);
        \\    ns_alias::Node::Wrap::Node inner_n(23);
        \\    EXPECT_EQ(123, inner_n.sum_outer(&outer_n));
        \\
        \\    // Finding 6
        \\    EXPECT_EQ(16, lambda_reassigned_param_outer_local());
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = cpp_src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer res.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    // Finding 2: generic `ShiftBox` template body must NOT emit `ShiftBox.kBias`!
    try testing.expect(std.mem.find(u8, res.zig_source, "ShiftBox.kBias") == null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });
    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("zest-7gg Neon R1 test failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "zest-p9p wave1: CLI 2-arg Clang flags never misparsed as input files" {
    const allocator = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const argv = [_][]const u8{
        "translate-cpp",
        "src/foo.cpp",
        "-isystem",
        "/opt/gmock/include",
        "-iquote",
        "/opt/local/inc",
        "-idirafter",
        "/opt/after/inc",
        "-include",
        "pch.h",
        "-imacros",
        "defs.h",
        "-iframework",
        "/System/Frameworks",
        "-x",
        "c++",
        "-MT",
        "foo.o",
        "-MQ",
        "bar.o",
        "-MF",
        "foo.d",
        "-o",
        "out.zig",
    };

    var err_msg: []const u8 = "";
    const cfg = try main_cli.parseCliArgs(a, &argv, null, &err_msg);
    try testing.expectEqual(@as(usize, 1), cfg.input_paths.len);
    try testing.expectEqualStrings("src/foo.cpp", cfg.input_paths[0]);
    try testing.expectEqualStrings("out.zig", cfg.output_path.?);
    // All 2-arg flags must be forwarded intact in extra_args.
    try testing.expectEqual(@as(usize, 20), cfg.extra_args.len);
    try testing.expectEqualStrings("-isystem", cfg.extra_args[0]);
    try testing.expectEqualStrings("/opt/gmock/include", cfg.extra_args[1]);
    try testing.expectEqualStrings("-MF", cfg.extra_args[18]);
    try testing.expectEqualStrings("foo.d", cfg.extra_args[19]);
}

test "zest-p9p wave1: demand-driven external decl tree-shaking passes ast-check with zero bloat" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const ext_hdr_path = try std.fmt.allocPrint(allocator, "{s}/ext_api.h", .{work_dir});
    defer allocator.free(ext_hdr_path);
    const ext_hdr_src =
        \\#pragma once
        \\typedef unsigned char ext_uchar;
        \\typedef long ext_off_t;
        \\typedef void* ext_tdata_t;
        \\typedef ext_off_t ext_unused_typedef_bloat;
        \\enum ExtFlags {
        \\    EXT_FLAG_A = 1,
        \\    EXT_FLAG_B = 4,
        \\    EXT_FLAG_C,
        \\    EXT_UNUSED_BLOAT = 999
        \\};
        \\struct ExtOpaque { int secret; };
        \\struct ExtBase { int base_tag; };
        \\struct ExtUnusedRecordBloat { double huge[64]; };
        \\template <typename T, int N = 16>
        \\struct ExtBuf { T items[N]; };
        \\namespace extns {
        \\struct Matrix { int rows; int cols; };
        \\template <typename T>
        \\struct Point_ { T x; T y; };
        \\void* extAlloc(unsigned long n);
        \\struct UnusedNsBloat { int z; };
        \\} // namespace extns
        \\extern "C" int ext_c_api(ExtOpaque* obj, ext_tdata_t buf, ext_off_t sz);
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = ext_hdr_path, .data = ext_hdr_src });

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/consumer.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/consumer.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    const cpp_src =
        \\#include <vector>
        \\#include <set>
        \\#include <memory>
        \\#include "ext_api.h"
        \\using namespace std;
        \\
        \\class Derived : public ExtBase {
        \\public:
        \\    ext_uchar flags;
        \\    ExtBuf<double, 32> buf;
        \\    set<int> ids;
        \\};
        \\
        \\vector<extns::Matrix> make_mats(ExtOpaque* obj, ext_tdata_t p, ext_off_t n) {
        \\    vector<extns::Matrix> out;
        \\    if (ext_c_api(obj, p, n) == EXT_FLAG_C) {
        \\        void* mem = extns::extAlloc(16);
        \\        (void)mem;
        \\    }
        \\    return out;
        \\}
        \\
        \\extns::Point_<int> take_pt(std::unique_ptr<int, void (*)(void*)> up) {
        \\    (void)up;
        \\    extns::Point_<int> pt;
        \\    return pt;
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = cpp_src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", work_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
        .include_dirs = &.{work_dir},
    }, .{ .io = io });
    defer res.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    // Demand-driven: referenced external symbols emitted, unreferenced header bloat skipped!
    try testing.expect(std.mem.find(u8, res.zig_source, "ext_uchar") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "EXT_FLAG_C") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "= 5;") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "ExtUnusedRecordBloat") == null);
    try testing.expect(std.mem.find(u8, res.zig_source, "ext_unused_typedef_bloat") == null);
    try testing.expect(std.mem.find(u8, res.zig_source, "EXT_UNUSED_BLOAT") == null);
    try testing.expect(std.mem.find(u8, res.zig_source, "UnusedNsBloat") == null);
    // Unqualified `vector<...>` & `set<...>` lowered directly (no mangled `vector_*` or `set_*`).
    try testing.expect(std.mem.find(u8, res.zig_source, "vector_extns") == null);
    try testing.expect(std.mem.find(u8, res.zig_source, "set_int") == null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });
    const ast_run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "ast-check", zig_gen_path },
    });
    defer allocator.free(ast_run.stdout);
    defer allocator.free(ast_run.stderr);
    if (ast_run.term != .exited or ast_run.term.exited != 0) {
        std.debug.print("zest-p9p demand-driven ast-check failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            ast_run.stderr,
        });
        return error.ZigAstCheckFailed;
    }
}

test "zest-p9p wave1: surgical AST and Sema fixes (buckets 9-25)" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/shim", .{work_dir});
    defer allocator.free(shim_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    // Skipped external header for shadowing (`model`), overloaded decls, and custom string `==`
    const ext_hdr_path = try std.fmt.allocPrint(allocator, "{s}/ext_types.h", .{work_dir});
    defer allocator.free(ext_hdr_path);
    const ext_hdr_src =
        \\#pragma once
        \\struct model { int n; };
        \\struct CustomStr { const char* s; };
        \\bool operator==(const CustomStr& a, const char* b);
        \\int ext_overloaded(int a);
        \\int ext_overloaded(int a, int b);
        \\struct ExtStaticHelper {
        \\    static bool isValidSize(int w, int h);
        \\};
        \\namespace ext_cv {
        \\void* fastAlloc(unsigned long n);
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = ext_hdr_path, .data = ext_hdr_src });

    // Paired header `surgical.h` declaring extern const array + namespace alias + VTable interface
    const paired_hdr_path = try std.fmt.allocPrint(allocator, "{s}/surgical.h", .{work_dir});
    defer allocator.free(paired_hdr_path);
    const paired_hdr_src =
        \\#pragma once
        \\#include <stddef.h>
        \\extern const int kPairedTable[4];
        \\namespace ns_box {
        \\struct Box {
        \\    int v;
        \\    Box(int x) : v(x) {}
        \\};
        \\inline Box makeBox(int x) { return Box(x); }
        \\class Iface {
        \\public:
        \\    virtual ~Iface() = default;
        \\    virtual int getVal() const = 0;
        \\};
        \\class OuterWithNestedIface {
        \\public:
        \\    class NestedIface {
        \\    public:
        \\        virtual ~NestedIface() = default;
        \\        virtual void onNotify() = 0;
        \\    };
        \\    int x;
        \\};
        \\} // namespace ns_box
        \\using Box = ns_box::Box;
        \\using Iface = ns_box::Iface;
        \\template <int N, typename T>
        \\inline T alignUp(T size) {
        \\    return (size + (N - 1)) & ~(N - 1);
        \\}
        \\template <typename T, size_t N>
        \\constexpr size_t countOf(T const (&)[N]) {
        \\    return N;
        \\}
        \\template <typename T>
        \\bool operator==(const ns_box::Box& a, T b) { return a.v == static_cast<int>(b); }
        \\template <typename T>
        \\bool operator==(T a, const ns_box::Box& b) { return static_cast<int>(a) == b.v; }
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = paired_hdr_path, .data = paired_hdr_src });

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/surgical.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/surgical.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    const cpp_src =
        \\#include <stdarg.h>
        \\#include <stdint.h>
        \\#include <optional>
        \\#include <string>
        \\#include "ext_types.h"
        \\#include "surgical.h"
        \\
        \\// Read-only std::optional local must stay `const` (never `local variable is never mutated`)
        \\int unwrapOpt(std::optional<int> maybe) {
        \\    auto pos = maybe;
        \\    return pos.has_value() ? pos.value() : -1;
        \\}
        \\
        \\// External static CXXMethodDecl call must be demand-emitted
        \\bool checkSize(int w, int h) { return ExtStaticHelper::isValidSize(w, h); }
        \\
        \\// #9: paired-header extern const defined in .cpp + overloaded definitions from skipped header
        \\const int kPairedTable[4] = { 10, 20, 30, 40 };
        \\int ext_overloaded(int a) { return a + 1; }
        \\int ext_overloaded(int a, int b) { return a + b; }
        \\namespace ext_cv {
        \\void* fastAlloc(unsigned long n) { (void)n; return nullptr; }
        \\}
        \\void* callFastAlloc(unsigned long n) { return ext_cv::fastAlloc(n); }
        \\
        \\// #11 & #14: variadic with local `va_list args;` + `va_list` param
        \\void logFmt(const char* fmt, ...) {
        \\    (void)fmt;
        \\    va_list args;
        \\    (void)args;
        \\}
        \\void takeVaList(va_list ap) { (void)ap; }
        \\
        \\// #13 & #17: parameter & reassigned local shadowing external type `model`
        \\int useModel(const model* model) { return model != nullptr ? 1 : 0; }
        \\void clearModel(model* model) { model = nullptr; }
        \\
        \\// #15: custom string `==` with string literal
        \\bool isXml(const CustomStr& s) { return s == "XML"; }
        \\
        \\// #16: unary negative zero integer literal
        \\const int8_t kSkew[2] = { -0, -2 };
        \\
        \\// #18: delete[] on already-used local pointer (no pointless discard)
        \\int sumAndDelete(int n) {
        \\    int* buf = new int[n];
        \\    buf = buf + 0;
        \\    int x = buf[0];
        \\    delete[] buf;
        \\    return x;
        \\}
        \\
        \\// #19: function-local static returning address
        \\struct Counter { int count; };
        \\Counter* getGlobalCounter() {
        \\    static Counter g_counter = { 42 };
        \\    return &g_counter;
        \\}
        \\
        \\// #20: pointer-to-member call
        \\struct Caller {
        \\    int base;
        \\    int (Caller::*fn)(int) const;
        \\    int invoke(int x) const { return (this->*fn)(x); }
        \\};
        \\
        \\// #22: global const std::string & std::wstring initialized from literal
        \\const std::string kGlobalStr = "hello";
        \\const std::wstring kGlobalWStr = L"world";
        \\
        \\// #23: duplicate C++ enum tag alias
        \\enum class BlendMode {
        \\    kNormal = 0,
        \\    kLuminosity = 15,
        \\    kLast = kLuminosity,
        \\};
        \\
        \\// #24: 2D array dimension order (`int[6][4]` -> `[6][4]i32`)
        \\const int kGrid[6][4] = {
        \\    { 0, 1, 2, 3 }, { 4, 5, 6, 7 }, { 8, 9, 10, 11 },
        \\    { 12, 13, 14, 15 }, { 16, 17, 18, 19 }, { 20, 21, 22, 23 },
        \\};
        \\
        \\// #25: SIMD vector typedefs
        \\typedef double __m256d __attribute__((__vector_size__(32), __aligned__(32)));
        \\typedef float __m128 __attribute__((__vector_size__(16), __aligned__(16)));
        \\extern "C" __m256d simd_zero_pd();
        \\__m256d useSimd(__m128 a) {
        \\    (void)a;
        \\    __m256d z = simd_zero_pd();
        \\    return z;
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = cpp_src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", work_dir, "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
        .include_dirs = &.{work_dir},
    }, .{ .io = io });
    defer res.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    // Spot-check key syntactic invariants
    try testing.expect(std.mem.find(u8, res.zig_source, "_zest_varargs: anytype") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "comptime N:") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "builtin.VaList") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "mem.eql(u8,") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "-0") == null);
    try testing.expect(std.mem.find(u8, res.zig_source, "_static_g_counter") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "->*") == null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const k_last: @This() = .k_luminosity;") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "[6][4]i32") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const __m256d = @Vector(4, f64);") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const __m128 = @Vector(4, f32);") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "ext_cv.fastAlloc(") != null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });
    const ast_run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "ast-check", zig_gen_path },
    });
    defer allocator.free(ast_run.stdout);
    defer allocator.free(ast_run.stderr);
    if (ast_run.term != .exited or ast_run.term.exited != 0) {
        std.debug.print("zest-p9p surgical ast-check failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            ast_run.stderr,
        });
        return error.ZigAstCheckFailed;
    }

    // Also verify Deep Sema on the comptime global wstring, enum alias, 2D array, SIMD, static local, and alignUp!
    const sema_driver_path = try std.fmt.allocPrint(allocator, "{s}/sema_driver.zig", .{work_dir});
    defer allocator.free(sema_driver_path);
    const sema_driver =
        \\const m = @import("surgical.zig");
        \\comptime {
        \\    _ = m.kPairedTable;
        \\    _ = m.kGlobalStr;
        \\    _ = m.kGlobalWStr;
        \\    _ = m.BlendMode.k_last;
        \\    _ = m.kGrid;
        \\    _ = m.kSkew;
        \\    _ = m.useSimd;
        \\    _ = m.getGlobalCounter;
        \\    _ = m.Caller.invoke;
        \\    _ = m.alignUp(16, i32, 17);
        \\    _ = m.ns_box.makeBox;
        \\    _ = m.Iface.getVal;
        \\    _ = m.ext_overloaded;
        \\    _ = m.callFastAlloc;
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = sema_driver_path, .data = sema_driver });
    const sema_run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-obj", "-fno-emit-bin", "-lc", sema_driver_path },
    });
    defer allocator.free(sema_run.stdout);
    defer allocator.free(sema_run.stderr);
    if (sema_run.term != .exited or sema_run.term.exited != 0) {
        std.debug.print("zest-p9p surgical Deep Sema failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            sema_run.stderr,
        });
        return error.ZigSemaFailed;
    }
}

test "zest-p9p wave1 neon r1: all 12 adversarial defects" {
    const allocator = testing.allocator;
    const io = testing.io;

    // Defect #10b: multiarch GCC stdlib header path must be detected by isCppStdlibHeader
    try testing.expect(ClangAst.isCppStdlibHeader("/usr/include/x86_64-linux-gnu/c++/13/bits/c++config.h"));
    try testing.expect(ClangAst.isCppStdlibHeader("/usr/include/c++/13/vector"));
    try testing.expect(!ClangAst.isCppStdlibHeader("/usr/include/regex.h"));

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/shim", .{work_dir});
    defer allocator.free(shim_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    // Skipped external header exercising Defects #2, #3, #10a
    const ext_hdr_path = try std.fmt.allocPrint(allocator, "{s}/r1_ext.h", .{work_dir});
    defer allocator.free(ext_hdr_path);
    const ext_hdr_src =
        \\#pragma once
        \\#include <vector>
        \\struct OpaqueFileImpl { int fd; };
        \\typedef OpaqueFileImpl MyFile;
        \\extern "C" int ext_read_file(MyFile* f);
        \\struct ExtPath {
        \\    struct Point { float x; float y; };
        \\};
        \\struct TransitiveVal { int v; };
        \\typedef TransitiveVal TransitiveAlias;
        \\typedef std::vector<int> ExtIntVec;
        \\struct ExtWideStr { const wchar_t* s; };
        \\bool operator==(const ExtWideStr& a, const wchar_t* b);
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = ext_hdr_path, .data = ext_hdr_src });

    // Paired header exercising Defects #5, #9, #12
    const paired_hdr_path = try std.fmt.allocPrint(allocator, "{s}/r1_defects.h", .{work_dir});
    defer allocator.free(paired_hdr_path);
    const paired_hdr_src =
        \\#pragma once
        \\extern const int kOrderTable[2];
        \\namespace outer_ns {
        \\struct Shared { int v; };
        \\namespace inner_ns {
        \\inline Shared makeShared(int x) { return Shared{ x }; }
        \\} // namespace inner_ns
        \\} // namespace outer_ns
        \\using Shared = outer_ns::Shared;
        \\
        \\template <typename T, T Bias>
        \\inline T addBias(T x) { return x + Bias; }
        \\
        \\template <auto K>
        \\inline int getAutoConst() { return static_cast<int>(K); }
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = paired_hdr_path, .data = paired_hdr_src });

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/r1_defects.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/r1_defects.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    const cpp_src =
        \\#include <memory>
        \\#include <deque>
        \\#include <set>
        \\#include <stdint.h>
        \\#include "r1_ext.h"
        \\#include "r1_defects.h"
        \\#include "testing/gtest/include/gtest/gtest.h"
        \\
        \\// Defect #1: pointer-to-array + fn ptr returning unique_ptr with fn-ptr deleter
        \\int sumRows(const int (*mat)[4], int rows) {
        \\    int s = 0;
        \\    for (int i = 0; i < rows; ++i) s += mat[i][0];
        \\    return s;
        \\}
        \\using UniqueFn = std::unique_ptr<int, void (*)(void*)> (*)(int);
        \\void takeUniqueFn(UniqueFn f) { (void)f; }
        \\
        \\// Defect #2: pointer-first then transitive value upgrade + nested record type + typedef-to-opaque
        \\void takeTransPtr(TransitiveVal* p) { (void)p; }
        \\TransitiveAlias takeTransVal(TransitiveAlias v) { return v; }
        \\void takePathAndPoint(ExtPath* p, ExtPath::Point pt) { (void)p; (void)pt; }
        \\int callExtFile(MyFile* f) { return ext_read_file(f); }
        \\
        \\// Defect #3: typedef to std::vector from skipped header must trigger `const std = @import("std");`
        \\void takeExtVec(ExtIntVec* v) { (void)v; }
        \\
        \\// Defect #4: wide string == L"..." + C pointer null == "" must be false (not true!) + char* single ptr
        \\bool isWideXml(const ExtWideStr& w) { return w == L"XML"; }
        \\bool rawNullEqEmpty(const char* p) { return p == ""; }
        \\
        \\// Defect #5: enum alias auto-increment preservation + switch on alias enumerator
        \\enum class ColorMode {
        \\    kFirst = 0,
        \\    kAlias = kFirst,
        \\    kNext,
        \\};
        \\int matchColor(ColorMode m) {
        \\    switch (m) {
        \\        case ColorMode::kAlias: return 10;
        \\        case ColorMode::kNext: return 20;
        \\        default: return 0;
        \\    }
        \\}
        \\
        \\// Defect #6: uninitialized static zero-init + static with user ctor + static auto + sibling blocks
        \\struct NonTrivialInit {
        \\    int val;
        \\    NonTrivialInit() : val(77) {}
        \\};
        \\int bumpStaticZero() {
        \\    static int counter;
        \\    counter += 1;
        \\    return counter;
        \\}
        \\int getNonTrivialStatic() {
        \\    static NonTrivialInit inst;
        \\    return inst.val;
        \\}
        \\int siblingStaticBlocks(bool pick) {
        \\    if (pick) {
        \\        static int s = 11;
        \\        return s;
        \\    } else {
        \\        static int s = 22;
        \\        return s;
        \\    }
        \\}
        \\
        \\// Defect #7: SIMD vector pointer/array + long (isize) 8-byte lane + `sizeof(double) * 4`
        \\typedef long simd_i64x2 __attribute__((__vector_size__(16)));
        \\typedef double simd_f64x4 __attribute__((__vector_size__(sizeof(double) * 4)));
        \\typedef int simd_i32x4 __attribute__((__vector_size__(2 * 8)));
        \\void takeSimdPtr(const simd_f64x4* p, simd_i64x2 a, simd_i32x4 b) { (void)p; (void)a; (void)b; }
        \\
        \\// Defect #8: fn ptr taking data-member-ptr param (NOT a PMF!) + const noexcept PMF + typedef PMF
        \\struct PmfTarget {
        \\    int base;
        \\    int get(int x) const noexcept { return base + x; }
        \\};
        \\using PmfAlias = int (PmfTarget::*)(int) const noexcept;
        \\void registerMemberPtrCb(void (*cb)(int PmfTarget::*)) { (void)cb; }
        \\int invokeTypedefPmf(const PmfTarget* t, PmfAlias fn_ptr, int x) {
        \\    return (t->*fn_ptr)(x);
        \\}
        \\
        \\// Defect #9: definition followed by trailing `extern` redeclaration must NOT be dropped!
        \\const int kOrderTable[2] = { 100, 200 };
        \\extern const int kOrderTable[2];
        \\
        \\// Defect #11: std::unique_ptr<const int[]> + std::deque/std::set RAII deinit
        \\void useUniqueConstArr(std::unique_ptr<const int[]> p) { (void)p; }
        \\void useDequeAndSet() {
        \\    std::deque<int> dq;
        \\    std::set<int> st;
        \\}
        \\
        \\TEST(NeonR1Defects, RuntimeChecks) {
        \\    // Defect #1
        \\    const int grid[2][4] = { { 3, 0, 0, 0 }, { 7, 0, 0, 0 } };
        \\    EXPECT_EQ(10, sumRows(grid, 2));
        \\    // Defect #4: nullptr == "" MUST be false!
        \\    EXPECT_FALSE(rawNullEqEmpty(nullptr));
        \\    // Defect #5: kNext must equal 1 (NOT 2!), and switch on kAlias matches kFirst!
        \\    EXPECT_EQ(1, static_cast<int>(ColorMode::kNext));
        \\    EXPECT_EQ(10, matchColor(ColorMode::kFirst));
        \\    EXPECT_EQ(20, matchColor(ColorMode::kNext));
        \\    // Defect #6: uninitialized static starts at 0, user-ctor static runs ctor, sibling statics distinct
        \\    EXPECT_EQ(1, bumpStaticZero());
        \\    EXPECT_EQ(2, bumpStaticZero());
        \\    EXPECT_EQ(77, getNonTrivialStatic());
        \\    EXPECT_EQ(11, siblingStaticBlocks(true));
        \\    EXPECT_EQ(22, siblingStaticBlocks(false));
        \\    // Defect #9: definition preserved despite trailing extern redecl
        \\    EXPECT_EQ(300, kOrderTable[0] + kOrderTable[1]);
        \\    // Defect #12: nested namespace referencing outer_ns::Shared + template <typename T, T Bias>
        \\    outer_ns::Shared sh = outer_ns::inner_ns::makeShared(9);
        \\    EXPECT_EQ(9, sh.v);
        \\}
        \\
    ;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cpp_path, .data = cpp_src });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", work_dir, "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
        .include_dirs = &.{work_dir},
    }, .{ .io = io });
    defer res.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    // Defect #1: pointer-to-array must NOT become `fn () i32`
    try testing.expect(std.mem.find(u8, res.zig_source, "[4]i32") != null);
    // Defect #2: typedef-to-opaque must remain `?*MyFile` (NOT `[*c]MyFile`), and ExtPath merged once
    try testing.expect(std.mem.find(u8, res.zig_source, "[*c]MyFile") == null);
    // Defect #4: wide string == uses zest_wstr / i32
    try testing.expect(std.mem.find(u8, res.zig_source, "zest_wstr.asSlice") != null);
    // Defect #5: k_next explicitly gets `= 1` after skipped alias
    try testing.expect(std.mem.find(u8, res.zig_source, "k_next = 1") != null);
    // Defect #7: simd_i64x2 -> @Vector(2, isize), simd_f64x4 -> @Vector(4, f64), simd_i32x4 -> @Vector(4, i32)
    try testing.expect(std.mem.find(u8, res.zig_source, "@Vector(2, isize)") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "@Vector(4, f64)") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "@Vector(4, i32)") != null);
    // Defect #8: typedef'd PMF call unwraps `.?`
    try testing.expect(std.mem.find(u8, res.zig_source, "fn_ptr.?(t.?, x)") != null);
    // Defect #11: unique_ptr<const int[]> -> ?[*]const i32 and deque/set get RAII deinit
    try testing.expect(std.mem.find(u8, res.zig_source, "?[*]const i32") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "defer dq.deinit(") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "defer zest_map.deinit(&st)") != null);
    // Defect #12: `template <typename T, T Bias>` has `comptime Bias: T`, `template <auto K>` has `comptime K: anytype`,
    // and nested `inner_ns` qualifies `outer_ns.Shared` (NOT `outer_ns.inner_ns.Shared`)!
    try testing.expect(std.mem.find(u8, res.zig_source, "comptime Bias: T") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "comptime K: anytype") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "outer_ns.inner_ns.Shared") == null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });
    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("zest-p9p Neon R1 test failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }

    // Standalone Defect #3 verification: a TU with ZERO direct `std.` usage
    // whose ONLY `std.` comes from a demanded external typedef (`typedef std::vector<int> ExtIntVec;`)
    // MUST still emit `const std = @import("std");` and pass `zig ast-check`!
    const std_only_cpp = try std.fmt.allocPrint(allocator, "{s}/r1_std_from_ext.cpp", .{work_dir});
    defer allocator.free(std_only_cpp);
    const std_only_zig = try std.fmt.allocPrint(allocator, "{s}/r1_std_from_ext.zig", .{work_dir});
    defer allocator.free(std_only_zig);
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = std_only_cpp,
        .data =
        \\#include "r1_ext.h"
        \\void onlyExtVec(ExtIntVec* v) { (void)v; }
        \\
        ,
    });
    const std_json = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = std_only_cpp,
        .extra_args = &.{ "-I", work_dir },
    });
    defer allocator.free(std_json);
    const std_res = try CppTranslator.translateJson(allocator, std_json, .{
        .source_file = std_only_cpp,
        .include_dirs = &.{work_dir},
    }, .{ .io = io });
    defer std_res.deinit(allocator);
    try testing.expectEqual(@as(usize, 0), std_res.parse_error_count);
    try testing.expect(std.mem.find(u8, std_res.zig_source, "const std = @import(\"std\");") != null);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = std_only_zig, .data = std_res.zig_source });
    const std_ast = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "ast-check", std_only_zig },
    });
    defer allocator.free(std_ast.stdout);
    defer allocator.free(std_ast.stderr);
    if (std_ast.term != .exited or std_ast.term.exited != 0) {
        std.debug.print("Defect #3 standalone ast-check failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            std_res.zig_source,
            std_ast.stderr,
        });
        return error.ZigAstCheckFailed;
    }

    // Standalone Defect #10a verification: synthetic JSON enum with a BinaryOperator
    // initializer lacking `ConstantExpr.value` must NOT mis-extract the left operand (`1`)
    // nor fabricate `next_val` for a following enumerator.
    const synth_enum_json =
        \\{
        \\  "id": "0x1",
        \\  "kind": "TranslationUnitDecl",
        \\  "inner": [
        \\    {
        \\      "id": "0x10",
        \\      "kind": "EnumDecl",
        \\      "loc": { "file": "/proj/ext.h" },
        \\      "inner": [
        \\        {
        \\          "id": "0x11",
        \\          "kind": "EnumConstantDecl",
        \\          "name": "EXPR_CONST",
        \\          "inner": [
        \\            {
        \\              "id": "0x12",
        \\              "kind": "BinaryOperator",
        \\              "opcode": "+",
        \\              "inner": [
        \\                { "id": "0x13", "kind": "IntegerLiteral", "value": "1" },
        \\                { "id": "0x14", "kind": "IntegerLiteral", "value": "2" }
        \\              ]
        \\            }
        \\          ]
        \\        },
        \\        {
        \\          "id": "0x15",
        \\          "kind": "EnumConstantDecl",
        \\          "name": "AFTER_EXPR"
        \\        }
        \\      ]
        \\    }
        \\  ]
        \\}
    ;
    var parsed_synth = try ClangAst.extractUserDecls(allocator, synth_enum_json, .{
        .source_file = "/proj/main.cpp",
        .include_dirs = &.{"/proj"},
    });
    defer parsed_synth.deinit();
    for (parsed_synth.external_symbols) |sym| {
        if (std.mem.eql(u8, sym.name, "EXPR_CONST") or std.mem.eql(u8, sym.name, "AFTER_EXPR")) {
            try testing.expect(sym.enum_const_value == null);
        }
    }
}

test "zest-p9p wave1 neon r2: 4 surgical sema fixes" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);
    const ext_dir = try std.fmt.allocPrint(allocator, "{s}/r2_ext_inc", .{work_dir});
    defer allocator.free(ext_dir);
    try Io.Dir.cwd().createDirPath(io, ext_dir);
    const shim_dir = try std.fmt.allocPrint(allocator, "{s}/gtest_shim", .{work_dir});
    defer allocator.free(shim_dir);
    try ClangAst.writeGtestShimHeaders(io, shim_dir);

    const ext_hdr_path = try std.fmt.allocPrint(allocator, "{s}/r2_ext.h", .{ext_dir});
    defer allocator.free(ext_hdr_path);
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = ext_hdr_path,
        .data =
        \\#pragma once
        \\// Fix #3: self-referential typedef, anonymous struct typedef, and pointer typedef
        \\typedef struct SelfCtx SelfCtx;
        \\typedef struct { int x; } AnonCtx;
        \\struct OpaqueHandleImpl;
        \\typedef struct OpaqueHandleImpl* OpaqueHandle;
        \\extern "C" int useSelfCtx(SelfCtx* c);
        \\extern "C" int useAnonCtx(AnonCtx* c);
        \\extern "C" void closeHandle(OpaqueHandle* h);
        \\
        \\// Fix #4a: 2-hop typedef chain for .pointer_type -> .value_type upgrade
        \\struct TwoHopTarget {};
        \\typedef TwoHopTarget TwoHopMid;
        \\typedef TwoHopMid TwoHopLeaf;
        \\
        \\// Fix #4b: multi-level external paths inside an existing top-level user namespace
        \\namespace ext_cv {
        \\    struct Mat {
        \\        struct MSize { int dims; };
        \\    };
        \\    namespace detail {
        \\        struct Helper { int id; };
        \\    }
        \\}
        \\
        ,
    });

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/r2_fixes.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_gen_path = try std.fmt.allocPrint(allocator, "{s}/r2_fixes.zig", .{work_dir});
    defer allocator.free(zig_gen_path);

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = cpp_path,
        .data =
        \\#include <cstddef>
        \\#include "gtest/gtest.h"
        \\#include "r2_ext.h"
        \\
        \\// Fix #1: function-local static reference auto-deref
        \\int g_static_ref_target = 42;
        \\int readStaticRef() {
        \\    static const int& r = g_static_ref_target;
        \\    return r;
        \\}
        \\
        \\// Fix #2: direct nullptr == "" / NULL == "" pointer comparison
        \\bool directNullEqEmpty() {
        \\    return (nullptr == "") || ("" == nullptr) || (NULL == "");
        \\}
        \\bool directNullNeEmpty() {
        \\    return (nullptr != "") && ("" != nullptr);
        \\}
        \\
        \\// Fix #3: extern "C" prototypes on self-ref, anonymous-struct, and pointer typedefs
        \\int callExternalCtxs(SelfCtx* a, AnonCtx* b, OpaqueHandle* h) {
        \\    closeHandle(h);
        \\    return useSelfCtx(a) + useAnonCtx(b);
        \\}
        \\
        \\// Fix #4a: pointer demand on target+mid BEFORE by-value demand on leaf
        \\void takeTwoHopPtrs(TwoHopTarget* t, TwoHopMid* m) { (void)t; (void)m; }
        \\struct HoldsTwoHopLeaf {
        \\    TwoHopLeaf leaf;
        \\};
        \\
        \\// Fix #4b: user namespace `ext_cv` + multi-level external members `ext_cv::Mat::MSize` / `ext_cv::detail::Helper`
        \\namespace ext_cv {
        \\    void userMarker(int x) { (void)x; }
        \\}
        \\void touchExtCvNested(ext_cv::Mat* m, ext_cv::Mat::MSize* s, ext_cv::detail::Helper* h) {
        \\    (void)m;
        \\    (void)s;
        \\    (void)h;
        \\}
        \\
        \\TEST(NeonR2Fixes, RuntimeAndSemaChecks) {
        \\    // Fix #1
        \\    EXPECT_EQ(42, readStaticRef());
        \\    g_static_ref_target = 99;
        \\    EXPECT_EQ(99, readStaticRef());
        \\    // Fix #2
        \\    EXPECT_FALSE(directNullEqEmpty());
        \\    EXPECT_TRUE(directNullNeEmpty());
        \\    // Fix #4a: instantiate HoldsTwoHopLeaf by value to prove TwoHopTarget is sized!
        \\    HoldsTwoHopLeaf holder{};
        \\    (void)holder;
        \\    // Fix #4b: call touchExtCvNested with nulls to verify multi-level splice into `pub const ext_cv`!
        \\    ext_cv::userMarker(1);
        \\    touchExtCvNested(nullptr, nullptr, nullptr);
        \\    // Fix #3: call external C functions through opaque/pointer typedefs at runtime!
        \\    EXPECT_EQ(12, callExternalCtxs(nullptr, nullptr, nullptr));
        \\}
        \\
        ,
    });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", ext_dir, "-I", shim_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
        .include_dirs = &.{work_dir},
    }, .{ .io = io });
    defer res.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    // Fix #3: opaque self-ref & anon-struct typedefs must use `?*`, never `[*c]`
    try testing.expect(std.mem.find(u8, res.zig_source, "[*c]SelfCtx") == null);
    try testing.expect(std.mem.find(u8, res.zig_source, "[*c]AnonCtx") == null);
    // Fix #4a: TwoHopTarget upgraded to `extern struct {}` across 2-hop typedef chain
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const TwoHopTarget = extern struct {};") != null);
    // Fix #4b: multi-level `ext_cv.Mat.MSize` / `ext_cv.detail.Helper` spliced inside existing `pub const ext_cv = struct {`
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const ext_cv = extern struct") == null);
    try testing.expect(std.mem.find(u8, res.zig_source, "    pub const Mat = extern struct {") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "    pub const detail = extern struct {") != null);

    const c_stubs_path = try std.fmt.allocPrint(allocator, "{s}/r2_stubs.c", .{work_dir});
    defer allocator.free(c_stubs_path);
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = c_stubs_path,
        .data =
        \\void closeHandle(void** h) { (void)h; }
        \\int useSelfCtx(void* c) { return c ? 1 : 7; }
        \\int useAnonCtx(void* c) { return c ? 2 : 5; }
        \\
        ,
    });

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_gen_path, .data = res.zig_source });
    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", c_stubs_path, zig_gen_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("zest-p9p Neon R2 test failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "zest-p9p wave2 pillar B: ast-check fixes (ref const, arrow mut, va_list, out-of-line static, ambiguous ref, unused local/param, lvalue LHS, if-init, ctor-this, leading ::, member ptr, template param)" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);
    const ext_dir = try std.fmt.allocPrint(allocator, "{s}/w2b_ext", .{work_dir});
    defer allocator.free(ext_dir);
    try Io.Dir.cwd().createDirPath(io, ext_dir);

    // Skipped external header declaring types inside `ns_b`, a ref-returning container,
    // a free function colliding with a method name, and a forward-declared template.
    const ext_hdr = try std.fmt.allocPrint(allocator, "{s}/w2b_ext.h", .{ext_dir});
    defer allocator.free(ext_hdr);
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = ext_hdr,
        .data =
        \\#pragma once
        \\namespace ns_b {
        \\    struct ExtItem { int v; };
        \\    struct ExtVec {
        \\        int& operator[](int i);
        \\        int& key();
        \\        void push(int v);
        \\    };
        \\    struct BasePitch {
        \\        int pitch_;
        \\        BasePitch(int p) : pitch_(p) {}
        \\    };
        \\    template <typename T>
        \\    class ExtView {
        \\        const T* ptr_;
        \\    };
        \\}
        \\extern "C" int clashFn(int x);
        \\
        ,
    });

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/w2b.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_path = try std.fmt.allocPrint(allocator, "{s}/w2b.zig", .{work_dir});
    defer allocator.free(zig_path);

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = cpp_path,
        .data =
        \\#include <cstdarg>
        \\#include <initializer_list>
        \\#include "w2b_ext.h"
        \\
        \\namespace ns_b {
        \\    // Forward-declared class template in paired/main file must not block ExtView stub!
        \\    template <typename T> class ExtView;
        \\    using IntView = ExtView<int>;
        \\
        \\    // User type inside namespace (must NOT get duplicate root-level auto-extern!)
        \\    struct LocalParam {
        \\        int x;
        \\        void bump() { x += 1; }
        \\    };
        \\
        \\    // Out-of-line static member variable definition (must merge into class, no ambiguous ref!)
        \\    struct HasStatic {
        \\        static const int kTable[4];
        \\        static int pick(int i) { return kTable[i % 4]; }
        \\        // Method colliding with root `clashFn`:
        \\        int clashFn(int a) const { return ::clashFn(a); }
        \\        // Non-static method whose pointer-to-member is taken:
        \\        int load() const { return 7; }
        \\    };
        \\    const int HasStatic::kTable[4] = { 10, 20, 30, 40 };
        \\
        \\    // Pointer parameter with non-const arrow method call (must NOT make `p` a `var`!)
        \\    void touchParam(LocalParam* p) {
        \\        p->bump();
        \\    }
        \\
        \\    // Reference local mutated through pointee (must be `const r: *i32`, never `var r`)
        \\    void mutateRef(int* arr, int idx) {
        \\        int& elem = arr[idx];
        \\        elem = 99;
        \\    }
        \\
        \\    // Unused local constant & RAII-style unused binding + initializer_list
        \\    struct Guard {
        \\        int tag;
        \\        Guard(int t) : tag(t) {}
        \\    };
        \\    int sumInitList(std::initializer_list<int> xs) {
        \\        int total = 0;
        \\        for (int v : xs) total += v;
        \\        return total;
        \\    }
        \\    int unusedLocalsAndInitList(int a, int b) {
        \\        const int unused_c = 123;
        \\        Guard g(a);
        \\        return sumInitList({ a, b });
        \\    }
        \\
        \\    // Delegating constructor with param (must not trigger unused parameter!)
        \\    struct DelCtor {
        \\        int v;
        \\        DelCtor(int x) : v(x) {}
        \\        DelCtor(int x, int y) : DelCtor(x + y) {}
        \\    };
        \\
        \\    // Constructor initializer referencing `this` (`base.pitch_`)
        \\    struct DerivedPitch : public BasePitch {
        \\        int doubled_;
        \\        DerivedPitch(int p) : BasePitch(p), doubled_(pitch_ * 2) {}
        \\    };
        \\
        \\    // Lvalue ref-returning operator[] and method on LHS of assignment
        \\    void assignLvalueCalls(ExtVec* v) {
        \\        (*v)[0] = 5;
        \\        v->key() = 7;
        \\        (*v)[1] += 3;
        \\    }
        \\
        \\    // C++17 `if (VarDecl cond = expr)`
        \\    int ifInitCond(LocalParam* p) {
        \\        if (LocalParam* q = p) {
        \\            return q->x;
        \\        } else {
        \\            return -1;
        \\        }
        \\    }
        \\
        \\    // Leading `::` global-scope qualification + member pointer `&HasStatic::load`
        \\    struct UsesLeadingColons {
        \\        ::ns_b::LocalParam lp;
        \\        int (HasStatic::*pmf)() const;
        \\        UsesLeadingColons() : lp{1}, pmf(&HasStatic::load) {}
        \\    };
        \\
        \\    // va_list / va_start / va_copy / va_arg / va_end
        \\    int sumVa(int count, ...) {
        \\        va_list ap;
        \\        va_start(ap, count);
        \\        va_list ap2;
        \\        va_copy(ap2, ap);
        \\        int s = 0;
        \\        for (int i = 0; i < count; ++i) {
        \\            s += va_arg(ap2, int);
        \\        }
        \\        va_end(ap2);
        \\        va_end(ap);
        \\        return s;
        \\    }
        \\
        \\    // Class template parameter `_Tp` must NEVER leak into root auto-externs!
        \\    template <typename _Tp>
        \\    struct Box {
        \\        _Tp val;
        \\        Box(_Tp v) : val(v) {}
        \\    };
        \\}
        \\
        \\// `using namespace ns_b;` referencing a type declared inside `ns_b`
        \\using namespace ns_b;
        \\int useFromOutside(IntView* v, LocalParam* p) {
        \\    (void)v;
        \\    return p ? p->x : 0;
        \\}
        \\
        ,
    });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", ext_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
        .include_dirs = &.{work_dir},
    }, .{ .io = io });
    defer res.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    // Must not leak `_Tp` at root scope or emit leading `.ns_b.`
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const _Tp =") == null);
    try testing.expect(std.mem.find(u8, res.zig_source, ".ns_b.") == null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_path, .data = res.zig_source });
    const ast_run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "ast-check", zig_path },
    });
    defer allocator.free(ast_run.stdout);
    defer allocator.free(ast_run.stderr);
    if (ast_run.term != .exited or ast_run.term.exited != 0) {
        std.debug.print("wave2 pillar B ast-check failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            ast_run.stderr,
        });
        return error.ZigAstCheckFailed;
    }
}

test "zest-p9p wave2 pillar A: demand-driven external struct fields, methods, ctors, inherited members, templates, opaque->struct, std::mt19937" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);
    const ext_dir = try std.fmt.allocPrint(allocator, "{s}/w2a_ext", .{work_dir});
    defer allocator.free(ext_dir);
    try Io.Dir.cwd().createDirPath(io, ext_dir);

    const ext_hdr = try std.fmt.allocPrint(allocator, "{s}/w2a_ext.h", .{ext_dir});
    defer allocator.free(ext_hdr);
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = ext_hdr,
        .data =
        \\#pragma once
        \\#include <cstdint>
        \\#include <string>
        \\
        \\// C-style struct behind typedef (accessed via pointer -> must upgrade opaque -> extern struct with fields!)
        \\typedef struct _ExtImage {
        \\    int width;
        \\    int height;
        \\    unsigned char* imageData;
        \\    int widthStep;
        \\} ExtImage;
        \\
        \\// External C++ base + derived class with inherited fields & methods
        \\struct ExtBase {
        \\    int base_scale;
        \\    int getScale() const;
        \\    bool deserialize(int fd);
        \\};
        \\struct ExtDerived : public ExtBase {
        \\    int extra;
        \\    ExtDerived(int a, int b);
        \\    int compute(int x, int& out_val);
        \\};
        \\
        \\// External class template with fields, methods, and ctors
        \\template <typename T>
        \\struct ExtGrid {
        \\    T x;
        \\    T y;
        \\    ExtGrid(T a, T b);
        \\    int dim1() const;
        \\    T& operator()(int r, int c);
        \\};
        \\
        \\// External record with BOTH nested type AND constructor (`StrideMap::Index` + `StrideMap(...)`)
        \\struct ExtStride {
        \\    struct Index {
        \\        int pos;
        \\        Index(int p);
        \\    };
        \\    ExtStride(int n);
        \\    int size() const;
        \\};
        \\
        ,
    });

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/w2a.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_path = try std.fmt.allocPrint(allocator, "{s}/w2a.zig", .{work_dir});
    defer allocator.free(zig_path);

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = cpp_path,
        .data =
        \\#include <random>
        \\#include "w2a_ext.h"
        \\
        \\int inspectImage(ExtImage* img) {
        \\    return img->width * img->height + img->widthStep;
        \\}
        \\
        \\int useDerived(ExtDerived* d) {
        \\    ExtDerived local(3, 4);
        \\    int out_val;
        \\    int r = d->compute(local.base_scale, out_val);
        \\    if (d->deserialize(1)) {
        \\        return r + out_val + d->getScale() + d->extra;
        \\    }
        \\    return 0;
        \\}
        \\
        \\int useTemplate(const ExtGrid<int>& g) {
        \\    ExtGrid<int> g2(1, 2);
        \\    return g.dim1() + g.x + g2.y;
        \\}
        \\
        \\int useNestedAndCtor() {
        \\    ExtStride s(10);
        \\    ExtStride::Index idx(2);
        \\    return s.size() + idx.pos;
        \\}
        \\
        \\unsigned long nextRand(std::mt19937& rng) {
        \\    return rng();
        \\}
        \\
        ,
    });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", ext_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
        .include_dirs = &.{work_dir},
    }, .{ .io = io });
    defer res.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    // Write a tiny sema harness importing the generated module and forcing Deep Sema on all decls!
    const sema_path = try std.fmt.allocPrint(allocator, "{s}/w2a_sema.zig", .{work_dir});
    defer allocator.free(sema_path);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_path, .data = res.zig_source });
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = sema_path,
        .data =
        \\const M = @import("w2a.zig");
        \\comptime {
        \\    _ = &M.inspectImage;
        \\    _ = &M.useDerived;
        \\    _ = &M.useTemplate;
        \\    _ = &M.useNestedAndCtor;
        \\    _ = &M.nextRand;
        \\}
        \\export fn _zest_sema_anchor() void {}
        \\
        ,
    });

    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-obj", "-fno-emit-bin", "-lc", sema_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("wave2 pillar A Deep Sema failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigSemaFailed;
    }
}

test "zest-p9p wave2 pillar C: optional/non-optional ptr consistency, make_unique, enum casts, BaseToDerived, fn-ptr unwrap, InitListExpr zero-init" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/w2c.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_path = try std.fmt.allocPrint(allocator, "{s}/w2c.zig", .{work_dir});
    defer allocator.free(zig_path);
    const sema_path = try std.fmt.allocPrint(allocator, "{s}/w2c_sema.zig", .{work_dir});
    defer allocator.free(sema_path);

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = cpp_path,
        .data =
        \\#include <cstdlib>
        \\#include <cstdint>
        \\#include <memory>
        \\#include <set>
        \\
        \\// 1. Struct with BOTH nullable-indexed pointer field (`items`) AND non-nullable indexed field (`weights`)
        \\struct Item { int idx; double val; };
        \\struct Holder {
        \\    Item* items;
        \\    double* weights;
        \\    char err[32];
        \\    int count;
        \\};
        \\void initAndScan(Holder* h, int n) {
        \\    h->items = (Item*)malloc(sizeof(Item) * n);
        \\    h->weights = new double[n];
        \\    if (h->items != nullptr) {
        \\        for (int i = 0; i < n; ++i) {
        \\            h->items[i].idx = i;
        \\            h->weights[i] = 1.0;
        \\        }
        \\    }
        \\    // Pointer arithmetic with `->` on indexed pointer (`s->idx`, `s++`), `&single` assign, & ptr diff
        \\    Item single = { 1, 2.0 };
        \\    Item* s = h->items;
        \\    if (!s) s = &single;
        \\    while (s && s->idx >= 0) {
        \\        s->val += 1.0;
        \\        s++;
        \\        break;
        \\    }
        \\    ptrdiff_t diff = s - h->items;
        \\    h->count = (int)diff;
        \\}
        \\const char* getErr(Holder* h) {
        \\    return h->err;
        \\}
        \\
        \\// 2. std::make_unique with 0 args AND 2 args + early `return;` inside constructor
        \\struct Widget {
        \\    int a;
        \\    int b;
        \\    Widget() : a(0), b(0) { if (a == 0) return; b = 1; }
        \\    Widget(int x, int y) : a(x), b(y) {}
        \\};
        \\std::unique_ptr<Widget> makeZero() { return std::make_unique<Widget>(); }
        \\std::unique_ptr<Widget> makePair(int x, int y) { return std::make_unique<Widget>(x, y); }
        \\
        \\// 2b. std::set::insert / contains
        \\bool insertIntoSet(std::set<int>* s, int v) {
        \\    s->insert(v);
        \\    return s->contains(v);
        \\}
        \\
        \\// 3. Enum <-> Int casts (static_cast<Enum>(int) + array subscript by enum)
        \\enum class Mode : uint8_t { A = 0, B = 1, C = 2 };
        \\Mode fromInt(int v) {
        \\    if (v == static_cast<int>(Mode::A) || v == static_cast<int>(Mode::B)) {
        \\        return static_cast<Mode>(v);
        \\    }
        \\    return Mode::C;
        \\}
        \\enum Reason { R_OK = 0, R_ERR = 1 };
        \\static const char* kNames[2] = { "ok", "err" };
        \\const char* reasonName(Reason r) {
        \\    return kNames[r];
        \\}
        \\
        \\// 4. BaseToDerived static_cast
        \\struct BaseNode { int kind; };
        \\struct TextNode : public BaseNode { int len; };
        \\TextNode* toText(BaseNode* n) {
        \\    return n && n->kind == 1 ? static_cast<TextNode*>(n) : nullptr;
        \\}
        \\
        \\// 5. Optional function pointer callback
        \\int invokeCb(int (*cb)(int), int x) {
        \\    return cb ? cb(x) : -1;
        \\}
        \\
        \\// 6. Struct zero-init (`struct S s = {};`) and positional init in anonymous namespace
        \\namespace {
        \\struct Entry { bool flag; int val; };
        \\const Entry kEntries[2] = { { false, 1 }, { true, 2 } };
        \\}
        \\int zeroInitAndRead() {
        \\    Item it = {};
        \\    return it.idx + kEntries[1].val;
        \\}
        \\
        ,
    });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer res.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_path, .data = res.zig_source });
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = sema_path,
        .data =
        \\const M = @import("w2c.zig");
        \\comptime {
        \\    _ = &M.initAndScan;
        \\    _ = &M.getErr;
        \\    _ = &M.makeZero;
        \\    _ = &M.makePair;
        \\    _ = &M.insertIntoSet;
        \\    _ = &M.fromInt;
        \\    _ = &M.reasonName;
        \\    _ = &M.toText;
        \\    _ = &M.invokeCb;
        \\    _ = &M.zeroInitAndRead;
        \\}
        \\export fn _zest_sema_anchor() void {}
        \\
        ,
    });

    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-obj", "-fno-emit-bin", "-lc", sema_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("wave2 pillar C Deep Sema failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigSemaFailed;
    }
}

test "zest-p9p wave2 polish: ext template forward-decl methods, set range-for, to_string, unique_ptr<void>, ptr+=int, InitList null, ext ops, distinct enum consts, wstring data, ns owner disambig" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const ext_h = try std.fmt.allocPrint(allocator, "{s}/ext_p2.h", .{work_dir});
    defer allocator.free(ext_h);
    const pair_h = try std.fmt.allocPrint(allocator, "{s}/w2p.h", .{work_dir});
    defer allocator.free(pair_h);
    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/w2p.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_path = try std.fmt.allocPrint(allocator, "{s}/w2p.zig", .{work_dir});
    defer allocator.free(zig_path);
    const sema_path = try std.fmt.allocPrint(allocator, "{s}/sema_w2p.zig", .{work_dir});
    defer allocator.free(sema_path);

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = ext_h,
        .data =
        \\#pragma once
        \\#include <cstdint>
        \\namespace extns {
        \\template <typename T>
        \\class ExtMatrix {
        \\public:
        \\    int dim1() const;
        \\    int dim2() const;
        \\};
        \\struct ExtCoord {
        \\    int x;
        \\    int y;
        \\    ExtCoord(int a, int b);
        \\};
        \\int operator*(const ExtCoord& a, const ExtCoord& b);
        \\struct ExtStream {
        \\    bool fail() const;
        \\};
        \\ExtStream& operator>>(ExtStream& s, char& ch);
        \\enum ExtKind { EXT_A, EXT_B, EXT_C };
        \\struct ExtView {
        \\    using CharType = char;
        \\    const CharType* raw_c_str() const;
        \\};
        \\int extComptimeHelper();
        \\namespace detail {
        \\struct CheckCtx { int line; };
        \\void reportCheck(const CheckCtx& c);
        \\} // namespace detail
        \\} // namespace extns
        \\
        ,
    });

    // Paired header forward-declares `ExtMatrix` (must NOT block external template
    // member synthesis!) and declares `UserParam` inside `namespace extns`.
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = pair_h,
        .data =
        \\#pragma once
        \\namespace extns {
        \\template <typename T>
        \\class ExtMatrix;
        \\struct UserParam { int v; };
        \\} // namespace extns
        \\
        ,
    });

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = cpp_path,
        .data =
        \\#include "w2p.h"
        \\#include "ext_p2.h"
        \\#include <memory>
        \\#include <set>
        \\#include <string>
        \\#include <vector>
        \\
        \\namespace extns {
        \\int readMatrix(const ExtMatrix<int8_t>& m) {
        \\    return m.dim1() + m.dim2();
        \\}
        \\int dotCoords(const ExtCoord& b) {
        \\    return (ExtCoord(1, 2) * b);
        \\}
        \\bool parseChar(ExtStream& s) {
        \\    char c1;
        \\    s >> c1;
        \\    return !s.fail() && c1 == ',';
        \\}
        \\int switchExtEnum(int k) {
        \\    switch (k) {
        \\        case EXT_A: return 1;
        \\        case EXT_B: return 2;
        \\        case EXT_C: return 3;
        \\        default: return 0;
        \\    }
        \\}
        \\void useDetailAndParam(UserParam* p) {
        \\    static detail::CheckCtx ctx = { 42 };
        \\    detail::reportCheck(ctx);
        \\    p->v = 7;
        \\}
        \\const int kGlobalInit = extComptimeHelper();
        \\} // namespace extns
        \\
        \\// Forward-declared function template (must be skipped) + uninstantiated template.
        \\template <typename T> double forwardOnlyTemplate();
        \\
        \\// std::set range-for + std::to_string + std::unique_ptr<void, Del>
        \\struct VoidDeleter { void operator()(void* p) const { (void)p; } };
        \\using ScopedVoid = std::unique_ptr<void, VoidDeleter>;
        \\void* makeVoidHandle();
        \\int countAndFormat(const std::set<int>& s, int x) {
        \\    int sum = 0;
        \\    for (int v : s) {
        \\        sum += v;
        \\    }
        \\    std::string label = "N=" + std::to_string(x);
        \\    ScopedVoid h(makeVoidHandle());
        \\    return sum + static_cast<int>(label.size()) + (h ? 1 : 0);
        \\}
        \\
        \\// Pointer += signed int + indexed-to-single ptr assignment
        \\struct Holder { int* single_p; };
        \\void advanceAndStore(int* p, int step, Holder* h) {
        \\    int* arr = new int[4];
        \\    arr[0] = 1;
        \\    h->single_p = arr;
        \\    p += step;
        \\    *p = 9;
        \\    delete[] arr;
        \\}
        \\
        \\// InitListExpr with nullptr on indexed pointer field
        \\struct Row { int x; };
        \\struct Table { bool flag; const Row* rows; int count; };
        \\const Row kRow1[1] = { { 5 } };
        \\const Table kTables[2] = { { false, nullptr, 0 }, { true, kRow1, 1 } };
        \\int readTableRow() {
        \\    return kTables[1].rows ? kTables[1].rows[0].x : 0;
        \\}
        \\
        \\// const std::wstring::data() -> const wchar_t* parameter + CharType typedef
        \\int consumeWide(const wchar_t* ws);
        \\int consumeNarrow(const char* cs);
        \\int callStringApis(const std::wstring& ws, const extns::ExtView& v) {
        \\    return consumeWide(ws.data()) + consumeNarrow(v.raw_c_str());
        \\}
        \\
        \\// By-value vector param moved into member (must NOT trigger unmutated var shadow)
        \\struct BufOwner {
        \\    std::vector<uint8_t> data_;
        \\    void takeData(std::vector<uint8_t> data) {
        \\        data_ = std::move(data);
        \\    }
        \\};
        \\
        ,
    });

    const json_bytes = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", work_dir },
    });
    defer allocator.free(json_bytes);

    const res = try CppTranslator.translateJson(allocator, json_bytes, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer res.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try testing.expect(std.mem.find(u8, res.zig_source, "zest_str.toString(") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "keyIterator()") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "?*void") == null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_path, .data = res.zig_source });
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = sema_path,
        .data =
        \\const M = @import("w2p.zig");
        \\comptime {
        \\    _ = &M.extns.readMatrix;
        \\    _ = &M.extns.dotCoords;
        \\    _ = &M.extns.parseChar;
        \\    _ = &M.extns.switchExtEnum;
        \\    _ = &M.extns.useDetailAndParam;
        \\    _ = &M.extns.kGlobalInit;
        \\    _ = &M.countAndFormat;
        \\    _ = &M.advanceAndStore;
        \\    _ = &M.readTableRow;
        \\    _ = &M.callStringApis;
        \\    _ = &M.BufOwner.takeData;
        \\}
        \\export fn _zest_sema_anchor() void {}
        \\
        ,
    });

    const run = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-obj", "-fno-emit-bin", "-lc", sema_path },
    });
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    if (run.term != .exited or run.term.exited != 0) {
        std.debug.print("wave2 polish Deep Sema failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run.stderr,
        });
        return error.ZigSemaFailed;
    }
}

test "zest-p9p wave2 neon R1 (1-12): signed ptr stride, zero/opaque ptr diff, mt19937 mut+neg seed, opt malloc bitcast, ext enum, make_unique, noreturn, multi BaseToDerived, nested set, scoped ext fields+overloads, ext op>> mut, const noexcept" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const ext_h = try std.fmt.allocPrint(allocator, "{s}/ext_r1.h", .{work_dir});
    defer allocator.free(ext_h);
    const cpp_sema_path = try std.fmt.allocPrint(allocator, "{s}/w2_r1_sema.cpp", .{work_dir});
    defer allocator.free(cpp_sema_path);
    const zig_sema_path = try std.fmt.allocPrint(allocator, "{s}/w2_r1_sema.zig", .{work_dir});
    defer allocator.free(zig_sema_path);
    const harness_sema_path = try std.fmt.allocPrint(allocator, "{s}/sema_w2_r1.zig", .{work_dir});
    defer allocator.free(harness_sema_path);

    const cpp_run_path = try std.fmt.allocPrint(allocator, "{s}/w2_r1_run.cpp", .{work_dir});
    defer allocator.free(cpp_run_path);
    const zig_run_path = try std.fmt.allocPrint(allocator, "{s}/w2_r1_run.zig", .{work_dir});
    defer allocator.free(zig_run_path);
    const zig_test_path = try std.fmt.allocPrint(allocator, "{s}/w2_r1_run_test.zig", .{work_dir});
    defer allocator.free(zig_test_path);

    // Skipped external header exercising Defects #2, #5, #10, #11, #12
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = ext_h,
        .data =
        \\#pragma once
        \\#include <optional>
        \\struct ExtOpaque { int hidden; };
        \\struct ExtEmpty {};
        \\enum ExtColor { COLOR_RED = 1, COLOR_BLUE = 2 };
        \\typedef enum { TAG_A = 10, TAG_B = 20 } ExtTag;
        \\bool operator==(ExtColor a, ExtColor b);
        \\struct ExtA { int* data; };
        \\struct ExtB { int* data; };
        \\struct ExtOptHolder { std::optional<int> opt_arr[2]; };
        \\struct ExtOver {
        \\    ExtOver(int a);
        \\    ExtOver(int a, int b);
        \\    int set(int a);
        \\    int set(int a, int b);
        \\    int getConstNoexcept() const noexcept;
        \\    int getConstRefQual() const &;
        \\    struct Child { int v; };
        \\    Child makeChild() const;
        \\};
        \\struct ExtIn {
        \\    ExtIn& operator>>(int& out);
        \\};
        \\template <typename T0, typename T1, typename T2, typename T3, typename T4,
        \\          typename T5, typename T6, typename T7, typename T8, typename T9, typename T10>
        \\struct ExtWide11 {
        \\    T10 last;
        \\};
        \\
        ,
    });

    // Part A: Deep Sema TU covering external header defects (#2, #5, #7, #10, #11, #12)
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = cpp_sema_path,
        .data =
        \\#include "ext_r1.h"
        \\#include <cstddef>
        \\#include <stdexcept>
        \\
        \\// Defect 2: pointer subtraction on void*, opaque*, and zero-sized struct*
        \\ptrdiff_t diffEmpty(const ExtEmpty* a, const ExtEmpty* b) { return a - b; }
        \\ptrdiff_t diffOpaque(const ExtOpaque* a, const ExtOpaque* b) { return a - b; }
        \\ptrdiff_t diffVoid(const char* a, const char* b) { return a - b; }
        \\
        \\// Defect 5: external enum / typedef enum must NOT resolve as external structs
        \\bool cmpExtEnums(ExtColor c, ExtTag t) {
        \\    return (c == COLOR_RED) && (t == TAG_A);
        \\}
        \\
        \\// Defect 7: non-void fn ending in ExprWithCleanups(throw) or __builtin_trap()
        \\int alwaysThrows(int x) {
        \\    if (x > 0) return x;
        \\    throw std::runtime_error("boom");
        \\}
        \\int alwaysTraps() {
        \\    __builtin_trap();
        \\}
        \\
        \\// Defect 10a: ExtA::data indexed must NOT pollute ExtB::data
        \\int readScopedFields(ExtA* a, ExtB* b, int* single_p) {
        \\    b->data = single_p;
        \\    return a->data[2] + *(b->data);
        \\}
        \\
        \\// Defect 10b: array of non-pointer optional in external struct -> plain struct (not extern struct)
        \\bool hasOptElem(const ExtOptHolder& h) {
        \\    return h.opt_arr[0].has_value();
        \\}
        \\
        \\// Defect 10c: overloaded external ctors & methods with differing arities
        \\int useExtOverloads() {
        \\    ExtOver o1(1);
        \\    ExtOver o2(2, 3);
        \\    return o1.set(4) + o2.set(5, 6) + o1.getConstNoexcept() + o1.getConstRefQual();
        \\}
        \\
        \\// Defect 10d: 11-param template (`_P1` must not false-match `_P10`)
        \\int readWide11(const ExtWide11<int,int,int,int,int,int,int,int,int,int,int>& w) {
        \\    return w.last;
        \\}
        \\
        \\// Defect 11: external operator>> must mark RHS mutated (var x)
        \\int readStream(ExtIn& in) {
        \\    int x = 0;
        \\    in >> x;
        \\    return x;
        \\}
        \\
        ,
    });

    const sema_json = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_sema_path,
        .extra_args = &.{ "-I", work_dir },
    });
    defer allocator.free(sema_json);

    // Defect 12 direct unit check: `ClangAst.extractUserDecls` must detect
    // `is_const == true` on `const noexcept` and `const &` methods!
    {
        var parsed = try ClangAst.extractUserDecls(allocator, sema_json, .{ .source_file = cpp_sema_path });
        defer parsed.deinit();
        var saw_noexcept_const = false;
        var saw_refqual_const = false;
        for (parsed.external_symbols) |sym| {
            if (std.mem.eql(u8, sym.name, "ExtOver")) {
                for (sym.methods) |m| {
                    if (std.mem.eql(u8, m.name, "getConstNoexcept") and m.is_const) saw_noexcept_const = true;
                    if (std.mem.eql(u8, m.name, "getConstRefQual") and m.is_const) saw_refqual_const = true;
                }
            }
        }
        try testing.expect(saw_noexcept_const);
        try testing.expect(saw_refqual_const);
    }

    const res_sema = try CppTranslator.translateJson(allocator, sema_json, .{
        .source_file = cpp_sema_path,
    }, .{ .io = io });
    defer res_sema.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), res_sema.parse_error_count);
    try testing.expect(std.mem.find(u8, res_sema.zig_source, ".eql(") == null);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_sema_path, .data = res_sema.zig_source });
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = harness_sema_path,
        .data =
        \\const M = @import("w2_r1_sema.zig");
        \\comptime {
        \\    _ = &M.diffEmpty;
        \\    _ = &M.diffOpaque;
        \\    _ = &M.diffVoid;
        \\    _ = &M.cmpExtEnums;
        \\    _ = &M.alwaysThrows;
        \\    _ = &M.alwaysTraps;
        \\    _ = &M.readScopedFields;
        \\    _ = &M.hasOptElem;
        \\    _ = &M.useExtOverloads;
        \\    _ = &M.readWide11;
        \\    _ = &M.readStream;
        \\}
        \\export fn _zest_sema_anchor() void {}
        \\
        ,
    });
    const run_sema = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-obj", "-fno-emit-bin", "-lc", harness_sema_path },
    });
    defer allocator.free(run_sema.stdout);
    defer allocator.free(run_sema.stderr);
    if (run_sema.term != .exited or run_sema.term.exited != 0) {
        std.debug.print("wave2 neon R1 sema failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res_sema.zig_source,
            run_sema.stderr,
        });
        return error.ZigSemaFailed;
    }

    // Part B: Runtime-executed TU covering Defects #1, #3, #4, #6, #8, #9
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = cpp_run_path,
        .data =
        \\#include <cstdlib>
        \\#include <memory>
        \\#include <random>
        \\#include <set>
        \\
        \\// Defect 1: negative signed pointer += / -=, single-eval optional LHS, optional p + neg
        \\static int g_slot_calls = 0;
        \\static const char* g_opt_cursor = nullptr;
        \\const char*& nextSlot() {
        \\    g_slot_calls += 1;
        \\    return g_opt_cursor;
        \\}
        \\int testSignedPtrStride() {
        \\    int arr[5] = { 10, 20, 30, 40, 50 };
        \\    int* p = &arr[4];
        \\    int neg = -2;
        \\    p += neg;
        \\    int v1 = *p; // 30
        \\    int neg_back = -1;
        \\    p -= neg_back; // +1 -> arr[3] == 40
        \\    int v2 = *p;
        \\    g_slot_calls = 0;
        \\    const char* str = "abcde";
        \\    g_opt_cursor = str + 3;
        \\    nextSlot() += neg; // 'b' (98), must evaluate nextSlot() ONCE!
        \\    const char* back = g_opt_cursor + (-1); // 'a' (97)
        \\    if (g_slot_calls != 1) return -1;
        \\    return v1 + v2 + static_cast<int>(*g_opt_cursor) + static_cast<int>(*back);
        \\}
        \\
        \\// Defect 3: local std::mt19937 mutated by rng() + negative signed seed
        \\unsigned long testMt19937NegativeSeed() {
        \\    std::mt19937 rng(-42);
        \\    unsigned long a = rng();
        \\    rng.seed(-7);
        \\    unsigned long b = rng();
        \\    return a ^ b;
        \\}
        \\
        \\// Defect 4: BitCast from optional malloc() to non-optional indexed [*]int
        \\int testMallocIndexedBitCast() {
        \\    int* buf = (int*)malloc(4 * sizeof(int));
        \\    buf[0] = 11;
        \\    buf[3] = 33;
        \\    int sum = buf[0] + buf[3];
        \\    free(buf);
        \\    return sum;
        \\}
        \\
        \\// Defect 6: nested make_unique, primitive make_unique<int>, ctor-less aggregate, zero-init make_unique<int[]>(4)
        \\struct InnerBox {
        \\    int v;
        \\    InnerBox(int x) : v(x) {}
        \\};
        \\struct OuterBox {
        \\    std::unique_ptr<InnerBox> inner;
        \\    OuterBox(std::unique_ptr<InnerBox> p) : inner(std::move(p)) {}
        \\};
        \\struct PlainPair { int a; int b; };
        \\int testMakeUnique() {
        \\    auto u_int = std::make_unique<int>(7);
        \\    auto u_pair = std::make_unique<PlainPair>(3, 4);
        \\    auto u_outer = std::make_unique<OuterBox>(std::make_unique<InnerBox>(20));
        \\    auto u_arr = std::make_unique<int[]>(4);
        \\    int arr_sum = u_arr[0] + u_arr[1] + u_arr[2] + u_arr[3];
        \\    int res = *u_int + u_pair->a + u_pair->b + u_outer->inner->v + arr_sum;
        \\    return res;
        \\}
        \\
        \\// Defect 8: multi-level BaseToDerived, multiple-inheritance BaseToDerived, indexed Base*, VTable BaseToDerived
        \\struct BaseA { int a; };
        \\struct BaseB { int b; };
        \\struct Mid : public BaseA { int m; };
        \\struct Leaf : public Mid { int l; };
        \\struct Multi : public BaseA, public BaseB { int extra; };
        \\struct IShape {
        \\    virtual int area() const = 0;
        \\};
        \\struct Circle : public IShape {
        \\    int r;
        \\    int area() const override { return r * r; }
        \\};
        \\int testBaseToDerived() {
        \\    Leaf lf;
        \\    lf.a = 1; lf.m = 2; lf.l = 3;
        \\    BaseA* bp = &lf;
        \\    Leaf* back = static_cast<Leaf*>(bp);
        \\
        \\    Multi mu;
        \\    mu.a = 10; mu.b = 20; mu.extra = 30;
        \\    BaseB* bbp = &mu;
        \\    Multi* mback = static_cast<Multi*>(bbp);
        \\
        \\    BaseA arr[2];
        \\    arr[0].a = 5; arr[1].a = 6;
        \\    BaseA* ip = arr;
        \\    int idx_val = ip[1].a;
        \\
        \\    Circle c;
        \\    c.r = 4;
        \\    IShape* sp = &c;
        \\    Circle* cback = static_cast<Circle*>(sp);
        \\
        \\    return back->l + mback->extra + idx_val + cback->area();
        \\}
        \\
        \\// Defect 9: nested range-for over std::set
        \\int testNestedSetRangeFor() {
        \\    std::set<int> s1;
        \\    s1.insert(1); s1.insert(2);
        \\    std::set<int> s2;
        \\    s2.insert(10); s2.insert(20);
        \\    int total = 0;
        \\    for (int a : s1) {
        \\        for (int b : s2) {
        \\            total += a * b;
        \\        }
        \\    }
        \\    return total; // (1+2)*(10+20) = 90
        \\}
        \\
        ,
    });

    const run_json = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_run_path,
    });
    defer allocator.free(run_json);

    const res_run = try CppTranslator.translateJson(allocator, run_json, .{
        .source_file = cpp_run_path,
    }, .{ .io = io });
    defer res_run.deinit(allocator);

    if (res_run.parse_error_count != 0) {
        std.debug.print("wave3 batch2 parse errors ({d}):\n{s}\n", .{ res_run.parse_error_count, res_run.zig_source });
    }
    try testing.expectEqual(@as(usize, 0), res_run.parse_error_count);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_run_path, .data = res_run.zig_source });
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = zig_test_path,
        .data =
        \\const std = @import("std");
        \\const M = @import("w2_r1_run.zig");
        \\test "wave2 neon R1 runtime verification" {
        \\    try std.testing.expectEqual(@as(i32, 30 + 40 + 98 + 97), M.testSignedPtrStride());
        \\    _ = M.testMt19937NegativeSeed();
        \\    try std.testing.expectEqual(@as(i32, 44), M.testMallocIndexedBitCast());
        \\    try std.testing.expectEqual(@as(i32, 34), M.testMakeUnique());
        \\    try std.testing.expectEqual(@as(i32, 3 + 30 + 6 + 16), M.testBaseToDerived());
        \\    try std.testing.expectEqual(@as(i32, 90), M.testNestedSetRangeFor());
        \\}
        \\
        ,
    });
    const run_exec = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_test_path },
    });
    defer allocator.free(run_exec.stdout);
    defer allocator.free(run_exec.stderr);
    if (run_exec.term != .exited or run_exec.term.exited != 0) {
        std.debug.print("wave2 neon R1 runtime failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res_run.zig_source,
            run_exec.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "zest-p9p wave2 neon R2 (1-3): extern struct with sentinel C-string field, indexed const char* deref unwrap, const user operator>>" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const ext_h = try std.fmt.allocPrint(allocator, "{s}/ext_r2.h", .{work_dir});
    defer allocator.free(ext_h);
    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/w2_r2.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_path = try std.fmt.allocPrint(allocator, "{s}/w2_r2.zig", .{work_dir});
    defer allocator.free(zig_path);
    const sema_path = try std.fmt.allocPrint(allocator, "{s}/sema_w2_r2.zig", .{work_dir});
    defer allocator.free(sema_path);
    const run_cpp = try std.fmt.allocPrint(allocator, "{s}/w2_r2_run.cpp", .{work_dir});
    defer allocator.free(run_cpp);
    const run_zig = try std.fmt.allocPrint(allocator, "{s}/w2_r2_run.zig", .{work_dir});
    defer allocator.free(run_zig);
    const run_test = try std.fmt.allocPrint(allocator, "{s}/w2_r2_run_test.zig", .{work_dir});
    defer allocator.free(run_test);

    // Defect 1: external C struct with `const char*` (`?[*:0]const u8`) field passed
    // by value to `extern "C"` function MUST remain `extern struct`, not plain `struct`.
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = ext_h,
        .data =
        \\#pragma once
        \\extern "C" {
        \\struct CDesc {
        \\    const char* label;
        \\    int id;
        \\};
        \\int inspect_desc(struct CDesc d);
        \\}
        \\
        ,
    });
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = cpp_path,
        .data =
        \\#include "ext_r2.h"
        \\int callInspect(struct CDesc d) {
        \\    const char* p = d.label;
        \\    (void)p;
        \\    return inspect_desc(d) + d.id;
        \\}
        \\
        ,
    });

    const json_sema = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", work_dir },
    });
    defer allocator.free(json_sema);

    const res_sema = try CppTranslator.translateJson(allocator, json_sema, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer res_sema.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), res_sema.parse_error_count);
    try testing.expect(std.mem.find(u8, res_sema.zig_source, "pub const CDesc = extern struct") != null);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_path, .data = res_sema.zig_source });
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = sema_path,
        .data =
        \\const M = @import("w2_r2.zig");
        \\comptime {
        \\    _ = &M.callInspect;
        \\}
        \\export fn _zest_sema_anchor() void {}
        \\
        ,
    });
    const run_s = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-obj", "-fno-emit-bin", "-lc", sema_path },
    });
    defer allocator.free(run_s.stdout);
    defer allocator.free(run_s.stderr);
    if (run_s.term != .exited or run_s.term.exited != 0) {
        std.debug.print("wave2 neon R2 sema failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res_sema.zig_source,
            run_s.stderr,
        });
        return error.ZigSemaFailed;
    }

    // Defects 2 & 3:
    // - Defect 2: `const char* s = "hello"; s += 1; return *s;` must unwrap optional `s.?[0]`.
    // - Defect 3: user-defined `Bits operator>>(int shift) const` must NOT mark `b` or `shift` mutated!
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = run_cpp,
        .data =
        \\char advanceAndDeref() {
        \\    const char* s = "hello";
        \\    s += 1;
        \\    return *s;
        \\}
        \\struct Bits {
        \\    int v;
        \\    Bits operator>>(int shift) const {
        \\        return Bits{ v >> shift };
        \\    }
        \\};
        \\int shiftConstBits() {
        \\    Bits b = { 16 };
        \\    int shift = 2;
        \\    return (b >> shift).v;
        \\}
        \\
        ,
    });

    const json_run = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = run_cpp,
    });
    defer allocator.free(json_run);

    const res_run = try CppTranslator.translateJson(allocator, json_run, .{
        .source_file = run_cpp,
    }, .{ .io = io });
    defer res_run.deinit(allocator);

    if (res_run.parse_error_count != 0) {
        std.debug.print("wave3 batch2 parse errors ({d}):\n{s}\n", .{ res_run.parse_error_count, res_run.zig_source });
    }
    try testing.expectEqual(@as(usize, 0), res_run.parse_error_count);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = run_zig, .data = res_run.zig_source });
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = run_test,
        .data =
        \\const std = @import("std");
        \\const M = @import("w2_r2_run.zig");
        \\test "wave2 neon R2 runtime" {
        \\    try std.testing.expectEqual(@as(u8, 'e'), M.advanceAndDeref());
        \\    try std.testing.expectEqual(@as(i32, 4), M.shiftConstBits());
        \\}
        \\
        ,
    });
    const run_r = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", run_test },
    });
    defer allocator.free(run_r.stdout);
    defer allocator.free(run_r.stderr);
    if (run_r.term != .exited or run_r.term.exited != 0) {
        std.debug.print("wave2 neon R2 runtime failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res_run.zig_source,
            run_r.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "zest-p9p wave3 batch1: void ternary, fnptr deref, ptr cmp/arith/idx, const-method opt ptr, vector* & vector<bool>, enum cast, const/align ptrCast, variadic extern, ctor *this" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const ext_h = try std.fmt.allocPrint(allocator, "{s}/w3_ext1.h", .{work_dir});
    defer allocator.free(ext_h);
    const cpp_sema = try std.fmt.allocPrint(allocator, "{s}/w3_b1_sema.cpp", .{work_dir});
    defer allocator.free(cpp_sema);
    const zig_sema = try std.fmt.allocPrint(allocator, "{s}/w3_b1_sema.zig", .{work_dir});
    defer allocator.free(zig_sema);
    const harness_sema = try std.fmt.allocPrint(allocator, "{s}/w3_b1_sema_harness.zig", .{work_dir});
    defer allocator.free(harness_sema);

    const cpp_run = try std.fmt.allocPrint(allocator, "{s}/w3_b1_run.cpp", .{work_dir});
    defer allocator.free(cpp_run);
    const zig_run = try std.fmt.allocPrint(allocator, "{s}/w3_b1_run.zig", .{work_dir});
    defer allocator.free(zig_run);
    const zig_test = try std.fmt.allocPrint(allocator, "{s}/w3_b1_run_test.zig", .{work_dir});
    defer allocator.free(zig_test);

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = ext_h,
        .data =
        \\#pragma once
        \\#include <cstdint>
        \\typedef void* thandle_t;
        \\struct ExtSimd {
        \\    int RoundInputs(int n) const;
        \\};
        \\extern "C" {
        \\extern const ExtSimd* g_ext_simd;
        \\int ext_variadic_set(void* h, int tag, ...);
        \\}
        \\namespace w3ns {
        \\void ext_tprintf(const char* fmt, ...);
        \\struct ExtErr {
        \\    void fail(const char* msg, int line) const;
        \\};
        \\extern ExtErr EXT_ASSERT_FAILED;
        \\struct ExtCoord {
        \\    int x;
        \\    int y;
        \\};
        \\ExtCoord operator+=(ExtCoord& a, const ExtCoord& b);
        \\}
        \\namespace pdfium {
        \\template <typename T>
        \\class StrictNumeric {
        \\public:
        \\    T v_;
        \\    constexpr StrictNumeric(T v) : v_(v) {}
        \\    constexpr operator T() const { return v_; }
        \\};
        \\template <typename L, typename R>
        \\constexpr bool operator<(StrictNumeric<L> l, R r) { return static_cast<L>(l) < r; }
        \\}
        \\
        ,
    });

    // Part A: Deep Sema TU covering external variadics, extern ptr var, void ternary,
    // typedef void* alignment cast, non-void operator+= stmt, StrictNumeric<T> operator<.
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = cpp_sema,
        .data =
        \\#include "w3_ext1.h"
        \\#include <cstdint>
        \\
        \\struct MemBuf {
        \\    uint64_t end;
        \\    uint64_t curr;
        \\    char* buffer;
        \\};
        \\
        \\int useExtPatterns(thandle_t fd, const unsigned char* raw, int x, w3ns::ExtCoord pos, w3ns::ExtCoord delta) {
        \\    (x >= 0) ? (void)0 : w3ns::EXT_ASSERT_FAILED.fail("x >= 0", 12);
        \\    MemBuf* mf = (MemBuf*)fd;
        \\    mf->buffer = (char*)raw;
        \\    w3ns::ext_tprintf("single arg\n");
        \\    w3ns::ext_tprintf("multi %d %s %f\n", x, "ok", 1.5);
        \\    ext_variadic_set(fd, 262, 0);
        \\    pos += delta;
        \\    int r = (g_ext_simd != nullptr) ? g_ext_simd->RoundInputs(x) : x;
        \\    pdfium::StrictNumeric<int> sn(r);
        \\    if (sn < 10) return r + 1;
        \\    return r;
        \\}
        \\
        ,
    });

    const sema_json = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_sema,
        .extra_args = &.{ "-I", work_dir },
    });
    defer allocator.free(sema_json);

    const res_sema = try CppTranslator.translateJson(allocator, sema_json, .{
        .source_file = cpp_sema,
    }, .{ .io = io });
    defer res_sema.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), res_sema.parse_error_count);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_sema, .data = res_sema.zig_source });
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = harness_sema,
        .data =
        \\const M = @import("w3_b1_sema.zig");
        \\comptime {
        \\    _ = &M.useExtPatterns;
        \\}
        \\export fn _zest_sema_anchor() void {}
        \\
        ,
    });
    const run_s = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-obj", "-fno-emit-bin", "-lc", harness_sema },
    });
    defer allocator.free(run_s.stdout);
    defer allocator.free(run_s.stderr);
    if (run_s.term != .exited or run_s.term.exited != 0) {
        std.debug.print("wave3 batch1 sema failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res_sema.zig_source,
            run_s.stderr,
        });
        return error.ZigSemaFailed;
    }

    // Part B: Runtime-executed TU covering fn-ptr deref, ptr relational cmp,
    // const-method optional ptr field/method, single-ptr arith & 2D indexing,
    // ctor *this = src, nested enum-to-int cast, const-stripping ptrCast,
    // vector<bool>, vector<int>*, float += double, uint64_t max -> int64_t.
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = cpp_run,
        .data =
        \\#include <cstdint>
        \\#include <vector>
        \\
        \\// 1. Function-pointer dereference call (*fp)(args)
        \\typedef int (*BinOp)(int, int);
        \\int addTwo(int a, int b) { return a + b; }
        \\struct OpsHolder { BinOp fn; };
        \\int testFnPtrDeref() {
        \\    OpsHolder h = { &addTwo };
        \\    BinOp fp = &addTwo;
        \\    return (*fp)(3, 4) + (*h.fn)(10, 20);
        \\}
        \\
        \\// 2. Pointer relational comparisons + pointer != 0
        \\int testPtrRelational() {
        \\    const wchar_t* s = L"abcdef";
        \\    const wchar_t* p = s + 2;
        \\    const wchar_t* end = s + 6;
        \\    void* vp = (void*)s;
        \\    int ok = (p >= s && p < end && vp != 0) ? 1 : 0;
        \\    return ok;
        \\}
        \\
        \\// 3. Const-method optional pointer field & method access (`T *const`)
        \\struct LinkNode {
        \\    LinkNode* next;
        \\    int val;
        \\    int getVal() const { return val; }
        \\};
        \\class LinkList {
        \\public:
        \\    LinkNode* last;
        \\    LinkList(LinkNode* n) : last(n) {}
        \\    bool singleton() const {
        \\        return last ? (last == last->next) : false;
        \\    }
        \\    int lastVal() const {
        \\        return last ? last->getVal() : -1;
        \\    }
        \\};
        \\int testConstMethodOptPtr() {
        \\    LinkNode n;
        \\    n.next = &n;
        \\    n.val = 42;
        \\    LinkList lst(&n);
        \\    return (lst.singleton() ? 100 : 0) + lst.lastVal();
        \\}
        \\
        \\// 4. Single-item ptr arithmetic + 2D pointer indexing + const-stripping ptrCast
        \\int compareDouble(const void* a, const void* b) {
        \\    if (*(double*)a > *(double*)b) return -1;
        \\    if (*(double*)a < *(double*)b) return 1;
        \\    return 0;
        \\}
        \\int testPtrArithAnd2DIndex() {
        \\    unsigned char buf[16] = { 0 };
        \\    buf[6] = 77;
        \\    void* raw = buf;
        \\    int stride = 3;
        \\    unsigned char* p = (unsigned char*)raw + (2 * stride);
        \\    float row0[2] = { 1.0f, 2.0f };
        \\    float row1[2] = { 3.0f, 4.0f };
        \\    float* rows[2] = { row0, row1 };
        \\    float** matrix = rows;
        \\    int msum = static_cast<int>(matrix[0][1] + matrix[1][1]); // 6
        \\    double d1 = 2.0, d2 = 5.0;
        \\    int cmp = compareDouble(&d1, &d2); // 1
        \\    return static_cast<int>(*p) + msum + cmp; // 77 + 6 + 1 = 84
        \\}
        \\
        \\// 5. Copy constructor using `*this = src` + nested enum cast
        \\namespace inner {
        \\struct Box {
        \\    enum Dir { DIR_LTR = 1, DIR_RTL = 2, DIR_COUNT = 3 };
        \\    int v;
        \\    Box(int x) : v(x) {}
        \\    Box(const Box& src) : v(0) {
        \\        *this = src;
        \\    }
        \\    Box& operator=(const Box& src) {
        \\        v = src.v;
        \\        return *this;
        \\    }
        \\    int countDirs() const {
        \\        int sum = 0;
        \\        for (int d = 0; d < Dir::DIR_COUNT; ++d) sum += d;
        \\        return sum;
        \\    }
        \\};
        \\}
        \\int testCtorDerefThisAndEnum() {
        \\    inner::Box a(15);
        \\    inner::Box b(a);
        \\    return b.v + b.countDirs(); // 15 + 3 = 18
        \\}
        \\
        \\// 6. std::vector<bool> and std::vector<int>* arrow methods
        \\void fillVecPtr(std::vector<int>* out) {
        \\    out->clear();
        \\    out->reserve(4);
        \\    out->push_back(10);
        \\    out->push_back(20);
        \\    out->resize(3, 5);
        \\}
        \\int testVectorBoolAndPtr() {
        \\    std::vector<bool> flags = { true, false, true };
        \\    int cnt = 0;
        \\    for (size_t i = 0; i < flags.size(); ++i) {
        \\        if (!flags[i]) continue;
        \\        cnt += 1;
        \\    }
        \\    std::vector<int> nums;
        \\    fillVecPtr(&nums);
        \\    return cnt + static_cast<int>(nums.size()) + nums[0] + nums[2]; // 2 + 3 + 10 + 5 = 20
        \\}
        \\
        \\// 7. Float += double ternary + uint64_t max -> int64_t
        \\int testFloatAndI64Max(bool flag) {
        \\    float pen = 10.0f;
        \\    pen += flag ? -1.5 : -0.5;
        \\    int64_t sentinel = 18446744073709551615ULL;
        \\    return static_cast<int>(pen * 2.0f) + static_cast<int>(sentinel); // 17 + (-1) = 16
        \\}
        \\
        ,
    });

    const run_json = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_run,
    });
    defer allocator.free(run_json);

    const res_run = try CppTranslator.translateJson(allocator, run_json, .{
        .source_file = cpp_run,
    }, .{ .io = io });
    defer res_run.deinit(allocator);

    if (res_run.parse_error_count != 0) {
        std.debug.print("wave3 batch2 parse errors ({d}):\n{s}\n", .{ res_run.parse_error_count, res_run.zig_source });
    }
    try testing.expectEqual(@as(usize, 0), res_run.parse_error_count);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_run, .data = res_run.zig_source });
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = zig_test,
        .data =
        \\const std = @import("std");
        \\const M = @import("w3_b1_run.zig");
        \\test "wave3 batch1 runtime" {
        \\    try std.testing.expectEqual(@as(i32, 37), M.testFnPtrDeref());
        \\    try std.testing.expectEqual(@as(i32, 1), M.testPtrRelational());
        \\    try std.testing.expectEqual(@as(i32, 142), M.testConstMethodOptPtr());
        \\    try std.testing.expectEqual(@as(i32, 84), M.testPtrArithAnd2DIndex());
        \\    try std.testing.expectEqual(@as(i32, 18), M.testCtorDerefThisAndEnum());
        \\    try std.testing.expectEqual(@as(i32, 20), M.testVectorBoolAndPtr());
        \\    try std.testing.expectEqual(@as(i32, 16), M.testFloatAndI64Max(true));
        \\}
        \\
        ,
    });
    const run_r = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_test },
    });
    defer allocator.free(run_r.stdout);
    defer allocator.free(run_r.stderr);
    if (run_r.term != .exited or run_r.term.exited != 0) {
        std.debug.print("wave3 batch1 runtime failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res_run.zig_source,
            run_r.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "zest-p9p wave3 batch2: ns ext unification, ext base chain, smart-ptr DerivedToBase, member fn template, ptr-kind call coercion, map find/range-for, enum(bool), mutable const-method, mutated for-i, 2D char init" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const ext_h = try std.fmt.allocPrint(allocator, "{s}/w3_ext2.h", .{work_dir});
    defer allocator.free(ext_h);
    const cpp_sema = try std.fmt.allocPrint(allocator, "{s}/w3_b2_sema.cpp", .{work_dir});
    defer allocator.free(cpp_sema);
    const zig_sema = try std.fmt.allocPrint(allocator, "{s}/w3_b2_sema.zig", .{work_dir});
    defer allocator.free(zig_sema);
    const harness_sema = try std.fmt.allocPrint(allocator, "{s}/w3_b2_sema_harness.zig", .{work_dir});
    defer allocator.free(harness_sema);

    const cpp_run = try std.fmt.allocPrint(allocator, "{s}/w3_b2_run.cpp", .{work_dir});
    defer allocator.free(cpp_run);
    const zig_run = try std.fmt.allocPrint(allocator, "{s}/w3_b2_run.zig", .{work_dir});
    defer allocator.free(zig_run);
    const zig_test = try std.fmt.allocPrint(allocator, "{s}/w3_b2_run_test.zig", .{work_dir});
    defer allocator.free(zig_test);

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = ext_h,
        .data =
        \\#pragma once
        \\#include <cstddef>
        \\#include <cstdint>
        \\namespace extcv {
        \\struct Mat {
        \\    int rows;
        \\    int cols;
        \\};
        \\Mat imread(const char* path);
        \\}
        \\namespace extcrt {
        \\template <typename T>
        \\class StringViewTemplate {
        \\public:
        \\    using CharType = T;
        \\    size_t GetLength() const;
        \\    const CharType& operator[](size_t i) const;
        \\    const CharType* unterminated_c_str() const;
        \\};
        \\using ByteView = StringViewTemplate<char>;
        \\}
        \\struct ExtGrandBase {
        \\    int gp_type;
        \\    int gp_count;
        \\    int gpGet() const;
        \\};
        \\struct ExtMidBase : public ExtGrandBase {
        \\    int mid_scale;
        \\};
        \\struct ExtOpaqueBase {
        \\    virtual ~ExtOpaqueBase() = default;
        \\};
        \\struct ExtOpaqueDerived : public ExtOpaqueBase {
        \\    int Load();
        \\};
        \\typedef struct _ExtMat2 {
        \\    int xx;
        \\    int yy;
        \\} ExtMat2;
        \\struct ExtVariantBox {
        \\    ExtVariantBox();
        \\};
        \\extern "C" int ext_open_cstr(const char* path, int flags);
        \\
        ,
    });

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = cpp_sema,
        .data =
        \\#include "w3_ext2.h"
        \\#include <memory>
        \\#include <vector>
        \\using namespace extcv;
        \\using extcrt::ByteView;
        \\
        \\// 1. Namespace-qualified vs bare external type unification + template operator[] + CharType*
        \\int useUnifiedExt(ByteView bv) {
        \\    Mat m = extcv::imread("a.png");
        \\    int fd = ext_open_cstr(bv.unterminated_c_str(), 0);
        \\    int sum = m.rows + fd;
        \\    for (size_t i = 0; i < bv.GetLength(); ++i) {
        \\        if (bv[i] == 'x') sum += 1;
        \\    }
        \\    return sum;
        \\}
        \\
        \\// 2. Multi-level user -> external -> external inheritance (fields & methods)
        \\class UserLeaf : public ExtMidBase {
        \\public:
        \\    int extra;
        \\    UserLeaf() : extra(0) {
        \\        gp_type = 7;
        \\        gp_count = mid_scale;
        \\    }
        \\    int readGp() const {
        \\        return gpGet() + gp_count + mid_scale;
        \\    }
        \\};
        \\
        \\// 3. External opaque derived-to-base return
        \\ExtOpaqueBase* makeOpaqueBase() {
        \\    ExtOpaqueDerived* d = new ExtOpaqueDerived();
        \\    if (d->Load()) return d;
        \\    delete d;
        \\    return nullptr;
        \\}
        \\
        \\// 4. External typedef struct aggregate InitListExpr + by-value vector param moved
        \\struct StreamBox {
        \\    std::vector<uint8_t> saved;
        \\    int takeReadOnly(std::vector<uint8_t> data) {
        \\        int n = static_cast<int>(data.size());
        \\        saved = std::move(data);
        \\        return n;
        \\    }
        \\};
        \\int useExtMat2() {
        \\    ExtMat2 m = { 65536, 65536 };
        \\    return m.xx + m.yy;
        \\}
        \\
        ,
    });

    const sema_json = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_sema,
        .extra_args = &.{ "-I", work_dir },
    });
    defer allocator.free(sema_json);

    const res_sema = try CppTranslator.translateJson(allocator, sema_json, .{
        .source_file = cpp_sema,
    }, .{ .io = io });
    defer res_sema.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), res_sema.parse_error_count);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_sema, .data = res_sema.zig_source });
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = harness_sema,
        .data =
        \\const M = @import("w3_b2_sema.zig");
        \\comptime {
        \\    _ = &M.useUnifiedExt;
        \\    _ = &M.UserLeaf.init;
        \\    _ = &M.UserLeaf.readGp;
        \\    _ = &M.makeOpaqueBase;
        \\    _ = &M.StreamBox.takeReadOnly;
        \\    _ = &M.useExtMat2;
        \\}
        \\export fn _zest_sema_anchor() void {}
        \\
        ,
    });
    const run_s = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-obj", "-fno-emit-bin", "-lc", harness_sema },
    });
    defer allocator.free(run_s.stdout);
    defer allocator.free(run_s.stderr);
    if (run_s.term != .exited or run_s.term.exited != 0) {
        std.debug.print("wave3 batch2 sema failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res_sema.zig_source,
            run_s.stderr,
        });
        return error.ZigSemaFailed;
    }

    // Part B: Runtime-verified TU
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = cpp_run,
        .data =
        \\#include <cstdint>
        \\#include <map>
        \\#include <memory>
        \\#include <set>
        \\#include <string>
        \\#include <unordered_map>
        \\
        \\// 1. Smart-pointer converting ctor Derived -> Base + new Derived -> Base*
        \\struct BaseDec {
        \\    int kind;
        \\    BaseDec() : kind(10) {}
        \\};
        \\struct DerivedDec : public BaseDec {
        \\    int factor;
        \\    DerivedDec() : factor(3) { kind = 12; }
        \\};
        \\std::unique_ptr<BaseDec> createDec() {
        \\    auto d = std::make_unique<DerivedDec>();
        \\    return d;
        \\}
        \\int testSmartPtrAndNewDerivedToBase() {
        \\    auto p = createDec();
        \\    BaseDec* raw = nullptr;
        \\    raw = new DerivedDec();
        \\    int res = p->kind + raw->kind;
        \\    delete raw;
        \\    return res; // 24
        \\}
        \\
        \\// 2. Member FunctionTemplateDecl specializations on regular class
        \\struct Reader {
        \\    int seed;
        \\    template <typename T>
        \\    bool readVal(T* out) const {
        \\        *out = static_cast<T>(seed);
        \\        return true;
        \\    }
        \\};
        \\int testMemberFnTemplate() {
        \\    Reader r = { 55 };
        \\    uint32_t u = 0;
        \\    int32_t i = 0;
        \\    r.readVal(&u);
        \\    r.readVal(&i);
        \\    return static_cast<int>(u) + i; // 110
        \\}
        \\
        \\// 3. Call-site pointer-kind coercion (`?*T` <-> `[*]T`)
        \\int sumIndexed(const int* arr, int n) {
        \\    int s = 0;
        \\    for (int i = 0; i < n; ++i) s += arr[i];
        \\    return s;
        \\}
        \\int forwardUnindexed(const int* ptr, int n) {
        \\    return sumIndexed(ptr, n);
        \\}
        \\int testPtrKindCallCoercion() {
        \\    int vals[3] = { 4, 5, 6 };
        \\    return forwardUnindexed(vals, 3); // 15
        \\}
        \\
        \\// 4. std::map find(), it != end(), it->first, it->second, range-for + std::set init
        \\int testMapFindAndRangeFor() {
        \\    std::map<int, int> m;
        \\    m[2] = 20;
        \\    m[5] = 50;
        \\    auto it = m.find(5);
        \\    int found = (it != m.end()) ? (it->first + it->second) : -1; // 55
        \\    int missing = (m.find(99) == m.end()) ? 1 : 0; // 1
        \\    int total = 0;
        \\    for (const auto& kv : m) {
        \\        total += kv.first + kv.second; // 2+20+5+50 = 77
        \\    }
        \\    std::set<int> s;
        \\    s.insert(7);
        \\    return found + missing + total + (s.count(7) ? 7 : 0); // 55 + 1 + 77 + 7 = 140
        \\}
        \\
        \\// 5. enum : bool, mutable field in const method, mutated for-loop var, 2D char init
        \\enum class BoolTag : bool { TAG_OFF = false, TAG_ON = true };
        \\struct LazyCache {
        \\    mutable int cached;
        \\    LazyCache() : cached(0) {}
        \\    int get() const {
        \\        if (cached == 0) cached = 33;
        \\        return cached;
        \\    }
        \\};
        \\int testMiscCleanups() {
        \\    BoolTag t = BoolTag::TAG_ON;
        \\    LazyCache lc;
        \\    int sum = 0;
        \\    for (size_t i = 0; i < 6; ++i) {
        \\        if (i == 2) {
        \\            ++i;
        \\            continue;
        \\        }
        \\        sum += static_cast<int>(i); // 0 + 1 + 4 + 5 = 10
        \\    }
        \\    char names[2][16] = { "FlateDecode", "Fl" };
        \\    return (t == BoolTag::TAG_ON ? 1 : 0) + lc.get() + sum + (names[1][0] == 'F' ? 2 : 0); // 1 + 33 + 10 + 2 = 46
        \\}
        \\
        ,
    });

    const run_json = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_run,
    });
    defer allocator.free(run_json);

    const res_run = try CppTranslator.translateJson(allocator, run_json, .{
        .source_file = cpp_run,
    }, .{ .io = io });
    defer res_run.deinit(allocator);

    if (res_run.parse_error_count != 0) {
        std.debug.print("wave3 batch2 parse errors ({d}):\n{s}\n", .{ res_run.parse_error_count, res_run.zig_source });
    }
    try testing.expectEqual(@as(usize, 0), res_run.parse_error_count);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_run, .data = res_run.zig_source });
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = zig_test,
        .data =
        \\const std = @import("std");
        \\const M = @import("w3_b2_run.zig");
        \\test "wave3 batch2 runtime" {
        \\    try std.testing.expectEqual(@as(i32, 24), M.testSmartPtrAndNewDerivedToBase());
        \\    try std.testing.expectEqual(@as(i32, 110), M.testMemberFnTemplate());
        \\    try std.testing.expectEqual(@as(i32, 15), M.testPtrKindCallCoercion());
        \\    try std.testing.expectEqual(@as(i32, 140), M.testMapFindAndRangeFor());
        \\    try std.testing.expectEqual(@as(i32, 46), M.testMiscCleanups());
        \\}
        \\
        ,
    });
    const run_r = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_test },
    });
    defer allocator.free(run_r.stdout);
    defer allocator.free(run_r.stderr);
    if (run_r.term != .exited or run_r.term.exited != 0) {
        std.debug.print("wave3 batch2 runtime failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res_run.zig_source,
            run_r.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "zest-p9p wave3 batch3: ext D2B member receiver, map prvalue .empty, chained vec assign, nested InitList null ptr, ostringstream shl, ptr<->int cast, T*&/T** out-param, fn-ptr ref args, switch int enum, CheckedNumeric binops, checked_cast, const_cast non-opt" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const ext_h = try std.fmt.allocPrint(allocator, "{s}/w3_ext3.h", .{work_dir});
    defer allocator.free(ext_h);
    const cpp_sema = try std.fmt.allocPrint(allocator, "{s}/w3_b3_sema.cpp", .{work_dir});
    defer allocator.free(cpp_sema);
    const zig_sema = try std.fmt.allocPrint(allocator, "{s}/w3_b3_sema.zig", .{work_dir});
    defer allocator.free(zig_sema);
    const harness_sema = try std.fmt.allocPrint(allocator, "{s}/w3_b3_sema_harness.zig", .{work_dir});
    defer allocator.free(harness_sema);

    const cpp_run = try std.fmt.allocPrint(allocator, "{s}/w3_b3_run.cpp", .{work_dir});
    defer allocator.free(cpp_run);
    const zig_run = try std.fmt.allocPrint(allocator, "{s}/w3_b3_run.zig", .{work_dir});
    defer allocator.free(zig_run);
    const zig_test = try std.fmt.allocPrint(allocator, "{s}/w3_b3_run_test.zig", .{work_dir});
    defer allocator.free(zig_test);

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = ext_h,
        .data =
        \\#pragma once
        \\#include <cstdint>
        \\#include <sstream>
        \\struct ExtStreamBase {
        \\    virtual int GetSize() const = 0;
        \\};
        \\struct ExtReadStream : public ExtStreamBase {
        \\    int ReadByte();
        \\};
        \\struct ExtVec2 {
        \\    int x;
        \\    int y;
        \\    ExtVec2 operator-() const;
        \\};
        \\struct ExtJpegErr {
        \\    void (*error_exit)(void* cinfo);
        \\};
        \\namespace pdfium {
        \\template <typename Dst, typename Src>
        \\Dst checked_cast(Src v);
        \\}
        \\
        ,
    });

    // Part A: Deep Sema TU covering external D2B member calls (regression guard!),
    // ostringstream << chaining, unary external operator-, C callback fn-ptr field,
    // checked_cast<Dst>(src), and unique_ptr<wchar_t[]> from raw pointer.
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = cpp_sema,
        .data =
        \\#include "w3_ext3.h"
        \\#include <memory>
        \\#include <sstream>
        \\
        \\extern "C" void my_jpeg_fatal(void* cinfo) { (void)cinfo; }
        \\extern "C" wchar_t* ext_stem_raw(const wchar_t* s);
        \\extern "C" void ext_stem_free(wchar_t* s);
        \\
        \\int useExtD2BAndStreams(ExtReadStream* stream, ExtVec2 v, int64_t big, const wchar_t* ws) {
        \\    std::ostringstream oss;
        \\    oss << "size=" << stream->GetSize() << " x=" << (-v).x;
        \\    ExtJpegErr err;
        \\    err.error_exit = &my_jpeg_fatal;
        \\    auto owned = std::unique_ptr<wchar_t[], decltype(ext_stem_free)*>(ext_stem_raw(ws), ext_stem_free);
        \\    int32_t narrow = pdfium::checked_cast<int32_t>(big);
        \\    uint16_t u16v = pdfium::checked_cast<uint16_t>(narrow);
        \\    return stream->GetSize() + static_cast<int>(u16v) + (owned.get() ? 1 : 0);
        \\}
        \\
        ,
    });

    const sema_json = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_sema,
        .extra_args = &.{ "-I", work_dir },
    });
    defer allocator.free(sema_json);

    const res_sema = try CppTranslator.translateJson(allocator, sema_json, .{
        .source_file = cpp_sema,
    }, .{ .io = io });
    defer res_sema.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), res_sema.parse_error_count);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_sema, .data = res_sema.zig_source });
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = harness_sema,
        .data =
        \\const M = @import("w3_b3_sema.zig");
        \\comptime {
        \\    _ = &M.useExtD2BAndStreams;
        \\}
        \\export fn _zest_sema_anchor() void {}
        \\
        ,
    });
    const run_s = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-obj", "-fno-emit-bin", "-lc", harness_sema },
    });
    defer allocator.free(run_s.stdout);
    defer allocator.free(run_s.stderr);
    if (run_s.term != .exited or run_s.term.exited != 0) {
        std.debug.print("wave3 batch3 sema failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res_sema.zig_source,
            run_s.stderr,
        });
        return error.ZigSemaFailed;
    }

    // Part B: Runtime-executed TU covering map prvalue .empty assign, chained
    // (v = makeVec()).size(), nested InitListExpr nullptr on indexed field,
    // ptr<->int xor cast, T*& and T** out-params, indirect fn-ptr taking const ref,
    // switch(int) with enum cases, const_cast on span.data(), and enum compound-assign |=
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = cpp_run,
        .data =
        \\#include <cstdint>
        \\#include <cstring>
        \\#include <map>
        \\#include <span>
        \\#include <vector>
        \\
        \\// 1. Prvalue map reset + chained vector assign `(v = makeVec()).size()`
        \\std::vector<int> makeSmallVec(int a, int b) {
        \\    std::vector<int> r;
        \\    r.push_back(a);
        \\    r.push_back(b);
        \\    return r;
        \\}
        \\int testMapResetAndChainedVecAssign() {
        \\    std::map<int, int> m;
        \\    m[1] = 10;
        \\    m = std::map<int, int>();
        \\    std::vector<int> v;
        \\    int ok = ((v = makeSmallVec(7, 8)).size() == 2) ? (v[0] + v[1]) : -1;
        \\    return ok + static_cast<int>(m.size()); // 15
        \\}
        \\
        \\// 2. Nested InitListExpr with nullptr on indexed struct pointer field
        \\struct TblEntry { int v; };
        \\struct TblWrap { bool flag; const TblEntry* lines; int n; };
        \\const TblEntry kEntries[2] = { { 11 }, { 22 } };
        \\const TblWrap kWraps[2] = { { false, nullptr, 0 }, { true, kEntries, 2 } };
        \\int testNestedInitListNullPtr() {
        \\    return kWraps[1].lines ? (kWraps[1].lines[0].v + kWraps[1].lines[1].v) : 0; // 33
        \\}
        \\
        \\// 3. PointerToIntegral & IntegralToPointer (Leptonica GET_DATA_BYTE xor pattern)
        \\int testPtrIntRoundtrip() {
        \\    uint8_t bytes[4] = { 10, 20, 30, 40 };
        \\    const uint8_t* p = bytes;
        \\    uintptr_t addr = reinterpret_cast<uintptr_t>(p + 1);
        \\    const uint8_t* back = reinterpret_cast<const uint8_t*>(addr);
        \\    return static_cast<int>(*back); // 20
        \\}
        \\
        \\// 4. T*& and T** out-params (svm/linear.cpp clone & group_classes pattern)
        \\template <typename T>
        \\void cloneArr(T*& dst, T* src, int n) {
        \\    dst = new T[n];
        \\    memcpy(dst, src, sizeof(T) * n);
        \\}
        \\void fillOutPtr(int** out_ret) {
        \\    int* buf = new int[2];
        \\    buf[0] = 3;
        \\    buf[1] = 4;
        \\    *out_ret = buf;
        \\}
        \\int testPtrOutParams() {
        \\    double src[2] = { 5.0, 6.0 };
        \\    double* dst = nullptr;
        \\    cloneArr(dst, src, 2);
        \\    int* out = nullptr;
        \\    fillOutPtr(&out);
        \\    int total = static_cast<int>(dst[0] + dst[1]) + out[0] + out[1]; // 11 + 7 = 18
        \\    delete[] dst;
        \\    delete[] out;
        \\    return total;
        \\}
        \\
        \\// 5. Indirect function-pointer call taking const std::vector<char>& + return [*]u8 as ?*u8
        \\typedef int (*VecReader)(const std::vector<char>&, const char*);
        \\int readVecLen(const std::vector<char>& v, const char* tag) {
        \\    return static_cast<int>(v.size()) + (tag ? 1 : 0);
        \\}
        \\char* returnIndexedAsSingle(char* buf, int sz) {
        \\    if (sz > 0) buf[0] = 'Z';
        \\    return sz > 0 ? buf : nullptr;
        \\}
        \\int testFnPtrConstRefAndReturn() {
        \\    std::vector<char> v = { 'a', 'b', 'c' };
        \\    VecReader fn = &readVecLen;
        \\    char raw[4] = { 0 };
        \\    char* p = returnIndexedAsSingle(raw, 4);
        \\    return (*fn)(v, "ok") + (p && *p == 'Z' ? 10 : 0); // 4 + 10 = 14
        \\}
        \\
        \\// 6. switch(int) with enum cases + const_cast on span.data() + enum |= operator
        \\enum FmtKind { FMT_PNG = 1, FMT_TIFF = 2 };
        \\enum BitFlag { BF_NONE = 0, BF_A = 1, BF_B = 2 };
        \\inline BitFlag& operator|=(BitFlag& a, BitFlag b) {
        \\    a = static_cast<BitFlag>(static_cast<int>(a) | static_cast<int>(b));
        \\    return a;
        \\}
        \\int testSwitchIntEnumAndConstCastSpan() {
        \\    int fmt = FMT_TIFF;
        \\    int res = 0;
        \\    switch (fmt) {
        \\        case FMT_PNG: res = 1; break;
        \\        case FMT_TIFF: res = 20; break;
        \\        default: res = -1; break;
        \\    }
        \\    uint8_t arr[2] = { 9, 8 };
        \\    std::span<const uint8_t> cs(arr, 2);
        \\    std::span<uint8_t> ms(const_cast<uint8_t*>(cs.data()), cs.size());
        \\    BitFlag bf = BF_A;
        \\    bf |= BF_B;
        \\    return res + static_cast<int>(ms[0]) + static_cast<int>(bf); // 20 + 9 + 3 = 32
        \\}
        \\
        ,
    });

    const run_json = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_run,
    });
    defer allocator.free(run_json);

    const res_run = try CppTranslator.translateJson(allocator, run_json, .{
        .source_file = cpp_run,
    }, .{ .io = io });
    defer res_run.deinit(allocator);

    if (res_run.parse_error_count != 0) {
        std.debug.print("wave3 batch3 parse errors ({d}):\n{s}\n", .{ res_run.parse_error_count, res_run.zig_source });
    }
    try testing.expectEqual(@as(usize, 0), res_run.parse_error_count);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_run, .data = res_run.zig_source });
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = zig_test,
        .data =
        \\const std = @import("std");
        \\const M = @import("w3_b3_run.zig");
        \\test "wave3 batch3 runtime" {
        \\    try std.testing.expectEqual(@as(i32, 15), M.testMapResetAndChainedVecAssign());
        \\    try std.testing.expectEqual(@as(i32, 33), M.testNestedInitListNullPtr());
        \\    try std.testing.expectEqual(@as(i32, 20), M.testPtrIntRoundtrip());
        \\    try std.testing.expectEqual(@as(i32, 18), M.testPtrOutParams());
        \\    try std.testing.expectEqual(@as(i32, 14), M.testFnPtrConstRefAndReturn());
        \\    try std.testing.expectEqual(@as(i32, 32), M.testSwitchIntEnumAndConstCastSpan());
        \\}
        \\
        ,
    });
    const run_r = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "test", "-lc", zig_test },
    });
    defer allocator.free(run_r.stdout);
    defer allocator.free(run_r.stderr);
    if (run_r.term != .exited or run_r.term.exited != 0) {
        std.debug.print("wave3 batch3 runtime failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res_run.zig_source,
            run_r.stderr,
        });
        return error.ZigTestFailed;
    }
}

test "zest-p9p wave3 batch4: non-extern-C callback, map ptr find, span ==, optional assign, &vec[0] cstr, nullable->nonnull indexed arg, set<const Base*> insert(this), ext static method via instance" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const ext_h = try std.fmt.allocPrint(allocator, "{s}/w3_ext4.h", .{work_dir});
    defer allocator.free(ext_h);
    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/w3_b4.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_path = try std.fmt.allocPrint(allocator, "{s}/w3_b4.zig", .{work_dir});
    defer allocator.free(zig_path);
    const harness_path = try std.fmt.allocPrint(allocator, "{s}/w3_b4_harness.zig", .{work_dir});
    defer allocator.free(harness_path);

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = ext_h,
        .data =
        \\#pragma once
        \\#include <cstdint>
        \\#include <span>
        \\#include <string>
        \\struct ExtCBStruct {
        \\    void (*on_err)(void* ctx);
        \\    const uint8_t* next_byte;
        \\};
        \\struct ExtUtil {
        \\    static std::string Cleanup(const char* s);
        \\};
        \\struct ExtStream;
        \\ExtStream& WriteExtStream(ExtStream& os, int v);
        \\struct ExtOpaqueItem;
        \\namespace pdfium {
        \\template <typename T>
        \\struct span {
        \\    const T* data() const;
        \\    size_t size() const;
        \\    bool operator==(span<T> other) const;
        \\};
        \\}
        \\
        ,
    });

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = cpp_path,
        .data =
        \\#include "w3_ext4.h"
        \\#include <cstdint>
        \\#include <map>
        \\#include <optional>
        \\#include <set>
        \\#include <span>
        \\#include <vector>
        \\
        \\// 1. Non-extern-C user callback assigned to external C struct fn-ptr field
        \\void my_cpp_cb(void* ctx) { (void)ctx; }
        \\
        \\// 2. Concrete inheritance + std::set<const Base*>::insert(this) + `delete this`
        \\struct BaseObj { int id = 0; };
        \\struct DerivedObj : public BaseObj {
        \\    int extra = 1;
        \\    void track(std::set<const BaseObj*>* visited) const {
        \\        visited->insert(this);
        \\    }
        \\    void destroySelf() { delete this; }
        \\};
        \\using IntMapAlias = std::map<int, int>;
        \\
        \\// 3. Nullable indexed ptr (`?[*]double`) passed to non-nullable indexed param (`[*]double`)
        \\double sumTwo(double* w) { return w[0] + w[1]; }
        \\struct WeightHolder { double* w = nullptr; };
        \\
        \\// 4. Passing `&vec[0]` to `const char*` + `map*->find(k)` (through alias!) + `span == span`
        \\//    + `std::optional<size_t>` assign + `span.data()` to `const uint8_t*`
        \\//    + external static method called through instance + opaque lvalue-ref return
        \\//    + `delete` on external opaque pointer
        \\bool acceptCStr(const char* p, size_t n) { return p != nullptr && n > 0; }
        \\
        \\int runBatch4(
        \\    WeightHolder* h,
        \\    IntMapAlias* mp,
        \\    pdfium::span<const uint8_t> a,
        \\    pdfium::span<const uint8_t> b,
        \\    ExtUtil& util,
        \\    ExtStream& os,
        \\    ExtOpaqueItem* dead_item
        \\) {
        \\    delete dead_item;
        \\    ExtCBStruct cb;
        \\    cb.on_err = &my_cpp_cb;
        \\    cb.next_byte = a.data();
        \\    std::optional<size_t> off;
        \\    size_t k = 42;
        \\    off = k;
        \\    std::vector<char> buf = { 'h', 'i', 0 };
        \\    bool c_ok = acceptCStr(&buf[0], buf.size());
        \\    auto it = mp->find(7);
        \\    int found = (it != mp->end()) ? it->second : 0;
        \\    bool eq = (a == b);
        \\    std::string cleaned = util.Cleanup("abc");
        \\    WriteExtStream(os, 9);
        \\    double s = h->w ? sumTwo(h->w) : 0.0;
        \\    std::set<const BaseObj*> seen;
        \\    DerivedObj d;
        \\    d.track(&seen);
        \\    return found + static_cast<int>(off.value_or(0)) + (c_ok ? 1 : 0) +
        \\           (eq ? 1 : 0) + static_cast<int>(cleaned.size()) + static_cast<int>(s);
        \\}
        \\
        ,
    });

    const json_out = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", work_dir },
    });
    defer allocator.free(json_out);

    const res = try CppTranslator.translateJson(allocator, json_out, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer res.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_path, .data = res.zig_source });
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = harness_path,
        .data =
        \\const M = @import("w3_b4.zig");
        \\comptime {
        \\    _ = &M.runBatch4;
        \\    _ = &M.DerivedObj.destroySelf;
        \\}
        \\export fn _zest_sema_anchor() void {}
        \\
        ,
    });
    const run_s = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-obj", "-fno-emit-bin", "-lc", harness_path },
    });
    defer allocator.free(run_s.stdout);
    defer allocator.free(run_s.stderr);
    if (run_s.term != .exited or run_s.term.exited != 0) {
        std.debug.print("wave3 batch4 sema failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            run_s.stderr,
        });
        return error.ZigSemaFailed;
    }
}

test "zest-p9p wave3 r1: Neon R1 18 defects (deep sema + runtime)" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const ext_hdr = try std.fmt.allocPrint(allocator, "{s}/r1_ext.h", .{work_dir});
    defer allocator.free(ext_hdr);
    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/w3_r1.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_path = try std.fmt.allocPrint(allocator, "{s}/w3_r1.zig", .{work_dir});
    defer allocator.free(zig_path);
    const runner_path = try std.fmt.allocPrint(allocator, "{s}/w3_r1_runner.zig", .{work_dir});
    defer allocator.free(runner_path);
    const exe_path = try std.fmt.allocPrint(allocator, "{s}/w3_r1_runner", .{work_dir});
    defer allocator.free(exe_path);

    // External header providing C callback struct, CheckedNumeric/casts,
    // Fill/span, custom-namespace MaybeOwned, and an external template with
    // both `CharType` and `ExtSpan<CharType>` return types.
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = ext_hdr,
        .data =
        \\#pragma once
        \\#include <cstddef>
        \\#include <cstdint>
        \\#include <span>
        \\#include <vector>
        \\
        \\extern "C" {
        \\typedef struct R1CbTable {
        \\    void (*on_event)(void* ctx);
        \\} R1CbTable;
        \\}
        \\
        \\namespace r1_math {
        \\template <typename T>
        \\class CheckedNumeric {
        \\public:
        \\    CheckedNumeric(T v) : v_(v) {}
        \\    T ValueOrDie() const { return v_; }
        \\    CheckedNumeric operator+(const CheckedNumeric& o) const { return CheckedNumeric(v_ + o.v_); }
        \\    CheckedNumeric operator-(const CheckedNumeric& o) const { return CheckedNumeric(v_ - o.v_); }
        \\    template <typename U>
        \\    friend CheckedNumeric operator+(U lhs, const CheckedNumeric& rhs) {
        \\        return CheckedNumeric(static_cast<T>(lhs) + rhs.v_);
        \\    }
        \\    template <typename U>
        \\    friend CheckedNumeric operator-(U lhs, const CheckedNumeric& rhs) {
        \\        return CheckedNumeric(static_cast<T>(lhs) - rhs.v_);
        \\    }
        \\private:
        \\    T v_;
        \\};
        \\template <typename Dst, typename Src> Dst checked_cast(Src v) { return static_cast<Dst>(v); }
        \\template <typename Dst, typename U> Dst checked_cast(CheckedNumeric<U> v) { return static_cast<Dst>(v.ValueOrDie()); }
        \\template <typename Dst, typename Src> Dst saturated_cast(Src v) { return static_cast<Dst>(v); }
        \\} // namespace r1_math
        \\
        \\namespace r1_util {
        \\template <typename T, typename V>
        \\void Fill(std::span<T> dst, V val) {
        \\    for (auto& e : dst) e = static_cast<T>(val);
        \\}
        \\template <typename T>
        \\bool operator==(std::span<const T> a, const std::vector<T>& b) {
        \\    if (a.size() != b.size()) return false;
        \\    for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) return false;
        \\    return true;
        \\}
        \\} // namespace r1_util
        \\
        \\namespace my_ns {
        \\template <typename T>
        \\class MaybeOwned {
        \\public:
        \\    MaybeOwned(T* p = nullptr) : p_(p) {}
        \\    T* Get() const { return p_; }
        \\    explicit operator bool() const { return p_ != nullptr; }
        \\private:
        \\    T* p_;
        \\};
        \\} // namespace my_ns
        \\
        \\template <typename CharType>
        \\struct ExtSpan {
        \\    const CharType* ptr;
        \\    size_t len;
        \\};
        \\
        \\template <typename CharType>
        \\struct ExtStringBox {
        \\    CharType front() const;
        \\    ExtSpan<CharType> span() const;
        \\};
        \\
        ,
    });

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = cpp_path,
        .data =
        \\#include "r1_ext.h"
        \\#include <cstdint>
        \\#include <map>
        \\#include <memory>
        \\#include <set>
        \\#include <span>
        \\#include <vector>
        \\
        \\// --- Defect 1: ReturnStmt assignment splitting (side effects + outer casts) ---
        \\struct Cursor {
        \\    int* p;
        \\    int writeNext() { return *p++ = 42; }
        \\};
        \\int retArrPostInc(int* a, int& idx) { return a[idx++] += 10; }
        \\bool retAssignToBool(int& x) { return x = 5; }
        \\double retAssignToDouble(int& x) { return x += 1; }
        \\
        \\// --- Defect 2: Free operator*(float, Vec2) + scalar <op> CheckedNumeric ---
        \\struct Vec2 { float x; float y; };
        \\Vec2 operator*(float s, const Vec2& v) { return Vec2{s * v.x, s * v.y}; }
        \\float testScaledVec(float s) {
        \\    Vec2 v{3.0f, 4.0f};
        \\    Vec2 r = s * v;
        \\    return r.x + r.y;
        \\}
        \\int testScalarChecked() {
        \\    r1_math::CheckedNumeric<int> a(41);
        \\    auto b = 1 + a;
        \\    auto c = 100 - r1_math::CheckedNumeric<int>(58);
        \\    return b.ValueOrDie() + c.ValueOrDie();
        \\}
        \\
        \\// --- Defect 3: enum : bool with alias + bool<->enum casts ---
        \\enum class AliasBoolEnum : bool { kOff = false, kAlias = kOff };
        \\enum class FlagBool : bool { kNo = false, kYes = true };
        \\int testBoolEnum(bool b, int n) {
        \\    AliasBoolEnum a = AliasBoolEnum::kAlias;
        \\    FlagBool f1 = static_cast<FlagBool>(b);
        \\    FlagBool f2 = static_cast<FlagBool>(n);
        \\    return static_cast<int>(a) + static_cast<int>(f1) + static_cast<int>(f2);
        \\}
        \\
        \\// --- Defect 4: PointerToIntegral to signed i32 and i64 ---
        \\int64_t ptrToI64(const void* p) { return reinterpret_cast<intptr_t>(p); }
        \\int32_t ptrToI32(const void* p) { return static_cast<int32_t>(reinterpret_cast<uintptr_t>(p)); }
        \\
        \\// --- Defect 5: Fill / @memset with static_cast<int>(5u) and static_cast<int>(-1) ---
        \\int testFillCasts() {
        \\    uint8_t buf1[4] = {0, 0, 0, 0};
        \\    uint8_t buf2[4] = {0, 0, 0, 0};
        \\    r1_util::Fill(std::span<uint8_t>(buf1, 4), static_cast<int>(5u));
        \\    r1_util::Fill(std::span<uint8_t>(buf2, 4), static_cast<int>(-1));
        \\    return static_cast<int>(buf1[0]) + static_cast<int>(buf2[0]);
        \\}
        \\
        \\// --- Defect 6: Chained vector/map operator= & return (v = makeVec()) ---
        \\std::vector<int> makeSmallVec(int v) {
        \\    std::vector<int> res;
        \\    res.push_back(v);
        \\    res.push_back(v + 1);
        \\    return res;
        \\}
        \\std::vector<int> assignAndReturnVec(int v) {
        \\    std::vector<int> a;
        \\    std::vector<int> b;
        \\    a = (b = makeSmallVec(v));
        \\    return (b = makeSmallVec(v + 10));
        \\}
        \\int testChainedVecAssign() {
        \\    std::vector<int> a;
        \\    std::vector<int> b;
        \\    a = (b = makeSmallVec(3));
        \\    size_t sz = (b = makeSmallVec(9)).size();
        \\    auto c = assignAndReturnVec(5);
        \\    return a[0] + b[0] + c[0] + static_cast<int>(sz);
        \\}
        \\std::map<int, int> makeSmallMap(int k, int v) {
        \\    std::map<int, int> m;
        \\    m[k] = v;
        \\    return m;
        \\}
        \\int testChainedMapAssign() {
        \\    std::map<int, int> m1;
        \\    std::map<int, int> m2;
        \\    m1 = (m2 = makeSmallMap(7, 88));
        \\    return m1[7] + m2[7];
        \\}
        \\
        \\// --- Defect 7: vec.emplace_back() lvalue mutation & reference binding ---
        \\struct Item { int x; int y; };
        \\int testEmplaceBackLvalue() {
        \\    std::vector<Item> items;
        \\    items.emplace_back().x = 5;
        \\    auto& r = items.emplace_back();
        \\    r.x = 9;
        \\    r.y = 3;
        \\    return items[0].x + items[1].x + items[1].y;
        \\}
        \\
        \\// --- Defect 8: checked_cast / saturated_cast (bool, enum, CheckedNumeric, clamping) ---
        \\enum class Color : int32_t { kRed = 0, kGreen = 1, kBlue = 2 };
        \\int testSafeCasts() {
        \\    uint8_t s_neg = r1_math::saturated_cast<uint8_t>(-5);
        \\    uint8_t s_hi = r1_math::saturated_cast<uint8_t>(999);
        \\    uint8_t s_mid = r1_math::saturated_cast<uint8_t>(42);
        \\    int c_bool = r1_math::checked_cast<int>(true);
        \\    int c_enum = r1_math::checked_cast<int>(Color::kBlue);
        \\    r1_math::CheckedNumeric<int> cn(7);
        \\    uint32_t c_cn = r1_math::checked_cast<uint32_t>(cn);
        \\    return static_cast<int>(s_neg) + static_cast<int>(s_hi) + static_cast<int>(s_mid) +
        \\           c_bool + c_enum + static_cast<int>(c_cn);
        \\}
        \\
        \\// --- Defect 9: ptr < new_array, (cond ? p1 : p2) + 1, (p = getPtr()) + 1 ---
        \\int g_arr[4] = {10, 20, 30, 40};
        \\int* getSinglePtr() { return &g_arr[0]; }
        \\int testPtrOps(bool cond) {
        \\    int* buf = new int[4];
        \\    buf[0] = 1;
        \\    int* other = &g_arr[1];
        \\    bool cmp = (other < buf) || (other >= buf);
        \\    int* p1 = &g_arr[0];
        \\    int* p2 = &g_arr[1];
        \\    int* q = (cond ? p1 : p2) + 1;
        \\    int* p = nullptr;
        \\    int* r = (p = getSinglePtr()) + 2;
        \\    int v = (0, getSinglePtr())[3];
        \\    delete[] buf;
        \\    return (cmp ? 1 : 0) + *q + *r + v;
        \\}
        \\
        \\// --- Defect 10: isConstPointee for `int const *const` ---
        \\int readConstPtr(int const *const cp) { return *cp; }
        \\
        \\// --- Defect 11: mutable field inside ctor / dtor / const method / non-const method ---
        \\class CacheBox {
        \\public:
        \\    mutable int hits;
        \\    CacheBox() : hits(0) { hits = 1; }
        \\    ~CacheBox() { hits = 0; }
        \\    int peek() const { hits += 1; return hits; }
        \\    void bump() { hits += 10; }
        \\};
        \\int testMutableField() {
        \\    CacheBox box;
        \\    box.bump();
        \\    return box.peek();
        \\}
        \\
        \\// --- Defect 12: forward-declared C callback gets callconv(.c) on definition ---
        \\void fwd_cb(void* ctx);
        \\void registerFwdCb(R1CbTable* tbl) { tbl->on_event = &fwd_cb; }
        \\void fwd_cb(void* ctx) { (void)ctx; }
        \\
        \\// --- Defect 13: std::unique_ptr<int>(nullptr) stays optional ---
        \\bool testNullUniquePtr() {
        \\    std::unique_ptr<int> p(nullptr);
        \\    return p == nullptr;
        \\}
        \\
        \\// --- Defect 14: switch(uint32_t) with signed enum case ---
        \\enum SignedTag : int32_t { kTagOne = 1, kTagTwo = 2 };
        \\int testSwitchSignedEnum(uint32_t code) {
        \\    switch (code) {
        \\        case static_cast<uint32_t>(Color::kBlue): return 20;
        \\        default: break;
        \\    }
        \\    switch (code) {
        \\        case kTagOne: return 11;
        \\        case kTagTwo: return 22;
        \\        default: return 0;
        \\    }
        \\}
        \\
        \\// --- Defect 15: external template returning `ExtSpan<CharType>` vs `CharType` ---
        \\size_t testExtTemplateRet(const ExtStringBox<uint8_t>& box) {
        \\    ExtSpan<uint8_t> sp = box.span();
        \\    uint8_t ch = box.front();
        \\    return sp.len + static_cast<size_t>(ch);
        \\}
        \\
        \\// --- Defect 16: pointer vector alias + set alias + span == vec ---
        \\using IntVecPtr = std::vector<int>*;
        \\using MyIntSet = std::set<int>;
        \\int testStlAliasesAndSpanVecEq(IntVecPtr vp) {
        \\    MyIntSet s;
        \\    s.insert(10);
        \\    s.insert(20);
        \\    int cnt = static_cast<int>(s.count(10));
        \\    std::vector<int> v;
        \\    v.push_back(1);
        \\    v.push_back(2);
        \\    int raw[2] = {1, 2};
        \\    std::span<const int> sp(raw, 2);
        \\    using r1_util::operator==;
        \\    bool eq = (sp == v);
        \\    return cnt + (eq ? 1 : 0) + (vp != nullptr ? static_cast<int>(vp->size()) : 0);
        \\}
        \\
        \\// --- Defect 18: custom namespace MaybeOwned + (*it).second on map.find ---
        \\int testMaybeOwnedAndMapDeref(my_ns::MaybeOwned<int> mo) {
        \\    std::map<int, int> m;
        \\    m[3] = 33;
        \\    auto it = m.find(3);
        \\    int mv = (it != m.end()) ? (*it).second : 0;
        \\    return mv + (mo ? *mo.Get() : 0);
        \\}
        \\
        ,
    });

    const json_out = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", work_dir },
    });
    defer allocator.free(json_out);

    const res = try CppTranslator.translateJson(allocator, json_out, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer res.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_path, .data = res.zig_source });
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = runner_path,
        .data =
        \\const std = @import("std");
        \\const M = @import("w3_r1.zig");
        \\
        \\comptime {
        \\    // Ensure external-dependent functions are deeply Sema-checked too.
        \\    _ = &M.registerFwdCb;
        \\    _ = &M.fwd_cb;
        \\    _ = &M.testExtTemplateRet;
        \\}
        \\
        \\pub fn main() !void {
        \\    // Defect 1: side-effecting LHS evaluated once + outer casts preserved
        \\    var arr = [_]i32{ 1, 2, 3 };
        \\    var cur = M.Cursor{ .p = &arr };
        \\    const r1 = cur.writeNext();
        \\    if (r1 != 42 or arr[0] != 42 or cur.p != @as(?[*]i32, @ptrCast(&arr[1]))) return error.Defect1PtrPostInc;
        \\    var idx: i32 = 1;
        \\    const r2 = M.retArrPostInc(&arr, &idx);
        \\    if (r2 != 12 or arr[1] != 12 or idx != 2) return error.Defect1ArrPostInc;
        \\    var x: i32 = 0;
        \\    if (!M.retAssignToBool(&x) or x != 5) return error.Defect1Bool;
        \\    const d = M.retAssignToDouble(&x);
        \\    if (d != 6.0 or x != 6) return error.Defect1Double;
        \\
        \\    // Defect 2: user operator*(float, Vec2) + scalar <op> CheckedNumeric
        \\    if (M.testScaledVec(2.0) != 14.0) return error.Defect2Vec;
        \\    if (M.testScalarChecked() != 84) return error.Defect2Checked;
        \\
        \\    // Defect 3: enum : bool with alias + bool<->enum casts
        \\    if (M.testBoolEnum(true, 1) != 2) return error.Defect3BoolEnum;
        \\    if (M.testBoolEnum(false, 0) != 0) return error.Defect3BoolEnumZero;
        \\
        \\    // Defect 4: PointerToIntegral to signed i32 and i64
        \\    if (M.ptrToI64(&x) == 0) return error.Defect4I64;
        \\    _ = M.ptrToI32(&x);
        \\
        \\    // Defect 5: Fill / @memset with static_cast<int>(5u) and static_cast<int>(-1)
        \\    if (M.testFillCasts() != 5 + 255) return error.Defect5Fill;
        \\
        \\    // Defect 6: chained vector/map operator= and return (v = makeVec())
        \\    if (M.testChainedVecAssign() != 3 + 9 + 15 + 2) return error.Defect6Vec;
        \\    if (M.testChainedMapAssign() != 176) return error.Defect6Map;
        \\
        \\    // Defect 7: vec.emplace_back() lvalue mutation & reference binding
        \\    if (M.testEmplaceBackLvalue() != 17) return error.Defect7Emplace;
        \\
        \\    // Defect 8: saturated_cast clamping + checked_cast(bool/enum/CheckedNumeric)
        \\    // 0 + 255 + 42 + 1 + 2 + 7 = 307
        \\    if (M.testSafeCasts() != 307) return error.Defect8SafeCasts;
        \\
        \\    // Defect 9: ptr < new_array, (cond ? p1 : p2) + 1, (p = getPtr()) + 1
        \\    // cmp(1) + g_arr[1](20) + g_arr[2](30) + g_arr[3](40) = 91
        \\    if (M.testPtrOps(true) != 91) return error.Defect9PtrOps;
        \\
        \\    // Defect 10: int const *const
        \\    const cv: i32 = 77;
        \\    if (M.readConstPtr(&cv) != 77) return error.Defect10ConstPtr;
        \\
        \\    // Defect 11: mutable field in ctor/dtor/const/non-const
        \\    if (M.testMutableField() != 12) return error.Defect11Mutable;
        \\
        \\    // Defect 13: std::unique_ptr<int>(nullptr)
        \\    if (!M.testNullUniquePtr()) return error.Defect13UniqueNull;
        \\
        \\    // Defect 14: switch(u32) with signed enum cases
        \\    if (M.testSwitchSignedEnum(1) != 11 or M.testSwitchSignedEnum(2) != 20) return error.Defect14Switch;
        \\
        \\    // Defect 16: pointer vector alias + set alias + span == vec
        \\    if (M.testStlAliasesAndSpanVecEq(null) != 2) return error.Defect16Aliases;
        \\
        \\    // Defect 18: custom namespace MaybeOwned + (*it).second
        \\    var mv_in: i32 = 7;
        \\    if (M.testMaybeOwnedAndMapDeref(&mv_in) != 40) return error.Defect18MaybeOwned;
        \\}
        \\
        ,
    });

    const emit_bin_flag = try std.fmt.allocPrint(allocator, "-femit-bin={s}", .{exe_path});
    defer allocator.free(emit_bin_flag);
    const build_r = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-exe", "-lc", emit_bin_flag, runner_path },
    });
    defer allocator.free(build_r.stdout);
    defer allocator.free(build_r.stderr);
    if (build_r.term != .exited or build_r.term.exited != 0) {
        std.debug.print("wave3 r1 build-exe failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            build_r.stderr,
        });
        return error.ZigBuildFailed;
    }

    const run_r = try std.process.run(allocator, io, .{
        .argv = &.{exe_path},
    });
    defer allocator.free(run_r.stdout);
    defer allocator.free(run_r.stderr);
    if (run_r.term != .exited or run_r.term.exited != 0) {
        std.debug.print("wave3 r1 runtime failed! stdout={s} stderr={s}\n", .{ run_r.stdout, run_r.stderr });
        return error.RuntimeCheckFailed;
    }
}

test "zest-p9p wave3 r2: Neon R2 3 edge cases (deep sema + runtime)" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/w3_r2.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_path = try std.fmt.allocPrint(allocator, "{s}/w3_r2.zig", .{work_dir});
    defer allocator.free(zig_path);
    const runner_path = try std.fmt.allocPrint(allocator, "{s}/w3_r2_runner.zig", .{work_dir});
    defer allocator.free(runner_path);
    const exe_path = try std.fmt.allocPrint(allocator, "{s}/w3_r2_runner", .{work_dir});
    defer allocator.free(exe_path);

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = cpp_path,
        .data =
        \\#include <cstddef>
        \\#include <map>
        \\#include <optional>
        \\#include <string>
        \\
        \\// --- R2-1: std::string / std::wstring operator= lvalue + prvalue .empty ---
        \\std::string makeStr(const char* s) { return std::string(s); }
        \\std::string retAssignedStr() {
        \\    std::string s = "old";
        \\    return (s = makeStr("fresh"));
        \\}
        \\int testStringAssignOps() {
        \\    std::string a = "init";
        \\    std::string b = "init2";
        \\    a = (b = "hi");
        \\    size_t sz1 = a.size() + b.size(); // 2 + 2 = 4
        \\    a = (b = makeStr("world"));
        \\    size_t sz2 = a.size() + b.size(); // 5 + 5 = 10
        \\    size_t sz3 = (a = "abcdef").size(); // 6
        \\    a = std::string();
        \\    size_t sz4 = a.size(); // 0
        \\    std::string c = retAssignedStr();
        \\    size_t sz5 = c.size(); // 5
        \\    std::wstring wa = L"x";
        \\    std::wstring wb = L"y";
        \\    wa = (wb = L"ok");
        \\    size_t sz6 = wa.size() + wb.size(); // 2 + 2 = 4
        \\    wa = std::wstring();
        \\    size_t sz7 = wa.size(); // 0
        \\    return static_cast<int>(sz1 + sz2 + sz3 + sz4 + sz5 + sz6 + sz7); // 29
        \\}
        \\
        \\// --- R2-2: IntegralToBoolean with named enum source (enum : bool & unscoped) ---
        \\enum class FlagBool : bool { kNo = false, kYes = true };
        \\enum UnscopedBool : bool { kOff = false, kOn = true };
        \\int testEnumToBool(FlagBool f, UnscopedBool u) {
        \\    bool bf = static_cast<bool>(f);
        \\    int r = bf ? 10 : 0;
        \\    if (u) r += 1;
        \\    return r;
        \\}
        \\
        \\// --- R2-3: ReturnStmt assignment splitting on map[i++] and parenthesized (*p++) ---
        \\int retMapSubscriptInc(std::map<int, int>& m, int& idx) {
        \\    return m[idx++] = 42;
        \\}
        \\struct ParenCursor {
        \\    int* p;
        \\    int writeParen() { return (*p++) = 99; }
        \\};
        \\struct OptCursor {
        \\    std::optional<int>* p;
        \\    std::optional<int> writeOpt() { return (*p++) = 7; }
        \\};
        \\int testReturnAssignEdgeCases() {
        \\    std::map<int, int> m;
        \\    int idx = 0;
        \\    int v1 = retMapSubscriptInc(m, idx); // idx must become 1 (NOT 2!), m[0] == 42
        \\    int arr[3] = {1, 2, 3};
        \\    ParenCursor pc{arr};
        \\    int v2 = pc.writeParen(); // arr[0] == 99, pc.p == &arr[1]
        \\    int step1 = static_cast<int>(pc.p - arr); // must be 1 (NOT 2!)
        \\    std::optional<int> oarr[2] = {std::nullopt, std::nullopt};
        \\    OptCursor oc{oarr};
        \\    auto v3 = oc.writeOpt();
        \\    int step2 = static_cast<int>(oc.p - oarr); // must be 1 (NOT 2!)
        \\    return v1 + m[0] + idx * 1000 + v2 + arr[0] + step1 * 10000 +
        \\           v3.value_or(0) + oarr[0].value_or(0) + step2 * 100000;
        \\}
        \\
        ,
    });

    const json_out = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", work_dir },
    });
    defer allocator.free(json_out);

    const res = try CppTranslator.translateJson(allocator, json_out, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer res.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), res.parse_error_count);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_path, .data = res.zig_source });
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = runner_path,
        .data =
        \\const M = @import("w3_r2.zig");
        \\
        \\pub fn main() !void {
        \\    // R2-1: std::string / std::wstring operator= lvalue & .empty
        \\    if (M.testStringAssignOps() != 29) return error.R2StringAssign;
        \\
        \\    // R2-2: IntegralToBoolean named enum source
        \\    if (M.testEnumToBool(.k_yes, .k_on) != 11) return error.R2EnumBoolBoth;
        \\    if (M.testEnumToBool(.k_yes, .k_off) != 10) return error.R2EnumBoolScoped;
        \\    if (M.testEnumToBool(.k_no, .k_on) != 1) return error.R2EnumBoolUnscoped;
        \\    if (M.testEnumToBool(.k_no, .k_off) != 0) return error.R2EnumBoolZero;
        \\
        \\    // R2-3: ReturnStmt map[idx++] = 42 and (*p++) = 99 / (*op++) = 7 (single eval!)
        \\    // 42 + 42 + 1000 + 99 + 99 + 10000 + 7 + 7 + 100000 = 111296
        \\    if (M.testReturnAssignEdgeCases() != 111296) return error.R2ReturnAssign;
        \\}
        \\
        ,
    });

    const emit_bin_flag = try std.fmt.allocPrint(allocator, "-femit-bin={s}", .{exe_path});
    defer allocator.free(emit_bin_flag);
    const build_r = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-exe", "-lc", emit_bin_flag, runner_path },
    });
    defer allocator.free(build_r.stdout);
    defer allocator.free(build_r.stderr);
    if (build_r.term != .exited or build_r.term.exited != 0) {
        std.debug.print("wave3 r2 build-exe failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            build_r.stderr,
        });
        return error.ZigBuildFailed;
    }

    const run_r = try std.process.run(allocator, io, .{
        .argv = &.{exe_path},
    });
    defer allocator.free(run_r.stdout);
    defer allocator.free(run_r.stderr);
    if (run_r.term != .exited or run_r.term.exited != 0) {
        std.debug.print("wave3 r2 runtime failed! stdout={s} stderr={s}\n", .{ run_r.stdout, run_r.stderr });
        return error.RuntimeCheckFailed;
    }
}

test "zest-p9p wave4 batch1: ast-check 100%, abstract vtables, cross-type/rvalue operator=, overload/desugar stubs" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const hdr_path = try std.fmt.allocPrint(allocator, "{s}/w4_b1_ext.h", .{work_dir});
    defer allocator.free(hdr_path);
    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/w4_b1.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_path = try std.fmt.allocPrint(allocator, "{s}/w4_b1.zig", .{work_dir});
    defer allocator.free(zig_path);
    const runner_path = try std.fmt.allocPrint(allocator, "{s}/w4_b1_runner.zig", .{work_dir});
    defer allocator.free(runner_path);
    const exe_path = try std.fmt.allocPrint(allocator, "{s}/w4_b1_runner", .{work_dir});
    defer allocator.free(exe_path);

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = hdr_path,
        .data =
        \\#pragma once
        \\#include <cstddef>
        \\#include <cstdint>
        \\
        \\// 1a. External class template explicitly instantiated in the .cpp TU.
        \\namespace extns {
        \\template <typename T>
        \\class ViewTpl {
        \\ public:
        \\  using UnsignedType = unsigned int;
        \\  using CharType = T;
        \\  ViewTpl(const T* p) : ptr_(p) {}
        \\  ViewTpl<T> Substr(size_t off) const { return ViewTpl<T>(ptr_ + off); }
        \\  const UnsignedType& operator[](size_t i) const;
        \\  const CharType* c_str() const;
        \\ private:
        \\  const T* ptr_;
        \\};
        \\using WideView = ViewTpl<int>;
        \\}  // namespace extns
        \\
        \\// 1b. Nested external namespace returning enclosing-namespace pointer type
        \\// while a file-scope alias also uses the bare type name.
        \\namespace outer {
        \\class Info {};
        \\namespace inner {
        \\Info* makeInfo(int x);
        \\}  // namespace inner
        \\}  // namespace outer
        \\using outer::Info;
        \\
        \\// 1c. Rvalue operator= (AssertHelper-like) & cross-type operator= (Mat=MatExpr, Str="lit")
        \\struct Msg { int code; };
        \\struct AssertHelper {
        \\  int line;
        \\  AssertHelper(int l) : line(l) {}
        \\  void operator=(const Msg& m) const;
        \\};
        \\struct ExtExpr { int tag; };
        \\struct ExtMat {
        \\  int rows;
        \\  ExtMat& operator=(const ExtExpr& e);
        \\};
        \\ExtExpr makeExpr(int v);
        \\struct ExtStr {
        \\  ExtStr& operator=(const char* s);
        \\};
        \\
        \\// 1e. Overloaded / template external functions & desugared alias return types
        \\struct Item { int k; int v; };
        \\using BorrowedIter = const Item*;
        \\BorrowedIter findItem(const Item* arr, int key);
        \\template <typename A, typename B>
        \\using PromoteT = double;
        \\PromoteT<float, int> extPow(float a, int b);
        \\struct BoxA { int a; };
        \\struct BoxB { int b; };
        \\template <typename T, typename... Args>
        \\T* extMake(Args... args);
        \\int extOverload(int a, int b, int c);
        \\struct DualVar { int tag; };
        \\template <typename T>
        \\T& extGet(DualVar& v);
        \\
        ,
    });

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = cpp_path,
        .data =
        \\#include "w4_b1_ext.h"
        \\
        \\// Explicit template instantiation (ClassTemplateSpecializationDecl at top level)
        \\template class extns::ViewTpl<int>;
        \\
        \\// Use ViewTpl + WideView + UnsignedType + CharType
        \\int useView(extns::WideView v) {
        \\    auto sub = v.Substr(1);
        \\    if (sub[0] < 256) return static_cast<int>(sub[0]);
        \\    return sub.c_str() ? 1 : 0;
        \\}
        \\
        \\// Use nested external namespace returning enclosing-namespace pointer
        \\Info* getOuterInfo(int x) {
        \\    return outer::inner::makeInfo(x);
        \\}
        \\
        \\// Use rvalue operator= (both statement and void-return) & cross-type operator=
        \\void triggerHelper(bool cond) {
        \\    if (cond) {
        \\        return AssertHelper(10) = Msg{1};
        \\    }
        \\    AssertHelper(20) = Msg{2};
        \\}
        \\void useCrossAssign() {
        \\    ExtMat m;
        \\    m = makeExpr(5);
        \\    ExtStr s;
        \\    s = "hello";
        \\}
        \\
        \\// Use overloaded external functions & desugared return types
        \\int extOverload(int a) {
        \\    return extOverload(a, a + 1, a + 2);
        \\}
        \\int useExternalTemplates(const Item* items, DualVar& dv) {
        \\    const Item* it = findItem(items, 7);
        \\    double d = 1.0 - extPow(2.0f, 3);
        \\    BoxA* a = extMake<BoxA>(1);
        \\    BoxB* b = extMake<BoxB>(1, 2);
        \\    int& iv = extGet<int>(dv);
        \\    double& fv = extGet<double>(dv);
        \\    return (it ? it->v : 0) + static_cast<int>(d) + (a ? a->a : 0) + (b ? b->b : 0) + iv + static_cast<int>(fv);
        \\}
        \\
        \\// 1d. Multi-level abstract VTable hierarchy:
        \\// IWrite (pure virtual) <- IArchive (still abstract!) <- ConcreteWriter (concrete!)
        \\class IWrite {
        \\ public:
        \\  virtual ~IWrite() = default;
        \\  virtual int Write(int n) = 0;
        \\};
        \\class IArchive : public IWrite {
        \\ public:
        \\  virtual int CurrentOffset() const = 0;
        \\};
        \\class ConcreteWriter : public IArchive {
        \\ public:
        \\  int total = 0;
        \\  int Write(int n) override {
        \\    total += n;
        \\    return total;
        \\  }
        \\  int CurrentOffset() const override { return total; }
        \\};
        \\int runConcreteWriter() {
        \\    ConcreteWriter w;
        \\    w.total = 0;
        \\    IWrite& iface = w;
        \\    int a = iface.Write(10);
        \\    int b = iface.Write(32);
        \\    return a + b; // 10 + 42 = 52
        \\}
        \\
        ,
    });

    const json_out = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", work_dir },
    });
    defer allocator.free(json_out);

    const res = try CppTranslator.translateJson(allocator, json_out, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer res.deinit(allocator);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_path, .data = res.zig_source });
    const sema_path = try std.fmt.allocPrint(allocator, "{s}/w4_b1_sema.zig", .{work_dir});
    defer allocator.free(sema_path);
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = sema_path,
        .data =
        \\const m = @import("w4_b1.zig");
        \\fn forceSema(comptime T: type) void {
        \\    switch (@typeInfo(T)) {
        \\        .@"struct" => |s| inline for (s.decl_names) |dname| {
        \\            const v = @field(T, dname);
        \\            if (@TypeOf(v) == type) forceSema(v) else _ = &v;
        \\        },
        \\        else => {},
        \\    }
        \\}
        \\comptime {
        \\    forceSema(m);
        \\}
        \\
        ,
    });
    const sema_r = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-obj", "-fno-emit-bin", "-lc", sema_path },
    });
    defer allocator.free(sema_r.stdout);
    defer allocator.free(sema_r.stderr);
    if (sema_r.term != .exited or sema_r.term.exited != 0) {
        std.debug.print("wave4 batch1 deep sema failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            sema_r.stderr,
        });
        return error.ZigBuildFailed;
    }

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = runner_path,
        .data =
        \\const std = @import("std");
        \\const m = @import("w4_b1.zig");
        \\pub fn main() void {
        \\    if (m.runConcreteWriter() != 52) std.process.exit(1);
        \\}
        \\
        ,
    });

    const emit_bin_flag = try std.fmt.allocPrint(allocator, "-femit-bin={s}", .{exe_path});
    defer allocator.free(emit_bin_flag);
    const build_r = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-exe", "-lc", emit_bin_flag, runner_path },
    });
    defer allocator.free(build_r.stdout);
    defer allocator.free(build_r.stderr);
    if (build_r.term != .exited or build_r.term.exited != 0) {
        std.debug.print("wave4 batch1 build-exe failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            build_r.stderr,
        });
        return error.ZigBuildFailed;
    }

    const run_r = try std.process.run(allocator, io, .{
        .argv = &.{exe_path},
    });
    defer allocator.free(run_r.stdout);
    defer allocator.free(run_r.stderr);
    if (run_r.term != .exited or run_r.term.exited != 0) {
        std.debug.print("wave4 batch1 runtime failed! stdout={s} stderr={s}\n", .{ run_r.stdout, run_r.stderr });
        return error.RuntimeCheckFailed;
    }
}

test "zest-p9p wave4 batch2: template ops/div, ext template ret param, null-to-ptr, anon unions, bitset, alignCast" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const hdr_path = try std.fmt.allocPrint(allocator, "{s}/w4_b2_ext.h", .{work_dir});
    defer allocator.free(hdr_path);
    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/w4_b2.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_path = try std.fmt.allocPrint(allocator, "{s}/w4_b2.zig", .{work_dir});
    defer allocator.free(zig_path);
    const sema_path = try std.fmt.allocPrint(allocator, "{s}/w4_b2_sema.zig", .{work_dir});
    defer allocator.free(sema_path);
    const runner_path = try std.fmt.allocPrint(allocator, "{s}/w4_b2_runner.zig", .{work_dir});
    defer allocator.free(runner_path);
    const exe_path = try std.fmt.allocPrint(allocator, "{s}/w4_b2_runner", .{work_dir});
    defer allocator.free(exe_path);

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = hdr_path,
        .data =
        \\#pragma once
        \\#include <cstdint>
        \\#include <cstddef>
        \\#include <bitset>
        \\
        \\// 2a. External enum : bool + external enum flags
        \\struct ExtClip {
        \\  enum class ClipType : bool { kRect = false, kMask = true };
        \\  ClipType GetType() const;
        \\};
        \\enum MemFlag { FLAG_A = 1, FLAG_B = 2 };
        \\inline MemFlag operator&(MemFlag a, MemFlag b) { return static_cast<MemFlag>(int(a) & int(b)); }
        \\inline bool operator!(MemFlag a) { return int(a) == 0; }
        \\
        \\// 2b. External class template instantiated with TWO element types (int8_t and float)
        \\template <typename T>
        \\class ExtGrid2D {
        \\ public:
        \\  T* operator[](int y);
        \\  const T* operator[](int y) const;
        \\  int dim1() const;
        \\};
        \\
        \\// 2c. Struct with function-pointer field
        \\struct SimdDispatch {
        \\  typedef void (*DotFn)(int, const double*);
        \\  DotFn dotFn;
        \\};
        \\
        \\// 2d. External struct containing an anonymous union field
        \\struct ExtSeg {
        \\  union {
        \\    struct {
        \\      uint8_t type : 6;
        \\      uint8_t deferred : 1;
        \\    } s;
        \\    uint8_t c;
        \\  } flags_;
        \\};
        \\
        \\// 2e. External string class + external list for reinterpret_cast<T*>(&m)
        \\struct ExtByteStr {
        \\  const char* c_str() const;
        \\};
        \\inline bool operator==(const ExtByteStr& a, const char* b);
        \\struct ExtBlobList {
        \\  void assignSub(int x);
        \\};
        \\
        ,
    });

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = cpp_path,
        .data =
        \\#include "w4_b2_ext.h"
        \\#include <algorithm>
        \\#include <memory>
        \\#include <span>
        \\#include <vector>
        \\
        \\// 2a. Template arithmetic, unary neg, signed/float division, and static_cast<double>
        \\template <typename Tp>
        \\struct Box2 {
        \\  Tp w, h;
        \\  Box2 conj() const { return Box2{w, -h}; }
        \\  Tp addDims() const { return w + h; }
        \\  Tp halfW() const { return w / h; }
        \\  double ratio() const { return static_cast<double>(w) / h; }
        \\};
        \\int runTemplateOps() {
        \\  Box2<int> bi{10, 3};
        \\  Box2<double> bd{9.0, 2.0};
        \\  auto ci = bi.conj();
        \\  int r1 = ci.h; // -3
        \\  int r2 = bi.addDims(); // 13
        \\  int r3 = bi.halfW(); // 3
        \\  int r4 = static_cast<int>(bd.ratio() * 10.0); // 45
        \\  return r1 + r2 + r3 + r4; // 58
        \\}
        \\
        \\// 2a. bool |= bool, enum !, bool-enum compare, std::ranges::fill(span<u8>, int)
        \\bool runBoolOrAssign(bool a, bool b) {
        \\  a |= b;
        \\  return a;
        \\}
        \\bool checkClipAndFlag(const ExtClip* clip, MemFlag f) {
        \\  if (!(f & FLAG_A)) return false;
        \\  return clip && clip->GetType() != ExtClip::ClipType::kRect;
        \\}
        \\void fillBytesFromInt(std::span<uint8_t> dst, int v) {
        \\  std::ranges::fill(dst, v);
        \\}
        \\
        \\// 2b. ExtGrid2D<int8_t> vs ExtGrid2D<float> + DerivedToBase on external template
        \\struct TransposedGrid : public ExtGrid2D<double> {
        \\  int tag;
        \\};
        \\float readGrid(ExtGrid2D<int8_t>& gi, ExtGrid2D<float>& gf, const TransposedGrid& tg, int t) {
        \\  const int8_t* p8 = gi[t];
        \\  const float* pf = gf[t];
        \\  const double* pd = tg[t];
        \\  return static_cast<float>(p8[0]) + pf[0] + static_cast<float>(pd[0]);
        \\}
        \\
        \\// 2c. NullToPointer (0 -> null in fn-ptr table), unique_ptr::reset(), nullable fn-ptr field call
        \\typedef int (*OpFn)(int);
        \\static int incFn(int x) { return x + 1; }
        \\OpFn getOpFn(int idx) {
        \\  static OpFn tab[] = { incFn, 0 };
        \\  return tab[idx];
        \\}
        \\struct Node { int v; };
        \\void resetUnique(std::unique_ptr<Node>& p) {
        \\  p.reset();
        \\}
        \\void callFnField(const SimdDispatch* d, const double* x) {
        \\  if (d && d->dotFn) d->dotFn(4, x);
        \\}
        \\
        \\// 2d. External anon union field access + User anon union field access
        \\int readExtSeg(const ExtSeg* seg) {
        \\  if (seg && seg->flags_.s.type == 3) return seg->flags_.c;
        \\  return 0;
        \\}
        \\struct ObjInfo {
        \\  int kind;
        \\  union {
        \\    long pos;
        \\    struct {
        \\      int obj_num;
        \\      int obj_idx;
        \\    } archive;
        \\  };
        \\};
        \\int runAnonUnion() {
        \\  ObjInfo info;
        \\  info.kind = 1;
        \\  info.archive.obj_num = 12;
        \\  info.archive.obj_idx = 30;
        \\  return info.archive.obj_num + info.archive.obj_idx; // 42
        \\}
        \\
        \\// 2e. bitset<16>::operator[], reinterpret_cast<T*>(&field)->m(), DerivedToBase nullable ptr,
        \\//     ConditionalOperator (?*const double vs vec.data())
        \\struct WordFlags {
        \\  std::bitset<16> flags;
        \\  ExtBlobList blobs;
        \\  bool getFlag(int idx) const { return flags[idx]; }
        \\  bool checkMut(int idx) {
        \\    (reinterpret_cast<ExtBlobList*>(&blobs))->assignSub(idx);
        \\    return flags[idx];
        \\  }
        \\};
        \\struct HolderBase { int id; int getId() const { return id; } };
        \\struct HolderSub : public HolderBase { int extra; };
        \\int callBaseThroughOpt(std::unique_ptr<HolderSub> p) {
        \\  if (!p) return -1;
        \\  return p->getId();
        \\}
        \\const double* pickRow(const ExtGrid2D<double>& g, const std::vector<double>& fallback, int r) {
        \\  const double* p = r >= 0 ? g[r] : fallback.data();
        \\  return p;
        \\}
        \\
        ,
    });

    const json_out = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", work_dir },
    });
    defer allocator.free(json_out);

    const res = try CppTranslator.translateJson(allocator, json_out, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer res.deinit(allocator);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_path, .data = res.zig_source });
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = sema_path,
        .data =
        \\const m = @import("w4_b2.zig");
        \\fn forceSema(comptime T: type) void {
        \\    switch (@typeInfo(T)) {
        \\        .@"struct" => |s| inline for (s.decl_names) |dname| {
        \\            const v = @field(T, dname);
        \\            if (@TypeOf(v) == type) forceSema(v) else _ = &v;
        \\        },
        \\        else => {},
        \\    }
        \\}
        \\comptime {
        \\    forceSema(m);
        \\}
        \\
        ,
    });
    const sema_r = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-obj", "-fno-emit-bin", "-lc", sema_path },
    });
    defer allocator.free(sema_r.stdout);
    defer allocator.free(sema_r.stderr);
    if (sema_r.term != .exited or sema_r.term.exited != 0) {
        std.debug.print("wave4 batch2 deep sema failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            sema_r.stderr,
        });
        return error.ZigBuildFailed;
    }

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = runner_path,
        .data =
        \\const std = @import("std");
        \\const m = @import("w4_b2.zig");
        \\pub fn main() void {
        \\    if (m.runTemplateOps() != 58) std.process.exit(1);
        \\    if (!m.runBoolOrAssign(false, true)) std.process.exit(2);
        \\    if (m.runBoolOrAssign(false, false)) std.process.exit(3);
        \\    if (m.runAnonUnion() != 42) std.process.exit(4);
        \\    if (m.getOpFn(1) != null) std.process.exit(5);
        \\    if (m.getOpFn(0).?(41) != 42) std.process.exit(6);
        \\}
        \\
        ,
    });

    const emit_bin_flag = try std.fmt.allocPrint(allocator, "-femit-bin={s}", .{exe_path});
    defer allocator.free(emit_bin_flag);
    const build_r = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-exe", "-lc", emit_bin_flag, runner_path },
    });
    defer allocator.free(build_r.stdout);
    defer allocator.free(build_r.stderr);
    if (build_r.term != .exited or build_r.term.exited != 0) {
        std.debug.print("wave4 batch2 build-exe failed!\n--- STDERR ---\n{s}\n", .{build_r.stderr});
        return error.ZigBuildFailed;
    }

    const run_r = try std.process.run(allocator, io, .{
        .argv = &.{exe_path},
    });
    defer allocator.free(run_r.stdout);
    defer allocator.free(run_r.stderr);
    if (run_r.term != .exited or run_r.term.exited != 0) {
        std.debug.print("wave4 batch2 runtime failed! stdout={s} stderr={s}\n", .{ run_r.stdout, run_r.stderr });
        return error.RuntimeCheckFailed;
    }
}

test "zest-p9p wave4 batch3: 100% ast-check, ctor overloads/this, containers, init-list, ptr coercions" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const hdr_path = try std.fmt.allocPrint(allocator, "{s}/w4_b3_ext.h", .{work_dir});
    defer allocator.free(hdr_path);
    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/w4_b3.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_path = try std.fmt.allocPrint(allocator, "{s}/w4_b3.zig", .{work_dir});
    defer allocator.free(zig_path);
    const sema_path = try std.fmt.allocPrint(allocator, "{s}/w4_b3_sema.zig", .{work_dir});
    defer allocator.free(sema_path);
    const runner_path = try std.fmt.allocPrint(allocator, "{s}/w4_b3_runner.zig", .{work_dir});
    defer allocator.free(runner_path);
    const exe_path = try std.fmt.allocPrint(allocator, "{s}/w4_b3_runner", .{work_dir});
    defer allocator.free(exe_path);

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = hdr_path,
        .data =
        \\#pragma once
        \\#include <cstddef>
        \\#include <cstdint>
        \\#include <memory>
        \\
        \\// 3a. Nested external namespace templates returning enclosing-namespace types
        \\// while file-scope aliases also exist (must NOT trigger Zig `ambiguous reference`).
        \\namespace extg {
        \\struct AssertRes { int ok; };
        \\template <typename T>
        \\struct FixedBuf {
        \\  FixedBuf<T>& operator=(const FixedBuf<T>&);
        \\  FixedBuf<T>& operator=(int);
        \\};
        \\namespace detail {
        \\template <typename M>
        \\struct MatcherWrap {
        \\  AssertRes operator()(const char* s) const;
        \\};
        \\}  // namespace detail
        \\}  // namespace extg
        \\using extg::AssertRes;
        \\using extg::FixedBuf;
        \\
        \\// 3b. External struct initialized with positional InitListExpr
        \\struct ExtTraceLoc {
        \\  const char* file;
        \\  int line;
        \\  int flags;
        \\};
        \\
        \\// 3c. External hierarchy for converting unique_ptr<ExtBase>(unique_ptr<ExtDerived>)
        \\struct ExtStreamBase { virtual ~ExtStreamBase() = default; };
        \\struct ExtSpanStream : public ExtStreamBase {};
        \\std::unique_ptr<ExtSpanStream> makeSpanStream();
        \\
        \\// 3d. External free operator+ on external class template
        \\template <typename T>
        \\struct ExtClamped {
        \\  T val;
        \\  ExtClamped(T v) : val(v) {}
        \\  T raw() const;
        \\};
        \\template <typename T>
        \\ExtClamped<T> operator+(ExtClamped<T> a, T b);
        \\
        \\// 3e. External struct with registrar method taking pointer to user class
        \\struct ExtDict {};
        \\
        ,
    });

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = cpp_path,
        .data =
        \\#include "w4_b3_ext.h"
        \\#include <set>
        \\#include <string>
        \\#include <utility>
        \\#include <vector>
        \\
        \\// 3a. Nested namespace template return qualification + vector<bool> assign + user template assign
        \\struct MyCtx { int x; };
        \\void useNestedExt(extg::FixedBuf<MyCtx>& fb, extg::detail::MatcherWrap<int>& mw) {
        \\  fb = 0;
        \\  AssertRes r = mw("ok");
        \\  (void)r;
        \\}
        \\template <typename T>
        \\struct Pt2 {
        \\  T x, y;
        \\};
        \\int runVecBoolAndPtAssign() {
        \\  std::vector<bool> vb(3, false);
        \\  vb[1] = true;
        \\  Pt2<int> a{1, 2};
        \\  Pt2<int> b{10, 20};
        \\  a = b;
        \\  return (vb[1] ? 100 : 0) + a.x + a.y; // 130
        \\}
        \\
        \\// 3b. Positional InitListExpr on external struct
        \\ExtTraceLoc makeTraceLoc() {
        \\  static ExtTraceLoc loc = { "file.cpp", 42, 1 };
        \\  return loc;
        \\}
        \\
        \\// 3c. Converting smart pointer ctor + CXXThisExpr in ctor + overloaded same-arity ctors
        \\struct Registrar {
        \\  std::vector<void*> items;
        \\  void registerPtr(void* p) { items.push_back(p); }
        \\};
        \\struct DualStream {
        \\  int kind;
        \\  std::vector<uint8_t> data;
        \\  DualStream(ExtStreamBase* f, int k) : kind(k) { (void)f; }
        \\  DualStream(std::vector<uint8_t> d, int k) : kind(k + 10), data(std::move(d)) {}
        \\  explicit DualStream(int k) : DualStream(std::vector<uint8_t>(), k) {}
        \\};
        \\struct SelfReg {
        \\  int id;
        \\  std::vector<SelfReg*> *list;
        \\  SelfReg(int i, std::vector<SelfReg*>* l) : id(i), list(l) {
        \\    l->push_back(this);
        \\  }
        \\};
        \\void takeBaseStream(std::unique_ptr<ExtStreamBase> s) { (void)s; }
        \\void callConvertingSmartPtr() {
        \\  takeBaseStream(makeSpanStream());
        \\}
        \\int runCtorOverload() {
        \\  DualStream ds(5);
        \\  return ds.kind; // 15 (init taking vector, NOT init taking ExtStreamBase*!)
        \\}
        \\
        \\// 3d. Defaulted move assignment with std::vector & unique_ptr + external free operator+
        \\struct MovePkg {
        \\  std::vector<uint8_t> bytes;
        \\  std::unique_ptr<ExtDict> dict;
        \\  MovePkg() = default;
        \\  MovePkg(MovePkg&&) noexcept = default;
        \\  MovePkg& operator=(MovePkg&&) noexcept = default;
        \\};
        \\long useExtClamped(long a, long b) {
        \\  ExtClamped<long> c(a);
        \\  return (c + b).raw();
        \\}
        \\
        \\// 3e. std::set init-list + insert().second, vector insert/erase/emplace_back,
        \\//     std::string::find, std::u16string range-for, typedef ptr indexing, negative ptr index
        \\struct PairRec {
        \\  int k;
        \\  size_t v;
        \\  PairRec(int kk, size_t vv) : k(kk), v(vv) {}
        \\};
        \\typedef bool* BoolMarker;
        \\void markAt(BoolMarker m, int idx) {
        \\  m[idx] = true;
        \\}
        \\struct ArrHolder {
        \\  int* p;
        \\  ArrHolder(int* ptr) : p(ptr) {}
        \\  int readAt(int i) const { return p[i]; }
        \\};
        \\int runContainersAndPtrs() {
        \\  std::set<int> s{10, 20};
        \\  bool ins1 = s.insert(20).second; // false
        \\  bool ins2 = s.insert(30).second; // true
        \\  std::vector<int> v;
        \\  v.push_back(1);
        \\  v.push_back(3);
        \\  v.insert(v.begin() + 1, 2); // [1, 2, 3]
        \\  v.erase(v.begin() + 0);     // [2, 3]
        \\  std::vector<PairRec> pv;
        \\  pv.emplace_back(7, 9);
        \\  std::string str = "hello_world";
        \\  size_t pos = str.find("world"); // 6
        \\  int arr[3] = {10, 20, 30};
        \\  int* mid = &arr[1];
        \\  mid[-1] = 11; // arr[0] = 11
        \\  ArrHolder ah(&arr[0]);
        \\  bool* bm = new bool[3];
        \\  bm[0] = false; bm[1] = false; bm[2] = false;
        \\  markAt(bm, 2);
        \\  int bm_ok = bm[2] ? 1 : 0;
        \\  delete[] bm;
        \\  return (ins1 ? 1000 : 0) + (ins2 ? 1 : 0) + v[0] + v[1] + pv[0].k +
        \\         static_cast<int>(pos) + ah.readAt(0) + bm_ok;
        \\  // 0 + 1 + 2 + 3 + 7 + 6 + 11 + 1 = 31
        \\}
        \\int sumU16(const std::u16string& u) {
        \\  int acc = 0;
        \\  for (char16_t ch : u) acc += static_cast<int>(ch);
        \\  return acc;
        \\}
        \\
        ,
    });

    const json_out = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", work_dir },
    });
    defer allocator.free(json_out);

    const res = try CppTranslator.translateJson(allocator, json_out, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer res.deinit(allocator);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_path, .data = res.zig_source });
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = sema_path,
        .data =
        \\const m = @import("w4_b3.zig");
        \\fn forceSema(comptime T: type) void {
        \\    switch (@typeInfo(T)) {
        \\        .@"struct" => |s| inline for (s.decl_names) |dname| {
        \\            const v = @field(T, dname);
        \\            if (@TypeOf(v) == type) forceSema(v) else _ = &v;
        \\        },
        \\        else => {},
        \\    }
        \\}
        \\comptime {
        \\    forceSema(m);
        \\}
        \\
        ,
    });
    const sema_r = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-obj", "-fno-emit-bin", "-lc", sema_path },
    });
    defer allocator.free(sema_r.stdout);
    defer allocator.free(sema_r.stderr);
    if (sema_r.term != .exited or sema_r.term.exited != 0) {
        std.debug.print("wave4 batch3 deep sema failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            sema_r.stderr,
        });
        return error.ZigBuildFailed;
    }

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = runner_path,
        .data =
        \\const std = @import("std");
        \\const m = @import("w4_b3.zig");
        \\pub fn main() void {
        \\    if (m.runVecBoolAndPtAssign() != 130) std.process.exit(1);
        \\    if (m.runCtorOverload() != 15) std.process.exit(2);
        \\    if (m.runContainersAndPtrs() != 31) std.process.exit(3);
        \\}
        \\
        ,
    });

    const emit_bin_flag = try std.fmt.allocPrint(allocator, "-femit-bin={s}", .{exe_path});
    defer allocator.free(emit_bin_flag);
    const build_r = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-exe", "-lc", emit_bin_flag, runner_path },
    });
    defer allocator.free(build_r.stdout);
    defer allocator.free(build_r.stderr);
    if (build_r.term != .exited or build_r.term.exited != 0) {
        std.debug.print("wave4 batch3 build-exe failed!\n--- STDERR ---\n{s}\n", .{build_r.stderr});
        return error.ZigBuildFailed;
    }

    const run_r = try std.process.run(allocator, io, .{
        .argv = &.{exe_path},
    });
    defer allocator.free(run_r.stdout);
    defer allocator.free(run_r.stderr);
    if (run_r.term != .exited or run_r.term.exited != 0) {
        std.debug.print("wave4 batch3 runtime failed! stdout={s} stderr={s}\n", .{ run_r.stdout, run_r.stderr });
        return error.RuntimeCheckFailed;
    }
}

test "zest-p9p wave4 batch4: dependent member this, pmf ref args, ext casts/enums/callbacks, STL vector+map iterators & sort, VTable smart ptrs" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const ext_h = try std.fmt.allocPrint(allocator, "{s}/w4_b4_ext.h", .{work_dir});
    defer allocator.free(ext_h);
    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/w4_b4.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_path = try std.fmt.allocPrint(allocator, "{s}/w4_b4.zig", .{work_dir});
    defer allocator.free(zig_path);
    const sema_path = try std.fmt.allocPrint(allocator, "{s}/w4_b4_sema.zig", .{work_dir});
    defer allocator.free(sema_path);
    const runner_path = try std.fmt.allocPrint(allocator, "{s}/w4_b4_run.zig", .{work_dir});
    defer allocator.free(runner_path);
    const exe_path = try std.fmt.allocPrint(allocator, "{s}/w4_b4_run", .{work_dir});
    defer allocator.free(exe_path);

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = ext_h,
        .data =
        \\#pragma once
        \\#include <cstddef>
        \\#include <cstdint>
        \\#include <memory>
        \\
        \\// 4c. External struct with pointer buffer field
        \\struct ExtBuf {
        \\  uint8_t* data;
        \\};
        \\
        \\// 4d. External class hierarchy for explicit DerivedToBase cast & pair emplace_back
        \\struct ExtObj {
        \\  virtual ~ExtObj() = default;
        \\  virtual const ExtObj* CloneIt() const;
        \\};
        \\struct ExtDictObj : public ExtObj {};
        \\struct ExtArrayObj {
        \\  const ExtDictObj* GetDictAt(size_t i) const;
        \\};
        \\
        \\// 4g. External template returning UnsignedType / CharType
        \\template <typename T>
        \\struct ExtView {
        \\  using CharType = T;
        \\  using UnsignedType = typename std::make_unsigned<T>::type;
        \\  size_t len() const;
        \\  const UnsignedType operator[](size_t i) const;
        \\  const CharType* c_str() const;
        \\};
        \\struct ExtStrHolder {
        \\  ExtView<char> word;
        \\};
        \\
        \\// 4h. External class with multi-arg ctor taking pointer-to-array
        \\struct ExtArrayIter {
        \\  ExtArrayIter(const ExtObj** arrs, uint8_t** ptrs, int n);
        \\  size_t count;
        \\};
        \\
        \\// 4j. extern "C" callback typedef, scoped enum in skipped header, template alias, external base
        \\extern "C" {
        \\  typedef struct ExtVec2_ { int x; int y; } ExtVec2;
        \\  typedef int (*ExtMoveCb)(const ExtVec2* to, void* user);
        \\  typedef struct ExtCbTable_ {
        \\    ExtMoveCb move_to;
        \\  } ExtCbTable;
        \\}
        \\namespace extns {
        \\  enum class ExtEnc : uint32_t {
        \\    kAlpha = 1,
        \\    kBeta = 2,
        \\  };
        \\}
        \\namespace extmath {
        \\  namespace detail {
        \\    template <typename T>
        \\    struct Clamped {
        \\      T v;
        \\      Clamped(T x) : v(x) {}
        \\      T raw() const;
        \\    };
        \\    template <typename T>
        \\    Clamped<T> operator+(Clamped<T> a, T b);
        \\  }
        \\  template <typename T>
        \\  using Clamped = detail::Clamped<T>;
        \\}
        \\struct ExtTestBase {
        \\  bool OpenDoc(const char* name);
        \\};
        \\struct ExtRegInfo {};
        \\ExtRegInfo* RegisterExtTest(const char* name);
        \\
        ,
    });

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = cpp_path,
        .data =
        \\#include "w4_b4_ext.h"
        \\#include <algorithm>
        \\#include <ios>
        \\#include <list>
        \\#include <map>
        \\#include <string>
        \\#include <utility>
        \\#include <vector>
        \\
        \\// 4a. CXXDependentScopeMemberExpr on template inheriting array (types.cpp pattern)
        \\template <typename T, int N>
        \\struct BaseVec {
        \\  T val[N];
        \\};
        \\template <typename T>
        \\struct Scalar4 : public BaseVec<T, 4> {
        \\  Scalar4() {
        \\    this->val[0] = this->val[1] = this->val[2] = this->val[3] = 0;
        \\  }
        \\  Scalar4(T v0, T v1, T v2, T v3) {
        \\    this->val[0] = v0;
        \\    this->val[1] = v1;
        \\    this->val[2] = v2;
        \\    this->val[3] = v3;
        \\  }
        \\};
        \\
        \\// 4b. Pointer-to-member-function call taking `const T&` (dict.cpp pattern)
        \\struct RefArg { int v; };
        \\struct PmfHost {
        \\  int (PmfHost::*cb_)(const RefArg&, int);
        \\  int impl(const RefArg& r, int k) { return r.v + k; }
        \\  PmfHost() : cb_(&PmfHost::impl) {}
        \\  int invoke(const RefArg& r, int k) { return (this->*cb_)(r, k); }
        \\};
        \\
        \\// 4c. Indexed-pointer assignment + typedef pointer from new[] + ++typedef_ptr + non-null indexed from ext ptr
        \\typedef uint64_t* EdgeArr;
        \\struct MatLike {
        \\  uint8_t* data;
        \\  void setFromExt(ExtBuf* b) { data = b->data; }
        \\  uint8_t at(int i) const { return data[i]; }
        \\};
        \\int useBufPtrs(const ExtBuf& b) {
        \\  EdgeArr ea = new uint64_t[2];
        \\  EdgeArr ep = ea;
        \\  *ep = 5;
        \\  ++ep;
        \\  *ep = 6;
        \\  int s = static_cast<int>(ea[0] + ea[1]);
        \\  delete[] ea;
        \\  const uint8_t* p = b.data;
        \\  return s + static_cast<int>(p[0]);
        \\}
        \\
        \\// Anonymous-namespace derived class inheriting external base field (ScanlineDecoder pattern)
        \\namespace {
        \\struct AnonDerived : public ExtBuf {
        \\  void setData(uint8_t* p) { data = p; }
        \\};
        \\}
        \\int useListEmplaceFront() {
        \\  std::list<std::pair<int, int>> lst;
        \\  lst.emplace_front(1, 20);
        \\  lst.emplace_front(2, 30);
        \\  return lst.front().second; // 30
        \\}
        \\
        \\// 4d. External DerivedToBase explicit cast + vector<pair<int, const ExtObj*>>::emplace_back
        \\const ExtObj* cloneDictAsObj(const ExtDictObj* dict) {
        \\  return static_cast<const ExtObj*>(dict)->CloneIt();
        \\}
        \\void pushDictPairs(const ExtArrayObj* arr, std::vector<std::pair<int, const ExtObj*>>& out) {
        \\  out.emplace_back(1, arr ? arr->GetDictAt(0) : nullptr);
        \\}
        \\
        \\// 4e. std::vector iterator loop, erase(it), std::sort (default & custom comparator)
        \\struct DescCmp {
        \\  bool operator()(int a, int b) const { return a > b; }
        \\};
        \\int runVecIterAndSort() {
        \\  std::vector<int> v{4, 1, 9, 2, 7};
        \\  for (auto it = v.begin(); it != v.end(); ++it) {
        \\    if (*it == 9) {
        \\      v.erase(it);
        \\      break;
        \\    }
        \\  }
        \\  std::sort(v.begin(), v.end()); // [1, 2, 4, 7]
        \\  int asc_score = v[0] * 10 + v[3]; // 17
        \\  std::sort(v.begin(), v.end(), DescCmp()); // [7, 4, 2, 1]
        \\  return asc_score * 10 + v[0]; // 177
        \\}
        \\
        \\// 4f. std::map iterators: begin, end, lower_bound, erase(it), erase(lo, hi), insert().first->second
        \\struct MapVal {
        \\  int score;
        \\  bool flag;
        \\};
        \\int runMapIters() {
        \\  std::map<uint32_t, MapVal> m;
        \\  auto r1 = m.insert({10u, MapVal{100, false}});
        \\  auto r2 = m.insert({10u, MapVal{999, true}}); // duplicate must not overwrite
        \\  int dup_score = r2.first->second.score; // 100
        \\  bool dup_ok = r1.second && !r2.second;
        \\  m.insert({20u, MapVal{200, false}});
        \\  m.insert({30u, MapVal{300, false}});
        \\  for (auto it = m.begin(); it != m.end(); ++it) {
        \\    if (it->first == 20u) {
        \\      it->second.flag = true;
        \\    }
        \\  }
        \\  auto it_flag = m.find(20u);
        \\  int flag_v = (it_flag != m.end() && it_flag->second.flag) ? 1 : 0;
        \\  m.erase(m.lower_bound(25u), m.end()); // removes 30u
        \\  int sz = static_cast<int>(m.size()); // 2
        \\  return dup_score + (dup_ok ? 10 : 0) + flag_v + sz; // 100 + 10 + 1 + 2 = 113
        \\}
        \\
        \\// 4g. Range-for over custom begin()/end() class + ExtView UnsignedType/c_str + std::end cmp
        \\struct HolderWithMap {
        \\  std::map<uint32_t, int> objs_;
        \\  using const_iterator = std::map<uint32_t, int>::const_iterator;
        \\  const_iterator begin() const { return objs_.begin(); }
        \\  const_iterator end() const { return objs_.end(); }
        \\  int sumAll() const {
        \\    int acc = 0;
        \\    for (const auto& kv : *this) {
        \\      acc += kv.second;
        \\    }
        \\    return acc;
        \\  }
        \\};
        \\struct TableEntry { int k; int v; };
        \\static const TableEntry kTable[] = {{1, 10}, {2, 20}};
        \\bool foundInTable(const TableEntry* p) {
        \\  return p != std::end(kTable);
        \\}
        \\uint8_t extractViewByte(ExtView<wchar_t> wv, ExtStrHolder& sh) {
        \\  const char* s = sh.word.c_str();
        \\  (void)s;
        \\  return static_cast<uint8_t>(wv[0]);
        \\}
        \\
        \\// 4h. External anytype ctor with fixed arrays + template functor operator() with indexed ptr
        \\size_t useExtArrayIter(const ExtObj* o) {
        \\  const ExtObj* arrs[2] = {o, nullptr};
        \\  uint8_t* ptrs[2] = {nullptr, nullptr};
        \\  ExtArrayIter it(arrs, ptrs, -1);
        \\  return it.count;
        \\}
        \\template <typename T>
        \\struct VecOp {
        \\  int operator()(const T* src, int n) const {
        \\    (void)src;
        \\    return n;
        \\  }
        \\};
        \\int runVecOp(const uint8_t* src0, int n) {
        \\  const uint8_t* p = src0;
        \\  int first = p[0];
        \\  VecOp<uint8_t> op;
        \\  return first + op(src0, n);
        \\}
        \\
        \\// 4i. Pure VTable interface in unique_ptr + class with non-virtual method + pure-virtuals
        \\struct DocHost {
        \\  struct PureExt {
        \\    virtual ~PureExt() = default;
        \\    virtual int GetTag() const = 0;
        \\  };
        \\  struct PageData {
        \\    void SetDoc(DocHost* d) { doc_ = d; }
        \\    virtual void Clear() = 0;
        \\    DocHost* doc_ = nullptr;
        \\  };
        \\  std::unique_ptr<PureExt> ext_;
        \\  std::unique_ptr<PageData> page_;
        \\  DocHost(std::unique_ptr<PageData> pd) : page_(std::move(pd)) {
        \\    if (page_) page_->SetDoc(this);
        \\  }
        \\  PureExt* GetExt() const { return ext_.get(); }
        \\  PageData* GetPage() const { return page_.get(); }
        \\};
        \\
        \\// 4j. extern "C" callback + forward-declared enum class + npos/ios::openmode +
        \\//     template alias + typedef'd external base + static runtime reg var
        \\extern "C" {
        \\  int MyMoveCb(const ExtVec2* to, void* user) {
        \\    (void)user;
        \\    return to ? to->x : 0;
        \\  }
        \\}
        \\ExtCbTable makeCbTable() {
        \\  ExtCbTable t;
        \\  t.move_to = &MyMoveCb;
        \\  return t;
        \\}
        \\namespace extns { enum class ExtEnc : uint32_t; }
        \\int mapEnc(extns::ExtEnc e) {
        \\  switch (e) {
        \\    case extns::ExtEnc::kAlpha: return 1;
        \\    case extns::ExtEnc::kBeta: return 2;
        \\  }
        \\  return 0;
        \\}
        \\extns::ExtEnc makeEnc(bool a) {
        \\  return a ? extns::ExtEnc::kAlpha : extns::ExtEnc::kBeta;
        \\}
        \\bool hasChar(const std::string& s, char c) {
        \\  auto mode = std::ios_base::in | std::ios_base::out;
        \\  (void)mode;
        \\  return s.find(c) != std::string::npos;
        \\}
        \\long addClampedAlias(long a, long b) {
        \\  extmath::Clamped<long> c(a);
        \\  return (c + b).raw();
        \\}
        \\using MyFixture = ExtTestBase;
        \\struct MyTestCase : public MyFixture {
        \\  bool run() { return OpenDoc("a.pdf"); }
        \\  static ExtRegInfo* reg_info_;
        \\};
        \\ExtRegInfo* MyTestCase::reg_info_ = RegisterExtTest("MyTestCase");
        \\
        \\int runBatch4Runtime() {
        \\  PmfHost ph;
        \\  RefArg ra{12};
        \\  int pmf_r = ph.invoke(ra, 8); // 20
        \\  std::string hs = "abcdef";
        \\  int find_r = (hasChar(hs, 'd') ? 10 : 0) + (hasChar(hs, 'z') ? 100 : 0); // 10
        \\  HolderWithMap hwm;
        \\  hwm.objs_[1] = 3;
        \\  hwm.objs_[2] = 4;
        \\  int hwm_r = hwm.sumAll(); // 7
        \\  return pmf_r + find_r + hwm_r + runVecIterAndSort() + runMapIters() + useListEmplaceFront();
        \\  // 20 + 10 + 7 + 177 + 113 + 30 = 357
        \\}
        \\
        ,
    });

    const json_out = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", work_dir },
    });
    defer allocator.free(json_out);

    const res = try CppTranslator.translateJson(allocator, json_out, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer res.deinit(allocator);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_path, .data = res.zig_source });
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = sema_path,
        .data =
        \\const m = @import("w4_b4.zig");
        \\fn forceSema(comptime T: type) void {
        \\    switch (@typeInfo(T)) {
        \\        .@"struct" => |s| inline for (s.decl_names) |dname| {
        \\            const ptr = &@field(T, dname);
        \\            if (@TypeOf(ptr.*) == type) forceSema(@field(T, dname));
        \\        },
        \\        else => {},
        \\    }
        \\}
        \\comptime {
        \\    forceSema(m);
        \\}
        \\
        ,
    });
    const sema_r = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-obj", "-fno-emit-bin", "-lc", sema_path },
    });
    defer allocator.free(sema_r.stdout);
    defer allocator.free(sema_r.stderr);
    if (sema_r.term != .exited or sema_r.term.exited != 0) {
        std.debug.print("wave4 batch4 deep sema failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            sema_r.stderr,
        });
        return error.ZigBuildFailed;
    }

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = runner_path,
        .data =
        \\const std = @import("std");
        \\const m = @import("w4_b4.zig");
        \\pub fn main() void {
        \\    if (m.runBatch4Runtime() != 357) std.process.exit(1);
        \\}
        \\
        ,
    });

    const emit_bin_flag = try std.fmt.allocPrint(allocator, "-femit-bin={s}", .{exe_path});
    defer allocator.free(emit_bin_flag);
    const build_r = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-exe", "-lc", emit_bin_flag, runner_path },
    });
    defer allocator.free(build_r.stdout);
    defer allocator.free(build_r.stderr);
    if (build_r.term != .exited or build_r.term.exited != 0) {
        std.debug.print("wave4 batch4 build-exe failed!\n--- STDERR ---\n{s}\n", .{build_r.stderr});
        return error.ZigBuildFailed;
    }

    const run_r = try std.process.run(allocator, io, .{
        .argv = &.{exe_path},
    });
    defer allocator.free(run_r.stdout);
    defer allocator.free(run_r.stderr);
    if (run_r.term != .exited or run_r.term.exited != 0) {
        std.debug.print("wave4 batch4 runtime failed! stdout={s} stderr={s}\n", .{ run_r.stdout, run_r.stderr });
        return error.RuntimeCheckFailed;
    }
}

test "wave4 neon R1 (1-8): HIGH findings TDD (template algebra & list emplace_back, set<string>, partial enum switch, bool compound assign, map iter/erase/lower_bound/insert, range-for, vec sort/erase, unique_ptr<VTableIface>)" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const ext_hdr_path = try std.fmt.allocPrint(allocator, "{s}/w4_r1_high_ext.h", .{work_dir});
    defer allocator.free(ext_hdr_path);
    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/w4_r1_high.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_path = try std.fmt.allocPrint(allocator, "{s}/w4_r1_high.zig", .{work_dir});
    defer allocator.free(zig_path);
    const sema_path = try std.fmt.allocPrint(allocator, "{s}/w4_r1_high_sema.zig", .{work_dir});
    defer allocator.free(sema_path);
    const runner_path = try std.fmt.allocPrint(allocator, "{s}/w4_r1_high_run.zig", .{work_dir});
    defer allocator.free(runner_path);
    const exe_path = try std.fmt.allocPrint(allocator, "{s}/w4_r1_high_exe", .{work_dir});
    defer allocator.free(exe_path);

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = ext_hdr_path,
        .data =
        \\#pragma once
        \\#include <cstdint>
        \\#include <type_traits>
        \\
        \\struct WideHolder {
        \\  using CharType = wchar_t;
        \\  const CharType* c_str() const { return nullptr; }
        \\};
        \\
        \\template <typename T>
        \\struct SpanLike {
        \\  using ElemAlias = T;
        \\  using UnsignedElem = std::make_unsigned_t<T>;
        \\  UnsignedElem frontUnsigned() const { return 0; }
        \\  const ElemAlias* c_str() const { return nullptr; }
        \\};
        \\
        \\struct NarrowStrDerived : public SpanLike<char> {};
        \\
        \\struct ExtPairLike {
        \\  int a;
        \\  int b;
        \\  ExtPairLike(int x, int y) : a(x), b(y) {}
        \\};
        \\
        \\enum class ExtFwdEnum : int;
        \\
        ,
    });

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = cpp_path,
        .data =
        \\#include <algorithm>
        \\#include <list>
        \\#include <map>
        \\#include <memory>
        \\#include <set>
        \\#include <string>
        \\#include <utility>
        \\#include <vector>
        \\#include "w4_r1_high_ext.h"
        \\
        \\// Finding 1: non-template WideHolder::c_str() -> ?[*:0]const i32,
        \\// template SpanLike<T>::frontUnsigned() -> @Int(.unsigned, @bitSizeOf(_P0)),
        \\// and std::list<ExtPairLike>::emplace_back(1, 2).
        \\const wchar_t* testWideHolder(const WideHolder& wh) {
        \\  return wh.c_str();
        \\}
        \\uint32_t testSpanLikeWide(const SpanLike<wchar_t>& sw, const SpanLike<char>& sb, const NarrowStrDerived& nd) {
        \\  uint8_t b = sb.frontUnsigned();
        \\  uint32_t w = sw.frontUnsigned();
        \\  const char* s1 = nd.c_str();
        \\  const wchar_t* s2 = sw.c_str();
        \\  (void)s1;
        \\  (void)s2;
        \\  return w + static_cast<uint32_t>(b);
        \\}
        \\void testListEmplaceBack() {
        \\  std::list<ExtPairLike> lst;
        \\  lst.emplace_back(1, 2);
        \\}
        \\
        \\// Finding 2: std::set<std::string> init-list, insert, duplicate check, erase, deinit.
        \\int testSetString() {
        \\  std::set<std::string> s{"alpha", "beta"};
        \\  std::string gamma = "gamma";
        \\  auto r1 = s.insert(gamma);
        \\  auto r2 = s.insert("alpha");
        \\  size_t removed = s.erase("beta");
        \\  int res = 0;
        \\  if (r1.second) res += 1;
        \\  if (!r2.second) res += 2;
        \\  if (removed == 1) res += 4;
        \\  if (s.size() == 2) res += 8;
        \\  if (s.contains("gamma") && !s.contains("beta")) res += 16;
        \\  return res; // 31
        \\}
        \\
        \\// Finding 3: partial enum switch (non-tail -> fallback runs; void -> post-switch runs;
        \\// tail switch on forward/non-exhaustive enum -> Deep Sema passes).
        \\enum class Color : int { Red = 0, Green = 1, Blue = 2 };
        \\int scoreColor(Color c) {
        \\  switch (c) {
        \\    case Color::Red: return 10;
        \\    case Color::Green: return 20;
        \\  }
        \\  return 0;
        \\}
        \\enum class Status : int { Ok = 0, Err = 1 };
        \\int maybeExit(Status st) {
        \\  int out = 0;
        \\  switch (st) {
        \\    case Status::Err: return -1;
        \\  }
        \\  out += 7;
        \\  return out;
        \\}
        \\int tailForwardSwitch(ExtFwdEnum e) {
        \\  switch (e) {
        \\    case static_cast<ExtFwdEnum>(0): return 1;
        \\    case static_cast<ExtFwdEnum>(1): return 2;
        \\  }
        \\}
        \\
        \\// Finding 4: bool |= / &= / ^= evaluates RHS unconditionally, LHS once, comparison RHS works.
        \\bool bumpCall(int* calls, bool ret) {
        \\  *calls += 1;
        \\  return ret;
        \\}
        \\int testBoolCompoundAssign() {
        \\  int calls = 0;
        \\  bool changed = true;
        \\  changed |= bumpCall(&calls, false);
        \\  bool ok = false;
        \\  ok &= bumpCall(&calls, true);
        \\  bool flags[3] = {false, false, false};
        \\  int idx = 0;
        \\  flags[idx++] |= true;
        \\  bool xflag = true;
        \\  int a = 5, b = 5;
        \\  xflag ^= (a == b); // true != true -> false
        \\  bool expr_res = false;
        \\  int branch_hit = 0;
        \\  if (expr_res |= bumpCall(&calls, true)) {
        \\    branch_hit = 1;
        \\  }
        \\  return calls * 100 + idx * 10 + (flags[0] ? 1 : 0) + (!xflag ? 2 : 0) + (branch_hit ? 4 : 0) + (changed && !ok ? 8 : 0);
        \\  // calls=3 (300) + idx=1 (10) + 1 + 2 + 4 + 8 = 325
        \\}
        \\
        \\// Finding 5: zest_map erase(ptr), ordered lower_bound iteration, 1-arg insert(pair),
        \\// (*it).second freshness after it->second write, enum lower_bound, eraseRange termination.
        \\struct MapNode { int id; };
        \\enum class MapKeyEnum : int { A = 1, B = 2, C = 3 };
        \\int testMapOps() {
        \\  // (a) erase(ptr) on std::map<MapNode*, int>
        \\  MapNode n1{1}, n2{2};
        \\  std::map<MapNode*, int> pm;
        \\  pm[&n1] = 10;
        \\  pm[&n2] = 20;
        \\  size_t pe = pm.erase(&n1);
        \\  int acc = static_cast<int>(pe) + static_cast<int>(pm.size()) * 10; // 1 + 10 = 11
        \\
        \\  // (b) ordered lower_bound iteration visiting 20 then 30 in order
        \\  std::map<int, int> im;
        \\  im[30] = 300;
        \\  im[10] = 100;
        \\  im[20] = 200;
        \\  int ord_check = 0;
        \\  int prev_k = 0;
        \\  for (auto it = im.lower_bound(20); it != im.end(); ++it) {
        \\    if (it->first > prev_k) ord_check = ord_check * 100 + it->first;
        \\    prev_k = it->first;
        \\  }
        \\  // ord_check == 2030
        \\
        \\  // (c) 1-arg insert(pair) returning {iter, bool}
        \\  auto p = std::make_pair(5, 50);
        \\  auto r = im.insert(p);
        \\  int ins_ok = (r.second && r.first->second == 50) ? 1 : 0;
        \\
        \\  // (d) it->second = 77; int v = (*it).second;
        \\  r.first->second = 77;
        \\  int live_v = (*r.first).second; // 77
        \\
        \\  // (e) enum key lower_bound
        \\  std::map<MapKeyEnum, int> em;
        \\  em[MapKeyEnum::C] = 30;
        \\  em[MapKeyEnum::A] = 10;
        \\  em[MapKeyEnum::B] = 20;
        \\  auto eit = em.lower_bound(MapKeyEnum::B);
        \\  int enum_v = eit->second; // 20
        \\
        \\  // (f) eraseRange terminates cleanly even when hi != end
        \\  auto lo = im.lower_bound(10);
        \\  auto hi = im.lower_bound(30);
        \\  im.erase(lo, hi); // removes 10 and 20; keeps 5 and 30
        \\  int rem_sz = static_cast<int>(im.size()); // 2
        \\
        \\  return acc + ord_check + ins_ok + live_v + enum_v + rem_sz;
        \\  // 11 + 2030 + 1 + 77 + 20 + 2 = 2141
        \\}
        \\
        \\// Finding 6: custom begin()/end() range-for evaluates range once & mutates via mutable ptr iter.
        \\struct MutBuf {
        \\  int data[3];
        \\  int* begin() { return &data[0]; }
        \\  int* end() {
        \\    int* p = &data[0];
        \\    p += 3;
        \\    return p;
        \\  }
        \\};
        \\MutBuf makeBufOnce(int* calls) {
        \\  *calls += 1;
        \\  MutBuf b;
        \\  b.data[0] = 1;
        \\  b.data[1] = 2;
        \\  b.data[2] = 3;
        \\  return b;
        \\}
        \\int testCustomRangeFor() {
        \\  int calls = 0;
        \\  int sum1 = 0;
        \\  for (int v : makeBufOnce(&calls)) {
        \\    sum1 += v;
        \\  }
        \\  MutBuf buf;
        \\  buf.data[0] = 10;
        \\  buf.data[1] = 20;
        \\  buf.data[2] = 30;
        \\  for (int& x : buf) {
        \\    x += 1;
        \\  }
        \\  return calls * 1000 + sum1 * 100 + buf.data[0] + buf.data[1] + buf.data[2];
        \\  // 1000 + 600 + 63 = 1663
        \\}
        \\
        \\// Finding 7: std::sort subrange, free-fn comparator (const Item&), Item::operator<(const Item&) const,
        \\// negative iterator offset v.end() + (-1), and it = v.erase(it).
        \\struct SortItem {
        \\  int key;
        \\  bool operator<(const SortItem& other) const { return key < other.key; }
        \\};
        \\bool cmpSortItemDesc(const SortItem& a, const SortItem& b) {
        \\  return a.key > b.key;
        \\}
        \\int testVecSortAndErase() {
        \\  // (a) subrange sort leaves tail untouched
        \\  std::vector<int> v = {30, 10, 20, 99, 5};
        \\  std::sort(v.begin(), v.begin() + 3);
        \\  // Expect: {10, 20, 30, 99, 5}
        \\  int sub_ok = (v[0] == 10 && v[1] == 20 && v[2] == 30 && v[3] == 99 && v[4] == 5) ? 1 : 0;
        \\
        \\  // (b) free-fn comparator taking const SortItem& and (c) operator<(const SortItem&) const
        \\  std::vector<SortItem> items;
        \\  items.push_back(SortItem{2});
        \\  items.push_back(SortItem{5});
        \\  items.push_back(SortItem{1});
        \\  std::sort(items.begin(), items.end());
        \\  int asc_ok = (items[0].key == 1 && items[1].key == 2 && items[2].key == 5) ? 2 : 0;
        \\  std::sort(items.begin(), items.end(), cmpSortItemDesc);
        \\  int desc_ok = (items[0].key == 5 && items[1].key == 2 && items[2].key == 1) ? 4 : 0;
        \\
        \\  // (d) negative iterator offset
        \\  auto last_it = v.end() + (-1);
        \\  int neg_val = *last_it; // 5
        \\
        \\  // (e) erase-in-loop `it = v.erase(it)`
        \\  for (auto it = v.begin(); it != v.end(); ) {
        \\    if (*it > 25) {
        \\      it = v.erase(it);
        \\    } else {
        \\      ++it;
        \\    }
        \\  }
        \\  // Remaining in v: {10, 20, 5} -> sum 35
        \\  int rem_sum = 0;
        \\  for (int x : v) rem_sum += x;
        \\  return sub_ok + asc_ok + desc_ok + neg_val * 10 + rem_sum * 100;
        \\  // 1 + 2 + 4 + 50 + 3500 = 3557
        \\}
        \\
        \\// Finding 8: std::unique_ptr<PureExt> from std::make_unique<ConcreteExt>(42)
        \\class PureExt {
        \\public:
        \\  virtual ~PureExt() = default;
        \\  virtual int GetTag() const = 0;
        \\};
        \\class ConcreteExt : public PureExt {
        \\public:
        \\  int tag_;
        \\  explicit ConcreteExt(int t) : tag_(t) {}
        \\  int GetTag() const override { return tag_; }
        \\};
        \\int testUniquePtrVTable() {
        \\  std::unique_ptr<PureExt> p = std::make_unique<ConcreteExt>(42);
        \\  return p->GetTag();
        \\}
        \\
        \\int runHighAll() {
        \\  int r2 = testSetString(); // 31
        \\  int r3 = scoreColor(Color::Blue) + scoreColor(Color::Red) + maybeExit(Status::Ok); // 0 + 10 + 7 = 17
        \\  int r4 = testBoolCompoundAssign(); // 325
        \\  int r5 = testMapOps(); // 2141
        \\  int r6 = testCustomRangeFor(); // 1663
        \\  int r7 = testVecSortAndErase(); // 3557
        \\  int r8 = testUniquePtrVTable(); // 42
        \\  return r2 + r3 + r4 + r5 + r6 + r7 + r8; // 7776
        \\}
        \\
        ,
    });

    const json_out = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", work_dir },
    });
    defer allocator.free(json_out);

    const res = try CppTranslator.translateJson(allocator, json_out, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer res.deinit(allocator);

    // Finding 1 assertions: WideHolder::c_str returns ?[*:0]const i32 (not u8),
    // SpanLike uses @Int(.unsigned, @bitSizeOf(_P0)).
    try testing.expect(std.mem.find(u8, res.zig_source, "@Int(.unsigned, @bitSizeOf(_P0))") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub fn c_str(self: anytype) ?[*:0]const i32") != null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_path, .data = res.zig_source });
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = sema_path,
        .data =
        \\const m = @import("w4_r1_high.zig");
        \\fn forceSema(comptime T: type) void {
        \\    switch (@typeInfo(T)) {
        \\        .@"struct" => |s| inline for (s.decl_names) |dname| {
        \\            const ptr = &@field(T, dname);
        \\            if (@TypeOf(ptr.*) == type) forceSema(@field(T, dname));
        \\        },
        \\        else => {},
        \\    }
        \\}
        \\comptime {
        \\    forceSema(m);
        \\}
        \\
        ,
    });
    const sema_r = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-obj", "-fno-emit-bin", "-lc", sema_path },
    });
    defer allocator.free(sema_r.stdout);
    defer allocator.free(sema_r.stderr);
    if (sema_r.term != .exited or sema_r.term.exited != 0) {
        std.debug.print("wave4 neon R1 (1-8) deep sema failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            sema_r.stderr,
        });
        return error.ZigBuildFailed;
    }

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = runner_path,
        .data =
        \\const std = @import("std");
        \\const m = @import("w4_r1_high.zig");
        \\pub fn main() void {
        \\    if (m.runHighAll() != 7776) std.process.exit(1);
        \\}
        \\
        ,
    });
    const emit_bin_flag = try std.fmt.allocPrint(allocator, "-femit-bin={s}", .{exe_path});
    defer allocator.free(emit_bin_flag);
    const build_r = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-exe", "-lc", emit_bin_flag, runner_path },
    });
    defer allocator.free(build_r.stdout);
    defer allocator.free(build_r.stderr);
    if (build_r.term != .exited or build_r.term.exited != 0) {
        std.debug.print("wave4 neon R1 (1-8) build-exe failed!\n--- STDERR ---\n{s}\n", .{build_r.stderr});
        return error.ZigBuildFailed;
    }
    const run_r = try std.process.run(allocator, io, .{
        .argv = &.{exe_path},
    });
    defer allocator.free(run_r.stdout);
    defer allocator.free(run_r.stderr);
    if (run_r.term != .exited or run_r.term.exited != 0) {
        std.debug.print("wave4 neon R1 (1-8) runtime failed! stdout={s} stderr={s}\n", .{ run_r.stdout, run_r.stderr });
        return error.RuntimeCheckFailed;
    }
}

test "wave4 neon R1 (9-16): MEDIUM/LOW findings TDD (anyopaque alignCast, template conflict/nested <, dependent assign, ZestPair eql, dependent div, anon struct array/ptr, nested extern C++, str find signed char)" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const ext_hdr_path = try std.fmt.allocPrint(allocator, "{s}/w4_r1_med_ext.h", .{work_dir});
    defer allocator.free(ext_hdr_path);
    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/w4_r1_med.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_path = try std.fmt.allocPrint(allocator, "{s}/w4_r1_med.zig", .{work_dir});
    defer allocator.free(zig_path);
    const sema_path = try std.fmt.allocPrint(allocator, "{s}/w4_r1_med_sema.zig", .{work_dir});
    defer allocator.free(sema_path);
    const runner_path = try std.fmt.allocPrint(allocator, "{s}/w4_r1_med_run.zig", .{work_dir});
    defer allocator.free(runner_path);
    const exe_path = try std.fmt.allocPrint(allocator, "{s}/w4_r1_med_exe", .{work_dir});
    defer allocator.free(exe_path);

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = ext_hdr_path,
        .data =
        \\#pragma once
        \\template <typename T>
        \\struct ExtGrid {
        \\  int size() const { return 0; }
        \\  T& operator[](int i) { static T dummy{}; return dummy; }
        \\};
        \\template <typename A>
        \\struct ExtOuter {
        \\  template <typename B>
        \\  struct Inner {
        \\    B get() const { return B{}; }
        \\  };
        \\};
        \\extern "C" {
        \\  extern "C++" {
        \\    typedef int (*NestedCppCb)(int);
        \\    struct NestedCbHost {
        \\      NestedCppCb cb;
        \\    };
        \\  }
        \\}
        \\
        ,
    });

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = cpp_path,
        .data =
        \\#include <cstdint>
        \\#include <string>
        \\#include <utility>
        \\#include <vector>
        \\#include "w4_r1_med_ext.h"
        \\
        \\// Finding 9: @ptrCast without @alignCast for anyopaque destinations
        \\struct AnyObj { int v; };
        \\const void* testAnyopaqueCasts(const uint8_t* bytes, const void* raw, bool cond, const std::vector<uint8_t>& vec, AnyObj* obj) {
        \\  const void* p = bytes + 4;
        \\  const void* q = cond ? raw : vec.data();
        \\  std::vector<std::pair<int, const void*>> v;
        \\  v.emplace_back(1, obj);
        \\  return cond ? p : (v.empty() ? q : v[0].second);
        \\}
        \\
        \\// Finding 10: ExtGrid<int>.size() + ExtGrid<float>.size() conflict clears _P0,
        \\// while ExtGrid<T>[0] stays _P0; nested ExtOuter<int>::Inner<float>::get() infers float.
        \\float testExtTemplateConflict(ExtGrid<int>& gi, ExtGrid<float>& gf, const ExtOuter<int>::Inner<float>& inner) {
        \\  int n1 = gi.size();
        \\  int n2 = gf.size();
        \\  int v1 = gi[0];
        \\  float v2 = gf[0];
        \\  float v3 = inner.get();
        \\  return static_cast<float>(n1 + n2 + v1) + v2 + v3;
        \\}
        \\
        \\// Finding 11: template function assigning cross-type value to dependent T& lvalue
        \\struct CrossDst { int val; };
        \\struct CrossSrc {
        \\  int val;
        \\  operator CrossDst() const { return CrossDst{val}; }
        \\};
        \\template <typename T, typename U>
        \\void assignDep(T& dst, const U& src) {
        \\  dst = src;
        \\}
        \\int testDepAssign() {
        \\  CrossDst d{0};
        \\  CrossSrc s{19};
        \\  assignDep(d, s);
        \\  return d.val;
        \\}
        \\
        \\// Finding 12: ZestPair.fieldEql for std::string, plain structs (no member operator==),
        \\// structs with member operator==(const T&) const, and mixed floats/ints
        \\struct PlainPt { int x; int y; };
        \\bool operator==(const PlainPt& a, const PlainPt& b) { return a.x == b.x && a.y == b.y; }
        \\struct EqPt {
        \\  int x;
        \\  int y;
        \\  bool operator==(const EqPt& o) const { return x == o.x && y == o.y; }
        \\};
        \\int testPairEql() {
        \\  std::pair<std::string, int> sp1 = std::make_pair(std::string("hi"), 3);
        \\  std::pair<std::string, int> sp2 = std::make_pair(std::string("hi"), 3);
        \\  std::pair<std::string, int> sp3 = std::make_pair(std::string("no"), 3);
        \\  std::pair<PlainPt, int> pp1 = std::make_pair(PlainPt{1, 2}, 9);
        \\  std::pair<PlainPt, int> pp2 = std::make_pair(PlainPt{1, 2}, 9);
        \\  std::pair<PlainPt, int> pp3 = std::make_pair(PlainPt{1, 3}, 9);
        \\  std::pair<EqPt, int> ep1 = std::make_pair(EqPt{4, 5}, 1);
        \\  std::pair<EqPt, int> ep2 = std::make_pair(EqPt{4, 5}, 1);
        \\  std::pair<EqPt, int> ep3 = std::make_pair(EqPt{4, 6}, 1);
        \\  int ok = 0;
        \\  if (sp1 == sp2) ok += 1;
        \\  if (sp1 != sp3) ok += 2;
        \\  if (pp1 == pp2) ok += 4;
        \\  if (pp1 != pp3) ok += 8;
        \\  if (ep1 == ep2 && ep1 != ep3) ok += 16;
        \\  return ok; // 31
        \\}
        \\
        \\// Finding 13: dependent-template `/` with comptime_int LHS (`10 / b`)
        \\template <typename T>
        \\T divConst(T b) {
        \\  return 10 / b;
        \\}
        \\int testDepDiv() {
        \\  int qi = divConst<int>(3);       // 3
        \\  double qd = divConst<double>(4.0); // 2.5
        \\  return qi * 10 + static_cast<int>(qd * 10.0); // 30 + 25 = 55
        \\}
        \\
        \\// Finding 14: anonymous nested struct array (`entries[3]`) and pointer
        \\struct AnonTable {
        \\  struct { int k; } entries[3];
        \\  struct { int m; }* ptr;
        \\};
        \\int testAnonArray() {
        \\  AnonTable t;
        \\  t.entries[0].k = 11;
        \\  t.entries[1].k = 22;
        \\  t.entries[2].k = 99;
        \\  t.ptr = nullptr;
        \\  return t.entries[2].k; // 99
        \\}
        \\
        \\// Finding 15: nested extern "C++" inside extern "C" does NOT add callconv(.c)
        \\int myCppCbImpl(int x) { return x + 1; }
        \\int callNestedCppCb(NestedCppCb cb, int v) { return cb(v); }
        \\void bindNestedCb(NestedCbHost* h) { h->cb = myCppCbImpl; }
        \\int testNestedExternCpp() { return callNestedCppCb(myCppCbImpl, 40); } // 41
        \\
        \\// Finding 16: ZestBasicStr.find with negative signed char (-1 -> 0xff)
        \\int testStrFindNegChar() {
        \\  std::string s = "ab\xff" "cd";
        \\  size_t pos = s.find(static_cast<signed char>(-1));
        \\  return (pos == 2) ? 1 : 0;
        \\}
        \\
        \\int runMedAll() {
        \\  int r11 = testDepAssign(); // 19
        \\  int r12 = testPairEql(); // 31
        \\  int r13 = testDepDiv(); // 55
        \\  int r14 = testAnonArray(); // 99
        \\  int r15 = testNestedExternCpp(); // 41
        \\  int r16 = testStrFindNegChar(); // 1
        \\  return r11 + r12 + r13 + r14 + r15 + r16; // 246
        \\}
        \\
        ,
    });

    const json_out = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", work_dir },
    });
    defer allocator.free(json_out);

    const res = try CppTranslator.translateJson(allocator, json_out, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer res.deinit(allocator);

    // Finding 15 assertion: NestedCppCb must NOT carry callconv(.c).
    if (std.mem.find(u8, res.zig_source, "NestedCppCb") == null or
        std.mem.find(u8, res.zig_source, "pub const NestedCppCb = ?*const fn (i32) i32;") == null)
    {
        std.debug.print("Finding 15 mismatch!\n--- GENERATED ---\n{s}\n", .{res.zig_source});
        return error.TestUnexpectedResult;
    }

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_path, .data = res.zig_source });
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = sema_path,
        .data =
        \\const m = @import("w4_r1_med.zig");
        \\fn forceSema(comptime T: type) void {
        \\    switch (@typeInfo(T)) {
        \\        .@"struct" => |s| inline for (s.decl_names) |dname| {
        \\            const ptr = &@field(T, dname);
        \\            if (@TypeOf(ptr.*) == type) forceSema(@field(T, dname));
        \\        },
        \\        else => {},
        \\    }
        \\}
        \\comptime {
        \\    forceSema(m);
        \\}
        \\
        ,
    });
    const sema_r = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-obj", "-fno-emit-bin", "-lc", sema_path },
    });
    defer allocator.free(sema_r.stdout);
    defer allocator.free(sema_r.stderr);
    if (sema_r.term != .exited or sema_r.term.exited != 0) {
        std.debug.print("wave4 neon R1 (9-16) deep sema failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            sema_r.stderr,
        });
        return error.ZigBuildFailed;
    }

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = runner_path,
        .data =
        \\const std = @import("std");
        \\const m = @import("w4_r1_med.zig");
        \\pub fn main() void {
        \\    if (m.runMedAll() != 246) std.process.exit(1);
        \\}
        \\
        ,
    });
    const emit_bin_flag = try std.fmt.allocPrint(allocator, "-femit-bin={s}", .{exe_path});
    defer allocator.free(emit_bin_flag);
    const build_r = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-exe", "-lc", emit_bin_flag, runner_path },
    });
    defer allocator.free(build_r.stdout);
    defer allocator.free(build_r.stderr);
    if (build_r.term != .exited or build_r.term.exited != 0) {
        std.debug.print("wave4 neon R1 (9-16) build-exe failed!\n--- STDERR ---\n{s}\n", .{build_r.stderr});
        return error.ZigBuildFailed;
    }
    const run_r = try std.process.run(allocator, io, .{
        .argv = &.{exe_path},
    });
    defer allocator.free(run_r.stdout);
    defer allocator.free(run_r.stderr);
    if (run_r.term != .exited or run_r.term.exited != 0) {
        std.debug.print("wave4 neon R1 (9-16) runtime failed! stdout={s} stderr={s}\n", .{ run_r.stdout, run_r.stderr });
        return error.RuntimeCheckFailed;
    }
}

test "wave4 neon R2 (1-3): nested extern C++ in user code, const-begin range-for prvalue, comma-op bool compound assign" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/w4_r2.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_path = try std.fmt.allocPrint(allocator, "{s}/w4_r2.zig", .{work_dir});
    defer allocator.free(zig_path);
    const sema_path = try std.fmt.allocPrint(allocator, "{s}/w4_r2_sema.zig", .{work_dir});
    defer allocator.free(sema_path);
    const runner_path = try std.fmt.allocPrint(allocator, "{s}/w4_r2_run.zig", .{work_dir});
    defer allocator.free(runner_path);
    const exe_path = try std.fmt.allocPrint(allocator, "{s}/w4_r2_exe", .{work_dir});
    defer allocator.free(exe_path);

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = cpp_path,
        .data =
        \\#include <string>
        \\
        \\// Finding 1: user-code nested extern "C++" inside extern "C" resets in_extern_c to 0
        \\extern "C" {
        \\  extern "C++" {
        \\    struct NestedCppObj {
        \\      std::string s;
        \\    };
        \\    int nestedCppFn(int x) {
        \\      NestedCppObj obj;
        \\      obj.s = "ok";
        \\      return x + static_cast<int>(obj.s.size());
        \\    }
        \\  }
        \\}
        \\
        \\// Finding 2: custom-begin()/end() range-for over prvalue whose begin()/end() are const
        \\struct ConstBuf {
        \\  int data[3];
        \\  const int* begin() const { return &data[0]; }
        \\  const int* end() const {
        \\    const int* p = &data[0];
        \\    p += 3;
        \\    return p;
        \\  }
        \\};
        \\ConstBuf makeConstBufOnce(int* calls) {
        \\  *calls += 1;
        \\  ConstBuf b;
        \\  b.data[0] = 4;
        \\  b.data[1] = 5;
        \\  b.data[2] = 6;
        \\  return b;
        \\}
        \\int testConstRangePrvalue() {
        \\  int calls = 0;
        \\  int sum = 0;
        \\  for (int v : makeConstBufOnce(&calls)) {
        \\    sum += v;
        \\  }
        \\  return calls * 100 + sum; // 100 + 15 = 115
        \\}
        \\
        \\// Finding 3: comma operator with bool |= / &= / ^= RHS evaluates LHS once and returns bool
        \\bool bumpBoolR2(int* calls, bool ret) {
        \\  *calls += 1;
        \\  return ret;
        \\}
        \\int testCommaBoolCompound() {
        \\  int calls = 0;
        \\  int idx = 0;
        \\  bool flags[3] = {false, false, false};
        \\  int hit = 0;
        \\  if ((calls++, flags[idx++] |= bumpBoolR2(&calls, true))) {
        \\    hit = 1;
        \\  }
        \\  // calls: 1 (calls++) + 1 (bumpBoolR2) = 2; idx = 1; flags[0] = true; hit = 1
        \\  return calls * 100 + idx * 10 + (flags[0] ? 1 : 0) + (hit ? 2 : 0); // 213
        \\}
        \\
        \\int runR2All() {
        \\  return nestedCppFn(10) + testConstRangePrvalue() + testCommaBoolCompound();
        \\  // 12 + 115 + 213 = 340
        \\}
        \\
        ,
    });

    const json_out = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
    });
    defer allocator.free(json_out);

    const res = try CppTranslator.translateJson(allocator, json_out, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer res.deinit(allocator);

    // Finding 1 assertions: NestedCppObj must NOT be `extern struct`, and nestedCppFn must NOT be `export` or `callconv(.c)`.
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const NestedCppObj = struct {") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "pub fn nestedCppFn(x: i32) i32") != null);
    try testing.expect(std.mem.find(u8, res.zig_source, "callconv(.c)") == null);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_path, .data = res.zig_source });
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = sema_path,
        .data =
        \\const m = @import("w4_r2.zig");
        \\fn forceSema(comptime T: type) void {
        \\    switch (@typeInfo(T)) {
        \\        .@"struct" => |s| inline for (s.decl_names) |dname| {
        \\            const ptr = &@field(T, dname);
        \\            if (@TypeOf(ptr.*) == type) forceSema(@field(T, dname));
        \\        },
        \\        else => {},
        \\    }
        \\}
        \\comptime {
        \\    forceSema(m);
        \\}
        \\
        ,
    });
    const sema_r = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-obj", "-fno-emit-bin", "-lc", sema_path },
    });
    defer allocator.free(sema_r.stdout);
    defer allocator.free(sema_r.stderr);
    if (sema_r.term != .exited or sema_r.term.exited != 0) {
        std.debug.print("wave4 neon R2 deep sema failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            sema_r.stderr,
        });
        return error.ZigBuildFailed;
    }

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = runner_path,
        .data =
        \\const std = @import("std");
        \\const m = @import("w4_r2.zig");
        \\pub fn main() void {
        \\    if (m.runR2All() != 340) std.process.exit(1);
        \\}
        \\
        ,
    });
    const emit_bin_flag = try std.fmt.allocPrint(allocator, "-femit-bin={s}", .{exe_path});
    defer allocator.free(emit_bin_flag);
    const build_r = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-exe", "-lc", emit_bin_flag, runner_path },
    });
    defer allocator.free(build_r.stdout);
    defer allocator.free(build_r.stderr);
    if (build_r.term != .exited or build_r.term.exited != 0) {
        std.debug.print("wave4 neon R2 build-exe failed!\n--- STDERR ---\n{s}\n", .{build_r.stderr});
        return error.ZigBuildFailed;
    }
    const run_r = try std.process.run(allocator, io, .{
        .argv = &.{exe_path},
    });
    defer allocator.free(run_r.stdout);
    defer allocator.free(run_r.stderr);
    if (run_r.term != .exited or run_r.term.exited != 0) {
        std.debug.print("wave4 neon R2 runtime failed! stdout={s} stderr={s}\n", .{ run_r.stdout, run_r.stderr });
        return error.RuntimeCheckFailed;
    }
}

test "wave5 batch1: chained pointer assignment coercion and smart-ptr typedef preservation" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const hdr_path = try std.fmt.allocPrint(allocator, "{s}/w5_ext.h", .{work_dir});
    defer allocator.free(hdr_path);
    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/w5_b1.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_path = try std.fmt.allocPrint(allocator, "{s}/w5_b1.zig", .{work_dir});
    defer allocator.free(zig_path);
    const sema_path = try std.fmt.allocPrint(allocator, "{s}/w5_b1_sema.zig", .{work_dir});
    defer allocator.free(sema_path);

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = hdr_path,
        .data =
        \\#pragma once
        \\#include <cstdint>
        \\#include <list>
        \\#include <memory>
        \\#include <utility>
        \\
        \\struct ExtBufData {
        \\    unsigned char* data;
        \\};
        \\struct ExtBuf {
        \\    ExtBufData* u;
        \\    unsigned char* data;
        \\    const unsigned char* datastart;
        \\    const unsigned char* datalimit;
        \\    const unsigned char* dataend;
        \\};
        \\
        \\using CompoundKey = std::pair<uint64_t, uint32_t>;
        \\using CacheEntry = std::pair<CompoundKey, int>;
        \\
        \\template <typename T>
        \\class UnownedPtr {
        \\public:
        \\    UnownedPtr(T* p) : ptr_(p) {}
        \\    T* operator->() const { return ptr_; }
        \\    operator T*() const { return ptr_; }
        \\private:
        \\    T* ptr_;
        \\};
        \\
        ,
    });

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = cpp_path,
        .data =
        \\#include "w5_ext.h"
        \\
        \\void initExtBuf(ExtBuf& b, int len) {
        \\    if (b.u) {
        \\        b.datastart = b.data = b.u->data;
        \\    }
        \\    if (b.data) {
        \\        b.datalimit = b.datastart + len;
        \\        b.dataend = b.datastart + len;
        \\        b.dataend += 1;
        \\    } else {
        \\        b.dataend = b.datalimit = 0;
        \\    }
        \\}
        \\
        \\class CacheHolder {
        \\public:
        \\    CacheHolder(std::list<CacheEntry>* cache) : cache_(cache) {}
        \\    void bump(uint64_t k, uint32_t off) {
        \\        CompoundKey key(k, off);
        \\        for (auto it = cache_->begin(); it != cache_->end(); ++it) {
        \\            if (it->first == key) {
        \\                cache_->emplace_front(key, it->second);
        \\                cache_->erase(it);
        \\                break;
        \\            }
        \\        }
        \\    }
        \\private:
        \\    UnownedPtr<std::list<CacheEntry>> const cache_;
        \\};
        \\
        ,
    });

    const json_out = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
    });
    defer allocator.free(json_out);

    const res = try CppTranslator.translateJson(allocator, json_out, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer res.deinit(allocator);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_path, .data = res.zig_source });
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = sema_path,
        .data =
        \\const m = @import("w5_b1.zig");
        \\fn forceSema(comptime T: type) void {
        \\    switch (@typeInfo(T)) {
        \\        .@"struct" => |s| inline for (s.decl_names) |dname| {
        \\            const ptr = &@field(T, dname);
        \\            if (@TypeOf(ptr.*) == type) forceSema(@field(T, dname));
        \\        },
        \\        else => {},
        \\    }
        \\}
        \\comptime {
        \\    forceSema(m);
        \\}
        \\
        ,
    });
    const sema_r = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-obj", "-fno-emit-bin", "-lc", sema_path },
    });
    defer allocator.free(sema_r.stdout);
    defer allocator.free(sema_r.stderr);
    if (sema_r.term != .exited or sema_r.term.exited != 0) {
        std.debug.print("wave5 batch1 deep sema failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            sema_r.stderr,
        });
        return error.ZigBuildFailed;
    }
}

test "wave5 batch2: lvalue const_cast, ref member init, fixed-array arrow call, ext constexpr, user alias to ext template" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const hdr_path = try std.fmt.allocPrint(allocator, "{s}/w5_b2_ext.h", .{work_dir});
    defer allocator.free(hdr_path);
    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/w5_b2.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_path = try std.fmt.allocPrint(allocator, "{s}/w5_b2.zig", .{work_dir});
    defer allocator.free(zig_path);
    const sema_path = try std.fmt.allocPrint(allocator, "{s}/w5_b2_sema.zig", .{work_dir});
    defer allocator.free(sema_path);

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = hdr_path,
        .data =
        \\#pragma once
        \\#include <vector>
        \\
        \\namespace extns {
        \\class ExtConstHolder {
        \\public:
        \\    static const int kMaxLen = 9;
        \\};
        \\class ExtRefTarget {
        \\public:
        \\    int value;
        \\};
        \\template <typename K, typename D>
        \\class ExtPair {
        \\public:
        \\    ExtPair() = default;
        \\    ExtPair(K k, D d) : k_(k), d_(d) {}
        \\    K& key() { return k_; }
        \\    D& data() { return d_; }
        \\private:
        \\    K k_;
        \\    D d_;
        \\};
        \\template <typename P>
        \\class ExtHeap {
        \\public:
        \\    std::vector<P>& heap() { return items_; }
        \\    P& PeekTop() { return items_[0]; }
        \\    void push(P* p) { items_.push_back(*p); }
        \\private:
        \\    std::vector<P> items_;
        \\};
        \\} // namespace extns
        \\
        ,
    });

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = cpp_path,
        .data =
        \\#include "w5_b2_ext.h"
        \\#include <algorithm>
        \\
        \\namespace extns {
        \\struct MoveLikeNode {
        \\    int* ptr;
        \\    int code;
        \\    double score;
        \\    MoveLikeNode() : ptr(nullptr), code(0), score(0.0) {}
        \\    MoveLikeNode& operator=(const MoveLikeNode& src) {
        \\        ptr = src.ptr;
        \\        code = src.code;
        \\        ((MoveLikeNode&)src).ptr = nullptr;
        \\        return *this;
        \\    }
        \\    void resetViaConstCast(const MoveLikeNode& src) {
        \\        const_cast<MoveLikeNode&>(src).code = 0;
        \\    }
        \\};
        \\
        \\struct NonConstCmp {
        \\    bool operator()(const MoveLikeNode*& a, const MoveLikeNode*& b) {
        \\        return a->score > b->score;
        \\    }
        \\};
        \\
        \\using NodePair = ExtPair<double, MoveLikeNode>;
        \\using NodeHeap = ExtHeap<NodePair>;
        \\
        \\struct StepSlot {
        \\    NodeHeap beams_[4];
        \\};
        \\
        \\class SearchEngine {
        \\public:
        \\    static const int kNumLengths = ExtConstHolder::kMaxLen + 1;
        \\    static const int kTotal = 2 * kNumLengths;
        \\
        \\    SearchEngine(const ExtRefTarget& target, int limit)
        \\        : target_(target), limit_(limit) {
        \\        if (limit_ < 0) limit_ = 0;
        \\    }
        \\
        \\    int scanFirst(std::vector<StepSlot*>& steps, int idx) {
        \\        std::vector<NodePair>& heaps = steps.at(idx)->beams_->heap();
        \\        int count = 0;
        \\        for (auto entry : heaps) {
        \\            count += entry.data().code;
        \\        }
        \\        return count;
        \\    }
        \\
        \\    using TopPair = ExtPair<float, int>;
        \\
        \\    void pushTop(float score, int id, NodeHeap* other_heap) {
        \\        if (score > top_heap_.PeekTop().key()) {
        \\            TopPair entry(score, id);
        \\            top_heap_.push(&entry);
        \\        }
        \\        if (other_heap && score > other_heap->PeekTop().data().score) {
        \\            std::vector<const MoveLikeNode*> nodes;
        \\            std::sort(nodes.begin(), nodes.end(), NonConstCmp());
        \\        }
        \\    }
        \\
        \\private:
        \\    const ExtRefTarget& target_;
        \\    int limit_;
        \\    ExtHeap<ExtPair<float, int>> top_heap_;
        \\};
        \\} // namespace extns
        \\
        ,
    });

    const json_out = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
    });
    defer allocator.free(json_out);

    const res = try CppTranslator.translateJson(allocator, json_out, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer res.deinit(allocator);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_path, .data = res.zig_source });
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = sema_path,
        .data =
        \\const m = @import("w5_b2.zig");
        \\fn forceSema(comptime T: type) void {
        \\    switch (@typeInfo(T)) {
        \\        .@"struct" => |s| inline for (s.decl_names) |dname| {
        \\            const ptr = &@field(T, dname);
        \\            if (@TypeOf(ptr.*) == type) forceSema(@field(T, dname));
        \\        },
        \\        else => {},
        \\    }
        \\}
        \\comptime {
        \\    forceSema(m);
        \\}
        \\
        ,
    });
    const sema_r = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-obj", "-fno-emit-bin", "-lc", sema_path },
    });
    defer allocator.free(sema_r.stdout);
    defer allocator.free(sema_r.stderr);
    if (sema_r.term != .exited or sema_r.term.exited != 0) {
        std.debug.print("wave5 batch2 deep sema failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            sema_r.stderr,
        });
        return error.ZigBuildFailed;
    }
}

test "wave5 batch3: va_list call arg without ptrCast and external template member typedefs" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const hdr_path = try std.fmt.allocPrint(allocator, "{s}/w5_b3_ext.h", .{work_dir});
    defer allocator.free(hdr_path);
    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/w5_b3.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_path = try std.fmt.allocPrint(allocator, "{s}/w5_b3.zig", .{work_dir});
    defer allocator.free(zig_path);
    const sema_path = try std.fmt.allocPrint(allocator, "{s}/w5_b3_sema.zig", .{work_dir});
    defer allocator.free(sema_path);

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = hdr_path,
        .data =
        \\#pragma once
        \\#include <cstdarg>
        \\#include <cstddef>
        \\#include <cstdint>
        \\#include <type_traits>
        \\
        \\namespace strns {
        \\template <typename T>
        \\class RetainPtr {
        \\public:
        \\    RetainPtr() : p_(nullptr) {}
        \\    RetainPtr(T* p) : p_(p) {}
        \\    T* operator->() const { return p_; }
        \\private:
        \\    T* p_;
        \\};
        \\template <typename T>
        \\struct DataTpl {
        \\    size_t len;
        \\    static RetainPtr<DataTpl<T>> Create(size_t n) { return RetainPtr<DataTpl<T>>(nullptr); }
        \\};
        \\template <typename T>
        \\class ViewTpl {
        \\public:
        \\    using CharType = T;
        \\    using UnsignedType = typename std::make_unsigned<CharType>::type;
        \\    using const_iterator = const CharType*;
        \\    ViewTpl(const CharType* p) : ptr_(p) {}
        \\    const_iterator begin() const { return ptr_; }
        \\    const_iterator end() const { return ptr_; }
        \\    bool IsASCII() const { return true; }
        \\    ViewTpl Substr(size_t off) const { return *this; }
        \\    ViewTpl Substr(size_t off, size_t cnt) const { return *this; }
        \\private:
        \\    const CharType* ptr_;
        \\};
        \\using ByteView = ViewTpl<char>;
        \\using WideView = ViewTpl<wchar_t>;
        \\
        \\template <typename T>
        \\class StrTpl {
        \\public:
        \\    using CharType = T;
        \\    using StringData = DataTpl<T>;
        \\    using StringView = ViewTpl<T>;
        \\    StringView AsStringView() const { return StringView(nullptr); }
        \\    void TrimFront(StringView chars) { (void)chars; }
        \\protected:
        \\    RetainPtr<StringData> data_;
        \\};
        \\
        \\extern "C" int EncodeWideView(strns::WideView view);
        \\} // namespace strns
        \\
        ,
    });

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = cpp_path,
        .data =
        \\#include "w5_b3_ext.h"
        \\
        \\namespace strns {
        \\size_t MeasureWideFormat(const wchar_t* fmt, va_list args) {
        \\    (void)fmt;
        \\    (void)args;
        \\    return 0;
        \\}
        \\size_t FormatWithCopy(const wchar_t* fmt, va_list argList) {
        \\    va_list copy;
        \\    va_copy(copy, argList);
        \\    size_t sz = MeasureWideFormat(fmt, copy);
        \\    va_end(copy);
        \\    return sz;
        \\}
        \\
        \\int SumWideChars(WideView view) {
        \\    int sum = 0;
        \\    for (auto c : view) {
        \\        sum += static_cast<int>(c);
        \\    }
        \\    return sum;
        \\}
        \\
        \\int SumByteChars(ByteView view) {
        \\    int sum = 0;
        \\    for (auto c : view) {
        \\        sum += static_cast<int>(c);
        \\    }
        \\    return sum;
        \\}
        \\
        \\class WideStr : public StrTpl<wchar_t> {
        \\public:
        \\    void AllocOne() {
        \\        data_ = StringData::Create(1);
        \\    }
        \\    bool CheckAscii() const {
        \\        return AsStringView().IsASCII();
        \\    }
        \\    WideView SliceTwo(size_t a, size_t b) const {
        \\        return AsStringView().Substr(a, b);
        \\    }
        \\    void TrimSpaces(const wchar_t* s) {
        \\        TrimFront(StringView(s));
        \\    }
        \\    int EncodeSelf() const {
        \\        return EncodeWideView(AsStringView());
        \\    }
        \\    int SumViaView() const {
        \\        int total = 0;
        \\        for (auto wc : AsStringView()) {
        \\            total += static_cast<int>(wc);
        \\        }
        \\        return total;
        \\    }
        \\};
        \\} // namespace strns
        \\
        \\uint32_t HashWideOutsideNs(strns::WideView view) {
        \\    strns::WideView v2 = view.Substr(1);
        \\    uint32_t h = 0;
        \\    for (strns::WideView::UnsignedType c : v2) {
        \\        h = 1313 * h + c;
        \\    }
        \\    return h;
        \\}
        \\
        ,
    });

    const json_out = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
    });
    defer allocator.free(json_out);

    const res = try CppTranslator.translateJson(allocator, json_out, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer res.deinit(allocator);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_path, .data = res.zig_source });
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = sema_path,
        .data =
        \\const m = @import("w5_b3.zig");
        \\fn forceSema(comptime T: type) void {
        \\    switch (@typeInfo(T)) {
        \\        .@"struct" => |s| inline for (s.decl_names) |dname| {
        \\            const ptr = &@field(T, dname);
        \\            if (@TypeOf(ptr.*) == type) forceSema(@field(T, dname));
        \\        },
        \\        else => {},
        \\    }
        \\}
        \\comptime {
        \\    forceSema(m);
        \\}
        \\
        ,
    });
    const sema_r = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-obj", "-fno-emit-bin", "-lc", sema_path },
    });
    defer allocator.free(sema_r.stdout);
    defer allocator.free(sema_r.stderr);
    if (sema_r.term != .exited or sema_r.term.exited != 0) {
        std.debug.print("wave5 batch3 deep sema failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            sema_r.stderr,
        });
        return error.ZigBuildFailed;
    }
}

test "wave5 batch4: class template overloaded ctors, dependent ops, const-ref template methods, template base fields, ext union, lvalue reinterpret_cast" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const hdr_path = try std.fmt.allocPrint(allocator, "{s}/w5_b4_ext.h", .{work_dir});
    defer allocator.free(hdr_path);
    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/w5_b4.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_path = try std.fmt.allocPrint(allocator, "{s}/w5_b4.zig", .{work_dir});
    defer allocator.free(zig_path);
    const sema_path = try std.fmt.allocPrint(allocator, "{s}/w5_b4_sema.zig", .{work_dir});
    defer allocator.free(sema_path);

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = hdr_path,
        .data =
        \\#pragma once
        \\#include <cstddef>
        \\#include <cstdint>
        \\#include <sstream>
        \\
        \\struct ExtSlotTable {
        \\    static constexpr uint32_t kInvalidSlot = static_cast<uint32_t>(-1);
        \\};
        \\
        \\typedef union ExtFloatBits {
        \\    int i;
        \\    unsigned u;
        \\    float f;
        \\} ExtFloatBits;
        \\
        \\namespace gns {
        \\template <typename T, int m, int n>
        \\class ExtMat {
        \\public:
        \\    T val[m * n];
        \\    ExtMat() = default;
        \\    ExtMat(const ExtMat<T, 4, 4>& a, const ExtMat<T, 4, 1>& b, int tag);
        \\};
        \\
        \\template <typename T, int cn>
        \\class ExtVec : public ExtMat<T, cn, 1> {
        \\public:
        \\    ExtVec() = default;
        \\    ExtVec(T v0) {}
        \\    ExtVec(T v0, T v1) {}
        \\    ExtVec(T v0, T v1, T v2) {}
        \\};
        \\using ExtVec2f = ExtVec<float, 2>;
        \\
        \\template <typename T>
        \\T clampCast(double v) { return static_cast<T>(v); }
        \\template <typename T, int cn>
        \\double vecNorm(const ExtVec<T, cn>& v) { (void)v; return 0.0; }
        \\} // namespace gns
        \\
        ,
    });

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = cpp_path,
        .data =
        \\#include "w5_b4_ext.h"
        \\
        \\namespace gns {
        \\template <typename T> class Box_;
        \\
        \\template <typename T>
        \\class Pair2_ {
        \\public:
        \\    T x, y;
        \\    Pair2_() : x(0), y(0) {}
        \\    Pair2_(T _x, T _y) : x(_x), y(_y) {}
        \\    Pair2_ conj() const { return Pair2_<T>(x, -y); }
        \\    operator ExtVec<T, 2>() const { return ExtVec<T, 2>(x, y); }
        \\    T dot(const Pair2_& pt) const {
        \\        return clampCast<T>(x * pt.x + y * pt.y);
        \\    }
        \\    double ddot(const Pair2_& pt) const;
        \\    double cross(const Pair2_& pt) const {
        \\        return double(x) * pt.y - double(y) * pt.x;
        \\    }
        \\    bool inside(const Box_<T>& r) const {
        \\        return r.contains(*this);
        \\    }
        \\};
        \\template <typename T> inline
        \\double Pair2_<T>::ddot(const Pair2_& pt) const {
        \\    return (double)x * pt.x + (double)y * pt.y;
        \\}
        \\using Pair2i = Pair2_<int>;
        \\using Pair2l = Pair2_<int64_t>;
        \\using Pair2f = Pair2_<float>;
        \\using Pair2d = Pair2_<double>;
        \\
        \\template <typename T>
        \\class Dim2_ {
        \\public:
        \\    T width, height;
        \\    Dim2_() : width(0), height(0) {}
        \\    Dim2_(T w, T h) : width(w), height(h) {}
        \\    double aspectRatio() const { return width / static_cast<double>(height); }
        \\};
        \\using Dim2l = Dim2_<int64_t>;
        \\
        \\template <typename T>
        \\class Box_ {
        \\public:
        \\    T x, y, w, h;
        \\    Box_() : x(0), y(0), w(0), h(0) {}
        \\    Box_(T _x, T _y, T _w, T _h) : x(_x), y(_y), w(_w), h(_h) {}
        \\    Box_(const Pair2_<T>& org, const Dim2_<T>& sz) : x(org.x), y(org.y), w(sz.width), h(sz.height) {}
        \\    Box_(const Pair2_<T>& pt1, const Pair2_<T>& pt2) : x(pt1.x), y(pt1.y), w(pt2.x - pt1.x), h(pt2.y - pt1.y) {}
        \\    bool contains(const Pair2_<T>& pt) const {
        \\        return x <= pt.x && pt.x < x + w && y <= pt.y && pt.y < y + h;
        \\    }
        \\};
        \\
        \\template <typename T>
        \\class Quad_ : public ExtVec<T, 4> {
        \\public:
        \\    Quad_() { this->val[0] = this->val[1] = this->val[2] = this->val[3] = 0; }
        \\    Quad_(T v0, T v1, T v2, T v3) {
        \\        this->val[0] = v0;
        \\        this->val[1] = v1;
        \\        this->val[2] = v2;
        \\        this->val[3] = v3;
        \\    }
        \\    static Quad_<T> all(T v0) { return Quad_<T>(v0, v0, v0, v0); }
        \\    Quad_<T> mul(const Quad_<T>& a, double scale) const {
        \\        return Quad_<T>(
        \\            clampCast<T>(this->val[0] * a.val[0] * scale),
        \\            clampCast<T>(this->val[1] * a.val[1] * scale),
        \\            clampCast<T>(this->val[2] * a.val[2] * scale),
        \\            clampCast<T>(this->val[3] * a.val[3] * scale));
        \\    }
        \\    Quad_<T> conj() const {
        \\        return Quad_<T>(
        \\            clampCast<T>(this->val[0]),
        \\            clampCast<T>(-this->val[1]),
        \\            clampCast<T>(-this->val[2]),
        \\            clampCast<T>(-this->val[3]));
        \\    }
        \\    bool isReal() const {
        \\        return this->val[1] == 0 && this->val[2] == 0 && this->val[3] == 0;
        \\    }
        \\};
        \\using Quad = Quad_<double>;
        \\
        \\struct RotBox {
        \\    Pair2f center;
        \\    RotBox() : center(0, 0) {}
        \\    void points(Pair2f pts[]) const {
        \\        pts[0] = center;
        \\        pts[1] = center;
        \\        pts[2] = center;
        \\        pts[3] = center;
        \\    }
        \\    float sumX() const {
        \\        Pair2f pt[4];
        \\        points(pt);
        \\        ExtVec2f v = ExtVec2f(pt[0]);
        \\        double vn = vecNorm(v);
        \\        Box_<float> bb(Pair2f(pt[0].x, pt[0].y), Pair2f(pt[1].x, pt[1].y));
        \\        (void)bb;
        \\        ExtFloatBits u;
        \\        u.f = pt[0].x + static_cast<float>(vn);
        \\        return static_cast<float>(u.u);
        \\    }
        \\};
        \\
        \\template <typename T>
        \\inline double vecNorm(const Pair2_<T>& pt) { return pt.ddot(pt); }
        \\
        \\template <typename T>
        \\inline Pair2_<T>& operator+=(Pair2_<T>& a, const Pair2_<T>& b) {
        \\    a.x += b.x;
        \\    a.y += b.y;
        \\    return a;
        \\}
        \\
        \\inline float normSq(const Pair2f& pt) { return pt.dot(pt); }
        \\inline double normSqD(const Pair2l& pt) { return pt.ddot(pt); }
        \\inline Quad mulMatQuad(const ExtMat<double, 4, 4>& a, const Quad& b) {
        \\    ExtMat<double, 4, 1> c(a, b, 0);
        \\    return reinterpret_cast<const Quad&>(c);
        \\}
        \\inline bool checkInvalidAndStreamPos(uint32_t id, const char* txt) {
        \\    if (id == ExtSlotTable::kInvalidSlot) return false;
        \\    std::istringstream ss(txt);
        \\    auto pos = ss.tellg();
        \\    ss.seekg(pos);
        \\    return !ss.fail();
        \\}
        \\} // namespace gns
        \\
        ,
    });

    const json_out = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
    });
    defer allocator.free(json_out);

    const res = try CppTranslator.translateJson(allocator, json_out, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer res.deinit(allocator);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_path, .data = res.zig_source });
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = sema_path,
        .data =
        \\const m = @import("w5_b4.zig");
        \\fn forceSema(comptime T: type) void {
        \\    switch (@typeInfo(T)) {
        \\        .@"struct" => |s| inline for (s.decl_names) |dname| {
        \\            const ptr = &@field(T, dname);
        \\            if (@TypeOf(ptr.*) == type) forceSema(@field(T, dname));
        \\        },
        \\        else => {},
        \\    }
        \\}
        \\comptime {
        \\    forceSema(m);
        \\    forceSema(m.gns.Pair2_(isize));
        \\    forceSema(m.gns.Dim2_(isize));
        \\}
        \\
        ,
    });
    const sema_r = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-obj", "-fno-emit-bin", "-lc", sema_path },
    });
    defer allocator.free(sema_r.stdout);
    defer allocator.free(sema_r.stderr);
    if (sema_r.term != .exited or sema_r.term.exited != 0) {
        std.debug.print("wave5 batch4 deep sema failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            sema_r.stderr,
        });
        return error.ZigBuildFailed;
    }
}

test "wave5 r1 batch1: findings 1-7 (cyclic/bare alias, sort slice elems, dependent div/ops, reinterpret/const_cast, ext union, ext template arrays)" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const hdr_path = try std.fmt.allocPrint(allocator, "{s}/w5_r1_b1_ext.h", .{work_dir});
    defer allocator.free(hdr_path);
    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/w5_r1_b1.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_path = try std.fmt.allocPrint(allocator, "{s}/w5_r1_b1.zig", .{work_dir});
    defer allocator.free(zig_path);
    const sema_path = try std.fmt.allocPrint(allocator, "{s}/w5_r1_b1_sema.zig", .{work_dir});
    defer allocator.free(sema_path);
    const runner_path = try std.fmt.allocPrint(allocator, "{s}/w5_r1_b1_run.zig", .{work_dir});
    defer allocator.free(runner_path);
    const exe_path = try std.fmt.allocPrint(allocator, "{s}/w5_r1_b1_run", .{work_dir});
    defer allocator.free(exe_path);

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = hdr_path,
        .data =
        \\#pragma once
        \\#include <cstdint>
        \\
        \\namespace ext {
        \\struct Y { int v; };
        \\struct ExtType { int tag; };
        \\}
        \\
        \\union ExtMethodOnlyUnion {
        \\    int raw;
        \\    int getTag() const;
        \\};
        \\union ExtBoolUnion {
        \\    bool flag;
        \\    int raw;
        \\};
        \\
        \\template <typename T, int N>
        \\struct ExtBuf {
        \\    char name[32];
        \\    T items[N];
        \\};
        \\template <typename T, bool Flag>
        \\struct ExtBox {
        \\    T data[8];
        \\};
        \\template <typename T, int m, int n>
        \\struct ExtMat {
        \\    T val[m * n];
        \\};
        \\template <typename T, int cn>
        \\struct ExtVec : public ExtMat<T, cn, 1> {};
        \\
        ,
    });

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = cpp_path,
        .data =
        \\#include "w5_r1_b1_ext.h"
        \\#include <algorithm>
        \\#include <cstdint>
        \\#include <span>
        \\#include <string_view>
        \\#include <vector>
        \\
        \\// Finding 1: cyclic alias + bare alias collision with ext::ExtType
        \\namespace ns1 { using X = ext::Y; }
        \\namespace ns2 { using Y = ns1::X; }
        \\struct LocalShadow { using ExtType = int*; };
        \\int useAliases(const ext::Y& y, const ext::ExtType& e) {
        \\    ns2::Y* yp = nullptr;
        \\    (void)yp;
        \\    return y.v + e.tag;
        \\}
        \\
        \\// Finding 2: sortSliceWith on slice-valued elements (string_view, span<int>) + mutable functor + T&
        \\bool cmpSvByVal(std::string_view a, std::string_view b) { return a.size() < b.size(); }
        \\struct SpanLenCmp {
        \\    bool operator()(std::span<int> a, std::span<int> b) const { return a.size() < b.size(); }
        \\};
        \\struct MutRefCmp {
        \\    int calls = 0;
        \\    bool operator()(int& a, int& b) {
        \\        calls += 1;
        \\        return a > b;
        \\    }
        \\};
        \\int testSortSlicesAndMut() {
        \\    std::vector<std::string_view> svs;
        \\    svs.push_back("ccc");
        \\    svs.push_back("a");
        \\    svs.push_back("bb");
        \\    std::sort(svs.begin(), svs.end(), cmpSvByVal);
        \\    int a1[3] = {1, 2, 3};
        \\    int a2[1] = {4};
        \\    std::vector<std::span<int>> sps;
        \\    sps.push_back(std::span<int>(a1, 3));
        \\    sps.push_back(std::span<int>(a2, 1));
        \\    std::sort(sps.begin(), sps.end(), SpanLenCmp{});
        \\    std::vector<int> nums;
        \\    nums.push_back(1);
        \\    nums.push_back(5);
        \\    nums.push_back(3);
        \\    MutRefCmp mc;
        \\    std::sort(nums.begin(), nums.end(), mc);
        \\    return static_cast<int>(svs[0].size() * 100 + sps[0].size() * 10 + nums[0]);
        \\    // 1*100 + 1*10 + 5 = 115
        \\}
        \\
        \\// Finding 3: emitDependentDiv with comptime_float (2.0, 1.0)
        \\template <typename T>
        \\double half(T x) { return x / 2.0; }
        \\template <typename T>
        \\double inv(T x) { return 1.0 / x; }
        \\
        \\// Finding 4: dependent unary (-, ~, !, +) and binary (*, /, &&, ||) with scalars (u8, i32, f64) AND custom struct
        \\struct CustomNum {
        \\    double v;
        \\    CustomNum operator-() const { return CustomNum{-v}; }
        \\    bool operator!() const { return v == 0.0; }
        \\    CustomNum operator*(double s) const { return CustomNum{v * s}; }
        \\    CustomNum operator/(const CustomNum& o) const { return CustomNum{v / o.v}; }
        \\};
        \\template <typename T>
        \\T negVal(T x) { return -x; }
        \\template <typename T>
        \\bool isZeroVal(T x) { return !x; }
        \\template <typename T>
        \\auto scale2(T x) { return x * 2.0; }
        \\template <typename T>
        \\auto divVals(T a, T b) { return a / b; }
        \\template <typename T>
        \\bool bothNonZero(T a, T b) { return a && b; }
        \\
        \\template <typename T>
        \\struct Quad4 {
        \\    T val[4];
        \\    Quad4(T v0, T v1, T v2, T v3) {
        \\        val[0] = v0; val[1] = v1; val[2] = v2; val[3] = v3;
        \\    }
        \\    Quad4<T> conj() const {
        \\        return Quad4<T>(val[0], -val[1], -val[2], -val[3]);
        \\    }
        \\    bool isReal() const {
        \\        return val[1] == 0 && val[2] == 0 && val[3] == 0;
        \\    }
        \\};
        \\
        \\// Uninstantiated class templates exercising dependent ops (`emitDependentUnaryOp`,
        \\// `emitDependentBinaryOp`, `emitDependentDiv`) directly on Zig comptime generic types!
        \\template <typename T>
        \\struct DepOps {
        \\    static T neg(T x) { return -x; }
        \\    static bool notOp(T x) { return !x; }
        \\    static T divAB(T a, T b) { return a / b; }
        \\};
        \\template <typename T>
        \\struct DepFloatOps {
        \\    static double divHalf(T x) { return x / 2.0; }
        \\    static double divInv(T x) { return 1.0 / x; }
        \\    static double mulTwo(T x) { return x * 2.0; }
        \\    static bool logicAnd(T a, T b) { return a && b; }
        \\};
        \\template <typename T>
        \\struct DepStructOps {
        \\    static T mulTwo(T x) { return x * 2.0; }
        \\};
        \\
        \\// Finding 5: reinterpret_cast lvalue alignCast + typedef const + const_cast xvalue
        \\struct MutBox { int v; };
        \\using ConstU32 = const uint32_t;
        \\int testCasts() {
        \\    alignas(4) uint8_t buf[4] = { 0x34, 0x12, 0x00, 0x00 };
        \\    uint32_t& ref_u = reinterpret_cast<uint32_t&>(buf[0]);
        \\    ref_u += 1;
        \\    const uint8_t* cbuf = buf;
        \\    ConstU32& cref_u = reinterpret_cast<ConstU32&>(cbuf[0]);
        \\    const MutBox cb{10};
        \\    MutBox moved = const_cast<MutBox&&>(cb);
        \\    return static_cast<int>(cref_u) + moved.v; // 0x1235 + 10 = 4671
        \\}
        \\
        \\// Finding 6: external unions (0-field method-only union & non-extern-compat bool union)
        \\int useExtUnions(const ExtMethodOnlyUnion& u1, const ExtBoolUnion& u2) {
        \\    return u1.getTag() + (u2.flag ? 1 : 0);
        \\}
        \\
        \\// Finding 7: external template fixed-array fields (char[32], T[8], T[m*n] index 5)
        \\double useExtArrays(const ExtBuf<double, 4>& eb, const ExtBox<float, true>& box,
        \\                    const ExtVec<double, 4>& v, const ExtMat<double, 4, 4>& m) {
        \\    return static_cast<double>(eb.name[31]) + static_cast<double>(box.data[7]) + v.val[3] + m.val[5];
        \\}
        \\
        \\int runR1Batch1Runtime() {
        \\    int s1 = testSortSlicesAndMut(); // 115
        \\    int s2 = static_cast<int>(half<int32_t>(10) + half<uint32_t>(6u) + half<float>(4.0f) + half<double>(8.0)); // 5+3+2+4 = 14
        \\    int s3 = static_cast<int>(inv<int32_t>(2) * 10.0 + inv<uint32_t>(4u) * 20.0 + inv<float>(2.0f) * 4.0 + inv<double>(5.0) * 10.0); // 5+5+2+2 = 14
        \\    uint8_t nu = negVal<uint8_t>(1); // 255
        \\    int32_t ni = negVal<int32_t>(-7); // 7
        \\    CustomNum cn{3.0};
        \\    CustomNum cneg = negVal<CustomNum>(cn); // -3
        \\    CustomNum csc = scale2<CustomNum>(cn); // 6
        \\    CustomNum cdiv = divVals<CustomNum>(CustomNum{12.0}, cn); // 4
        \\    bool bz = isZeroVal<uint8_t>(0) && !isZeroVal<int32_t>(5) && isZeroVal<CustomNum>(CustomNum{0.0}) && bothNonZero<int32_t>(2, 3);
        \\    Quad4<uint8_t> qu(1, 2, 0, 0);
        \\    Quad4<uint8_t> quc = qu.conj(); // val[1] == 254
        \\    int casts_r = testCasts(); // 4671
        \\    return s1 + s2 + s3 + static_cast<int>(nu) + ni + static_cast<int>(cneg.v + csc.v + cdiv.v) + (bz ? 1 : 0) + static_cast<int>(quc.val[1]) + casts_r;
        \\    // 115 + 14 + 14 + 255 + 7 + (-3+6+4=7) + 1 + 254 + 4671 = 5338
        \\}
        \\
        ,
    });

    const json_out = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", work_dir },
    });
    defer allocator.free(json_out);

    const res = try CppTranslator.translateJson(allocator, json_out, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer res.deinit(allocator);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_path, .data = res.zig_source });
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = sema_path,
        .data =
        \\const m = @import("w5_r1_b1.zig");
        \\fn forceSema(comptime T: type) void {
        \\    switch (@typeInfo(T)) {
        \\        .@"struct" => |s| inline for (s.decl_names) |dname| {
        \\            const ptr = &@field(T, dname);
        \\            if (@TypeOf(ptr.*) == type) forceSema(@field(T, dname));
        \\        },
        \\        else => {},
        \\    }
        \\}
        \\comptime {
        \\    forceSema(m);
        \\    forceSema(m.Quad4(u8));
        \\    forceSema(m.Quad4(i32));
        \\    forceSema(m.DepOps(u8));
        \\    forceSema(m.DepOps(i32));
        \\    forceSema(m.DepOps(f32));
        \\    forceSema(m.DepOps(f64));
        \\    forceSema(m.DepOps(m.CustomNum));
        \\    forceSema(m.DepFloatOps(u8));
        \\    forceSema(m.DepFloatOps(i32));
        \\    forceSema(m.DepFloatOps(f32));
        \\    forceSema(m.DepFloatOps(f64));
        \\    forceSema(m.DepStructOps(m.CustomNum));
        \\}
        \\
        ,
    });
    const sema_r = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-obj", "-fno-emit-bin", "-lc", sema_path },
    });
    defer allocator.free(sema_r.stdout);
    defer allocator.free(sema_r.stderr);
    if (sema_r.term != .exited or sema_r.term.exited != 0) {
        std.debug.print("wave5 r1 batch1 deep sema failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            sema_r.stderr,
        });
        return error.ZigBuildFailed;
    }

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = runner_path,
        .data =
        \\const std = @import("std");
        \\const m = @import("w5_r1_b1.zig");
        \\pub fn main() void {
        \\    const got = m.runR1Batch1Runtime();
        \\    if (got != 5338) {
        \\        std.debug.print("expected 5338, got {d}\n", .{got});
        \\        std.process.exit(1);
        \\    }
        \\    // Runtime checks directly on uninstantiated Zig comptime templates:
        \\    if (m.DepOps(u8).neg(1) != 255) std.process.exit(2);
        \\    if (m.DepOps(i32).neg(-9) != 9) std.process.exit(3);
        \\    if (m.DepFloatOps(i32).divHalf(10) != 5.0) std.process.exit(4);
        \\    if (m.DepFloatOps(u32).divInv(4) != 0.25) std.process.exit(5);
        \\    if (m.DepFloatOps(f32).divHalf(4.0) != 2.0) std.process.exit(6);
        \\    if (!m.DepOps(u8).notOp(0) or m.DepOps(i32).notOp(3)) std.process.exit(7);
        \\    if (!m.DepFloatOps(i32).logicAnd(2, 3) or m.DepFloatOps(i32).logicAnd(2, 0)) std.process.exit(8);
        \\    const cn = m.CustomNum{ .v = 4.0 };
        \\    if (m.DepOps(m.CustomNum).neg(cn).v != -4.0) std.process.exit(9);
        \\    if (m.DepStructOps(m.CustomNum).mulTwo(cn).v != 8.0) std.process.exit(10);
        \\    if (m.DepOps(m.CustomNum).divAB(.{ .v = 12.0 }, cn).v != 3.0) std.process.exit(11);
        \\}
        \\
        ,
    });
    const emit_bin_flag = try std.fmt.allocPrint(allocator, "-femit-bin={s}", .{exe_path});
    defer allocator.free(emit_bin_flag);
    const build_r = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-exe", "-lc", emit_bin_flag, runner_path },
    });
    defer allocator.free(build_r.stdout);
    defer allocator.free(build_r.stderr);
    if (build_r.term != .exited or build_r.term.exited != 0) {
        std.debug.print("wave5 r1 batch1 build-exe failed!\n{s}\n", .{build_r.stderr});
        return error.ZigBuildFailed;
    }
    const run_r = try std.process.run(allocator, io, .{ .argv = &.{exe_path} });
    defer allocator.free(run_r.stdout);
    defer allocator.free(run_r.stderr);
    if (run_r.term != .exited or run_r.term.exited != 0) {
        std.debug.print("wave5 r1 batch1 runtime failed!\n{s}\n", .{run_r.stderr});
        return error.RuntimeCheckFailed;
    }
}

test "wave5 r1 batch2: findings 8-13 (dependent base method vs own member tpl, ref fields, generic fn ns collision, ext constexpr wrap/non-fold, multi-hop tpl typedef ptr, unresolved scalar/bool/T() ctors + ctor lambda *this)" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const hdr_path = try std.fmt.allocPrint(allocator, "{s}/w5_r1_b2_ext.h", .{work_dir});
    defer allocator.free(hdr_path);
    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/w5_r1_b2.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_path = try std.fmt.allocPrint(allocator, "{s}/w5_r1_b2.zig", .{work_dir});
    defer allocator.free(zig_path);
    const sema_path = try std.fmt.allocPrint(allocator, "{s}/w5_r1_b2_sema.zig", .{work_dir});
    defer allocator.free(sema_path);
    const runner_path = try std.fmt.allocPrint(allocator, "{s}/w5_r1_b2_run.zig", .{work_dir});
    defer allocator.free(runner_path);
    const exe_path = try std.fmt.allocPrint(allocator, "{s}/w5_r1_b2_run", .{work_dir});
    defer allocator.free(exe_path);

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = hdr_path,
        .data =
        \\#pragma once
        \\#include <cstdint>
        \\
        \\template <typename T>
        \\struct ExtBase {
        \\    int extHelper(int k) const;
        \\};
        \\
        \\namespace gns {
        \\template <typename T>
        \\T clashFn(double v);
        \\}
        \\
        \\extern int ext_tbl[4];
        \\struct ExtConsts {
        \\    static constexpr uint8_t kWrap = static_cast<uint8_t>(-1000);
        \\    static constexpr int8_t kSign = static_cast<int8_t>(0xFF);
        \\    static const int kFromArr;
        \\};
        \\inline const int ExtConsts::kFromArr = ext_tbl[0];
        \\
        \\template <typename T>
        \\struct ExtSeq {
        \\    using CharType = T;
        \\    using const_iterator = const CharType*;
        \\    const_iterator begin() const;
        \\    const_iterator end() const;
        \\};
        \\
        ,
    });

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = cpp_path,
        .data =
        \\#include "w5_r1_b2_ext.h"
        \\#include <cstdint>
        \\
        \\// Finding 8: inherited external base method vs own member function template
        \\template <typename T>
        \\class Derived : public ExtBase<T> {
        \\public:
        \\    template <typename U>
        \\    U convert(T x) const { return static_cast<U>(x); }
        \\    int run(T x) const {
        \\        return this->extHelper(1) + this->template convert<int>(x);
        \\    }
        \\};
        \\int instantiateDerived(const Derived<double>& d) { return d.run(3.5); }
        \\
        \\// Finding 9: reference FieldDecls (const T&, T&, typedef Ref = const T&)
        \\int readByRef(const int& r) { return r * 2; }
        \\class RefHolder {
        \\public:
        \\    using CRef = const int&;
        \\    RefHolder(const int& c, int& m, CRef r) : c_(c), m_(m), r_(r) {}
        \\    int bumpAndRead() const {
        \\        m_ += 5;
        \\        return c_ + m_ + readByRef(r_);
        \\    }
        \\private:
        \\    const int& c_;
        \\    int& m_;
        \\    CRef r_;
        \\};
        \\
        \\// Finding 10: external generic fn colliding with user function in same namespace
        \\namespace gns {
        \\int clashFn(int x) { return x + 1; }
        \\template <typename T>
        \\struct ClashCaller {
        \\    static T call(double d) { return clashFn<T>(d); }
        \\};
        \\int useBoth(double d) { return clashFn(10) + ClashCaller<int>::call(d); }
        \\}
        \\
        \\// Finding 11: external constexpr negative/overflow wrap & non-folded array init
        \\int readWrappedConsts() {
        \\    return static_cast<int>(ExtConsts::kWrap) + static_cast<int>(ExtConsts::kSign); // 24 + (-1) = 23
        \\}
        \\int readNonFoldedConst() { return ExtConsts::kFromArr; }
        \\
        \\// Finding 12: multi-hop external template member typedef pointer (`const_iterator -> const CharType* -> const T*`)
        \\int sumSeq(const ExtSeq<int>& seq) {
        \\    int acc = 0;
        \\    for (int v : seq) acc += v;
        \\    return acc;
        \\}
        \\
        \\// Finding 13: CXXUnresolvedConstructExpr 0-arg scalar/T(), bool(x), int(flag), and *this inside ctor lambda
        \\template <typename T>
        \\struct UnresolvedCtorTester {
        \\    static int eval(T x, bool flag) {
        \\        double dz = double();
        \\        int iz = int();
        \\        T tz = T();
        \\        bool bx = bool(x);
        \\        int bf = int(flag);
        \\        return int(dz) + iz + int(tz) + (bx ? 10 : 0) + bf;
        \\    }
        \\};
        \\template <typename T>
        \\int testUnresolvedCtors(T x, bool flag) {
        \\    return UnresolvedCtorTester<T>::eval(x, flag);
        \\}
        \\struct CtorLambdaSelf {
        \\    int val;
        \\    int out;
        \\    static int inspect(const CtorLambdaSelf& s) { return s.val + 7; }
        \\    CtorLambdaSelf(int v) : val(v), out(0) {
        \\        auto fn = [this]() { return inspect(*this); };
        \\        out = fn();
        \\    }
        \\};
        \\
        \\int runR1Batch2Runtime() {
        \\    int a = 3, b = 10, c = 4;
        \\    RefHolder rh(a, b, c);
        \\    int r9 = rh.bumpAndRead(); // b becomes 15; 3 + 15 + 8 = 26
        \\    int r11 = readWrappedConsts(); // 24 + (-1) = 23
        \\    int r13a = testUnresolvedCtors<int>(5, true); // 0 + 0 + 0 + 10 + 1 = 11
        \\    int r13b = testUnresolvedCtors<double>(0.0, false); // 0
        \\    CtorLambdaSelf cls(20); // out = 27
        \\    return r9 + r11 + r13a + r13b + cls.out; // 26 + 23 + 11 + 0 + 27 = 87
        \\}
        \\
        ,
    });

    const json_out = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", work_dir },
    });
    defer allocator.free(json_out);

    const res = try CppTranslator.translateJson(allocator, json_out, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer res.deinit(allocator);

    // Finding 11 assertion: `kFromArr` initialized from `ext_tbl[0]` MUST NOT fold to `= 0;`!
    try testing.expect(std.mem.find(u8, res.zig_source, "pub const kFromArr: i32 = 0;") == null);

    // Finding 12 assertion: verify `inferTemplateReturnParam` preserves pointer+const
    // even when `desugaredQualType` is completely absent on the AST call node!
    try testing.expect(std.mem.find(u8, res.zig_source, "?*const _P0") != null);
    {
        const synth_json =
            \\{
            \\  "kind": "TranslationUnitDecl",
            \\  "inner": [
            \\    {
            \\      "id": "0x1",
            \\      "kind": "ClassTemplateDecl",
            \\      "loc": { "file": "synth_ext.h" },
            \\      "name": "SynthSeq",
            \\      "inner": [
            \\        { "id": "0x2", "kind": "TemplateTypeParmDecl", "name": "T" },
            \\        {
            \\          "id": "0x3",
            \\          "kind": "CXXRecordDecl",
            \\          "name": "SynthSeq",
            \\          "tagUsed": "struct",
            \\          "completeDefinition": true,
            \\          "inner": [
            \\            { "id": "0x4", "kind": "TypeAliasDecl", "name": "CharType", "type": { "qualType": "T" } },
            \\            { "id": "0x5", "kind": "TypeAliasDecl", "name": "const_iterator", "type": { "qualType": "const CharType *" } }
            \\          ]
            \\        }
            \\      ]
            \\    },
            \\    {
            \\      "id": "0x10",
            \\      "kind": "FunctionDecl",
            \\      "loc": { "file": "main.cpp" },
            \\      "name": "firstElem",
            \\      "type": { "qualType": "const int *(const SynthSeq<int> &)" },
            \\      "inner": [
            \\        { "id": "0x11", "kind": "ParmVarDecl", "name": "s", "type": { "qualType": "const SynthSeq<int> &" } },
            \\        {
            \\          "id": "0x12",
            \\          "kind": "CompoundStmt",
            \\          "inner": [
            \\            {
            \\              "id": "0x13",
            \\              "kind": "ReturnStmt",
            \\              "inner": [
            \\                {
            \\                  "id": "0x14",
            \\                  "kind": "CXXMemberCallExpr",
            \\                  "type": { "qualType": "const_iterator" },
            \\                  "inner": [
            \\                    {
            \\                      "id": "0x15",
            \\                      "kind": "MemberExpr",
            \\                      "name": "begin",
            \\                      "isArrow": false,
            \\                      "inner": [
            \\                        { "id": "0x16", "kind": "DeclRefExpr", "type": { "qualType": "const SynthSeq<int>" }, "referencedDecl": { "id": "0x11", "kind": "ParmVarDecl", "name": "s" } }
            \\                      ]
            \\                    }
            \\                  ]
            \\                }
            \\              ]
            \\            }
            \\          ]
            \\        }
            \\      ]
            \\    }
            \\  ]
            \\}
        ;
        const synth_res = try CppTranslator.translateJson(allocator, synth_json, .{
            .source_file = "main.cpp",
        }, .{ .io = io });
        defer synth_res.deinit(allocator);
        if (std.mem.find(u8, synth_res.zig_source, "pub fn begin(self: anytype) ?*const _P0") == null) {
            std.debug.print("Finding 12 synth mismatch:\n{s}\n", .{synth_res.zig_source});
            return error.TestUnexpectedResult;
        }
    }

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_path, .data = res.zig_source });
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = sema_path,
        .data =
        \\const m = @import("w5_r1_b2.zig");
        \\fn forceSema(comptime T: type) void {
        \\    switch (@typeInfo(T)) {
        \\        .@"struct" => |s| inline for (s.decl_names) |dname| {
        \\            const ptr = &@field(T, dname);
        \\            if (@TypeOf(ptr.*) == type) forceSema(@field(T, dname));
        \\        },
        \\        else => {},
        \\    }
        \\}
        \\comptime {
        \\    forceSema(m);
        \\    forceSema(m.gns.ClashCaller(i32));
        \\    forceSema(m.gns.ClashCaller(f64));
        \\    forceSema(m.UnresolvedCtorTester(i32));
        \\    forceSema(m.UnresolvedCtorTester(f64));
        \\    forceSema(m.UnresolvedCtorTester(u8));
        \\}
        \\
        ,
    });
    const sema_r = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-obj", "-fno-emit-bin", "-lc", sema_path },
    });
    defer allocator.free(sema_r.stdout);
    defer allocator.free(sema_r.stderr);
    if (sema_r.term != .exited or sema_r.term.exited != 0) {
        std.debug.print("wave5 r1 batch2 deep sema failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            sema_r.stderr,
        });
        return error.ZigBuildFailed;
    }

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = runner_path,
        .data =
        \\const std = @import("std");
        \\const m = @import("w5_r1_b2.zig");
        \\pub fn main() void {
        \\    const got = m.runR1Batch2Runtime();
        \\    if (got != 87) {
        \\        std.debug.print("expected 87, got {d}\n", .{got});
        \\        std.process.exit(1);
        \\    }
        \\    if (m.UnresolvedCtorTester(u8).eval(5, true) != 11) std.process.exit(2);
        \\    if (m.UnresolvedCtorTester(f32).eval(0.0, false) != 0) std.process.exit(3);
        \\}
        \\
        ,
    });
    const emit_bin_flag = try std.fmt.allocPrint(allocator, "-femit-bin={s}", .{exe_path});
    defer allocator.free(emit_bin_flag);
    const build_r = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-exe", "-lc", emit_bin_flag, runner_path },
    });
    defer allocator.free(build_r.stdout);
    defer allocator.free(build_r.stderr);
    if (build_r.term != .exited or build_r.term.exited != 0) {
        std.debug.print("wave5 r1 batch2 build-exe failed!\n{s}\n", .{build_r.stderr});
        return error.ZigBuildFailed;
    }
    const run_r = try std.process.run(allocator, io, .{ .argv = &.{exe_path} });
    defer allocator.free(run_r.stdout);
    defer allocator.free(run_r.stderr);
    if (run_r.term != .exited or run_r.term.exited != 0) {
        std.debug.print("wave5 r1 batch2 runtime failed!\n{s}\n", .{run_r.stderr});
        return error.RuntimeCheckFailed;
    }
}

test "wave5 r2: cyclic ext smart-ptr typedef bound + dependent chained base field call & overloaded base methods" {
    const allocator = testing.allocator;
    const io = testing.io;

    // 1. Cyclic external typedef through `std::unique_ptr` (`CycA -> std::unique_ptr<CycB>`,
    //    `CycB -> CycA`): must terminate cleanly via `resolveExternalRecordKeyDepth` without
    //    resetting recursion depth to 0 or overflowing the stack.
    {
        const synth_json =
            \\{
            \\  "kind": "TranslationUnitDecl",
            \\  "inner": [
            \\    {
            \\      "id": "0x1",
            \\      "kind": "TypeAliasDecl",
            \\      "loc": { "file": "cyc_ext.h" },
            \\      "name": "CycA",
            \\      "type": { "qualType": "std::unique_ptr<CycB>" }
            \\    },
            \\    {
            \\      "id": "0x2",
            \\      "kind": "TypeAliasDecl",
            \\      "loc": { "file": "cyc_ext.h" },
            \\      "name": "CycB",
            \\      "type": { "qualType": "CycA" }
            \\    },
            \\    {
            \\      "id": "0x10",
            \\      "kind": "FunctionDecl",
            \\      "loc": { "file": "main.cpp" },
            \\      "name": "probeCycle",
            \\      "type": { "qualType": "int (CycA &)" },
            \\      "inner": [
            \\        { "id": "0x11", "kind": "ParmVarDecl", "name": "a", "type": { "qualType": "CycA &" } },
            \\        {
            \\          "id": "0x12",
            \\          "kind": "CompoundStmt",
            \\          "inner": [
            \\            {
            \\              "id": "0x13",
            \\              "kind": "ReturnStmt",
            \\              "inner": [
            \\                {
            \\                  "id": "0x14",
            \\                  "kind": "MemberExpr",
            \\                  "name": "val",
            \\                  "isArrow": true,
            \\                  "type": { "qualType": "int" },
            \\                  "inner": [
            \\                    { "id": "0x15", "kind": "DeclRefExpr", "type": { "qualType": "CycA" }, "referencedDecl": { "id": "0x11", "kind": "ParmVarDecl", "name": "a" } }
            \\                  ]
            \\                }
            \\              ]
            \\            }
            \\          ]
            \\        }
            \\      ]
            \\    }
            \\  ]
            \\}
        ;
        const synth_res = try CppTranslator.translateJson(allocator, synth_json, .{
            .source_file = "main.cpp",
        }, .{ .io = io });
        defer synth_res.deinit(allocator);
        try testing.expect(std.mem.find(u8, synth_res.zig_source, "probeCycle") != null);
    }

    // 2. Dependent chained inherited field call (`this->inherited_field.run(1)`) AND
    //    arity-overloaded inherited external base methods (`this->extHelper(1)` vs
    //    `this->extHelper(1, 2)` -> `extHelper` + `extHelper_2`).
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(work_dir);

    const hdr_path = try std.fmt.allocPrint(allocator, "{s}/w5_r2_ext.h", .{work_dir});
    defer allocator.free(hdr_path);
    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/w5_r2.cpp", .{work_dir});
    defer allocator.free(cpp_path);
    const zig_path = try std.fmt.allocPrint(allocator, "{s}/w5_r2.zig", .{work_dir});
    defer allocator.free(zig_path);
    const sema_path = try std.fmt.allocPrint(allocator, "{s}/w5_r2_sema.zig", .{work_dir});
    defer allocator.free(sema_path);

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = hdr_path,
        .data =
        \\#pragma once
        \\struct ExtRunner {
        \\    int run(int x) const;
        \\};
        \\template <typename T>
        \\struct ExtBaseR2 {
        \\    ExtRunner inherited_field;
        \\    int extHelper(int a) const;
        \\    int extHelper(int a, int b) const;
        \\};
        \\
        ,
    });

    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = cpp_path,
        .data =
        \\#include "w5_r2_ext.h"
        \\
        \\template <typename T>
        \\struct ChainedDerived : public ExtBaseR2<T> {
        \\    int callAll() const {
        \\        return this->inherited_field.run(1) + this->extHelper(1) + this->extHelper(1, 2);
        \\    }
        \\};
        \\
        ,
    });

    const json_out = try ClangAst.dumpClangAstJson(allocator, io, .{
        .source_path = cpp_path,
        .extra_args = &.{ "-I", work_dir },
    });
    defer allocator.free(json_out);

    const res = try CppTranslator.translateJson(allocator, json_out, .{
        .source_file = cpp_path,
    }, .{ .io = io });
    defer res.deinit(allocator);

    // `inherited_field` MUST be emitted as a field (NOT a method) on `ExtBaseR2`,
    // and both overloads (`extHelper` and `extHelper_2`) MUST be emitted and called cleanly!
    if (std.mem.find(u8, res.zig_source, "inherited_field: ExtRunner,") == null or
        std.mem.find(u8, res.zig_source, "pub fn extHelper_2(") == null or
        std.mem.find(u8, res.zig_source, ".extHelper_2(1, 2)") == null)
    {
        std.debug.print("wave5 r2 mismatch:\n{s}\n", .{res.zig_source});
        return error.TestUnexpectedResult;
    }

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = zig_path, .data = res.zig_source });
    try Io.Dir.cwd().writeFile(io, .{
        .sub_path = sema_path,
        .data =
        \\const m = @import("w5_r2.zig");
        \\fn forceSema(comptime T: type) void {
        \\    switch (@typeInfo(T)) {
        \\        .@"struct" => |s| inline for (s.decl_names) |dname| {
        \\            const ptr = &@field(T, dname);
        \\            if (@TypeOf(ptr.*) == type) forceSema(@field(T, dname));
        \\        },
        \\        else => {},
        \\    }
        \\}
        \\comptime {
        \\    forceSema(m);
        \\    forceSema(m.ChainedDerived(i32));
        \\    forceSema(m.ChainedDerived(f64));
        \\}
        \\
        ,
    });
    const sema_r = try std.process.run(allocator, io, .{
        .argv = &.{ "zig", "build-obj", "-fno-emit-bin", "-lc", sema_path },
    });
    defer allocator.free(sema_r.stdout);
    defer allocator.free(sema_r.stderr);
    if (sema_r.term != .exited or sema_r.term.exited != 0) {
        std.debug.print("wave5 r2 deep sema failed!\n--- GENERATED ---\n{s}\n--- STDERR ---\n{s}\n", .{
            res.zig_source,
            sema_r.stderr,
        });
        return error.ZigBuildFailed;
    }
}
