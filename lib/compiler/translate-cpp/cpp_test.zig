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
    // 2.3 checks
    try testing.expect(std.mem.find(u8, res.zig_source, "TODO(inheritance): concrete base class `ConcreteBase`") != null);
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
        .argv = &.{ "zig", "test", zig_gen_path },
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
