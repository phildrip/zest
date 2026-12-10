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
