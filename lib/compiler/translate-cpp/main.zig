//! CLI driver for the `zest translate-cpp` proof-of-concept spike.
//!
//! Usage:
//!   zig run lib/compiler/translate-cpp/main.zig -- <input.cpp> [-I <dir> ...] [-o <out.zig>] [--json <ast.json>] [--std=c++20]
//!
//! Invokes `zig c++ -x c++ -std=c++20 -Xclang -ast-dump=json -fsyntax-only`
//! (or reads a pre-dumped Clang AST JSON file via `--json`), filters out
//! implicit builtins and system headers in a single streaming scan, and emits
//! formatted idiomatic Zig.

const std = @import("std");
const Io = std.Io;
const ClangAst = @import("ClangAst.zig");
const CppTranslator = @import("CppTranslator.zig");

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const arena = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(arena);

    var input_path: ?[]const u8 = null;
    var json_path: ?[]const u8 = null;
    var output_path: ?[]const u8 = null;
    var std_version: []const u8 = "c++20";
    var header_scope: ClangAst.HeaderScope = .paired_header;
    var gtest_shim: bool = false;
    var extra_args: std.ArrayList([]const u8) = .empty;
    var include_dirs: std.ArrayList([]const u8) = .empty;
    var extra_headers: std.ArrayList([]const u8) = .empty;
    var extra_imports: std.ArrayList(CppTranslator.ExtraImport) = .empty;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            try printUsage(io);
            return;
        } else if (std.mem.eql(u8, arg, "-o") and i + 1 < args.len) {
            i += 1;
            output_path = args[i];
        } else if (std.mem.eql(u8, arg, "--json") and i + 1 < args.len) {
            i += 1;
            json_path = args[i];
        } else if (std.mem.eql(u8, arg, "--all-local-headers")) {
            header_scope = .all_local;
        } else if (std.mem.eql(u8, arg, "--main-only")) {
            header_scope = .main_only;
        } else if (std.mem.eql(u8, arg, "--emit-header") and i + 1 < args.len) {
            i += 1;
            try extra_headers.append(arena, args[i]);
        } else if (std.mem.eql(u8, arg, "--gtest-shim")) {
            gtest_shim = true;
        } else if (std.mem.eql(u8, arg, "--import")) {
            if (i + 1 >= args.len) {
                std.log.err("--import requires an argument of the form <Symbol>=<file.zig>", .{});
                std.process.exit(1);
            }
            i += 1;
            const spec = args[i];
            const eq_idx = std.mem.findScalar(u8, spec, '=') orelse {
                std.log.err("invalid --import '{s}': expected <Symbol>=<file.zig>", .{spec});
                std.process.exit(1);
            };
            const sym = spec[0..eq_idx];
            const mod_path = spec[eq_idx + 1 ..];
            if (sym.len == 0 or mod_path.len == 0) {
                std.log.err("invalid --import '{s}': both symbol and module path must be non-empty", .{spec});
                std.process.exit(1);
            }
            try extra_imports.append(arena, .{
                .symbol = sym,
                .module_path = mod_path,
            });
        } else if (std.mem.startsWith(u8, arg, "--std=")) {
            std_version = arg["--std=".len..];
        } else if (std.mem.eql(u8, arg, "-I") and i + 1 < args.len) {
            i += 1;
            try extra_args.append(arena, "-I");
            try extra_args.append(arena, args[i]);
            try include_dirs.append(arena, args[i]);
        } else if (std.mem.startsWith(u8, arg, "-I")) {
            try extra_args.append(arena, arg);
            try include_dirs.append(arena, arg[2..]);
        } else if (std.mem.startsWith(u8, arg, "-D")) {
            try extra_args.append(arena, arg);
        } else if (input_path == null) {
            input_path = arg;
        } else {
            try extra_args.append(arena, arg);
        }
    }

    if (input_path == null and json_path == null) {
        try printUsage(io);
        std.process.exit(1);
    }

    // When `--gtest-shim` is active, materialize a tiny temporary mock gtest.h
    // and prepend `-I <shim_dir>` ahead of project include paths so it wins
    // over any bundled GoogleTest headers with zero template bloat.
    var shim_dir_owned: ?[]u8 = null;
    defer if (shim_dir_owned) |sd| {
        Io.Dir.cwd().deleteTree(io, sd) catch {};
        gpa.free(sd);
    };
    var clang_args: std.ArrayList([]const u8) = .empty;
    if (gtest_shim and json_path == null) {
        var rand_buf: [8]u8 = undefined;
        io.random(&rand_buf);
        const rand_hex = std.fmt.bytesToHex(rand_buf, .lower);
        const sd = try std.fmt.allocPrint(gpa, "/tmp/zest-gtest-shim-{s}", .{rand_hex});
        shim_dir_owned = sd;
        try ClangAst.writeGtestShimHeaders(io, sd);
        try clang_args.appendSlice(arena, &.{ "-I", sd });
    }
    try clang_args.appendSlice(arena, extra_args.items);

    const json_bytes: []u8 = if (json_path) |jp|
        try Io.Dir.cwd().readFileAlloc(io, jp, gpa, .unlimited)
    else
        try ClangAst.dumpClangAstJson(gpa, io, .{
            .source_path = input_path.?,
            .std_version = std_version,
            .extra_args = clang_args.items,
        });
    defer gpa.free(json_bytes);

    const translated = try CppTranslator.translateJson(
        gpa,
        json_bytes,
        .{
            .source_file = input_path,
            .header_scope = header_scope,
            .include_dirs = include_dirs.items,
            .extra_headers = extra_headers.items,
        },
        .{
            .io = io,
            .preserve_comments = true,
            .extra_imports = extra_imports.items,
        },
    );
    defer gpa.free(translated.zig_source);

    if (translated.parse_error_count > 0) {
        std.log.warn("emitted Zig has {d} parse error(s); output left unformatted", .{translated.parse_error_count});
    }

    if (output_path) |out_p| {
        if (std.fs.path.dirname(out_p)) |dir| {
            try Io.Dir.cwd().createDirPath(io, dir);
        }
        try Io.Dir.cwd().writeFile(io, .{
            .sub_path = out_p,
            .data = translated.zig_source,
        });
    } else {
        try Io.File.stdout().writeStreamingAll(io, translated.zig_source);
    }
}

fn printUsage(io: Io) !void {
    try Io.File.stderr().writeStreamingAll(io,
        \\Usage: translate-cpp <input.cpp> [options]
        \\
        \\Options:
        \\  -o <file.zig>           Write translated Zig output to file (default: stdout)
        \\  --json <file>           Translate a pre-dumped Clang AST JSON file
        \\  --std=<ver>             C++ standard passed to zig c++ (default: c++20)
        \\  --all-local-headers     Emit all non-system local headers (default: paired header only)
        \\  --main-only             Emit only declarations from the main .cpp file
        \\  --emit-header <path>    Also emit declarations from a specific header (repeatable)
        \\  --gtest-shim            Inject lightweight GTest shim & lift TEST/EXPECT_* to Zig tests
        \\  --import <Sym>=<file>   Emit `const Sym = @import("file").Sym;` at top of output
        \\  -I <dir>                Add include search directory
        \\  -D <macro>              Define preprocessor macro
        \\  -h, --help              Show this help message
        \\
    );
}
