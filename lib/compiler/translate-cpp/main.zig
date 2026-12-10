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
    var extra_args: std.ArrayList([]const u8) = .empty;
    var include_dirs: std.ArrayList([]const u8) = .empty;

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

    const json_bytes: []u8 = if (json_path) |jp|
        try Io.Dir.cwd().readFileAlloc(io, jp, gpa, .unlimited)
    else
        try ClangAst.dumpClangAstJson(gpa, io, .{
            .source_path = input_path.?,
            .std_version = std_version,
            .extra_args = extra_args.items,
        });
    defer gpa.free(json_bytes);

    const translated = try CppTranslator.translateJson(
        gpa,
        json_bytes,
        .{
            .source_file = input_path,
            .include_local_headers = true,
            .include_dirs = include_dirs.items,
        },
        .{
            .io = io,
            .preserve_comments = true,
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
        \\  -o <file.zig>    Write translated Zig output to file (default: stdout)
        \\  --json <file>    Translate a pre-dumped Clang AST JSON file
        \\  --std=<ver>      C++ standard passed to zig c++ (default: c++20)
        \\  -I <dir>         Add include search directory
        \\  -D <macro>       Define preprocessor macro
        \\  -h, --help       Show this help message
        \\
    );
}
