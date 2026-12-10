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

    var input_paths: std.ArrayList([]const u8) = .empty;
    var json_path: ?[]const u8 = null;
    var output_path: ?[]const u8 = null;
    var out_dir: ?[]const u8 = null;
    var project_root: ?[]const u8 = null;
    var std_version: []const u8 = "c++20";
    var header_scope: ClangAst.HeaderScope = .paired_header;
    var gtest_shim: bool = false;
    var auto_imports: bool = false;
    var follow_headers: bool = false;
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
        } else if (std.mem.eql(u8, arg, "--out-dir") and i + 1 < args.len) {
            i += 1;
            out_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--project-root") and i + 1 < args.len) {
            i += 1;
            project_root = args[i];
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
        } else if (std.mem.eql(u8, arg, "--auto-imports")) {
            auto_imports = true;
        } else if (std.mem.eql(u8, arg, "--follow-headers")) {
            follow_headers = true;
            auto_imports = true;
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
        } else if (!std.mem.startsWith(u8, arg, "-")) {
            try input_paths.append(arena, arg);
        } else {
            try extra_args.append(arena, arg);
        }
    }

    if (input_paths.items.len == 0 and json_path == null) {
        try printUsage(io);
        std.process.exit(1);
    }

    // When `--gtest-shim` is active, materialize lightweight mock gtest.h &
    // gmock.h headers and prepend `-I <shim_dir>` ahead of project include paths
    // so they win over bundled GoogleTest/GoogleMock with zero template bloat.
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

    // Multi-file / directory-mirroring mode (`--out-dir <dir>`):
    // Translates each input path into `<out_dir>/<rel_stem>.zig` (and when
    // `--follow-headers` is set, transitively translates referenced local project
    // headers up to bounded depth 4). All paths are normalized before keying
    // `visited` or mirroring under `out_dir` to prevent `..` path traversal.
    if (out_dir) |od| {
        if (json_path) |jp| {
            // Explicit `--json <file> --out-dir <dir>` support: translate JSON
            // directly into `<out_dir>/<json_stem>.zig` rather than exiting empty.
            const json_bytes = try Io.Dir.cwd().readFileAlloc(io, jp, gpa, .unlimited);
            defer gpa.free(json_bytes);
            const src_for_target = if (input_paths.items.len > 0) input_paths.items[0] else jp;
            const out_file = try computeOutDirTarget(arena, src_for_target, project_root, od);
            const translated = try CppTranslator.translateJson(
                gpa,
                json_bytes,
                .{
                    .source_file = if (input_paths.items.len > 0) input_paths.items[0] else null,
                    .header_scope = header_scope,
                    .include_dirs = include_dirs.items,
                    .project_root = project_root,
                    .extra_headers = extra_headers.items,
                },
                .{
                    .io = io,
                    .preserve_comments = true,
                    .extra_imports = extra_imports.items,
                    .auto_imports = auto_imports,
                    .output_file = out_file,
                    .project_root = project_root,
                    .out_dir = od,
                },
            );
            defer translated.deinit(gpa);
            if (translated.parse_error_count > 0) {
                std.log.warn("{s}: emitted Zig has {d} parse error(s); output left unformatted", .{ out_file, translated.parse_error_count });
            }
            if (std.fs.path.dirname(out_file)) |dir| {
                try Io.Dir.cwd().createDirPath(io, dir);
            }
            try Io.Dir.cwd().writeFile(io, .{
                .sub_path = out_file,
                .data = translated.zig_source,
            });
            return;
        }

        const WorkItem = struct { path: []const u8, depth: usize };
        var queue: std.ArrayList(WorkItem) = .empty;
        var visited: std.StringHashMapUnmanaged(void) = .empty;

        for (input_paths.items) |inp| {
            const norm_inp = try CppTranslator.normalizePosixPath(arena, inp);
            if (!visited.contains(norm_inp)) {
                try visited.put(arena, norm_inp, {});
                try queue.append(arena, .{ .path = norm_inp, .depth = 0 });
            }
        }

        var q_idx: usize = 0;
        while (q_idx < queue.items.len) : (q_idx += 1) {
            const item = queue.items[q_idx];
            const out_file = try computeOutDirTarget(arena, item.path, project_root, od);
            const json_bytes = try ClangAst.dumpClangAstJson(gpa, io, .{
                .source_path = item.path,
                .std_version = std_version,
                .extra_args = clang_args.items,
            });
            defer gpa.free(json_bytes);

            const translated = try CppTranslator.translateJson(
                gpa,
                json_bytes,
                .{
                    .source_file = item.path,
                    .header_scope = header_scope,
                    .include_dirs = include_dirs.items,
                    .project_root = project_root,
                    .extra_headers = extra_headers.items,
                },
                .{
                    .io = io,
                    .preserve_comments = true,
                    .extra_imports = extra_imports.items,
                    .auto_imports = auto_imports,
                    .output_file = out_file,
                    .project_root = project_root,
                    .out_dir = od,
                },
            );
            defer translated.deinit(gpa);

            if (translated.parse_error_count > 0) {
                std.log.warn("{s}: emitted Zig has {d} parse error(s); output left unformatted", .{ out_file, translated.parse_error_count });
            }

            if (std.fs.path.dirname(out_file)) |dir| {
                try Io.Dir.cwd().createDirPath(io, dir);
            }
            try Io.Dir.cwd().writeFile(io, .{
                .sub_path = out_file,
                .data = translated.zig_source,
            });

            if (follow_headers and item.depth < 4) {
                for (translated.referenced_headers) |hdr| {
                    // Prefer a sibling `.cpp` if one exists so out-of-line method
                    // definitions are translated alongside the header; otherwise
                    // translate the header-only `.h` file directly.
                    const raw_cand = try resolveSiblingCppOrHeader(arena, io, hdr);
                    const candidate = try CppTranslator.normalizePosixPath(arena, raw_cand);
                    if (!visited.contains(candidate)) {
                        try visited.put(arena, candidate, {});
                        try queue.append(arena, .{ .path = candidate, .depth = item.depth + 1 });
                    }
                }
            }
        }
        return;
    }

    // Single-file mode (`-o <out.zig>` or stdout).
    const input_path: ?[]const u8 = if (input_paths.items.len > 0) input_paths.items[0] else null;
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
            .project_root = project_root,
            .extra_headers = extra_headers.items,
        },
        .{
            .io = io,
            .preserve_comments = true,
            .extra_imports = extra_imports.items,
            .auto_imports = auto_imports,
            .output_file = output_path,
            .project_root = project_root,
            .out_dir = out_dir,
        },
    );
    defer translated.deinit(gpa);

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

/// Computes `<out_dir>/<rel_stem>.zig` for `input_path`, normalizing all paths
/// first so `..` segments can never escape `out_dir`. Paths outside
/// `project_root` (or when `project_root` is null) flatten safely to
/// `<out_dir>/<basename>.zig`.
fn computeOutDirTarget(
    arena: std.mem.Allocator,
    input_path: []const u8,
    project_root: ?[]const u8,
    out_dir: []const u8,
) ![]const u8 {
    const norm_od = try CppTranslator.normalizePosixPath(arena, out_dir);
    const norm_in = try CppTranslator.normalizePosixPath(arena, input_path);
    const ext = std.fs.path.extension(norm_in);
    const stem_path = norm_in[0 .. norm_in.len - ext.len];
    if (project_root) |pr| {
        const norm_root = try CppTranslator.normalizePosixPath(arena, pr);
        const under_root = std.mem.startsWith(u8, stem_path, norm_root) and
            ((norm_root.len == 1 and norm_root[0] == '/') or
                (stem_path.len > norm_root.len and stem_path[norm_root.len] == '/'));
        if (under_root) {
            const rel_stem = if (norm_root.len == 1 and norm_root[0] == '/')
                stem_path[1..]
            else
                stem_path[norm_root.len + 1 ..];
            // Paranoia guard: verify `rel_stem` contains no `..` traversal segments.
            var safe = rel_stem.len > 0;
            var it = std.mem.splitScalar(u8, rel_stem, '/');
            while (it.next()) |seg| {
                if (std.mem.eql(u8, seg, "..")) {
                    safe = false;
                    break;
                }
            }
            if (safe) {
                return try std.fmt.allocPrint(arena, "{s}/{s}.zig", .{ norm_od, rel_stem });
            }
        }
    }
    const base = std.fs.path.basename(stem_path);
    return try std.fmt.allocPrint(arena, "{s}/{s}.zig", .{ norm_od, base });
}

/// If a sibling `.cpp` exists beside `header_path` (e.g. `foo.h` -> `foo.cpp`),
/// returns the `.cpp` path so paired-header translation emits both header types
/// and out-of-line implementations; otherwise returns a duped copy of `header_path`.
fn resolveSiblingCppOrHeader(arena: std.mem.Allocator, io: Io, header_path: []const u8) ![]const u8 {
    const ext = std.fs.path.extension(header_path);
    const stem = header_path[0 .. header_path.len - ext.len];
    for ([_][]const u8{ ".cpp", ".cc", ".cxx" }) |src_ext| {
        const cand = try std.fmt.allocPrint(arena, "{s}{s}", .{ stem, src_ext });
        if (Io.Dir.cwd().access(io, cand, .{})) |_| {
            return cand;
        } else |_| {}
    }
    return try arena.dupe(u8, header_path);
}

fn printUsage(io: Io) !void {
    try Io.File.stderr().writeStreamingAll(io,
        \\Usage: translate-cpp <input.cpp> [<input2.cpp> ...] [options]
        \\
        \\Options:
        \\  -o <file.zig>           Write translated Zig output to file (default: stdout)
        \\  --out-dir <dir>         Mirror translated .zig outputs under <dir> (supports multiple inputs)
        \\  --project-root <dir>    Project root directory for relative auto-import paths
        \\  --auto-imports          Auto-emit @import("<rel>.zig") for symbols in skipped local headers
        \\  --follow-headers        With --out-dir, transitively translate referenced local headers
        \\  --json <file>           Translate a pre-dumped Clang AST JSON file
        \\  --std=<ver>             C++ standard passed to zig c++ (default: c++20)
        \\  --all-local-headers     Emit all non-system local headers (default: paired header only)
        \\  --main-only             Emit only declarations from the main .cpp file
        \\  --emit-header <path>    Also emit declarations from a specific header (repeatable)
        \\  --gtest-shim            Inject lightweight GTest/GMock shims & lift TEST/TEST_F/TEST_P/EXPECT_THAT
        \\  --import <Sym>=<file>   Emit `const Sym = @import("file").Sym;` at top of output
        \\  -I <dir>                Add include search directory
        \\  -D <macro>              Define preprocessor macro
        \\  -h, --help              Show this help message
        \\
    );
}
