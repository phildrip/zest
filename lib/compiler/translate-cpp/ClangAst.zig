//! Clang C++ AST JSON frontend driver and streaming declaration filter.
//!
//! Why this exists:
//! Clang 22 (bundled inside `zig c++`) provides a complete C++20/23 semantic
//! frontend — overload resolution, template instantiation, `auto` deduction,
//! implicit casts, constructor/destructor binding, and bundled libc++ — with
//! zero C++ build dependencies when invoked via `-Xclang -ast-dump=json`.
//!
//! However, including even modest C/C++ standard headers inflates the raw AST
//! JSON dump dramatically (40 MB for `<math.h>`/`<stdio.h>`, 490+ MB for
//! libc++ `<span>`/`<array>`). Rather than materializing a full DOM for the
//! entire translation unit, `extractUserDecls` performs a single linear byte
//! scan over `TranslationUnitDecl.inner`, tracking Clang's stateful
//! `LastLocFilename` compression and parsing *only* the top-level declarations
//! that belong to user source files or local project headers.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;

pub const DumpOptions = struct {
    /// Path to the C++ source file to parse.
    source_path: []const u8,
    /// C++ standard flag (e.g. "c++20", "c++17").
    std_version: []const u8 = "c++20",
    /// Extra compiler arguments forwarded to `zig c++` (e.g. `-I`, `-D`).
    extra_args: []const []const u8 = &.{},
    /// Path to the `zig` executable. Defaults to `"zig"` resolved via PATH.
    zig_exe: []const u8 = "zig",
    /// Emit Clang stderr diagnostics via `std.log.err` on failure (default true).
    /// Tests deliberately triggering `error.ClangFailed` may set this to `false`
    /// and inspect `stderr_out` instead so Zig's test runner does not fail on
    /// expected error logs.
    log_errors: bool = true,
    /// Optional buffer populated with Clang's (bounded) stderr diagnostic sample
    /// when `streamClangAstDecls` or `dumpClangAstJson` runs.
    stderr_out: ?*std.ArrayList(u8) = null,
};

/// Controls which non-system headers are retained alongside `source_file`
/// during streaming Clang AST filtering.
///
/// Why `.paired_header` is the default:
/// Real C++ projects (e.g. PDFium, Chromium) include dozens of local utility
/// headers (`span.h`, `safe_math.h`, `byteorder.h`) in every `.cpp` file.
/// Translating only `foo.cpp` + its paired `foo.h` prevents 10-50x header bloat
/// while letting `CppTranslator` lift vocabulary types (`pdfium::span`,
/// `CheckedNumeric`, etc.) directly to idiomatic Zig.
pub const HeaderScope = enum {
    /// Emit `source_file` plus its paired header in the same directory
    /// (`foo.cpp` <-> `foo.h` / `.hpp` / `.hh` / `.hxx`) and `extra_headers`.
    paired_header,
    /// Emit `source_file` plus all non-system headers under `source_file`'s
    /// directory or any configured `include_dirs`.
    all_local,
    /// Emit only declarations originating in `source_file` and `extra_headers`.
    main_only,
};

pub const FilterOptions = struct {
    /// Main C++ source path. When null (e.g. synthetic JSON unit tests), all
    /// non-implicit top-level declarations are kept.
    source_file: ?[]const u8 = null,
    /// Scoping policy for non-system project headers. Defaults to `.paired_header`.
    header_scope: HeaderScope = .paired_header,
    /// Legacy switch: setting `false` restricts to `.main_only` when
    /// `header_scope` is left at its default.
    include_local_headers: bool = true,
    /// Additional project include directories whose headers are kept in
    /// `.all_local` mode and indexed for cross-module auto-imports.
    include_dirs: []const []const u8 = &.{},
    /// Optional project root directory used to recognize local project headers
    /// during zero-DOM external symbol indexing (`--project-root`).
    project_root: ?[]const u8 = null,
    /// Extra header paths (exact match or path-suffix match, e.g. `"agg_array.h"`)
    /// explicitly included regardless of `header_scope` (`--emit-header`).
    extra_headers: []const []const u8 = &.{},
    /// When true (`--follow-included-sources`), retain non-system included C/C++
    /// source files (`.c`/`.cc`/`.cpp`/`.cxx`) alongside `source_file`, supporting
    /// amalgamated translation units such as `harfbuzz.cc`.
    follow_included_sources: bool = false,
};

/// Positional template parameter descriptor recorded during the zero-DOM byte
/// scan over a skipped `ClassTemplateDecl`, preserving whether each parameter
/// is a non-type value parameter (`unsigned S = 6`, `size_t N`) vs a type
/// parameter (`class T`), along with any default argument literal or type.
pub const ExternalTemplateParam = struct {
    name: []const u8 = "",
    is_non_type: bool = false,
    /// True when a non-type template parameter has an integral type (`int`,
    /// `size_t`, `unsigned`, etc.) suitable for array dimensions — false for
    /// `bool`, pointer, or reference non-type parameters.
    is_integral: bool = true,
    default_arg: ?[]const u8 = null,
};

/// Lightweight field summary captured from a skipped complete record/template
/// during the zero-DOM AST byte scan so demand-driven external structs emit
/// exact field types without parsing full header DOMs.
pub const ExternalField = struct {
    name: []const u8,
    qual_type: []const u8,
    desugared_qual_type: []const u8 = "",
};

/// Lightweight method signature summary captured from a skipped complete record
/// or class template, enabling both exact external method synthesis and
/// non-const reference parameter passing (`int& out` -> `&out`) at call sites.
pub const ExternalMethod = struct {
    decl_id: []const u8 = "",
    name: []const u8,
    qual_type: []const u8,
    is_static: bool = false,
    is_const: bool = false,
};

/// Member `using` / `typedef` alias captured from a complete skipped external
/// class or class template (e.g. `using Elem = T;`, `using CharT = wchar_t;`),
/// enabling exact template-parameter and concrete-type resolution even when
/// Clang omits `desugaredQualType` on pointer-to-typedef call expressions.
pub const ExternalMemberTypedef = struct {
    name: []const u8,
    qual_type: []const u8,
    desugared_qual_type: []const u8 = "",
};

/// Classification of a skipped external header declaration indexed during the
/// zero-DOM AST byte scan. Drives demand-driven Zig emission (exact typedefs,
/// evaluated enum constants, sized struct/union placeholders vs opaque types,
/// generic template stubs, and external functions/namespaces) without dumping
/// full included headers.
pub const ExternalDeclKind = enum {
    record,
    class_template,
    enum_decl,
    enum_const,
    typedef,
    function,
    variable,
    namespace,
};

/// Lightweight external symbol record collected during `extractUserDecls`'s
/// zero-DOM byte scan over skipped local project and non-STL C/POSIX headers.
///
/// Why this exists:
/// When translating a `.cpp` under `.paired_header` / `.main_only` scoping,
/// declarations in included headers are intentionally skipped to prevent
/// 10-50x AST bloat. Recording lightweight metadata (kind, Clang ID, name,
/// owning header, namespace prefix, underlying typedef/function/var `qualType`,
/// evaluated `EnumConstantDecl` integer value, and template parameter descriptors)
/// lets `CppTranslator` both auto-wire cross-module `@import("<rel>.zig")`
/// bindings AND demand-emit ONLY transitively referenced external declarations
/// in standalone zero-AI mode without calling `std.json.parseFromSlice`.
pub const ExternalSymbol = struct {
    name: []const u8,
    file: []const u8,
    kind: ExternalDeclKind = .record,
    /// Clang AST node hex ID (`"0x..."`) for O(1) exact decl lookup.
    decl_id: []const u8 = "",
    is_namespace: bool = false,
    is_class_template: bool = false,
    is_enum: bool = false,
    is_scoped_enum: bool = false,
    is_union: bool = false,
    /// True when declared inside an `extern "C"` `LinkageSpecDecl` block, so
    /// C function-pointer typedefs (e.g. FreeType/libjpeg callbacks) emit `callconv(.c)`.
    is_extern_c: bool = false,
    /// True when the owning header is outside the local project (e.g. C/POSIX
    /// `/usr/include/...` or `-isystem`), so `--auto-imports` never emits
    /// `@import(...)` for system headers while demand-driven emission still
    /// resolves `off_t`, `REG_ESPACE`, `tdata_t`, etc.
    is_system_header: bool = false,
    /// True for full definitions (`completeDefinition: true`, functions,
    /// typedefs, vars, defined enums/class templates) vs bare forward declarations
    /// (`class Foo;`, `template <class T> class Bar;`), so auto-imports always
    /// resolve to the defining header.
    is_definition: bool = true,
    /// Enclosing C++ namespace or parent-record path (e.g. `"pdfium::agg"` or
    /// `"CFX_Path"`), or `""` at file scope.
    ns_prefix: []const u8 = "",
    /// Underlying `type.qualType` for typedefs, functions, vars, or fixed enum type.
    qual_type: []const u8 = "",
    /// Underlying `type.desugaredQualType` when Clang provides one.
    desugared_qual_type: []const u8 = "",
    /// Exact Clang-evaluated integer value string (e.g. `"12"`, `"-1"`) for an
    /// `EnumConstantDecl` (including C +1 auto-increment across siblings).
    enum_const_value: ?[]const u8 = null,
    /// Owning enum name when this symbol is an unscoped `EnumConstantDecl`,
    /// enabling `const kVal = _mod.EnumName.k_val;` re-exports.
    enum_owner: []const u8 = "",
    /// Clang ID of the owning `EnumDecl` when an unscoped `EnumConstantDecl`
    /// came from a still-anonymous `enum { ... }`, allowing a subsequent
    /// `TypedefDecl` (`typedef enum { ... } Name;`) to back-patch `enum_owner`.
    enum_decl_id: []const u8 = "",
    /// Positional template parameter metadata for a skipped `ClassTemplateDecl`.
    template_params: []const ExternalTemplateParam = &.{},
    /// Direct `FieldDecl` summaries captured from complete skipped records/templates.
    fields: []const ExternalField = &.{},
    /// Direct `CXXMethodDecl` signature summaries captured from complete skipped records/templates.
    methods: []const ExternalMethod = &.{},
    /// Direct member `TypeAliasDecl` / `TypedefDecl` summaries from complete skipped records/templates.
    member_typedefs: []const ExternalMemberTypedef = &.{},
    /// Direct C++ base-class `qualType` strings from `"bases": [...]` on complete `CXXRecordDecl`s.
    base_names: []const []const u8 = &.{},
};

pub const ParsedDecls = struct {
    arena: std.heap.ArenaAllocator,
    decls: []const std.json.Value,
    /// Resolved origin file path for each declaration in `decls` (tracks
    /// Clang's stateful `LastLocFilename` inheritance so comment extraction
    /// always knows which source file owns each top-level node).
    decl_files: []const ?[]const u8,
    /// Zero-DOM symbol index of declarations skipped in non-system local project
    /// headers, used for automatic cross-module `@import(...)` emission.
    external_symbols: []const ExternalSymbol = &.{},

    pub fn deinit(self: *ParsedDecls) void {
        self.arena.deinit();
    }
};

pub const DumpError = error{
    ClangFailed,
    ZigBuiltWithoutLlvm,
    OutOfMemory,
} || std.process.RunError;

/// Builds the `zig c++ -x c++ -std=<ver> -Xclang -ast-dump=json -fsyntax-only`
/// argv list shared by both buffered (`dumpClangAstJson`) and streaming
/// (`streamClangAstDecls`) Clang AST drivers.
fn buildClangAstArgv(
    allocator: Allocator,
    options: DumpOptions,
    std_flag: []const u8,
) Allocator.Error!std.ArrayList([]const u8) {
    var argv: std.ArrayList([]const u8) = .empty;
    errdefer argv.deinit(allocator);

    try argv.ensureTotalCapacity(allocator, 9 + options.extra_args.len);
    argv.appendSliceAssumeCapacity(&.{
        options.zig_exe,
        "c++",
        "-x",
        "c++",
        std_flag,
        "-Xclang",
        "-ast-dump=json",
        "-fsyntax-only",
    });
    argv.appendSliceAssumeCapacity(options.extra_args);
    argv.appendAssumeCapacity(options.source_path);
    return argv;
}

/// Runs `zig c++ -x c++ -std=<ver> -Xclang -ast-dump=json -fsyntax-only` on
/// `options.source_path` and returns the raw stdout JSON bytes.
///
/// Prefer `streamClangAstDecls` for live translation so 100–500 MB STL AST dumps
/// are filtered directly from the pipe without materializing the full JSON in RAM.
///
/// Quirk handled here:
/// `zig c++` delegates to Clang `-cc1`, where `-Xclang -ast-dump=json` replaces
/// object code emission with AST JSON dumping. After Clang succeeds and flushes
/// valid JSON to stdout, Zig's cache wrapper attempts to rename the expected
/// `.o` output and exits with status 1 (`failed to rename '...o'`). We inspect
/// stderr to distinguish that harmless driver quirk from real Clang C++ errors.
pub fn dumpClangAstJson(
    allocator: Allocator,
    io: Io,
    options: DumpOptions,
) DumpError![]u8 {
    const std_flag = try allocator.print("-std={s}", .{options.std_version});
    defer allocator.free(std_flag);

    var argv = try buildClangAstArgv(allocator, options, std_flag);
    defer argv.deinit(allocator);

    const result = try std.process.run(allocator, io, .{
        .argv = argv.items,
        .stdout_limit = .unlimited,
        .stderr_limit = .unlimited,
    });
    defer allocator.free(result.stderr);
    errdefer allocator.free(result.stdout);

    const trimmed = std.mem.trimStart(u8, result.stdout, " \t\r\n");
    if (options.stderr_out) |out_buf| {
        try out_buf.appendSlice(allocator, result.stderr);
    }
    if (trimmed.len == 0 and isNoLlvmError(result.stderr)) {
        return error.ZigBuiltWithoutLlvm;
    }

    if (hasRealClangErrors(result.stderr)) {
        if (options.log_errors) {
            std.log.err("clang failed on {s}:\n{s}", .{ options.source_path, result.stderr });
        }
        return error.ClangFailed;
    }

    if (trimmed.len == 0 or trimmed[0] != '{') {
        if (isNoLlvmError(result.stderr)) return error.ZigBuiltWithoutLlvm;
        if (options.log_errors) {
            std.log.err("clang produced no AST JSON for {s}:\n{s}", .{ options.source_path, result.stderr });
        }
        return error.ClangFailed;
    }

    return result.stdout;
}

/// Detects when `zig c++` failed because the invoked `zig` binary was built
/// without LLVM/Clang extensions (e.g. a `-Dno-llvm` compiler dev build).
pub fn isNoLlvmError(stderr: []const u8) bool {
    return std.mem.find(u8, stderr, "ZigCompilerNotBuiltWithLLVMExtensions") != null or
        std.mem.find(u8, stderr, "aro does not support compiling C") != null or
        std.mem.find(u8, stderr, "compiler built without LLVM extensions") != null;
}

/// Returns true if a single stderr line is a genuine Clang diagnostic error,
/// ignoring Zig's harmless `.o` cache-rename error triggered by `-ast-dump=json`.
fn lineHasRealClangError(line: []const u8) bool {
    if (std.mem.find(u8, line, ": error:") != null or
        std.mem.find(u8, line, ": fatal error:") != null)
    {
        if (std.mem.find(u8, line, "failed to rename '") != null) return false;
        return true;
    }
    return false;
}

/// Returns true if `stderr` contains any genuine Clang diagnostic error,
/// ignoring Zig's harmless `.o` cache-rename error triggered by `-ast-dump=json`.
fn hasRealClangErrors(stderr: []const u8) bool {
    var lines = std.mem.splitScalar(u8, stderr, '\n');
    while (lines.next()) |line| {
        if (lineHasRealClangError(line)) return true;
    }
    return false;
}

/// Spawns `zig c++ -x c++ -std=<ver> -Xclang -ast-dump=json -fsyntax-only` and
/// streams its stdout pipe incrementally through `StreamingDeclExtractor` while
/// concurrently draining stderr via `Io.File.MultiReader` (preventing stderr
/// pipe deadlocks even on megabytes of Clang warnings).
///
/// Why this exists:
/// Giant C++20 headers (`<vector>`, `<algorithm>`, `<span>`) produce 100–500 MB
/// of raw Clang AST JSON. Rather than buffering the entire stdout dump in RAM,
/// we decide at each top-level declaration's `"inner": [` header (~200 bytes)
/// whether to keep it, index its local-header symbols, or stream-drop its body
/// in O(1) memory while preserving exact `LastLocFilename` tracking.
pub fn streamClangAstDecls(
    allocator: Allocator,
    io: Io,
    dump_opts: DumpOptions,
    filter: FilterOptions,
) !ParsedDecls {
    const std_flag = try allocator.print("-std={s}", .{dump_opts.std_version});
    defer allocator.free(std_flag);

    var argv = try buildClangAstArgv(allocator, dump_opts, std_flag);
    defer argv.deinit(allocator);

    var child = try std.process.spawn(io, .{
        .argv = argv.items,
        .stdin = .ignore,
        .stdout = .pipe,
        .stderr = .pipe,
    });
    defer child.kill(io);

    var multi_reader_buffer: Io.File.MultiReader.Buffer(2) = undefined;
    var multi_reader: Io.File.MultiReader = undefined;
    multi_reader.init(allocator, io, multi_reader_buffer.toStreams(), &.{ child.stdout.?, child.stderr.? });
    defer multi_reader.deinit();

    const stdout_reader = multi_reader.reader(0);
    const stderr_reader = multi_reader.reader(1);

    var extractor: StreamingDeclExtractor = .init(allocator, filter);
    defer extractor.deinit();

    var stderr_mon: StderrMonitor = .init(allocator);
    defer stderr_mon.deinit();

    var ast_parse_err: ?anyerror = null;
    const chunk_reserve: usize = 64 * 1024;
    while (multi_reader.fill(chunk_reserve, .none)) |_| {
        const err_bytes = stderr_reader.buffered();
        if (err_bytes.len > 0) {
            try stderr_mon.feed(err_bytes);
            stderr_reader.tossBuffered();
        }
        const out_bytes = stdout_reader.buffered();
        if (out_bytes.len > 0) {
            if (ast_parse_err == null) {
                extractor.feed(out_bytes) catch |e| {
                    // Continue draining stderr + stdout to EOF so we can
                    // distinguish Clang/no-LLVM failures from truncated JSON.
                    ast_parse_err = e;
                };
            }
            stdout_reader.tossBuffered();
        }
    } else |err| switch (err) {
        error.EndOfStream => {},
        else => |e| return e,
    }

    // Drain any final bytes buffered before EndOfStream.
    if (stderr_reader.buffered().len > 0) {
        try stderr_mon.feed(stderr_reader.buffered());
        stderr_reader.tossBuffered();
    }
    if (stdout_reader.buffered().len > 0) {
        if (ast_parse_err == null) {
            extractor.feed(stdout_reader.buffered()) catch |e| {
                ast_parse_err = e;
            };
        }
        stdout_reader.tossBuffered();
    }

    try multi_reader.checkAnyError();
    _ = try child.wait(io);
    try stderr_mon.finish();

    if (dump_opts.stderr_out) |out_buf| {
        try out_buf.appendSlice(allocator, stderr_mon.sample());
    }

    if (stderr_mon.has_no_llvm_error and !extractor.saw_inner) {
        return error.ZigBuiltWithoutLlvm;
    }

    if (stderr_mon.has_real_error) {
        if (dump_opts.log_errors) {
            std.log.err("clang failed on {s}:\n{s}", .{ dump_opts.source_path, stderr_mon.sample() });
        }
        return error.ClangFailed;
    }

    if (ast_parse_err) |e| {
        if (e == error.OutOfMemory) return error.OutOfMemory;
        if (!extractor.saw_root_brace) {
            if (stderr_mon.has_no_llvm_error) return error.ZigBuiltWithoutLlvm;
            if (dump_opts.log_errors) {
                std.log.err("clang produced no AST JSON for {s}:\n{s}", .{ dump_opts.source_path, stderr_mon.sample() });
            }
            return error.ClangFailed;
        }
        if (dump_opts.log_errors) {
            std.log.err("clang produced malformed AST JSON for {s} ({t}):\n{s}", .{ dump_opts.source_path, e, stderr_mon.sample() });
        }
        return error.InvalidAstJson;
    }

    if (!extractor.saw_root_brace) {
        if (stderr_mon.has_no_llvm_error) return error.ZigBuiltWithoutLlvm;
        if (dump_opts.log_errors) {
            std.log.err("clang produced no AST JSON for {s}:\n{s}", .{ dump_opts.source_path, stderr_mon.sample() });
        }
        return error.ClangFailed;
    }

    return extractor.finish() catch |err| switch (err) {
        error.InvalidAstJson => {
            if (dump_opts.log_errors) {
                std.log.err("clang produced incomplete AST JSON for {s}:\n{s}", .{ dump_opts.source_path, stderr_mon.sample() });
            }
            return error.ClangFailed;
        },
        else => |e| return e,
    };
}

/// Incremental, memory-bounded stderr scanner for Clang subprocesses.
///
/// Why this exists:
/// Noisy C++ headers can emit megabytes of warnings on stderr. Checking each
/// line as it arrives and capping retained diagnostic text prevents both pipe
/// deadlocks and unbounded RAM growth while guaranteeing real error lines are
/// never missed or lost to warning truncation.
const StderrMonitor = struct {
    const max_sample_bytes: usize = 64 * 1024;
    const max_error_tail_bytes: usize = 16 * 1024;
    const max_line_bytes: usize = 4096;

    allocator: Allocator,
    line_buf: std.ArrayList(u8) = .empty,
    sample_buf: std.ArrayList(u8) = .empty,
    error_tail_buf: std.ArrayList(u8) = .empty,
    truncated: bool = false,
    has_real_error: bool = false,
    has_no_llvm_error: bool = false,

    fn init(allocator: Allocator) StderrMonitor {
        return .{ .allocator = allocator };
    }

    fn deinit(self: *StderrMonitor) void {
        self.line_buf.deinit(self.allocator);
        self.sample_buf.deinit(self.allocator);
        self.error_tail_buf.deinit(self.allocator);
    }

    fn feed(self: *StderrMonitor, bytes: []const u8) Allocator.Error!void {
        var i: usize = 0;
        while (i < bytes.len) {
            if (std.mem.findScalarPos(u8, bytes, i, '\n')) |nl| {
                try self.appendLineFragment(bytes[i..nl]);
                try self.flushLine();
                i = nl + 1;
            } else {
                try self.appendLineFragment(bytes[i..]);
                break;
            }
        }
    }

    fn finish(self: *StderrMonitor) Allocator.Error!void {
        if (self.line_buf.items.len > 0) {
            try self.flushLine();
        }
        if (self.error_tail_buf.items.len > 0) {
            try self.sample_buf.appendSlice(self.allocator, self.error_tail_buf.items);
            self.error_tail_buf.clearRetainingCapacity();
        }
    }

    fn sample(self: *const StderrMonitor) []const u8 {
        return self.sample_buf.items;
    }

    fn appendLineFragment(self: *StderrMonitor, frag: []const u8) Allocator.Error!void {
        if (self.line_buf.items.len >= max_line_bytes) return;
        const room = max_line_bytes - self.line_buf.items.len;
        const take = @min(frag.len, room);
        try self.line_buf.appendSlice(self.allocator, frag[0..take]);
    }

    fn flushLine(self: *StderrMonitor) Allocator.Error!void {
        const line = self.line_buf.items;
        const is_no_llvm = isNoLlvmError(line);
        const is_err = lineHasRealClangError(line);
        if (is_no_llvm) self.has_no_llvm_error = true;
        if (is_err) self.has_real_error = true;

        if (!self.truncated and self.sample_buf.items.len + line.len + 1 <= max_sample_bytes) {
            try self.sample_buf.appendSlice(self.allocator, line);
            try self.sample_buf.append(self.allocator, '\n');
        } else {
            if (!self.truncated) {
                self.truncated = true;
                try self.sample_buf.appendSlice(self.allocator, "... (stderr truncated)\n");
            }
            if ((is_err or is_no_llvm) and self.error_tail_buf.items.len + line.len + 1 <= max_error_tail_bytes) {
                try self.error_tail_buf.appendSlice(self.allocator, line);
                try self.error_tail_buf.append(self.allocator, '\n');
            }
        }
        self.line_buf.clearRetainingCapacity();
    }
};

/// Chunk-driven streaming Clang AST JSON filter.
///
/// How it avoids buffering 100–500 MB dumps in RAM:
/// 1. Locates `TranslationUnitDecl.inner` (`[`) in the incoming byte stream.
/// 2. For each top-level `{ ... }` declaration, buffers only its header fields
///    up to depth-1 `"inner": [` (~200 bytes) and runs `peekDeclMeta`.
/// 3. If the declaration is kept (user `.cpp` / paired header) or belongs to a
///    skipped local project header (for zero-DOM `collectExternalSymbols`), it
///    buffers that single object, processes it via the shared logic, and
///    immediately recycles the scratch buffer.
/// 4. If the declaration is implicit or from a system/STL header (e.g. a 200 MB
///    `namespace std` block), it discards the scratch buffer immediately and
///    stream-skips the remainder in O(1) memory while tracking brace depth and
///    Clang's stateful `LastLocFilename` (ignoring `"includedFrom"`).
pub const StreamingDeclExtractor = struct {
    /// Release unusually large `obj_buf` allocations instead of retaining them
    /// across subsequent tiny declarations.
    const max_retained_obj_capacity: usize = 4 * 1024 * 1024;

    const Phase = enum {
        find_root_inner,
        in_inner_array,
        buffer_obj,
        skip_obj,
        done,
    };

    const InnerKeyStep = enum { idle, after_inner_key, after_colon };
    const SkipKeyStep = enum { idle, after_key, after_colon };
    const SkipKey = enum { none, file, included_from };
    const SkipStrMode = enum { ignore, key, file_val };

    allocator: Allocator,
    filter: FilterOptions,
    arena: std.heap.ArenaAllocator,
    arena_transferred: bool = false,

    decls: std.ArrayList(std.json.Value) = .empty,
    decl_files: std.ArrayList(?[]const u8) = .empty,
    ext_syms: std.ArrayList(ExternalSymbol) = .empty,

    /// Scratch buffer holding at most ONE kept or local-project-header top-level
    /// declaration object (or the ~200-byte metadata prefix of a skipped decl).
    obj_buf: std.ArrayList(u8) = .empty,
    /// Persistent owned copy of Clang's stateful `LastLocFilename` (`cur_file`).
    cur_file_buf: std.ArrayList(u8) = .empty,
    has_cur_file: bool = false,

    phase: Phase = .find_root_inner,
    saw_root_brace: bool = false,
    saw_inner: bool = false,

    // Shared JSON scanner state across chunk boundaries
    depth: usize = 0,
    obj_brace_depth: usize = 0,
    obj_bracket_depth: usize = 0,
    in_string: bool = false,
    escaped: bool = false,

    // Fixed-size key matcher for `"inner"`, `"file"`, and `"includedFrom"`
    capturing_key: bool = false,
    key_buf: [16]u8 = undefined,
    key_len: u8 = 0,
    key_overflow: bool = false,

    // `find_root_inner` / `buffer_obj` `"inner": [` detector
    inner_step: InnerKeyStep = .idle,
    decided_buffer_all: bool = false,

    // `skip_obj` O(1) dropper + `LastLocFilename` tracker
    included_from_brace_depth: ?usize = null,
    skip_str_mode: SkipStrMode = .ignore,
    skip_step: SkipKeyStep = .idle,
    pending_key: SkipKey = .none,

    pub fn init(allocator: Allocator, filter: FilterOptions) StreamingDeclExtractor {
        return .{
            .allocator = allocator,
            .filter = filter,
            .arena = std.heap.ArenaAllocator.init(allocator),
        };
    }

    pub fn deinit(self: *StreamingDeclExtractor) void {
        self.obj_buf.deinit(self.allocator);
        self.cur_file_buf.deinit(self.allocator);
        if (!self.arena_transferred) {
            self.arena.deinit();
        }
    }

    fn curFile(self: *const StreamingDeclExtractor) ?[]const u8 {
        if (!self.has_cur_file) return null;
        return self.cur_file_buf.items;
    }

    fn setCurFile(self: *StreamingDeclExtractor, path: []const u8) Allocator.Error!void {
        self.cur_file_buf.clearRetainingCapacity();
        try self.cur_file_buf.appendSlice(self.allocator, path);
        self.has_cur_file = true;
    }

    fn resetObjBuf(self: *StreamingDeclExtractor) void {
        if (self.obj_buf.capacity > max_retained_obj_capacity) {
            self.obj_buf.clearAndFree(self.allocator);
        } else {
            self.obj_buf.clearRetainingCapacity();
        }
    }

    pub fn feed(self: *StreamingDeclExtractor, data: []const u8) !void {
        var i: usize = 0;
        while (i < data.len) {
            switch (self.phase) {
                .find_root_inner => i = try self.feedFindRootInner(data, i),
                .in_inner_array => i = try self.feedInInnerArray(data, i),
                .buffer_obj => i = try self.feedBufferObj(data, i),
                .skip_obj => i = try self.feedSkipObj(data, i),
                .done => return,
            }
        }
    }

    pub fn finish(self: *StreamingDeclExtractor) !ParsedDecls {
        if (self.phase != .done) return error.InvalidAstJson;
        const arena_alloc = self.arena.allocator();
        const decls_slice = try self.decls.toOwnedSlice(arena_alloc);
        const decl_files_slice = try self.decl_files.toOwnedSlice(arena_alloc);
        const ext_syms_slice = try self.ext_syms.toOwnedSlice(arena_alloc);
        self.arena_transferred = true;
        return .{
            .arena = self.arena,
            .decls = decls_slice,
            .decl_files = decl_files_slice,
            .external_symbols = ext_syms_slice,
        };
    }

    fn isWs(c: u8) bool {
        return c == ' ' or c == '\t' or c == '\r' or c == '\n';
    }

    fn feedFindRootInner(self: *StreamingDeclExtractor, data: []const u8, start: usize) !usize {
        var i = start;
        while (i < data.len) {
            const c = data[i];
            if (self.in_string) {
                i += 1;
                if (self.escaped) {
                    self.escaped = false;
                    self.key_overflow = true;
                } else if (c == '\\') {
                    self.escaped = true;
                    self.key_overflow = true;
                } else if (c == '"') {
                    self.in_string = false;
                    if (self.capturing_key and !self.key_overflow and
                        std.mem.eql(u8, self.key_buf[0..self.key_len], "inner"))
                    {
                        self.inner_step = .after_inner_key;
                    }
                    self.capturing_key = false;
                } else if (self.capturing_key) {
                    if (self.key_len < self.key_buf.len) {
                        self.key_buf[self.key_len] = c;
                        self.key_len += 1;
                    } else {
                        self.key_overflow = true;
                    }
                }
                continue;
            }

            if (self.inner_step == .after_inner_key) {
                if (isWs(c)) {
                    i += 1;
                    continue;
                }
                if (c == ':') {
                    self.inner_step = .after_colon;
                    i += 1;
                    continue;
                }
                self.inner_step = .idle;
            } else if (self.inner_step == .after_colon) {
                if (isWs(c)) {
                    i += 1;
                    continue;
                }
                if (c == '[') {
                    self.inner_step = .idle;
                    self.saw_inner = true;
                    self.phase = .in_inner_array;
                    return i + 1;
                }
                self.inner_step = .idle;
            }

            if (!self.saw_root_brace) {
                if (isWs(c)) {
                    i += 1;
                    continue;
                }
                if (c != '{') return error.InvalidAstJson;
                self.saw_root_brace = true;
                self.depth = 1;
                i += 1;
                continue;
            }

            i += 1;
            switch (c) {
                '"' => {
                    self.in_string = true;
                    self.escaped = false;
                    self.capturing_key = (self.depth == 1);
                    self.key_len = 0;
                    self.key_overflow = false;
                },
                '{', '[' => self.depth += 1,
                '}', ']' => {
                    if (self.depth == 0) return error.InvalidAstJson;
                    self.depth -= 1;
                },
                else => {},
            }
        }
        return i;
    }

    fn feedInInnerArray(self: *StreamingDeclExtractor, data: []const u8, start: usize) !usize {
        var i = start;
        while (i < data.len) {
            const c = data[i];
            if (isWs(c) or c == ',') {
                i += 1;
                continue;
            }
            if (c == ']') {
                self.phase = .done;
                return i + 1;
            }
            if (c != '{') return error.InvalidAstJson;

            self.resetObjBuf();
            try self.obj_buf.append(self.allocator, '{');
            self.obj_brace_depth = 1;
            self.obj_bracket_depth = 0;
            self.in_string = false;
            self.escaped = false;
            self.capturing_key = false;
            self.key_len = 0;
            self.key_overflow = false;
            self.inner_step = .idle;
            self.decided_buffer_all = false;
            self.phase = .buffer_obj;
            return i + 1;
        }
        return i;
    }

    fn feedBufferObj(self: *StreamingDeclExtractor, data: []const u8, start: usize) !usize {
        var i = start;
        var copy_start = start;

        while (i < data.len) {
            if (self.decided_buffer_all) {
                // Fast SIMD-accelerated path once we know we're buffering this
                // entire kept or local-project-header declaration object.
                if (self.in_string) {
                    if (self.escaped) {
                        self.escaped = false;
                        i += 1;
                    } else if (std.mem.findAnyPos(u8, data, i, "\\\"")) |hit| {
                        if (data[hit] == '\\') {
                            self.escaped = true;
                        } else {
                            self.in_string = false;
                        }
                        i = hit + 1;
                    } else {
                        i = data.len;
                    }
                    continue;
                }
                if (std.mem.findAnyPos(u8, data, i, "\"{}")) |hit| {
                    const b = data[hit];
                    i = hit + 1;
                    switch (b) {
                        '"' => {
                            self.in_string = true;
                            self.escaped = false;
                        },
                        '{' => self.obj_brace_depth += 1,
                        '}' => {
                            self.obj_brace_depth -= 1;
                            if (self.obj_brace_depth == 0) {
                                try self.obj_buf.appendSlice(self.allocator, data[copy_start..i]);
                                try self.processBufferedDecl(self.obj_buf.items);
                                self.resetObjBuf();
                                self.phase = .in_inner_array;
                                return i;
                            }
                        },
                        else => unreachable,
                    }
                } else {
                    i = data.len;
                }
                continue;
            }

            // Undecided metadata prefix (~first 200 bytes before `"inner": [`).
            const c = data[i];
            if (self.in_string) {
                i += 1;
                if (self.escaped) {
                    self.escaped = false;
                    self.key_overflow = true;
                } else if (c == '\\') {
                    self.escaped = true;
                    self.key_overflow = true;
                } else if (c == '"') {
                    self.in_string = false;
                    if (self.capturing_key and !self.key_overflow and
                        std.mem.eql(u8, self.key_buf[0..self.key_len], "inner"))
                    {
                        self.inner_step = .after_inner_key;
                    }
                    self.capturing_key = false;
                } else if (self.capturing_key) {
                    if (self.key_len < self.key_buf.len) {
                        self.key_buf[self.key_len] = c;
                        self.key_len += 1;
                    } else {
                        self.key_overflow = true;
                    }
                }
                continue;
            }

            if (self.inner_step == .after_inner_key) {
                if (isWs(c)) {
                    i += 1;
                    continue;
                }
                if (c == ':') {
                    self.inner_step = .after_colon;
                    i += 1;
                    continue;
                }
                self.inner_step = .idle;
            } else if (self.inner_step == .after_colon) {
                if (isWs(c)) {
                    i += 1;
                    continue;
                }
                if (c == '[') {
                    // Early decision right at depth-1 `"inner": [`!
                    i += 1;
                    try self.obj_buf.appendSlice(self.allocator, data[copy_start..i]);
                    copy_start = i;
                    self.inner_step = .idle;

                    const meta = peekDeclMeta(self.obj_buf.items);
                    const effective_file = meta.loc_file orelse self.curFile();
                    const keep = shouldKeepDecl(meta.is_implicit, effective_file, self.filter);
                    const is_std_ns = std.mem.eql(u8, meta.kind, "NamespaceDecl") and
                        (std.mem.eql(u8, meta.name, "std") or std.mem.startsWith(u8, meta.name, "__"));
                    const index_ext = !keep and !meta.is_implicit and !is_std_ns and
                        (effective_file != null and !isCppStdlibHeader(effective_file.?));

                    if (keep or index_ext) {
                        self.decided_buffer_all = true;
                        self.obj_bracket_depth += 1;
                        continue;
                    }

                    // System or implicit decl: update LastLocFilename from the
                    // header prefix, discard the scratch buffer, and drop the
                    // rest of the subtree in O(1) memory.
                    if (findLastNonIncludedFile(self.obj_buf.items)) |last_f| {
                        try self.setCurFile(last_f);
                    } else if (meta.loc_file) |lf| {
                        try self.setCurFile(lf);
                    }
                    self.resetObjBuf();
                    self.included_from_brace_depth = null;
                    self.skip_str_mode = .ignore;
                    self.skip_step = .idle;
                    self.pending_key = .none;
                    self.phase = .skip_obj;
                    return i;
                }
                self.inner_step = .idle;
            }

            i += 1;
            switch (c) {
                '"' => {
                    self.in_string = true;
                    self.escaped = false;
                    self.capturing_key = (self.obj_brace_depth + self.obj_bracket_depth == 1);
                    self.key_len = 0;
                    self.key_overflow = false;
                },
                '{' => self.obj_brace_depth += 1,
                '[' => self.obj_bracket_depth += 1,
                ']' => {
                    if (self.obj_bracket_depth > 0) self.obj_bracket_depth -= 1;
                },
                '}' => {
                    self.obj_brace_depth -= 1;
                    if (self.obj_brace_depth == 0) {
                        try self.obj_buf.appendSlice(self.allocator, data[copy_start..i]);
                        try self.processBufferedDecl(self.obj_buf.items);
                        self.resetObjBuf();
                        self.phase = .in_inner_array;
                        return i;
                    }
                },
                else => {},
            }
        }

        if (i > copy_start) {
            try self.obj_buf.appendSlice(self.allocator, data[copy_start..i]);
        }
        return i;
    }

    fn feedSkipObj(self: *StreamingDeclExtractor, data: []const u8, start: usize) !usize {
        var i = start;
        while (i < data.len) {
            if (self.in_string) {
                switch (self.skip_str_mode) {
                    .ignore => {
                        if (self.escaped) {
                            self.escaped = false;
                            i += 1;
                        } else if (std.mem.findAnyPos(u8, data, i, "\\\"")) |hit| {
                            if (data[hit] == '\\') {
                                self.escaped = true;
                            } else {
                                self.in_string = false;
                            }
                            i = hit + 1;
                        } else {
                            i = data.len;
                        }
                    },
                    .key => {
                        const c = data[i];
                        i += 1;
                        if (self.escaped) {
                            self.escaped = false;
                            self.skip_str_mode = .ignore;
                        } else if (c == '\\') {
                            self.escaped = true;
                            self.skip_str_mode = .ignore;
                        } else if (c == '"') {
                            self.in_string = false;
                            self.skip_str_mode = .ignore;
                            if (!self.key_overflow) {
                                const k = self.key_buf[0..self.key_len];
                                if (std.mem.eql(u8, k, "file")) {
                                    self.pending_key = .file;
                                    self.skip_step = .after_key;
                                } else if (std.mem.eql(u8, k, "includedFrom")) {
                                    self.pending_key = .included_from;
                                    self.skip_step = .after_key;
                                }
                            }
                        } else if (self.key_len < self.key_buf.len) {
                            self.key_buf[self.key_len] = c;
                            self.key_len += 1;
                        } else {
                            // Longer than `"includedFrom"` (12 bytes): flip to
                            // SIMD `.ignore` for the remainder of the string.
                            self.key_overflow = true;
                            self.skip_str_mode = .ignore;
                        }
                    },
                    .file_val => {
                        if (self.escaped) {
                            try self.cur_file_buf.append(self.allocator, data[i]);
                            self.escaped = false;
                            i += 1;
                        } else if (std.mem.findAnyPos(u8, data, i, "\\\"")) |hit| {
                            if (data[hit] == '\\') {
                                try self.cur_file_buf.appendSlice(self.allocator, data[i .. hit + 1]);
                                self.escaped = true;
                            } else {
                                try self.cur_file_buf.appendSlice(self.allocator, data[i..hit]);
                                self.in_string = false;
                                self.skip_str_mode = .ignore;
                                self.has_cur_file = true;
                            }
                            i = hit + 1;
                        } else {
                            try self.cur_file_buf.appendSlice(self.allocator, data[i..]);
                            i = data.len;
                        }
                    },
                }
                continue;
            }

            if (self.skip_step == .after_key) {
                const c = data[i];
                if (isWs(c)) {
                    i += 1;
                    continue;
                }
                if (c == ':') {
                    self.skip_step = .after_colon;
                    i += 1;
                    continue;
                }
                self.skip_step = .idle;
                self.pending_key = .none;
            } else if (self.skip_step == .after_colon) {
                const c = data[i];
                if (isWs(c)) {
                    i += 1;
                    continue;
                }
                if (self.pending_key == .included_from and c == '{') {
                    self.included_from_brace_depth = self.obj_brace_depth;
                    self.obj_brace_depth += 1;
                    self.skip_step = .idle;
                    self.pending_key = .none;
                    i += 1;
                    continue;
                }
                if (self.pending_key == .file and c == '"') {
                    self.in_string = true;
                    self.escaped = false;
                    self.skip_str_mode = .file_val;
                    self.cur_file_buf.clearRetainingCapacity();
                    self.skip_step = .idle;
                    self.pending_key = .none;
                    i += 1;
                    continue;
                }
                self.skip_step = .idle;
                self.pending_key = .none;
            }

            if (std.mem.findAnyPos(u8, data, i, "\"{}")) |hit| {
                const b = data[hit];
                i = hit + 1;
                switch (b) {
                    '"' => {
                        self.in_string = true;
                        self.escaped = false;
                        if (self.included_from_brace_depth == null) {
                            self.skip_str_mode = .key;
                            self.key_len = 0;
                            self.key_overflow = false;
                        } else {
                            self.skip_str_mode = .ignore;
                        }
                    },
                    '{' => self.obj_brace_depth += 1,
                    '}' => {
                        self.obj_brace_depth -= 1;
                        if (self.included_from_brace_depth) |ifd| {
                            if (self.obj_brace_depth == ifd) {
                                self.included_from_brace_depth = null;
                            }
                        }
                        if (self.obj_brace_depth == 0) {
                            self.phase = .in_inner_array;
                            return i;
                        }
                    },
                    else => unreachable,
                }
            } else {
                i = data.len;
            }
        }
        return i;
    }

    fn processBufferedDecl(self: *StreamingDeclExtractor, obj_slice: []const u8) !void {
        const arena_alloc = self.arena.allocator();
        const meta = peekDeclMeta(obj_slice);
        const effective_file = meta.loc_file orelse self.curFile();

        if (shouldKeepDecl(meta.is_implicit, effective_file, self.filter)) {
            const parsed = try std.json.parseFromSliceLeaky(
                std.json.Value,
                arena_alloc,
                obj_slice,
                .{},
            );
            try self.decls.append(arena_alloc, parsed);
            const file_copy: ?[]const u8 = if (effective_file) |ef|
                try arena_alloc.dupe(u8, ef)
            else
                null;
            try self.decl_files.append(arena_alloc, file_copy);
        } else if (!meta.is_implicit) {
            if (effective_file) |ef| {
                if (!isCppStdlibHeader(ef)) {
                    try collectExternalSymbols(
                        arena_alloc,
                        &self.ext_syms,
                        obj_slice,
                        meta,
                        ef,
                        "",
                        self.filter,
                        0,
                        false,
                    );
                }
            }
        }

        // Update Clang's stateful LastLocFilename AFTER consuming `effective_file`,
        // because `effective_file` may borrow from `self.cur_file_buf`.
        if (findLastNonIncludedFile(obj_slice)) |last_f| {
            try self.setCurFile(last_f);
        } else if (meta.loc_file) |lf| {
            try self.setCurFile(lf);
        }
    }
};

/// Streams through Clang's `TranslationUnitDecl.inner` array and parses ONLY
/// the top-level declarations matching `filter` into `std.json.Value` nodes.
///
/// How Clang's file-location compression works:
/// `clang::JSONNodeDumper` maintains a single `LastLocFilename` across the
/// pre-order traversal of the translation unit. Whenever a node's `loc` (or
/// `expansionLoc`) omits `"file"`, it inherits the most recently emitted
/// `"file"` value (excluding `"includedFrom"` references). We track this state
/// during the raw byte scan so filtered declarations preserve accurate origin
/// tracking even across hundreds of megabytes of skipped system headers.
pub fn extractUserDecls(
    allocator: Allocator,
    json_bytes: []const u8,
    filter: FilterOptions,
) !ParsedDecls {
    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const arena_alloc = arena.allocator();

    const inner_pos = findTopLevelInnerArray(json_bytes) orelse return error.InvalidAstJson;

    var decls: std.ArrayList(std.json.Value) = .empty;
    var decl_files: std.ArrayList(?[]const u8) = .empty;
    var ext_syms: std.ArrayList(ExternalSymbol) = .empty;
    var cur_file: ?[]const u8 = null;

    var i = inner_pos;
    // Advance past '['
    while (i < json_bytes.len and json_bytes[i] != '[') : (i += 1) {}
    if (i >= json_bytes.len) return error.InvalidAstJson;
    i += 1;

    while (i < json_bytes.len) {
        i = skipWhitespace(json_bytes, i);
        if (i >= json_bytes.len) break;
        if (json_bytes[i] == ']') break;
        if (json_bytes[i] == ',') {
            i += 1;
            continue;
        }
        if (json_bytes[i] != '{') return error.InvalidAstJson;

        const obj_start = i;
        const obj_end = findMatchingBrace(json_bytes, obj_start) orelse return error.InvalidAstJson;
        const obj_slice = json_bytes[obj_start..obj_end];
        i = obj_end;

        const meta = peekDeclMeta(obj_slice);
        const effective_file = meta.loc_file orelse cur_file;

        // Update Clang's stateful LastLocFilename using the last non-includedFrom
        // "file" key emitted anywhere in this subtree.
        if (findLastNonIncludedFile(obj_slice)) |last_f| {
            cur_file = last_f;
        } else if (meta.loc_file) |lf| {
            cur_file = lf;
        }

        if (shouldKeepDecl(meta.is_implicit, effective_file, filter)) {
            const parsed = try std.json.parseFromSliceLeaky(
                std.json.Value,
                arena_alloc,
                obj_slice,
                .{},
            );
            try decls.append(arena_alloc, parsed);
            const file_copy: ?[]const u8 = if (effective_file) |ef|
                try arena_alloc.dupe(u8, ef)
            else
                null;
            try decl_files.append(arena_alloc, file_copy);
        } else if (!meta.is_implicit) {
            // Zero-DOM symbol indexing: record lightweight symbol metadata for
            // declarations skipped in local project and C/POSIX headers so
            // CppTranslator can auto-wire `@import(...)` or demand-emit stubs.
            if (effective_file) |ef| {
                if (!isCppStdlibHeader(ef)) {
                    try collectExternalSymbols(arena_alloc, &ext_syms, obj_slice, meta, ef, "", filter, 0, false);
                }
            }
        }
    }

    return .{
        .arena = arena,
        .decls = try decls.toOwnedSlice(arena_alloc),
        .decl_files = try decl_files.toOwnedSlice(arena_alloc),
        .external_symbols = try ext_syms.toOwnedSlice(arena_alloc),
    };
}

const DeclMeta = struct {
    is_implicit: bool = false,
    complete_definition: bool = false,
    is_scoped_enum: bool = false,
    is_union: bool = false,
    /// True when declared inside an `extern "C"` `LinkageSpecDecl` block, so
    /// C function-pointer typedefs (e.g. FreeType/libjpeg callbacks) emit `callconv(.c)`.
    is_extern_c: bool = false,
    is_static: bool = false,
    has_inner: bool = false,
    inner_pos: ?usize = null,
    bases_pos: ?usize = null,
    id: []const u8 = "",
    kind: []const u8 = "",
    name: []const u8 = "",
    qual_type: []const u8 = "",
    desugared_qual_type: []const u8 = "",
    fixed_underlying_type: []const u8 = "",
    loc_file: ?[]const u8 = null,
};

/// Fast shallow scan over a top-level declaration JSON object to extract its
/// `"kind"`, `"name"`, `"type"` (`qualType`/`desugaredQualType`), `"tagUsed"`,
/// `"isImplicit"`, `"completeDefinition"`, `"loc"` file path, and `"inner"`
/// array offset without parsing `"inner"` into a DOM.
fn peekDeclMeta(obj_slice: []const u8) DeclMeta {
    var meta: DeclMeta = .{};
    var depth: usize = 0;
    var i: usize = 0;

    while (i < obj_slice.len) {
        const c = obj_slice[i];
        if (c == '"') {
            const str_start = i + 1;
            const str_end = skipJsonString(obj_slice, i) orelse break;
            const key = obj_slice[str_start .. str_end - 1];
            i = skipWhitespace(obj_slice, str_end);

            if (depth == 1 and i < obj_slice.len and obj_slice[i] == ':') {
                i = skipWhitespace(obj_slice, i + 1);
                if (std.mem.eql(u8, key, "isImplicit")) {
                    if (std.mem.startsWith(u8, obj_slice[i..], "true")) {
                        meta.is_implicit = true;
                    }
                } else if (std.mem.eql(u8, key, "completeDefinition")) {
                    if (std.mem.startsWith(u8, obj_slice[i..], "true")) {
                        meta.complete_definition = true;
                    }
                } else if (std.mem.eql(u8, key, "scopedEnumTag")) {
                    meta.is_scoped_enum = true;
                } else if (std.mem.eql(u8, key, "tagUsed")) {
                    if (i < obj_slice.len and obj_slice[i] == '"') {
                        const vs = i + 1;
                        const ve = skipJsonString(obj_slice, i) orelse break;
                        if (std.mem.eql(u8, obj_slice[vs .. ve - 1], "union")) {
                            meta.is_union = true;
                        }
                        i = ve;
                        continue;
                    }
                } else if (std.mem.eql(u8, key, "id")) {
                    if (i < obj_slice.len and obj_slice[i] == '"') {
                        const vs = i + 1;
                        const ve = skipJsonString(obj_slice, i) orelse break;
                        meta.id = obj_slice[vs .. ve - 1];
                        i = ve;
                        continue;
                    }
                } else if (std.mem.eql(u8, key, "kind")) {
                    if (i < obj_slice.len and obj_slice[i] == '"') {
                        const vs = i + 1;
                        const ve = skipJsonString(obj_slice, i) orelse break;
                        meta.kind = obj_slice[vs .. ve - 1];
                        i = ve;
                        continue;
                    }
                } else if (std.mem.eql(u8, key, "name")) {
                    if (i < obj_slice.len and obj_slice[i] == '"') {
                        const vs = i + 1;
                        const ve = skipJsonString(obj_slice, i) orelse break;
                        meta.name = obj_slice[vs .. ve - 1];
                        i = ve;
                        continue;
                    }
                } else if (std.mem.eql(u8, key, "type")) {
                    if (i < obj_slice.len and obj_slice[i] == '{') {
                        if (findMatchingBrace(obj_slice, i)) |ty_end| {
                            const ty_slice = obj_slice[i..ty_end];
                            meta.qual_type = extractShallowStringField(ty_slice, "qualType") orelse "";
                            meta.desugared_qual_type = extractShallowStringField(ty_slice, "desugaredQualType") orelse "";
                            i = ty_end;
                            continue;
                        }
                    }
                } else if (std.mem.eql(u8, key, "fixedUnderlyingType")) {
                    if (i < obj_slice.len and obj_slice[i] == '{') {
                        if (findMatchingBrace(obj_slice, i)) |ty_end| {
                            meta.fixed_underlying_type = extractShallowStringField(obj_slice[i..ty_end], "qualType") orelse "";
                            i = ty_end;
                            continue;
                        }
                    }
                } else if (std.mem.eql(u8, key, "loc")) {
                    if (i < obj_slice.len and obj_slice[i] == '{') {
                        if (findMatchingBrace(obj_slice, i)) |loc_end| {
                            meta.loc_file = extractLocFile(obj_slice[i..loc_end]);
                            i = loc_end;
                            continue;
                        }
                    }
                } else if (std.mem.eql(u8, key, "storageClass")) {
                    if (i < obj_slice.len and obj_slice[i] == '"') {
                        const vs = i + 1;
                        const ve = skipJsonString(obj_slice, i) orelse break;
                        if (std.mem.eql(u8, obj_slice[vs .. ve - 1], "static")) {
                            meta.is_static = true;
                        }
                        i = ve;
                        continue;
                    }
                } else if (std.mem.eql(u8, key, "bases")) {
                    if (i < obj_slice.len and obj_slice[i] == '[') {
                        meta.bases_pos = i;
                        if (findMatchingBracket(obj_slice, i)) |b_end| {
                            i = b_end;
                            continue;
                        }
                    }
                } else if (std.mem.eql(u8, key, "inner")) {
                    if (i < obj_slice.len and obj_slice[i] == '[') {
                        meta.has_inner = true;
                        meta.inner_pos = i;
                    }
                    // Top-level metadata fields always appear before "inner" in
                    // Clang's JSONNodeDumper output, so we can stop early.
                    break;
                }
            }
            continue;
        }
        if (c == '{' or c == '[') {
            depth += 1;
        } else if (c == '}' or c == ']') {
            if (depth > 0) depth -= 1;
        }
        i += 1;
    }

    return meta;
}

/// Extracts a direct depth-1 string property value (`"field_name": "..."`) from
/// a shallow JSON object slice (e.g. Clang's `"type": { "qualType": "..." }`)
/// without allocating a JSON DOM.
fn extractShallowStringField(obj_slice: []const u8, field_name: []const u8) ?[]const u8 {
    var depth: usize = 0;
    var i: usize = 0;
    while (i < obj_slice.len) {
        const c = obj_slice[i];
        if (c == '"') {
            const s = i + 1;
            const e = skipJsonString(obj_slice, i) orelse break;
            const key = obj_slice[s .. e - 1];
            i = skipWhitespace(obj_slice, e);
            if (depth == 1 and i < obj_slice.len and obj_slice[i] == ':') {
                i = skipWhitespace(obj_slice, i + 1);
                if (std.mem.eql(u8, key, field_name) and i < obj_slice.len and obj_slice[i] == '"') {
                    const vs = i + 1;
                    const ve = skipJsonString(obj_slice, i) orelse break;
                    return obj_slice[vs .. ve - 1];
                }
            }
            continue;
        }
        if (c == '{' or c == '[') depth += 1 else if (c == '}' or c == ']') {
            if (depth > 0) depth -= 1;
        }
        i += 1;
    }
    return null;
}

/// Zero-DOM extraction of an `EnumConstantDecl`'s evaluated integer value from
/// its JSON slice. Prefers Clang's pre-evaluated `ConstantExpr.value` (read
/// strictly at depth 1 of the `ConstantExpr` object via `extractShallowStringField`),
/// falling back to a direct `IntegerLiteral` (with optional enclosing unary `-`)
/// ONLY when no `BinaryOperator` or non-`-` `UnaryOperator` wraps it.
fn extractEnumConstValueFromSlice(arena: Allocator, c_slice: []const u8) !?[]const u8 {
    if (std.mem.find(u8, c_slice, "\"ConstantExpr\"")) |ce_pos| {
        // Walk backwards to the opening '{' of the `ConstantExpr` object so
        // `extractShallowStringField` reads only `ConstantExpr`'s own `"value"`
        // field and never descends into an inner `IntegerLiteral` child.
        var obj_start = ce_pos;
        while (obj_start > 0 and c_slice[obj_start] != '{') : (obj_start -= 1) {}
        if (c_slice[obj_start] == '{') {
            if (findMatchingBrace(c_slice, obj_start)) |obj_end| {
                if (extractShallowStringField(c_slice[obj_start..obj_end], "value")) |v| {
                    if (v.len > 0) return try arena.dupe(u8, v);
                }
            }
        }
    }
    const lit_pos = std.mem.find(u8, c_slice, "\"IntegerLiteral\"") orelse return null;
    const prefix = c_slice[0..lit_pos];
    // Reject compound, subscript, member, identifier, constructor, init-list, and
    // template-argument expressions whose `ConstantExpr` value was omitted so we
    // never mis-extract an array index (`tbl[0]` -> `0`) or template arg (`Trait<4>::value` -> `4`).
    if (std.mem.find(u8, prefix, "\"BinaryOperator\"") != null or
        std.mem.find(u8, prefix, "\"ConditionalOperator\"") != null or
        std.mem.find(u8, prefix, "\"CallExpr\"") != null or
        std.mem.find(u8, prefix, "\"ArraySubscriptExpr\"") != null or
        std.mem.find(u8, prefix, "\"MemberExpr\"") != null or
        std.mem.find(u8, prefix, "\"DeclRefExpr\"") != null or
        std.mem.find(u8, prefix, "\"CXXConstructExpr\"") != null or
        std.mem.find(u8, prefix, "\"InitListExpr\"") != null or
        std.mem.find(u8, prefix, "\"TemplateArgument\"") != null)
    {
        return null;
    }
    var is_neg = false;
    if (std.mem.find(u8, prefix, "\"UnaryOperator\"")) |upos| {
        if (std.mem.find(u8, prefix[upos..], "\"-\"") != null) {
            is_neg = true;
        } else if (std.mem.find(u8, prefix[upos..], "\"+\"") == null) {
            // Non-sign unary operator (e.g. `~`, `!`) — cannot fold raw digits.
            return null;
        }
    }
    const val_key = std.mem.findPos(u8, c_slice, lit_pos, "\"value\"") orelse return null;
    var i = skipWhitespace(c_slice, val_key + "\"value\"".len);
    if (i >= c_slice.len or c_slice[i] != ':') return null;
    i = skipWhitespace(c_slice, i + 1);
    if (i >= c_slice.len or c_slice[i] != '"') return null;
    const ve = skipJsonString(c_slice, i) orelse return null;
    const digits = c_slice[i + 1 .. ve - 1];
    if (digits.len == 0) return null;
    if (is_neg) {
        return try std.fmt.allocPrint(arena, "-{s}", .{digits});
    }
    return try arena.dupe(u8, digits);
}

/// Returns true when `qt` names a `const`-qualified C/C++ scalar integer type
/// (excluding pointers, references, and arrays), so an external `VarDecl` with
/// an evaluated integer literal/ConstantExpr initializer can safely emit as a
/// comptime-known Zig `pub const`.
fn isConstIntegralQualType(raw_qt: []const u8) bool {
    const s = std.mem.trim(u8, raw_qt, " \t");
    if (s.len == 0) return false;
    if (std.mem.findAny(u8, s, "*&[(") != null) return false;
    var base: []const u8 = "";
    if (std.mem.startsWith(u8, s, "const ")) {
        base = std.mem.trim(u8, s["const ".len..], " \t");
    } else if (std.mem.endsWith(u8, s, " const")) {
        base = std.mem.trim(u8, s[0 .. s.len - " const".len], " \t");
    } else {
        return false;
    }
    const ints = [_][]const u8{
        "int",       "unsigned int",       "signed int",    "unsigned",
        "long",      "unsigned long",      "long int",      "unsigned long int",
        "long long", "unsigned long long", "short",         "unsigned short",
        "char",      "signed char",        "unsigned char", "size_t",
        "ptrdiff_t", "intptr_t",           "uintptr_t",     "int8_t",
        "uint8_t",   "int16_t",            "uint16_t",      "int32_t",
        "uint32_t",  "int64_t",            "uint64_t",      "std::size_t",
    };
    for (ints) |it| {
        if (std.mem.eql(u8, base, it)) return true;
    }
    return false;
}

/// Zero-DOM shallow recorder for declarations skipped in local project and
/// non-STL C/POSIX headers.
///
/// How it works:
/// Records named declarations (`CXXRecordDecl`/`RecordDecl`, `ClassTemplateDecl`,
/// `FunctionDecl`, `EnumDecl`, `TypedefDecl`, `TypeAliasDecl`, `VarDecl`),
/// preserves exact `type.qualType`/`desugaredQualType` and evaluated enum constant
/// integer values (tracking C +1 auto-increment), peeks default template arguments
/// on skipped `ClassTemplateDecl`s, and descends into `NamespaceDecl`,
/// `LinkageSpecDecl`, complete `CXXRecordDecl` (for nested member types like
/// `CFX_Path::Point`), and `EnumDecl` up to bounded depth 4.
fn collectExternalSymbols(
    arena: Allocator,
    out: *std.ArrayList(ExternalSymbol),
    obj_slice: []const u8,
    meta: DeclMeta,
    effective_file: []const u8,
    ns_prefix: []const u8,
    filter: FilterOptions,
    depth: usize,
    in_extern_c: bool,
) !void {
    if (depth > 4) return;
    const kind = meta.kind;
    const is_sys = !isLocalProjectHeader(effective_file, filter);

    // Recurse into skipped `NamespaceDecl` and `LinkageSpecDecl` blocks to index
    // external symbols declared inside namespaces or `extern "C"` blocks.
    if (std.mem.eql(u8, kind, "NamespaceDecl") or std.mem.eql(u8, kind, "LinkageSpecDecl")) {
        const is_ns = std.mem.eql(u8, kind, "NamespaceDecl");
        if (is_ns and (std.mem.eql(u8, meta.name, "std") or std.mem.startsWith(u8, meta.name, "__"))) return;
        // A nested `LinkageSpecDecl` (`extern "C" { extern "C++" { ... } }`)
        // overrides the enclosing linkage specification rather than OR'ing with it,
        // whereas a `NamespaceDecl` inherits the enclosing linkage.
        const child_extern_c = if (is_ns) in_extern_c else blk_ec: {
            if (extractShallowStringField(obj_slice[0..@min(obj_slice.len, meta.inner_pos orelse obj_slice.len)], "language")) |lang| {
                break :blk_ec std.mem.eql(u8, lang, "C");
            }
            break :blk_ec in_extern_c;
        };
        const child_ns: []const u8 = if (is_ns and meta.name.len > 0) blk: {
            if (ns_prefix.len == 0) break :blk meta.name;
            break :blk try std.fmt.allocPrint(arena, "{s}::{s}", .{ ns_prefix, meta.name });
        } else ns_prefix;

        if (is_ns and meta.name.len > 0) {
            try out.append(arena, .{
                .name = try arena.dupe(u8, meta.name),
                .file = try arena.dupe(u8, effective_file),
                .kind = .namespace,
                .decl_id = try arena.dupe(u8, meta.id),
                .is_namespace = true,
                .is_system_header = is_sys,
                .is_definition = true,
                .ns_prefix = try arena.dupe(u8, ns_prefix),
            });
        }

        const inner_start = meta.inner_pos orelse return;
        var child_file: []const u8 = effective_file;
        var pos = inner_start + 1;
        while (pos < obj_slice.len) {
            pos = skipWhitespace(obj_slice, pos);
            if (pos >= obj_slice.len or obj_slice[pos] == ']') break;
            if (obj_slice[pos] == ',') {
                pos += 1;
                continue;
            }
            if (obj_slice[pos] != '{') break;
            const c_end = findMatchingBrace(obj_slice, pos) orelse break;
            const c_slice = obj_slice[pos..c_end];
            pos = c_end;

            const c_meta = peekDeclMeta(c_slice);
            const c_eff_file = c_meta.loc_file orelse child_file;
            if (findLastNonIncludedFile(c_slice)) |lf| {
                child_file = lf;
            } else if (c_meta.loc_file) |lf| {
                child_file = lf;
            }
            if (!c_meta.is_implicit and !isCppStdlibHeader(c_eff_file)) {
                try collectExternalSymbols(arena, out, c_slice, c_meta, c_eff_file, child_ns, filter, depth + 1, child_extern_c);
            }
        }
        return;
    }

    const is_record = std.mem.eql(u8, kind, "CXXRecordDecl") or std.mem.eql(u8, kind, "RecordDecl");
    const is_class_tpl = std.mem.eql(u8, kind, "ClassTemplateDecl");
    const is_enum = std.mem.eql(u8, kind, "EnumDecl");
    const is_typedef = std.mem.eql(u8, kind, "TypedefDecl") or std.mem.eql(u8, kind, "TypeAliasDecl");
    const is_func = std.mem.eql(u8, kind, "FunctionDecl") or std.mem.eql(u8, kind, "FunctionTemplateDecl");
    const is_var = std.mem.eql(u8, kind, "VarDecl");
    if (!is_record and !is_class_tpl and !is_enum and !is_typedef and !is_func and !is_var) return;

    const ext_kind: ExternalDeclKind = if (is_record)
        .record
    else if (is_class_tpl)
        .class_template
    else if (is_enum)
        .enum_decl
    else if (is_typedef)
        .typedef
    else if (is_func)
        .function
    else
        .variable;

    // Anonymous unscoped enums (`enum { MODE_A = 1, MODE_B = 2 };`) have no
    // outer type name, so skip exporting the enum type itself while still
    // indexing its `EnumConstantDecl` enumerators below as direct top-level
    // constants (`enum_owner = ""`).
    if (meta.name.len > 0) {
        const is_def = if (is_record)
            meta.complete_definition
        else if (is_class_tpl)
            (if (meta.inner_pos) |ip| classTemplateHasCompleteDef(obj_slice, ip) else false)
        else if (is_enum)
            meta.has_inner
        else
            true;

        var tpl_params: []const ExternalTemplateParam = &.{};
        var ext_fields: []const ExternalField = &.{};
        var ext_methods: []const ExternalMethod = &.{};
        var ext_member_typedefs: []const ExternalMemberTypedef = &.{};
        var ext_bases: []const []const u8 = &.{};
        if (is_class_tpl) {
            if (meta.inner_pos) |ip| {
                tpl_params = try peekClassTemplateParams(arena, obj_slice, ip);
                if (is_def) {
                    const tpl_body = try peekClassTemplateBodyMembers(arena, obj_slice, ip);
                    ext_fields = tpl_body.fields;
                    ext_methods = tpl_body.methods;
                    ext_member_typedefs = tpl_body.member_typedefs;
                    ext_bases = tpl_body.base_names;
                }
            }
        } else if (is_record and meta.complete_definition) {
            const rec_body = try peekRecordMembersAndBases(arena, obj_slice, meta.bases_pos, meta.inner_pos);
            ext_fields = rec_body.fields;
            ext_methods = rec_body.methods;
            ext_member_typedefs = rec_body.member_typedefs;
            ext_bases = rec_body.base_names;
        }

        const raw_qt = if (is_enum) meta.fixed_underlying_type else meta.qual_type;
        const var_const_val: ?[]const u8 = if (is_var and
            (isConstIntegralQualType(meta.qual_type) or isConstIntegralQualType(meta.desugared_qual_type)))
            try extractEnumConstValueFromSlice(arena, obj_slice)
        else
            null;
        try out.append(arena, .{
            .name = try arena.dupe(u8, meta.name),
            .file = try arena.dupe(u8, effective_file),
            .kind = ext_kind,
            .decl_id = try arena.dupe(u8, meta.id),
            .is_namespace = false,
            .is_class_template = is_class_tpl,
            .is_enum = is_enum,
            .is_scoped_enum = is_enum and meta.is_scoped_enum,
            .is_union = is_record and meta.is_union,
            .is_extern_c = in_extern_c,
            .is_system_header = is_sys,
            .is_definition = is_def,
            .ns_prefix = try arena.dupe(u8, ns_prefix),
            .qual_type = if (raw_qt.len > 0) try arena.dupe(u8, raw_qt) else "",
            .desugared_qual_type = if (meta.desugared_qual_type.len > 0) try arena.dupe(u8, meta.desugared_qual_type) else "",
            .enum_const_value = var_const_val,
            .template_params = tpl_params,
            .fields = ext_fields,
            .methods = ext_methods,
            .member_typedefs = ext_member_typedefs,
            .base_names = ext_bases,
        });

        // When a `TypedefDecl` names an immediately-preceding anonymous enum
        // (`typedef enum { MODE_A = 1 } MyMode;`), back-patch the previously
        // indexed `EnumConstantDecl` symbols so auto-imports bind `MyMode.mode_a`
        // rather than a non-existent top-level `MODE_A`.
        if (std.mem.eql(u8, kind, "TypedefDecl")) {
            if (meta.inner_pos) |ip| {
                if (peekTypedefOwnedEnumId(obj_slice, ip)) |target_enum_id| {
                    const owner_name = try arena.dupe(u8, meta.name);
                    for (out.items) |*sym| {
                        if (sym.enum_owner.len == 0 and
                            sym.enum_decl_id.len > 0 and
                            std.mem.eql(u8, sym.enum_decl_id, target_enum_id))
                        {
                            sym.enum_owner = owner_name;
                        }
                    }
                }
            }
        }

        // Index direct nested member types (`CXXRecordDecl`, `EnumDecl`,
        // `TypedefDecl`, `TypeAliasDecl`, `ClassTemplateDecl`) inside complete
        // skipped records (e.g. `CFX_Path::Point`, `cv::Mat::MSize`).
        if (is_record and meta.complete_definition and depth < 4) {
            if (meta.inner_pos) |ip| {
                const nested_ns: []const u8 = if (ns_prefix.len == 0)
                    meta.name
                else
                    try std.fmt.allocPrint(arena, "{s}::{s}", .{ ns_prefix, meta.name });
                var pos = ip + 1;
                while (pos < obj_slice.len) {
                    pos = skipWhitespace(obj_slice, pos);
                    if (pos >= obj_slice.len or obj_slice[pos] == ']') break;
                    if (obj_slice[pos] == ',') {
                        pos += 1;
                        continue;
                    }
                    if (obj_slice[pos] != '{') break;
                    const c_end = findMatchingBrace(obj_slice, pos) orelse break;
                    const c_slice = obj_slice[pos..c_end];
                    pos = c_end;
                    const c_meta = peekDeclMeta(c_slice);
                    if (c_meta.is_implicit) continue;
                    const ck = c_meta.kind;
                    if (std.mem.eql(u8, ck, "CXXRecordDecl") or
                        std.mem.eql(u8, ck, "RecordDecl") or
                        std.mem.eql(u8, ck, "EnumDecl") or
                        std.mem.eql(u8, ck, "TypedefDecl") or
                        std.mem.eql(u8, ck, "TypeAliasDecl") or
                        std.mem.eql(u8, ck, "ClassTemplateDecl") or
                        (std.mem.eql(u8, ck, "VarDecl") and
                            (isConstIntegralQualType(c_meta.qual_type) or isConstIntegralQualType(c_meta.desugared_qual_type))))
                    {
                        try collectExternalSymbols(arena, out, c_slice, c_meta, effective_file, nested_ns, filter, depth + 1, in_extern_c);
                    }
                }
            }
        }
    } else if (!is_enum) {
        return;
    }

    // Also index unscoped `EnumConstantDecl` values inside skipped header enums
    // (e.g. `REG_ESPACE`, `CV_SHAPE_ELLIPSE`, `MCSVM_CS`, `path_cmd_stop`) with
    // exact evaluated integer values (tracking C's +1 auto-increment). Scoped
    // `enum class` enumerators are intentionally excluded from bare lookup so
    // `Color::None` and `Mode::None` never collide.
    if (is_enum and !meta.is_scoped_enum) {
        if (meta.inner_pos) |ip| {
            var next_val: ?i128 = 0;
            var pos = ip + 1;
            while (pos < obj_slice.len) {
                pos = skipWhitespace(obj_slice, pos);
                if (pos >= obj_slice.len or obj_slice[pos] == ']') break;
                if (obj_slice[pos] == ',') {
                    pos += 1;
                    continue;
                }
                if (obj_slice[pos] != '{') break;
                const c_end = findMatchingBrace(obj_slice, pos) orelse break;
                const c_slice = obj_slice[pos..c_end];
                pos = c_end;
                const c_meta = peekDeclMeta(c_slice);
                if (std.mem.eql(u8, c_meta.kind, "EnumConstantDecl") and c_meta.name.len > 0) {
                    var val_str: ?[]const u8 = try extractEnumConstValueFromSlice(arena, c_slice);
                    if (val_str) |vs| {
                        if (std.fmt.parseInt(i128, vs, 10)) |sv| {
                            next_val = std.math.add(i128, sv, 1) catch null;
                        } else |_| {
                            next_val = null;
                        }
                    } else if (!c_meta.has_inner) {
                        if (next_val) |nv| {
                            val_str = try std.fmt.allocPrint(arena, "{d}", .{nv});
                            next_val = std.math.add(i128, nv, 1) catch null;
                        }
                    } else {
                        // Enumerator had an unevaluated initializer expression:
                        // do not fabricate `next_val` for it or subsequent siblings.
                        next_val = null;
                    }
                    try out.append(arena, .{
                        .name = try arena.dupe(u8, c_meta.name),
                        .file = try arena.dupe(u8, effective_file),
                        .kind = .enum_const,
                        .decl_id = try arena.dupe(u8, c_meta.id),
                        .is_system_header = is_sys,
                        .is_definition = true,
                        .ns_prefix = try arena.dupe(u8, ns_prefix),
                        .enum_const_value = val_str,
                        .enum_owner = try arena.dupe(u8, meta.name),
                        .enum_decl_id = if (meta.name.len == 0) try arena.dupe(u8, meta.id) else "",
                    });
                }
            }
        }
    }
}

/// Zero-DOM scan over a `TypedefDecl`'s `"inner"` array to extract the target
/// `"decl": { "id": "..." }` ID when the typedef directly owns an anonymous
/// `EnumType` (`typedef enum { ... } Name;`).
fn peekTypedefOwnedEnumId(obj_slice: []const u8, inner_pos: usize) ?[]const u8 {
    var pos = inner_pos + 1;
    while (pos < obj_slice.len) {
        pos = skipWhitespace(obj_slice, pos);
        if (pos >= obj_slice.len or obj_slice[pos] == ']') break;
        if (obj_slice[pos] == ',') {
            pos += 1;
            continue;
        }
        if (obj_slice[pos] != '{') break;
        const c_end = findMatchingBrace(obj_slice, pos) orelse break;
        const c_slice = obj_slice[pos..c_end];
        pos = c_end;

        const c_meta = peekDeclMeta(c_slice);
        if (!std.mem.eql(u8, c_meta.kind, "EnumType") and !std.mem.eql(u8, c_meta.kind, "ElaboratedType")) continue;
        // Scan for `"decl": { ... "id": "<hex>" ... }` inside this type node.
        if (std.mem.find(u8, c_slice, "\"decl\"")) |decl_key_pos| {
            var rp = decl_key_pos + "\"decl\"".len;
            while (rp < c_slice.len and (c_slice[rp] == ' ' or c_slice[rp] == '\t' or c_slice[rp] == '\n' or c_slice[rp] == '\r' or c_slice[rp] == ':')) : (rp += 1) {}
            if (rp < c_slice.len and c_slice[rp] == '{') {
                if (findMatchingBrace(c_slice, rp)) |d_end| {
                    const d_meta = peekDeclMeta(c_slice[rp..d_end]);
                    if (d_meta.id.len > 0 and std.mem.eql(u8, d_meta.kind, "EnumDecl")) {
                        return d_meta.id;
                    }
                }
            }
        }
    }
    return null;
}

/// Result of zero-DOM extraction of fields, methods, and base classes from a
/// complete skipped `CXXRecordDecl` / `RecordDecl` or `ClassTemplateDecl` body.
const RecordMembersSummary = struct {
    fields: []const ExternalField = &.{},
    methods: []const ExternalMethod = &.{},
    member_typedefs: []const ExternalMemberTypedef = &.{},
    base_names: []const []const u8 = &.{},
};

/// Finds the byte offset just past the matching `]` for `[` at `start`.
fn findMatchingBracket(s: []const u8, start: usize) ?usize {
    if (start >= s.len or s[start] != '[') return null;
    var depth: usize = 0;
    var i: usize = start;
    while (i < s.len) {
        const c = s[i];
        if (c == '"') {
            i = skipJsonString(s, i) orelse return null;
            continue;
        }
        if (c == '[') {
            depth += 1;
        } else if (c == ']') {
            depth -= 1;
            if (depth == 0) return i + 1;
        }
        i += 1;
    }
    return null;
}

/// Extracts direct `FieldDecl`s, `CXXMethodDecl` signatures, and `"bases"` class
/// names from a complete skipped `CXXRecordDecl` / `RecordDecl` in a single linear
/// zero-DOM pass so demand-driven external structs emit real field/method types.
fn peekRecordMembersAndBases(
    arena: Allocator,
    obj_slice: []const u8,
    bases_pos: ?usize,
    inner_pos: ?usize,
) !RecordMembersSummary {
    var fields: std.ArrayList(ExternalField) = .empty;
    var methods: std.ArrayList(ExternalMethod) = .empty;
    var member_typedefs: std.ArrayList(ExternalMemberTypedef) = .empty;
    var base_names: std.ArrayList([]const u8) = .empty;

    if (bases_pos) |bp| {
        var bpos = bp + 1;
        while (bpos < obj_slice.len) {
            bpos = skipWhitespace(obj_slice, bpos);
            if (bpos >= obj_slice.len or obj_slice[bpos] == ']') break;
            if (obj_slice[bpos] == ',') {
                bpos += 1;
                continue;
            }
            if (obj_slice[bpos] != '{') break;
            const b_end = findMatchingBrace(obj_slice, bpos) orelse break;
            const b_slice = obj_slice[bpos..b_end];
            bpos = b_end;
            const b_meta = peekDeclMeta(b_slice);
            if (b_meta.qual_type.len > 0) {
                try base_names.append(arena, try arena.dupe(u8, b_meta.qual_type));
            }
        }
    }

    if (inner_pos) |ip| {
        var pos = ip + 1;
        while (pos < obj_slice.len) {
            pos = skipWhitespace(obj_slice, pos);
            if (pos >= obj_slice.len or obj_slice[pos] == ']') break;
            if (obj_slice[pos] == ',') {
                pos += 1;
                continue;
            }
            if (obj_slice[pos] != '{') break;
            const c_end = findMatchingBrace(obj_slice, pos) orelse break;
            const c_slice = obj_slice[pos..c_end];
            pos = c_end;
            const c_meta = peekDeclMeta(c_slice);
            if (c_meta.is_implicit) continue;
            if (std.mem.eql(u8, c_meta.kind, "FieldDecl") and c_meta.name.len > 0 and c_meta.qual_type.len > 0) {
                try fields.append(arena, .{
                    .name = try arena.dupe(u8, c_meta.name),
                    .qual_type = try arena.dupe(u8, c_meta.qual_type),
                    .desugared_qual_type = if (c_meta.desugared_qual_type.len > 0) try arena.dupe(u8, c_meta.desugared_qual_type) else "",
                });
            } else if (std.mem.eql(u8, c_meta.kind, "CXXMethodDecl") and c_meta.name.len > 0 and c_meta.qual_type.len > 0) {
                try methods.append(arena, .{
                    .decl_id = if (c_meta.id.len > 0) try arena.dupe(u8, c_meta.id) else "",
                    .name = try arena.dupe(u8, c_meta.name),
                    .qual_type = try arena.dupe(u8, c_meta.qual_type),
                    .is_static = c_meta.is_static,
                    .is_const = hasConstMethodQualifier(c_meta.qual_type),
                });
            } else if ((std.mem.eql(u8, c_meta.kind, "TypeAliasDecl") or std.mem.eql(u8, c_meta.kind, "TypedefDecl")) and
                c_meta.name.len > 0 and c_meta.qual_type.len > 0)
            {
                try member_typedefs.append(arena, .{
                    .name = try arena.dupe(u8, c_meta.name),
                    .qual_type = try arena.dupe(u8, c_meta.qual_type),
                    .desugared_qual_type = if (c_meta.desugared_qual_type.len > 0) try arena.dupe(u8, c_meta.desugared_qual_type) else "",
                });
            }
        }
    }

    return .{
        .fields = try fields.toOwnedSlice(arena),
        .methods = try methods.toOwnedSlice(arena),
        .member_typedefs = try member_typedefs.toOwnedSlice(arena),
        .base_names = try base_names.toOwnedSlice(arena),
    };
}

/// Returns true when a C++ method `qualType` carries a `const` cv-qualifier
/// in its trailing qualifier suffix after the parameter list (handling
/// `int () const`, `int () const noexcept`, `int () const noexcept(true)`,
/// `int () const &`, and `int () const &&` without false-matching a `const`
/// return type such as `const int *()`).
fn hasConstMethodQualifier(qual_type: []const u8) bool {
    // Strip trailing `noexcept` / `noexcept(...)` first so its parentheses never
    // mask the parameter list's closing `)`.
    var s = std.mem.trimEnd(u8, qual_type, " \t");
    if (std.mem.find(u8, s, "noexcept")) |nx| {
        s = std.mem.trimEnd(u8, s[0..nx], " \t");
    }
    const rp = std.mem.findScalarLast(u8, s, ')') orelse return false;
    var suffix = std.mem.trim(u8, s[rp + 1 ..], " \t");
    // Strip trailing C++11 ref-qualifiers (`&`, `&&`) and `volatile`.
    while (suffix.len > 0) {
        if (std.mem.endsWith(u8, suffix, "&&")) {
            suffix = std.mem.trimEnd(u8, suffix[0 .. suffix.len - 2], " \t");
            continue;
        }
        if (std.mem.endsWith(u8, suffix, "&")) {
            suffix = std.mem.trimEnd(u8, suffix[0 .. suffix.len - 1], " \t");
            continue;
        }
        break;
    }
    var tok_it = std.mem.tokenizeAny(u8, suffix, " \t");
    while (tok_it.next()) |tok| {
        if (std.mem.eql(u8, tok, "const")) return true;
    }
    return false;
}

/// Extracts fields, methods, and base classes from the complete `CXXRecordDecl`
/// body inside a skipped `ClassTemplateDecl`.
fn peekClassTemplateBodyMembers(
    arena: Allocator,
    obj_slice: []const u8,
    inner_pos: usize,
) !RecordMembersSummary {
    var pos = inner_pos + 1;
    while (pos < obj_slice.len) {
        pos = skipWhitespace(obj_slice, pos);
        if (pos >= obj_slice.len or obj_slice[pos] == ']') break;
        if (obj_slice[pos] == ',') {
            pos += 1;
            continue;
        }
        if (obj_slice[pos] != '{') break;
        const c_end = findMatchingBrace(obj_slice, pos) orelse break;
        const c_slice = obj_slice[pos..c_end];
        pos = c_end;
        const c_meta = peekDeclMeta(c_slice);
        if (std.mem.eql(u8, c_meta.kind, "CXXRecordDecl") and c_meta.complete_definition) {
            return try peekRecordMembersAndBases(arena, c_slice, c_meta.bases_pos, c_meta.inner_pos);
        }
    }
    return .{};
}

/// Checks whether a skipped `ClassTemplateDecl` defines a complete body
/// (`CXXRecordDecl` with `"completeDefinition": true`) rather than a bare
/// forward declaration (`template <class T> class Foo;`).
fn classTemplateHasCompleteDef(obj_slice: []const u8, inner_pos: usize) bool {
    var pos = inner_pos + 1;
    while (pos < obj_slice.len) {
        pos = skipWhitespace(obj_slice, pos);
        if (pos >= obj_slice.len or obj_slice[pos] == ']') break;
        if (obj_slice[pos] == ',') {
            pos += 1;
            continue;
        }
        if (obj_slice[pos] != '{') break;
        const c_end = findMatchingBrace(obj_slice, pos) orelse break;
        const c_slice = obj_slice[pos..c_end];
        pos = c_end;

        const c_meta = peekDeclMeta(c_slice);
        if (std.mem.eql(u8, c_meta.kind, "CXXRecordDecl")) {
            return c_meta.complete_definition;
        }
    }
    return false;
}

/// Peeks leading `TemplateTypeParmDecl` and `NonTypeTemplateParmDecl` children
/// of a skipped `ClassTemplateDecl` without parsing its body, recording
/// explicit `is_non_type` flags and default arguments (including negative
/// integer literals and booleans).
fn peekClassTemplateParams(
    arena: Allocator,
    obj_slice: []const u8,
    inner_pos: usize,
) ![]const ExternalTemplateParam {
    var params: std.ArrayList(ExternalTemplateParam) = .empty;
    var pos = inner_pos + 1;
    while (pos < obj_slice.len) {
        pos = skipWhitespace(obj_slice, pos);
        if (pos >= obj_slice.len or obj_slice[pos] == ']') break;
        if (obj_slice[pos] == ',') {
            pos += 1;
            continue;
        }
        if (obj_slice[pos] != '{') break;
        const c_end = findMatchingBrace(obj_slice, pos) orelse break;
        const c_slice = obj_slice[pos..c_end];
        pos = c_end;

        const c_meta = peekDeclMeta(c_slice);
        if (std.mem.eql(u8, c_meta.kind, "TemplateTypeParmDecl")) {
            const def_ty = extractFirstQualTypeInDefaultArg(c_slice);
            try params.append(arena, .{
                .name = if (c_meta.name.len > 0) try arena.dupe(u8, c_meta.name) else "",
                .is_non_type = false,
                .default_arg = if (def_ty) |dt| try arena.dupe(u8, dt) else null,
            });
        } else if (std.mem.eql(u8, c_meta.kind, "NonTypeTemplateParmDecl")) {
            const def_val = try extractNonTypeDefaultFromSlice(arena, c_slice);
            const ntp_qt = std.mem.trim(u8, c_meta.qual_type, " \t");
            const ntp_is_int = ntp_qt.len == 0 or (!std.mem.eql(u8, ntp_qt, "bool") and
                std.mem.findAny(u8, ntp_qt, "*&(") == null and
                !std.mem.eql(u8, ntp_qt, "float") and !std.mem.eql(u8, ntp_qt, "double"));
            try params.append(arena, .{
                .name = if (c_meta.name.len > 0) try arena.dupe(u8, c_meta.name) else "",
                .is_non_type = true,
                .is_integral = ntp_is_int,
                .default_arg = def_val,
            });
        } else {
            // Template parameters always precede the template's `CXXRecordDecl`.
            break;
        }
    }
    return try params.toOwnedSlice(arena);
}

/// Extracts `"qualType"` from a `"defaultArg": { ... "qualType": "..." }` subobject
/// inside a `TemplateTypeParmDecl` slice without allocating a JSON DOM.
fn extractFirstQualTypeInDefaultArg(slice: []const u8) ?[]const u8 {
    const da = std.mem.find(u8, slice, "\"defaultArg\"") orelse return null;
    const qt_key = std.mem.findPos(u8, slice, da, "\"qualType\"") orelse return null;
    var i = skipWhitespace(slice, qt_key + "\"qualType\"".len);
    if (i >= slice.len or slice[i] != ':') return null;
    i = skipWhitespace(slice, i + 1);
    if (i >= slice.len or slice[i] != '"') return null;
    const ve = skipJsonString(slice, i) orelse return null;
    return slice[i + 1 .. ve - 1];
}

/// Extracts a non-type default argument literal from a `NonTypeTemplateParmDecl`
/// slice when `"defaultArg"` is present, handling booleans (`CXXBoolLiteralExpr`),
/// negative integers (`UnaryOperator` `"-"` + `IntegerLiteral`), and plain
/// positive integers without building a JSON DOM.
fn extractNonTypeDefaultFromSlice(arena: Allocator, slice: []const u8) !?[]const u8 {
    const da = std.mem.find(u8, slice, "\"defaultArg\"") orelse return null;
    const tail = slice[da..];

    if (std.mem.find(u8, tail, "\"CXXBoolLiteralExpr\"")) |bpos| {
        if (std.mem.findPos(u8, tail, bpos, "\"value\"")) |vkey| {
            var i = skipWhitespace(tail, vkey + "\"value\"".len);
            if (i < tail.len and tail[i] == ':') {
                i = skipWhitespace(tail, i + 1);
                if (std.mem.startsWith(u8, tail[i..], "true")) return try arena.dupe(u8, "true");
                if (std.mem.startsWith(u8, tail[i..], "false")) return try arena.dupe(u8, "false");
            }
        }
    }

    const lit_pos = std.mem.find(u8, tail, "\"IntegerLiteral\"") orelse return null;
    const val_key = std.mem.findPos(u8, tail, lit_pos, "\"value\"") orelse return null;
    var i = skipWhitespace(tail, val_key + "\"value\"".len);
    if (i >= tail.len or tail[i] != ':') return null;
    i = skipWhitespace(tail, i + 1);
    if (i >= tail.len or tail[i] != '"') return null;
    const ve = skipJsonString(tail, i) orelse return null;
    const digits = tail[i + 1 .. ve - 1];

    // Check if an enclosing `"UnaryOperator"` with `"opcode": "-"` precedes `lit_pos`.
    if (std.mem.find(u8, tail[0..lit_pos], "\"UnaryOperator\"")) |upos| {
        if (std.mem.find(u8, tail[upos..lit_pos], "\"-\"") != null) {
            return try std.fmt.allocPrint(arena, "-{s}", .{digits});
        }
    }
    return try arena.dupe(u8, digits);
}

/// Returns true if `file` is a non-system header belonging to the local project
/// (under `project_root`, `source_file`'s directory, or any `include_dirs`).
pub fn isLocalProjectHeader(file: []const u8, filter: FilterOptions) bool {
    if (file.len == 0) return false;
    if (isSystemHeader(file)) return false;
    if (filter.source_file) |sf| {
        if (std.mem.eql(u8, file, sf)) return false;
        if (std.fs.path.dirname(sf)) |src_dir| {
            if (isPathUnderDir(file, src_dir)) return true;
        }
    }
    if (filter.project_root) |pr| {
        if (isPathUnderDir(file, pr)) return true;
    }
    for (filter.include_dirs) |inc| {
        if (isPathUnderDir(file, inc)) return true;
    }
    return false;
}

/// Extracts `"file"` from a Clang `"loc": { ... }` object, preferring
/// `"expansionLoc"."file"` or direct `"file"`, and ignoring `"includedFrom"`.
fn extractLocFile(loc_slice: []const u8) ?[]const u8 {
    var direct_file: ?[]const u8 = null;
    var expansion_file: ?[]const u8 = null;
    var depth: usize = 0;
    var i: usize = 0;

    while (i < loc_slice.len) {
        const c = loc_slice[i];
        if (c == '"') {
            const s = i + 1;
            const e = skipJsonString(loc_slice, i) orelse break;
            const key = loc_slice[s .. e - 1];
            i = skipWhitespace(loc_slice, e);

            if (depth == 1 and i < loc_slice.len and loc_slice[i] == ':') {
                i = skipWhitespace(loc_slice, i + 1);
                if (std.mem.eql(u8, key, "file") and i < loc_slice.len and loc_slice[i] == '"') {
                    const vs = i + 1;
                    const ve = skipJsonString(loc_slice, i) orelse break;
                    direct_file = loc_slice[vs .. ve - 1];
                    i = ve;
                    continue;
                } else if (std.mem.eql(u8, key, "expansionLoc") and i < loc_slice.len and loc_slice[i] == '{') {
                    if (findMatchingBrace(loc_slice, i)) |end| {
                        expansion_file = extractDirectFile(loc_slice[i..end]);
                        i = end;
                        continue;
                    }
                } else if (std.mem.eql(u8, key, "includedFrom") and i < loc_slice.len and loc_slice[i] == '{') {
                    if (findMatchingBrace(loc_slice, i)) |end| {
                        i = end;
                        continue;
                    }
                }
            }
            continue;
        }
        if (c == '{' or c == '[') depth += 1 else if (c == '}' or c == ']') {
            if (depth > 0) depth -= 1;
        }
        i += 1;
    }

    return expansion_file orelse direct_file;
}

fn extractDirectFile(obj_slice: []const u8) ?[]const u8 {
    var depth: usize = 0;
    var i: usize = 0;
    while (i < obj_slice.len) {
        const c = obj_slice[i];
        if (c == '"') {
            const s = i + 1;
            const e = skipJsonString(obj_slice, i) orelse break;
            const key = obj_slice[s .. e - 1];
            i = skipWhitespace(obj_slice, e);
            if (depth == 1 and i < obj_slice.len and obj_slice[i] == ':') {
                i = skipWhitespace(obj_slice, i + 1);
                if (std.mem.eql(u8, key, "file") and i < obj_slice.len and obj_slice[i] == '"') {
                    const vs = i + 1;
                    const ve = skipJsonString(obj_slice, i) orelse break;
                    return obj_slice[vs .. ve - 1];
                } else if (std.mem.eql(u8, key, "includedFrom") and i < obj_slice.len and obj_slice[i] == '{') {
                    if (findMatchingBrace(obj_slice, i)) |end| {
                        i = end;
                        continue;
                    }
                }
            }
            continue;
        }
        if (c == '{' or c == '[') depth += 1 else if (c == '}' or c == ']') {
            if (depth > 0) depth -= 1;
        }
        i += 1;
    }
    return null;
}

/// Scans `obj_slice` for the last `"file": "..."` field that is NOT nested
/// inside `"includedFrom": { ... }`, mirroring Clang's `LastLocFilename`.
fn findLastNonIncludedFile(obj_slice: []const u8) ?[]const u8 {
    var last: ?[]const u8 = null;
    var i: usize = 0;
    while (i < obj_slice.len) {
        if (obj_slice[i] == '"') {
            const s = i + 1;
            const e = skipJsonString(obj_slice, i) orelse break;
            const key = obj_slice[s .. e - 1];
            const after_ws = skipWhitespace(obj_slice, e);
            if (after_ws < obj_slice.len and obj_slice[after_ws] == ':') {
                const val_start = skipWhitespace(obj_slice, after_ws + 1);
                if (std.mem.eql(u8, key, "includedFrom") and val_start < obj_slice.len and obj_slice[val_start] == '{') {
                    if (findMatchingBrace(obj_slice, val_start)) |end| {
                        i = end;
                        continue;
                    }
                } else if (std.mem.eql(u8, key, "file") and val_start < obj_slice.len and obj_slice[val_start] == '"') {
                    const vs = val_start + 1;
                    const ve = skipJsonString(obj_slice, val_start) orelse break;
                    last = obj_slice[vs .. ve - 1];
                    i = ve;
                    continue;
                }
            }
            i = e;
            continue;
        }
        i += 1;
    }
    return last;
}

fn shouldKeepDecl(is_implicit: bool, file_opt: ?[]const u8, filter: FilterOptions) bool {
    if (is_implicit) return false;
    const source_file = filter.source_file orelse return true;
    const file = file_opt orelse return false;
    if (file.len == 0) return false;

    if (std.mem.eql(u8, file, source_file)) return true;
    if (isSystemHeader(file)) return false;

    if (filter.follow_included_sources and isCppSourcePath(file)) return true;

    for (filter.extra_headers) |extra| {
        if (matchesExtraHeader(file, extra)) return true;
    }

    const effective_scope: HeaderScope = if (!filter.include_local_headers and filter.header_scope == .paired_header)
        .main_only
    else
        filter.header_scope;

    switch (effective_scope) {
        .main_only => return false,
        .paired_header => return isPairedHeader(file, source_file),
        .all_local => {
            if (std.fs.path.dirname(source_file)) |src_dir| {
                if (isPathUnderDir(file, src_dir)) return true;
            }
            for (filter.include_dirs) |inc| {
                if (isPathUnderDir(file, inc)) return true;
            }
            return false;
        },
    }
}

/// Returns true when `path` has a C/C++ translation-unit source extension
/// (`.c`, `.cc`, `.cpp`, `.cxx`, `.C`, `.CC`, `.CPP`, `.CXX`, `.c++`), used by
/// `--follow-included-sources` to emit amalgamated source includes while still
/// skipping unrelated headers.
pub fn isCppSourcePath(path: []const u8) bool {
    const ext = std.fs.path.extension(std.fs.path.basename(path));
    return std.mem.eql(u8, ext, ".c") or
        std.mem.eql(u8, ext, ".cc") or
        std.mem.eql(u8, ext, ".cpp") or
        std.mem.eql(u8, ext, ".cxx") or
        std.mem.eql(u8, ext, ".C") or
        std.mem.eql(u8, ext, ".CC") or
        std.mem.eql(u8, ext, ".CPP") or
        std.mem.eql(u8, ext, ".CXX") or
        std.mem.eql(u8, ext, ".c++");
}

/// Returns true if `header_path` is a paired local C/C++ header for `source_file`.
///
/// Why directory matching is intentionally relaxed:
/// Split-directory C++ codebases (e.g. Tesseract `src/ccutil/unichar.cpp` +
/// `include/tesseract/unichar.h`, HarfBuzz `hb-buffer.cc` + `hb-buffer-private.hh`)
/// place public/internal headers in separate include trees from their `.cpp`
/// definitions. Since Clang only parses headers actually `#include`d by the TU,
/// matching any non-system header whose stem equals `source_file`'s stem (or a
/// paired suffix like `_inl`/`-inl`/`_private`/`-private`/`_impl`/`-impl`)
/// retains out-of-line method declarations without dragging in unrelated headers.
pub fn isPairedHeader(header_path: []const u8, source_file: []const u8) bool {
    if (isSystemHeader(header_path)) return false;

    const h_base = std.fs.path.basename(header_path);
    const s_base = std.fs.path.basename(source_file);

    const h_ext = std.fs.path.extension(h_base);
    const is_hdr_ext = std.mem.eql(u8, h_ext, ".h") or
        std.mem.eql(u8, h_ext, ".hpp") or
        std.mem.eql(u8, h_ext, ".hh") or
        std.mem.eql(u8, h_ext, ".hxx");
    if (!is_hdr_ext) return false;

    const h_stem = h_base[0 .. h_base.len - h_ext.len];
    const s_ext = std.fs.path.extension(s_base);
    const s_stem = s_base[0 .. s_base.len - s_ext.len];
    if (h_stem.len == 0 or s_stem.len == 0) return false;
    if (std.mem.eql(u8, h_stem, s_stem)) return true;

    // Match paired internal/inline header variants (`foo_inl.h`, `foo-private.hh`, etc.).
    if (h_stem.len > s_stem.len and std.mem.startsWith(u8, h_stem, s_stem)) {
        const suffix = h_stem[s_stem.len..];
        const paired_suffixes = [_][]const u8{
            "_inl",
            "-inl",
            "_private",
            "-private",
            "_impl",
            "-impl",
            "_internal",
            "-internal",
        };
        for (paired_suffixes) |ps| {
            if (std.mem.eql(u8, suffix, ps)) return true;
        }
    }
    return false;
}

/// Returns true if `file` lies strictly under `dir` at a path-separator boundary
/// (so `/proj/inc` matches `/proj/inc/a.h` but NOT `/proj/inc_other/a.h`).
fn isPathUnderDir(file: []const u8, dir: []const u8) bool {
    var d = dir;
    while (d.len > 1 and std.fs.path.isSep(d[d.len - 1])) {
        d = d[0 .. d.len - 1];
    }
    if (d.len == 0) return false;
    if (!std.mem.startsWith(u8, file, d)) return false;
    if (d.len == 1 and std.fs.path.isSep(d[0])) return file.len > 1;
    return file.len > d.len and std.fs.path.isSep(file[d.len]);
}

/// Returns true if `file` matches `extra` exactly or as a separator-bounded
/// suffix (e.g. `extra = "agg_array.h"` matches `"/path/to/agg23/agg_array.h"`).
fn matchesExtraHeader(file: []const u8, extra: []const u8) bool {
    if (extra.len == 0) return false;
    if (std.mem.eql(u8, file, extra)) return true;
    if (file.len > extra.len and
        std.mem.endsWith(u8, file, extra) and
        std.fs.path.isSep(file[file.len - extra.len - 1]))
    {
        return true;
    }
    return false;
}

/// Returns true for C++ standard library / compiler-runtime headers whose
/// massive template subtrees are always lifted natively and must be skipped
/// in O(1) memory without buffering. C/POSIX system headers (e.g. `regex.h`,
/// `sys/types.h`, `tiffio.h`) and `-isystem` third-party headers return false
/// so our zero-DOM indexer can capture their typedefs, enum constants, and
/// struct declarations for demand-driven emission.
pub fn isCppStdlibHeader(path: []const u8) bool {
    if (path.len == 0) return true;
    if (std.mem.startsWith(u8, path, "<")) return true;
    if (std.mem.find(u8, path, "/lib/libcxx/") != null) return true;
    if (std.mem.find(u8, path, "/lib/libcxxabi/") != null) return true;
    if (std.mem.find(u8, path, "/lib/libunwind/") != null) return true;
    if (std.mem.find(u8, path, "/c++/") != null) return true;
    if (std.mem.find(u8, path, "zest-gtest-shim") != null) return true;
    if (std.mem.find(u8, path, "gtest-shim") != null) return true;
    return false;
}

/// Identifies standard library, OS system headers, and synthetic GTest shim
/// headers that should never be lowered into user translation output.
pub fn isSystemHeader(path: []const u8) bool {
    if (std.mem.startsWith(u8, path, "/usr/")) return true;
    if (std.mem.find(u8, path, "/lib/libcxx/") != null) return true;
    if (std.mem.find(u8, path, "/lib/libcxxabi/") != null) return true;
    if (std.mem.find(u8, path, "/lib/libunwind/") != null) return true;
    if (std.mem.find(u8, path, "/lib/include/") != null) return true;
    if (std.mem.find(u8, path, "/lib/libc/") != null) return true;
    if (std.mem.find(u8, path, "zest-gtest-shim") != null) return true;
    if (std.mem.find(u8, path, "gtest-shim") != null) return true;
    if (std.mem.startsWith(u8, path, "<")) return true;
    return false;
}

/// Lightweight, zero-template-bloat GoogleTest shim header contents.
/// Expands `TEST`, `TEST_F`, `TEST_P`, `INSTANTIATE_TEST_SUITE_P`, and
/// `EXPECT_*` / `ASSERT_*` macros into recognizable `__zest_gtest_*` /
/// `__zest_expect_*` markers that `CppTranslator` lifts directly into native
/// Zig `test "..."` blocks and `try std.testing.expect*` calls.
///
/// Every `__zest_expect_*` returns `__zest_expect_stream` so chained GTest
/// diagnostic streaming (`EXPECT_EQ(a, b) << "index " << i;`) parses cleanly.
pub const gtest_shim_header_source =
    \\#ifndef ZEST_GTEST_SHIM_H_
    \\#define ZEST_GTEST_SHIM_H_
    \\
    \\struct __zest_expect_stream {
    \\  template <typename T>
    \\  __zest_expect_stream operator<<(const T&) const {
    \\    return *this;
    \\  }
    \\};
    \\
    \\template <typename A, typename B>
    \\__zest_expect_stream __zest_expect_eq(const A& a, const B& b);
    \\template <typename A, typename B>
    \\__zest_expect_stream __zest_expect_ne(const A& a, const B& b);
    \\template <typename A, typename B>
    \\__zest_expect_stream __zest_expect_lt(const A& a, const B& b);
    \\template <typename A, typename B>
    \\__zest_expect_stream __zest_expect_le(const A& a, const B& b);
    \\template <typename A, typename B>
    \\__zest_expect_stream __zest_expect_gt(const A& a, const B& b);
    \\template <typename A, typename B>
    \\__zest_expect_stream __zest_expect_ge(const A& a, const B& b);
    \\template <typename A, typename B, typename T>
    \\__zest_expect_stream __zest_expect_near(const A& a, const B& b, const T& tol);
    \\template <typename A, typename B>
    \\__zest_expect_stream __zest_expect_streq(const A& a, const B& b);
    \\template <typename A, typename B>
    \\__zest_expect_stream __zest_expect_strne(const A& a, const B& b);
    \\__zest_expect_stream __zest_expect_true(bool cond);
    \\__zest_expect_stream __zest_expect_false(bool cond);
    \\
    \\namespace testing {
    \\
    \\class Test {
    \\ public:
    \\  virtual ~Test() = default;
    \\  virtual void SetUp() {}
    \\  virtual void TearDown() {}
    \\};
    \\
    \\template <typename T>
    \\class TestWithParam : public Test {
    \\ public:
    \\  using ParamType = T;
    \\  const T& GetParam() const { return __zest_param_; }
    \\  T __zest_param_{};
    \\};
    \\
    \\template <typename... Ts>
    \\struct __zest_values_t {};
    \\
    \\template <typename... Ts>
    \\__zest_values_t<Ts...> Values(Ts... args) {
    \\  return {};
    \\}
    \\
    \\}  // namespace testing
    \\
    \\template <typename Fixture, typename ValuesT>
    \\void __zest_instantiate_params(const ValuesT&);
    \\
    \\#define TEST(Suite, Name) void __zest_gtest_test_##Suite##__##Name()
    \\#define TEST_F(Fixture, Name) \
    \\  struct __zest_gtest_fixture_##Fixture##__##Name : public Fixture { \
    \\    void __zest_fixture_body(); \
    \\  }; \
    \\  void __zest_gtest_fixture_##Fixture##__##Name::__zest_fixture_body()
    \\#define TEST_P(Fixture, Name) \
    \\  struct __zest_gtest_param_##Fixture##__##Name : public Fixture { \
    \\    void __zest_param_body(); \
    \\  }; \
    \\  void __zest_gtest_param_##Fixture##__##Name::__zest_param_body()
    \\#define INSTANTIATE_TEST_SUITE_P(Prefix, Fixture, ValuesExpr, ...) \
    \\  inline void __zest_gtest_inst_##Prefix##__##Fixture() { \
    \\    __zest_instantiate_params<Fixture>(ValuesExpr); \
    \\  }
    \\#define EXPECT_EQ(a, b) __zest_expect_eq((a), (b))
    \\#define ASSERT_EQ(a, b) __zest_expect_eq((a), (b))
    \\#define EXPECT_NE(a, b) __zest_expect_ne((a), (b))
    \\#define ASSERT_NE(a, b) __zest_expect_ne((a), (b))
    \\#define EXPECT_LT(a, b) __zest_expect_lt((a), (b))
    \\#define ASSERT_LT(a, b) __zest_expect_lt((a), (b))
    \\#define EXPECT_LE(a, b) __zest_expect_le((a), (b))
    \\#define ASSERT_LE(a, b) __zest_expect_le((a), (b))
    \\#define EXPECT_GT(a, b) __zest_expect_gt((a), (b))
    \\#define ASSERT_GT(a, b) __zest_expect_gt((a), (b))
    \\#define EXPECT_GE(a, b) __zest_expect_ge((a), (b))
    \\#define ASSERT_GE(a, b) __zest_expect_ge((a), (b))
    \\#define EXPECT_TRUE(x) __zest_expect_true(static_cast<bool>(x))
    \\#define ASSERT_TRUE(x) __zest_expect_true(static_cast<bool>(x))
    \\#define EXPECT_FALSE(x) __zest_expect_false(static_cast<bool>(x))
    \\#define ASSERT_FALSE(x) __zest_expect_false(static_cast<bool>(x))
    \\#define EXPECT_NEAR(a, b, tol) __zest_expect_near((a), (b), (tol))
    \\#define ASSERT_NEAR(a, b, tol) __zest_expect_near((a), (b), (tol))
    \\#define EXPECT_FLOAT_EQ(a, b) __zest_expect_near((a), (b), 1e-5f)
    \\#define EXPECT_DOUBLE_EQ(a, b) __zest_expect_near((a), (b), 1e-12)
    \\#define EXPECT_STREQ(a, b) __zest_expect_streq((a), (b))
    \\#define ASSERT_STREQ(a, b) __zest_expect_streq((a), (b))
    \\#define EXPECT_STRNE(a, b) __zest_expect_strne((a), (b))
    \\#define ASSERT_STRNE(a, b) __zest_expect_strne((a), (b))
    \\#define SUCCEED() __zest_expect_true(true)
    \\#define FAIL() __zest_expect_true(false)
    \\#define ADD_FAILURE() __zest_expect_true(false)
    \\
    \\#endif  // ZEST_GTEST_SHIM_H_
    \\
;

/// Lightweight, zero-template-bloat GoogleMock shim header contents.
/// Declares matcher functions inside `namespace testing` so both qualified
/// (`testing::ElementsAre(...)`) and `using ::testing::ElementsAre;` calls
/// parse cleanly and lift to Zig's comptime `zest_gmock` matcher library.
pub const gmock_shim_header_source =
    \\#ifndef ZEST_GMOCK_SHIM_H_
    \\#define ZEST_GMOCK_SHIM_H_
    \\
    \\#include "gtest/gtest.h"
    \\
    \\namespace testing {
    \\
    \\struct __zest_matcher_tag {};
    \\
    \\template <typename... Ts>
    \\__zest_matcher_tag ElementsAre(const Ts&... args);
    \\template <typename C>
    \\__zest_matcher_tag ElementsAreArray(const C& arr);
    \\template <typename T>
    \\__zest_matcher_tag ElementsAreArray(const T* ptr, unsigned long count);
    \\template <typename... Ms>
    \\__zest_matcher_tag AllOf(const Ms&... ms);
    \\template <typename... Ms>
    \\__zest_matcher_tag AnyOf(const Ms&... ms);
    \\template <typename M>
    \\__zest_matcher_tag Not(const M& m);
    \\template <typename T>
    \\__zest_matcher_tag Eq(const T& v);
    \\template <typename T>
    \\__zest_matcher_tag Ne(const T& v);
    \\template <typename T>
    \\__zest_matcher_tag Gt(const T& v);
    \\template <typename T>
    \\__zest_matcher_tag Ge(const T& v);
    \\template <typename T>
    \\__zest_matcher_tag Lt(const T& v);
    \\template <typename T>
    \\__zest_matcher_tag Le(const T& v);
    \\__zest_matcher_tag IsEmpty();
    \\template <typename N>
    \\__zest_matcher_tag SizeIs(const N& n);
    \\template <typename S>
    \\__zest_matcher_tag HasSubstr(const S& s);
    \\template <typename M>
    \\__zest_matcher_tag Optional(const M& m);
    \\
    \\}  // namespace testing
    \\
    \\template <typename A, typename M>
    \\__zest_expect_stream __zest_expect_that(const A& actual, const M& matcher);
    \\
    \\#define EXPECT_THAT(actual, matcher) __zest_expect_that((actual), (matcher))
    \\#define ASSERT_THAT(actual, matcher) __zest_expect_that((actual), (matcher))
    \\
    \\#endif  // ZEST_GMOCK_SHIM_H_
    \\
;

/// Writes mock GoogleTest and GoogleMock shim headers into `shim_dir` at both
/// Chromium/PDFium include paths (`testing/gtest/include/gtest/gtest.h`,
/// `testing/gmock/include/gmock/gmock.h`) and standard paths (`gtest/gtest.h`,
/// `gmock/gmock.h`) so `-I <shim_dir>` intercepts GTest/GMock includes with
/// zero STL/iostream template overhead.
pub fn writeGtestShimHeaders(io: Io, shim_dir: []const u8) !void {
    const cwd = Io.Dir.cwd();
    const gtest_subdirs = [_][]const u8{
        "testing/gtest/include/gtest",
        "gtest",
    };
    const gmock_subdirs = [_][]const u8{
        "testing/gmock/include/gmock",
        "gmock",
    };
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    for (gtest_subdirs) |sub| {
        const dir_path = try std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ shim_dir, sub });
        try cwd.createDirPath(io, dir_path);
        const file_path = try std.fmt.bufPrint(&path_buf, "{s}/{s}/gtest.h", .{ shim_dir, sub });
        try cwd.writeFile(io, .{
            .sub_path = file_path,
            .data = gtest_shim_header_source,
        });
    }
    for (gmock_subdirs) |sub| {
        const dir_path = try std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ shim_dir, sub });
        try cwd.createDirPath(io, dir_path);
        const file_path = try std.fmt.bufPrint(&path_buf, "{s}/{s}/gmock.h", .{ shim_dir, sub });
        try cwd.writeFile(io, .{
            .sub_path = file_path,
            .data = gmock_shim_header_source,
        });
    }
}

fn findTopLevelInnerArray(json_bytes: []const u8) ?usize {
    var depth: usize = 0;
    var i: usize = 0;
    while (i < json_bytes.len) {
        const c = json_bytes[i];
        if (c == '"') {
            const s = i + 1;
            const e = skipJsonString(json_bytes, i) orelse return null;
            const key = json_bytes[s .. e - 1];
            i = skipWhitespace(json_bytes, e);
            if (depth == 1 and i < json_bytes.len and json_bytes[i] == ':') {
                i = skipWhitespace(json_bytes, i + 1);
                if (std.mem.eql(u8, key, "inner") and i < json_bytes.len and json_bytes[i] == '[') {
                    return i;
                }
            }
            continue;
        }
        if (c == '{' or c == '[') depth += 1 else if (c == '}' or c == ']') {
            if (depth > 0) depth -= 1;
        }
        i += 1;
    }
    return null;
}

fn skipWhitespace(bytes: []const u8, start: usize) usize {
    var i = start;
    while (i < bytes.len) : (i += 1) {
        switch (bytes[i]) {
            ' ', '\t', '\r', '\n' => {},
            else => break,
        }
    }
    return i;
}

/// Given `bytes[start] == '"'`, returns the index immediately past the closing `"`.
fn skipJsonString(bytes: []const u8, start: usize) ?usize {
    var i = start + 1;
    while (i < bytes.len) : (i += 1) {
        if (bytes[i] == '\\') {
            i += 1;
            continue;
        }
        if (bytes[i] == '"') return i + 1;
    }
    return null;
}

/// Given `bytes[start] == '{'`, returns the index immediately past the matching `}`.
fn findMatchingBrace(bytes: []const u8, start: usize) ?usize {
    var depth: usize = 0;
    var i = start;
    while (i < bytes.len) {
        const c = bytes[i];
        if (c == '"') {
            i = skipJsonString(bytes, i) orelse return null;
            continue;
        }
        if (c == '{') {
            depth += 1;
        } else if (c == '}') {
            if (depth == 0) return null;
            depth -= 1;
            if (depth == 0) return i + 1;
        }
        i += 1;
    }
    return null;
}

// ---------------------------------------------------------------------------
// JSON Node Accessors (zero-copy helpers over std.json.Value)
// ---------------------------------------------------------------------------

pub fn getObj(val: std.json.Value) ?std.json.ObjectMap {
    return switch (val) {
        .object => |o| o,
        else => null,
    };
}

pub fn getStr(val: std.json.Value, key: []const u8) ?[]const u8 {
    const obj = getObj(val) orelse return null;
    const child = obj.get(key) orelse return null;
    return switch (child) {
        .string => |s| s,
        else => null,
    };
}

pub fn getBool(val: std.json.Value, key: []const u8) bool {
    const obj = getObj(val) orelse return false;
    const child = obj.get(key) orelse return false;
    return switch (child) {
        .bool => |b| b,
        else => false,
    };
}

pub fn getKind(val: std.json.Value) []const u8 {
    return getStr(val, "kind") orelse "";
}

pub fn getId(val: std.json.Value) []const u8 {
    return getStr(val, "id") orelse "";
}

pub fn getInner(val: std.json.Value) []const std.json.Value {
    const obj = getObj(val) orelse return &.{};
    const child = obj.get("inner") orelse return &.{};
    return switch (child) {
        .array => |a| a.items,
        else => &.{},
    };
}

pub fn getQualType(val: std.json.Value) []const u8 {
    const obj = getObj(val) orelse return "";
    const ty = obj.get("type") orelse return "";
    return getStr(ty, "qualType") orelse "";
}

pub fn getDesugaredQualType(val: std.json.Value) []const u8 {
    const obj = getObj(val) orelse return "";
    const ty = obj.get("type") orelse return "";
    return getStr(ty, "desugaredQualType") orelse getStr(ty, "qualType") orelse "";
}

/// Returns the desugared `computeLHSType` of a `CompoundAssignOperator` node
/// (the common C++ promoted calculation type before truncating back to LHS).
pub fn getComputeLHSType(val: std.json.Value) []const u8 {
    const obj = getObj(val) orelse return "";
    const ty = obj.get("computeLHSType") orelse return "";
    return getStr(ty, "desugaredQualType") orelse getStr(ty, "qualType") orelse "";
}

pub fn getFixedUnderlyingType(val: std.json.Value) ?[]const u8 {
    const obj = getObj(val) orelse return null;
    const ty = obj.get("fixedUnderlyingType") orelse return null;
    return getStr(ty, "qualType") orelse getStr(ty, "desugaredQualType");
}

pub fn getRefDecl(val: std.json.Value) ?std.json.Value {
    const obj = getObj(val) orelse return null;
    return obj.get("referencedDecl");
}

pub fn getFoundRefDecl(val: std.json.Value) ?std.json.Value {
    const obj = getObj(val) orelse return null;
    return obj.get("foundReferencedDecl");
}

pub fn getLookups(val: std.json.Value) []const std.json.Value {
    const obj = getObj(val) orelse return &.{};
    const child = obj.get("lookups") orelse return &.{};
    return switch (child) {
        .array => |a| a.items,
        else => &.{},
    };
}

pub fn getReferencedMemberDeclId(val: std.json.Value) ?[]const u8 {
    return getStr(val, "referencedMemberDecl");
}

pub fn getCtorType(val: std.json.Value) []const u8 {
    const obj = getObj(val) orelse return "";
    const ty = obj.get("ctorType") orelse return "";
    return getStr(ty, "qualType") orelse "";
}

pub fn getAnyInitName(val: std.json.Value) ?[]const u8 {
    const obj = getObj(val) orelse return null;
    const ai = obj.get("anyInit") orelse return null;
    return getStr(ai, "name");
}

pub fn getAnyInitId(val: std.json.Value) ?[]const u8 {
    const obj = getObj(val) orelse return null;
    const ai = obj.get("anyInit") orelse return null;
    const id = getId(ai);
    return if (id.len > 0) id else null;
}

/// Extracts `baseInit.qualType` (falling back to `desugaredQualType`) from a
/// Clang `CXXCtorInitializer` node initializing a base-class subobject.
pub fn getBaseInitQualType(val: std.json.Value) ?[]const u8 {
    const obj = getObj(val) orelse return null;
    const bi = obj.get("baseInit") orelse return null;
    return getStr(bi, "qualType") orelse getStr(bi, "desugaredQualType");
}

pub fn getInt(val: std.json.Value, key: []const u8) ?i64 {
    const obj = getObj(val) orelse return null;
    const child = obj.get(key) orelse return null;
    return switch (child) {
        .integer => |n| n,
        else => null,
    };
}

/// Extracts the best source byte offset for `node` (preferring the start of
/// `range.begin` over `loc`, and preferring `expansionLoc` for macros so
/// comments at the macro call site are found instead of inside a header).
pub fn getNodeOffset(val: std.json.Value) ?usize {
    const obj = getObj(val) orelse return null;
    if (obj.get("range")) |range| {
        if (getObj(range)) |ro| {
            if (ro.get("begin")) |begin| {
                if (extractLocOffset(begin)) |off| return off;
            }
        }
    }
    if (obj.get("loc")) |loc| {
        if (extractLocOffset(loc)) |off| return off;
    }
    return null;
}

fn extractLocOffset(loc_val: std.json.Value) ?usize {
    const obj = getObj(loc_val) orelse return null;
    if (obj.get("expansionLoc")) |exp| {
        if (getInt(exp, "offset")) |off| {
            if (off >= 0) return @intCast(off);
        }
    }
    if (getInt(loc_val, "offset")) |off| {
        if (off >= 0) return @intCast(off);
    }
    return null;
}

pub const SourceByteRange = struct {
    begin: usize,
    end: usize,
    /// Origin file path extracted from the SAME `spellingLoc`/`expansionLoc`/direct
    /// loc object that supplied `begin`/`end`, preventing cross-file offset slicing.
    file: ?[]const u8 = null,
};

const LocEndpoint = struct {
    offset: usize,
    tok_len: usize,
    file: ?[]const u8,
};

/// Extracts the exact source byte span `[begin..end]` (inclusive of `end.tokLen`)
/// and matching file path for `val` from its `"range"` object, preferring
/// `"spellingLoc"` when present. Returns `null` if `begin` and `end` specify
/// different explicit files (e.g. macro argument split across files).
pub fn getNodeByteRange(val: std.json.Value) ?SourceByteRange {
    const obj = getObj(val) orelse return null;
    const range = obj.get("range") orelse return null;
    const ro = getObj(range) orelse return null;
    const begin_loc = ro.get("begin") orelse return null;
    const end_loc = ro.get("end") orelse return null;
    const b = extractLocEndpoint(begin_loc) orelse return null;
    const e = extractLocEndpoint(end_loc) orelse return null;
    if (b.file != null and e.file != null and !std.mem.eql(u8, b.file.?, e.file.?)) {
        return null;
    }
    if (e.offset + e.tok_len < b.offset) return null;
    return .{
        .begin = b.offset,
        .end = e.offset + e.tok_len,
        .file = b.file orelse e.file,
    };
}

fn extractLocEndpoint(loc_val: std.json.Value) ?LocEndpoint {
    const obj = getObj(loc_val) orelse return null;
    if (obj.get("spellingLoc")) |sp| {
        if (getInt(sp, "offset")) |off| {
            if (off >= 0) {
                const tl_i = getInt(sp, "tokLen") orelse 1;
                return .{
                    .offset = @intCast(off),
                    .tok_len = if (tl_i >= 0) @intCast(tl_i) else 1,
                    .file = getStr(sp, "file"),
                };
            }
        }
    }
    if (obj.get("expansionLoc")) |exp| {
        if (getInt(exp, "offset")) |off| {
            if (off >= 0) {
                const tl_i = getInt(exp, "tokLen") orelse 1;
                return .{
                    .offset = @intCast(off),
                    .tok_len = if (tl_i >= 0) @intCast(tl_i) else 1,
                    .file = getStr(exp, "file"),
                };
            }
        }
    }
    if (getInt(loc_val, "offset")) |off| {
        if (off >= 0) {
            const tl_i = getInt(loc_val, "tokLen") orelse 1;
            return .{
                .offset = @intCast(off),
                .tok_len = if (tl_i >= 0) @intCast(tl_i) else 1,
                .file = getStr(loc_val, "file"),
            };
        }
    }
    return null;
}

/// Extracts an explicit non-includedFrom `"file"` path from `range.begin` or `loc`.
pub fn getNodeFile(val: std.json.Value) ?[]const u8 {
    const obj = getObj(val) orelse return null;
    if (obj.get("range")) |range| {
        if (getObj(range)) |ro| {
            if (ro.get("begin")) |begin| {
                if (extractLocFileFromVal(begin)) |f| return f;
            }
        }
    }
    if (obj.get("loc")) |loc| {
        if (extractLocFileFromVal(loc)) |f| return f;
    }
    return null;
}

fn extractLocFileFromVal(loc_val: std.json.Value) ?[]const u8 {
    const obj = getObj(loc_val) orelse return null;
    if (obj.get("expansionLoc")) |exp| {
        if (getStr(exp, "file")) |f| return f;
    }
    return getStr(loc_val, "file");
}

/// Returns the `"bases"` array of a `CXXRecordDecl`, if any.
pub fn getBases(val: std.json.Value) []const std.json.Value {
    const obj = getObj(val) orelse return &.{};
    const bases = obj.get("bases") orelse return &.{};
    return switch (bases) {
        .array => |a| a.items,
        else => &.{},
    };
}

/// Returns true if a `CXXRecordDecl` is abstract (`definitionData.isAbstract`
/// or declares any pure virtual method).
pub fn isAbstractRecord(val: std.json.Value) bool {
    if (getObj(val)) |obj| {
        if (obj.get("definitionData")) |dd| {
            if (getBool(dd, "isAbstract")) return true;
        }
    }
    for (getInner(val)) |c| {
        if (getBool(c, "pure")) return true;
    }
    return false;
}

/// Returns true if a `CXXRecordDecl` is polymorphic (`definitionData.isPolymorphic`
/// or declares any virtual/pure method).
pub fn isPolymorphicRecord(val: std.json.Value) bool {
    if (getObj(val)) |obj| {
        if (obj.get("definitionData")) |dd| {
            if (getBool(dd, "isPolymorphic")) return true;
        }
    }
    for (getInner(val)) |c| {
        if (getBool(c, "virtual") or getBool(c, "pure")) return true;
    }
    return false;
}
