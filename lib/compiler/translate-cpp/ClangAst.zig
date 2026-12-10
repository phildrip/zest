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
};

/// Positional template parameter descriptor recorded during the zero-DOM byte
/// scan over a skipped `ClassTemplateDecl`, preserving whether each parameter
/// is a non-type value parameter (`unsigned S = 6`, `size_t N`) vs a type
/// parameter (`class T`), along with any default argument literal or type.
pub const ExternalTemplateParam = struct {
    is_non_type: bool = false,
    default_arg: ?[]const u8 = null,
};

/// Lightweight external symbol record collected during `extractUserDecls`'s
/// zero-DOM byte scan over skipped non-system local project headers.
///
/// Why this exists:
/// When translating a `.cpp` under `.paired_header` / `.main_only` scoping,
/// declarations in included local headers are intentionally skipped to prevent
/// 10-50x AST bloat. Recording only the symbol name, owning header path,
/// namespace prefix, and optional class-template parameter descriptors lets
/// `CppTranslator` auto-wire cross-module `@import("<rel>.zig")` bindings and
/// Zig `comptime` generic calls without calling `std.json.parseFromSlice`.
pub const ExternalSymbol = struct {
    name: []const u8,
    file: []const u8,
    is_namespace: bool = false,
    is_class_template: bool = false,
    is_enum: bool = false,
    /// True for full definitions (`completeDefinition: true`, functions,
    /// typedefs, vars, defined enums/class templates) vs bare forward declarations
    /// (`class Foo;`, `template <class T> class Bar;`), so auto-imports always
    /// resolve to the defining header.
    is_definition: bool = true,
    /// Enclosing C++ namespace path (e.g. `"pdfium::agg"`), or `""` at file scope.
    ns_prefix: []const u8 = "",
    /// Owning enum name when this symbol is an unscoped `EnumConstantDecl`,
    /// enabling `const kVal = _mod.EnumName.k_val;` re-exports.
    enum_owner: []const u8 = "",
    /// Positional template parameter metadata for a skipped `ClassTemplateDecl`.
    template_params: []const ExternalTemplateParam = &.{},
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
    OutOfMemory,
} || std.process.RunError;

/// Runs `zig c++ -x c++ -std=<ver> -Xclang -ast-dump=json -fsyntax-only` on
/// `options.source_path` and returns the raw stdout JSON bytes.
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
    var argv: std.ArrayList([]const u8) = .empty;
    defer argv.deinit(allocator);

    const std_flag = try allocator.print("-std={s}", .{options.std_version});
    defer allocator.free(std_flag);

    try argv.appendSlice(allocator, &.{
        options.zig_exe,
        "c++",
        "-x",
        "c++",
        std_flag,
        "-Xclang",
        "-ast-dump=json",
        "-fsyntax-only",
    });
    for (options.extra_args) |arg| {
        try argv.append(allocator, arg);
    }
    try argv.append(allocator, options.source_path);

    const result = try std.process.run(allocator, io, .{
        .argv = argv.items,
        .stdout_limit = .unlimited,
        .stderr_limit = .unlimited,
    });
    defer allocator.free(result.stderr);
    errdefer allocator.free(result.stdout);

    if (hasRealClangErrors(result.stderr)) {
        std.log.err("clang failed on {s}:\n{s}", .{ options.source_path, result.stderr });
        return error.ClangFailed;
    }

    const trimmed = std.mem.trimStart(u8, result.stdout, " \t\r\n");
    if (trimmed.len == 0 or trimmed[0] != '{') {
        std.log.err("clang produced no AST JSON for {s}:\n{s}", .{ options.source_path, result.stderr });
        return error.ClangFailed;
    }

    return result.stdout;
}

/// Returns true if `stderr` contains any genuine Clang diagnostic error,
/// ignoring Zig's harmless `.o` cache-rename error triggered by `-ast-dump=json`.
fn hasRealClangErrors(stderr: []const u8) bool {
    var lines = std.mem.splitScalar(u8, stderr, '\n');
    while (lines.next()) |line| {
        if (std.mem.find(u8, line, ": error:") != null or
            std.mem.find(u8, line, ": fatal error:") != null)
        {
            if (std.mem.find(u8, line, "failed to rename '") != null) continue;
            return true;
        }
    }
    return false;
}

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
            // declarations skipped in non-system local project headers so
            // CppTranslator can auto-wire cross-module `@import(...)` bindings.
            if (effective_file) |ef| {
                if (isLocalProjectHeader(ef, filter)) {
                    try collectExternalSymbols(arena_alloc, &ext_syms, obj_slice, meta, ef, "", filter, 0);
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
    has_inner: bool = false,
    inner_pos: ?usize = null,
    kind: []const u8 = "",
    name: []const u8 = "",
    loc_file: ?[]const u8 = null,
};

/// Fast shallow scan over a top-level declaration JSON object to extract its
/// `"kind"`, `"name"`, `"isImplicit"`, `"completeDefinition"`, `"loc"` file
/// path, and `"inner"` array offset without parsing `"inner"` into a DOM.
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
                } else if (std.mem.eql(u8, key, "loc")) {
                    if (i < obj_slice.len and obj_slice[i] == '{') {
                        if (findMatchingBrace(obj_slice, i)) |loc_end| {
                            meta.loc_file = extractLocFile(obj_slice[i..loc_end]);
                            i = loc_end;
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

/// Zero-DOM shallow recorder for declarations skipped in local project headers.
///
/// How it works:
/// Records named top-level declarations (`CXXRecordDecl`, `ClassTemplateDecl`,
/// `FunctionDecl`, `EnumDecl`, `TypedefDecl`, `TypeAliasDecl`, `VarDecl`, etc.),
/// peeks default template arguments on skipped `ClassTemplateDecl`s (so
/// `pod_deque<point_type>` expands to `pod_deque(point_type, 6)`), and descends
/// into `NamespaceDecl` / `LinkageSpecDecl` / `EnumDecl` up to bounded depth 4
/// while tracking Clang's stateful `LastLocFilename`.
fn collectExternalSymbols(
    arena: Allocator,
    out: *std.ArrayList(ExternalSymbol),
    obj_slice: []const u8,
    meta: DeclMeta,
    effective_file: []const u8,
    ns_prefix: []const u8,
    filter: FilterOptions,
    depth: usize,
) !void {
    if (depth > 4) return;
    const kind = meta.kind;

    // Recurse into skipped `NamespaceDecl` and `LinkageSpecDecl` blocks to index
    // local project symbols declared inside namespaces (e.g. `pdfium::agg::pod_deque`).
    if (std.mem.eql(u8, kind, "NamespaceDecl") or std.mem.eql(u8, kind, "LinkageSpecDecl")) {
        const is_ns = std.mem.eql(u8, kind, "NamespaceDecl");
        if (is_ns and std.mem.eql(u8, meta.name, "std")) return;
        const child_ns: []const u8 = if (is_ns and meta.name.len > 0) blk: {
            if (ns_prefix.len == 0) break :blk meta.name;
            break :blk try std.fmt.allocPrint(arena, "{s}::{s}", .{ ns_prefix, meta.name });
        } else ns_prefix;

        if (is_ns and meta.name.len > 0) {
            try out.append(arena, .{
                .name = try arena.dupe(u8, meta.name),
                .file = try arena.dupe(u8, effective_file),
                .is_namespace = true,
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
            if (!c_meta.is_implicit and isLocalProjectHeader(c_eff_file, filter)) {
                try collectExternalSymbols(arena, out, c_slice, c_meta, c_eff_file, child_ns, filter, depth + 1);
            }
        }
        return;
    }

    if (meta.name.len == 0) return;

    const is_record = std.mem.eql(u8, kind, "CXXRecordDecl");
    const is_class_tpl = std.mem.eql(u8, kind, "ClassTemplateDecl");
    const is_enum = std.mem.eql(u8, kind, "EnumDecl");
    const is_exportable = is_record or is_class_tpl or is_enum or
        std.mem.eql(u8, kind, "FunctionDecl") or
        std.mem.eql(u8, kind, "FunctionTemplateDecl") or
        std.mem.eql(u8, kind, "TypedefDecl") or
        std.mem.eql(u8, kind, "TypeAliasDecl") or
        std.mem.eql(u8, kind, "VarDecl");
    if (!is_exportable) return;

    const is_def = if (is_record)
        meta.complete_definition
    else if (is_class_tpl)
        (if (meta.inner_pos) |ip| classTemplateHasCompleteDef(obj_slice, ip) else false)
    else if (is_enum)
        meta.has_inner
    else
        true;

    var tpl_params: []const ExternalTemplateParam = &.{};
    if (is_class_tpl) {
        if (meta.inner_pos) |ip| {
            tpl_params = try peekClassTemplateParams(arena, obj_slice, ip);
        }
    }

    try out.append(arena, .{
        .name = try arena.dupe(u8, meta.name),
        .file = try arena.dupe(u8, effective_file),
        .is_namespace = false,
        .is_class_template = is_class_tpl,
        .is_enum = is_enum,
        .is_definition = is_def,
        .ns_prefix = try arena.dupe(u8, ns_prefix),
        .template_params = tpl_params,
    });

    // Also index unscoped `EnumConstantDecl` values inside local header enums
    // (e.g. `path_cmd_stop` inside `agg_basics.h::path_commands_e`) so consumer
    // modules can auto-import enum constants seamlessly. Scoped `enum class`
    // enumerators are intentionally excluded so `Color::None` and `Mode::None`
    // never collide in bare symbol lookup.
    if (is_enum and !meta.is_scoped_enum) {
        if (meta.inner_pos) |ip| {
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
                    try out.append(arena, .{
                        .name = try arena.dupe(u8, c_meta.name),
                        .file = try arena.dupe(u8, effective_file),
                        .is_definition = true,
                        .ns_prefix = try arena.dupe(u8, ns_prefix),
                        .enum_owner = try arena.dupe(u8, meta.name),
                    });
                }
            }
        }
    }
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
                .is_non_type = false,
                .default_arg = if (def_ty) |dt| try arena.dupe(u8, dt) else null,
            });
        } else if (std.mem.eql(u8, c_meta.kind, "NonTypeTemplateParmDecl")) {
            const def_val = try extractNonTypeDefaultFromSlice(arena, c_slice);
            try params.append(arena, .{
                .is_non_type = true,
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

/// Returns true if `header_path` is the paired C/C++ header for `source_file`:
/// same normalized directory, header extension (`.h`/`.hpp`/`.hh`/`.hxx`), and
/// identical filename stem (e.g. `./foo.h` <-> `foo.cpp`, `core/fxcrt/cfx_bitstream.h`
/// <-> `core/fxcrt/cfx_bitstream.cpp`).
pub fn isPairedHeader(header_path: []const u8, source_file: []const u8) bool {
    const h_dir = normalizeRelDir(std.fs.path.dirname(header_path) orelse "");
    const s_dir = normalizeRelDir(std.fs.path.dirname(source_file) orelse "");
    if (!std.mem.eql(u8, h_dir, s_dir)) return false;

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
    return h_stem.len > 0 and std.mem.eql(u8, h_stem, s_stem);
}

/// Normalizes a relative directory path by stripping leading `./` prefixes,
/// collapsing `.` to `""`, and trimming trailing path separators.
fn normalizeRelDir(raw_dir: []const u8) []const u8 {
    var d = raw_dir;
    while (d.len >= 2 and d[0] == '.' and std.fs.path.isSep(d[1])) {
        d = d[2..];
        while (d.len > 0 and std.fs.path.isSep(d[0])) {
            d = d[1..];
        }
    }
    while (d.len > 1 and std.fs.path.isSep(d[d.len - 1])) {
        d = d[0 .. d.len - 1];
    }
    if (std.mem.eql(u8, d, ".")) return "";
    return d;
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
