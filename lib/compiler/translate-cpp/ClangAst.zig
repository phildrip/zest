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

pub const FilterOptions = struct {
    /// Main C++ source path. When null (e.g. synthetic JSON unit tests), all
    /// non-implicit top-level declarations are kept.
    source_file: ?[]const u8 = null,
    /// When true, also keep declarations from non-system headers located under
    /// the same parent directory as `source_file` or inside `include_dirs`.
    include_local_headers: bool = true,
    /// Additional project include directories whose headers should be kept.
    include_dirs: []const []const u8 = &.{},
};

pub const ParsedDecls = struct {
    arena: std.heap.ArenaAllocator,
    decls: []const std.json.Value,
    /// Resolved origin file path for each declaration in `decls` (tracks
    /// Clang's stateful `LastLocFilename` inheritance so comment extraction
    /// always knows which source file owns each top-level node).
    decl_files: []const ?[]const u8,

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
        }
    }

    return .{
        .arena = arena,
        .decls = try decls.toOwnedSlice(arena_alloc),
        .decl_files = try decl_files.toOwnedSlice(arena_alloc),
    };
}

const DeclMeta = struct {
    is_implicit: bool = false,
    loc_file: ?[]const u8 = null,
};

/// Fast shallow scan over a top-level declaration JSON object to extract its
/// `"isImplicit"` flag and its own `"loc"` file path without parsing `"inner"`.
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
                } else if (std.mem.eql(u8, key, "loc")) {
                    if (i < obj_slice.len and obj_slice[i] == '{') {
                        if (findMatchingBrace(obj_slice, i)) |loc_end| {
                            meta.loc_file = extractLocFile(obj_slice[i..loc_end]);
                            i = loc_end;
                            continue;
                        }
                    }
                } else if (std.mem.eql(u8, key, "inner")) {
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

    if (filter.include_local_headers) {
        if (std.fs.path.dirname(source_file)) |src_dir| {
            if (std.mem.startsWith(u8, file, src_dir) and
                file.len > src_dir.len and
                file[src_dir.len] == '/')
            {
                return true;
            }
        }
        for (filter.include_dirs) |inc| {
            if (std.mem.startsWith(u8, file, inc)) return true;
        }
    }

    return false;
}

/// Identifies standard library and OS system headers that should never be
/// lowered into user translation output.
pub fn isSystemHeader(path: []const u8) bool {
    if (std.mem.startsWith(u8, path, "/usr/")) return true;
    if (std.mem.find(u8, path, "/lib/libcxx/") != null) return true;
    if (std.mem.find(u8, path, "/lib/libcxxabi/") != null) return true;
    if (std.mem.find(u8, path, "/lib/libunwind/") != null) return true;
    if (std.mem.find(u8, path, "/lib/include/") != null) return true;
    if (std.mem.find(u8, path, "/lib/libc/") != null) return true;
    if (std.mem.startsWith(u8, path, "<")) return true;
    return false;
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
