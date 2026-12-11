//! User declaration emitters for `CppTranslator`.
//!
//! Lowers C++ top-level and member declarations into idiomatic Zig:
//! - Merged namespaces, `extern "C"` linkage specs, type aliases, global
//!   variables, and enums (with duplicate-value tag aliasing).
//! - Records, class templates, C-ABI `extern struct`/`extern union` layout
//!   detection, concrete base subobject embedding and forwarding methods,
//!   VTable interfaces and derived adapters, and GTest `TEST_F`/`TEST_P`
//!   fixtures.
//! - Constructors, destructors, methods, function templates, free functions,
//!   parameter lists, and unused-parameter discards.

const std = @import("std");
const Allocator = std.mem.Allocator;
const ClangAst = @import("ClangAst.zig");
const Root = @import("CppTranslator.zig");
const CppTranslator = Root.CppTranslator;
const VTableInterfaceInfo = Root.VTableInterfaceInfo;
const ConcreteBaseInfo = Root.ConcreteBaseInfo;
const TemplateParamInfo = Root.TemplateParamInfo;
const Indexing = @import("indexing.zig");
const Stmts = @import("stmts.zig");
const Exprs = @import("exprs.zig");
const Types = @import("types.zig");
const AstUtils = @import("ast_utils.zig");

pub fn emitTopLevelDecls(
    self: *CppTranslator,
    decls: []const std.json.Value,
    decl_files: []const ?[]const u8,
) anyerror!void {
    // Pre-seed `current_source_file` from the first non-null decl file;
    // per-declaration origin files are also tracked in `decl_source_files`
    // so merged reopened namespaces keep accurate comment/range origins.
    if (decl_files.len > 0) {
        if (decl_files[0]) |f| self.current_source_file = f;
    }
    var root_decls: std.StringHashMapUnmanaged(void) = .empty;
    try Indexing.collectContainerDeclListNames(self, decls, &root_decls);
    try self.enclosing_container_decls.append(self.arena, root_decls);
    defer _ = self.enclosing_container_decls.pop();
    try emitDeclList(self, decls, 0, null);
}

pub fn emitNodeComments(
    self: *CppTranslator,
    node: std.json.Value,
    indent: usize,
    allow_doc_comment: bool,
) !void {
    if (!self.options.preserve_comments) return;
    const offset = ClangAst.getNodeOffset(node) orelse return;
    const explicit_file = ClangAst.getNodeFile(node);
    const file_path = if (explicit_file != null and !ClangAst.isSystemHeader(explicit_file.?))
        explicit_file.?
    else if (self.decl_source_files.get(ClangAst.getId(node))) |df|
        df
    else
        self.current_source_file orelse return;

    try self.comments.emitLeadingComments(&self.out, file_path, offset, indent, allow_doc_comment);
}

/// Emits a declaration slice at the current container level, merging reopened
/// named `NamespaceDecl` blocks (recursively for nested namespaces) into a
/// single Zig `struct` container so Zig never sees duplicate declarations.
fn emitDeclList(
    self: *CppTranslator,
    decls: []const std.json.Value,
    indent: usize,
    owner_record: ?[]const u8,
) anyerror!void {
    var emitted_ns: std.StringHashMapUnmanaged(void) = .empty;
    for (decls, 0..) |decl, idx| {
        if (ClangAst.getBool(decl, "isImplicit")) continue;
        if (std.mem.eql(u8, ClangAst.getKind(decl), "NamespaceDecl")) {
            const raw_name = ClangAst.getStr(decl, "name");
            if (raw_name != null and raw_name.?.len > 0) {
                const ns_name = raw_name.?;
                if (std.mem.eql(u8, ns_name, "std")) continue;
                if (emitted_ns.contains(ns_name)) continue;
                try emitted_ns.put(self.arena, ns_name, {});

                // Gather children from ALL sibling NamespaceDecls sharing `ns_name`
                // in declaration order so reopened namespaces merge seamlessly.
                var merged_children: std.ArrayList(std.json.Value) = .empty;
                for (decls[idx..]) |other| {
                    if (ClangAst.getBool(other, "isImplicit")) continue;
                    if (!std.mem.eql(u8, ClangAst.getKind(other), "NamespaceDecl")) continue;
                    const oname = ClangAst.getStr(other, "name") orelse continue;
                    if (!std.mem.eql(u8, oname, ns_name)) continue;
                    try merged_children.appendSlice(self.arena, ClangAst.getInner(other));
                }
                try emitMergedNamespace(self, decl, ns_name, merged_children.items, indent);
                continue;
            }
        }
        try emitDecl(self, decl, indent, owner_record);
    }
}

fn emitDecl(
    self: *CppTranslator,
    node: std.json.Value,
    indent: usize,
    owner_record: ?[]const u8,
) anyerror!void {
    if (ClangAst.getBool(node, "isImplicit")) return;

    // Restore or flow `current_source_file` so merged namespace children
    // originating in separate `.h`/`.cpp` files keep accurate file origins.
    if (self.decl_source_files.get(ClangAst.getId(node))) |sf| {
        self.current_source_file = sf;
    }
    if (ClangAst.getNodeFile(node)) |nf| {
        if (!ClangAst.isSystemHeader(nf)) self.current_source_file = nf;
    }

    const kind = ClangAst.getKind(node);

    if (std.mem.eql(u8, kind, "NamespaceDecl")) {
        try emitNamespace(self, node, indent);
    } else if (std.mem.eql(u8, kind, "LinkageSpecDecl")) {
        try emitLinkageSpec(self, node, indent);
    } else if (std.mem.eql(u8, kind, "EnumDecl")) {
        try emitEnum(self, node, indent);
    } else if (std.mem.eql(u8, kind, "CXXRecordDecl")) {
        try emitRecord(self, node, indent, false);
    } else if (std.mem.eql(u8, kind, "ClassTemplateDecl")) {
        try emitClassTemplate(self, node, indent);
    } else if (std.mem.eql(u8, kind, "FunctionTemplateDecl")) {
        try emitFunctionTemplate(self, node, indent);
    } else if (std.mem.eql(u8, kind, "FunctionDecl")) {
        // Skip forward declarations if an out-of-line body exists elsewhere.
        if (!AstUtils.hasCompoundStmt(node) and self.out_of_line_defs.contains(ClangAst.getId(node))) return;
        try emitFunction(self, node, indent, false);
    } else if (std.mem.eql(u8, kind, "CXXMethodDecl") or
        std.mem.eql(u8, kind, "CXXConstructorDecl") or
        std.mem.eql(u8, kind, "CXXDestructorDecl"))
    {
        // Out-of-line definitions are emitted inside their owning struct;
        // skip them at namespace/TU scope.
        if (owner_record == null and ClangAst.getStr(node, "previousDecl") != null) return;
    } else if (std.mem.eql(u8, kind, "TypeAliasDecl") or std.mem.eql(u8, kind, "TypedefDecl")) {
        try emitTypeAlias(self, node, indent);
    } else if (std.mem.eql(u8, kind, "VarDecl")) {
        try emitGlobalVar(self, node, indent);
    } else if (std.mem.eql(u8, kind, "UsingDirectiveDecl") or
        std.mem.eql(u8, kind, "UsingDecl") or
        std.mem.eql(u8, kind, "AccessSpecDecl") or
        std.mem.eql(u8, kind, "EmptyDecl"))
    {
        // Handled via Clang's already-resolved references.
    } else if (self.options.emit_todos and kind.len > 0) {
        try self.writeIndent(indent);
        try self.print("// TODO(translate-cpp): unsupported declaration kind `{s}`\n", .{kind});
    }
}

fn emitMergedNamespace(
    self: *CppTranslator,
    first_node: std.json.Value,
    name: []const u8,
    children: []const std.json.Value,
    indent: usize,
) !void {
    if (std.mem.eql(u8, name, "std")) return;
    if (self.decl_source_files.get(ClangAst.getId(first_node))) |sf| {
        self.current_source_file = sf;
    }

    try self.ns_stack.append(self.arena, name);
    defer _ = self.ns_stack.pop();

    var ns_decls: std.StringHashMapUnmanaged(void) = .empty;
    try Indexing.collectContainerDeclListNames(self, children, &ns_decls);
    if (indent == 0) {
        try self.user_ns_decl_names.put(self.arena, name, ns_decls);
    }
    try self.ns_decl_sets_stack.append(self.arena, ns_decls);
    defer _ = self.ns_decl_sets_stack.pop();
    try self.enclosing_container_decls.append(self.arena, ns_decls);
    defer _ = self.enclosing_container_decls.pop();

    const vis = self.declVisibility();
    try emitNodeComments(self, first_node, indent, true);
    try self.writeIndent(indent);
    try self.print("{s}const {s} = struct {{\n", .{ vis, try Types.escapeZigIdent(self.arena, name) });
    try emitDeclList(self, children, indent + 1, null);
    if (indent == 0) {
        try self.ns_inject_points.append(self.arena, .{
            .ns_name = name,
            .offset = self.out.items.len,
        });
    }
    try self.writeIndent(indent);
    try self.write("};\n\n");
}

fn emitNamespace(self: *CppTranslator, node: std.json.Value, indent: usize) !void {
    const raw_name = ClangAst.getStr(node, "name");
    if (raw_name == null or raw_name.?.len == 0) {
        // Anonymous C++ namespace (`namespace { ... }`) has internal linkage
        // in the enclosing scope: emit declarations privately without wrapping
        // them in an artificial `anonymous_ns` struct.
        self.in_anonymous_ns += 1;
        defer self.in_anonymous_ns -= 1;
        try emitDeclList(self, ClangAst.getInner(node), indent, null);
        return;
    }
    try emitMergedNamespace(self, node, raw_name.?, ClangAst.getInner(node), indent);
}

fn emitLinkageSpec(self: *CppTranslator, node: std.json.Value, indent: usize) !void {
    const lang = ClangAst.getStr(node, "language") orelse "C";
    const is_extern_c = std.mem.eql(u8, lang, "C");
    for (ClangAst.getInner(node)) |child| {
        if (std.mem.eql(u8, ClangAst.getKind(child), "FunctionDecl")) {
            if (!AstUtils.hasCompoundStmt(child) and self.out_of_line_defs.contains(ClangAst.getId(child))) continue;
            try emitFunction(self, child, indent, is_extern_c);
        } else {
            try emitDecl(self, child, indent, null);
        }
    }
}

fn emitTypeAlias(self: *CppTranslator, node: std.json.Value, indent: usize) !void {
    if (self.anonymous_typedef_targets.contains(ClangAst.getId(node))) return;
    const name = ClangAst.getStr(node, "name") orelse return;
    const qt = ClangAst.getQualType(node);
    const dqt = ClangAst.getDesugaredQualType(node);
    // Skip C `typedef struct Foo Foo;` self-aliases that would shadow a struct.
    const clean_qt = Types.stripTypeQualifiers(qt);
    if (std.mem.eql(u8, clean_qt, name)) return;
    const eff_qt = if (Types.shouldPreferDesugaredType(qt, dqt)) dqt else qt;
    const zig_ty = try Types.translateType(self, eff_qt, false);
    try emitNodeComments(self, node, indent, true);
    try self.writeIndent(indent);
    try self.print("{s}const {s} = {s};\n", .{ self.declVisibility(), try Types.escapeZigIdent(self.arena, name), zig_ty });
}

/// Returns true when `expr` contains a call to an external/runtime function or
/// heap allocation (`CXXNewExpr`) that cannot execute at Zig `comptime` inside a
/// module-level or struct-level `var` initializer (e.g. GTest registration calls).
fn exprHasNonComptimeCall(self: *const CppTranslator, node: std.json.Value) bool {
    const k = ClangAst.getKind(node);
    if (std.mem.eql(u8, k, "CXXNewExpr")) return true;
    if (std.mem.eql(u8, k, "CallExpr")) {
        const inner = ClangAst.getInner(node);
        if (inner.len > 0) {
            const cid = AstUtils.findCalleeRefId(inner[0]);
            if (cid == null or !self.user_decl_ids.contains(cid.?)) {
                return true;
            }
        }
    }
    if (std.mem.eql(u8, k, "CXXMemberCallExpr")) {
        const inner = ClangAst.getInner(node);
        if (inner.len > 0) {
            const mid = ClangAst.getReferencedMemberDeclId(inner[0]);
            if (mid == null or !self.user_decl_ids.contains(mid.?)) {
                return true;
            }
        }
    }
    for (ClangAst.getInner(node)) |c| {
        if (exprHasNonComptimeCall(self, c)) return true;
    }
    return false;
}

fn emitGlobalVar(self: *CppTranslator, node: std.json.Value, indent: usize) !void {
    const vid = ClangAst.getId(node);
    // Skip out-of-line static class member definitions (`Foo::kTable = ...;`)
    // that were already merged into their owning struct declaration.
    if (vid.len > 0 and self.out_of_line_static_member_def_ids.contains(vid)) return;
    // Skip uninitialized `extern` declarations when either a later definition
    // supersedes `vid` (`out_of_line_var_defs.contains(vid)`) or this node is
    // a trailing `extern` redeclaration after an earlier decl/def.
    const is_uninit = ClangAst.getInner(node).len == 0;
    if (vid.len > 0 and is_uninit and self.out_of_line_var_defs.contains(vid)) return;
    if (is_uninit and
        std.mem.eql(u8, ClangAst.getStr(node, "storageClass") orelse "", "extern") and
        ClangAst.getStr(node, "previousDecl") != null)
    {
        return;
    }
    const name = ClangAst.getStr(node, "name") orelse return;
    const qt = ClangAst.getQualType(node);
    const dqt = ClangAst.getDesugaredQualType(node);
    // Leading `const ` on a pointer (`static const char* p = nullptr;`) makes the
    // pointee const, NOT the pointer variable itself; only top-level constness
    // (non-pointer `const T`, `T* const`, or `constexpr`) lowers to Zig `const`.
    const trimmed_qt = std.mem.trimEnd(u8, qt, " \t");
    const is_top_const = ClangAst.getBool(node, "constexpr") or
        (std.mem.startsWith(u8, qt, "const ") and !Types.isPointerType(qt)) or
        std.mem.endsWith(u8, trimmed_qt, "* const") or
        std.mem.endsWith(u8, trimmed_qt, "*const");
    const is_const = is_top_const and !self.mutated_var_ids.contains(vid);
    const eff_qt = if (Types.shouldPreferDesugaredType(qt, dqt)) dqt else qt;
    const zig_ty = try Types.translateVarType(self, eff_qt, vid);
    const kw = if (is_const) "const" else "var";

    try emitNodeComments(self, node, indent, true);
    try self.writeIndent(indent);
    try self.print("{s}{s} {s}: {s} = ", .{ self.declVisibility(), kw, try Types.escapeZigIdent(self.arena, name), zig_ty });
    const inner = ClangAst.getInner(node);
    if (inner.len > 0) {
        const eff_var_indexed = self.indexed_ptr_ids.contains(vid);
        const eff_var_nullable = self.nullable_ptr_ids.contains(vid);
        if (!is_const and exprHasNonComptimeCall(self, inner[0])) {
            // Zig evaluates container-level `var` initializers at comptime; C++
            // dynamic static initializers calling extern/runtime functions (e.g.
            // test registration `MakeAndRegisterTestInfo(...)`) cannot run at comptime.
            try self.write(if (std.mem.startsWith(u8, zig_ty, "?")) "null" else "undefined");
        } else if (eff_var_indexed and try Stmts.tryEmitBitCastForIndexedPtr(self, inner[0], eff_var_nullable)) {
            // Emitted `@as([*]T / ?[*]T, @ptrCast(...))` matching global pointer type.
        } else if (!(try Stmts.tryEmitFixedArrayStringInit(self, eff_qt, inner[0]))) {
            try Exprs.emitExpr(self, inner[0]);
        }
    } else if (ClangAst.getStr(node, "TemplateInstantiationPattern")) |pat_id| {
        if (self.decl_nodes_by_id.get(pat_id)) |pat_node| {
            const pat_in = ClangAst.getInner(pat_node);
            if (pat_in.len > 0) {
                try Exprs.emitExpr(self, pat_in[0]);
            } else {
                try self.write("undefined");
            }
        } else {
            try self.write("undefined");
        }
    } else {
        try self.write("undefined");
    }
    try self.write(";\n");
}

/// Infers the Zig underlying integer type for a C/C++ `EnumDecl`:
/// - Uses `fixedUnderlyingType` when explicitly specified (`enum Foo : uint16_t`).
/// - Otherwise scans all `EnumConstantDecl` values (tracking C +1 auto-increment)
///   and picks `"i32"` when all values fit in `i32`, widening to `"u32"`, `"i64"`,
///   or `"u64"` when unsigned or 64-bit constants (e.g. `0x80000000U`) require it.
pub fn inferEnumUnderlyingZigType(self: *CppTranslator, node: std.json.Value) ![]const u8 {
    if (ClangAst.getFixedUnderlyingType(node)) |ft| {
        const fixed_ty = try Types.translateType(self, ft, false);
        // Zig forbids `enum(bool)` — normalize `enum : bool` to `u1` at the source
        // so `enum_underlying_types`, `enum_consts`, and all casts stay consistent.
        return if (std.mem.eql(u8, fixed_ty, "bool")) "u1" else fixed_ty;
    }
    var has_negative = false;
    var min_signed: i128 = 0;
    var max_unsigned: u128 = 0;
    var next_val: ?i128 = 0;
    for (ClangAst.getInner(node)) |child| {
        if (!std.mem.eql(u8, ClangAst.getKind(child), "EnumConstantDecl")) continue;
        const c_inner = ClangAst.getInner(child);
        if (c_inner.len > 0) {
            if (AstUtils.extractConstantExprValue(c_inner[0])) |val_str| {
                if (std.fmt.parseInt(i128, val_str, 10)) |sv| {
                    if (sv < 0) {
                        has_negative = true;
                        if (sv < min_signed) min_signed = sv;
                    } else {
                        const uv: u128 = @intCast(sv);
                        if (uv > max_unsigned) max_unsigned = uv;
                    }
                    next_val = std.math.add(i128, sv, 1) catch null;
                    continue;
                } else |_| {}
                if (std.fmt.parseInt(u128, val_str, 10)) |uv| {
                    if (uv > max_unsigned) max_unsigned = uv;
                    next_val = null;
                    continue;
                } else |_| {}
            }
            next_val = null;
        } else if (next_val) |sv| {
            if (sv < 0) {
                has_negative = true;
                if (sv < min_signed) min_signed = sv;
            } else {
                const uv: u128 = @intCast(sv);
                if (uv > max_unsigned) max_unsigned = uv;
            }
            next_val = std.math.add(i128, sv, 1) catch null;
        }
    }
    if (!has_negative) {
        if (max_unsigned <= std.math.maxInt(i32)) return "i32";
        if (max_unsigned <= std.math.maxInt(u32)) return "u32";
        if (max_unsigned <= std.math.maxInt(i64)) return "i64";
        return "u64";
    }
    if (min_signed >= std.math.minInt(i32) and max_unsigned <= std.math.maxInt(i32)) return "i32";
    return "i64";
}

/// Emits a C/C++ `EnumDecl`:
/// - Named enums (including `typedef enum { ... } Name;` resolved via
///   `decl_zig_names`) emit `pub const Name = enum(T) { ... };`.
/// - Anonymous C/C++ enums (`enum { MODE_A = 1, MODE_B = 2 };`) emit direct
///   scope-level `pub const MODE_A: T = 1;` constants (preserving C's +1
///   auto-increment semantics) so references resolve directly as `MODE_A`
///   without any bogus enum prefix.
fn emitEnum(self: *CppTranslator, node: std.json.Value, indent: usize) !void {
    const eid = ClangAst.getId(node);
    const resolved_name = self.decl_zig_names.get(eid) orelse ClangAst.getStr(node, "name") orelse "";
    const underlying = try inferEnumUnderlyingZigType(self, node);

    if (resolved_name.len == 0) {
        try emitNodeComments(self, node, indent, true);
        var next_int_val: ?i64 = 0;
        var prev_const_name: ?[]const u8 = null;
        for (ClangAst.getInner(node)) |child| {
            if (!std.mem.eql(u8, ClangAst.getKind(child), "EnumConstantDecl")) continue;
            const raw_name = ClangAst.getStr(child, "name") orelse continue;
            const zig_ident = try Types.escapeZigIdent(self.arena, raw_name);

            try emitNodeComments(self, child, indent, true);
            try self.writeIndent(indent);
            try self.print("{s}const {s}: {s} = ", .{ self.declVisibility(), zig_ident, underlying });
            const c_inner = ClangAst.getInner(child);
            if (c_inner.len > 0) {
                if (AstUtils.extractConstantExprValue(c_inner[0])) |val_str| {
                    try self.write(val_str);
                    if (std.fmt.parseInt(i64, val_str, 10)) |parsed| {
                        next_int_val = std.math.add(i64, parsed, 1) catch null;
                    } else |_| {
                        next_int_val = null;
                    }
                } else {
                    try Exprs.emitExpr(self, c_inner[0]);
                    next_int_val = null;
                }
            } else if (next_int_val) |v| {
                try self.print("{d}", .{v});
                next_int_val = std.math.add(i64, v, 1) catch null;
            } else if (prev_const_name) |pn| {
                try self.print("{s} + 1", .{pn});
            } else {
                try self.write("0");
                next_int_val = 1;
            }
            try self.write(";\n");
            prev_const_name = zig_ident;
        }
        try self.write("\n");
        return;
    }

    // Zig requires an integer tag type for `enum(T)` (never `enum(bool)`).
    const zig_enum_backing: []const u8 = if (std.mem.eql(u8, underlying, "bool")) "u1" else underlying;
    try emitNodeComments(self, node, indent, true);
    try self.writeIndent(indent);
    try self.print("{s}const {s} = enum({s}) {{\n", .{ self.declVisibility(), try Types.escapeZigIdent(self.arena, resolved_name), zig_enum_backing });

    // Track evaluated integer tag values and emitted tag names so C++ alias
    // enumerators sharing an earlier tag's integer value (`kLast = kLuminosity`)
    // emit as `pub const k_last: @This() = .k_luminosity;` inside the enum
    // instead of failing Zig Sema with `enum tag value already taken`.
    const EnumAlias = struct { alias_tag: []const u8, target_tag: []const u8 };
    var seen_values: std.AutoHashMapUnmanaged(i128, []const u8) = .empty;
    var seen_tags: std.StringHashMapUnmanaged(void) = .empty;
    var aliases: std.ArrayList(EnumAlias) = .empty;
    var next_val: ?i128 = 0;
    var prev_was_skipped = false;

    for (ClangAst.getInner(node)) |child| {
        if (!std.mem.eql(u8, ClangAst.getKind(child), "EnumConstantDecl")) continue;
        const raw_name = ClangAst.getStr(child, "name") orelse continue;
        const tag = try Types.toZigEnumTag(self.arena, raw_name);
        if (seen_tags.contains(tag)) {
            prev_was_skipped = true;
            continue;
        }

        const c_inner = ClangAst.getInner(child);
        var eval_val: ?i128 = null;
        var explicit_val_str: ?[]const u8 = null;
        if (c_inner.len > 0) {
            if (AstUtils.extractConstantExprValue(c_inner[0])) |val_str| {
                explicit_val_str = val_str;
                if (std.mem.eql(u8, val_str, "false")) {
                    eval_val = 0;
                } else if (std.mem.eql(u8, val_str, "true")) {
                    eval_val = 1;
                } else {
                    eval_val = std.fmt.parseInt(i128, val_str, 10) catch null;
                }
            }
        } else {
            eval_val = next_val;
        }

        if (eval_val) |ev| {
            if (seen_values.get(ev)) |first_tag| {
                try seen_tags.put(self.arena, tag, {});
                try aliases.append(self.arena, .{ .alias_tag = tag, .target_tag = first_tag });
                next_val = std.math.add(i128, ev, 1) catch null;
                prev_was_skipped = true;
                continue;
            }
            try seen_values.put(self.arena, ev, tag);
            next_val = std.math.add(i128, ev, 1) catch null;
        } else {
            next_val = null;
        }
        try seen_tags.put(self.arena, tag, {});

        try emitNodeComments(self, child, indent + 1, true);
        try self.writeIndent(indent + 1);
        try self.print("{s}", .{try Types.escapeZigIdent(self.arena, tag)});
        if (c_inner.len > 0) {
            if (explicit_val_str) |val_str| {
                try self.write(" = ");
                if (std.mem.eql(u8, val_str, "false")) {
                    try self.write("0");
                } else if (std.mem.eql(u8, val_str, "true")) {
                    try self.write("1");
                } else {
                    try self.write(val_str);
                }
            } else {
                const before_eq = self.out.items.len;
                try self.write(" = ");
                const val_start = self.out.items.len;
                try Exprs.emitExpr(self, c_inner[0]);
                const emitted_val = std.mem.trim(u8, self.out.items[val_start..], " \t\n");
                if (std.mem.eql(u8, emitted_val, "undefined")) {
                    // Omit `= undefined` on un-evaluated enum constants so Zig
                    // auto-increments instead of failing with illegal behavior.
                    self.out.shrinkRetainingCapacity(before_eq);
                } else if (std.mem.eql(u8, emitted_val, "false")) {
                    self.out.shrinkRetainingCapacity(val_start);
                    try self.write("0");
                } else if (std.mem.eql(u8, emitted_val, "true")) {
                    self.out.shrinkRetainingCapacity(val_start);
                    try self.write("1");
                }
            }
        } else if (prev_was_skipped) {
            // Previous enumerator was emitted as an alias (not a Zig enum field),
            // so emit the exact C++ auto-incremented integer value explicitly
            // to prevent Zig's implicit +1 counter from drifting.
            if (eval_val) |ev| {
                try self.print(" = {d}", .{ev});
            }
        }
        prev_was_skipped = false;
        try self.write(",\n");
    }

    // Non-exhaustive `_` allows arbitrary C++ integer casts (`@enumFromInt`),
    // except when a `u1` (from C++ `enum : bool`) already defines BOTH distinct
    // values `0` and `1` (check `seen_values`, NOT `seen_tags`, so an enum with
    // an alias like `{ kOff = false, kAlias = kOff }` still emits `_,`).
    if (!std.mem.eql(u8, zig_enum_backing, "u1") or seen_values.count() < 2) {
        try self.writeIndent(indent + 1);
        try self.write("_,\n");
    }
    if (aliases.items.len > 0) {
        try self.write("\n");
        for (aliases.items) |al| {
            try self.writeIndent(indent + 1);
            try self.print("pub const {s}: @This() = .{s};\n", .{
                try Types.escapeZigIdent(self.arena, al.alias_tag),
                try Types.escapeZigIdent(self.arena, al.target_tag),
            });
        }
    }
    try self.writeIndent(indent);
    try self.write("};\n\n");
}

/// Emits a C++ `ClassTemplateDecl` as an idiomatic Zig `comptime` generic
/// type constructor (`pub fn Name(comptime T: type, comptime S: u32) type`).
///
/// When Clang also produced concrete `ClassTemplateSpecializationDecl`s
/// (whose method bodies are fully type-checked and cast-resolved), we emit
/// those concrete structs AND emit a `comptime` dispatcher `pub fn Name(...)`
/// that returns each concrete specialization when its arguments match, falling
/// back to the generic `struct { ... }` body for uninstantiated type aliases.
fn emitClassTemplate(self: *CppTranslator, node: std.json.Value, indent: usize) !void {
    const raw_name = ClangAst.getStr(node, "name") orelse return;
    const SpecEntry = struct {
        zig_name: []const u8,
        spec_node: std.json.Value,
    };
    var specs: std.ArrayList(SpecEntry) = .empty;
    var tparams: std.ArrayList(TemplateParamInfo) = .empty;
    var body_record: ?std.json.Value = null;

    for (ClangAst.getInner(node)) |child| {
        const ck = ClangAst.getKind(child);
        if (std.mem.eql(u8, ck, "TemplateTypeParmDecl")) {
            try tparams.append(self.arena, .{
                .name = ClangAst.getStr(child, "name") orelse "T",
                .is_type = true,
            });
        } else if (std.mem.eql(u8, ck, "NonTypeTemplateParmDecl")) {
            const pqt = ClangAst.getQualType(child);
            const zig_vty = if (pqt.len > 0) try Types.translateType(self, pqt, false) else "usize";
            try tparams.append(self.arena, .{
                .name = ClangAst.getStr(child, "name") orelse "N",
                .is_type = false,
                .value_zig_type = zig_vty,
            });
        } else if (std.mem.eql(u8, ck, "CXXRecordDecl") and ClangAst.getBool(child, "completeDefinition")) {
            body_record = child;
        }
    }
    // Skip forward-declared `ClassTemplateDecl`s (`template <class T> class Pt;`):
    // Clang attaches specializations to the first declaration, so Pass 1 pooled
    // them in `class_template_specs` and we emit everything once on the definition.
    const rec_body = body_record orelse return;
    if (tparams.items.len == 0) return;
    try self.user_emitted_templates.put(self.arena, raw_name, {});

    const spec_key = if (self.ns_stack.items.len > 0)
        try self.qualifyWithCurrentNs(raw_name)
    else
        raw_name;
    if (self.class_template_specs.get(spec_key)) |pooled_specs| {
        for (pooled_specs.items) |child| {
            // Bind non-type template parameter names -> concrete values while
            // emitting this specialization so uninstantiated static constexpr
            // members referencing e.g. `S` or `Flag` resolve cleanly.
            const prev_spec_vals = self.active_spec_nontype_vals;
            self.active_spec_nontype_vals = .empty;
            defer self.active_spec_nontype_vals = prev_spec_vals;
            var aidx: usize = 0;
            for (ClangAst.getInner(child)) |sc| {
                if (!std.mem.eql(u8, ClangAst.getKind(sc), "TemplateArgument")) continue;
                if (aidx < tparams.items.len and !tparams.items[aidx].is_type) {
                    if (try AstUtils.formatNonTypeArgValue(self.arena, sc, tparams.items[aidx].value_zig_type, &self.enum_underlying_types)) |vtxt| {
                        try self.active_spec_nontype_vals.put(self.arena, tparams.items[aidx].name, vtxt);
                    }
                }
                aidx += 1;
            }
            try emitRecord(self, child, indent, true);
            const sid = ClangAst.getId(child);
            const sname = self.decl_zig_names.get(sid) orelse try mangleSpecializationName(self, child);
            try specs.append(self.arena, .{ .zig_name = sname, .spec_node = child });
        }
    }
    _ = rec_body;

    // Track active template parameters while emitting the generic body so
    // `T`/`S` are recognized as local comptime params rather than externals.
    const prev_active = self.active_template_params;
    self.active_template_params = .empty;
    defer self.active_template_params = prev_active;
    for (tparams.items) |tp| {
        try self.active_template_params.put(self.arena, tp.name, {});
    }

    const prev_record = self.current_record;
    self.current_record = raw_name;
    defer self.current_record = prev_record;

    try emitNodeComments(self, node, indent, true);
    try self.writeIndent(indent);
    try self.print("{s}fn {s}(", .{ self.declVisibility(), try Types.escapeZigIdent(self.arena, raw_name) });
    for (tparams.items, 0..) |tp, idx| {
        if (idx > 0) try self.write(", ");
        if (tp.is_type) {
            try self.print("comptime {s}: type", .{try Types.escapeZigIdent(self.arena, tp.name)});
        } else {
            try self.print("comptime {s}: {s}", .{ try Types.escapeZigIdent(self.arena, tp.name), tp.value_zig_type });
        }
    }
    try self.write(") type {\n");

    // Dispatch to concrete Clang-instantiated specializations first.
    for (specs.items) |sp| {
        var arg_idx: usize = 0;
        var cond_buf: std.ArrayList(u8) = .empty;
        for (ClangAst.getInner(sp.spec_node)) |sc| {
            if (!std.mem.eql(u8, ClangAst.getKind(sc), "TemplateArgument")) continue;
            if (arg_idx >= tparams.items.len) break;
            const tp = tparams.items[arg_idx];
            if (arg_idx > 0) try cond_buf.appendSlice(self.arena, " and ");
            if (tp.is_type) {
                const aqt = ClangAst.getQualType(sc);
                const azig = try Types.translateType(self, aqt, false);
                try cond_buf.appendSlice(self.arena, try self.arena.print("{s} == {s}", .{
                    try Types.escapeZigIdent(self.arena, tp.name),
                    azig,
                }));
            } else if (std.mem.eql(u8, tp.value_zig_type, "bool")) {
                const bval = AstUtils.formatBoolTemplateArg(sc);
                try cond_buf.appendSlice(self.arena, try self.arena.print("{s} == {s}", .{
                    try Types.escapeZigIdent(self.arena, tp.name),
                    bval,
                }));
            } else if (self.enum_underlying_types.contains(tp.value_zig_type)) {
                const aval = (try AstUtils.formatTemplateArgIntegral(self.arena, sc)) orelse "0";
                try cond_buf.appendSlice(self.arena, try self.arena.print("@intFromEnum({s}) == {s}", .{
                    try Types.escapeZigIdent(self.arena, tp.name),
                    aval,
                }));
            } else {
                const aval = (try AstUtils.formatTemplateArgIntegral(self.arena, sc)) orelse "0";
                try cond_buf.appendSlice(self.arena, try self.arena.print("{s} == {s}", .{
                    try Types.escapeZigIdent(self.arena, tp.name),
                    aval,
                }));
            }
            arg_idx += 1;
        }
        if (cond_buf.items.len > 0) {
            try self.writeIndent(indent + 1);
            try self.print("if ({s}) return {s};\n", .{
                cond_buf.items,
                try Types.escapeZigIdent(self.arena, sp.zig_name),
            });
        }
    }

    if (body_record) |rec| {
        try self.record_stack.append(self.arena, raw_name);
        defer _ = self.record_stack.pop();
        var tp_set: std.StringHashMapUnmanaged(void) = .empty;
        for (tparams.items) |tp| {
            if (tp.name.len > 0) try tp_set.put(self.arena, tp.name, {});
        }
        try self.enclosing_container_decls.append(self.arena, tp_set);
        defer _ = self.enclosing_container_decls.pop();

        try self.writeIndent(indent + 1);
        try self.write("return struct {\n");
        try emitRecordMembers(self, rec, indent + 2, raw_name);
        try self.writeIndent(indent + 1);
        try self.write("};\n");
    } else {
        try self.writeIndent(indent + 1);
        try self.write("@compileError(\"uninstantiated C++ class template specialization\");\n");
    }

    try self.writeIndent(indent);
    try self.write("}\n\n");
}

fn emitRecord(
    self: *CppTranslator,
    node: std.json.Value,
    indent: usize,
    is_specialization: bool,
) !void {
    const inner = ClangAst.getInner(node);
    // Skip pure forward declarations (`class Foo;`) and incomplete template
    // specializations (`using Pt16 = Pt<int16_t>;` where `completeDefinition` is false).
    if (is_specialization and !ClangAst.getBool(node, "completeDefinition")) return;
    if (!ClangAst.getBool(node, "completeDefinition") and inner.len == 0) return;

    const id = ClangAst.getId(node);
    const name = self.decl_zig_names.get(id) orelse
        (if (is_specialization) try mangleSpecializationName(self, node) else ClangAst.getStr(node, "name") orelse "AnonymousStruct");

    // Lift `TEST_F(Fixture, Name)` and `TEST_P(Fixture, Name)` shim subclasses
    // directly into native Zig `test "Fixture.Name"` blocks running via `zest_gmock`!
    if (!is_specialization and
        (std.mem.startsWith(u8, name, "__zest_gtest_fixture_") or
            std.mem.startsWith(u8, name, "__zest_gtest_param_")))
    {
        try emitGtestFixtureOrParamTest(self, node, name, indent);
        return;
    }

    const prev_record = self.current_record;
    self.current_record = name;
    defer self.current_record = prev_record;
    try self.record_stack.append(self.arena, name);
    defer _ = self.record_stack.pop();

    // Abstract/polymorphic interface classes lower directly to idiomatic
    // Zig fat-pointer VTable interfaces (matching `std.mem.Allocator`).
    if (!is_specialization) {
        if (self.vtable_interfaces.get(id)) |iface| {
            try emitVTableInterface(self, node, iface, indent);
            return;
        }
    }

    const tag_used = ClangAst.getStr(node, "tagUsed") orelse "struct";
    const is_union = std.mem.eql(u8, tag_used, "union");
    const qual_name = try self.qualifyWithCurrentNs(name);
    const is_extern_c_rec = !is_specialization and
        (self.extern_c_record_ids.contains(id) or self.extern_c_record_names.contains(qual_name));
    const c_abi_ok = isRecordNodeCAbiCompatible(self, node, 0);
    const container_kw: []const u8 = if (is_union and c_abi_ok)
        "extern union"
    else if (is_union)
        "union"
    else if (is_extern_c_rec and c_abi_ok)
        "extern struct"
    else
        "struct";

    try emitNodeComments(self, node, indent, true);
    try self.writeIndent(indent);
    try self.print("{s}const {s} = {s} {{\n", .{ self.declVisibility(), try Types.escapeZigIdent(self.arena, name), container_kw });
    try emitRecordMembers(self, node, indent + 1, name);
    try self.writeIndent(indent);
    try self.write("};\n\n");
}

/// Recursively verifies that a `CXXRecordDecl` has C-ABI-compatible fields
/// and layout before emitting Zig `extern struct` / `extern union`.
///
/// Rejects records with C++ inheritance, virtual methods, references,
/// non-ABI STL/vocabulary by-value fields (`std::string`, `std::vector`,
/// spans, tuples, etc.), or any by-value nested struct/union (including
/// fixed arrays thereof) whose own Zig layout is auto-layout rather than
/// `extern struct`/`extern union`. Bounded by `depth <= 16` against cycles.
pub fn isRecordNodeCAbiCompatible(self: *const CppTranslator, node: std.json.Value, depth: usize) bool {
    if (depth > 16) return false;
    if (ClangAst.getBases(node).len > 0) return false;
    for (ClangAst.getInner(node)) |child| {
        const ck = ClangAst.getKind(child);
        if (std.mem.eql(u8, ck, "CXXMethodDecl") and
            (ClangAst.getBool(child, "virtual") or ClangAst.getBool(child, "pure")))
        {
            return false;
        }
        if (!std.mem.eql(u8, ck, "FieldDecl")) continue;
        const qt = ClangAst.getQualType(child);
        const dqt = ClangAst.getDesugaredQualType(child);
        if (Types.isReferenceType(qt)) return false;
        if (Types.isPointerType(qt)) continue;

        // Strip any fixed array dimensions `[N]` to inspect the element type
        // (`InnerBad items[2]` has the same C-ABI requirement as `InnerBad`).
        const elem_qt = Types.stripFixedArrayDims(qt);
        const elem_dqt = Types.stripFixedArrayDims(dqt);
        if (Types.isPointerType(elem_qt) or Types.isPointerType(elem_dqt)) continue;
        if (std.mem.find(u8, elem_qt, "(*)") != null or std.mem.find(u8, elem_dqt, "(*)") != null) continue;
        if (Types.isAnyStlStringType(elem_qt) or Types.isAnyStlStringType(elem_dqt) or
            Types.isStlVectorType(elem_qt) or Types.isStlVectorType(elem_dqt) or
            Types.isStlMapType(elem_qt) or Types.isStlMapType(elem_dqt) or
            Types.isStlLiftedType(elem_qt) or Types.isStlLiftedType(elem_dqt) or
            Types.isStlOptionalType(elem_qt) or Types.isStlOptionalType(elem_dqt) or
            Types.isStlTupleType(elem_qt) or Types.isStlTupleType(elem_dqt) or
            Types.isStlPairType(elem_qt) or Types.isStlPairType(elem_dqt) or
            Types.isSmartPtrType(elem_qt) or Types.isSmartPtrType(elem_dqt) or
            Types.isCheckedNumericType(elem_qt) or Types.isCheckedNumericType(elem_dqt) or
            AstUtils.isVTableInterfaceRefOrPtr(self, elem_qt))
        {
            return false;
        }
        const clean_qt = Types.stripTypeQualifiers(elem_qt);
        const clean_dqt = Types.stripTypeQualifiers(elem_dqt);
        if (Types.mapPrimitiveType(clean_qt) != null or Types.mapPrimitiveType(clean_dqt) != null) continue;
        if (self.enum_underlying_types.contains(clean_qt) or
            self.enum_underlying_types.contains(clean_dqt) or
            Types.isAnonymousEnumQualType(clean_qt) or
            Types.isAnonymousEnumQualType(clean_dqt))
        {
            continue;
        }
        // Check nested by-value user struct/union: Zig forbids auto-layout
        // `struct`/`union` fields inside `extern struct`/`extern union`.
        const field_rec_opt = self.record_nodes_by_name.get(clean_qt) orelse
            self.record_nodes_by_name.get(clean_dqt);
        if (field_rec_opt) |fnode| {
            const f_tag = ClangAst.getStr(fnode, "tagUsed") orelse "struct";
            const f_is_union = std.mem.eql(u8, f_tag, "union");
            const f_id = ClangAst.getId(fnode);
            const f_is_extern_c = self.extern_c_record_ids.contains(f_id) or
                self.extern_c_record_names.contains(clean_qt) or
                self.extern_c_record_names.contains(clean_dqt);
            if (!f_is_union and !f_is_extern_c) return false;
            if (!isRecordNodeCAbiCompatible(self, fnode, depth + 1)) return false;
            continue;
        }
        // Template specializations or unresolved class types cannot be assumed extern.
        if (std.mem.findScalar(u8, clean_qt, '<') != null or
            std.mem.findScalar(u8, clean_dqt, '<') != null or
            self.template_type_names.contains(clean_qt) or
            self.template_type_names.contains(clean_dqt))
        {
            return false;
        }
    }
    return true;
}

/// Returns true if `clean_name` declares an explicit 0-arg user constructor
/// (`Base::Base()` -> `Base.init()`), so implicit default construction of a
/// derived or enclosing struct invokes `zestDefaultInit` rather than `undefined`.
fn recordHasDefaultCtor(self: *const CppTranslator, clean_name: []const u8) bool {
    var key_buf: [256]u8 = undefined;
    if (std.fmt.bufPrint(&key_buf, "{s}|0", .{clean_name})) |k| {
        if (self.record_ctor_by_arity.contains(k)) return true;
    } else |_| {}
    const bare = Types.bareNameAfterColons(clean_name);
    if (!std.mem.eql(u8, bare, clean_name)) {
        if (std.fmt.bufPrint(&key_buf, "{s}|0", .{bare})) |k| {
            if (self.record_ctor_by_arity.contains(k)) return true;
        } else |_| {}
    }
    return false;
}

/// Recursively checks whether a record type requires `zestDefaultInit(T)` on
/// implicit default construction: either owning by-value `std::vector` /
/// `std::string` / `std::wstring` / `std::map` fields (directly, in nested
/// fields, or in concrete base subobjects) OR inheriting/embedding a type
/// with a user-defined 0-arg default constructor (`Base()`).
pub fn recordTypeHasOwnedFields(self: *const CppTranslator, clean_name: []const u8, depth: usize) bool {
    if (depth > 16) return false;
    if (self.records_with_owned_fields.contains(clean_name)) return true;
    const bare = Types.bareNameAfterColons(clean_name);
    if (self.concrete_bases_by_name.get(clean_name) orelse self.concrete_bases_by_name.get(bare)) |cbases| {
        for (cbases) |cb| {
            if (recordHasDefaultCtor(self, cb.base_clean_name)) return true;
            if (recordTypeHasOwnedFields(self, cb.base_clean_name, depth + 1)) return true;
        }
    }
    const rnode = self.record_nodes_by_name.get(clean_name) orelse
        self.record_nodes_by_name.get(bare) orelse return false;
    for (ClangAst.getInner(rnode)) |child| {
        if (!std.mem.eql(u8, ClangAst.getKind(child), "FieldDecl")) continue;
        const qt = ClangAst.getQualType(child);
        const dqt = ClangAst.getDesugaredQualType(child);
        if (Types.isPointerType(qt) or Types.isReferenceType(qt)) continue;
        const elem_qt = Types.stripFixedArrayDims(qt);
        const elem_dqt = Types.stripFixedArrayDims(dqt);
        if (Types.isStlVectorType(elem_qt) or Types.isStlVectorType(elem_dqt) or
            Types.isAnyStlStringType(elem_qt) or Types.isAnyStlStringType(elem_dqt) or
            Types.isStlMapType(elem_qt) or Types.isStlMapType(elem_dqt))
        {
            return true;
        }
        const fclean = Types.stripTypeQualifiers(elem_qt);
        if (recordHasDefaultCtor(self, fclean)) return true;
        if (recordTypeHasOwnedFields(self, fclean, depth + 1)) return true;
    }
    return false;
}

/// Emits a native Zig `test "Fixture.Name"` block for a `TEST_F` or `TEST_P`
/// shim subclass, wiring `SetUp()`/`TearDown()` (and `GetParam()` values for
/// `TEST_P` from `INSTANTIATE_TEST_SUITE_P`) through `zest_gmock`.
fn emitGtestFixtureOrParamTest(
    self: *CppTranslator,
    node: std.json.Value,
    raw_name: []const u8,
    indent: usize,
) !void {
    const is_param = std.mem.startsWith(u8, raw_name, "__zest_gtest_param_");
    const prefix_len = if (is_param) "__zest_gtest_param_".len else "__zest_gtest_fixture_".len;
    const rest = raw_name[prefix_len..];
    const sep = std.mem.find(u8, rest, "__") orelse return;
    const fixture_name = rest[0..sep];
    const test_name = rest[sep + 2 ..];
    const body_method_name = if (is_param) "__zest_param_body" else "__zest_fixture_body";

    // Locate the out-of-line body method on this shim subclass.
    var body_stmt: ?std.json.Value = null;
    for (ClangAst.getInner(node)) |child| {
        if (std.mem.eql(u8, ClangAst.getKind(child), "CXXMethodDecl") and
            std.mem.eql(u8, ClangAst.getStr(child, "name") orelse "", body_method_name))
        {
            const def = self.out_of_line_defs.get(ClangAst.getId(child)) orelse child;
            body_stmt = AstUtils.findCompoundStmt(def);
            break;
        }
    }
    const bs = body_stmt orelse return;

    self.uses_gmock = true;
    try recordNamespaceWithTests(self);

    // Keep `current_record = null` inside `__body` so references to static
    // fixture constants (`Fixture::kBase`) qualify cleanly as `Fixture.kBase`
    // rather than emitting bare `kBase` outside the struct scope.
    const prev_record = self.current_record;
    self.current_record = null;
    defer self.current_record = prev_record;
    const saved_rec_stack = self.record_stack;
    self.record_stack = .empty;
    defer self.record_stack = saved_rec_stack;

    const prev_can_try = self.current_fn_can_try;
    self.current_fn_can_try = true;
    defer self.current_fn_can_try = prev_can_try;

    try emitNodeComments(self, node, indent, true);
    try self.writeIndent(indent);
    try self.print("test \"{s}.{s}\" {{\n", .{ fixture_name, test_name });

    try self.writeIndent(indent + 1);
    try self.print("const __body = struct {{\n", .{});
    try self.writeIndent(indent + 2);
    try self.print("fn run(self: *{s}) anyerror!void {{\n", .{try Types.escapeZigIdent(self.arena, fixture_name)});
    try Indexing.pushEnclosingFnLocals(self, bs, &.{}, &.{ "self", "__body", "run" });
    defer _ = self.enclosing_fn_locals.pop();
    if (!AstUtils.subtreeUsesThis(bs)) {
        try self.writeIndent(indent + 3);
        try self.write("_ = self;\n");
    }
    try Stmts.emitCompoundContents(self, bs, indent + 3);
    try self.writeIndent(indent + 2);
    try self.write("}\n");
    try self.writeIndent(indent + 1);
    try self.write("}.run;\n");

    if (is_param) {
        if (self.param_test_instantiations.get(fixture_name)) |inst_list| {
            for (inst_list.items) |inst| {
                try self.writeIndent(indent + 1);
                try self.write("inline for (.{ ");
                for (inst.value_nodes, 0..) |vnode, vidx| {
                    if (vidx > 0) try self.write(", ");
                    try Exprs.emitExpr(self, vnode);
                }
                try self.write(" }) |__param| {\n");
                try self.writeIndent(indent + 2);
                try self.print("try zest_gmock.runParamFixture({s}, __param, __body);\n", .{try Types.escapeZigIdent(self.arena, fixture_name)});
                try self.writeIndent(indent + 1);
                try self.write("}\n");
            }
        } else {
            try self.writeIndent(indent + 1);
            try self.print("try zest_gmock.runFixture({s}, __body);\n", .{try Types.escapeZigIdent(self.arena, fixture_name)});
        }
    } else {
        try self.writeIndent(indent + 1);
        try self.print("try zest_gmock.runFixture({s}, __body);\n", .{try Types.escapeZigIdent(self.arena, fixture_name)});
    }

    try self.writeIndent(indent);
    try self.write("}\n\n");
}

fn recordNamespaceWithTests(self: *CppTranslator) !void {
    if (self.ns_stack.items.len == 0) return;
    const root_ns = self.ns_stack.items[0];
    if (self.namespaces_with_tests_seen.contains(root_ns)) return;
    try self.namespaces_with_tests_seen.put(self.arena, root_ns, {});
    try self.namespaces_with_tests_list.append(self.arena, root_ns);
}

/// Emits an idiomatic Zig fat-pointer VTable interface struct for a C++
/// pure-virtual/abstract base class (`ptr`, `vtable: *const VTable`,
/// nested `pub const VTable`, and forwarding wrapper methods).
fn emitVTableInterface(
    self: *CppTranslator,
    node: std.json.Value,
    iface: VTableInterfaceInfo,
    indent: usize,
) !void {
    const ctx_ptr_ty = if (iface.all_const) "*const anyopaque" else "*anyopaque";

    // Use `Self` for top-level interfaces, or `<IfaceName>Self` when nested
    // inside an enclosing struct so we never shadow the outer struct's `Self`.
    const iface_self_alias = if (self.record_stack.items.len > 0)
        try self.arena.print("{s}Self", .{iface.name})
    else
        "Self";

    try emitNodeComments(self, node, indent, true);
    try self.writeIndent(indent);
    try self.print("{s}const {s} = struct {{\n", .{ self.declVisibility(), try Types.escapeZigIdent(self.arena, iface.name) });
    try self.writeIndent(indent + 1);
    try self.print("ptr: {s},\n", .{ctx_ptr_ty});
    try self.writeIndent(indent + 1);
    try self.write("vtable: *const VTable,\n\n");
    try self.writeIndent(indent + 1);
    try self.print("const {s} = @This();\n\n", .{try Types.escapeZigIdent(self.arena, iface_self_alias)});

    // Emit VTable struct with function pointers for every virtual method.
    try self.writeIndent(indent + 1);
    try self.write("pub const VTable = struct {\n");
    for (iface.methods) |m| {
        const ret_ty = try Types.translateType(self, m.ret_qt, false);
        try self.writeIndent(indent + 2);
        try self.print("{s}: *const fn (__ctx: {s}", .{ try Types.escapeZigIdent(self.arena, m.zig_name), ctx_ptr_ty });
        for (m.param_ids, m.param_names, m.param_qts) |pid, pname, pqt| {
            const pty = try Types.translateType(self, pqt, self.indexed_ptr_ids.contains(pid));
            try self.print(", {s}: {s}", .{ try Types.escapeZigIdent(self.arena, pname), pty });
        }
        try self.print(") {s},\n", .{ret_ty});
    }
    try self.writeIndent(indent + 1);
    try self.write("};\n\n");

    // Emit type-safe forwarding methods on the interface value using `iface_self_alias`
    // (`@This()`) so a file-scope `using Iface = ns::Iface;` alias never
    // causes Zig `error: ambiguous reference` inside the interface struct.
    var iface_decls: std.StringHashMapUnmanaged(void) = .empty;
    try iface_decls.put(self.arena, "VTable", {});
    try iface_decls.put(self.arena, iface_self_alias, {});
    for (iface.methods) |im| {
        try iface_decls.put(self.arena, im.zig_name, {});
    }
    for (iface.methods) |m| {
        const ret_ty = try Types.translateType(self, m.ret_qt, false);
        try emitNodeComments(self, m.decl_node, indent + 1, true);
        try self.writeIndent(indent + 1);
        try self.print("pub fn {s}(self: {s}", .{ try Types.escapeZigIdent(self.arena, m.zig_name), try Types.escapeZigIdent(self.arena, iface_self_alias) });
        var used_p: std.StringHashMapUnmanaged(void) = .empty;
        var safe_pnames: std.ArrayList([]const u8) = .empty;
        for (m.param_ids, m.param_names, m.param_qts) |pid, pname, pqt| {
            const pty = try Types.translateType(self, pqt, self.indexed_ptr_ids.contains(pid));
            const safe_pn = try Indexing.pickSafeWrapperParamName(self, pname, &iface_decls, &used_p);
            try used_p.put(self.arena, safe_pn, {});
            try safe_pnames.append(self.arena, safe_pn);
            try self.print(", {s}: {s}", .{ try Types.escapeZigIdent(self.arena, safe_pn), pty });
        }
        try self.print(") {s} {{\n", .{ret_ty});

        try self.writeIndent(indent + 2);
        if (!std.mem.eql(u8, ret_ty, "void")) {
            try self.write("return ");
        }
        try self.print("self.vtable.{s}(self.ptr", .{try Types.escapeZigIdent(self.arena, m.zig_name)});
        for (safe_pnames.items) |pname| {
            try self.print(", {s}", .{try Types.escapeZigIdent(self.arena, pname)});
        }
        try self.write(");\n");
        try self.writeIndent(indent + 1);
        try self.write("}\n\n");
    }

    try self.writeIndent(indent);
    try self.write("};\n\n");
}

/// Emits `pub fn as<Base>(self: *Self) Base` on a concrete derived struct,
/// constructing a comptime VTable whose thunks cast `__ctx` back to `*Self`.
fn emitDerivedInterfaceAdapter(
    self: *CppTranslator,
    base_name: []const u8,
    indent: usize,
) !void {
    const iface = self.vtable_interfaces.get(base_name) orelse return;
    const as_name = try Types.makeAsInterfaceMethodName(self.arena, iface.name);
    const qual_iface = try formatQualifiedInterfaceName(self, iface);
    const self_alias = try Types.escapeZigIdent(self.arena, self.currentSelfAlias());
    const self_ptr = try self.arena.print("{s}{s}", .{ if (iface.all_const) "*const " else "*", self_alias });
    const ctx_ptr = if (iface.all_const) "*const anyopaque" else "*anyopaque";

    try self.writeIndent(indent);
    try self.print("pub fn {s}(self: {s}) {s} {{\n", .{
        try Types.escapeZigIdent(self.arena, as_name),
        self_ptr,
        qual_iface,
    });
    try self.writeIndent(indent + 1);
    try self.write("const Gen = struct {\n");

    var gen_forbidden: std.StringHashMapUnmanaged(void) = .empty;
    try gen_forbidden.put(self.arena, "Gen", {});
    try gen_forbidden.put(self.arena, "obj", {});
    try gen_forbidden.put(self.arena, "__ctx", {});
    for (iface.methods) |im| {
        try gen_forbidden.put(self.arena, im.zig_name, {});
    }

    for (iface.methods) |m| {
        const ret_ty = try Types.translateType(self, m.ret_qt, false);
        try self.writeIndent(indent + 2);
        try self.print("fn {s}(__ctx: {s}", .{ try Types.escapeZigIdent(self.arena, m.zig_name), ctx_ptr });
        var used_p: std.StringHashMapUnmanaged(void) = .empty;
        var safe_pnames: std.ArrayList([]const u8) = .empty;
        for (m.param_ids, m.param_names, m.param_qts) |pid, pname, pqt| {
            const pty = try Types.translateType(self, pqt, self.indexed_ptr_ids.contains(pid));
            const safe_pn = try Indexing.pickSafeWrapperParamName(self, pname, &gen_forbidden, &used_p);
            try used_p.put(self.arena, safe_pn, {});
            try safe_pnames.append(self.arena, safe_pn);
            try self.print(", {s}: {s}", .{ try Types.escapeZigIdent(self.arena, safe_pn), pty });
        }
        try self.print(") {s} {{\n", .{ret_ty});
        try self.writeIndent(indent + 3);
        const obj_ptr = try self.arena.print("{s}{s}", .{ if (m.is_const) "*const " else "*", self_alias });
        try self.print("const obj: {s} = @ptrCast(@alignCast(__ctx));\n", .{obj_ptr});
        try self.writeIndent(indent + 3);
        if (!std.mem.eql(u8, ret_ty, "void")) {
            try self.write("return ");
        }
        try self.print("obj.{s}(", .{try Types.escapeZigIdent(self.arena, m.zig_name)});
        for (safe_pnames.items, 0..) |pname, idx| {
            if (idx > 0) try self.write(", ");
            try self.write(try Types.escapeZigIdent(self.arena, pname));
        }
        try self.write(");\n");
        try self.writeIndent(indent + 2);
        try self.write("}\n");
    }

    try self.writeIndent(indent + 1);
    try self.write("};\n");
    try self.writeIndent(indent + 1);
    try self.write("return .{\n");
    try self.writeIndent(indent + 2);
    try self.write(".ptr = self,\n");
    try self.writeIndent(indent + 2);
    try self.write(".vtable = &.{\n");
    for (iface.methods) |m| {
        try self.writeIndent(indent + 3);
        try self.print(".{s} = &Gen.{s},\n", .{ try Types.escapeZigIdent(self.arena, m.zig_name), try Types.escapeZigIdent(self.arena, m.zig_name) });
    }
    try self.writeIndent(indent + 2);
    try self.write("},\n");
    try self.writeIndent(indent + 1);
    try self.write("};\n");
    try self.writeIndent(indent);
    try self.write("}\n\n");
}

fn emitRecordMembers(
    self: *CppTranslator,
    node: std.json.Value,
    indent: usize,
    record_name: []const u8,
) !void {
    const inner = ClangAst.getInner(node);
    const rec_id = ClangAst.getId(node);

    // Push this struct's container declarations and unique `@This()` alias
    // onto the active stacks so nested structs pick non-colliding aliases
    // (`<Name>Self`) and synthetic parameters never shadow enclosing decls.
    var rec_decls: std.StringHashMapUnmanaged(void) = .empty;
    try Indexing.collectRecordContainerDeclNames(self, node, &rec_decls);
    var own_fields: std.StringHashMapUnmanaged(void) = .empty;
    try Indexing.collectRecordFieldNames(self, node, &own_fields);
    const self_alias_raw = self.record_self_alias_by_id.get(rec_id) orelse
        try Indexing.chooseRecordSelfAlias(self, record_name, &rec_decls, &own_fields);
    try rec_decls.put(self.arena, self_alias_raw, {});
    try self.enclosing_container_decls.append(self.arena, rec_decls);
    defer _ = self.enclosing_container_decls.pop();
    try self.record_self_aliases.append(self.arena, self_alias_raw);
    defer _ = self.record_self_aliases.pop();
    const self_alias = try Types.escapeZigIdent(self.arena, self_alias_raw);

    // Check if this record inherits from `testing::Test` / `testing::TestWithParam<T>`
    // so `TEST_P` fixtures get `__zest_param_: T` and `pub fn GetParam(...) T`,
    // and fixtures owning `std::vector`/`std::string` fields get an auto `deinit()`.
    var test_param_zig_ty: ?[]const u8 = null;
    var is_gtest_fixture = false;
    for (ClangAst.getBases(node)) |base| {
        const bqt = ClangAst.getQualType(base);
        const clean_bqt = Types.stripTypeQualifiers(bqt);
        if (std.mem.eql(u8, clean_bqt, "testing::Test") or
            std.mem.eql(u8, clean_bqt, "::testing::Test") or
            std.mem.eql(u8, clean_bqt, "Test"))
        {
            is_gtest_fixture = true;
        }
        if (Types.extractTemplateArg1(clean_bqt, &.{
            "testing::TestWithParam<",
            "::testing::TestWithParam<",
            "TestWithParam<",
        })) |pt_raw| {
            is_gtest_fixture = true;
            test_param_zig_ty = try Types.translateType(self, pt_raw, false);
            break;
        }
    }

    // Emit fields first (Zig requires fields before decls, or cleanly grouped).
    // Concrete base-class subobjects are embedded before own fields so layout
    // mirrors C++ single/multiple inheritance and `DerivedToBase` projects `.base`.
    var has_fields = false;
    var total_struct_fields: usize = 0;
    var owned_vec_fields: std.ArrayList([]const u8) = .empty;
    if (test_param_zig_ty) |pty| {
        has_fields = true;
        total_struct_fields += 1;
        try self.writeIndent(indent);
        try self.print("__zest_param_: {s} = undefined,\n", .{pty});
    }
    if (self.concrete_bases_by_id.get(rec_id)) |cbases| {
        for (cbases) |cb| {
            has_fields = true;
            total_struct_fields += 1;
            try self.writeIndent(indent);
            try self.print("{s}: {s},\n", .{
                try Types.escapeZigIdent(self.arena, cb.field_name),
                cb.base_zig_ty,
            });
        }
    }
    // Pre-assign unique Zig names (`AnonymousStruct_0`, `AnonymousStruct_1`, ...)
    // to any unnamed nested `CXXRecordDecl`s (anonymous unions/structs) inside this
    // record so both unnamed `FieldDecl`s (`union { ... };` -> `anon_0: AnonymousStruct_0`)
    // and inline anonymous struct fields (`struct { ... } archive;` -> `archive: AnonymousStruct_1`)
    // bind to their exact local Zig type without colliding or synthesizing external stubs.
    var anon_nested_by_idx: std.ArrayList(struct { id: []const u8, zig_name: []const u8, tag: []const u8, decl_idx: usize }) = .empty;
    for (inner, 0..) |ch, ch_idx| {
        if (ClangAst.getBool(ch, "isImplicit")) continue;
        if (!std.mem.eql(u8, ClangAst.getKind(ch), "CXXRecordDecl")) continue;
        const ch_name = ClangAst.getStr(ch, "name") orelse "";
        if (ch_name.len == 0 and ClangAst.getBool(ch, "completeDefinition")) {
            const ch_id = ClangAst.getId(ch);
            const aname = if (self.decl_zig_names.get(ch_id)) |existing|
                existing
            else blk_an: {
                const seq = self.next_anon_record_id;
                self.next_anon_record_id += 1;
                const nm = try self.arena.print("AnonymousStruct_{d}", .{seq});
                if (ch_id.len > 0) try self.decl_zig_names.put(self.arena, ch_id, nm);
                break :blk_an nm;
            };
            const tag = ClangAst.getStr(ch, "tagUsed") orelse "struct";
            try anon_nested_by_idx.append(self.arena, .{ .id = ch_id, .zig_name = aname, .tag = tag, .decl_idx = ch_idx });
        }
    }
    var anon_field_counter: usize = 0;
    for (inner, 0..) |child, ch_idx| {
        if (std.mem.eql(u8, ClangAst.getKind(child), "FieldDecl")) {
            const raw_fname = ClangAst.getStr(child, "name") orelse "";
            const fid = ClangAst.getId(child);
            const qt = ClangAst.getQualType(child);
            const dqt = ClangAst.getDesugaredQualType(child);
            if (fid.len > 0 and (Types.isReferenceType(qt) or Types.isReferenceType(dqt)) and
                !AstUtils.isVTableInterfaceRefOrPtr(self, qt) and !AstUtils.isVTableInterfaceRefOrPtr(self, dqt))
            {
                try self.ref_field_ids.put(self.arena, fid, {});
            }
            const eff_qt = if (Types.shouldPreferDesugaredType(qt, dqt)) dqt else qt;
            const clean_fqt = Types.stripTypeQualifiers(eff_qt);

            // Match anonymous nested record type (`union (unnamed at ...)`,
            // `struct (unnamed at ...)`, or `ObjInfo::(unnamed union at ...)`)
            // against the immediately preceding anonymous nested `CXXRecordDecl` child.
            var matched_anon_ty: ?[]const u8 = null;
            if (Types.isAnonymousRecordQualType(clean_fqt) or Types.isAnonymousRecordQualType(Types.stripTypeQualifiers(dqt)) or
                std.mem.find(u8, clean_fqt, "(unnamed ") != null or
                std.mem.find(u8, clean_fqt, "(anonymous ") != null)
            {
                var best_idx: ?usize = null;
                for (anon_nested_by_idx.items, 0..) |an, ai| {
                    if (an.decl_idx < ch_idx) best_idx = ai;
                }
                if (best_idx) |bi| {
                    matched_anon_ty = anon_nested_by_idx.items[bi].zig_name;
                    try self.user_anon_record_qts.put(self.arena, clean_fqt, {});
                    if (dqt.len > 0) try self.user_anon_record_qts.put(self.arena, Types.stripTypeQualifiers(dqt), {});
                    // Zig `extern union` requires any nested struct field to also
                    // have `extern struct` layout (not automatic-layout `struct`).
                    if (std.mem.eql(u8, ClangAst.getStr(node, "tagUsed") orelse "", "union")) {
                        const nested_id = anon_nested_by_idx.items[bi].id;
                        if (nested_id.len > 0) {
                            try self.extern_c_record_ids.put(self.arena, nested_id, {});
                        }
                    }
                }
            }

            if (raw_fname.len == 0) {
                const anon_ty = matched_anon_ty orelse continue;
                const af_name = try self.arena.print("anon_{d}", .{anon_field_counter});
                anon_field_counter += 1;
                if (fid.len > 0) {
                    try self.anon_field_names_by_id.put(self.arena, fid, af_name);
                }
                has_fields = true;
                total_struct_fields += 1;
                try self.writeIndent(indent);
                try self.print("{s}: {s},\n", .{ af_name, anon_ty });
                continue;
            }

            has_fields = true;
            total_struct_fields += 1;
            const fname = raw_fname;
            // Preserve fixed-array dimensions (`[3]AnonymousStruct_K`, `[2][3]AnonymousStruct_K`)
            // and pointer wrappers (`?*AnonymousStruct_K`, `?*const AnonymousStruct_K`) on
            // named fields whose inner element type is an anonymous nested record!
            // Note: inspect raw `eff_qt`/`dqt` (NOT `clean_fqt`, which strips `*`).
            const zig_ty = if (matched_anon_ty) |anon_nm| blk_at: {
                if (Types.isFixedArrayType(eff_qt) or Types.isFixedArrayType(dqt)) {
                    const arr_src = if (Types.isFixedArrayType(eff_qt)) eff_qt else dqt;
                    const after_paren = if (std.mem.findScalarLast(u8, arr_src, ')')) |rp|
                        arr_src[rp + 1 ..]
                    else
                        arr_src;
                    if (std.mem.findScalar(u8, after_paren, '[')) |lb| {
                        const dims = std.mem.trim(u8, after_paren[lb..], " \t");
                        break :blk_at try self.arena.print("{s}{s}", .{ dims, anon_nm });
                    }
                } else if (Types.isPointerType(eff_qt) or Types.isPointerType(dqt)) {
                    const is_c = Types.isConstPointee(eff_qt) or Types.isConstPointee(dqt);
                    const is_idx = fid.len > 0 and self.indexed_ptr_ids.contains(fid);
                    const is_nul = fid.len > 0 and self.nullable_ptr_ids.contains(fid);
                    if (is_idx) {
                        break :blk_at try self.arena.print("{s}[*]{s}{s}", .{
                            if (is_nul) "?" else "",
                            if (is_c) "const " else "",
                            anon_nm,
                        });
                    }
                    break :blk_at try self.arena.print("?*{s}{s}", .{
                        if (is_c) "const " else "",
                        anon_nm,
                    });
                }
                break :blk_at anon_nm;
            } else try Types.translateVarType(self, eff_qt, fid);
            const is_owned_vec = (Types.isStlVectorType(qt) or Types.isStlVectorType(dqt) or Types.isAnyStlStringType(qt) or Types.isAnyStlStringType(dqt) or Types.isStlMapType(qt) or Types.isStlMapType(dqt)) and
                !Types.isPointerType(qt) and !Types.isReferenceType(qt);
            if (is_owned_vec) {
                try owned_vec_fields.append(self.arena, fname);
            }
            try emitNodeComments(self, child, indent, true);
            try self.writeIndent(indent);
            if (is_owned_vec) {
                try self.print("{s}: {s} = .empty,\n", .{ try Types.escapeZigIdent(self.arena, fname), zig_ty });
            } else {
                try self.print("{s}: {s},\n", .{ try Types.escapeZigIdent(self.arena, fname), zig_ty });
            }
        }
    }
    if (has_fields) try self.write("\n");

    try self.writeIndent(indent);
    try self.print("const {s} = @This();\n\n", .{self_alias});

    if (test_param_zig_ty) |pty| {
        try self.writeIndent(indent);
        try self.print("pub fn GetParam(self: *const {s}) {s} {{\n", .{ self_alias, pty });
        try self.writeIndent(indent + 1);
        try self.write("return self.__zest_param_;\n");
        try self.writeIndent(indent);
        try self.write("}\n\n");
    }

    // Synthesize `deinit` for GTest fixtures owning `std::vector`/`std::string`/`std::map`
    // fields when no user-declared destructor is present, so `zest_gmock.runFixture`
    // / `runParamFixture` frees every iteration cleanly without leaking.
    if (is_gtest_fixture and owned_vec_fields.items.len > 0) {
        var has_user_dtor = false;
        for (inner) |child| {
            if (!ClangAst.getBool(child, "isImplicit") and
                std.mem.eql(u8, ClangAst.getKind(child), "CXXDestructorDecl") and
                !ClangAst.getBool(child, "explicitlyDeleted"))
            {
                has_user_dtor = true;
                break;
            }
        }
        if (!has_user_dtor) {
            self.uses_std = true;
            try self.writeIndent(indent);
            try self.print("pub fn deinit(self: *{s}) void {{\n", .{self_alias});
            for (owned_vec_fields.items) |vfname| {
                var field_is_map = false;
                for (inner) |ch| {
                    if (std.mem.eql(u8, ClangAst.getKind(ch), "FieldDecl") and
                        std.mem.eql(u8, ClangAst.getStr(ch, "name") orelse "", vfname))
                    {
                        if (Types.isStlMapType(ClangAst.getQualType(ch)) or Types.isStlMapType(ClangAst.getDesugaredQualType(ch))) {
                            field_is_map = true;
                        }
                        break;
                    }
                }
                try self.writeIndent(indent + 1);
                if (field_is_map) {
                    self.uses_map_helpers = true;
                    try self.print("zest_map.deinit(&self.{s});\n", .{try Types.escapeZigIdent(self.arena, vfname)});
                } else {
                    try self.print("self.{s}.deinit({s}.heap.c_allocator);\n", .{
                        try Types.escapeZigIdent(self.arena, vfname),
                        self.std_alias,
                    });
                }
            }
            try self.writeIndent(indent);
            try self.write("}\n\n");
        }
    }

    // Emit static member constants (`static constexpr int32_t kPermutationLength = 256;`),
    // member type aliases (`using SizeType = CFX_SizeF;`), constructors, destructor,
    // and methods (attaching out-of-line bodies!).
    for (inner) |child| {
        if (ClangAst.getBool(child, "isImplicit")) continue;
        const ck = ClangAst.getKind(child);
        if (std.mem.eql(u8, ck, "VarDecl")) {
            try emitStaticMemberConst(self, child, indent);
        } else if (std.mem.eql(u8, ck, "CXXConstructorDecl")) {
            if (ClangAst.getBool(child, "explicitlyDeleted")) continue;
            const def = self.out_of_line_defs.get(ClangAst.getId(child)) orelse child;
            if (ClangAst.getBool(def, "explicitlyDeleted")) continue;
            try emitConstructor(self, child, def, indent, rec_id, total_struct_fields);
        } else if (std.mem.eql(u8, ck, "CXXDestructorDecl")) {
            if (ClangAst.getBool(child, "explicitlyDeleted")) continue;
            const def = self.out_of_line_defs.get(ClangAst.getId(child)) orelse child;
            try emitDestructor(self, child, def, indent);
        } else if (std.mem.eql(u8, ck, "CXXMethodDecl") or std.mem.eql(u8, ck, "CXXConversionDecl")) {
            if (ClangAst.getBool(child, "explicitlyDeleted")) continue;
            const def = self.out_of_line_defs.get(ClangAst.getId(child)) orelse child;
            if (ClangAst.getBool(def, "explicitlyDeleted")) continue;
            try emitMethod(self, child, def, indent, record_name);
        } else if (std.mem.eql(u8, ck, "FunctionTemplateDecl")) {
            if (self.anon_record_has_call_op.contains(rec_id)) {
                try emitMemberFunctionTemplate(self, child, indent, record_name);
            } else if (!std.mem.startsWith(u8, record_name, "CheckedNumeric") and
                !std.mem.startsWith(u8, record_name, "StrictNumeric") and
                !std.mem.startsWith(u8, record_name, "UnownedPtr") and
                !std.mem.startsWith(u8, record_name, "RetainPtr") and
                !std.mem.startsWith(u8, record_name, "MaybeOwned"))
            {
                // Emit materialized specializations of member function templates
                // (e.g. `TFile::DeSerialize<uint32_t>` -> `DeSerialize_u32`,
                // `ParamUtils::FindParam<StringParam>` -> `FindParam_StringParam`),
                // skipping inline mock definitions of natively lifted vocabulary types
                // whose helper (`CheckedNumeric(T)`) already implements these operators.
                for (ClangAst.getInner(child)) |ft_ch| {
                    const ftk = ClangAst.getKind(ft_ch);
                    if ((std.mem.eql(u8, ftk, "CXXMethodDecl") or std.mem.eql(u8, ftk, "CXXConversionDecl")) and
                        AstUtils.hasTemplateArgs(ft_ch) and
                        !ClangAst.getBool(ft_ch, "explicitlyDeleted"))
                    {
                        const def = self.out_of_line_defs.get(ClangAst.getId(ft_ch)) orelse ft_ch;
                        if (!ClangAst.getBool(def, "explicitlyDeleted")) {
                            try emitMethod(self, ft_ch, def, indent, record_name);
                        }
                    }
                }
            }
        } else if (std.mem.eql(u8, ck, "TypeAliasDecl") or std.mem.eql(u8, ck, "TypedefDecl")) {
            try emitTypeAlias(self, child, indent);
        } else if (std.mem.eql(u8, ck, "EnumDecl") or std.mem.eql(u8, ck, "CXXRecordDecl")) {
            try emitDecl(self, child, indent, record_name);
        }
    }

    // Emit thin forwarding methods for non-overridden public methods inherited
    // from visible concrete base classes so callers can invoke `d.baseMethod()`
    // directly on the Zig derived struct in addition to `d.base.baseMethod()`.
    if (self.concrete_bases_by_id.get(rec_id)) |cbases| {
        try emitInheritedForwardingMethods(self, node, cbases, indent);
    }

    // Emit `as<Base>()` adapters only for VTable interfaces whose methods are
    // concretely implemented on this class (directly or via visible concrete
    // bases). Intermediate abstract classes (e.g. `IFX_ArchiveStream` inheriting
    // pure-virtual `WriteBlock`) skip the adapter so Zig never emits broken
    // trampolines calling non-existent `obj.WriteBlock(...)`.
    if (self.derived_from_interfaces.get(rec_id)) |base_names| {
        for (base_names) |base_name| {
            if (self.vtable_interfaces.get(base_name)) |iface| {
                if (try Indexing.recordImplementsAllVTableMethods(self, node, rec_id, iface.methods)) {
                    try emitDerivedInterfaceAdapter(self, base_name, indent);
                }
            }
        }
    }
}

/// Emits thin Zig forwarding methods on a derived struct for non-overridden
/// public non-static methods declared on any visible concrete base class
/// (transitively through ancestor bases up to depth 8).
fn emitInheritedForwardingMethods(
    self: *CppTranslator,
    derived_node: std.json.Value,
    direct_bases: []const ConcreteBaseInfo,
    indent: usize,
) !void {
    var defined: std.StringHashMapUnmanaged(void) = .empty;
    try defined.put(self.arena, self.currentSelfAlias(), {});
    try defined.put(self.arena, "Self", {});
    try defined.put(self.arena, "deinit", {});
    for (direct_bases) |cb| {
        try defined.put(self.arena, cb.field_name, {});
    }
    for (ClangAst.getInner(derived_node)) |ch| {
        if (ClangAst.getBool(ch, "isImplicit")) continue;
        const ck = ClangAst.getKind(ch);
        if (std.mem.eql(u8, ck, "CXXConstructorDecl")) {
            const zn = self.decl_zig_names.get(ClangAst.getId(ch)) orelse "init";
            try defined.put(self.arena, zn, {});
        } else if (std.mem.eql(u8, ck, "CXXMethodDecl") or std.mem.eql(u8, ck, "CXXConversionDecl")) {
            const zn = self.decl_zig_names.get(ClangAst.getId(ch)) orelse
                ClangAst.getStr(ch, "name") orelse continue;
            try defined.put(self.arena, zn, {});
        } else if (ClangAst.getStr(ch, "name")) |nm| {
            if (nm.len > 0) try defined.put(self.arena, nm, {});
        }
    }

    var prefix_fields: std.ArrayList([]const u8) = .empty;
    for (direct_bases) |cb| {
        try prefix_fields.append(self.arena, cb.field_name);
        defer _ = prefix_fields.pop();
        try emitForwardingForBase(self, cb.base_clean_name, cb.base_bare_name, &prefix_fields, &defined, indent, 0);
    }
}

fn emitForwardingForBase(
    self: *CppTranslator,
    base_clean: []const u8,
    base_bare: []const u8,
    prefix_fields: *std.ArrayList([]const u8),
    defined: *std.StringHashMapUnmanaged(void),
    indent: usize,
    depth: usize,
) anyerror!void {
    if (depth >= 8) return;
    const base_node = self.record_nodes_by_name.get(base_clean) orelse
        self.record_nodes_by_name.get(base_bare) orelse return;
    const base_zig_ty = try Types.translateType(self, base_clean, false);

    // Collect nested type names declared inside `base_node` (`using Val = int;`,
    // nested `enum`/`struct`) so forwarding methods qualify them as `Base.Val`
    // (Clang omits `desugaredQualType` on `CXXMethodDecl` for member type aliases).
    var base_member_types: std.StringHashMapUnmanaged(void) = .empty;
    for (ClangAst.getInner(base_node)) |ch| {
        if (ClangAst.getBool(ch, "isImplicit")) continue;
        const ck = ClangAst.getKind(ch);
        if (std.mem.eql(u8, ck, "TypeAliasDecl") or
            std.mem.eql(u8, ck, "TypedefDecl") or
            std.mem.eql(u8, ck, "EnumDecl") or
            std.mem.eql(u8, ck, "CXXRecordDecl"))
        {
            if (ClangAst.getStr(ch, "name")) |tnm| {
                if (tnm.len > 0) try base_member_types.put(self.arena, tnm, {});
            }
        }
    }

    for (ClangAst.getInner(base_node)) |ch| {
        if (ClangAst.getBool(ch, "isImplicit")) continue;
        if (ClangAst.getBool(ch, "explicitlyDeleted")) continue;
        const ck = ClangAst.getKind(ch);
        if (!std.mem.eql(u8, ck, "CXXMethodDecl")) continue;
        const access = ClangAst.getStr(ch, "access") orelse "public";
        if (!std.mem.eql(u8, access, "public")) continue;
        if (std.mem.eql(u8, ClangAst.getStr(ch, "storageClass") orelse "", "static")) continue;
        if (ClangAst.getBool(ch, "pure")) continue;
        if (ClangAst.getBool(ch, "variadic")) continue;

        const raw_mname = ClangAst.getStr(ch, "name") orelse continue;
        if (std.mem.eql(u8, raw_mname, "operator=")) continue;
        const decl_id = ClangAst.getId(ch);
        const def = self.out_of_line_defs.get(decl_id) orelse ch;
        if (ClangAst.getBool(def, "explicitlyDeleted")) continue;
        const zig_name = self.decl_zig_names.get(decl_id) orelse
            (try Types.mapCppOperatorNameEx(self.arena, raw_mname, true, AstUtils.countParmVarDecls(def))) orelse
            raw_mname;
        if (defined.contains(zig_name)) continue;
        try defined.put(self.arena, zig_name, {});

        const qt = ClangAst.getQualType(def);
        const is_const = std.mem.endsWith(u8, std.mem.trimEnd(u8, qt, " "), "const");
        const ret_qt = Types.extractReturnType(qt);
        const ret_dqt = Types.extractReturnType(ClangAst.getDesugaredQualType(def));
        // Prefer desugared return/param types in forwarding methods because
        // base-scoped aliases (`using Val = int;`) are not in scope on `Derived`.
        const eff_ret_qt = if (ret_dqt.len > 0) ret_dqt else ret_qt;
        const raw_ret_ty = try Types.qualifyBaseMemberZigType(self.arena, try Types.translateType(self, eff_ret_qt, false), base_zig_ty, &base_member_types);
        const returns_err = (self.fn_returns_error.contains(decl_id) or self.fn_returns_error.contains(ClangAst.getId(def))) and
            std.mem.eql(u8, raw_ret_ty, "void");
        const ret_ty = if (returns_err) "!void" else raw_ret_ty;

        const self_alias = try Types.escapeZigIdent(self.arena, self.currentSelfAlias());
        try self.writeIndent(indent);
        try self.print("pub fn {s}(self: {s}{s}", .{
            try Types.escapeZigIdent(self.arena, zig_name),
            if (is_const) "*const " else "*",
            self_alias,
        });
        var pnames: std.ArrayList([]const u8) = .empty;
        var used_fwd_params: std.StringHashMapUnmanaged(void) = .empty;
        var pcount: usize = 0;
        for (ClangAst.getInner(def)) |p| {
            if (!std.mem.eql(u8, ClangAst.getKind(p), "ParmVarDecl")) continue;
            const pid = ClangAst.getId(p);
            const raw_pn = ClangAst.getStr(p, "name");
            const base_pn = if (raw_pn != null and raw_pn.?.len > 0)
                raw_pn.?
            else
                try self.arena.print("arg{d}", .{pcount});
            const pname = try Indexing.pickSafeWrapperParamName(self, base_pn, defined, &used_fwd_params);
            try used_fwd_params.put(self.arena, pname, {});
            const pqt = ClangAst.getQualType(p);
            const pdqt = ClangAst.getDesugaredQualType(p);
            const eff_pqt = if (pdqt.len > 0) pdqt else pqt;
            const pty = try Types.qualifyBaseMemberZigType(self.arena, try Types.translateVarType(self, eff_pqt, pid), base_zig_ty, &base_member_types);
            try self.print(", {s}: {s}", .{ try Types.escapeZigIdent(self.arena, pname), pty });
            try pnames.append(self.arena, pname);
            pcount += 1;
        }
        try self.print(") {s} {{\n", .{ret_ty});
        try self.writeIndent(indent + 1);
        if (!std.mem.eql(u8, ret_ty, "void")) {
            try self.write("return ");
        }
        try self.write("self");
        for (prefix_fields.items) |pf| {
            try self.print(".{s}", .{try Types.escapeZigIdent(self.arena, pf)});
        }
        try self.print(".{s}(", .{try Types.escapeZigIdent(self.arena, zig_name)});
        for (pnames.items, 0..) |pn, idx| {
            if (idx > 0) try self.write(", ");
            try self.write(try Types.escapeZigIdent(self.arena, pn));
        }
        try self.write(");\n");
        try self.writeIndent(indent);
        try self.write("}\n\n");
    }

    // Recurse into grandparent concrete bases so multi-level hierarchies forward cleanly.
    const base_id = ClangAst.getId(base_node);
    if (self.concrete_bases_by_id.get(base_id)) |grand_bases| {
        for (grand_bases) |gb| {
            try prefix_fields.append(self.arena, gb.field_name);
            defer _ = prefix_fields.pop();
            try emitForwardingForBase(self, gb.base_clean_name, gb.base_bare_name, prefix_fields, defined, indent, depth + 1);
        }
    }
}

/// Emits a C++ `static constexpr` / `static` member variable inside its
/// owning Zig struct container (`pub const kPermutationLength: i32 = 256;`).
fn emitStaticMemberConst(self: *CppTranslator, node: std.json.Value, indent: usize) !void {
    const decl_id = ClangAst.getId(node);
    // Merge out-of-line C++ static member definition (`const int Foo::kTable[4] = { ... };`)
    // directly into the owning Zig struct so we emit the concrete array length & initializer
    // once inside the struct instead of colliding at namespace/root scope.
    const def = if (decl_id.len > 0) (self.out_of_line_static_member_defs.get(decl_id) orelse node) else node;
    const name = ClangAst.getStr(node, "name") orelse return;
    const qt = ClangAst.getQualType(def);
    const dqt = ClangAst.getDesugaredQualType(def);
    const is_const = std.mem.startsWith(u8, qt, "const ") or ClangAst.getBool(def, "constexpr") or ClangAst.getBool(node, "constexpr");
    const eff_qt = if (Types.isStdArrayType(dqt) or Types.isSpanType(dqt) or Types.isCheckedNumericType(dqt)) dqt else qt;
    const zig_ty = try Types.translateType(self, eff_qt, false);
    const kw = if (is_const) "const" else "var";

    try emitNodeComments(self, node, indent, true);
    try self.writeIndent(indent);
    try self.print("pub {s} {s}: {s} = ", .{ kw, try Types.escapeZigIdent(self.arena, name), zig_ty });
    const inner = ClangAst.getInner(def);
    if (inner.len > 0) {
        if (!is_const and exprHasNonComptimeCall(self, inner[0])) {
            // Static class member with dynamic C++ runtime initializer (e.g. GTest
            // `test_info_ = MakeAndRegisterTestInfo(...)`): Zig evaluates struct
            // `var` initializers at comptime, so emit `null`/`undefined`.
            try self.write(if (std.mem.startsWith(u8, zig_ty, "?")) "null" else "undefined");
        } else if (!(try Stmts.tryEmitFixedArrayStringInit(self, eff_qt, inner[0]))) {
            try Exprs.emitExpr(self, inner[0]);
        }
    } else if (ClangAst.getStr(node, "TemplateInstantiationPattern")) |pat_id| {
        if (self.decl_nodes_by_id.get(pat_id)) |pat_node| {
            const pat_in = ClangAst.getInner(pat_node);
            if (pat_in.len > 0) {
                try Exprs.emitExpr(self, pat_in[0]);
            } else {
                try self.write("undefined");
            }
        } else {
            try self.write("undefined");
        }
    } else {
        try self.write("undefined");
    }
    try self.write(";\n\n");
}

/// Emits a C++ `CXXConstructorDecl` as `pub fn init(...) Self`, lowering both
/// member field initializers (`anyInit`) and concrete base-class subobject
/// initializers (`baseInit` -> `.base = Base.init(...)` / `self.base = ...`).
fn emitConstructor(
    self: *CppTranslator,
    decl_node: std.json.Value,
    def_node: std.json.Value,
    indent: usize,
    owner_rec_id: []const u8,
    total_struct_fields: usize,
) !void {
    const prev_file = self.current_source_file;
    if (self.decl_source_files.get(ClangAst.getId(def_node))) |df| {
        self.current_source_file = df;
    }
    defer self.current_source_file = prev_file;
    const prev_in_ctor = self.in_constructor;
    self.in_constructor = true;
    defer self.in_constructor = prev_in_ctor;
    const prev_const_method = self.in_const_method;
    self.in_const_method = false;
    defer self.in_const_method = prev_const_method;

    const zig_name = self.decl_zig_names.get(ClangAst.getId(decl_node)) orelse "init";
    const body_stmt = AstUtils.findCompoundStmt(def_node);
    const body_stmts = if (body_stmt) |bs| ClangAst.getInner(bs) else &.{};

    const CtorInitItem = struct {
        field_name: []const u8,
        expr: std.json.Value,
        is_ref: bool = false,
    };
    const concrete_bases = self.concrete_bases_by_id.get(owner_rec_id) orelse &.{};

    // Collect CXXCtorInitializers for own fields (`anyInit`), concrete
    // base-class subobjects (`baseInit` -> `.base = ...`), or C++11 delegating
    // constructor calls (`isDelegating` -> `Self.init_N(...)`), skipping VTable/GTest bases.
    var inits: std.ArrayList(CtorInitItem) = .empty;
    var delegating_expr: ?std.json.Value = null;
    for (ClangAst.getInner(def_node)) |c| {
        if (!std.mem.eql(u8, ClangAst.getKind(c), "CXXCtorInitializer")) continue;
        const ci_inner = ClangAst.getInner(c);
        if (ci_inner.len == 0) continue;
        if (ClangAst.getBool(c, "isDelegating")) {
            delegating_expr = ci_inner[0];
            continue;
        }
        if (ClangAst.getAnyInitName(c)) |fname| {
            const init_fid = ClangAst.getAnyInitId(c) orelse "";
            const is_ref_field = init_fid.len > 0 and self.ref_field_ids.contains(init_fid);
            try inits.append(self.arena, .{ .field_name = fname, .expr = ci_inner[0], .is_ref = is_ref_field });
        } else if (ClangAst.getBaseInitQualType(c)) |bqt| {
            const clean_bqt = Types.stripTypeQualifiers(bqt);
            const bare_bqt = Types.bareNameAfterColons(clean_bqt);
            for (concrete_bases) |cb| {
                if (std.mem.eql(u8, cb.base_clean_name, clean_bqt) or
                    std.mem.eql(u8, cb.base_bare_name, bare_bqt))
                {
                    try inits.append(self.arena, .{ .field_name = cb.field_name, .expr = ci_inner[0] });
                    break;
                }
            }
        } else if (std.mem.eql(u8, ClangAst.getKind(AstUtils.unwrapCastsAndParens(ci_inner[0])), "CXXConstructExpr")) {
            // Clang 22 represents delegating constructors with a CXXCtorInitializer
            // lacking both `anyInit` and `baseInit` whose child is `CXXConstructExpr`.
            delegating_expr = ci_inner[0];
        }
    }
    var inits_use_this = false;
    for (inits.items) |ci| {
        if (AstUtils.subtreeUsesThis(ci.expr)) {
            inits_use_this = true;
            break;
        }
    }

    try emitNodeComments(self, decl_node, indent, true);
    if (!std.mem.eql(u8, ClangAst.getId(def_node), ClangAst.getId(decl_node))) {
        try emitNodeComments(self, def_node, indent, true);
    }

    const self_alias = try Types.escapeZigIdent(self.arena, self.currentSelfAlias());
    try self.writeIndent(indent);
    try self.print("pub fn {s}(", .{try Types.escapeZigIdent(self.arena, zig_name)});
    const params = try emitParamList(self, def_node, false, false);
    try self.print(") {s} {{\n", .{self_alias});
    try Indexing.pushEnclosingFnLocals(self, body_stmt, params, &.{"self"});
    defer _ = self.enclosing_fn_locals.pop();

    if (delegating_expr) |del_e| {
        try emitUnusedParamDiscards(self, params, indent + 1);
        if (body_stmts.len == 0) {
            try self.writeIndent(indent + 1);
            try self.write("return ");
            try Exprs.emitExpr(self, del_e);
            try self.write(";\n");
        } else {
            const prev_ctor = self.in_ctor_body;
            self.in_ctor_body = true;
            defer self.in_ctor_body = prev_ctor;
            try self.writeIndent(indent + 1);
            try self.print("var self: {s} = ", .{self_alias});
            try Exprs.emitExpr(self, del_e);
            try self.write(";\n");
            if (body_stmt) |bs| {
                try Stmts.emitCompoundContents(self, bs, indent + 1);
            }
            try self.writeIndent(indent + 1);
            try self.write("return self;\n");
        }
    } else if (body_stmts.len == 0 and inits.items.len == 0) {
        // Unimplemented/empty constructor stub returning `undefined`: discard
        // ALL parameters unconditionally so Zig never reports `unused function parameter`.
        for (params) |p| {
            const pname = if (p.is_reassigned) p.arg_name else p.name;
            if (pname.len > 0 and !std.mem.eql(u8, pname, "_")) {
                try self.writeIndent(indent + 1);
                try self.print("_ = {s};\n", .{try Types.escapeZigIdent(self.arena, pname)});
            }
        }
        try self.writeIndent(indent + 1);
        try self.write("return undefined;\n");
    } else if (body_stmts.len == 0 and inits.items.len > 0 and inits.items.len >= total_struct_fields and !inits_use_this) {
        // Pure member/base-initializer constructor covering all fields -> clean struct literal `return .{ ... };`
        try emitUnusedParamDiscards(self, params, indent + 1);
        try self.writeIndent(indent + 1);
        try self.write("return .{\n");
        for (inits.items) |ci| {
            try self.writeIndent(indent + 2);
            try self.print(".{s} = ", .{try Types.escapeZigIdent(self.arena, ci.field_name)});
            if (ci.is_ref) {
                try Exprs.emitArgForRef(self, ci.expr);
            } else {
                try Exprs.emitExpr(self, ci.expr);
            }
            try self.write(",\n");
        }
        try self.writeIndent(indent + 1);
        try self.write("};\n");
    } else {
        // Body-based or partial-initializer constructor -> `var self: <Self> = undefined; ... return self;`
        const prev_ctor = self.in_ctor_body;
        self.in_ctor_body = true;
        defer self.in_ctor_body = prev_ctor;

        try emitUnusedParamDiscards(self, params, indent + 1);
        try self.writeIndent(indent + 1);
        try self.print("var self: {s} = undefined;\n", .{self_alias});
        for (inits.items) |ci| {
            try self.writeIndent(indent + 1);
            try self.print("self.{s} = ", .{try Types.escapeZigIdent(self.arena, ci.field_name)});
            if (ci.is_ref) {
                try Exprs.emitArgForRef(self, ci.expr);
            } else {
                try Exprs.emitExpr(self, ci.expr);
            }
            try self.write(";\n");
        }
        if (body_stmt) |bs| {
            try Stmts.emitCompoundContents(self, bs, indent + 1);
        }
        try self.writeIndent(indent + 1);
        try self.write("return self;\n");
    }

    try self.writeIndent(indent);
    try self.write("}\n\n");
}

fn emitDestructor(
    self: *CppTranslator,
    decl_node: std.json.Value,
    def_node: std.json.Value,
    indent: usize,
) !void {
    const prev_file = self.current_source_file;
    if (self.decl_source_files.get(ClangAst.getId(def_node))) |df| {
        self.current_source_file = df;
    }
    defer self.current_source_file = prev_file;
    const prev_in_ctor = self.in_constructor;
    self.in_constructor = false;
    defer self.in_constructor = prev_in_ctor;
    const prev_const_method = self.in_const_method;
    self.in_const_method = false;
    defer self.in_const_method = prev_const_method;

    try emitNodeComments(self, decl_node, indent, true);
    if (!std.mem.eql(u8, ClangAst.getId(def_node), ClangAst.getId(decl_node))) {
        try emitNodeComments(self, def_node, indent, true);
    }

    const body = AstUtils.findCompoundStmt(def_node);
    const self_alias = try Types.escapeZigIdent(self.arena, self.currentSelfAlias());
    try self.writeIndent(indent);
    try self.print("pub fn deinit(self: *{s}) void {{\n", .{self_alias});
    try Indexing.pushEnclosingFnLocals(self, body, &.{}, &.{"self"});
    defer _ = self.enclosing_fn_locals.pop();
    if (body) |bs| {
        const stmts = ClangAst.getInner(bs);
        if (stmts.len == 0 or !AstUtils.subtreeUsesThis(bs)) {
            try self.writeIndent(indent + 1);
            try self.write("_ = self;\n");
        }
        if (stmts.len > 0) {
            try Stmts.emitCompoundContents(self, bs, indent + 1);
        }
    } else {
        try self.writeIndent(indent + 1);
        try self.write("_ = self;\n");
    }
    try self.writeIndent(indent);
    try self.write("}\n\n");
}

fn emitMethod(
    self: *CppTranslator,
    decl_node: std.json.Value,
    def_node: std.json.Value,
    indent: usize,
    record_name: []const u8,
) !void {
    _ = record_name;
    const prev_file = self.current_source_file;
    if (self.decl_source_files.get(ClangAst.getId(def_node))) |df| {
        self.current_source_file = df;
    }
    defer self.current_source_file = prev_file;
    const prev_in_ctor = self.in_constructor;
    self.in_constructor = false;
    defer self.in_constructor = prev_in_ctor;

    const raw_mname = ClangAst.getStr(decl_node, "name") orelse return;
    const zig_name = self.decl_zig_names.get(ClangAst.getId(decl_node)) orelse
        (try Types.mapCppOperatorNameEx(self.arena, raw_mname, true, AstUtils.countParmVarDecls(def_node))) orelse
        raw_mname;
    const qt = ClangAst.getQualType(def_node);
    const is_const = std.mem.endsWith(u8, std.mem.trimEnd(u8, qt, " "), "const");
    const is_static = std.mem.eql(u8, ClangAst.getStr(decl_node, "storageClass") orelse "", "static");
    const prev_in_const = self.in_const_method;
    self.in_const_method = is_const and !is_static;
    defer self.in_const_method = prev_in_const;
    const is_pure = ClangAst.getBool(decl_node, "pure");
    const is_variadic = ClangAst.getBool(def_node, "variadic");
    const ret_qt = Types.extractReturnType(qt);
    const raw_ret_ty = try Types.translateType(self, ret_qt, false);
    const decl_id = ClangAst.getId(decl_node);
    const def_id = ClangAst.getId(def_node);
    const returns_err = (self.fn_returns_error.contains(decl_id) or self.fn_returns_error.contains(def_id)) and
        std.mem.eql(u8, raw_ret_ty, "void");
    const ret_ty = if (returns_err) "!void" else raw_ret_ty;
    const prev_ret_ref = self.current_fn_returns_ref;
    self.current_fn_returns_ref = Types.isReferenceType(ret_qt) and !AstUtils.isVTableInterfaceRefOrPtr(self, ret_qt);
    defer self.current_fn_returns_ref = prev_ret_ref;
    const prev_ret_sptr = self.current_fn_ret_is_single_ptr;
    self.current_fn_ret_is_single_ptr = !self.current_fn_returns_ref and
        (std.mem.startsWith(u8, raw_ret_ty, "?*") or std.mem.startsWith(u8, raw_ret_ty, "*"));
    defer self.current_fn_ret_is_single_ptr = prev_ret_sptr;
    const prev_can_try = self.current_fn_can_try;
    self.current_fn_can_try = returns_err;
    defer self.current_fn_can_try = prev_can_try;

    try emitNodeComments(self, decl_node, indent, true);
    if (!std.mem.eql(u8, ClangAst.getId(def_node), ClangAst.getId(decl_node))) {
        try emitNodeComments(self, def_node, indent, true);
    }

    if (is_pure and self.options.emit_todos) {
        try self.writeIndent(indent);
        try self.print("// TODO(virtual): pure virtual method `{s}`\n", .{zig_name});
    }

    try self.writeIndent(indent);
    try self.print("pub fn {s}(", .{try Types.escapeZigIdent(self.arena, zig_name)});
    var has_leading = false;
    if (!is_static) {
        const self_alias = try Types.escapeZigIdent(self.arena, self.currentSelfAlias());
        try self.print("self: {s}{s}", .{ if (is_const) "*const " else "*", self_alias });
        has_leading = true;
    }
    const params = try emitParamList(self, def_node, has_leading, false);
    if (is_variadic) {
        if (has_leading or params.len > 0) try self.write(", ");
        try self.write("_zest_varargs: anytype");
    }
    try self.print(") {s} {{\n", .{ret_ty});

    if (AstUtils.findCompoundStmt(def_node)) |bs| {
        try Indexing.pushEnclosingFnLocals(self, bs, params, if (!is_static) &.{"self"} else &.{});
        defer _ = self.enclosing_fn_locals.pop();
        try emitUnusedParamDiscards(self, params, indent + 1);
        if (is_variadic) {
            try self.writeIndent(indent + 1);
            try self.write("_ = _zest_varargs;\n");
        }
        const stmts = ClangAst.getInner(bs);
        if (stmts.len == 0 and !is_static) {
            try self.writeIndent(indent + 1);
            try self.write("_ = self;\n");
        } else {
            if (!is_static and !AstUtils.subtreeUsesThis(bs)) {
                try self.writeIndent(indent + 1);
                try self.write("_ = self;\n");
            }
            const fn_nonvoid = !std.mem.eql(u8, ret_ty, "void") and !std.mem.eql(u8, ret_ty, "!void");
            try emitFnBodyCompound(self, bs, indent + 1, fn_nonvoid);
        }
    } else {
        if (!is_static) {
            try self.writeIndent(indent + 1);
            try self.write("_ = self;\n");
        }
        for (params) |p| {
            try self.writeIndent(indent + 1);
            try self.print("_ = {s};\n", .{try Types.escapeZigIdent(self.arena, p.name)});
        }
        try self.writeIndent(indent + 1);
        try self.write("@panic(\"unimplemented C++ virtual/declared method\");\n");
    }

    try self.writeIndent(indent);
    try self.write("}\n\n");
}

fn emitFunctionTemplate(self: *CppTranslator, node: std.json.Value, indent: usize) !void {
    var emitted_specs = false;
    var pattern_fn: ?std.json.Value = null;
    var tparams: std.ArrayList(TemplateParamInfo) = .empty;
    var tparam_names: std.ArrayList([]const u8) = .empty;
    defer for (tparam_names.items) |tp| {
        _ = self.active_template_params.remove(tp);
    };

    for (ClangAst.getInner(node)) |child| {
        const ck = ClangAst.getKind(child);
        if (std.mem.eql(u8, ck, "TemplateTypeParmDecl")) {
            const pname = ClangAst.getStr(child, "name") orelse "T";
            try self.active_template_params.put(self.arena, pname, {});
            try tparams.append(self.arena, .{ .name = pname, .is_type = true });
            try tparam_names.append(self.arena, pname);
        } else if (std.mem.eql(u8, ck, "NonTypeTemplateParmDecl")) {
            const pname = ClangAst.getStr(child, "name") orelse "N";
            const pqt = ClangAst.getQualType(child);
            const zig_vty = if (pqt.len == 0)
                "usize"
            else if (Types.isDependentOrAutoType(pqt))
                "anytype"
            else
                try Types.translateType(self, pqt, false);
            try self.active_template_params.put(self.arena, pname, {});
            try tparams.append(self.arena, .{ .name = pname, .is_type = false, .value_zig_type = zig_vty });
            try tparam_names.append(self.arena, pname);
        } else if (std.mem.eql(u8, ck, "FunctionDecl")) {
            if (AstUtils.hasTemplateArgs(child)) {
                try emitFunction(self, child, indent, false);
                emitted_specs = true;
            } else {
                pattern_fn = child;
            }
        }
    }

    // If no instantiations exist in this TU, emit a comptime-generic Zig fn
    // preserving both type (`comptime T: type`) and non-type (`comptime N: usize`)
    // template parameters in their exact C++ declaration order!
    if (!emitted_specs) {
        if (pattern_fn) |pfn| {
            // Skip forward-declared function templates with no body (`template <typename T> double normL2Sqr();`).
            const bs = AstUtils.findCompoundStmt(pfn) orelse return;
            const raw_name = ClangAst.getStr(pfn, "name") orelse return;
            const zig_name = self.decl_zig_names.get(ClangAst.getId(node)) orelse
                self.decl_zig_names.get(ClangAst.getId(pfn)) orelse
                (try Types.mapCppOperatorNameEx(self.arena, raw_name, false, AstUtils.countParmVarDecls(pfn))) orelse
                raw_name;
            const qt = ClangAst.getQualType(pfn);
            const ret_ty = try Types.translateType(self, Types.extractReturnType(qt), false);

            try emitNodeComments(self, node, indent, true);
            try self.writeIndent(indent);
            const sig_start = self.out.items.len;
            try self.print("{s}fn {s}(", .{ self.declVisibility(), try Types.escapeZigIdent(self.arena, zig_name) });
            for (tparams.items, 0..) |tp, idx| {
                if (idx > 0) try self.write(", ");
                if (tp.is_type) {
                    try self.print("comptime {s}: type", .{try Types.escapeZigIdent(self.arena, tp.name)});
                } else {
                    try self.print("comptime {s}: {s}", .{ try Types.escapeZigIdent(self.arena, tp.name), tp.value_zig_type });
                }
            }
            const params_start = self.out.items.len;
            const params = try emitParamList(self, pfn, tparams.items.len > 0, false);
            try self.print(") {s} {{\n", .{ret_ty});
            const sig_after_tparams = try self.arena.dupe(u8, self.out.items[params_start..]);
            _ = sig_start;
            try Indexing.pushEnclosingFnLocals(self, bs, params, tparam_names.items);
            defer _ = self.enclosing_fn_locals.pop();
            try emitUnusedParamDiscards(self, params, indent + 1);
            const body_start = self.out.items.len;
            const fn_nonvoid = !std.mem.eql(u8, ret_ty, "void") and !std.mem.eql(u8, ret_ty, "!void");
            try emitFnBodyCompound(self, bs, indent + 1, fn_nonvoid);
            // Uninstantiated C++ function templates may lower unresolved
            // initializer expressions (e.g. `Point_<_Tp> tmp(a)`) to `undefined`,
            // leaving a Clang-used parameter unreferenced in emitted Zig.
            // Insert `_ = param;` for any parameter absent from the emitted body.
            const body_slice = try self.arena.dupe(u8, self.out.items[body_start..]);
            var extra_discards: std.ArrayList(u8) = .empty;
            for (tparams.items) |tp| {
                const esc = try Types.escapeZigIdent(self.arena, tp.name);
                if (std.mem.find(u8, sig_after_tparams, esc) == null and std.mem.find(u8, body_slice, esc) == null) {
                    for (0..indent + 1) |_| try extra_discards.appendSlice(self.arena, "    ");
                    try extra_discards.appendSlice(self.arena, try self.arena.print("_ = {s};\n", .{esc}));
                }
            }
            for (params) |p| {
                if (!p.is_reassigned and p.is_used) {
                    const esc = try Types.escapeZigIdent(self.arena, p.name);
                    if (!AstUtils.containsIdentToken(body_slice, esc)) {
                        for (0..indent + 1) |_| try extra_discards.appendSlice(self.arena, "    ");
                        try extra_discards.appendSlice(self.arena, try self.arena.print("_ = {s};\n", .{esc}));
                    }
                }
            }
            if (extra_discards.items.len > 0) {
                self.out.shrinkRetainingCapacity(body_start);
                try self.write(extra_discards.items);
                try self.write(body_slice);
            }
            try self.writeIndent(indent);
            try self.write("}\n\n");
        }
    }
}

/// Emits a member `FunctionTemplateDecl` inside a `CXXRecordDecl` (e.g.
/// generic functor `operator()` in `static constexpr struct { template <typename T> ... } hb_max{};`):
/// emits materialized specializations if present, or a Zig comptime-generic method.
fn emitMemberFunctionTemplate(
    self: *CppTranslator,
    node: std.json.Value,
    indent: usize,
    record_name: []const u8,
) !void {
    var emitted_specs = false;
    var pattern_m: ?std.json.Value = null;
    var tparams: std.ArrayList(TemplateParamInfo) = .empty;
    var tparam_names: std.ArrayList([]const u8) = .empty;
    defer for (tparam_names.items) |tp| {
        _ = self.active_template_params.remove(tp);
    };

    for (ClangAst.getInner(node)) |child| {
        const ck = ClangAst.getKind(child);
        if (std.mem.eql(u8, ck, "TemplateTypeParmDecl")) {
            const pname = ClangAst.getStr(child, "name") orelse "T";
            try self.active_template_params.put(self.arena, pname, {});
            try tparams.append(self.arena, .{ .name = pname, .is_type = true });
            try tparam_names.append(self.arena, pname);
        } else if (std.mem.eql(u8, ck, "NonTypeTemplateParmDecl")) {
            const pname = ClangAst.getStr(child, "name") orelse "N";
            const pqt = ClangAst.getQualType(child);
            const zig_vty = if (pqt.len == 0)
                "usize"
            else if (Types.isDependentOrAutoType(pqt))
                "anytype"
            else
                try Types.translateType(self, pqt, false);
            try self.active_template_params.put(self.arena, pname, {});
            try tparams.append(self.arena, .{ .name = pname, .is_type = false, .value_zig_type = zig_vty });
            try tparam_names.append(self.arena, pname);
        } else if (std.mem.eql(u8, ck, "CXXMethodDecl")) {
            if (AstUtils.hasTemplateArgs(child)) {
                try emitMethod(self, child, child, indent, record_name);
                emitted_specs = true;
            } else {
                pattern_m = child;
            }
        }
    }

    if (!emitted_specs) {
        if (pattern_m) |pm| {
            const raw_name = ClangAst.getStr(pm, "name") orelse return;
            const mapped_name = self.decl_zig_names.get(ClangAst.getId(node)) orelse
                self.decl_zig_names.get(ClangAst.getId(pm)) orelse
                (try Types.mapCppOperatorNameEx(self.arena, raw_name, true, AstUtils.countParmVarDecls(pm))) orelse
                raw_name;
            const qt = ClangAst.getQualType(pm);
            const is_const = std.mem.endsWith(u8, std.mem.trimEnd(u8, qt, " "), "const");
            const is_static = std.mem.eql(u8, ClangAst.getStr(pm, "storageClass") orelse "", "static");
            const ret_ty = try Types.translateType(self, Types.extractReturnType(qt), false);

            try emitNodeComments(self, node, indent, true);
            try self.writeIndent(indent);
            try self.print("pub fn {s}(", .{try Types.escapeZigIdent(self.arena, mapped_name)});
            var has_leading = false;
            if (!is_static) {
                const self_alias = try Types.escapeZigIdent(self.arena, self.currentSelfAlias());
                try self.print("self: {s}{s}", .{ if (is_const) "*const " else "*", self_alias });
                has_leading = true;
            }
            for (tparams.items) |tp| {
                if (has_leading) try self.write(", ");
                if (tp.is_type) {
                    try self.print("comptime {s}: type", .{try Types.escapeZigIdent(self.arena, tp.name)});
                } else {
                    try self.print("comptime {s}: {s}", .{ try Types.escapeZigIdent(self.arena, tp.name), tp.value_zig_type });
                }
                has_leading = true;
            }
            const params = try emitParamList(self, pm, has_leading, false);
            try self.print(") {s} {{\n", .{ret_ty});
            if (AstUtils.findCompoundStmt(pm)) |bs| {
                try Indexing.pushEnclosingFnLocals(self, bs, params, tparam_names.items);
                defer _ = self.enclosing_fn_locals.pop();
                try emitUnusedParamDiscards(self, params, indent + 1);
                if (!is_static and !AstUtils.subtreeUsesThis(bs)) {
                    try self.writeIndent(indent + 1);
                    try self.write("_ = self;\n");
                }
                const fn_nonvoid = !std.mem.eql(u8, ret_ty, "void") and !std.mem.eql(u8, ret_ty, "!void");
                try emitFnBodyCompound(self, bs, indent + 1, fn_nonvoid);
            }
            try self.writeIndent(indent);
            try self.write("}\n\n");
        }
    }
}

fn emitFunction(
    self: *CppTranslator,
    node: std.json.Value,
    indent: usize,
    is_extern_c: bool,
) !void {
    const id = ClangAst.getId(node);
    const zig_name = self.decl_zig_names.get(id) orelse
        ClangAst.getStr(node, "name") orelse return;
    const qt = ClangAst.getQualType(node);
    const body = AstUtils.findCompoundStmt(node);
    const is_variadic = ClangAst.getBool(node, "variadic");

    // Emit leading doc comments from any earlier forward declaration first,
    // then any comments directly attached to this definition.
    if (self.forward_fn_decls.get(id)) |fwd_node| {
        try emitNodeComments(self, fwd_node, indent, true);
    }
    try emitNodeComments(self, node, indent, true);

    // Skip `INSTANTIATE_TEST_SUITE_P` helper functions (already consumed in Pass 1).
    if (std.mem.startsWith(u8, zig_name, "__zest_gtest_inst_")) return;

    // GoogleTest `TEST(Suite, Name)` marker function -> native Zig `test "Suite.Name" { ... }`!
    if (body != null and std.mem.startsWith(u8, zig_name, "__zest_gtest_test_")) {
        try recordNamespaceWithTests(self);
        const prev_can_try = self.current_fn_can_try;
        self.current_fn_can_try = true;
        defer self.current_fn_can_try = prev_can_try;
        const raw_test = zig_name["__zest_gtest_test_".len..];
        const test_label = try std.mem.replaceOwned(u8, self.arena, raw_test, "__", ".");
        try self.writeIndent(indent);
        try self.print("test \"{s}\" {{\n", .{test_label});
        try Indexing.pushEnclosingFnLocals(self, body.?, &.{}, &.{});
        defer _ = self.enclosing_fn_locals.pop();
        try Stmts.emitCompoundContents(self, body.?, indent + 1);
        try self.writeIndent(indent);
        try self.write("}\n\n");
        return;
    }

    try self.writeIndent(indent);
    if (body == null) {
        const ret_ty = try Types.translateExternType(self, Types.extractReturnType(qt));
        try self.print("{s}extern \"c\" fn {s}(", .{ self.declVisibility(), try Types.escapeZigIdent(self.arena, zig_name) });
        _ = try emitParamList(self, node, false, true);
        if (is_variadic) try self.write(", ...");
        try self.print(") {s};\n", .{ret_ty});
        return;
    }

    const ret_qt = Types.extractReturnType(qt);
    const ret_dqt = Types.extractReturnType(ClangAst.getDesugaredQualType(node));
    const eff_ret_qt = if (Types.shouldPreferDesugaredType(ret_qt, ret_dqt))
        ret_dqt
    else
        ret_qt;
    const raw_ret_ty = try Types.translateType(self, eff_ret_qt, false);
    const returns_err = self.fn_returns_error.contains(id) and std.mem.eql(u8, raw_ret_ty, "void");
    const ret_ty = if (returns_err) "!void" else raw_ret_ty;
    const prev_ret_ref = self.current_fn_returns_ref;
    self.current_fn_returns_ref = Types.isReferenceType(ret_qt) and !AstUtils.isVTableInterfaceRefOrPtr(self, ret_qt);
    defer self.current_fn_returns_ref = prev_ret_ref;
    const prev_ret_sptr = self.current_fn_ret_is_single_ptr;
    self.current_fn_ret_is_single_ptr = !self.current_fn_returns_ref and
        (std.mem.startsWith(u8, raw_ret_ty, "?*") or std.mem.startsWith(u8, raw_ret_ty, "*"));
    defer self.current_fn_ret_is_single_ptr = prev_ret_sptr;
    const prev_can_try = self.current_fn_can_try;
    self.current_fn_can_try = returns_err;
    defer self.current_fn_can_try = prev_can_try;
    const prev_sw_lbl = self.active_switch_break_label;
    self.active_switch_break_label = null;
    defer self.active_switch_break_label = prev_sw_lbl;
    const prev_in_ctor = self.in_constructor;
    self.in_constructor = false;
    defer self.in_constructor = prev_in_ctor;
    const prev_const_method = self.in_const_method;
    self.in_const_method = false;
    defer self.in_const_method = prev_const_method;

    const raw_name = ClangAst.getStr(node, "name") orelse "";
    const storage = ClangAst.getStr(node, "storageClass") orelse "";
    const is_static = std.mem.eql(u8, storage, "static");
    const mangled = ClangAst.getStr(node, "mangledName") orelse "";
    // Propagate `extern "C"` linkage onto `.cpp` definitions via three signals:
    // 1. Direct enclosure in `LinkageSpecDecl(language="C")` (`is_extern_c`).
    // 2. Indexed `previousDecl` linkage from a paired header (`extern_c_func_ids`).
    // 3. Unmangled global C symbol (`mangledName == name`) for non-paired headers.
    // Never export `static` internal helpers, `main`, or GTest shim markers.
    const eff_extern_c = !is_static and (is_extern_c or
        self.extern_c_func_ids.contains(id) or
        (self.ns_stack.items.len == 0 and
            self.in_anonymous_ns == 0 and
            !std.mem.eql(u8, raw_name, "main") and
            !std.mem.startsWith(u8, raw_name, "__zest_gtest_") and
            mangled.len > 0 and
            std.mem.eql(u8, mangled, raw_name)));

    // Guard `export fn ... callconv(.c)` against Zig-incompatible signatures
    // (variadic `args: anytype` or GTest `!void` error unions). Also emit
    // `callconv(.c)` (without `export`) on user callbacks assigned to external C fn-ptr fields.
    const emit_export_c = eff_extern_c and !is_variadic and !returns_err;
    const is_c_callback = self.c_callback_fn_ids.contains(id) or blk_cb: {
        var cur_node = node;
        var hop: usize = 0;
        while (hop < 8) : (hop += 1) {
            const prev_id = ClangAst.getStr(cur_node, "previousDecl") orelse break;
            if (self.c_callback_fn_ids.contains(prev_id)) break :blk_cb true;
            cur_node = self.decl_nodes_by_id.get(prev_id) orelse break;
        }
        break :blk_cb false;
    };
    const emit_c_callconv = emit_export_c or (is_c_callback and !is_variadic and !returns_err);
    if (emit_export_c) {
        try self.print("{s}export fn {s}(", .{ self.declVisibility(), try Types.escapeZigIdent(self.arena, zig_name) });
    } else {
        try self.print("{s}fn {s}(", .{ self.declVisibility(), try Types.escapeZigIdent(self.arena, zig_name) });
    }
    const params = try emitParamList(self, node, false, false);
    if (is_variadic) {
        if (params.len > 0) try self.write(", ");
        try self.write("_zest_varargs: anytype");
    }
    if (emit_c_callconv) {
        try self.print(") callconv(.c) {s} {{\n", .{ret_ty});
    } else {
        try self.print(") {s} {{\n", .{ret_ty});
    }
    try Indexing.pushEnclosingFnLocals(self, body.?, params, if (is_variadic) &.{"_zest_varargs"} else &.{});
    defer _ = self.enclosing_fn_locals.pop();
    try emitUnusedParamDiscards(self, params, indent + 1);
    if (is_variadic) {
        try self.writeIndent(indent + 1);
        try self.write("_ = _zest_varargs;\n");
    }
    const fn_nonvoid = !std.mem.eql(u8, ret_ty, "void") and !std.mem.eql(u8, ret_ty, "!void");
    try emitFnBodyCompound(self, body.?, indent + 1, fn_nonvoid);
    // Non-void C++ functions ending in a noreturn call (e.g. `cv::error(...)`
    // in `OutOfMemoryError`) have no trailing `ReturnStmt`; append `unreachable;`
    // ONLY when the last statement does not already unconditionally terminate
    // (skipping `ExprWithCleanups(throw)`, `__builtin_trap()`, `ImmediateCrash()`,
    // and any body whose emitted tail already ends with `@trap();`/`unreachable;`).
    if (!std.mem.eql(u8, ret_ty, "void") and !std.mem.eql(u8, ret_ty, "!void")) {
        const stmts = ClangAst.getInner(body.?);
        if (stmts.len > 0) {
            const last_stmt = stmts[stmts.len - 1];
            const last_k = ClangAst.getKind(last_stmt);
            const last_u = AstUtils.unwrapCastsAndParens(last_stmt);
            const is_noreturn_builtin = std.mem.eql(u8, ClangAst.getKind(last_u), "CallExpr") and blk: {
                const ci = ClangAst.getInner(last_u);
                if (ci.len == 0) break :blk false;
                const cn = AstUtils.findCalleeName(ci[0]) orelse "";
                break :blk std.mem.eql(u8, cn, "ImmediateCrash") or std.mem.eql(u8, cn, "__builtin_trap");
            };
            const tail_trimmed = std.mem.trimEnd(u8, self.out.items, " \t\n");
            const already_ends_noreturn = std.mem.endsWith(u8, tail_trimmed, "@trap();") or
                std.mem.endsWith(u8, tail_trimmed, "unreachable;") or
                std.mem.endsWith(u8, tail_trimmed, "@panic(\"CHECK failed\");") or
                std.mem.endsWith(u8, tail_trimmed, "@panic(\"C++ exception thrown\");");
            if (!AstUtils.stmtAlwaysTerminates(last_stmt) and
                !is_noreturn_builtin and
                !already_ends_noreturn and
                !std.mem.eql(u8, last_k, "IfStmt") and
                !std.mem.eql(u8, last_k, "SwitchStmt") and
                !std.mem.eql(u8, last_k, "WhileStmt") and
                !std.mem.eql(u8, last_k, "ForStmt") and
                !std.mem.eql(u8, last_k, "DoStmt") and
                !std.mem.eql(u8, last_k, "CompoundStmt"))
            {
                try self.writeIndent(indent + 1);
                try self.write("unreachable;\n");
            }
        }
    }
    try self.writeIndent(indent);
    try self.write("}\n\n");
}

pub const ParamInfo = struct {
    name: []const u8,
    /// Unique parameter name emitted in the signature when `is_reassigned`
    /// is true (e.g. `x_arg`, `x_arg_1`, ...) avoiding collisions with
    /// sibling parameters.
    arg_name: []const u8 = "",
    is_used: bool,
    /// True when a by-value C++ parameter is reassigned, address-taken, or
    /// mutated in the body (Zig parameters are immutable, so we emit
    /// `<arg_name>: T` in the signature and `var p = <arg_name>;` at entry).
    is_reassigned: bool = false,
    /// True when this parameter is a by-value owned `std::map`/`std::unordered_map`,
    /// requiring `var p = p_arg; defer zest_map.deinit(&p);` at function entry.
    is_owned_map: bool = false,
};

pub fn emitParamList(
    self: *CppTranslator,
    fn_node: std.json.Value,
    has_leading: bool,
    is_extern_c_proto: bool,
) ![]const ParamInfo {
    // First collect every parameter name in this signature (and any local
    // variable names in the function body) so a synthetic `_arg` shadow name
    // never collides with another parameter, body local, or enclosing decl.
    var used_param_names: std.StringHashMapUnmanaged(void) = .empty;
    if (has_leading) try used_param_names.put(self.arena, "self", {});
    var p_idx: usize = 0;
    for (ClangAst.getInner(fn_node)) |child| {
        if (!std.mem.eql(u8, ClangAst.getKind(child), "ParmVarDecl")) continue;
        const pid = ClangAst.getId(child);
        const raw_name = ClangAst.getStr(child, "name");
        const pname = self.decl_zig_names.get(pid) orelse
            if (raw_name != null and raw_name.?.len > 0)
                raw_name.?
            else
                try self.arena.print("arg{d}", .{p_idx});
        try used_param_names.put(self.arena, pname, {});
        p_idx += 1;
    }

    const body_stmt = AstUtils.findCompoundStmt(fn_node);
    if (body_stmt) |bs| {
        try Indexing.collectResolvedFnLocalNames(self, bs, &used_param_names);
    }
    var params: std.ArrayList(ParamInfo) = .empty;
    var count: usize = 0;
    for (ClangAst.getInner(fn_node)) |child| {
        if (!std.mem.eql(u8, ClangAst.getKind(child), "ParmVarDecl")) continue;
        if (has_leading or count > 0) try self.write(", ");

        const pid = ClangAst.getId(child);
        const raw_name = ClangAst.getStr(child, "name");
        const pname = self.decl_zig_names.get(pid) orelse
            if (raw_name != null and raw_name.?.len > 0)
                raw_name.?
            else
                try self.arena.print("arg{d}", .{count});
        const qt = ClangAst.getQualType(child);
        const dqt = ClangAst.getDesugaredQualType(child);
        const eff_qt = if (Types.shouldPreferDesugaredType(qt, dqt) or
            (self.indexed_ptr_ids.contains(pid) and !Types.isPointerType(qt) and Types.isPointerType(dqt)))
            dqt
        else
            qt;
        const zig_ty = if (is_extern_c_proto)
            try Types.translateExternType(self, qt)
        else
            try Types.translateVarType(self, eff_qt, pid);
        // Clang leaves `isUsed: false` on parameters of uninstantiated
        // `FunctionTemplateDecl` patterns even when the body references them.
        const is_used = ClangAst.getBool(child, "isUsed") or
            (body_stmt != null and AstUtils.subtreeUsesDeclId(body_stmt.?, pid));
        const is_owned_map = !is_extern_c_proto and
            !self.ref_var_ids.contains(pid) and
            !Types.isPointerType(qt) and
            (Types.isStlMapType(qt) or Types.isStlMapType(dqt));
        const is_reassigned = (!is_extern_c_proto and
            !self.ref_var_ids.contains(pid) and
            self.mutated_var_ids.contains(pid)) or is_owned_map;

        var chosen_arg_name: []const u8 = "";
        if (is_reassigned) {
            chosen_arg_name = try Indexing.pickUniqueParamShadowName(self, pname, &used_param_names);
            try used_param_names.put(self.arena, chosen_arg_name, {});
            try self.print("{s}: {s}", .{ try Types.escapeZigIdent(self.arena, chosen_arg_name), zig_ty });
        } else {
            try self.print("{s}: {s}", .{ try Types.escapeZigIdent(self.arena, pname), zig_ty });
        }
        try params.append(self.arena, .{
            .name = pname,
            .arg_name = chosen_arg_name,
            .is_used = is_used,
            .is_reassigned = is_reassigned,
            .is_owned_map = is_owned_map,
        });
        count += 1;
    }
    return try params.toOwnedSlice(self.arena);
}

/// Emits function/method/constructor parameter prologues:
/// - Reassigned by-value params get `var p = <arg_name>;` so body mutations compile.
/// - Unused params get `_ = p;` to satisfy Zig's unused-parameter check.
pub fn emitUnusedParamDiscards(
    self: *CppTranslator,
    params: []const ParamInfo,
    indent: usize,
) !void {
    for (params) |p| {
        if (p.is_reassigned) {
            try self.writeIndent(indent);
            try self.print("var {s} = {s};\n", .{
                try Types.escapeZigIdent(self.arena, p.name),
                try Types.escapeZigIdent(self.arena, p.arg_name),
            });
            if (p.is_owned_map) {
                self.uses_map_helpers = true;
                try self.writeIndent(indent);
                try self.print("defer zest_map.deinit(&{s});\n", .{try Types.escapeZigIdent(self.arena, p.name)});
            }
        } else if (!p.is_used) {
            try self.writeIndent(indent);
            try self.print("_ = {s};\n", .{try Types.escapeZigIdent(self.arena, p.name)});
        }
    }
}

// -----------------------------------------------------------------------
// Statements
// -----------------------------------------------------------------------

/// Emits a top-level function/method body `CompoundStmt`, marking only the
/// final effective statement when it is a `SwitchStmt` in a non-void function
/// so exhaustive-returning tail switches can emit `else => unreachable,` while
/// non-tail switches and void functions always fall through cleanly (`else => {},`).
fn emitFnBodyCompound(self: *CppTranslator, compound: std.json.Value, indent: usize, is_nonvoid: bool) anyerror!void {
    const stmts = ClangAst.getInner(compound);
    var last_effective: ?usize = null;
    if (is_nonvoid) {
        var i = stmts.len;
        while (i > 0) {
            i -= 1;
            const k = ClangAst.getKind(stmts[i]);
            if (k.len > 0 and !std.mem.eql(u8, k, "NullStmt")) {
                last_effective = i;
                break;
            }
        }
    }
    const prev_tail = self.switch_is_nonvoid_fn_tail;
    defer self.switch_is_nonvoid_fn_tail = prev_tail;
    for (stmts, 0..) |stmt, idx| {
        self.switch_is_nonvoid_fn_tail = (last_effective != null and idx == last_effective.? and
            std.mem.eql(u8, ClangAst.getKind(stmt), "SwitchStmt"));
        try Stmts.emitStmt(self, stmt, indent);
    }
}

/// Formats a VTable interface type name relative to `self.ns_stack` (e.g.
/// `Shape` inside the same namespace, or `geo.Shape` from another scope).
pub fn formatQualifiedInterfaceName(self: *CppTranslator, iface: VTableInterfaceInfo) ![]const u8 {
    var common: usize = 0;
    while (common < iface.ns_path.len and common < self.ns_stack.items.len and
        std.mem.eql(u8, iface.ns_path[common], self.ns_stack.items[common])) : (common += 1)
    {}
    if (common == iface.ns_path.len) {
        return try Types.escapeZigIdent(self.arena, iface.name);
    }
    var buf: std.ArrayList(u8) = .empty;
    for (iface.ns_path[common..]) |seg| {
        try buf.appendSlice(self.arena, try Types.escapeZigIdent(self.arena, seg));
        try buf.append(self.arena, '.');
    }
    try buf.appendSlice(self.arena, try Types.escapeZigIdent(self.arena, iface.name));
    return try buf.toOwnedSlice(self.arena);
}

/// Recovers explicit template arguments (`<8>`, `<0, 4>`, `<Ctx::kOff, Ctx::kLen>`)
/// from a `MemberExpr` or `DeclRefExpr` call target by inspecting its exact
/// same-file source range in `self.comments` with balanced `<...>` + `(...)`
/// scanning (avoiding breakage on `<` inside parenthesized expressions like
/// `subspan<4, (1 < 2 ? 4 : 8)>`), converting C++ `::` to Zig `.`, with
/// fallback to AST `TemplateArgument` children for synthetic JSON tests.
pub fn extractTemplateArgsFromNode(self: *CppTranslator, node: std.json.Value) ![]const []const u8 {
    // 1. Check direct AST `TemplateArgument` children if present.
    var ast_args: std.ArrayList([]const u8) = .empty;
    for (ClangAst.getInner(node)) |c| {
        if (std.mem.eql(u8, ClangAst.getKind(c), "TemplateArgument")) {
            if (ClangAst.getStr(c, "value")) |v| {
                try ast_args.append(self.arena, v);
            } else {
                const qt = ClangAst.getQualType(c);
                if (qt.len > 0) try ast_args.append(self.arena, qt);
            }
        }
    }
    if (ast_args.items.len > 0) return try ast_args.toOwnedSlice(self.arena);

    // 2. Recover `<arg0, arg1, ...>` from the cached user source file range.
    const raw_slice = self.getNodeSourceText(node) orelse return &.{};
    const callee_name: []const u8 = blk: {
        const k = ClangAst.getKind(node);
        if (std.mem.eql(u8, k, "MemberExpr")) {
            break :blk ClangAst.getStr(node, "name") orelse "";
        }
        if (std.mem.eql(u8, k, "DeclRefExpr")) {
            if (ClangAst.getRefDecl(node)) |rd| {
                break :blk ClangAst.getStr(rd, "name") orelse "";
            }
        }
        break :blk "";
    };

    const bounds = Types.findTemplateArgListBounds(raw_slice, callee_name) orelse return &.{};
    if (bounds.close <= bounds.open + 1) return &.{};

    var out: std.ArrayList([]const u8) = .empty;
    var it = Types.splitTopLevelCommas(raw_slice[bounds.open + 1 .. bounds.close]);
    while (it.next()) |seg| {
        const trimmed = std.mem.trim(u8, seg, " \t\r\n");
        if (trimmed.len == 0) continue;
        // Convert C++ scope resolution `Ctx::kSize` -> Zig `Ctx.kSize`.
        const normalized = if (std.mem.find(u8, trimmed, "::") != null)
            try std.mem.replaceOwned(u8, self.arena, trimmed, "::", ".")
        else
            trimmed;
        try out.append(self.arena, normalized);
    }
    return try out.toOwnedSlice(self.arena);
}

pub fn mangleSpecializationName(self: *CppTranslator, node: std.json.Value) ![]const u8 {
    const raw_base = ClangAst.getStr(node, "name") orelse "Spec";
    const kind = ClangAst.getKind(node);
    const is_mem = std.mem.eql(u8, kind, "CXXMethodDecl") or std.mem.eql(u8, kind, "CXXConversionDecl");
    const base = (try Types.mapCppOperatorNameEx(self.arena, raw_base, is_mem, AstUtils.countParmVarDecls(node))) orelse raw_base;
    var buf: std.ArrayList(u8) = .empty;
    try buf.appendSlice(self.arena, base);
    for (ClangAst.getInner(node)) |c| {
        if (std.mem.eql(u8, ClangAst.getKind(c), "TemplateArgument")) {
            const arg_qt = ClangAst.getQualType(c);
            const arg_piece = if (arg_qt.len > 0)
                try Types.translateType(self, arg_qt, false)
            else
                (try AstUtils.formatTemplateArgIntegral(self.arena, c)) orelse "0";
            try buf.append(self.arena, '_');
            for (arg_piece) |ch| {
                if (std.ascii.isAlphanumeric(ch) or ch == '_') {
                    try buf.append(self.arena, ch);
                } else {
                    try buf.append(self.arena, '_');
                }
            }
        }
    }
    return try buf.toOwnedSlice(self.arena);
}

pub fn formatCppTemplateName(self: *CppTranslator, base: []const u8, node: std.json.Value) ![]const u8 {
    var buf: std.ArrayList(u8) = .empty;
    try buf.appendSlice(self.arena, base);
    try buf.append(self.arena, '<');
    var first = true;
    for (ClangAst.getInner(node)) |c| {
        if (std.mem.eql(u8, ClangAst.getKind(c), "TemplateArgument")) {
            if (!first) try buf.appendSlice(self.arena, ", ");
            first = false;
            try buf.appendSlice(self.arena, ClangAst.getQualType(c));
        }
    }
    try buf.append(self.arena, '>');
    return try buf.toOwnedSlice(self.arena);
}

/// Formats a non-type template argument token from C++ type text into Zig
/// (`6U` -> `6`, `-3` -> `-3`, `true`/`false`, or scoped enum `Mode::Safe` -> `Mode.safe`).
pub fn formatNonTypeTemplateArgText(self: *CppTranslator, raw: []const u8, param_zig_ty: []const u8) ![]const u8 {
    const t = std.mem.trim(u8, raw, " \t");
    if (std.mem.eql(u8, t, "true") or std.mem.eql(u8, t, "false")) return t;
    if (Types.isNumericOrBoolLiteralText(t)) return Types.stripCppIntSuffix(t);
    if (std.mem.find(u8, t, "::")) |sep| {
        const last_sep = std.mem.findLast(u8, t, "::") orelse sep;
        const enum_part = self.stripCurrentNamespace(t[0..last_sep]);
        const var_part = t[last_sep + 2 ..];
        const tag = try Types.toZigEnumTag(self.arena, var_part);
        if (enum_part.len > 0) {
            const dotted = if (std.mem.find(u8, enum_part, "::") != null)
                try std.mem.replaceOwned(u8, self.arena, enum_part, "::", ".")
            else
                try Types.escapeZigIdent(self.arena, enum_part);
            return try self.arena.print("{s}.{s}", .{ dotted, try Types.escapeZigIdent(self.arena, tag) });
        }
        return try self.arena.print(".{s}", .{try Types.escapeZigIdent(self.arena, tag)});
    }
    if (param_zig_ty.len > 0 and self.enum_underlying_types.contains(param_zig_ty)) {
        const tag = try Types.toZigEnumTag(self.arena, t);
        return try self.arena.print("{s}.{s}", .{ try Types.escapeZigIdent(self.arena, param_zig_ty), try Types.escapeZigIdent(self.arena, tag) });
    }
    return Types.stripCppIntSuffix(t);
}
