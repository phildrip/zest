//! Idiomatic C++ -> Zig AST Lowerer.
//!
//! Architecture:
//! Takes filtered Clang 22 AST JSON declarations (`ClangAst.ParsedDecls`) and
//! runs a clean 2-pass translation:
//!
//! 1. **Pass 1 (Symbol & Semantic Indexing):**
//!    Walks all user declarations once to build flat lookup maps keyed by Clang
//!    AST node IDs:
//!    - Overload & template-specialization disambiguation (`decl_zig_names`),
//!      so Clang-resolved `referencedDecl.id` call sites always dispatch to the
//!      exact Zig function/method/type.
//!    - Out-of-line method/ctor/dtor attachment (`out_of_line_defs` via
//!      `previousDecl`), merging `Class::method` bodies directly into the
//!      owning Zig `struct`.
//!    - Destructor presence (`records_with_dtor`), driving automatic RAII
//!      `defer x.deinit();` emission on local variables.
//!    - Reference parameter & variable tracking (`param_is_ref`, `ref_var_ids`),
//!      driving automatic `&arg` at call sites and `.*` on primitive refs.
//!    - Mutation & pointer-indexing analysis (`mutated_var_ids`,
//!      `indexed_ptr_ids`) so non-mutated locals become idiomatic `const` and
//!      subscripted raw pointers become `[*]T` instead of `?*T`.
//!
//! 2. **Pass 2 (Idiomatic Zig Emission + Formatting):**
//!    Emits clean Zig source and passes it through `std.zig.Ast.parse` +
//!    `renderAlloc` so valid translations are guaranteed `zig fmt`-formatted.

const std = @import("std");
const Allocator = std.mem.Allocator;
const ClangAst = @import("ClangAst.zig");

pub const TranslateOptions = struct {
    /// Emit `// TODO(...)` comments for unsupported C++ constructs (exceptions,
    /// virtual dispatch, etc.) rather than aborting translation.
    emit_todos: bool = true,
    /// Format output using `std.zig.Ast.renderAlloc` when parse succeeds.
    format_output: bool = true,
};

pub const TranslateResult = struct {
    /// Translated Zig source code (caller owns memory via `allocator`).
    zig_source: []u8,
    /// Number of `std.zig.Ast` parse errors in `zig_source` (0 means valid Zig syntax).
    parse_error_count: usize,
};

/// Translates a slice of Clang AST top-level declarations into idiomatic Zig.
pub fn translateDecls(
    allocator: Allocator,
    decls: []const std.json.Value,
    options: TranslateOptions,
) !TranslateResult {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const scratch = arena.allocator();

    var translator: CppTranslator = .{
        .arena = scratch,
        .options = options,
    };

    try translator.indexTopLevel(decls);
    try translator.emitHeader();
    try translator.emitDeclList(decls, 0, null);

    const raw_source = try translator.out.toOwnedSlice(scratch);

    // Verify syntax with std.zig.Ast and format if clean.
    const source_z = try allocator.dupeSentinel(u8, raw_source, 0);
    defer allocator.free(source_z);

    var tree = try std.zig.Ast.parse(allocator, source_z, .{ .mode = .zig });
    defer tree.deinit(allocator);

    const err_count = tree.errors.len;
    if (err_count == 0 and options.format_output) {
        const formatted = try tree.renderAlloc(allocator);
        return .{
            .zig_source = formatted,
            .parse_error_count = 0,
        };
    }

    return .{
        .zig_source = try allocator.dupe(u8, raw_source),
        .parse_error_count = err_count,
    };
}

/// Convenience entry point: extracts user declarations from raw Clang AST JSON
/// bytes and translates them directly to idiomatic Zig.
pub fn translateJson(
    allocator: Allocator,
    json_bytes: []const u8,
    filter: ClangAst.FilterOptions,
    options: TranslateOptions,
) !TranslateResult {
    var parsed = try ClangAst.extractUserDecls(allocator, json_bytes, filter);
    defer parsed.deinit();
    return translateDecls(allocator, parsed.decls, options);
}

const EnumConstInfo = struct {
    enum_name: []const u8,
    variant_name: []const u8,
};

const CppTranslator = struct {
    arena: Allocator,
    options: TranslateOptions,
    out: std.ArrayList(u8) = .empty,

    // --- Pass 1 Symbol Tables (flat maps keyed by Clang hex node ID) ---

    /// Maps Clang decl ID -> emitted Zig identifier (handles overload & template
    /// disambiguation, e.g. `add`, `add_2`, `clamp_val_i32`, `Box_i32`).
    decl_zig_names: std.StringHashMapUnmanaged([]const u8) = .empty,

    /// Maps Clang decl ID -> namespace path slice where the decl lives (for
    /// relative qualification like `detail.double_it` from inside `geom`).
    decl_ns_paths: std.StringHashMapUnmanaged([]const []const u8) = .empty,

    /// Maps Clang record ID or canonical name -> true if it defines a destructor.
    records_with_dtor: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps in-class forward declaration ID (`previousDecl`) -> out-of-line def node.
    out_of_line_defs: std.StringHashMapUnmanaged(std.json.Value) = .empty,

    /// Maps function/method/ctor ID -> slice of booleans (true if param i is a C++ `&` ref).
    param_is_ref: std.StringHashMapUnmanaged([]const bool) = .empty,

    /// Maps `ParmVarDecl` / `VarDecl` ID -> true if its C++ type is a reference (`&`).
    ref_var_ids: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps `ParmVarDecl` / `VarDecl` ID -> true if its C++ type is an STL lifted type
    /// (`std::span`, `std::string_view`, `std::array`) so `.size()` / `operator[]` lift cleanly.
    stl_lifted_ids: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps `VarDecl` ID -> true if mutated, address-taken, non-const method target, or has dtor.
    mutated_var_ids: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps `ParmVarDecl` / `VarDecl` / `FieldDecl` ID -> true if subscripted or pointer-arith'd.
    indexed_ptr_ids: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps `CXXMethodDecl` ID -> true if method is `const`-qualified.
    method_is_const: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps `EnumConstantDecl` ID -> owning enum + lowercase Zig tag name.
    enum_consts: std.StringHashMapUnmanaged(EnumConstInfo) = .empty,

    /// Maps C++ template specialization type string (e.g. "Box<int>", "geom::Box<int>")
    /// -> Zig struct name (e.g. "Box_i32").
    template_type_names: std.StringHashMapUnmanaged([]const u8) = .empty,

    /// Tracks namespace stack while emitting so we strip redundant local prefixes.
    ns_stack: std.ArrayList([]const u8) = .empty,

    /// Tracks current `CXXRecordDecl` name while emitting inside a struct.
    current_record: ?[]const u8 = null,

    /// Whether we are emitting inside a constructor body (turns `this->` into `self.`).
    in_ctor_body: bool = false,

    // -----------------------------------------------------------------------
    // Pass 1: Indexing
    // -----------------------------------------------------------------------

    fn indexTopLevel(self: *CppTranslator, decls: []const std.json.Value) !void {
        var scope_counts: std.StringHashMapUnmanaged(usize) = .empty;
        for (decls) |decl| {
            try self.indexDecl(decl, &scope_counts, null);
        }
        for (decls) |decl| {
            try self.analyzeUsage(decl);
        }
    }

    fn indexDecl(
        self: *CppTranslator,
        node: std.json.Value,
        scope_counts: *std.StringHashMapUnmanaged(usize),
        owner_record_name: ?[]const u8,
    ) !void {
        const kind = ClangAst.getKind(node);
        if (ClangAst.getBool(node, "isImplicit")) return;

        if (std.mem.eql(u8, kind, "NamespaceDecl") or std.mem.eql(u8, kind, "LinkageSpecDecl")) {
            const ns_name = ClangAst.getStr(node, "name");
            if (ns_name) |n| try self.ns_stack.append(self.arena, n);
            defer if (ns_name != null) {
                _ = self.ns_stack.pop();
            };

            var child_counts: std.StringHashMapUnmanaged(usize) = .empty;
            for (ClangAst.getInner(node)) |child| {
                try self.indexDecl(child, &child_counts, null);
            }
            return;
        }

        if (std.mem.eql(u8, kind, "EnumDecl")) {
            const enum_name = ClangAst.getStr(node, "name") orelse return;
            for (ClangAst.getInner(node)) |child| {
                if (std.mem.eql(u8, ClangAst.getKind(child), "EnumConstantDecl")) {
                    const cid = ClangAst.getId(child);
                    const cname = ClangAst.getStr(child, "name") orelse continue;
                    const tag = try toZigEnumTag(self.arena, cname);
                    try self.enum_consts.put(self.arena, cid, .{
                        .enum_name = enum_name,
                        .variant_name = tag,
                    });
                }
            }
            return;
        }

        if (std.mem.eql(u8, kind, "CXXRecordDecl") or
            std.mem.eql(u8, kind, "ClassTemplateSpecializationDecl"))
        {
            const rec_name = if (std.mem.eql(u8, kind, "ClassTemplateSpecializationDecl"))
                try self.mangleSpecializationName(node)
            else
                ClangAst.getStr(node, "name") orelse return;

            const rec_id = ClangAst.getId(node);
            if (rec_id.len > 0) {
                try self.decl_zig_names.put(self.arena, rec_id, rec_name);
            }

            if (std.mem.eql(u8, kind, "ClassTemplateSpecializationDecl")) {
                const raw_name = ClangAst.getStr(node, "name") orelse rec_name;
                const cpp_spec = try self.formatCppTemplateName(raw_name, node);
                try self.template_type_names.put(self.arena, cpp_spec, rec_name);
                if (self.ns_stack.items.len > 0) {
                    const qual = try self.qualifyWithCurrentNs(cpp_spec);
                    try self.template_type_names.put(self.arena, qual, rec_name);
                }
            }

            var member_counts: std.StringHashMapUnmanaged(usize) = .empty;
            for (ClangAst.getInner(node)) |child| {
                try self.indexDecl(child, &member_counts, rec_name);
            }
            return;
        }

        if (std.mem.eql(u8, kind, "FunctionTemplateDecl")) {
            const base_name = ClangAst.getStr(node, "name") orelse return;
            var spec_count: usize = 0;
            for (ClangAst.getInner(node)) |child| {
                if (std.mem.eql(u8, ClangAst.getKind(child), "FunctionDecl")) {
                    // Only specializations carry TemplateArgument children.
                    if (hasTemplateArgs(child)) {
                        spec_count += 1;
                        const spec_name = try self.mangleSpecializationName(child);
                        const cid = ClangAst.getId(child);
                        try self.decl_zig_names.put(self.arena, cid, spec_name);
                        try self.recordDeclNs(cid);
                        try self.indexParams(child);
                    }
                }
            }
            if (spec_count == 0) {
                const tid = ClangAst.getId(node);
                try self.decl_zig_names.put(self.arena, tid, base_name);
                try self.recordDeclNs(tid);
            }
            return;
        }

        if (std.mem.eql(u8, kind, "ClassTemplateDecl")) {
            for (ClangAst.getInner(node)) |child| {
                if (std.mem.eql(u8, ClangAst.getKind(child), "ClassTemplateSpecializationDecl")) {
                    try self.indexDecl(child, scope_counts, null);
                }
            }
            return;
        }

        if (std.mem.eql(u8, kind, "CXXDestructorDecl")) {
            if (ClangAst.getStr(node, "previousDecl")) |prev_id| {
                try self.out_of_line_defs.put(self.arena, prev_id, node);
            } else if (owner_record_name) |rn| {
                if (hasCompoundStmt(node) or ClangAst.getBool(node, "virtual") == false) {
                    try self.records_with_dtor.put(self.arena, rn, {});
                    if (self.ns_stack.items.len > 0) {
                        const qn = try self.qualifyWithCurrentNs(rn);
                        try self.records_with_dtor.put(self.arena, qn, {});
                    }
                }
            }
            return;
        }

        if (std.mem.eql(u8, kind, "CXXConstructorDecl")) {
            if (ClangAst.getStr(node, "previousDecl")) |prev_id| {
                try self.out_of_line_defs.put(self.arena, prev_id, node);
                try self.indexParams(node);
                // Also propagate param ref flags to the declaration ID.
                if (self.param_is_ref.get(ClangAst.getId(node))) |flags| {
                    try self.param_is_ref.put(self.arena, prev_id, flags);
                }
                return;
            }
            const zig_name = try nextDisambiguatedName(self.arena, scope_counts, "init");
            try self.decl_zig_names.put(self.arena, ClangAst.getId(node), zig_name);
            try self.indexParams(node);
            return;
        }

        if (std.mem.eql(u8, kind, "CXXMethodDecl")) {
            const qual_type = ClangAst.getQualType(node);
            const is_const = std.mem.endsWith(u8, std.mem.trimEnd(u8, qual_type, " "), "const");
            const id = ClangAst.getId(node);
            if (is_const) try self.method_is_const.put(self.arena, id, {});

            if (ClangAst.getStr(node, "previousDecl")) |prev_id| {
                try self.out_of_line_defs.put(self.arena, prev_id, node);
                if (is_const) try self.method_is_const.put(self.arena, prev_id, {});
                try self.indexParams(node);
                if (self.param_is_ref.get(id)) |flags| {
                    try self.param_is_ref.put(self.arena, prev_id, flags);
                }
                if (self.decl_zig_names.get(prev_id)) |zn| {
                    try self.decl_zig_names.put(self.arena, id, zn);
                }
                return;
            }
            const name = ClangAst.getStr(node, "name") orelse return;
            const zig_name = try nextDisambiguatedName(self.arena, scope_counts, name);
            try self.decl_zig_names.put(self.arena, id, zig_name);
            try self.indexParams(node);
            return;
        }

        if (std.mem.eql(u8, kind, "FunctionDecl")) {
            const id = ClangAst.getId(node);
            if (ClangAst.getStr(node, "previousDecl")) |prev_id| {
                try self.out_of_line_defs.put(self.arena, prev_id, node);
                if (self.decl_zig_names.get(prev_id)) |zn| {
                    try self.decl_zig_names.put(self.arena, id, zn);
                }
                if (self.decl_ns_paths.get(prev_id)) |ns| {
                    try self.decl_ns_paths.put(self.arena, id, ns);
                }
                try self.indexParams(node);
                return;
            }
            const name = ClangAst.getStr(node, "name") orelse return;
            const zig_name = try nextDisambiguatedName(self.arena, scope_counts, name);
            try self.decl_zig_names.put(self.arena, id, zig_name);
            try self.recordDeclNs(id);
            try self.indexParams(node);
            return;
        }
    }

    fn indexParams(self: *CppTranslator, fn_node: std.json.Value) !void {
        var flags: std.ArrayList(bool) = .empty;
        for (ClangAst.getInner(fn_node)) |child| {
            if (std.mem.eql(u8, ClangAst.getKind(child), "ParmVarDecl")) {
                const qt = ClangAst.getQualType(child);
                const is_ref = isReferenceType(qt);
                try flags.append(self.arena, is_ref);
                const pid = ClangAst.getId(child);
                if (is_ref) try self.ref_var_ids.put(self.arena, pid, {});
                if (isStlLiftedType(qt)) try self.stl_lifted_ids.put(self.arena, pid, {});
            }
        }
        try self.param_is_ref.put(self.arena, ClangAst.getId(fn_node), try flags.toOwnedSlice(self.arena));
    }

    /// Walks all expressions/statements to determine:
    /// - which local `VarDecl`s are mutated (so non-mutated locals emit `const`)
    /// - which pointer decls are subscripted / pointer-arithmetic'd (`[*]T` vs `?*T`)
    /// - which local `VarDecl`s are C++ references or STL lifted types
    fn analyzeUsage(self: *CppTranslator, node: std.json.Value) !void {
        const kind = ClangAst.getKind(node);
        const inner = ClangAst.getInner(node);

        if (std.mem.eql(u8, kind, "VarDecl")) {
            const vid = ClangAst.getId(node);
            const qt = ClangAst.getQualType(node);
            if (isReferenceType(qt)) try self.ref_var_ids.put(self.arena, vid, {});
            if (isStlLiftedType(qt)) try self.stl_lifted_ids.put(self.arena, vid, {});
            if (inner.len == 0) {
                // Uninitialized local (`var x: T = undefined;`) must be `var`.
                try self.mutated_var_ids.put(self.arena, vid, {});
            }
            if (!isPointerType(qt) and !isReferenceType(qt) and self.typeHasDestructor(qt)) {
                // RAII `defer x.deinit()` requires `var x` for `*Self`.
                try self.mutated_var_ids.put(self.arena, vid, {});
            }
        } else if (std.mem.eql(u8, kind, "BinaryOperator") or
            std.mem.eql(u8, kind, "CompoundAssignOperator"))
        {
            const op = ClangAst.getStr(node, "opcode") orelse "";
            if (isAssignmentOp(op) and inner.len >= 1) {
                try self.markExprMutated(inner[0]);
            }
            if ((std.mem.eql(u8, op, "+") or std.mem.eql(u8, op, "-") or
                std.mem.eql(u8, op, "+=") or std.mem.eql(u8, op, "-=")) and inner.len >= 1)
            {
                if (isPointerType(ClangAst.getQualType(inner[0]))) {
                    try self.markPtrIndexed(inner[0]);
                }
            }
        } else if (std.mem.eql(u8, kind, "UnaryOperator")) {
            const op = ClangAst.getStr(node, "opcode") orelse "";
            if ((std.mem.eql(u8, op, "++") or std.mem.eql(u8, op, "--") or
                std.mem.eql(u8, op, "&")) and inner.len >= 1)
            {
                try self.markExprMutated(inner[0]);
                if ((std.mem.eql(u8, op, "++") or std.mem.eql(u8, op, "--")) and
                    isPointerType(ClangAst.getQualType(inner[0])))
                {
                    try self.markPtrIndexed(inner[0]);
                }
            }
        } else if (std.mem.eql(u8, kind, "ArraySubscriptExpr")) {
            if (inner.len >= 1) {
                try self.markPtrIndexed(inner[0]);
            }
        } else if (std.mem.eql(u8, kind, "CXXMemberCallExpr")) {
            if (inner.len >= 1 and std.mem.eql(u8, ClangAst.getKind(inner[0]), "MemberExpr")) {
                const mexpr = inner[0];
                const mdecl_id = ClangAst.getReferencedMemberDeclId(mexpr) orelse "";
                const is_const_call = self.method_is_const.contains(mdecl_id) or
                    isBaseConstCast(mexpr);
                if (!is_const_call) {
                    const m_inner = ClangAst.getInner(mexpr);
                    if (m_inner.len >= 1) try self.markExprMutated(m_inner[0]);
                }
                // Check non-const ref arguments (only mark mutated if param is mutable ref,
                // i.e. NOT `const T&`, so `const b = Vec2.init(...)` stays `const`!)
                if (self.param_is_ref.get(mdecl_id)) |ref_flags| {
                    for (inner[1..], 0..) |arg, idx| {
                        if (idx < ref_flags.len and ref_flags[idx] and !isArgConstRef(arg)) {
                            try self.markExprMutated(arg);
                        }
                    }
                }
            }
        } else if (std.mem.eql(u8, kind, "CallExpr")) {
            if (inner.len >= 1) {
                if (findCalleeRefId(inner[0])) |cid| {
                    if (self.param_is_ref.get(cid)) |ref_flags| {
                        for (inner[1..], 0..) |arg, idx| {
                            if (idx < ref_flags.len and ref_flags[idx] and !isArgConstRef(arg)) {
                                try self.markExprMutated(arg);
                            }
                        }
                    }
                }
            }
        }

        for (inner) |child| {
            try self.analyzeUsage(child);
        }
    }

    fn markExprMutated(self: *CppTranslator, expr: std.json.Value) !void {
        const unwrapped = unwrapCastsAndParens(expr);
        const k = ClangAst.getKind(unwrapped);
        if (std.mem.eql(u8, k, "DeclRefExpr")) {
            if (ClangAst.getRefDecl(unwrapped)) |rd| {
                try self.mutated_var_ids.put(self.arena, ClangAst.getId(rd), {});
            }
        } else if (std.mem.eql(u8, k, "MemberExpr")) {
            if (!ClangAst.getBool(unwrapped, "isArrow")) {
                const sub = ClangAst.getInner(unwrapped);
                if (sub.len >= 1) try self.markExprMutated(sub[0]);
            }
        } else if (std.mem.eql(u8, k, "ArraySubscriptExpr")) {
            const sub = ClangAst.getInner(unwrapped);
            if (sub.len >= 1) try self.markExprMutated(sub[0]);
        }
    }

    fn markPtrIndexed(self: *CppTranslator, expr: std.json.Value) !void {
        const unwrapped = unwrapCastsAndParens(expr);
        const k = ClangAst.getKind(unwrapped);
        if (std.mem.eql(u8, k, "DeclRefExpr")) {
            if (ClangAst.getRefDecl(unwrapped)) |rd| {
                try self.indexed_ptr_ids.put(self.arena, ClangAst.getId(rd), {});
            }
        } else if (std.mem.eql(u8, k, "MemberExpr")) {
            if (ClangAst.getReferencedMemberDeclId(unwrapped)) |mid| {
                try self.indexed_ptr_ids.put(self.arena, mid, {});
            }
        }
    }

    // -----------------------------------------------------------------------
    // Pass 2: Emission
    // -----------------------------------------------------------------------

    fn emitHeader(self: *CppTranslator) !void {
        try self.write("// Translated from C++20 to idiomatic Zig by zest translate-cpp (spike).\n");
        try self.write("const std = @import(\"std\");\n\n");
    }

    fn emitDeclList(
        self: *CppTranslator,
        decls: []const std.json.Value,
        indent: usize,
        owner_record: ?[]const u8,
    ) anyerror!void {
        for (decls) |decl| {
            try self.emitDecl(decl, indent, owner_record);
        }
    }

    fn emitDecl(
        self: *CppTranslator,
        node: std.json.Value,
        indent: usize,
        owner_record: ?[]const u8,
    ) anyerror!void {
        if (ClangAst.getBool(node, "isImplicit")) return;
        const kind = ClangAst.getKind(node);

        if (std.mem.eql(u8, kind, "NamespaceDecl")) {
            try self.emitNamespace(node, indent);
        } else if (std.mem.eql(u8, kind, "LinkageSpecDecl")) {
            try self.emitLinkageSpec(node, indent);
        } else if (std.mem.eql(u8, kind, "EnumDecl")) {
            try self.emitEnum(node, indent);
        } else if (std.mem.eql(u8, kind, "CXXRecordDecl")) {
            try self.emitRecord(node, indent, false);
        } else if (std.mem.eql(u8, kind, "ClassTemplateDecl")) {
            try self.emitClassTemplate(node, indent);
        } else if (std.mem.eql(u8, kind, "FunctionTemplateDecl")) {
            try self.emitFunctionTemplate(node, indent);
        } else if (std.mem.eql(u8, kind, "FunctionDecl")) {
            // Skip forward declarations if an out-of-line body exists elsewhere.
            if (!hasCompoundStmt(node) and self.out_of_line_defs.contains(ClangAst.getId(node))) return;
            try self.emitFunction(node, indent, false);
        } else if (std.mem.eql(u8, kind, "CXXMethodDecl") or
            std.mem.eql(u8, kind, "CXXConstructorDecl") or
            std.mem.eql(u8, kind, "CXXDestructorDecl"))
        {
            // Out-of-line definitions are emitted inside their owning struct;
            // skip them at namespace/TU scope.
            if (owner_record == null and ClangAst.getStr(node, "previousDecl") != null) return;
        } else if (std.mem.eql(u8, kind, "TypeAliasDecl") or std.mem.eql(u8, kind, "TypedefDecl")) {
            try self.emitTypeAlias(node, indent);
        } else if (std.mem.eql(u8, kind, "VarDecl")) {
            try self.emitGlobalVar(node, indent);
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

    fn emitNamespace(self: *CppTranslator, node: std.json.Value, indent: usize) !void {
        const name = ClangAst.getStr(node, "name") orelse "anonymous_ns";
        // Skip mock/system `namespace std` blocks if any leaked in.
        if (std.mem.eql(u8, name, "std")) return;

        try self.ns_stack.append(self.arena, name);
        defer _ = self.ns_stack.pop();

        try self.writeIndent(indent);
        try self.print("pub const {s} = struct {{\n", .{escapeZigIdent(name)});
        try self.emitDeclList(ClangAst.getInner(node), indent + 1, null);
        try self.writeIndent(indent);
        try self.write("};\n\n");
    }

    fn emitLinkageSpec(self: *CppTranslator, node: std.json.Value, indent: usize) !void {
        const lang = ClangAst.getStr(node, "language") orelse "C";
        const is_extern_c = std.mem.eql(u8, lang, "C");
        for (ClangAst.getInner(node)) |child| {
            if (std.mem.eql(u8, ClangAst.getKind(child), "FunctionDecl")) {
                try self.emitFunction(child, indent, is_extern_c);
            } else {
                try self.emitDecl(child, indent, null);
            }
        }
    }

    fn emitTypeAlias(self: *CppTranslator, node: std.json.Value, indent: usize) !void {
        const name = ClangAst.getStr(node, "name") orelse return;
        const qt = ClangAst.getQualType(node);
        const zig_ty = try self.translateType(qt, false);
        try self.writeIndent(indent);
        try self.print("pub const {s} = {s};\n", .{ escapeZigIdent(name), zig_ty });
    }

    fn emitGlobalVar(self: *CppTranslator, node: std.json.Value, indent: usize) !void {
        const name = ClangAst.getStr(node, "name") orelse return;
        const qt = ClangAst.getQualType(node);
        const is_const = std.mem.startsWith(u8, qt, "const ");
        const zig_ty = try self.translateType(qt, self.indexed_ptr_ids.contains(ClangAst.getId(node)));
        const kw = if (is_const) "const" else "var";

        try self.writeIndent(indent);
        try self.print("pub {s} {s}: {s} = ", .{ kw, escapeZigIdent(name), zig_ty });
        const inner = ClangAst.getInner(node);
        if (inner.len > 0) {
            try self.emitExpr(inner[0]);
        } else {
            try self.write("undefined");
        }
        try self.write(";\n");
    }

    fn emitEnum(self: *CppTranslator, node: std.json.Value, indent: usize) !void {
        const name = ClangAst.getStr(node, "name") orelse "AnonymousEnum";
        const underlying = if (ClangAst.getFixedUnderlyingType(node)) |ft|
            try self.translateType(ft, false)
        else
            "i32";

        try self.writeIndent(indent);
        try self.print("pub const {s} = enum({s}) {{\n", .{ escapeZigIdent(name), underlying });

        for (ClangAst.getInner(node)) |child| {
            if (!std.mem.eql(u8, ClangAst.getKind(child), "EnumConstantDecl")) continue;
            const raw_name = ClangAst.getStr(child, "name") orelse continue;
            const tag = try toZigEnumTag(self.arena, raw_name);

            try self.writeIndent(indent + 1);
            try self.print("{s}", .{escapeZigIdent(tag)});
            const c_inner = ClangAst.getInner(child);
            if (c_inner.len > 0) {
                try self.write(" = ");
                if (ClangAst.getStr(c_inner[0], "value")) |val_str| {
                    try self.write(val_str);
                } else {
                    try self.emitExpr(c_inner[0]);
                }
            }
            try self.write(",\n");
        }

        try self.writeIndent(indent + 1);
        try self.write("_,\n");
        try self.writeIndent(indent);
        try self.write("};\n\n");
    }

    fn emitClassTemplate(self: *CppTranslator, node: std.json.Value, indent: usize) !void {
        var emitted_any = false;
        for (ClangAst.getInner(node)) |child| {
            if (std.mem.eql(u8, ClangAst.getKind(child), "ClassTemplateSpecializationDecl")) {
                try self.emitRecord(child, indent, true);
                emitted_any = true;
            }
        }
        if (!emitted_any) {
            // No concrete instantiations in this TU — emit a comptime-generic Zig struct!
            const raw_name = ClangAst.getStr(node, "name") orelse return;
            var tparams: std.ArrayList([]const u8) = .empty;
            var body_record: ?std.json.Value = null;
            for (ClangAst.getInner(node)) |child| {
                const ck = ClangAst.getKind(child);
                if (std.mem.eql(u8, ck, "TemplateTypeParmDecl")) {
                    try tparams.append(self.arena, ClangAst.getStr(child, "name") orelse "T");
                } else if (std.mem.eql(u8, ck, "CXXRecordDecl")) {
                    body_record = child;
                }
            }
            if (body_record) |rec| {
                try self.writeIndent(indent);
                try self.print("pub fn {s}(", .{escapeZigIdent(raw_name)});
                for (tparams.items, 0..) |tp, idx| {
                    if (idx > 0) try self.write(", ");
                    try self.print("comptime {s}: type", .{escapeZigIdent(tp)});
                }
                try self.write(") type {\n");
                try self.writeIndent(indent + 1);
                try self.write("return struct {\n");
                try self.emitRecordMembers(rec, indent + 2, raw_name);
                try self.writeIndent(indent + 1);
                try self.write("};\n");
                try self.writeIndent(indent);
                try self.write("}\n\n");
            }
        }
    }

    fn emitRecord(
        self: *CppTranslator,
        node: std.json.Value,
        indent: usize,
        is_specialization: bool,
    ) !void {
        const inner = ClangAst.getInner(node);
        // Skip pure forward declarations (`class Foo;`).
        if (!ClangAst.getBool(node, "completeDefinition") and inner.len == 0) return;

        const id = ClangAst.getId(node);
        const name = self.decl_zig_names.get(id) orelse
            (if (is_specialization) try self.mangleSpecializationName(node) else ClangAst.getStr(node, "name") orelse "AnonymousStruct");

        const prev_record = self.current_record;
        self.current_record = name;
        defer self.current_record = prev_record;

        // Check if this class has pure virtual methods (abstract interface).
        var has_virtual = false;
        for (inner) |child| {
            if (ClangAst.getBool(child, "virtual") or ClangAst.getBool(child, "pure")) {
                has_virtual = true;
                break;
            }
        }
        if (has_virtual and self.options.emit_todos) {
            try self.writeIndent(indent);
            try self.print("// TODO(virtual): `{s}` has virtual/pure-virtual methods — lift to explicit vtable/interface in Zig\n", .{name});
        }

        try self.writeIndent(indent);
        try self.print("pub const {s} = struct {{\n", .{escapeZigIdent(name)});
        try self.emitRecordMembers(node, indent + 1, name);
        try self.writeIndent(indent);
        try self.write("};\n\n");
    }

    fn emitRecordMembers(
        self: *CppTranslator,
        node: std.json.Value,
        indent: usize,
        record_name: []const u8,
    ) !void {
        const inner = ClangAst.getInner(node);

        // Emit fields first (Zig requires fields before decls, or cleanly grouped).
        var has_fields = false;
        for (inner) |child| {
            if (std.mem.eql(u8, ClangAst.getKind(child), "FieldDecl")) {
                has_fields = true;
                const fname = ClangAst.getStr(child, "name") orelse continue;
                const fid = ClangAst.getId(child);
                const qt = ClangAst.getQualType(child);
                const zig_ty = try self.translateType(qt, self.indexed_ptr_ids.contains(fid));
                try self.writeIndent(indent);
                try self.print("{s}: {s},\n", .{ escapeZigIdent(fname), zig_ty });
            }
        }
        if (has_fields) try self.write("\n");

        try self.writeIndent(indent);
        try self.write("const Self = @This();\n\n");

        // Emit constructors, destructor, and methods (attaching out-of-line bodies!).
        for (inner) |child| {
            if (ClangAst.getBool(child, "isImplicit")) continue;
            const ck = ClangAst.getKind(child);
            if (std.mem.eql(u8, ck, "CXXConstructorDecl")) {
                const def = self.out_of_line_defs.get(ClangAst.getId(child)) orelse child;
                try self.emitConstructor(child, def, indent);
            } else if (std.mem.eql(u8, ck, "CXXDestructorDecl")) {
                const def = self.out_of_line_defs.get(ClangAst.getId(child)) orelse child;
                try self.emitDestructor(def, indent);
            } else if (std.mem.eql(u8, ck, "CXXMethodDecl")) {
                const def = self.out_of_line_defs.get(ClangAst.getId(child)) orelse child;
                try self.emitMethod(child, def, indent, record_name);
            } else if (std.mem.eql(u8, ck, "EnumDecl") or std.mem.eql(u8, ck, "CXXRecordDecl")) {
                try self.emitDecl(child, indent, record_name);
            }
        }
    }

    fn emitConstructor(
        self: *CppTranslator,
        decl_node: std.json.Value,
        def_node: std.json.Value,
        indent: usize,
    ) !void {
        const zig_name = self.decl_zig_names.get(ClangAst.getId(decl_node)) orelse "init";
        const body_stmt = findCompoundStmt(def_node);
        const body_stmts = if (body_stmt) |bs| ClangAst.getInner(bs) else &.{};

        // Collect CXXCtorInitializers
        var inits: std.ArrayList(std.json.Value) = .empty;
        for (ClangAst.getInner(def_node)) |c| {
            if (std.mem.eql(u8, ClangAst.getKind(c), "CXXCtorInitializer")) {
                try inits.append(self.arena, c);
            }
        }

        try self.writeIndent(indent);
        try self.print("pub fn {s}(", .{escapeZigIdent(zig_name)});
        const params = try self.emitParamList(def_node, false);
        try self.write(") Self {\n");

        if (body_stmts.len == 0 and inits.items.len > 0) {
            // Pure member-initializer constructor -> clean struct literal `return .{ ... };`
            try self.emitUnusedParamDiscards(params, indent + 1);
            try self.writeIndent(indent + 1);
            try self.write("return .{\n");
            for (inits.items) |ci| {
                const field_name = ClangAst.getAnyInitName(ci) orelse continue;
                const ci_inner = ClangAst.getInner(ci);
                if (ci_inner.len == 0) continue;
                try self.writeIndent(indent + 2);
                try self.print(".{s} = ", .{escapeZigIdent(field_name)});
                try self.emitExpr(ci_inner[0]);
                try self.write(",\n");
            }
            try self.writeIndent(indent + 1);
            try self.write("};\n");
        } else {
            // Body-based constructor -> `var self: Self = undefined; ... return self;`
            const prev_ctor = self.in_ctor_body;
            self.in_ctor_body = true;
            defer self.in_ctor_body = prev_ctor;

            try self.emitUnusedParamDiscards(params, indent + 1);
            try self.writeIndent(indent + 1);
            try self.write("var self: Self = undefined;\n");
            for (inits.items) |ci| {
                const field_name = ClangAst.getAnyInitName(ci) orelse continue;
                const ci_inner = ClangAst.getInner(ci);
                if (ci_inner.len == 0) continue;
                try self.writeIndent(indent + 1);
                try self.print("self.{s} = ", .{escapeZigIdent(field_name)});
                try self.emitExpr(ci_inner[0]);
                try self.write(";\n");
            }
            if (body_stmt) |bs| {
                try self.emitCompoundContents(bs, indent + 1);
            }
            try self.writeIndent(indent + 1);
            try self.write("return self;\n");
        }

        try self.writeIndent(indent);
        try self.write("}\n\n");
    }

    fn emitDestructor(self: *CppTranslator, def_node: std.json.Value, indent: usize) !void {
        const body = findCompoundStmt(def_node);
        try self.writeIndent(indent);
        try self.write("pub fn deinit(self: *Self) void {\n");
        if (body) |bs| {
            const stmts = ClangAst.getInner(bs);
            if (stmts.len == 0) {
                try self.writeIndent(indent + 1);
                try self.write("_ = self;\n");
            } else {
                try self.emitCompoundContents(bs, indent + 1);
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
        const zig_name = self.decl_zig_names.get(ClangAst.getId(decl_node)) orelse
            ClangAst.getStr(decl_node, "name") orelse return;
        const qt = ClangAst.getQualType(def_node);
        const is_const = std.mem.endsWith(u8, std.mem.trimEnd(u8, qt, " "), "const");
        const is_static = std.mem.eql(u8, ClangAst.getStr(decl_node, "storageClass") orelse "", "static");
        const is_pure = ClangAst.getBool(decl_node, "pure");
        const is_variadic = ClangAst.getBool(def_node, "variadic");
        const ret_ty = try self.translateType(extractReturnType(qt), false);

        if (is_pure and self.options.emit_todos) {
            try self.writeIndent(indent);
            try self.print("// TODO(virtual): pure virtual method `{s}`\n", .{zig_name});
        }

        try self.writeIndent(indent);
        try self.print("pub fn {s}(", .{escapeZigIdent(zig_name)});
        var has_leading = false;
        if (!is_static) {
            try self.write(if (is_const) "self: *const Self" else "self: *Self");
            has_leading = true;
        }
        const params = try self.emitParamList(def_node, has_leading);
        if (is_variadic) {
            if (has_leading or params.len > 0) try self.write(", ");
            try self.write("args: anytype");
        }
        try self.print(") {s} {{\n", .{ret_ty});

        if (findCompoundStmt(def_node)) |bs| {
            try self.emitUnusedParamDiscards(params, indent + 1);
            if (is_variadic) {
                try self.writeIndent(indent + 1);
                try self.write("_ = args;\n");
            }
            const stmts = ClangAst.getInner(bs);
            if (stmts.len == 0 and !is_static) {
                try self.writeIndent(indent + 1);
                try self.write("_ = self;\n");
            } else {
                if (!is_static and !subtreeUsesThis(bs)) {
                    try self.writeIndent(indent + 1);
                    try self.write("_ = self;\n");
                }
                try self.emitCompoundContents(bs, indent + 1);
            }
        } else {
            if (!is_static) {
                try self.writeIndent(indent + 1);
                try self.write("_ = self;\n");
            }
            for (params) |p| {
                try self.writeIndent(indent + 1);
                try self.print("_ = {s};\n", .{escapeZigIdent(p.name)});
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
        var tparams: std.ArrayList([]const u8) = .empty;

        for (ClangAst.getInner(node)) |child| {
            const ck = ClangAst.getKind(child);
            if (std.mem.eql(u8, ck, "TemplateTypeParmDecl")) {
                try tparams.append(self.arena, ClangAst.getStr(child, "name") orelse "T");
            } else if (std.mem.eql(u8, ck, "FunctionDecl")) {
                if (hasTemplateArgs(child)) {
                    try self.emitFunction(child, indent, false);
                    emitted_specs = true;
                } else {
                    pattern_fn = child;
                }
            }
        }

        // If no instantiations exist in this TU, emit a comptime-generic Zig fn!
        if (!emitted_specs) {
            if (pattern_fn) |pfn| {
                const name = ClangAst.getStr(pfn, "name") orelse return;
                const qt = ClangAst.getQualType(pfn);
                const ret_ty = try self.translateType(extractReturnType(qt), false);

                try self.writeIndent(indent);
                try self.print("pub fn {s}(", .{escapeZigIdent(name)});
                for (tparams.items, 0..) |tp, idx| {
                    if (idx > 0) try self.write(", ");
                    try self.print("comptime {s}: type", .{escapeZigIdent(tp)});
                }
                const params = try self.emitParamList(pfn, tparams.items.len > 0);
                try self.print(") {s} {{\n", .{ret_ty});
                if (findCompoundStmt(pfn)) |bs| {
                    try self.emitUnusedParamDiscards(params, indent + 1);
                    try self.emitCompoundContents(bs, indent + 1);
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
        const ret_ty = try self.translateType(extractReturnType(qt), false);
        const body = findCompoundStmt(node);
        const is_variadic = ClangAst.getBool(node, "variadic");

        try self.writeIndent(indent);
        if (body == null) {
            try self.print("pub extern \"c\" fn {s}(", .{escapeZigIdent(zig_name)});
            _ = try self.emitParamList(node, false);
            if (is_variadic) try self.write(", ...");
            try self.print(") {s};\n", .{ret_ty});
            return;
        }

        if (is_extern_c) {
            try self.print("pub export fn {s}(", .{escapeZigIdent(zig_name)});
        } else {
            try self.print("pub fn {s}(", .{escapeZigIdent(zig_name)});
        }
        const params = try self.emitParamList(node, false);
        try self.print(") {s} {{\n", .{ret_ty});
        try self.emitUnusedParamDiscards(params, indent + 1);
        try self.emitCompoundContents(body.?, indent + 1);
        try self.writeIndent(indent);
        try self.write("}\n\n");
    }

    const ParamInfo = struct {
        name: []const u8,
        is_used: bool,
    };

    fn emitParamList(
        self: *CppTranslator,
        fn_node: std.json.Value,
        has_leading: bool,
    ) ![]const ParamInfo {
        var params: std.ArrayList(ParamInfo) = .empty;
        var count: usize = 0;
        for (ClangAst.getInner(fn_node)) |child| {
            if (!std.mem.eql(u8, ClangAst.getKind(child), "ParmVarDecl")) continue;
            if (has_leading or count > 0) try self.write(", ");

            const raw_name = ClangAst.getStr(child, "name");
            const pname = if (raw_name != null and raw_name.?.len > 0)
                raw_name.?
            else
                try self.arena.print("arg{d}", .{count});
            const pid = ClangAst.getId(child);
            const qt = ClangAst.getQualType(child);
            const zig_ty = try self.translateType(qt, self.indexed_ptr_ids.contains(pid));
            const is_used = ClangAst.getBool(child, "isUsed");

            try self.print("{s}: {s}", .{ escapeZigIdent(pname), zig_ty });
            try params.append(self.arena, .{ .name = pname, .is_used = is_used });
            count += 1;
        }
        return try params.toOwnedSlice(self.arena);
    }

    fn emitUnusedParamDiscards(
        self: *CppTranslator,
        params: []const ParamInfo,
        indent: usize,
    ) !void {
        for (params) |p| {
            if (!p.is_used) {
                try self.writeIndent(indent);
                try self.print("_ = {s};\n", .{escapeZigIdent(p.name)});
            }
        }
    }

    // -----------------------------------------------------------------------
    // Statements
    // -----------------------------------------------------------------------

    fn emitCompoundContents(self: *CppTranslator, compound: std.json.Value, indent: usize) anyerror!void {
        for (ClangAst.getInner(compound)) |stmt| {
            try self.emitStmt(stmt, indent);
        }
    }

    fn emitStmt(self: *CppTranslator, node: std.json.Value, indent: usize) anyerror!void {
        const kind = ClangAst.getKind(node);
        if (kind.len == 0) return;

        if (std.mem.eql(u8, kind, "CompoundStmt")) {
            try self.writeIndent(indent);
            try self.write("{\n");
            try self.emitCompoundContents(node, indent + 1);
            try self.writeIndent(indent);
            try self.write("}\n");
        } else if (std.mem.eql(u8, kind, "DeclStmt")) {
            for (ClangAst.getInner(node)) |d| {
                if (std.mem.eql(u8, ClangAst.getKind(d), "VarDecl")) {
                    try self.emitLocalVarDecl(d, indent);
                }
            }
        } else if (std.mem.eql(u8, kind, "ReturnStmt")) {
            try self.writeIndent(indent);
            const inner = ClangAst.getInner(node);
            if (inner.len > 0) {
                try self.write("return ");
                try self.emitExpr(inner[0]);
                try self.write(";\n");
            } else {
                try self.write("return;\n");
            }
        } else if (std.mem.eql(u8, kind, "IfStmt")) {
            try self.emitIfStmt(node, indent);
        } else if (std.mem.eql(u8, kind, "ForStmt")) {
            try self.emitForStmt(node, indent);
        } else if (std.mem.eql(u8, kind, "WhileStmt")) {
            try self.emitWhileStmt(node, indent);
        } else if (std.mem.eql(u8, kind, "DoStmt")) {
            try self.emitDoStmt(node, indent);
        } else if (std.mem.eql(u8, kind, "SwitchStmt")) {
            try self.emitSwitchStmt(node, indent);
        } else if (std.mem.eql(u8, kind, "BreakStmt")) {
            try self.writeIndent(indent);
            try self.write("break;\n");
        } else if (std.mem.eql(u8, kind, "ContinueStmt")) {
            try self.writeIndent(indent);
            try self.write("continue;\n");
        } else if (std.mem.eql(u8, kind, "NullStmt")) {
            // No-op
        } else if (std.mem.eql(u8, kind, "CXXTryStmt")) {
            try self.emitTryStmt(node, indent);
        } else if (std.mem.eql(u8, kind, "CXXDeleteExpr")) {
            try self.writeIndent(indent);
            const inner = ClangAst.getInner(node);
            if (self.options.emit_todos) {
                try self.write("// TODO(memory): replace C++ `delete` with explicit Zig allocator `.free`/`.destroy`\n");
                try self.writeIndent(indent);
            }
            if (inner.len > 0) {
                try self.write("_ = ");
                try self.emitExpr(inner[0]);
                try self.write(";\n");
            }
        } else if (std.mem.eql(u8, kind, "ExprWithCleanups")) {
            const inner = ClangAst.getInner(node);
            if (inner.len > 0) try self.emitStmt(inner[0], indent);
        } else {
            // Expression statement (call, assignment, ++/--).
            try self.emitExprStmt(node, indent);
        }
    }

    fn emitLocalVarDecl(self: *CppTranslator, node: std.json.Value, indent: usize) !void {
        const name = ClangAst.getStr(node, "name") orelse return;
        const vid = ClangAst.getId(node);
        const qt = ClangAst.getQualType(node);
        const zig_ty = try self.translateType(qt, self.indexed_ptr_ids.contains(vid));
        const is_mut = self.mutated_var_ids.contains(vid);
        const is_ref = isReferenceType(qt);
        const kw = if (is_mut) "var" else "const";
        const inner = ClangAst.getInner(node);

        if (inner.len > 0 and std.mem.eql(u8, ClangAst.getKind(inner[0]), "CXXNewExpr") and self.options.emit_todos) {
            try self.writeIndent(indent);
            try self.write("// TODO(memory): replace C++ `new` with explicit Zig allocator `.alloc`/`.create`\n");
        }

        try self.writeIndent(indent);
        try self.print("{s} {s}: {s} = ", .{ kw, escapeZigIdent(name), zig_ty });
        if (inner.len > 0) {
            if (is_ref) {
                try self.emitArgForRef(inner[0]);
            } else {
                try self.emitExpr(inner[0]);
            }
        } else {
            try self.write("undefined");
        }
        try self.write(";\n");

        // Automatic RAII lowering: emit `defer x.deinit();` when the local
        // variable's C++ class/struct defines a destructor!
        if (!isPointerType(qt) and !is_ref and self.typeHasDestructor(qt)) {
            try self.writeIndent(indent);
            try self.print("defer {s}.deinit();\n", .{escapeZigIdent(name)});
        }
    }

    fn emitIfStmt(self: *CppTranslator, node: std.json.Value, indent: usize) anyerror!void {
        const inner = ClangAst.getInner(node);
        if (inner.len < 2) return;
        const cond = inner[0];
        const then_stmt = inner[1];
        const else_stmt: ?std.json.Value = if (inner.len >= 3) inner[2] else null;

        try self.writeIndent(indent);
        try self.write("if (");
        try self.emitBoolExpr(cond);
        try self.write(") {\n");
        try self.emitStmtBody(then_stmt, indent + 1);
        if (else_stmt) |es| {
            if (std.mem.eql(u8, ClangAst.getKind(es), "IfStmt")) {
                try self.writeIndent(indent);
                try self.write("} else ");
                try self.emitIfStmtInline(es, indent);
                return;
            }
            try self.writeIndent(indent);
            try self.write("} else {\n");
            try self.emitStmtBody(es, indent + 1);
        }
        try self.writeIndent(indent);
        try self.write("}\n");
    }

    fn emitIfStmtInline(self: *CppTranslator, node: std.json.Value, indent: usize) anyerror!void {
        const inner = ClangAst.getInner(node);
        if (inner.len < 2) return;
        try self.write("if (");
        try self.emitBoolExpr(inner[0]);
        try self.write(") {\n");
        try self.emitStmtBody(inner[1], indent + 1);
        if (inner.len >= 3) {
            if (std.mem.eql(u8, ClangAst.getKind(inner[2]), "IfStmt")) {
                try self.writeIndent(indent);
                try self.write("} else ");
                try self.emitIfStmtInline(inner[2], indent);
                return;
            }
            try self.writeIndent(indent);
            try self.write("} else {\n");
            try self.emitStmtBody(inner[2], indent + 1);
        }
        try self.writeIndent(indent);
        try self.write("}\n");
    }

    fn emitWhileStmt(self: *CppTranslator, node: std.json.Value, indent: usize) anyerror!void {
        const inner = ClangAst.getInner(node);
        if (inner.len < 2) return;
        try self.writeIndent(indent);
        try self.write("while (");
        try self.emitBoolExpr(inner[0]);
        try self.write(") {\n");
        try self.emitStmtBody(inner[1], indent + 1);
        try self.writeIndent(indent);
        try self.write("}\n");
    }

    fn emitDoStmt(self: *CppTranslator, node: std.json.Value, indent: usize) anyerror!void {
        const inner = ClangAst.getInner(node);
        if (inner.len < 2) return;
        try self.writeIndent(indent);
        try self.write("while (true) {\n");
        try self.emitStmtBody(inner[0], indent + 1);
        try self.writeIndent(indent + 1);
        try self.write("if (!(");
        try self.emitBoolExpr(inner[1]);
        try self.write(")) break;\n");
        try self.writeIndent(indent);
        try self.write("}\n");
    }

    /// Lowers C++ `for (init; cond; inc) body`.
    /// Recognizes idiomatic unsigned/usize counting loops `for (size_t i = 0; i < N; ++i)`
    /// and emits native Zig `for (0..N) |i| { ... }`. All other `for` loops lower
    /// cleanly to scoped `while (cond) : (inc) { ... }`.
    fn emitForStmt(self: *CppTranslator, node: std.json.Value, indent: usize) anyerror!void {
        const inner = ClangAst.getInner(node);
        if (inner.len < 5) return;
        const init_node = inner[0];
        const cond_node = inner[2];
        const inc_node = inner[3];
        const body_node = inner[4];

        if (try self.tryEmitRangeFor(init_node, cond_node, inc_node, body_node, indent)) {
            return;
        }

        const has_init = ClangAst.getKind(init_node).len > 0;
        const inner_indent = if (has_init) indent + 1 else indent;
        if (has_init) {
            try self.writeIndent(indent);
            try self.write("{\n");
            try self.emitStmt(init_node, inner_indent);
        }

        try self.writeIndent(inner_indent);
        try self.write("while (");
        if (ClangAst.getKind(cond_node).len > 0) {
            try self.emitBoolExpr(cond_node);
        } else {
            try self.write("true");
        }
        try self.write(")");
        if (ClangAst.getKind(inc_node).len > 0) {
            try self.write(" : (");
            try self.emitLoopContinueExpr(inc_node);
            try self.write(")");
        }
        try self.write(" {\n");
        try self.emitStmtBody(body_node, inner_indent + 1);
        try self.writeIndent(inner_indent);
        try self.write("}\n");

        if (has_init) {
            try self.writeIndent(indent);
            try self.write("}\n");
        }
    }

    fn tryEmitRangeFor(
        self: *CppTranslator,
        init_node: std.json.Value,
        cond_node: std.json.Value,
        inc_node: std.json.Value,
        body_node: std.json.Value,
        indent: usize,
    ) !bool {
        if (!std.mem.eql(u8, ClangAst.getKind(init_node), "DeclStmt")) return false;
        const init_decls = ClangAst.getInner(init_node);
        if (init_decls.len != 1) return false;
        const vd = init_decls[0];
        if (!std.mem.eql(u8, ClangAst.getKind(vd), "VarDecl")) return false;

        // Only lift to `for (0..bound) |i|` when the loop variable is `usize`
        // (unsigned long / size_t), which guarantees Zig `usize` index type parity.
        const qt = ClangAst.getQualType(vd);
        const zig_ty = try self.translateType(qt, false);
        if (!std.mem.eql(u8, zig_ty, "usize")) return false;

        const var_id = ClangAst.getId(vd);
        const var_name = ClangAst.getStr(vd, "name") orelse return false;
        const vd_inner = ClangAst.getInner(vd);
        if (vd_inner.len != 1) return false;
        const start_expr = unwrapCastsAndParens(vd_inner[0]);
        if (!std.mem.eql(u8, ClangAst.getKind(start_expr), "IntegerLiteral")) return false;
        const start_val = ClangAst.getStr(start_expr, "value") orelse return false;

        // Check `cond` is `i < bound`
        if (!std.mem.eql(u8, ClangAst.getKind(cond_node), "BinaryOperator")) return false;
        if (!std.mem.eql(u8, ClangAst.getStr(cond_node, "opcode") orelse "", "<")) return false;
        const cond_inner = ClangAst.getInner(cond_node);
        if (cond_inner.len != 2) return false;
        if (!exprIsDeclRef(cond_inner[0], var_id)) return false;

        // Check `inc` is `++i` or `i++`
        if (!std.mem.eql(u8, ClangAst.getKind(inc_node), "UnaryOperator")) return false;
        if (!std.mem.eql(u8, ClangAst.getStr(inc_node, "opcode") orelse "", "++")) return false;
        const inc_inner = ClangAst.getInner(inc_node);
        if (inc_inner.len != 1 or !exprIsDeclRef(inc_inner[0], var_id)) return false;

        try self.writeIndent(indent);
        try self.print("for ({s}..", .{start_val});
        try self.emitExpr(cond_inner[1]);
        try self.print(") |{s}| {{\n", .{escapeZigIdent(var_name)});
        try self.emitStmtBody(body_node, indent + 1);
        try self.writeIndent(indent);
        try self.write("}\n");
        return true;
    }

    fn emitSwitchStmt(self: *CppTranslator, node: std.json.Value, indent: usize) anyerror!void {
        const inner = ClangAst.getInner(node);
        if (inner.len < 2) return;
        const cond = inner[0];
        const body = inner[1];

        try self.writeIndent(indent);
        try self.write("switch (");
        try self.emitExpr(cond);
        try self.write(") {\n");

        const stmts = ClangAst.getInner(body);
        var has_else = false;
        var idx: usize = 0;
        while (idx < stmts.len) {
            const st = stmts[idx];
            const sk = ClangAst.getKind(st);
            if (std.mem.eql(u8, sk, "CaseStmt")) {
                const c_inner = ClangAst.getInner(st);
                if (c_inner.len >= 1) {
                    try self.writeIndent(indent + 1);
                    try self.emitSwitchCaseValue(c_inner[0]);
                    try self.write(" => {\n");
                    if (c_inner.len >= 2) {
                        try self.emitStmt(c_inner[1], indent + 2);
                    }
                    idx += 1;
                    while (idx < stmts.len) {
                        const nk = ClangAst.getKind(stmts[idx]);
                        if (std.mem.eql(u8, nk, "CaseStmt") or std.mem.eql(u8, nk, "DefaultStmt")) break;
                        if (std.mem.eql(u8, nk, "BreakStmt")) {
                            idx += 1;
                            break;
                        }
                        try self.emitStmt(stmts[idx], indent + 2);
                        idx += 1;
                    }
                    try self.writeIndent(indent + 1);
                    try self.write("},\n");
                    continue;
                }
            } else if (std.mem.eql(u8, sk, "DefaultStmt")) {
                has_else = true;
                const d_inner = ClangAst.getInner(st);
                try self.writeIndent(indent + 1);
                try self.write("else => {\n");
                if (d_inner.len >= 1) {
                    try self.emitStmt(d_inner[0], indent + 2);
                }
                idx += 1;
                while (idx < stmts.len) {
                    const nk = ClangAst.getKind(stmts[idx]);
                    if (std.mem.eql(u8, nk, "CaseStmt") or std.mem.eql(u8, nk, "DefaultStmt")) break;
                    if (std.mem.eql(u8, nk, "BreakStmt")) {
                        idx += 1;
                        break;
                    }
                    try self.emitStmt(stmts[idx], indent + 2);
                    idx += 1;
                }
                try self.writeIndent(indent + 1);
                try self.write("},\n");
                continue;
            }
            idx += 1;
        }

        if (!has_else) {
            try self.writeIndent(indent + 1);
            try self.write("else => {},\n");
        }
        try self.writeIndent(indent);
        try self.write("}\n");
    }

    fn emitSwitchCaseValue(self: *CppTranslator, val_node: std.json.Value) !void {
        const inner = ClangAst.getInner(val_node);
        // Unwrap ConstantExpr to preserve enum tag `.ok` instead of raw integer!
        if (std.mem.eql(u8, ClangAst.getKind(val_node), "ConstantExpr") and inner.len > 0) {
            const sub = unwrapCastsAndParens(inner[0]);
            if (std.mem.eql(u8, ClangAst.getKind(sub), "DeclRefExpr")) {
                if (ClangAst.getRefDecl(sub)) |rd| {
                    if (self.enum_consts.get(ClangAst.getId(rd))) |ec| {
                        try self.print(".{s}", .{escapeZigIdent(ec.variant_name)});
                        return;
                    }
                }
            }
        }
        try self.emitExpr(val_node);
    }

    fn emitTryStmt(self: *CppTranslator, node: std.json.Value, indent: usize) anyerror!void {
        if (self.options.emit_todos) {
            try self.writeIndent(indent);
            try self.write("// TODO(exceptions): C++ try/catch requires lifting to Zig error unions\n");
        }
        const inner = ClangAst.getInner(node);
        if (inner.len > 0) {
            try self.emitStmt(inner[0], indent);
        }
    }

    fn emitStmtBody(self: *CppTranslator, stmt: std.json.Value, indent: usize) anyerror!void {
        if (std.mem.eql(u8, ClangAst.getKind(stmt), "CompoundStmt")) {
            try self.emitCompoundContents(stmt, indent);
        } else {
            try self.emitStmt(stmt, indent);
        }
    }

    fn emitExprStmt(self: *CppTranslator, node: std.json.Value, indent: usize) anyerror!void {
        const kind = ClangAst.getKind(node);
        if (std.mem.eql(u8, kind, "UnaryOperator")) {
            const op = ClangAst.getStr(node, "opcode") orelse "";
            const inner = ClangAst.getInner(node);
            if ((std.mem.eql(u8, op, "++") or std.mem.eql(u8, op, "--")) and inner.len == 1) {
                try self.writeIndent(indent);
                try self.emitExpr(inner[0]);
                try self.write(if (std.mem.eql(u8, op, "++")) " += 1;\n" else " -= 1;\n");
                return;
            }
        }
        if (std.mem.eql(u8, kind, "CXXThrowExpr")) {
            try self.writeIndent(indent);
            if (self.options.emit_todos) {
                try self.write("// TODO(exceptions): C++ `throw` lowered to @panic\n");
                try self.writeIndent(indent);
            }
            try self.write("@panic(\"C++ throw\");\n");
            return;
        }

        const is_assign = std.mem.eql(u8, kind, "CompoundAssignOperator") or
            (std.mem.eql(u8, kind, "BinaryOperator") and isAssignmentOp(ClangAst.getStr(node, "opcode") orelse ""));
        const qt = ClangAst.getQualType(node);
        const is_void = std.mem.eql(u8, qt, "void") or qt.len == 0;

        try self.writeIndent(indent);
        if (!is_assign and !is_void) {
            try self.write("_ = ");
        }
        try self.emitExpr(node);
        try self.write(";\n");
    }

    fn emitLoopContinueExpr(self: *CppTranslator, node: std.json.Value) anyerror!void {
        const kind = ClangAst.getKind(node);
        if (std.mem.eql(u8, kind, "UnaryOperator")) {
            const op = ClangAst.getStr(node, "opcode") orelse "";
            const inner = ClangAst.getInner(node);
            if ((std.mem.eql(u8, op, "++") or std.mem.eql(u8, op, "--")) and inner.len == 1) {
                try self.emitExpr(inner[0]);
                try self.write(if (std.mem.eql(u8, op, "++")) " += 1" else " -= 1");
                return;
            }
        }
        try self.emitExpr(node);
    }

    // -----------------------------------------------------------------------
    // Expressions
    // -----------------------------------------------------------------------

    fn emitBoolExpr(self: *CppTranslator, node: std.json.Value) anyerror!void {
        const qt = ClangAst.getQualType(node);
        if (std.mem.eql(u8, qt, "bool")) {
            try self.emitExpr(node);
            return;
        }
        if (isPointerType(qt)) {
            try self.write("(");
            try self.emitExpr(node);
            try self.write(") != null");
            return;
        }
        try self.write("(");
        try self.emitExpr(node);
        try self.write(") != 0");
    }

    fn emitExpr(self: *CppTranslator, node: std.json.Value) anyerror!void {
        const kind = ClangAst.getKind(node);
        const inner = ClangAst.getInner(node);

        if (std.mem.eql(u8, kind, "ImplicitCastExpr")) {
            try self.emitImplicitCast(node);
        } else if (std.mem.eql(u8, kind, "CXXStaticCastExpr") or
            std.mem.eql(u8, kind, "CStyleCastExpr") or
            std.mem.eql(u8, kind, "CXXFunctionalCastExpr"))
        {
            try self.emitExplicitCast(node);
        } else if (std.mem.eql(u8, kind, "CXXReinterpretCastExpr")) {
            if (inner.len > 0) {
                const dst = try self.translateType(ClangAst.getQualType(node), false);
                try self.print("@as({s}, @ptrCast(@alignCast(", .{dst});
                try self.emitExpr(inner[0]);
                try self.write(")))");
            }
        } else if (std.mem.eql(u8, kind, "CXXConstCastExpr")) {
            if (inner.len > 0) {
                try self.write("@constCast(");
                try self.emitExpr(inner[0]);
                try self.write(")");
            }
        } else if (std.mem.eql(u8, kind, "ExprWithCleanups") or
            std.mem.eql(u8, kind, "CXXBindTemporaryExpr") or
            std.mem.eql(u8, kind, "MaterializeTemporaryExpr") or
            std.mem.eql(u8, kind, "ConstantExpr"))
        {
            if (inner.len > 0) try self.emitExpr(inner[0]);
        } else if (std.mem.eql(u8, kind, "ParenExpr")) {
            if (inner.len > 0) {
                try self.write("(");
                try self.emitExpr(inner[0]);
                try self.write(")");
            }
        } else if (std.mem.eql(u8, kind, "IntegerLiteral")) {
            try self.write(ClangAst.getStr(node, "value") orelse "0");
        } else if (std.mem.eql(u8, kind, "FloatingLiteral")) {
            const val = ClangAst.getStr(node, "value") orelse "0.0";
            try self.write(val);
            if (std.mem.findScalar(u8, val, '.') == null and
                std.mem.findScalar(u8, val, 'e') == null and
                std.mem.findScalar(u8, val, 'E') == null)
            {
                try self.write(".0");
            }
        } else if (std.mem.eql(u8, kind, "CXXBoolLiteralExpr")) {
            try self.write(if (ClangAst.getBool(node, "value")) "true" else "false");
        } else if (std.mem.eql(u8, kind, "CXXNullPtrLiteralExpr")) {
            try self.write("null");
        } else if (std.mem.eql(u8, kind, "StringLiteral")) {
            try self.write(ClangAst.getStr(node, "value") orelse "\"\"");
        } else if (std.mem.eql(u8, kind, "CharacterLiteral")) {
            const val_num = if (ClangAst.getObj(node)) |o|
                if (o.get("value")) |v| switch (v) {
                    .integer => |n| n,
                    else => 0,
                } else 0
            else
                0;
            try self.print("{d}", .{val_num});
        } else if (std.mem.eql(u8, kind, "CXXThisExpr")) {
            try self.write("self");
        } else if (std.mem.eql(u8, kind, "DeclRefExpr")) {
            try self.emitDeclRef(node, true);
        } else if (std.mem.eql(u8, kind, "MemberExpr")) {
            try self.emitMemberExpr(node);
        } else if (std.mem.eql(u8, kind, "CXXConstructExpr")) {
            try self.emitConstructExpr(node);
        } else if (std.mem.eql(u8, kind, "CXXMemberCallExpr")) {
            try self.emitMemberCallExpr(node);
        } else if (std.mem.eql(u8, kind, "CXXOperatorCallExpr")) {
            try self.emitOperatorCallExpr(node);
        } else if (std.mem.eql(u8, kind, "CallExpr")) {
            try self.emitCallExpr(node);
        } else if (std.mem.eql(u8, kind, "ArraySubscriptExpr")) {
            if (inner.len >= 2) {
                try self.emitExpr(inner[0]);
                try self.write("[");
                try self.emitIndexExpr(inner[1]);
                try self.write("]");
            }
        } else if (std.mem.eql(u8, kind, "BinaryOperator") or
            std.mem.eql(u8, kind, "CompoundAssignOperator"))
        {
            try self.emitBinaryOp(node);
        } else if (std.mem.eql(u8, kind, "UnaryOperator")) {
            try self.emitUnaryOp(node);
        } else if (std.mem.eql(u8, kind, "ConditionalOperator")) {
            if (inner.len >= 3) {
                try self.write("if (");
                try self.emitBoolExpr(inner[0]);
                try self.write(") ");
                try self.emitExpr(inner[1]);
                try self.write(" else ");
                try self.emitExpr(inner[2]);
            }
        } else if (std.mem.eql(u8, kind, "UnaryExprOrTypeTraitExpr")) {
            const op_name = ClangAst.getStr(node, "name") orelse "sizeof";
            const arg_ty = getArgTypeQualType(node);
            if (std.mem.eql(u8, op_name, "sizeof") and arg_ty.len > 0) {
                const zig_ty = try self.translateType(arg_ty, false);
                try self.print("@sizeOf({s})", .{zig_ty});
            } else {
                try self.write("@sizeOf(usize)");
            }
        } else if (std.mem.eql(u8, kind, "CXXNewExpr")) {
            try self.write("undefined");
        } else if (std.mem.eql(u8, kind, "InitListExpr")) {
            try self.write(".{ ");
            for (inner, 0..) |c, idx| {
                if (idx > 0) try self.write(", ");
                try self.emitExpr(c);
            }
            try self.write(" }");
        } else {
            try self.write("undefined");
        }
    }

    fn emitImplicitCast(self: *CppTranslator, node: std.json.Value) anyerror!void {
        const inner = ClangAst.getInner(node);
        if (inner.len == 0) return;
        const child = inner[0];
        const cast_kind = ClangAst.getStr(node, "castKind") orelse "";
        const dst_qt = ClangAst.getQualType(node);
        const src_qt = ClangAst.getQualType(child);

        if (std.mem.eql(u8, cast_kind, "FloatingToIntegral")) {
            const dst = try self.translateType(dst_qt, false);
            try self.print("@as({s}, @intFromFloat(", .{dst});
            try self.emitExpr(child);
            try self.write("))");
            return;
        }
        if (std.mem.eql(u8, cast_kind, "IntegralToFloating")) {
            if (isNumericLiteral(child)) {
                try self.emitExpr(child);
                return;
            }
            const dst = try self.translateType(dst_qt, false);
            try self.print("@as({s}, @floatFromInt(", .{dst});
            try self.emitExpr(child);
            try self.write("))");
            return;
        }
        if (std.mem.eql(u8, cast_kind, "FloatingCast")) {
            if (isNumericLiteral(child)) {
                try self.emitExpr(child);
                return;
            }
            const dst = try self.translateType(dst_qt, false);
            const src = try self.translateType(src_qt, false);
            if (!std.mem.eql(u8, dst, src)) {
                try self.print("@as({s}, @floatCast(", .{dst});
                try self.emitExpr(child);
                try self.write("))");
                return;
            }
        }
        if (std.mem.eql(u8, cast_kind, "IntegralCast")) {
            if (isNumericLiteral(child)) {
                try self.emitExpr(child);
                return;
            }
            const dst = try self.translateType(dst_qt, false);
            const src = try self.translateType(src_qt, false);
            if (!std.mem.eql(u8, dst, src)) {
                try self.print("@as({s}, @intCast(", .{dst});
                try self.emitExpr(child);
                try self.write("))");
                return;
            }
        }
        if (std.mem.eql(u8, cast_kind, "IntegralToBoolean")) {
            try self.write("(");
            try self.emitExpr(child);
            try self.write(" != 0)");
            return;
        }
        if (std.mem.eql(u8, cast_kind, "PointerToBoolean")) {
            try self.write("(");
            try self.emitExpr(child);
            try self.write(" != null)");
            return;
        }
        if (std.mem.eql(u8, cast_kind, "BitCast")) {
            const dst = try self.translateType(dst_qt, false);
            try self.print("@as({s}, @ptrCast(", .{dst});
            try self.emitExpr(child);
            try self.write("))");
            return;
        }

        // Transparent casts: LValueToRValue, NoOp, FunctionToPointerDecay,
        // ArrayToPointerDecay, NullToPointer, etc.
        try self.emitExpr(child);
    }

    fn emitExplicitCast(self: *CppTranslator, node: std.json.Value) anyerror!void {
        const inner = ClangAst.getInner(node);
        if (inner.len == 0) return;
        const child = inner[0];
        const cast_kind = ClangAst.getStr(node, "castKind") orelse "";

        // When Clang places the real conversion on an inner ImplicitCastExpr and
        // marks the outer CXXStaticCastExpr/CStyleCastExpr as NoOp, delegate directly.
        if (std.mem.eql(u8, cast_kind, "NoOp") and
            std.mem.eql(u8, ClangAst.getKind(child), "ImplicitCastExpr"))
        {
            try self.emitImplicitCast(child);
            return;
        }
        try self.emitImplicitCast(node);
    }

    fn emitDeclRef(self: *CppTranslator, node: std.json.Value, auto_deref_ref: bool) !void {
        const rd = ClangAst.getRefDecl(node) orelse return;
        const rid = ClangAst.getId(rd);

        if (self.enum_consts.get(rid)) |ec| {
            try self.print("{s}.{s}", .{ escapeZigIdent(ec.enum_name), escapeZigIdent(ec.variant_name) });
            return;
        }

        const name = self.decl_zig_names.get(rid) orelse
            ClangAst.getStr(rd, "name") orelse "unknown";

        if (auto_deref_ref and self.ref_var_ids.contains(rid)) {
            try self.print("{s}.*", .{escapeZigIdent(name)});
            return;
        }

        // Emit relative namespace qualifier when calling a declaration in a
        // nested or sibling namespace (e.g. `detail.double_it` from `geom`).
        if (self.decl_ns_paths.get(rid)) |target_ns| {
            var common: usize = 0;
            while (common < self.ns_stack.items.len and
                common < target_ns.len and
                std.mem.eql(u8, self.ns_stack.items[common], target_ns[common]))
            {
                common += 1;
            }
            if (common == self.ns_stack.items.len and target_ns.len > common) {
                for (target_ns[common..]) |seg| {
                    try self.print("{s}.", .{escapeZigIdent(seg)});
                }
            } else if (common < self.ns_stack.items.len and target_ns.len > 0) {
                for (target_ns) |seg| {
                    try self.print("{s}.", .{escapeZigIdent(seg)});
                }
            }
        }

        try self.write(escapeZigIdent(name));
    }

    fn emitMemberExpr(self: *CppTranslator, node: std.json.Value) anyerror!void {
        const inner = ClangAst.getInner(node);
        const field = ClangAst.getStr(node, "name") orelse return;
        const is_arrow = ClangAst.getBool(node, "isArrow");

        if (inner.len > 0) {
            const base = unwrapCastsAndParens(inner[0]);
            const base_kind = ClangAst.getKind(base);

            if (std.mem.eql(u8, base_kind, "CXXThisExpr")) {
                try self.print("self.{s}", .{escapeZigIdent(field)});
                return;
            }

            // When accessing a field on a C++ reference (`const Vec2& other; other.x`),
            // Zig auto-derefs `*const Vec2` on `.x` — emit `other.x` without `.*`!
            if (std.mem.eql(u8, base_kind, "DeclRefExpr")) {
                if (ClangAst.getRefDecl(base)) |rd| {
                    if (self.ref_var_ids.contains(ClangAst.getId(rd))) {
                        try self.emitDeclRef(base, false);
                        try self.print(".{s}", .{escapeZigIdent(field)});
                        return;
                    }
                }
            }

            try self.emitExpr(inner[0]);
            if (is_arrow) {
                try self.print(".?.{s}", .{escapeZigIdent(field)});
            } else {
                try self.print(".{s}", .{escapeZigIdent(field)});
            }
            return;
        }
        try self.write(escapeZigIdent(field));
    }

    fn emitConstructExpr(self: *CppTranslator, node: std.json.Value) anyerror!void {
        const qt = ClangAst.getQualType(node);
        const inner = ClangAst.getInner(node);
        const ctor_ty = ClangAst.getCtorType(node);

        // Copy/move construction of a lifted STL slice/array (e.g. passing
        // `std::span<const int>` by value) or trivial single-arg copy ctor
        // lowers directly to the value expression itself.
        if (inner.len == 1 and (isStlLiftedType(qt) or isCopyOrMoveCtor(ctor_ty, qt))) {
            try self.emitExpr(inner[0]);
            return;
        }

        const zig_ty = try self.translateType(qt, false);
        try self.print("{s}.init(", .{zig_ty});
        for (inner, 0..) |arg, idx| {
            if (idx > 0) try self.write(", ");
            if (ctorParamIsRef(ctor_ty, idx)) {
                try self.emitArgForRef(arg);
            } else {
                try self.emitExpr(arg);
            }
        }
        try self.write(")");
    }

    fn emitMemberCallExpr(self: *CppTranslator, node: std.json.Value) anyerror!void {
        const inner = ClangAst.getInner(node);
        if (inner.len == 0) return;

        const callee = inner[0];
        const args = inner[1..];

        if (std.mem.eql(u8, ClangAst.getKind(callee), "MemberExpr")) {
            const raw_method = ClangAst.getStr(callee, "name") orelse "";
            const m_inner = ClangAst.getInner(callee);

            // STL lifting for std::span / std::string_view / std::array!
            if (m_inner.len > 0 and self.isStlLiftedExpr(m_inner[0])) {
                if ((std.mem.eql(u8, raw_method, "size") or std.mem.eql(u8, raw_method, "length")) and args.len == 0) {
                    try self.emitExpr(m_inner[0]);
                    try self.write(".len");
                    return;
                }
                if (std.mem.eql(u8, raw_method, "empty") and args.len == 0) {
                    try self.write("(");
                    try self.emitExpr(m_inner[0]);
                    try self.write(".len == 0)");
                    return;
                }
                if (std.mem.eql(u8, raw_method, "data") and args.len == 0) {
                    try self.emitExpr(m_inner[0]);
                    try self.write(".ptr");
                    return;
                }
            }

            const mdecl_id = ClangAst.getReferencedMemberDeclId(callee) orelse "";
            const zig_method = self.decl_zig_names.get(mdecl_id) orelse raw_method;
            const ref_flags = self.param_is_ref.get(mdecl_id);
            const is_arrow = ClangAst.getBool(callee, "isArrow");

            if (m_inner.len > 0) {
                const base = unwrapCastsAndParens(m_inner[0]);
                if (std.mem.eql(u8, ClangAst.getKind(base), "CXXThisExpr")) {
                    try self.print("self.{s}(", .{escapeZigIdent(zig_method)});
                } else if (std.mem.eql(u8, ClangAst.getKind(base), "DeclRefExpr") and
                    ClangAst.getRefDecl(base) != null and
                    self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(base).?)))
                {
                    try self.emitDeclRef(base, false);
                    try self.print(".{s}(", .{escapeZigIdent(zig_method)});
                } else {
                    try self.emitExpr(m_inner[0]);
                    if (is_arrow) {
                        try self.print(".?.{s}(", .{escapeZigIdent(zig_method)});
                    } else {
                        try self.print(".{s}(", .{escapeZigIdent(zig_method)});
                    }
                }
            } else {
                try self.print("self.{s}(", .{escapeZigIdent(zig_method)});
            }

            for (args, 0..) |arg, idx| {
                if (idx > 0) try self.write(", ");
                if (ref_flags != null and idx < ref_flags.?.len and ref_flags.?[idx]) {
                    try self.emitArgForRef(arg);
                } else {
                    try self.emitExpr(arg);
                }
            }
            try self.write(")");
            return;
        }

        try self.emitCallExpr(node);
    }

    fn emitOperatorCallExpr(self: *CppTranslator, node: std.json.Value) anyerror!void {
        const inner = ClangAst.getInner(node);
        if (inner.len < 2) return;
        const op_name = findCalleeName(inner[0]) orelse "";

        if (std.mem.eql(u8, op_name, "operator[]") and inner.len >= 3) {
            try self.emitExpr(inner[1]);
            try self.write("[");
            try self.emitIndexExpr(inner[2]);
            try self.write("]");
            return;
        }

        if (std.mem.startsWith(u8, op_name, "operator") and inner.len >= 3) {
            const sym = op_name["operator".len..];
            try self.write("(");
            try self.emitExpr(inner[1]);
            try self.print(" {s} ", .{sym});
            try self.emitExpr(inner[2]);
            try self.write(")");
            return;
        }

        try self.emitCallExpr(node);
    }

    fn emitCallExpr(self: *CppTranslator, node: std.json.Value) anyerror!void {
        const inner = ClangAst.getInner(node);
        if (inner.len == 0) return;

        const callee_id = findCalleeRefId(inner[0]);
        const ref_flags = if (callee_id) |cid| self.param_is_ref.get(cid) else null;

        try self.emitExpr(inner[0]);
        try self.write("(");
        for (inner[1..], 0..) |arg, idx| {
            if (idx > 0) try self.write(", ");
            if (ref_flags != null and idx < ref_flags.?.len and ref_flags.?[idx]) {
                try self.emitArgForRef(arg);
            } else {
                try self.emitExpr(arg);
            }
        }
        try self.write(")");
    }

    /// Emits an argument for a C++ `const T&` / `T&` parameter:
    /// - If `arg` is already a C++ reference variable (`*T` / `*const T`), pass it directly.
    /// - Otherwise take its address (`&arg`).
    fn emitArgForRef(self: *CppTranslator, arg: std.json.Value) !void {
        const unwrapped = unwrapCastsAndParens(arg);
        if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr")) {
            if (ClangAst.getRefDecl(unwrapped)) |rd| {
                if (self.ref_var_ids.contains(ClangAst.getId(rd))) {
                    try self.emitDeclRef(unwrapped, false);
                    return;
                }
            }
        }
        try self.write("&");
        try self.emitExpr(unwrapped);
    }

    fn emitIndexExpr(self: *CppTranslator, idx_node: std.json.Value) !void {
        const qt = ClangAst.getQualType(idx_node);
        const zig_ty = try self.translateType(qt, false);
        if (std.mem.eql(u8, zig_ty, "usize") or isNumericLiteral(idx_node)) {
            try self.emitExpr(idx_node);
        } else {
            try self.write("@as(usize, @intCast(");
            try self.emitExpr(idx_node);
            try self.write("))");
        }
    }

    fn emitBinaryOp(self: *CppTranslator, node: std.json.Value) anyerror!void {
        const inner = ClangAst.getInner(node);
        if (inner.len < 2) return;
        const op = ClangAst.getStr(node, "opcode") orelse return;

        if (std.mem.eql(u8, op, "&&")) {
            try self.emitBoolExpr(inner[0]);
            try self.write(" and ");
            try self.emitBoolExpr(inner[1]);
            return;
        }
        if (std.mem.eql(u8, op, "||")) {
            try self.emitBoolExpr(inner[0]);
            try self.write(" or ");
            try self.emitBoolExpr(inner[1]);
            return;
        }
        if (std.mem.eql(u8, op, "/")) {
            const qt = ClangAst.getQualType(node);
            const zig_ty = try self.translateType(qt, false);
            if (isSignedIntZigType(zig_ty)) {
                try self.write("@divTrunc(");
                try self.emitExpr(inner[0]);
                try self.write(", ");
                try self.emitExpr(inner[1]);
                try self.write(")");
                return;
            }
        }
        if (std.mem.eql(u8, op, "%")) {
            const qt = ClangAst.getQualType(node);
            const zig_ty = try self.translateType(qt, false);
            if (isSignedIntZigType(zig_ty)) {
                try self.write("@rem(");
                try self.emitExpr(inner[0]);
                try self.write(", ");
                try self.emitExpr(inner[1]);
                try self.write(")");
                return;
            }
        }

        try self.emitExpr(inner[0]);
        try self.print(" {s} ", .{op});
        try self.emitExpr(inner[1]);
    }

    fn emitUnaryOp(self: *CppTranslator, node: std.json.Value) anyerror!void {
        const inner = ClangAst.getInner(node);
        if (inner.len == 0) return;
        const op = ClangAst.getStr(node, "opcode") orelse return;

        if (std.mem.eql(u8, op, "*")) {
            // Pointer dereference: nullable `?*T` needs `.?.*`, whereas `[*]T` / `*T` uses `.*`
            const operand = inner[0];
            const is_indexed = self.isExprIndexedPtr(operand);
            try self.emitExpr(operand);
            if (is_indexed) {
                try self.write("[0]");
            } else {
                try self.write(".?.*");
            }
            return;
        }
        if (std.mem.eql(u8, op, "&")) {
            try self.write("&");
            try self.emitExpr(inner[0]);
            return;
        }
        if (std.mem.eql(u8, op, "!")) {
            try self.write("!(");
            try self.emitBoolExpr(inner[0]);
            try self.write(")");
            return;
        }
        if (std.mem.eql(u8, op, "-") or std.mem.eql(u8, op, "~")) {
            try self.write(op);
            try self.emitExpr(inner[0]);
            return;
        }
        if (std.mem.eql(u8, op, "+")) {
            try self.emitExpr(inner[0]);
            return;
        }
        if (std.mem.eql(u8, op, "++") or std.mem.eql(u8, op, "--")) {
            // Expression-level `++x` / `x++` lowered to clean Zig block expression.
            const is_post = ClangAst.getBool(node, "isPostfix");
            const step = if (std.mem.eql(u8, op, "++")) "+= 1" else "-= 1";
            if (is_post) {
                try self.write("blk: { const _old = ");
                try self.emitExpr(inner[0]);
                try self.write("; ");
                try self.emitExpr(inner[0]);
                try self.print(" {s}; break :blk _old; }}", .{step});
            } else {
                try self.write("blk: { ");
                try self.emitExpr(inner[0]);
                try self.print(" {s}; break :blk ", .{step});
                try self.emitExpr(inner[0]);
                try self.write("; }");
            }
            return;
        }
        try self.emitExpr(inner[0]);
    }

    // -----------------------------------------------------------------------
    // Type Lowering
    // -----------------------------------------------------------------------

    /// Lowers a Clang `qualType` string into an idiomatic Zig type string.
    /// Handles STL lifting (`std::span`, `std::string_view`, `std::array`),
    /// references (`const T&` -> `*const T`, `T&` -> `*T`), raw pointers
    /// (`?*T` vs `[*]T` when `is_indexed_ptr` is true), function pointers,
    /// fixed arrays, primitives, and template specializations.
    pub fn translateType(self: *CppTranslator, raw_qt: []const u8, is_indexed_ptr: bool) anyerror![]const u8 {
        var s = std.mem.trim(u8, raw_qt, " \t");
        if (s.len == 0) return "anyopaque";

        // Normalize libc++ inline ABI namespace `std::__1::` -> `std::`
        if (std.mem.find(u8, s, "std::__1::") != null) {
            s = try std.mem.replaceOwned(u8, self.arena, s, "std::__1::", "std::");
        }

        // Strip leading `const ` for value types (re-applied for pointers/refs).
        const has_leading_const = std.mem.startsWith(u8, s, "const ");
        const stripped = if (has_leading_const)
            std.mem.trimStart(u8, s["const ".len..], " ")
        else
            s;

        // 1. Function pointer: e.g. `void (*)(const char *)`
        if (std.mem.find(u8, s, "(*)") != null) {
            return try self.translateFnPtrType(s);
        }

        // 2. C++ Reference: `const T &` -> `*const T`, `T &` -> `*T`
        if (std.mem.endsWith(u8, s, "&&")) {
            const base = std.mem.trimEnd(u8, s[0 .. s.len - 2], " ");
            return try self.translatePointerOrRef(base, true, false);
        }
        if (std.mem.endsWith(u8, s, "&")) {
            const base = std.mem.trimEnd(u8, s[0 .. s.len - 1], " ");
            return try self.translatePointerOrRef(base, true, false);
        }

        // 3. C++ Pointer: `T *`
        if (std.mem.endsWith(u8, s, "*")) {
            const base = std.mem.trimEnd(u8, s[0 .. s.len - 1], " ");
            return try self.translatePointerOrRef(base, false, is_indexed_ptr);
        }

        // 4. Fixed array: `T[N]`
        if (std.mem.endsWith(u8, stripped, "]")) {
            if (std.mem.findScalarLast(u8, stripped, '[')) |lbrack| {
                const elem_s = std.mem.trim(u8, stripped[0..lbrack], " ");
                const len_s = std.mem.trim(u8, stripped[lbrack + 1 .. stripped.len - 1], " ");
                const elem_ty = try self.translateType(elem_s, false);
                return try self.arena.print("[{s}]{s}", .{ len_s, elem_ty });
            }
        }

        // 5. STL Lifting!
        if (std.mem.startsWith(u8, stripped, "std::span<") and std.mem.endsWith(u8, stripped, ">")) {
            const inner = std.mem.trim(u8, stripped["std::span<".len .. stripped.len - 1], " ");
            const is_c = std.mem.startsWith(u8, inner, "const ");
            const elem_raw = if (is_c) std.mem.trimStart(u8, inner["const ".len..], " ") else inner;
            const elem_ty = try self.translateType(elem_raw, false);
            return if (is_c)
                try self.arena.print("[]const {s}", .{elem_ty})
            else
                try self.arena.print("[]{s}", .{elem_ty});
        }
        if (std.mem.eql(u8, stripped, "std::string_view") or
            std.mem.startsWith(u8, stripped, "std::basic_string_view<char"))
        {
            return "[]const u8";
        }
        if (std.mem.startsWith(u8, stripped, "std::array<") and std.mem.endsWith(u8, stripped, ">")) {
            const inner = stripped["std::array<".len .. stripped.len - 1];
            if (std.mem.findScalarLast(u8, inner, ',')) |comma| {
                const elem_ty = try self.translateType(inner[0..comma], false);
                const len_s = std.mem.trim(u8, inner[comma + 1 ..], " ");
                return try self.arena.print("[{s}]{s}", .{ len_s, elem_ty });
            }
        }
        if (std.mem.startsWith(u8, stripped, "std::vector<") and std.mem.endsWith(u8, stripped, ">")) {
            const inner = stripped["std::vector<".len .. stripped.len - 1];
            const elem_ty = try self.translateType(inner, false);
            return try self.arena.print("std.ArrayList({s})", .{elem_ty});
        }
        if (std.mem.startsWith(u8, stripped, "std::unique_ptr<") and std.mem.endsWith(u8, stripped, ">")) {
            const inner = stripped["std::unique_ptr<".len .. stripped.len - 1];
            const elem_ty = try self.translateType(inner, false);
            return try self.arena.print("?*{s}", .{elem_ty});
        }

        // 6. Registered concrete class template specialization (`Box<int>` -> `Box_i32`)
        if (self.template_type_names.get(stripped)) |mangled| {
            return mangled;
        }

        // 7. Primitive & fixed-width types
        if (mapPrimitiveType(stripped)) |prim| return prim;

        // 8. Strip C++ `struct `/`class `/`enum ` elaborators
        var clean = stripped;
        for ([_][]const u8{ "struct ", "class ", "enum ", "typename " }) |pfx| {
            if (std.mem.startsWith(u8, clean, pfx)) {
                clean = std.mem.trimStart(u8, clean[pfx.len..], " ");
            }
        }

        if (self.template_type_names.get(clean)) |mangled| {
            return mangled;
        }

        // Strip current namespace prefix if matching (`geom::Vec2` inside `geom` -> `Vec2`)
        clean = self.stripCurrentNamespace(clean);

        // Replace `::` with `.` for cross-namespace references
        if (std.mem.find(u8, clean, "::") != null) {
            return try std.mem.replaceOwned(u8, self.arena, clean, "::", ".");
        }

        return escapeZigIdent(clean);
    }

    fn translatePointerOrRef(
        self: *CppTranslator,
        pointee_raw: []const u8,
        is_ref: bool,
        is_indexed: bool,
    ) anyerror![]const u8 {
        var base = std.mem.trim(u8, pointee_raw, " ");
        var is_const = false;
        if (std.mem.startsWith(u8, base, "const ")) {
            is_const = true;
            base = std.mem.trimStart(u8, base["const ".len..], " ");
        } else if (std.mem.endsWith(u8, base, " const")) {
            is_const = true;
            base = std.mem.trimEnd(u8, base[0 .. base.len - " const".len], " ");
        }

        if (!is_ref) {
            if (std.mem.eql(u8, base, "char") and is_const) {
                return "?[*:0]const u8";
            }
            if (std.mem.eql(u8, base, "void")) {
                return if (is_const) "?*const anyopaque" else "?*anyopaque";
            }
        }

        const inner_ty = try self.translateType(base, false);
        if (is_ref) {
            return if (is_const)
                try self.arena.print("*const {s}", .{inner_ty})
            else
                try self.arena.print("*{s}", .{inner_ty});
        }
        if (is_indexed) {
            return if (is_const)
                try self.arena.print("[*]const {s}", .{inner_ty})
            else
                try self.arena.print("[*]{s}", .{inner_ty});
        }
        return if (is_const)
            try self.arena.print("?*const {s}", .{inner_ty})
        else
            try self.arena.print("?*{s}", .{inner_ty});
    }

    fn translateFnPtrType(self: *CppTranslator, s: []const u8) anyerror![]const u8 {
        const star_pos = std.mem.find(u8, s, "(*)") orelse return "?*const anyopaque";
        const ret_s = std.mem.trim(u8, s[0..star_pos], " ");
        const rest = std.mem.trim(u8, s[star_pos + 3 ..], " ");
        const ret_ty = try self.translateType(ret_s, false);

        var buf: std.ArrayList(u8) = .empty;
        try buf.appendSlice(self.arena, "?*const fn (");
        if (std.mem.startsWith(u8, rest, "(") and std.mem.endsWith(u8, rest, ")")) {
            const params_s = std.mem.trim(u8, rest[1 .. rest.len - 1], " ");
            if (params_s.len > 0 and !std.mem.eql(u8, params_s, "void")) {
                var it = std.mem.splitScalar(u8, params_s, ',');
                var first = true;
                while (it.next()) |p| {
                    if (!first) try buf.appendSlice(self.arena, ", ");
                    first = false;
                    const pty = try self.translateType(p, false);
                    try buf.appendSlice(self.arena, pty);
                }
            }
        }
        try buf.appendSlice(self.arena, ") ");
        try buf.appendSlice(self.arena, ret_ty);
        return try buf.toOwnedSlice(self.arena);
    }

    // -----------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------

    fn typeHasDestructor(self: *const CppTranslator, qt: []const u8) bool {
        var clean = std.mem.trim(u8, qt, " ");
        if (std.mem.startsWith(u8, clean, "const ")) {
            clean = std.mem.trimStart(u8, clean["const ".len..], " ");
        }
        if (self.records_with_dtor.contains(clean)) return true;
        if (self.template_type_names.get(clean)) |mangled| {
            if (self.records_with_dtor.contains(mangled)) return true;
        }
        return false;
    }

    fn isStlLiftedExpr(self: *const CppTranslator, expr: std.json.Value) bool {
        const unwrapped = unwrapCastsAndParens(expr);
        if (isStlLiftedType(ClangAst.getQualType(unwrapped))) return true;
        if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr")) {
            if (ClangAst.getRefDecl(unwrapped)) |rd| {
                return self.stl_lifted_ids.contains(ClangAst.getId(rd));
            }
        }
        return false;
    }

    fn isExprIndexedPtr(self: *const CppTranslator, expr: std.json.Value) bool {
        const unwrapped = unwrapCastsAndParens(expr);
        if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr")) {
            if (ClangAst.getRefDecl(unwrapped)) |rd| {
                return self.indexed_ptr_ids.contains(ClangAst.getId(rd));
            }
        }
        return false;
    }

    fn mangleSpecializationName(self: *CppTranslator, node: std.json.Value) ![]const u8 {
        const base = ClangAst.getStr(node, "name") orelse "Spec";
        var buf: std.ArrayList(u8) = .empty;
        try buf.appendSlice(self.arena, base);
        for (ClangAst.getInner(node)) |c| {
            if (std.mem.eql(u8, ClangAst.getKind(c), "TemplateArgument")) {
                const arg_qt = ClangAst.getQualType(c);
                const arg_zig = try self.translateType(arg_qt, false);
                try buf.append(self.arena, '_');
                for (arg_zig) |ch| {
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

    fn formatCppTemplateName(self: *CppTranslator, base: []const u8, node: std.json.Value) ![]const u8 {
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

    fn qualifyWithCurrentNs(self: *CppTranslator, name: []const u8) ![]const u8 {
        var buf: std.ArrayList(u8) = .empty;
        for (self.ns_stack.items) |ns| {
            try buf.appendSlice(self.arena, ns);
            try buf.appendSlice(self.arena, "::");
        }
        try buf.appendSlice(self.arena, name);
        return try buf.toOwnedSlice(self.arena);
    }

    fn stripCurrentNamespace(self: *const CppTranslator, name: []const u8) []const u8 {
        var cur = name;
        for (self.ns_stack.items) |ns| {
            if (std.mem.startsWith(u8, cur, ns) and
                cur.len > ns.len + 2 and
                cur[ns.len] == ':' and cur[ns.len + 1] == ':')
            {
                cur = cur[ns.len + 2 ..];
            }
        }
        return cur;
    }

    fn recordDeclNs(self: *CppTranslator, id: []const u8) !void {
        if (id.len == 0 or self.ns_stack.items.len == 0) return;
        const copy = try self.arena.dupe([]const u8, self.ns_stack.items);
        try self.decl_ns_paths.put(self.arena, id, copy);
    }

    fn write(self: *CppTranslator, bytes: []const u8) !void {
        try self.out.appendSlice(self.arena, bytes);
    }

    fn print(self: *CppTranslator, comptime fmt: []const u8, args: anytype) !void {
        const s = try self.arena.print(fmt, args);
        try self.out.appendSlice(self.arena, s);
    }

    fn writeIndent(self: *CppTranslator, indent: usize) !void {
        for (0..indent) |_| {
            try self.out.appendSlice(self.arena, "    ");
        }
    }
};

// ---------------------------------------------------------------------------
// Pure Helper Functions
// ---------------------------------------------------------------------------

fn nextDisambiguatedName(
    arena: Allocator,
    counts: *std.StringHashMapUnmanaged(usize),
    base: []const u8,
) ![]const u8 {
    const gop = try counts.getOrPut(arena, base);
    if (!gop.found_existing) {
        gop.value_ptr.* = 1;
        return base;
    }
    gop.value_ptr.* += 1;
    return try arena.print("{s}_{d}", .{ base, gop.value_ptr.* });
}

fn mapPrimitiveType(s: []const u8) ?[]const u8 {
    const table = .{
        .{ "void", "void" },
        .{ "bool", "bool" },
        .{ "char", "u8" },
        .{ "signed char", "i8" },
        .{ "unsigned char", "u8" },
        .{ "short", "i16" },
        .{ "short int", "i16" },
        .{ "unsigned short", "u16" },
        .{ "int", "i32" },
        .{ "signed int", "i32" },
        .{ "unsigned int", "u32" },
        .{ "unsigned", "u32" },
        .{ "long", "isize" },
        .{ "long int", "isize" },
        .{ "unsigned long", "usize" },
        .{ "unsigned long int", "usize" },
        .{ "long long", "i64" },
        .{ "unsigned long long", "u64" },
        .{ "float", "f32" },
        .{ "double", "f64" },
        .{ "long double", "f80" },
        .{ "int8_t", "i8" },
        .{ "uint8_t", "u8" },
        .{ "int16_t", "i16" },
        .{ "uint16_t", "u16" },
        .{ "int32_t", "i32" },
        .{ "uint32_t", "u32" },
        .{ "int64_t", "i64" },
        .{ "uint64_t", "u64" },
        .{ "size_t", "usize" },
        .{ "__size_t", "usize" },
        .{ "ptrdiff_t", "isize" },
        .{ "intptr_t", "isize" },
        .{ "uintptr_t", "usize" },
    };
    inline for (table) |entry| {
        if (std.mem.eql(u8, s, entry[0])) return entry[1];
    }
    return null;
}

fn isSignedIntZigType(zig_ty: []const u8) bool {
    return std.mem.eql(u8, zig_ty, "i8") or
        std.mem.eql(u8, zig_ty, "i16") or
        std.mem.eql(u8, zig_ty, "i32") or
        std.mem.eql(u8, zig_ty, "i64") or
        std.mem.eql(u8, zig_ty, "isize");
}

fn isReferenceType(qt: []const u8) bool {
    const t = std.mem.trimEnd(u8, qt, " ");
    return std.mem.endsWith(u8, t, "&");
}

fn isPointerType(qt: []const u8) bool {
    const t = std.mem.trimEnd(u8, qt, " ");
    return std.mem.endsWith(u8, t, "*") or std.mem.find(u8, t, "(*)") != null;
}

fn isStlLiftedType(qt: []const u8) bool {
    return std.mem.find(u8, qt, "std::span<") != null or
        std.mem.find(u8, qt, "std::__1::span<") != null or
        std.mem.find(u8, qt, "std::string_view") != null or
        std.mem.find(u8, qt, "std::__1::string_view") != null or
        std.mem.find(u8, qt, "std::basic_string_view<") != null or
        std.mem.find(u8, qt, "std::array<") != null or
        std.mem.find(u8, qt, "std::__1::array<") != null;
}

fn isAssignmentOp(op: []const u8) bool {
    return std.mem.eql(u8, op, "=") or
        std.mem.eql(u8, op, "+=") or std.mem.eql(u8, op, "-=") or
        std.mem.eql(u8, op, "*=") or std.mem.eql(u8, op, "/=") or
        std.mem.eql(u8, op, "%=") or std.mem.eql(u8, op, "&=") or
        std.mem.eql(u8, op, "|=") or std.mem.eql(u8, op, "^=") or
        std.mem.eql(u8, op, "<<=") or std.mem.eql(u8, op, ">>=");
}

/// Extracts the return type from a Clang function `qualType`, e.g.:
/// `"float (const Vec2 &) const"` -> `"float"`
/// `"void (*)(const char *)"` -> handled cleanly by finding the top-level `(`.
fn extractReturnType(fn_qual_type: []const u8) []const u8 {
    const lparen = std.mem.findScalar(u8, fn_qual_type, '(') orelse return "void";
    return std.mem.trim(u8, fn_qual_type[0..lparen], " ");
}

fn getArgTypeQualType(node: std.json.Value) []const u8 {
    const obj = ClangAst.getObj(node) orelse return "";
    const at = obj.get("argType") orelse return "";
    return switch (at) {
        .string => |s| s,
        .object => ClangAst.getStr(at, "qualType") orelse "",
        else => "",
    };
}

fn findCompoundStmt(node: std.json.Value) ?std.json.Value {
    for (ClangAst.getInner(node)) |c| {
        if (std.mem.eql(u8, ClangAst.getKind(c), "CompoundStmt")) return c;
    }
    return null;
}

fn hasCompoundStmt(node: std.json.Value) bool {
    return findCompoundStmt(node) != null;
}

fn hasTemplateArgs(node: std.json.Value) bool {
    for (ClangAst.getInner(node)) |c| {
        if (std.mem.eql(u8, ClangAst.getKind(c), "TemplateArgument")) return true;
    }
    return false;
}

fn subtreeUsesThis(node: std.json.Value) bool {
    if (std.mem.eql(u8, ClangAst.getKind(node), "CXXThisExpr")) return true;
    for (ClangAst.getInner(node)) |c| {
        if (subtreeUsesThis(c)) return true;
    }
    return false;
}

fn unwrapCastsAndParens(node: std.json.Value) std.json.Value {
    var cur = node;
    while (true) {
        const k = ClangAst.getKind(cur);
        if (std.mem.eql(u8, k, "ImplicitCastExpr") or
            std.mem.eql(u8, k, "ParenExpr") or
            std.mem.eql(u8, k, "ExprWithCleanups") or
            std.mem.eql(u8, k, "MaterializeTemporaryExpr"))
        {
            const inner = ClangAst.getInner(cur);
            if (inner.len > 0) {
                cur = inner[0];
                continue;
            }
        }
        return cur;
    }
}

fn isBaseConstCast(member_expr: std.json.Value) bool {
    const inner = ClangAst.getInner(member_expr);
    if (inner.len == 0) return false;
    const base = inner[0];
    if (std.mem.eql(u8, ClangAst.getKind(base), "ImplicitCastExpr")) {
        return std.mem.startsWith(u8, ClangAst.getQualType(base), "const ");
    }
    return std.mem.startsWith(u8, ClangAst.getQualType(base), "const ");
}

fn isArgConstRef(arg: std.json.Value) bool {
    return std.mem.startsWith(u8, ClangAst.getQualType(arg), "const ");
}

fn isCopyOrMoveCtor(ctor_ty: []const u8, constructed_qt: []const u8) bool {
    const lp = std.mem.findScalar(u8, ctor_ty, '(') orelse return false;
    const rp = std.mem.findScalarLast(u8, ctor_ty, ')') orelse return false;
    if (rp <= lp) return false;
    const params = std.mem.trim(u8, ctor_ty[lp + 1 .. rp], " ");
    if (std.mem.findScalar(u8, params, ',') != null) return false;
    if (!std.mem.endsWith(u8, params, "&")) return false;
    // Strip qualifiers and compare tail with constructed type name
    var p = std.mem.trimEnd(u8, params, " &");
    if (std.mem.startsWith(u8, p, "const ")) p = std.mem.trimStart(u8, p["const ".len..], " ");
    const base_name = if (std.mem.findLast(u8, constructed_qt, "::")) |sep|
        constructed_qt[sep + 2 ..]
    else
        constructed_qt;
    return std.mem.eql(u8, p, constructed_qt) or std.mem.eql(u8, p, base_name);
}

fn ctorParamIsRef(ctor_ty: []const u8, idx: usize) bool {
    const lp = std.mem.findScalar(u8, ctor_ty, '(') orelse return false;
    const rp = std.mem.findScalarLast(u8, ctor_ty, ')') orelse return false;
    if (rp <= lp) return false;
    const params = ctor_ty[lp + 1 .. rp];
    var it = std.mem.splitScalar(u8, params, ',');
    var cur: usize = 0;
    while (it.next()) |p| : (cur += 1) {
        if (cur == idx) return isReferenceType(p);
    }
    return false;
}

fn isNumericLiteral(node: std.json.Value) bool {
    const k = ClangAst.getKind(node);
    return std.mem.eql(u8, k, "IntegerLiteral") or std.mem.eql(u8, k, "FloatingLiteral");
}

fn exprIsDeclRef(node: std.json.Value, target_id: []const u8) bool {
    const u = unwrapCastsAndParens(node);
    if (!std.mem.eql(u8, ClangAst.getKind(u), "DeclRefExpr")) return false;
    const rd = ClangAst.getRefDecl(u) orelse return false;
    return std.mem.eql(u8, ClangAst.getId(rd), target_id);
}

fn findCalleeRefId(callee_expr: std.json.Value) ?[]const u8 {
    const u = unwrapCastsAndParens(callee_expr);
    if (std.mem.eql(u8, ClangAst.getKind(u), "DeclRefExpr")) {
        if (ClangAst.getRefDecl(u)) |rd| return ClangAst.getId(rd);
    }
    return null;
}

fn findCalleeName(callee_expr: std.json.Value) ?[]const u8 {
    const u = unwrapCastsAndParens(callee_expr);
    if (std.mem.eql(u8, ClangAst.getKind(u), "DeclRefExpr")) {
        if (ClangAst.getRefDecl(u)) |rd| return ClangAst.getStr(rd, "name");
    }
    return null;
}

/// Converts C++ PascalCase / UPPER_CASE enum enumerators (`Ok`, `InvalidArg`,
/// `ERR_TIMEOUT`) into idiomatic lowercase Zig `snake_case` tags.
fn toZigEnumTag(arena: Allocator, name: []const u8) ![]const u8 {
    var buf: std.ArrayList(u8) = .empty;
    for (name, 0..) |ch, idx| {
        if (std.ascii.isUpper(ch)) {
            if (idx > 0 and !std.ascii.isUpper(name[idx - 1]) and name[idx - 1] != '_') {
                try buf.append(arena, '_');
            }
            try buf.append(arena, std.ascii.toLower(ch));
        } else {
            try buf.append(arena, ch);
        }
    }
    return try buf.toOwnedSlice(arena);
}

fn escapeZigIdent(name: []const u8) []const u8 {
    const keywords = .{
        "addrspace", "align",    "allowzero", "and",       "anyframe",    "anytype",     "asm",
        "break",     "callconv", "catch",     "comptime",  "const",       "continue",    "defer",
        "else",      "enum",     "errdefer",  "error",     "export",      "extern",      "false",
        "fn",        "for",      "if",        "inline",    "linksection", "noalias",     "noinline",
        "nosuspend", "null",     "opaque",    "or",        "orelse",      "packed",      "pub",
        "resume",    "return",   "struct",    "suspend",   "switch",      "test",        "threadlocal",
        "true",      "try",      "type",      "undefined", "union",       "unreachable", "var",
        "volatile",  "while",
    };
    inline for (keywords) |kw| {
        if (std.mem.eql(u8, name, kw)) return "@\"" ++ kw ++ "\"";
    }
    return name;
}
