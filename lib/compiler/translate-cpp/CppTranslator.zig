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
const Io = std.Io;
const ClangAst = @import("ClangAst.zig");
const Comments = @import("Comments.zig");

pub const TranslateOptions = struct {
    /// Emit `// TODO(...)` comments for unsupported C++ constructs (exceptions,
    /// etc.) rather than aborting translation.
    emit_todos: bool = true,
    /// Format output using `std.zig.Ast.renderAlloc` when parse succeeds.
    format_output: bool = true,
    /// Optional Io handle used to read original C++ source files for comment
    /// preservation. When null, source files are not read from disk.
    io: ?Io = null,
    /// Preserve leading C++ doc comments (`///`, `/** ... */`, `/*! ... */`)
    /// and regular comments (`//`, `/* ... */`) from user source files.
    preserve_comments: bool = true,
    /// Origin file paths parallel to `decls` (populated automatically by
    /// `translateJson` from `ClangAst.ParsedDecls.decl_files`).
    decl_files: []const ?[]const u8 = &.{},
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
        .comments = .{
            .arena = scratch,
            .io = options.io,
        },
    };

    try translator.indexTopLevel(decls, options.decl_files);
    try translator.emitTopLevelDecls(decls, options.decl_files);

    // Assemble final source with lazy `const std = @import("std");` and only
    // the exact external C declarations actually referenced by user code.
    var final_out: std.ArrayList(u8) = .empty;
    try final_out.appendSlice(scratch, "// Translated from C++20 to idiomatic Zig by zest translate-cpp.\n");
    if (translator.uses_std) {
        try final_out.appendSlice(scratch, "const std = @import(\"std\");\n\n");
    }
    try translator.emitAutoExterns(&final_out);
    try final_out.appendSlice(scratch, translator.out.items);

    const raw_source = try final_out.toOwnedSlice(scratch);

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
    var opts = options;
    opts.decl_files = parsed.decl_files;
    return translateDecls(allocator, parsed.decls, opts);
}

const EnumConstInfo = struct {
    enum_name: []const u8,
    variant_name: []const u8,
};

const VTableMethodInfo = struct {
    decl_id: []const u8,
    raw_name: []const u8,
    zig_name: []const u8,
    decl_node: std.json.Value,
    is_const: bool,
    ret_qt: []const u8,
    param_ids: []const []const u8,
    param_names: []const []const u8,
    param_qts: []const []const u8,
};

const VTableInterfaceInfo = struct {
    name: []const u8,
    methods: []const VTableMethodInfo,
    /// True when every virtual method on this interface is `const`-qualified,
    /// allowing `ptr: *const anyopaque` and `asX(self: *const Self)`.
    all_const: bool,
};

const LambdaCapture = struct {
    outer_var_id: []const u8,
    field_name: []const u8,
    is_ref: bool,
};

const AutoExternFn = struct {
    name: []const u8,
    qual_type: []const u8,
};

const AutoExternVar = struct {
    name: []const u8,
    qual_type: []const u8,
};

const CppTranslator = struct {
    arena: Allocator,
    options: TranslateOptions,
    comments: Comments.SourceComments,
    out: std.ArrayList(u8) = .empty,

    /// Set true lazily whenever generated Zig references `std.` (e.g.
    /// `std.heap.c_allocator`, `std.ArrayListUnmanaged`, `std.mem.*`).
    uses_std: bool = false,

    /// Active source file path during Pass 2 emission for comment extraction.
    current_source_file: ?[]const u8 = null,

    // --- Pass 1 Symbol Tables (flat maps keyed by Clang hex node ID) ---

    /// Every Clang node ID declared inside user translation unit files.
    /// Any `referencedDecl.id` absent from this set belongs to a skipped
    /// system/external header and is eligible for builtin lifting or auto-extern.
    user_decl_ids: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps Clang decl ID -> resolved source file path (especially important
    /// for out-of-line method definitions emitted inside a header's struct).
    decl_source_files: std.StringHashMapUnmanaged([]const u8) = .empty,

    /// Maps Clang decl ID -> emitted Zig identifier (handles overload,
    /// template, operator, and `std`-shadowing disambiguation).
    decl_zig_names: std.StringHashMapUnmanaged([]const u8) = .empty,

    /// Maps Clang decl ID -> namespace path slice where the decl lives (for
    /// relative qualification like `detail.double_it` from inside `geom`).
    decl_ns_paths: std.StringHashMapUnmanaged([]const []const u8) = .empty,

    /// Maps record name (and ID) -> true if it declares at least one explicit constructor.
    records_with_ctor: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps Clang record ID or canonical name -> true if it defines a destructor.
    records_with_dtor: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps record name / qualified name -> ordered field names for named
    /// Zig struct literals when lowering `InitListExpr`.
    record_field_names: std.StringHashMapUnmanaged([]const []const u8) = .empty,

    /// Maps abstract/polymorphic interface name (and ID) -> VTable schema.
    vtable_interfaces: std.StringHashMapUnmanaged(VTableInterfaceInfo) = .empty,

    /// Maps derived concrete record ID -> base interface name (single inheritance).
    derived_from_interface: std.StringHashMapUnmanaged([]const u8) = .empty,

    /// Maps in-class forward declaration ID (`previousDecl`) -> out-of-line def node.
    out_of_line_defs: std.StringHashMapUnmanaged(std.json.Value) = .empty,

    /// Maps function/method/ctor ID -> slice of booleans (true if param i is a C++ `&` ref).
    param_is_ref: std.StringHashMapUnmanaged([]const bool) = .empty,

    /// Maps function/method/ctor ID -> slice of `ParmVarDecl` IDs (for call-site
    /// `indexed_ptr` propagation to pure virtual / forward-declared parameters).
    fn_param_ids: std.StringHashMapUnmanaged([]const []const u8) = .empty,

    /// Maps function/method/ctor ID -> slice of booleans (true if param i is a raw pointer).
    fn_param_is_ptr: std.StringHashMapUnmanaged([]const bool) = .empty,

    /// Maps function/method/ctor ID -> slice of booleans (true if param i is a VTable interface).
    fn_param_is_vtable: std.StringHashMapUnmanaged([]const bool) = .empty,

    /// Maps variadic user function/method ID -> count of fixed params before `...`.
    variadic_fn_fixed_params: std.StringHashMapUnmanaged(usize) = .empty,

    /// Maps `CXXMethodDecl` ID -> true if it is an overloaded member operator.
    member_op_ids: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps `ParmVarDecl` / `VarDecl` ID -> true if its C++ type is a reference (`&`).
    ref_var_ids: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps `ParmVarDecl` / `VarDecl` ID -> true if its C++ type is an STL lifted
    /// slice/array type (`std::span`, `std::string_view`, `std::array`).
    stl_lifted_ids: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps `ParmVarDecl` / `VarDecl` ID -> true if its C++ type is `std::vector<T>`.
    stl_vector_ids: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps `ParmVarDecl` / `VarDecl` ID -> true if its C++ type is `std::optional<T>`.
    stl_optional_ids: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps `VarDecl` ID -> true if initialized via `new T[n]` (lowered to Zig `[]T`).
    new_array_var_ids: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps `VarDecl` ID -> true if initialized via `new T(...)` (lowered to Zig `*T`).
    new_single_var_ids: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps `VarDecl` ID -> true if initialized via `LambdaExpr` (omits `: Type`).
    lambda_var_ids: std.StringHashMapUnmanaged(void) = .empty,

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

    /// Tracks active lambda capture bindings while emitting a lambda body.
    lambda_captures: std.ArrayList(LambdaCapture) = .empty,

    /// Tracks current `CXXRecordDecl` name while emitting inside a struct.
    current_record: ?[]const u8 = null,

    /// Whether we are emitting inside a constructor body (turns `this->` into `self.`).
    in_ctor_body: bool = false,

    /// Auto-captured external C symbols referenced by user code (emitted minimally).
    auto_extern_fns_seen: std.StringHashMapUnmanaged(void) = .empty,
    auto_extern_fns_list: std.ArrayList(AutoExternFn) = .empty,
    auto_extern_vars_seen: std.StringHashMapUnmanaged(void) = .empty,
    auto_extern_vars_list: std.ArrayList(AutoExternVar) = .empty,
    opaque_c_types_seen: std.StringHashMapUnmanaged(void) = .empty,
    opaque_c_types_list: std.ArrayList([]const u8) = .empty,

    /// Maps `TypedefDecl` ID -> void when its underlying anonymous struct/enum
    /// already adopted the typedef's name (so we skip emitting `pub const T = T;`).
    anonymous_typedef_targets: std.StringHashMapUnmanaged(void) = .empty,

    /// Set of top-level global variable/constant names (plus `"std"`), used to
    /// rename shadowing parameters/locals (`std` -> `std_val`, `subst_pen` -> `subst_pen_val`).
    top_level_global_names: std.StringHashMapUnmanaged(void) = .empty,
    /// Clang IDs of top-level global `VarDecl`s (exempt from shadowing rename).
    top_level_var_ids: std.StringHashMapUnmanaged(void) = .empty,

    /// Set of top-level user type names (used to avoid emitting redundant opaque
    /// placeholders for types already defined in user code).
    user_type_names: std.StringHashMapUnmanaged(void) = .empty,

    // -----------------------------------------------------------------------
    // Pass 1: Indexing
    // -----------------------------------------------------------------------

    fn indexTopLevel(
        self: *CppTranslator,
        decls: []const std.json.Value,
        decl_files: []const ?[]const u8,
    ) !void {
        // Pre-populate top-level global names (always reserving `"std"`) so
        // parameters and locals never trigger Zig's declaration-shadowing error.
        try self.top_level_global_names.put(self.arena, "std", {});
        for (decls) |decl| {
            if (!ClangAst.getBool(decl, "isImplicit") and std.mem.eql(u8, ClangAst.getKind(decl), "VarDecl")) {
                if (ClangAst.getStr(decl, "name")) |gname| {
                    try self.top_level_global_names.put(self.arena, gname, {});
                    try self.top_level_var_ids.put(self.arena, ClangAst.getId(decl), {});
                }
            }
        }

        var scope_counts: std.StringHashMapUnmanaged(usize) = .empty;
        for (decls, 0..) |decl, idx| {
            const prev_file = self.current_source_file;
            if (idx < decl_files.len) {
                if (decl_files[idx]) |f| self.current_source_file = f;
            }
            defer self.current_source_file = prev_file;
            try self.indexDecl(decl, &scope_counts, null);
        }
        // Resolve derived-from-interface relationships now that all records are indexed.
        for (decls) |decl| {
            try self.indexDerivedInterfaces(decl);
        }
        // Re-index params of functions/methods that take VTable interfaces so
        // `ref_var_ids` does NOT mark `const Shape&` as a pointer ref!
        for (decls) |decl| {
            try self.refineVTableParams(decl);
        }
        // Two usage passes propagate `indexed_ptr_ids` across call chains
        // (e.g. `TRON::tron(w)` -> `function::fun(w)` and `trcg(g,s,r)` -> `Hv(d,Hd)`).
        for (0..2) |_| {
            for (decls) |decl| {
                try self.analyzeUsage(decl);
            }
            try self.syncDerivedInterfaceParamPtrs(decls);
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

        const prev_file = self.current_source_file;
        if (ClangAst.getNodeFile(node)) |nf| {
            if (!ClangAst.isSystemHeader(nf)) self.current_source_file = nf;
        }
        defer self.current_source_file = prev_file;

        const node_id = ClangAst.getId(node);
        if (node_id.len > 0) {
            try self.user_decl_ids.put(self.arena, node_id, {});
            if (self.current_source_file) |sf| {
                try self.decl_source_files.put(self.arena, node_id, sf);
            }
        }

        if (std.mem.eql(u8, kind, "NamespaceDecl") or std.mem.eql(u8, kind, "LinkageSpecDecl")) {
            const ns_name = ClangAst.getStr(node, "name");
            if (ns_name) |n| {
                // Skip mock `namespace std` blocks so lifted STL decls are not
                // treated as user-defined functions/types.
                if (std.mem.eql(u8, n, "std")) return;
                try self.ns_stack.append(self.arena, n);
            }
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
            const eid = ClangAst.getId(node);
            const enum_name = ClangAst.getStr(node, "name") orelse "";
            if (enum_name.len > 0) {
                try self.user_type_names.put(self.arena, enum_name, {});
                if (eid.len > 0) try self.decl_zig_names.put(self.arena, eid, enum_name);
            }
            for (ClangAst.getInner(node)) |child| {
                if (std.mem.eql(u8, ClangAst.getKind(child), "EnumConstantDecl")) {
                    const cid = ClangAst.getId(child);
                    try self.user_decl_ids.put(self.arena, cid, {});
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

        if (std.mem.eql(u8, kind, "TypeAliasDecl") or std.mem.eql(u8, kind, "TypedefDecl")) {
            if (ClangAst.getStr(node, "name")) |tname| {
                try self.user_type_names.put(self.arena, tname, {});
                // Handle C-style `typedef struct { ... } Name;` and `typedef enum { ... } Name;`
                // by assigning the typedef's name to the underlying anonymous record/enum ID.
                if (findTypedefTargetDeclId(node)) |target_id| {
                    if (!self.decl_zig_names.contains(target_id)) {
                        try self.decl_zig_names.put(self.arena, target_id, tname);
                        try self.anonymous_typedef_targets.put(self.arena, ClangAst.getId(node), {});
                    }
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
            try self.user_type_names.put(self.arena, rec_name, {});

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
            var field_names: std.ArrayList([]const u8) = .empty;
            var virtual_methods: std.ArrayList(VTableMethodInfo) = .empty;
            var all_virtual_const = true;

            for (ClangAst.getInner(node)) |child| {
                const ck = ClangAst.getKind(child);
                if (std.mem.eql(u8, ck, "FieldDecl")) {
                    if (ClangAst.getStr(child, "name")) |fnm| {
                        try field_names.append(self.arena, fnm);
                    }
                    const fid = ClangAst.getId(child);
                    if (fid.len > 0) try self.user_decl_ids.put(self.arena, fid, {});
                }
                try self.indexDecl(child, &member_counts, rec_name);

                if (std.mem.eql(u8, ck, "CXXMethodDecl") and !ClangAst.getBool(child, "isImplicit")) {
                    if (ClangAst.getBool(child, "virtual") or ClangAst.getBool(child, "pure")) {
                        const mid = ClangAst.getId(child);
                        const mqt = ClangAst.getQualType(child);
                        const is_c = std.mem.endsWith(u8, std.mem.trimEnd(u8, mqt, " "), "const");
                        if (!is_c) all_virtual_const = false;
                        const raw_mname = ClangAst.getStr(child, "name") orelse "";
                        const zig_mname = self.decl_zig_names.get(mid) orelse raw_mname;

                        var pids: std.ArrayList([]const u8) = .empty;
                        var pnames: std.ArrayList([]const u8) = .empty;
                        var pqts: std.ArrayList([]const u8) = .empty;
                        var pcount: usize = 0;
                        for (ClangAst.getInner(child)) |p| {
                            if (!std.mem.eql(u8, ClangAst.getKind(p), "ParmVarDecl")) continue;
                            try pids.append(self.arena, ClangAst.getId(p));
                            const raw_pn = ClangAst.getStr(p, "name");
                            const pn = if (raw_pn != null and raw_pn.?.len > 0)
                                raw_pn.?
                            else
                                try self.arena.print("arg{d}", .{pcount});
                            try pnames.append(self.arena, pn);
                            try pqts.append(self.arena, ClangAst.getQualType(p));
                            pcount += 1;
                        }
                        try virtual_methods.append(self.arena, .{
                            .decl_id = mid,
                            .raw_name = raw_mname,
                            .zig_name = zig_mname,
                            .decl_node = child,
                            .is_const = is_c,
                            .ret_qt = extractReturnType(mqt),
                            .param_ids = try pids.toOwnedSlice(self.arena),
                            .param_names = try pnames.toOwnedSlice(self.arena),
                            .param_qts = try pqts.toOwnedSlice(self.arena),
                        });
                    }
                }
            }

            if (field_names.items.len > 0) {
                const fn_slice = try field_names.toOwnedSlice(self.arena);
                try self.record_field_names.put(self.arena, rec_name, fn_slice);
                if (self.ns_stack.items.len > 0) {
                    const qual = try self.qualifyWithCurrentNs(rec_name);
                    try self.record_field_names.put(self.arena, qual, fn_slice);
                }
            }

            // Register pure abstract/polymorphic interface classes (no fields +
            // at least one virtual/pure method) as idiomatic Zig VTable interfaces!
            if (ClangAst.getBool(node, "completeDefinition") and
                field_names.items.len == 0 and
                virtual_methods.items.len > 0 and
                ClangAst.getBases(node).len == 0 and
                (ClangAst.isAbstractRecord(node) or ClangAst.isPolymorphicRecord(node)))
            {
                const info: VTableInterfaceInfo = .{
                    .name = rec_name,
                    .methods = try virtual_methods.toOwnedSlice(self.arena),
                    .all_const = all_virtual_const,
                };
                try self.vtable_interfaces.put(self.arena, rec_name, info);
                if (rec_id.len > 0) try self.vtable_interfaces.put(self.arena, rec_id, info);
                if (self.ns_stack.items.len > 0) {
                    const qual = try self.qualifyWithCurrentNs(rec_name);
                    try self.vtable_interfaces.put(self.arena, qual, info);
                }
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
                        try self.user_decl_ids.put(self.arena, cid, {});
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
                const id = ClangAst.getId(node);
                if (self.param_is_ref.get(id)) |flags| try self.param_is_ref.put(self.arena, prev_id, flags);
                if (self.fn_param_ids.get(id)) |pids| try self.fn_param_ids.put(self.arena, prev_id, pids);
                if (self.fn_param_is_ptr.get(id)) |pptr| try self.fn_param_is_ptr.put(self.arena, prev_id, pptr);
                return;
            }
            const zig_name = try nextDisambiguatedName(self.arena, scope_counts, "init");
            try self.decl_zig_names.put(self.arena, ClangAst.getId(node), zig_name);
            if (owner_record_name) |rn| {
                try self.records_with_ctor.put(self.arena, rn, {});
                if (self.ns_stack.items.len > 0) {
                    const qn = try self.qualifyWithCurrentNs(rn);
                    try self.records_with_ctor.put(self.arena, qn, {});
                }
            }
            try self.indexParams(node);
            return;
        }

        if (std.mem.eql(u8, kind, "CXXMethodDecl")) {
            const qual_type = ClangAst.getQualType(node);
            const is_const = std.mem.endsWith(u8, std.mem.trimEnd(u8, qual_type, " "), "const");
            const id = ClangAst.getId(node);
            if (is_const) try self.method_is_const.put(self.arena, id, {});

            const raw_name = ClangAst.getStr(node, "name") orelse "";
            const is_op = mapCppOperatorName(raw_name) != null;
            if (is_op) try self.member_op_ids.put(self.arena, id, {});

            if (ClangAst.getStr(node, "previousDecl")) |prev_id| {
                try self.out_of_line_defs.put(self.arena, prev_id, node);
                if (is_const) try self.method_is_const.put(self.arena, prev_id, {});
                if (is_op) try self.member_op_ids.put(self.arena, prev_id, {});
                try self.indexParams(node);
                if (self.param_is_ref.get(id)) |flags| try self.param_is_ref.put(self.arena, prev_id, flags);
                if (self.fn_param_ids.get(id)) |pids| try self.fn_param_ids.put(self.arena, prev_id, pids);
                if (self.fn_param_is_ptr.get(id)) |pptr| try self.fn_param_is_ptr.put(self.arena, prev_id, pptr);
                if (self.variadic_fn_fixed_params.get(id)) |fc| try self.variadic_fn_fixed_params.put(self.arena, prev_id, fc);
                if (self.decl_zig_names.get(prev_id)) |zn| {
                    try self.decl_zig_names.put(self.arena, id, zn);
                }
                return;
            }
            if (raw_name.len == 0) return;
            const mapped_base = mapCppOperatorName(raw_name) orelse raw_name;
            const zig_name = try nextDisambiguatedName(self.arena, scope_counts, mapped_base);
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
                if (self.param_is_ref.get(id)) |flags| try self.param_is_ref.put(self.arena, prev_id, flags);
                if (self.fn_param_ids.get(id)) |pids| try self.fn_param_ids.put(self.arena, prev_id, pids);
                if (self.fn_param_is_ptr.get(id)) |pptr| try self.fn_param_is_ptr.put(self.arena, prev_id, pptr);
                if (self.variadic_fn_fixed_params.get(id)) |fc| try self.variadic_fn_fixed_params.put(self.arena, prev_id, fc);
                return;
            }
            const raw_name = ClangAst.getStr(node, "name") orelse return;
            const mapped_base = mapCppOperatorName(raw_name) orelse raw_name;
            const zig_name = try nextDisambiguatedName(self.arena, scope_counts, mapped_base);
            try self.decl_zig_names.put(self.arena, id, zig_name);
            try self.recordDeclNs(id);
            try self.indexParams(node);
            return;
        }
    }

    fn indexDerivedInterfaces(self: *CppTranslator, node: std.json.Value) !void {
        const kind = ClangAst.getKind(node);
        if (ClangAst.getBool(node, "isImplicit")) return;
        if (std.mem.eql(u8, kind, "NamespaceDecl") and std.mem.eql(u8, ClangAst.getStr(node, "name") orelse "", "std")) return;

        if (std.mem.eql(u8, kind, "CXXRecordDecl")) {
            const bases = ClangAst.getBases(node);
            for (bases) |b| {
                const bty = ClangAst.getQualType(b);
                const clean_base = stripTypeQualifiers(bty);
                if (self.vtable_interfaces.contains(clean_base)) {
                    try self.derived_from_interface.put(self.arena, ClangAst.getId(node), clean_base);
                    break;
                }
            }
        }
        for (ClangAst.getInner(node)) |c| {
            try self.indexDerivedInterfaces(c);
        }
    }

    /// Removes VTable-interface reference parameters (`const Shape&`) from
    /// `ref_var_ids` and records `fn_param_is_vtable`, because Zig VTable
    /// interfaces are passed by value (`Shape`) rather than `*const Shape`.
    fn refineVTableParams(self: *CppTranslator, node: std.json.Value) !void {
        const kind = ClangAst.getKind(node);
        if (ClangAst.getBool(node, "isImplicit")) return;
        if (std.mem.eql(u8, kind, "NamespaceDecl") and std.mem.eql(u8, ClangAst.getStr(node, "name") orelse "", "std")) return;

        if (std.mem.eql(u8, kind, "FunctionDecl") or
            std.mem.eql(u8, kind, "CXXMethodDecl") or
            std.mem.eql(u8, kind, "CXXConstructorDecl"))
        {
            var vt_flags: std.ArrayList(bool) = .empty;
            for (ClangAst.getInner(node)) |child| {
                if (!std.mem.eql(u8, ClangAst.getKind(child), "ParmVarDecl")) continue;
                const qt = ClangAst.getQualType(child);
                const is_vt = self.isVTableInterfaceRefOrPtr(qt);
                try vt_flags.append(self.arena, is_vt);
                if (is_vt) {
                    _ = self.ref_var_ids.remove(ClangAst.getId(child));
                }
            }
            const slice = try vt_flags.toOwnedSlice(self.arena);
            const id = ClangAst.getId(node);
            try self.fn_param_is_vtable.put(self.arena, id, slice);
            if (ClangAst.getStr(node, "previousDecl")) |prev_id| {
                try self.fn_param_is_vtable.put(self.arena, prev_id, slice);
            }
        }
        for (ClangAst.getInner(node)) |c| {
            try self.refineVTableParams(c);
        }
    }

    /// Keeps `indexed_ptr_ids` consistent between VTable interface methods and
    /// concrete overriding methods in derived classes.
    fn syncDerivedInterfaceParamPtrs(self: *CppTranslator, decls: []const std.json.Value) !void {
        for (decls) |decl| {
            try self.syncDerivedNode(decl);
        }
    }

    fn syncDerivedNode(self: *CppTranslator, node: std.json.Value) !void {
        const kind = ClangAst.getKind(node);
        if (ClangAst.getBool(node, "isImplicit")) return;
        if (std.mem.eql(u8, kind, "CXXRecordDecl")) {
            if (self.derived_from_interface.get(ClangAst.getId(node))) |base_name| {
                if (self.vtable_interfaces.get(base_name)) |iface| {
                    for (ClangAst.getInner(node)) |child| {
                        if (!std.mem.eql(u8, ClangAst.getKind(child), "CXXMethodDecl")) continue;
                        const mname = ClangAst.getStr(child, "name") orelse continue;
                        const def = self.out_of_line_defs.get(ClangAst.getId(child)) orelse child;
                        const derived_pids = self.fn_param_ids.get(ClangAst.getId(def)) orelse
                            self.fn_param_ids.get(ClangAst.getId(child)) orelse continue;
                        for (iface.methods) |vm| {
                            if (!std.mem.eql(u8, vm.raw_name, mname)) continue;
                            const count = @min(vm.param_ids.len, derived_pids.len);
                            for (0..count) |pi| {
                                if (self.indexed_ptr_ids.contains(vm.param_ids[pi]) or
                                    self.indexed_ptr_ids.contains(derived_pids[pi]))
                                {
                                    try self.indexed_ptr_ids.put(self.arena, vm.param_ids[pi], {});
                                    try self.indexed_ptr_ids.put(self.arena, derived_pids[pi], {});
                                }
                            }
                        }
                    }
                }
            }
        }
        for (ClangAst.getInner(node)) |c| {
            try self.syncDerivedNode(c);
        }
    }

    fn indexParams(self: *CppTranslator, fn_node: std.json.Value) !void {
        var ref_flags: std.ArrayList(bool) = .empty;
        var ptr_flags: std.ArrayList(bool) = .empty;
        var param_ids: std.ArrayList([]const u8) = .empty;
        var count: usize = 0;

        for (ClangAst.getInner(fn_node)) |child| {
            if (std.mem.eql(u8, ClangAst.getKind(child), "ParmVarDecl")) {
                const qt = ClangAst.getQualType(child);
                const is_ref = isReferenceType(qt);
                const is_ptr = isPointerType(qt);
                const pid = ClangAst.getId(child);
                try self.user_decl_ids.put(self.arena, pid, {});
                try ref_flags.append(self.arena, is_ref);
                try ptr_flags.append(self.arena, is_ptr);
                try param_ids.append(self.arena, pid);

                if (ClangAst.getStr(child, "name")) |pname| {
                    if (self.top_level_global_names.contains(pname)) {
                        const renamed = try self.arena.print("{s}_val", .{pname});
                        try self.decl_zig_names.put(self.arena, pid, renamed);
                    }
                }
                if (is_ref) try self.ref_var_ids.put(self.arena, pid, {});
                if (isStlLiftedType(qt)) try self.stl_lifted_ids.put(self.arena, pid, {});
                if (isStlVectorType(qt)) try self.stl_vector_ids.put(self.arena, pid, {});
                if (isStlOptionalType(qt)) try self.stl_optional_ids.put(self.arena, pid, {});
                count += 1;
            }
        }
        const fn_id = ClangAst.getId(fn_node);
        try self.param_is_ref.put(self.arena, fn_id, try ref_flags.toOwnedSlice(self.arena));
        try self.fn_param_is_ptr.put(self.arena, fn_id, try ptr_flags.toOwnedSlice(self.arena));
        try self.fn_param_ids.put(self.arena, fn_id, try param_ids.toOwnedSlice(self.arena));
        if (ClangAst.getBool(fn_node, "variadic")) {
            try self.variadic_fn_fixed_params.put(self.arena, fn_id, count);
        }
    }

    /// Walks all expressions/statements to determine:
    /// - which local `VarDecl`s are mutated (so non-mutated locals emit `const`)
    /// - which pointer decls are subscripted / pointer-arithmetic'd (`[*]T` vs `?*T`)
    /// - which local `VarDecl`s are `new[]` slices, `new` singletons, lambdas,
    ///   `std::vector`, `std::optional`, or C++ references
    /// - local variables named `std` (renamed to `std_val` to avoid shadowing `@import("std")`)
    fn analyzeUsage(self: *CppTranslator, node: std.json.Value) !void {
        const kind = ClangAst.getKind(node);
        const inner = ClangAst.getInner(node);

        if (std.mem.eql(u8, kind, "NamespaceDecl") and
            std.mem.eql(u8, ClangAst.getStr(node, "name") orelse "", "std"))
        {
            return;
        }

        if (std.mem.eql(u8, kind, "VarDecl")) {
            const vid = ClangAst.getId(node);
            const qt = ClangAst.getQualType(node);
            if (vid.len > 0) try self.user_decl_ids.put(self.arena, vid, {});
            if (!self.top_level_var_ids.contains(vid)) {
                if (ClangAst.getStr(node, "name")) |vname| {
                    if (self.top_level_global_names.contains(vname)) {
                        const renamed = try self.arena.print("{s}_val", .{vname});
                        try self.decl_zig_names.put(self.arena, vid, renamed);
                    }
                }
            }
            if (isReferenceType(qt) and !self.isVTableInterfaceRefOrPtr(qt)) {
                try self.ref_var_ids.put(self.arena, vid, {});
            }
            if (isStlLiftedType(qt)) try self.stl_lifted_ids.put(self.arena, vid, {});
            if (isStlVectorType(qt)) {
                try self.stl_vector_ids.put(self.arena, vid, {});
                if (!isPointerType(qt) and !isReferenceType(qt)) {
                    try self.mutated_var_ids.put(self.arena, vid, {});
                }
            }
            if (isStlOptionalType(qt)) try self.stl_optional_ids.put(self.arena, vid, {});
            if (std.mem.startsWith(u8, qt, "(lambda at ")) {
                try self.lambda_var_ids.put(self.arena, vid, {});
            }

            if (inner.len == 0) {
                // Uninitialized local (`var x: T = undefined;`) must be `var`.
                try self.mutated_var_ids.put(self.arena, vid, {});
            } else {
                const init_unwrapped = unwrapCastsAndParens(inner[0]);
                const init_kind = ClangAst.getKind(init_unwrapped);
                if (std.mem.eql(u8, init_kind, "CXXNewExpr")) {
                    if (ClangAst.getBool(init_unwrapped, "isArray")) {
                        try self.new_array_var_ids.put(self.arena, vid, {});
                        try self.indexed_ptr_ids.put(self.arena, vid, {});
                    } else {
                        try self.new_single_var_ids.put(self.arena, vid, {});
                    }
                } else if (std.mem.eql(u8, init_kind, "LambdaExpr")) {
                    try self.lambda_var_ids.put(self.arena, vid, {});
                }
            }
            if (!isPointerType(qt) and !isReferenceType(qt) and
                !isStlLiftedType(qt) and !isStlVectorType(qt) and !isStlOptionalType(qt) and
                self.typeHasDestructor(qt))
            {
                // RAII `defer x.deinit()` requires `var x` for `*Self`.
                try self.mutated_var_ids.put(self.arena, vid, {});
            }
        } else if (std.mem.eql(u8, kind, "ImplicitCastExpr")) {
            const cast_kind = ClangAst.getStr(node, "castKind") orelse "";
            if ((std.mem.eql(u8, cast_kind, "DerivedToBase") or
                std.mem.eql(u8, cast_kind, "UncheckedDerivedToBase")) and inner.len >= 1)
            {
                const base_clean = stripTypeQualifiers(ClangAst.getQualType(node));
                if (self.vtable_interfaces.get(base_clean)) |iface| {
                    if (!iface.all_const) {
                        var target = unwrapCastsAndParens(inner[0]);
                        if (std.mem.eql(u8, ClangAst.getKind(target), "UnaryOperator") and
                            std.mem.eql(u8, ClangAst.getStr(target, "opcode") orelse "", "&"))
                        {
                            const u_in = ClangAst.getInner(target);
                            if (u_in.len >= 1) target = u_in[0];
                        }
                        try self.markExprMutated(target);
                    }
                }
            }
        } else if (std.mem.eql(u8, kind, "LambdaExpr")) {
            // Mark any by-ref captured variable as mutated so Zig emits `var`.
            if (inner.len >= 2 and std.mem.eql(u8, ClangAst.getKind(inner[0]), "CXXRecordDecl")) {
                var field_idx: usize = 0;
                const cap_exprs = inner[1 .. inner.len - 1];
                for (ClangAst.getInner(inner[0])) |m| {
                    if (!std.mem.eql(u8, ClangAst.getKind(m), "FieldDecl")) continue;
                    if (field_idx < cap_exprs.len) {
                        const fqt = ClangAst.getQualType(m);
                        if (isReferenceType(fqt) and !std.mem.startsWith(u8, fqt, "const ")) {
                            try self.markExprMutated(cap_exprs[field_idx]);
                        }
                    }
                    field_idx += 1;
                }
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
                if (self.param_is_ref.get(mdecl_id)) |ref_flags| {
                    for (inner[1..], 0..) |arg, idx| {
                        if (idx < ref_flags.len and ref_flags[idx] and !isArgConstRef(arg)) {
                            try self.markExprMutated(arg);
                        }
                    }
                }
                // Propagate `indexed_ptr_ids` from call arguments to callee params
                // (e.g. `fun_obj->fun(w)`, `fun_obj->Hv(d, Hd)` -> `[*]f64`).
                if (self.fn_param_ids.get(mdecl_id)) |pids| {
                    for (inner[1..], 0..) |arg, idx| {
                        if (idx < pids.len and self.isExprIndexedOrArrayPtr(arg)) {
                            try self.indexed_ptr_ids.put(self.arena, pids[idx], {});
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
                    if (self.fn_param_ids.get(cid)) |pids| {
                        for (inner[1..], 0..) |arg, idx| {
                            if (idx < pids.len and self.isExprIndexedOrArrayPtr(arg)) {
                                try self.indexed_ptr_ids.put(self.arena, pids[idx], {});
                            }
                        }
                    }
                }
            }
        } else if (std.mem.eql(u8, kind, "CXXOperatorCallExpr")) {
            if (inner.len >= 2) {
                if (findCalleeRefId(inner[0])) |cid| {
                    const is_mem = self.member_op_ids.contains(cid);
                    if (is_mem and !self.method_is_const.contains(cid)) {
                        try self.markExprMutated(inner[1]);
                    }
                    if (self.param_is_ref.get(cid)) |ref_flags| {
                        const arg_slice = if (is_mem) inner[2..] else inner[1..];
                        for (arg_slice, 0..) |arg, idx| {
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
            // Mutating `arr[i]` requires `var arr` ONLY for value arrays (`T[N]` /
            // `std::array`), NOT for pointers or slices (`T*` / `[]T` / `[*]T`).
            const sub = ClangAst.getInner(unwrapped);
            if (sub.len >= 1) {
                const base_qt = ClangAst.getQualType(unwrapCastsAndParens(sub[0]));
                if (!isPointerType(base_qt) and !self.isNewArrayExpr(sub[0])) {
                    try self.markExprMutated(sub[0]);
                }
            }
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

    fn emitTopLevelDecls(
        self: *CppTranslator,
        decls: []const std.json.Value,
        decl_files: []const ?[]const u8,
    ) anyerror!void {
        for (decls, 0..) |decl, idx| {
            const prev_file = self.current_source_file;
            if (idx < decl_files.len) {
                if (decl_files[idx]) |f| self.current_source_file = f;
            }
            defer self.current_source_file = prev_file;
            try self.emitDecl(decl, 0, null);
        }
    }

    fn emitAutoExterns(self: *CppTranslator, dst: *std.ArrayList(u8)) !void {
        const has_any = self.opaque_c_types_list.items.len > 0 or
            self.auto_extern_vars_list.items.len > 0 or
            self.auto_extern_fns_list.items.len > 0;
        if (!has_any) return;

        // Render extern vars and functions first so `translateExternType`
        // discovers and registers any opaque C types (e.g. `FILE`) before we
        // emit the `opaque {}` declarations ahead of them.
        var decls_buf: std.ArrayList(u8) = .empty;
        for (self.auto_extern_vars_list.items) |v| {
            const zig_ty = try self.translateExternType(v.qual_type);
            const line = try self.arena.print("extern \"c\" var {s}: {s};\n", .{ escapeZigIdent(v.name), zig_ty });
            try decls_buf.appendSlice(self.arena, line);
        }
        for (self.auto_extern_fns_list.items) |f| {
            try self.emitAutoExternFnSig(&decls_buf, f);
        }

        for (self.opaque_c_types_list.items) |tname| {
            const line = try self.arena.print("pub const {s} = opaque {{}};\n", .{escapeZigIdent(tname)});
            try dst.appendSlice(self.arena, line);
        }
        try dst.appendSlice(self.arena, decls_buf.items);
        try dst.append(self.arena, '\n');
    }

    fn emitAutoExternFnSig(self: *CppTranslator, dst: *std.ArrayList(u8), f: AutoExternFn) !void {
        const qt = stripNoexcept(f.qual_type);
        const ret_s = extractReturnType(qt);
        const ret_ty = try self.translateExternType(ret_s);

        const prefix = try self.arena.print("extern \"c\" fn {s}(", .{escapeZigIdent(f.name)});
        try dst.appendSlice(self.arena, prefix);

        if (std.mem.findScalar(u8, qt, '(')) |lp| {
            if (std.mem.findScalarLast(u8, qt, ')')) |rp| {
                if (rp > lp) {
                    const params_s = std.mem.trim(u8, qt[lp + 1 .. rp], " ");
                    if (params_s.len > 0 and !std.mem.eql(u8, params_s, "void")) {
                        var it = splitTopLevelCommas(params_s);
                        var first = true;
                        while (it.next()) |raw_p| {
                            const p = std.mem.trim(u8, raw_p, " \t");
                            if (p.len == 0) continue;
                            if (!first) try dst.appendSlice(self.arena, ", ");
                            first = false;
                            if (std.mem.eql(u8, p, "...")) {
                                try dst.appendSlice(self.arena, "...");
                            } else {
                                const pty = try self.translateExternType(p);
                                try dst.appendSlice(self.arena, pty);
                            }
                        }
                    }
                }
            }
        }

        const suffix = try self.arena.print(") {s};\n", .{ret_ty});
        try dst.appendSlice(self.arena, suffix);
    }

    fn emitNodeComments(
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

        const prev_file = self.current_source_file;
        if (ClangAst.getNodeFile(node)) |nf| {
            if (!ClangAst.isSystemHeader(nf)) self.current_source_file = nf;
        }
        defer self.current_source_file = prev_file;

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

        try self.emitNodeComments(node, indent, true);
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
                if (!hasCompoundStmt(child) and self.out_of_line_defs.contains(ClangAst.getId(child))) continue;
                try self.emitFunction(child, indent, is_extern_c);
            } else {
                try self.emitDecl(child, indent, null);
            }
        }
    }

    fn emitTypeAlias(self: *CppTranslator, node: std.json.Value, indent: usize) !void {
        if (self.anonymous_typedef_targets.contains(ClangAst.getId(node))) return;
        const name = ClangAst.getStr(node, "name") orelse return;
        const qt = ClangAst.getQualType(node);
        // Skip C `typedef struct Foo Foo;` self-aliases that would shadow a struct.
        const clean_qt = stripTypeQualifiers(qt);
        if (std.mem.eql(u8, clean_qt, name)) return;
        const zig_ty = try self.translateType(qt, false);
        try self.emitNodeComments(node, indent, true);
        try self.writeIndent(indent);
        try self.print("pub const {s} = {s};\n", .{ escapeZigIdent(name), zig_ty });
    }

    fn emitGlobalVar(self: *CppTranslator, node: std.json.Value, indent: usize) !void {
        const name = ClangAst.getStr(node, "name") orelse return;
        const qt = ClangAst.getQualType(node);
        const is_const = std.mem.startsWith(u8, qt, "const ");
        const zig_ty = try self.translateType(qt, self.indexed_ptr_ids.contains(ClangAst.getId(node)));
        const kw = if (is_const) "const" else "var";

        try self.emitNodeComments(node, indent, true);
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
        const eid = ClangAst.getId(node);
        const name = self.decl_zig_names.get(eid) orelse ClangAst.getStr(node, "name") orelse "AnonymousEnum";
        const underlying = if (ClangAst.getFixedUnderlyingType(node)) |ft|
            try self.translateType(ft, false)
        else
            "i32";

        try self.emitNodeComments(node, indent, true);
        try self.writeIndent(indent);
        try self.print("pub const {s} = enum({s}) {{\n", .{ escapeZigIdent(name), underlying });

        for (ClangAst.getInner(node)) |child| {
            if (!std.mem.eql(u8, ClangAst.getKind(child), "EnumConstantDecl")) continue;
            const raw_name = ClangAst.getStr(child, "name") orelse continue;
            const tag = try toZigEnumTag(self.arena, raw_name);

            try self.emitNodeComments(child, indent + 1, true);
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
                try self.emitNodeComments(node, indent, true);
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

        // Abstract/polymorphic interface classes lower directly to idiomatic
        // Zig fat-pointer VTable interfaces (matching `std.mem.Allocator`).
        if (!is_specialization) {
            if (self.vtable_interfaces.get(id)) |iface| {
                try self.emitVTableInterface(node, iface, indent);
                return;
            }
        }

        try self.emitNodeComments(node, indent, true);
        try self.writeIndent(indent);
        try self.print("pub const {s} = struct {{\n", .{escapeZigIdent(name)});
        try self.emitRecordMembers(node, indent + 1, name);
        try self.writeIndent(indent);
        try self.write("};\n\n");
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

        try self.emitNodeComments(node, indent, true);
        try self.writeIndent(indent);
        try self.print("pub const {s} = struct {{\n", .{escapeZigIdent(iface.name)});
        try self.writeIndent(indent + 1);
        try self.print("ptr: {s},\n", .{ctx_ptr_ty});
        try self.writeIndent(indent + 1);
        try self.write("vtable: *const VTable,\n\n");

        // Emit VTable struct with function pointers for every virtual method.
        try self.writeIndent(indent + 1);
        try self.write("pub const VTable = struct {\n");
        for (iface.methods) |m| {
            const ret_ty = try self.translateType(m.ret_qt, false);
            try self.writeIndent(indent + 2);
            try self.print("{s}: *const fn (ctx: {s}", .{ escapeZigIdent(m.zig_name), ctx_ptr_ty });
            for (m.param_ids, m.param_names, m.param_qts) |pid, pname, pqt| {
                const pty = try self.translateType(pqt, self.indexed_ptr_ids.contains(pid));
                try self.print(", {s}: {s}", .{ escapeZigIdent(pname), pty });
            }
            try self.print(") {s},\n", .{ret_ty});
        }
        try self.writeIndent(indent + 1);
        try self.write("};\n\n");

        // Emit type-safe forwarding methods on the interface value.
        for (iface.methods) |m| {
            const ret_ty = try self.translateType(m.ret_qt, false);
            try self.emitNodeComments(m.decl_node, indent + 1, true);
            try self.writeIndent(indent + 1);
            try self.print("pub fn {s}(self: {s}", .{ escapeZigIdent(m.zig_name), escapeZigIdent(iface.name) });
            for (m.param_ids, m.param_names, m.param_qts) |pid, pname, pqt| {
                const pty = try self.translateType(pqt, self.indexed_ptr_ids.contains(pid));
                try self.print(", {s}: {s}", .{ escapeZigIdent(pname), pty });
            }
            try self.print(") {s} {{\n", .{ret_ty});

            try self.writeIndent(indent + 2);
            if (!std.mem.eql(u8, ret_ty, "void")) {
                try self.write("return ");
            }
            try self.print("self.vtable.{s}(self.ptr", .{escapeZigIdent(m.zig_name)});
            for (m.param_names) |pname| {
                try self.print(", {s}", .{escapeZigIdent(pname)});
            }
            try self.write(");\n");
            try self.writeIndent(indent + 1);
            try self.write("}\n\n");
        }

        try self.writeIndent(indent);
        try self.write("};\n\n");
    }

    /// Emits `pub fn as<Base>(self: *Self) Base` on a concrete derived struct,
    /// constructing a comptime VTable whose thunks cast `ctx` back to `*Self`.
    fn emitDerivedInterfaceAdapter(
        self: *CppTranslator,
        base_name: []const u8,
        indent: usize,
    ) !void {
        const iface = self.vtable_interfaces.get(base_name) orelse return;
        const as_name = try makeAsInterfaceMethodName(self.arena, iface.name);
        const self_ptr = if (iface.all_const) "*const Self" else "*Self";
        const ctx_ptr = if (iface.all_const) "*const anyopaque" else "*anyopaque";

        try self.writeIndent(indent);
        try self.print("pub fn {s}(self: {s}) {s} {{\n", .{
            escapeZigIdent(as_name),
            self_ptr,
            escapeZigIdent(iface.name),
        });
        try self.writeIndent(indent + 1);
        try self.write("const Gen = struct {\n");

        for (iface.methods) |m| {
            const ret_ty = try self.translateType(m.ret_qt, false);
            try self.writeIndent(indent + 2);
            try self.print("fn {s}(ctx: {s}", .{ escapeZigIdent(m.zig_name), ctx_ptr });
            for (m.param_ids, m.param_names, m.param_qts) |pid, pname, pqt| {
                const pty = try self.translateType(pqt, self.indexed_ptr_ids.contains(pid));
                try self.print(", {s}: {s}", .{ escapeZigIdent(pname), pty });
            }
            try self.print(") {s} {{\n", .{ret_ty});
            try self.writeIndent(indent + 3);
            const obj_ptr = if (m.is_const) "*const Self" else "*Self";
            try self.print("const obj: {s} = @ptrCast(@alignCast(ctx));\n", .{obj_ptr});
            try self.writeIndent(indent + 3);
            if (!std.mem.eql(u8, ret_ty, "void")) {
                try self.write("return ");
            }
            try self.print("obj.{s}(", .{escapeZigIdent(m.zig_name)});
            for (m.param_names, 0..) |pname, idx| {
                if (idx > 0) try self.write(", ");
                try self.write(escapeZigIdent(pname));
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
            try self.print(".{s} = &Gen.{s},\n", .{ escapeZigIdent(m.zig_name), escapeZigIdent(m.zig_name) });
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

        // Emit fields first (Zig requires fields before decls, or cleanly grouped).
        var has_fields = false;
        for (inner) |child| {
            if (std.mem.eql(u8, ClangAst.getKind(child), "FieldDecl")) {
                has_fields = true;
                const fname = ClangAst.getStr(child, "name") orelse continue;
                const fid = ClangAst.getId(child);
                const qt = ClangAst.getQualType(child);
                const zig_ty = try self.translateType(qt, self.indexed_ptr_ids.contains(fid));
                try self.emitNodeComments(child, indent, true);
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
                try self.emitDestructor(child, def, indent);
            } else if (std.mem.eql(u8, ck, "CXXMethodDecl")) {
                const def = self.out_of_line_defs.get(ClangAst.getId(child)) orelse child;
                try self.emitMethod(child, def, indent, record_name);
            } else if (std.mem.eql(u8, ck, "EnumDecl") or std.mem.eql(u8, ck, "CXXRecordDecl")) {
                try self.emitDecl(child, indent, record_name);
            }
        }

        // If this concrete class derives from a VTable interface, emit `as<Base>()`.
        if (self.derived_from_interface.get(ClangAst.getId(node))) |base_name| {
            try self.emitDerivedInterfaceAdapter(base_name, indent);
        }
    }

    fn emitConstructor(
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

        const zig_name = self.decl_zig_names.get(ClangAst.getId(decl_node)) orelse "init";
        const body_stmt = findCompoundStmt(def_node);
        const body_stmts = if (body_stmt) |bs| ClangAst.getInner(bs) else &.{};

        // Collect CXXCtorInitializers (skip base-class ctor initializers for VTable bases).
        var inits: std.ArrayList(std.json.Value) = .empty;
        for (ClangAst.getInner(def_node)) |c| {
            if (std.mem.eql(u8, ClangAst.getKind(c), "CXXCtorInitializer")) {
                if (ClangAst.getAnyInitName(c) != null) {
                    try inits.append(self.arena, c);
                }
            }
        }

        try self.emitNodeComments(decl_node, indent, true);
        if (!std.mem.eql(u8, ClangAst.getId(def_node), ClangAst.getId(decl_node))) {
            try self.emitNodeComments(def_node, indent, true);
        }

        try self.writeIndent(indent);
        try self.print("pub fn {s}(", .{escapeZigIdent(zig_name)});
        const params = try self.emitParamList(def_node, false, false);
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

        try self.emitNodeComments(decl_node, indent, true);
        if (!std.mem.eql(u8, ClangAst.getId(def_node), ClangAst.getId(decl_node))) {
            try self.emitNodeComments(def_node, indent, true);
        }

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
        const prev_file = self.current_source_file;
        if (self.decl_source_files.get(ClangAst.getId(def_node))) |df| {
            self.current_source_file = df;
        }
        defer self.current_source_file = prev_file;

        const zig_name = self.decl_zig_names.get(ClangAst.getId(decl_node)) orelse
            ClangAst.getStr(decl_node, "name") orelse return;
        const qt = ClangAst.getQualType(def_node);
        const is_const = std.mem.endsWith(u8, std.mem.trimEnd(u8, qt, " "), "const");
        const is_static = std.mem.eql(u8, ClangAst.getStr(decl_node, "storageClass") orelse "", "static");
        const is_pure = ClangAst.getBool(decl_node, "pure");
        const is_variadic = ClangAst.getBool(def_node, "variadic");
        const ret_ty = try self.translateType(extractReturnType(qt), false);

        try self.emitNodeComments(decl_node, indent, true);
        if (!std.mem.eql(u8, ClangAst.getId(def_node), ClangAst.getId(decl_node))) {
            try self.emitNodeComments(def_node, indent, true);
        }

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
        const params = try self.emitParamList(def_node, has_leading, false);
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

                try self.emitNodeComments(node, indent, true);
                try self.writeIndent(indent);
                try self.print("pub fn {s}(", .{escapeZigIdent(name)});
                for (tparams.items, 0..) |tp, idx| {
                    if (idx > 0) try self.write(", ");
                    try self.print("comptime {s}: type", .{escapeZigIdent(tp)});
                }
                const params = try self.emitParamList(pfn, tparams.items.len > 0, false);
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
        const body = findCompoundStmt(node);
        const is_variadic = ClangAst.getBool(node, "variadic");

        try self.emitNodeComments(node, indent, true);
        try self.writeIndent(indent);
        if (body == null) {
            const ret_ty = try self.translateExternType(extractReturnType(qt));
            try self.print("pub extern \"c\" fn {s}(", .{escapeZigIdent(zig_name)});
            _ = try self.emitParamList(node, false, true);
            if (is_variadic) try self.write(", ...");
            try self.print(") {s};\n", .{ret_ty});
            return;
        }

        const ret_ty = try self.translateType(extractReturnType(qt), false);
        if (is_extern_c) {
            try self.print("pub export fn {s}(", .{escapeZigIdent(zig_name)});
        } else {
            try self.print("pub fn {s}(", .{escapeZigIdent(zig_name)});
        }
        const params = try self.emitParamList(node, false, false);
        if (is_variadic) {
            if (params.len > 0) try self.write(", ");
            try self.write("args: anytype");
        }
        try self.print(") {s} {{\n", .{ret_ty});
        try self.emitUnusedParamDiscards(params, indent + 1);
        if (is_variadic) {
            try self.writeIndent(indent + 1);
            try self.write("_ = args;\n");
        }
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
        is_extern_c_proto: bool,
    ) ![]const ParamInfo {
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
            const zig_ty = if (is_extern_c_proto)
                try self.translateExternType(qt)
            else
                try self.translateType(qt, self.indexed_ptr_ids.contains(pid));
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

        // Always emit statement comments as regular `//` (NEVER `///` doc comments!).
        if (!std.mem.eql(u8, kind, "ExprWithCleanups") and
            !std.mem.eql(u8, kind, "NullStmt"))
        {
            try self.emitNodeComments(node, indent, false);
        }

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
        } else if (std.mem.eql(u8, kind, "CXXForRangeStmt")) {
            try self.emitCXXForRangeStmt(node, indent);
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
            try self.emitDeleteStmt(node, indent);
        } else if (std.mem.eql(u8, kind, "ExprWithCleanups")) {
            const inner = ClangAst.getInner(node);
            if (inner.len > 0) try self.emitStmt(inner[0], indent);
        } else {
            // Expression statement (call, assignment, ++/--).
            try self.emitExprStmt(node, indent);
        }
    }

    fn emitDeleteStmt(self: *CppTranslator, node: std.json.Value, indent: usize) anyerror!void {
        const inner = ClangAst.getInner(node);
        if (inner.len == 0) return;
        self.uses_std = true;
        const is_array = ClangAst.getBool(node, "isArray") or ClangAst.getBool(node, "isArrayAsWritten");
        const target = inner[0];

        try self.writeIndent(indent);
        if (is_array) {
            if (self.isNewArrayExpr(target)) {
                try self.write("std.heap.c_allocator.free(");
                try self.emitExpr(target);
                try self.write(");\n");
            } else {
                // Unknown raw pointer `delete[]` fallback — cannot infer slice length.
                try self.write("_ = ");
                try self.emitExpr(target);
                try self.write("; // TODO(memory): free slice with known length\n");
            }
        } else {
            if (self.isNewSingleExpr(target)) {
                try self.write("std.heap.c_allocator.destroy(");
                try self.emitExpr(target);
                try self.write(");\n");
            } else {
                try self.write("if (");
                try self.emitExpr(target);
                try self.write(") |_p| std.heap.c_allocator.destroy(_p);\n");
            }
        }
    }

    fn emitLocalVarDecl(self: *CppTranslator, node: std.json.Value, indent: usize) !void {
        const raw_name = ClangAst.getStr(node, "name") orelse return;
        const vid = ClangAst.getId(node);
        const name = self.decl_zig_names.get(vid) orelse raw_name;
        const qt = ClangAst.getQualType(node);
        const is_mut = self.mutated_var_ids.contains(vid);
        const is_ref = isReferenceType(qt) and !self.isVTableInterfaceRefOrPtr(qt);
        const kw = if (is_mut) "var" else "const";
        const inner = ClangAst.getInner(node);

        const is_new_array = self.new_array_var_ids.contains(vid);
        const is_new_single = self.new_single_var_ids.contains(vid);
        const is_lambda = self.lambda_var_ids.contains(vid);
        const is_vec = isStlVectorType(qt) and !isPointerType(qt) and !isReferenceType(qt);

        try self.emitNodeComments(node, indent, false);
        try self.writeIndent(indent);
        if (is_lambda) {
            try self.print("{s} {s} = ", .{ kw, escapeZigIdent(name) });
        } else if (is_new_array) {
            const elem_ty = try self.translatePointeeType(qt);
            try self.print("{s} {s}: []{s} = ", .{ kw, escapeZigIdent(name), elem_ty });
        } else if (is_new_single) {
            const elem_ty = try self.translatePointeeType(qt);
            try self.print("{s} {s}: *{s} = ", .{ kw, escapeZigIdent(name), elem_ty });
        } else {
            const zig_ty = try self.translateType(qt, self.indexed_ptr_ids.contains(vid));
            try self.print("{s} {s}: {s} = ", .{ kw, escapeZigIdent(name), zig_ty });
        }

        if (inner.len > 0) {
            if (is_ref) {
                try self.emitArgForRef(inner[0]);
            } else {
                try self.emitExpr(inner[0]);
            }
        } else if (is_vec) {
            try self.write(".empty");
        } else if (isStlOptionalType(qt) and !isPointerType(qt) and !isReferenceType(qt)) {
            try self.write("null");
        } else {
            try self.write("undefined");
        }
        try self.write(";\n");

        // Automatic RAII lowering:
        // - `std::vector<T>` -> `defer v.deinit(std.heap.c_allocator);`
        // - User class with destructor -> `defer x.deinit();`
        if (is_vec) {
            self.uses_std = true;
            try self.writeIndent(indent);
            try self.print("defer {s}.deinit(std.heap.c_allocator);\n", .{escapeZigIdent(name)});
        } else if (!isPointerType(qt) and !is_ref and
            !isStlLiftedType(qt) and !isStlOptionalType(qt) and
            self.typeHasDestructor(qt))
        {
            try self.writeIndent(indent);
            try self.print("defer {s}.deinit();\n", .{escapeZigIdent(name)});
        }
    }

    /// Lowers C++11/20 range-based `for (T x : range)` / `for (T& x : range)`
    /// into native Zig `for (slice) |x|` / `for (slice) |*x|`.
    fn emitCXXForRangeStmt(self: *CppTranslator, node: std.json.Value, indent: usize) anyerror!void {
        const inner = ClangAst.getInner(node);
        if (inner.len < 2) return;

        var range_expr: ?std.json.Value = null;
        var loop_var: ?std.json.Value = null;
        const body_stmt = inner[inner.len - 1];

        for (inner[0 .. inner.len - 1]) |child| {
            if (!std.mem.eql(u8, ClangAst.getKind(child), "DeclStmt")) continue;
            const d_inner = ClangAst.getInner(child);
            if (d_inner.len == 0) continue;
            const vd = d_inner[0];
            if (!std.mem.eql(u8, ClangAst.getKind(vd), "VarDecl")) continue;
            const vname = ClangAst.getStr(vd, "name") orelse "";
            if (std.mem.startsWith(u8, vname, "__range")) {
                const vd_in = ClangAst.getInner(vd);
                if (vd_in.len > 0) range_expr = vd_in[0];
            } else if (!std.mem.startsWith(u8, vname, "__")) {
                loop_var = vd;
            }
        }

        const re = range_expr orelse return;
        const lv = loop_var orelse return;
        const lvid = ClangAst.getId(lv);
        const lv_raw = ClangAst.getStr(lv, "name") orelse "item";
        const lv_name = self.decl_zig_names.get(lvid) orelse lv_raw;
        const lv_is_ref = self.ref_var_ids.contains(lvid);

        try self.writeIndent(indent);
        try self.write("for (");
        if (self.isStlVectorExpr(re)) {
            const re_u = unwrapCastsAndParens(re);
            if (std.mem.eql(u8, ClangAst.getKind(re_u), "DeclRefExpr")) {
                try self.emitDeclRef(re_u, false);
            } else {
                try self.emitExpr(re);
            }
            try self.write(".items");
        } else {
            const re_u = unwrapCastsAndParens(re);
            if (std.mem.eql(u8, ClangAst.getKind(re_u), "DeclRefExpr") and
                ClangAst.getRefDecl(re_u) != null and
                self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(re_u).?)))
            {
                try self.emitDeclRef(re_u, false);
            } else {
                try self.emitExpr(re);
            }
        }
        try self.write(") |");
        if (lv_is_ref) try self.write("*");
        try self.print("{s}| {{\n", .{escapeZigIdent(lv_name)});
        try self.emitStmtBody(body_stmt, indent + 1);
        try self.writeIndent(indent);
        try self.write("}\n");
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
        const var_name = self.decl_zig_names.get(var_id) orelse ClangAst.getStr(vd, "name") orelse return false;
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

        if (std.mem.eql(u8, kind, "BinaryOperator") and
            std.mem.eql(u8, ClangAst.getStr(node, "opcode") orelse "", "="))
        {
            const inner = ClangAst.getInner(node);
            if (inner.len == 2) {
                try self.emitAssignStmt(inner[0], inner[1], indent);
                return;
            }
        }

        const is_assign = std.mem.eql(u8, kind, "CompoundAssignOperator") or
            (std.mem.eql(u8, kind, "BinaryOperator") and isAssignmentOp(ClangAst.getStr(node, "opcode") orelse "")) or
            (std.mem.eql(u8, kind, "CXXOperatorCallExpr") and innerAssignOp(node));
        const qt = ClangAst.getQualType(node);
        const is_void = std.mem.eql(u8, qt, "void") or qt.len == 0 or self.isLiftedVoidCall(node);

        try self.writeIndent(indent);
        if (!is_assign and !is_void) {
            try self.write("_ = ");
        }
        try self.emitExpr(node);
        try self.write(";\n");
    }

    /// Emits `lhs = rhs;` cleanly, flattening C++ chained assignments
    /// (`a = b = -1;` -> `b = -1; a = b;`) into valid Zig statements.
    fn emitAssignStmt(self: *CppTranslator, lhs: std.json.Value, rhs: std.json.Value, indent: usize) anyerror!void {
        const rhs_u = unwrapCastsAndParens(rhs);
        if (std.mem.eql(u8, ClangAst.getKind(rhs_u), "BinaryOperator") and
            std.mem.eql(u8, ClangAst.getStr(rhs_u, "opcode") orelse "", "="))
        {
            const r_in = ClangAst.getInner(rhs_u);
            if (r_in.len == 2) {
                try self.emitAssignStmt(r_in[0], r_in[1], indent);
                try self.writeIndent(indent);
                try self.emitExpr(lhs);
                try self.write(" = ");
                try self.emitExpr(r_in[0]);
                try self.write(";\n");
                return;
            }
        }
        try self.writeIndent(indent);
        try self.emitExpr(lhs);
        try self.write(" = ");
        try self.emitExpr(rhs);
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
        // Lift `while (1)` -> `while (true)` and `if (0)` -> `if (false)`.
        const unwrapped = unwrapCastsAndParens(node);
        if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "IntegerLiteral")) {
            const val = ClangAst.getStr(unwrapped, "value") orelse "0";
            try self.write(if (std.mem.eql(u8, val, "0")) "false" else "true");
            return;
        }
        const qt = ClangAst.getQualType(node);
        if (std.mem.eql(u8, qt, "bool")) {
            try self.emitExpr(node);
            return;
        }
        if (isPointerType(qt) or isStlOptionalType(qt)) {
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
                // VTable interface values (`?function` / `function`) are passed
                // by value, not raw pointers — skip `@constCast`.
                if (self.isVTableInterfaceRefOrPtr(ClangAst.getQualType(node))) {
                    try self.emitExpr(inner[0]);
                } else {
                    try self.write("@constCast(");
                    try self.emitExpr(inner[0]);
                    try self.write(")");
                }
            }
        } else if (std.mem.eql(u8, kind, "ExprWithCleanups") or
            std.mem.eql(u8, kind, "CXXBindTemporaryExpr") or
            std.mem.eql(u8, kind, "MaterializeTemporaryExpr") or
            std.mem.eql(u8, kind, "ConstantExpr") or
            std.mem.eql(u8, kind, "CXXRewrittenBinaryOperator"))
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
        } else if (std.mem.eql(u8, kind, "CXXNullPtrLiteralExpr") or
            std.mem.eql(u8, kind, "GNUNullExpr"))
        {
            try self.write("null");
        } else if (std.mem.eql(u8, kind, "StringLiteral")) {
            var raw_s = ClangAst.getStr(node, "value") orelse "\"\"";
            // Strip C/C++ wide/UTF string prefixes (`L"..."`, `u"..."`, `U"..."`, `u8"..."`)
            // so Zig syntax remains valid.
            if (std.mem.startsWith(u8, raw_s, "u8\"")) {
                raw_s = raw_s[2..];
            } else if (raw_s.len >= 2 and (raw_s[0] == 'L' or raw_s[0] == 'u' or raw_s[0] == 'U') and raw_s[1] == '"') {
                raw_s = raw_s[1..];
            }
            try self.write(raw_s);
        } else if (std.mem.eql(u8, kind, "CharacterLiteral")) {
            const val_num = ClangAst.getInt(node, "value") orelse 0;
            try self.print("{d}", .{val_num});
        } else if (std.mem.eql(u8, kind, "ImplicitValueInitExpr") or
            std.mem.eql(u8, kind, "CXXScalarValueInitExpr"))
        {
            const qt = ClangAst.getQualType(node);
            if (isPointerType(qt) or isStlOptionalType(qt)) {
                try self.write("null");
            } else if (std.mem.eql(u8, qt, "bool")) {
                try self.write("false");
            } else {
                try self.write("0");
            }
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
        } else if (std.mem.eql(u8, kind, "LambdaExpr")) {
            try self.emitLambdaExpr(node);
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
            } else if (std.mem.eql(u8, op_name, "sizeof") and inner.len > 0) {
                try self.write("@sizeOf(@TypeOf(");
                try self.emitExpr(inner[0]);
                try self.write("))");
            } else {
                try self.write("@sizeOf(usize)");
            }
        } else if (std.mem.eql(u8, kind, "CXXNewExpr")) {
            try self.emitNewExpr(node);
        } else if (std.mem.eql(u8, kind, "InitListExpr")) {
            try self.emitInitListExpr(node);
        } else {
            try self.write("undefined");
        }
    }

    fn emitNewExpr(self: *CppTranslator, node: std.json.Value) anyerror!void {
        self.uses_std = true;
        const qt = ClangAst.getQualType(node);
        const elem_ty = try self.translatePointeeType(qt);
        const is_array = ClangAst.getBool(node, "isArray");
        const inner = ClangAst.getInner(node);

        if (is_array) {
            try self.print("std.heap.c_allocator.alloc({s}, ", .{elem_ty});
            if (inner.len > 0) {
                try self.emitIndexExpr(inner[0]);
            } else {
                try self.write("0");
            }
            try self.write(") catch @panic(\"OOM\")");
        } else {
            if (inner.len > 0) {
                try self.print("blk: {{ const _p = std.heap.c_allocator.create({s}) catch @panic(\"OOM\"); _p.* = ", .{elem_ty});
                try self.emitExpr(inner[0]);
                try self.write("; break :blk _p; }");
            } else {
                try self.print("std.heap.c_allocator.create({s}) catch @panic(\"OOM\")", .{elem_ty});
            }
        }
    }

    fn emitInitListExpr(self: *CppTranslator, node: std.json.Value) anyerror!void {
        const inner = ClangAst.getInner(node);
        const qt = stripTypeQualifiers(ClangAst.getQualType(node));
        if (self.record_field_names.get(qt)) |fields| {
            if (inner.len <= fields.len) {
                try self.write(".{ ");
                for (inner, 0..) |c, idx| {
                    if (idx > 0) try self.write(", ");
                    try self.print(".{s} = ", .{escapeZigIdent(fields[idx])});
                    try self.emitExpr(c);
                }
                try self.write(" }");
                return;
            }
        }
        try self.write(".{ ");
        for (inner, 0..) |c, idx| {
            if (idx > 0) try self.write(", ");
            try self.emitExpr(c);
        }
        try self.write(" }");
    }

    /// Lowers a C++ `LambdaExpr` (non-capturing, by-value, or by-ref capture)
    /// into an inline anonymous Zig capture struct with a `pub fn call(...)`
    /// method and immediate struct instantiation.
    fn emitLambdaExpr(self: *CppTranslator, node: std.json.Value) anyerror!void {
        const inner = ClangAst.getInner(node);
        if (inner.len < 2) {
            try self.write(".{}");
            return;
        }
        const record = inner[0];
        const body_stmt = inner[inner.len - 1];
        const cap_inits = inner[1 .. inner.len - 1];

        var op_call: ?std.json.Value = null;
        var cap_fields: std.ArrayList(std.json.Value) = .empty;
        for (ClangAst.getInner(record)) |m| {
            const mk = ClangAst.getKind(m);
            if (std.mem.eql(u8, mk, "CXXMethodDecl") and
                std.mem.eql(u8, ClangAst.getStr(m, "name") orelse "", "operator()"))
            {
                op_call = m;
            } else if (std.mem.eql(u8, mk, "FieldDecl")) {
                try cap_fields.append(self.arena, m);
            }
        }

        const op_fn = op_call orelse {
            try self.write(".{}");
            return;
        };

        // Build capture bindings & field specs.
        const CapSpec = struct {
            outer_id: []const u8,
            field_name: []const u8,
            zig_ty: []const u8,
            is_ref: bool,
            init_expr: std.json.Value,
        };
        var specs: std.ArrayList(CapSpec) = .empty;
        const cap_count = @min(cap_fields.items.len, cap_inits.len);
        for (0..cap_count) |ci| {
            const f = cap_fields.items[ci];
            const init_e = cap_inits[ci];
            const fqt = ClangAst.getQualType(f);
            const is_ref = isReferenceType(fqt);
            const zig_ty = try self.translateType(fqt, false);

            var outer_id: []const u8 = "";
            var fname: []const u8 = try self.arena.print("cap{d}", .{ci});
            const u = unwrapCastsAndParens(init_e);
            if (std.mem.eql(u8, ClangAst.getKind(u), "DeclRefExpr")) {
                if (ClangAst.getRefDecl(u)) |rd| {
                    outer_id = ClangAst.getId(rd);
                    const raw_fn = self.decl_zig_names.get(outer_id) orelse ClangAst.getStr(rd, "name") orelse fname;
                    fname = raw_fn;
                }
            }
            try specs.append(self.arena, .{
                .outer_id = outer_id,
                .field_name = fname,
                .zig_ty = zig_ty,
                .is_ref = is_ref,
                .init_expr = init_e,
            });
        }

        const prev_cap_len = self.lambda_captures.items.len;
        errdefer self.lambda_captures.shrinkRetainingCapacity(prev_cap_len);
        for (specs.items) |sp| {
            if (sp.outer_id.len > 0) {
                try self.lambda_captures.append(self.arena, .{
                    .outer_var_id = sp.outer_id,
                    .field_name = sp.field_name,
                    .is_ref = sp.is_ref,
                });
            }
        }

        const op_qt = ClangAst.getQualType(op_fn);
        const ret_ty = try self.translateType(extractReturnType(op_qt), false);

        try self.write("(struct {\n");
        for (specs.items) |sp| {
            try self.print("    {s}: {s},\n", .{ escapeZigIdent(sp.field_name), sp.zig_ty });
        }
        try self.write("    pub fn call(self: @This()");
        const params = try self.emitParamList(op_fn, true, false);
        try self.print(") {s} {{\n", .{ret_ty});
        try self.emitUnusedParamDiscards(params, 2);
        if (specs.items.len == 0) {
            try self.write("        _ = self;\n");
        }
        try self.emitCompoundContents(body_stmt, 2);
        // Pop capture scope BEFORE emitting capture initializer expressions
        // (which evaluate in the enclosing scope, not inside `self`).
        self.lambda_captures.shrinkRetainingCapacity(prev_cap_len);
        try self.write("    }\n}){");
        for (specs.items, 0..) |sp, idx| {
            if (idx > 0) try self.write(", ");
            try self.print(" .{s} = ", .{escapeZigIdent(sp.field_name)});
            if (sp.is_ref) {
                try self.emitArgForRef(sp.init_expr);
            } else {
                try self.emitExpr(sp.init_expr);
            }
        }
        if (specs.items.len > 0) try self.write(" ");
        try self.write("}");
    }

    fn emitImplicitCast(self: *CppTranslator, node: std.json.Value) anyerror!void {
        const inner = ClangAst.getInner(node);
        if (inner.len == 0) return;
        const child = inner[0];
        const cast_kind = ClangAst.getStr(node, "castKind") orelse "";
        const dst_qt = ClangAst.getQualType(node);
        const src_qt = ClangAst.getQualType(child);

        // Derived -> Abstract VTable Base conversion (`Derived* -> Base*` or `Derived -> const Base&`)!
        if (std.mem.eql(u8, cast_kind, "DerivedToBase") or
            std.mem.eql(u8, cast_kind, "UncheckedDerivedToBase"))
        {
            const base_clean = stripTypeQualifiers(dst_qt);
            if (self.vtable_interfaces.get(base_clean)) |iface| {
                const as_name = try makeAsInterfaceMethodName(self.arena, iface.name);
                const unwrapped = unwrapCastsAndParens(child);
                if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "UnaryOperator") and
                    std.mem.eql(u8, ClangAst.getStr(unwrapped, "opcode") orelse "", "&"))
                {
                    const u_in = ClangAst.getInner(unwrapped);
                    if (u_in.len >= 1) {
                        try self.emitExpr(u_in[0]);
                        try self.print(".{s}()", .{escapeZigIdent(as_name)});
                        return;
                    }
                }
                if (isPointerType(src_qt)) {
                    try self.emitExpr(child);
                    try self.print(".?.{s}()", .{escapeZigIdent(as_name)});
                    return;
                }
                try self.emitExpr(child);
                try self.print(".{s}()", .{escapeZigIdent(as_name)});
                return;
            }
        }

        // Function value -> function pointer (`self.cb = default_print;` -> `&default_print`).
        // Direct call sites unwrap FunctionToPointerDecay in `emitCallExpr`.
        if (std.mem.eql(u8, cast_kind, "FunctionToPointerDecay")) {
            try self.write("&");
            try self.emitExpr(child);
            return;
        }

        // `std::optional<T>` contextual bool conversion (`if (opt)`).
        if (std.mem.eql(u8, cast_kind, "UserDefinedConversion") and
            std.mem.eql(u8, dst_qt, "bool") and
            self.isStlOptionalExpr(child))
        {
            try self.write("(");
            try self.emitExpr(child);
            try self.write(" != null)");
            return;
        }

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
            if (std.mem.eql(u8, ClangAst.getKind(child), "IntegerLiteral")) {
                const v = ClangAst.getStr(child, "value") orelse "0";
                try self.write(if (std.mem.eql(u8, v, "0")) "false" else "true");
                return;
            }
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
            if (std.mem.find(u8, src_qt, "void *") != null and std.mem.find(u8, dst, "anyopaque") == null) {
                try self.print("@as({s}, @ptrCast(@alignCast(", .{dst});
                try self.emitExpr(child);
                try self.write(")))");
            } else {
                try self.print("@as({s}, @ptrCast(", .{dst});
                try self.emitExpr(child);
                try self.write("))");
            }
            return;
        }

        // Transparent casts: LValueToRValue, NoOp, ArrayToPointerDecay, NullToPointer, etc.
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

        // Check active lambda captures first!
        var cap_idx = self.lambda_captures.items.len;
        while (cap_idx > 0) {
            cap_idx -= 1;
            const cap = self.lambda_captures.items[cap_idx];
            if (std.mem.eql(u8, cap.outer_var_id, rid)) {
                if (cap.is_ref and auto_deref_ref) {
                    try self.print("self.{s}.*", .{escapeZigIdent(cap.field_name)});
                } else {
                    try self.print("self.{s}", .{escapeZigIdent(cap.field_name)});
                }
                return;
            }
        }

        if (self.enum_consts.get(rid)) |ec| {
            try self.print("{s}.{s}", .{ escapeZigIdent(ec.enum_name), escapeZigIdent(ec.variant_name) });
            return;
        }

        // `std::nullopt` -> `null`
        const raw_name = ClangAst.getStr(rd, "name") orelse "unknown";
        if (std.mem.eql(u8, raw_name, "nullopt")) {
            try self.write("null");
            return;
        }

        // Auto-capture external C global variables (e.g. `stdout`, `stderr`)!
        if (rid.len > 0 and !self.user_decl_ids.contains(rid)) {
            const rkind = ClangAst.getKind(rd);
            if (std.mem.eql(u8, rkind, "VarDecl")) {
                try self.recordAutoExternVar(raw_name, ClangAst.getQualType(rd));
            } else if (std.mem.eql(u8, rkind, "FunctionDecl")) {
                try self.recordAutoExternFn(raw_name, ClangAst.getQualType(rd));
            }
        }

        const name = self.decl_zig_names.get(rid) orelse raw_name;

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
            if (is_arrow and !self.isNewSingleExpr(inner[0])) {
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

        // `std::vector<T>` default construction -> `.empty`
        if (isStlVectorType(qt)) {
            if (inner.len == 0) {
                try self.write(".empty");
                return;
            }
            if (inner.len == 1 and isCopyOrMoveCtor(ctor_ty, qt)) {
                try self.emitExpr(inner[0]);
                return;
            }
        }

        // `std::optional<T>` construction -> `null` or inner value!
        if (isStlOptionalType(qt)) {
            if (inner.len == 0) {
                try self.write("null");
                return;
            }
            const a0 = unwrapCastsAndParens(inner[0]);
            if (std.mem.find(u8, ClangAst.getQualType(a0), "nullopt_t") != null) {
                try self.write("null");
                return;
            }
            try self.emitExpr(inner[0]);
            return;
        }

        // Copy/move construction of a lifted STL slice/array (e.g. passing
        // `std::span<const int>` by value) or trivial single-arg copy ctor
        // lowers directly to the value expression itself.
        if (inner.len == 1 and (isStlLiftedType(qt) or isCopyOrMoveCtor(ctor_ty, qt))) {
            try self.emitExpr(inner[0]);
            return;
        }

        // Implicit default construction of a POD struct with no user constructor
        // (`regex_t re;`) lowers cleanly to `undefined` instead of nonexistent `.init()`.
        if (inner.len == 0 and !self.typeHasConstructor(qt)) {
            try self.write("undefined");
            return;
        }

        const zig_ty = try self.translateType(qt, false);
        try self.print("{s}.init(", .{zig_ty});
        for (inner, 0..) |arg, idx| {
            if (idx > 0) try self.write(", ");
            if (ctorParamIsRef(ctor_ty, idx) and !self.isArgVTableInterface(arg)) {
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

            // STL lifting for `std::vector<T>` -> `std.ArrayListUnmanaged(T)`!
            if (m_inner.len > 0 and self.isStlVectorExpr(m_inner[0])) {
                const base = unwrapCastsAndParens(m_inner[0]);
                const is_ref_base = std.mem.eql(u8, ClangAst.getKind(base), "DeclRefExpr") and
                    ClangAst.getRefDecl(base) != null and
                    self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(base).?));

                if ((std.mem.eql(u8, raw_method, "push_back") or std.mem.eql(u8, raw_method, "emplace_back")) and args.len == 1) {
                    self.uses_std = true;
                    if (is_ref_base) try self.emitDeclRef(base, false) else try self.emitExpr(m_inner[0]);
                    try self.write(".append(std.heap.c_allocator, ");
                    try self.emitExpr(args[0]);
                    try self.write(") catch @panic(\"OOM\")");
                    return;
                }
                if (std.mem.eql(u8, raw_method, "pop_back") and args.len == 0) {
                    try self.write("_ = ");
                    if (is_ref_base) try self.emitDeclRef(base, false) else try self.emitExpr(m_inner[0]);
                    try self.write(".pop()");
                    return;
                }
                if (std.mem.eql(u8, raw_method, "size") and args.len == 0) {
                    if (is_ref_base) try self.emitDeclRef(base, false) else try self.emitExpr(m_inner[0]);
                    try self.write(".items.len");
                    return;
                }
                if (std.mem.eql(u8, raw_method, "empty") and args.len == 0) {
                    try self.write("(");
                    if (is_ref_base) try self.emitDeclRef(base, false) else try self.emitExpr(m_inner[0]);
                    try self.write(".items.len == 0)");
                    return;
                }
                if (std.mem.eql(u8, raw_method, "clear") and args.len == 0) {
                    if (is_ref_base) try self.emitDeclRef(base, false) else try self.emitExpr(m_inner[0]);
                    try self.write(".clearRetainingCapacity()");
                    return;
                }
                if (std.mem.eql(u8, raw_method, "data") and args.len == 0) {
                    if (is_ref_base) try self.emitDeclRef(base, false) else try self.emitExpr(m_inner[0]);
                    try self.write(".items.ptr");
                    return;
                }
                if (std.mem.eql(u8, raw_method, "reserve") and args.len == 1) {
                    self.uses_std = true;
                    if (is_ref_base) try self.emitDeclRef(base, false) else try self.emitExpr(m_inner[0]);
                    try self.write(".ensureTotalCapacity(std.heap.c_allocator, ");
                    try self.emitIndexExpr(args[0]);
                    try self.write(") catch @panic(\"OOM\")");
                    return;
                }
                if (std.mem.eql(u8, raw_method, "at") and args.len == 1) {
                    if (is_ref_base) try self.emitDeclRef(base, false) else try self.emitExpr(m_inner[0]);
                    try self.write(".items[");
                    try self.emitIndexExpr(args[0]);
                    try self.write("]");
                    return;
                }
            }

            // STL lifting for `std::optional<T>` -> `?T`!
            if (m_inner.len > 0 and self.isStlOptionalExpr(m_inner[0])) {
                if (std.mem.eql(u8, raw_method, "has_value") and args.len == 0) {
                    try self.write("(");
                    try self.emitExpr(m_inner[0]);
                    try self.write(" != null)");
                    return;
                }
                if (std.mem.eql(u8, raw_method, "value") and args.len == 0) {
                    try self.emitExpr(m_inner[0]);
                    try self.write(".?");
                    return;
                }
                if (std.mem.eql(u8, raw_method, "value_or") and args.len == 1) {
                    try self.write("(");
                    try self.emitExpr(m_inner[0]);
                    try self.write(" orelse ");
                    try self.emitExpr(args[0]);
                    try self.write(")");
                    return;
                }
                if (std.mem.eql(u8, raw_method, "reset") and args.len == 0) {
                    try self.emitExpr(m_inner[0]);
                    try self.write(" = null");
                    return;
                }
            }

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
            const ptr_flags = self.fn_param_is_ptr.get(mdecl_id);
            const vt_flags = self.fn_param_is_vtable.get(mdecl_id);
            const variadic_fixed = self.variadic_fn_fixed_params.get(mdecl_id);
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
                    if (is_arrow and !self.isNewSingleExpr(m_inner[0])) {
                        try self.print(".?.{s}(", .{escapeZigIdent(zig_method)});
                    } else {
                        try self.print(".{s}(", .{escapeZigIdent(zig_method)});
                    }
                }
            } else {
                try self.print("self.{s}(", .{escapeZigIdent(zig_method)});
            }

            try self.emitCallArgList(args, ref_flags, ptr_flags, vt_flags, variadic_fixed, false);
            try self.write(")");
            return;
        }

        try self.emitCallExpr(node);
    }

    fn emitOperatorCallExpr(self: *CppTranslator, node: std.json.Value) anyerror!void {
        const inner = ClangAst.getInner(node);
        if (inner.len < 2) return;
        const op_name = findCalleeName(inner[0]) orelse "";

        // 1. STL `std::vector<T>::operator[]` -> `v.items[idx]`
        if (std.mem.eql(u8, op_name, "operator[]") and inner.len >= 3) {
            if (self.isStlVectorExpr(inner[1])) {
                const base = unwrapCastsAndParens(inner[1]);
                if (std.mem.eql(u8, ClangAst.getKind(base), "DeclRefExpr") and
                    ClangAst.getRefDecl(base) != null and
                    self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(base).?)))
                {
                    try self.emitDeclRef(base, false);
                } else {
                    try self.emitExpr(inner[1]);
                }
                try self.write(".items[");
                try self.emitIndexExpr(inner[2]);
                try self.write("]");
                return;
            }
            if (self.isStlLiftedExpr(inner[1])) {
                try self.emitExpr(inner[1]);
                try self.write("[");
                try self.emitIndexExpr(inner[2]);
                try self.write("]");
                return;
            }
        }

        // 2. STL `std::optional<T>` unary `*` -> `.?`
        if (std.mem.eql(u8, op_name, "operator*") and inner.len == 2 and self.isStlOptionalExpr(inner[1])) {
            try self.emitExpr(inner[1]);
            try self.write(".?");
            return;
        }

        // 3. Lambda / functor invocation `operator()` -> `obj.call(args...)`!
        if (std.mem.eql(u8, op_name, "operator()")) {
            try self.emitExpr(inner[1]);
            try self.write(".call(");
            for (inner[2..], 0..) |arg, idx| {
                if (idx > 0) try self.write(", ");
                try self.emitExpr(arg);
            }
            try self.write(")");
            return;
        }

        // 4. User-defined overloaded member or free operator (`operator+` -> `.add(&b)`, etc.)!
        if (findCalleeRefId(inner[0])) |cid| {
            if (self.decl_zig_names.get(cid)) |zig_name| {
                const ref_flags = self.param_is_ref.get(cid);
                const ptr_flags = self.fn_param_is_ptr.get(cid);
                const vt_flags = self.fn_param_is_vtable.get(cid);
                if (self.member_op_ids.contains(cid)) {
                    const lhs_u = unwrapCastsAndParens(inner[1]);
                    if (std.mem.eql(u8, ClangAst.getKind(lhs_u), "DeclRefExpr") and
                        ClangAst.getRefDecl(lhs_u) != null and
                        self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(lhs_u).?)))
                    {
                        try self.emitDeclRef(lhs_u, false);
                    } else {
                        try self.emitExpr(inner[1]);
                    }
                    try self.print(".{s}(", .{escapeZigIdent(zig_name)});
                    try self.emitCallArgList(inner[2..], ref_flags, ptr_flags, vt_flags, null, false);
                    try self.write(")");
                    return;
                } else {
                    // Free overloaded operator function (e.g. `operator-(a, b)` -> `sub(&a, &b)`).
                    const callee_expr = unwrapFunctionDecay(inner[0]);
                    try self.emitExpr(callee_expr);
                    try self.write("(");
                    try self.emitCallArgList(inner[1..], ref_flags, ptr_flags, vt_flags, null, false);
                    try self.write(")");
                    return;
                }
            }
        }

        // Fallback for non-user operators (e.g. builtin/STL subscript or arithmetic).
        if (std.mem.eql(u8, op_name, "operator[]") and inner.len >= 3) {
            try self.emitExpr(inner[1]);
            try self.write("[");
            try self.emitIndexExpr(inner[2]);
            try self.write("]");
            return;
        }
        if (std.mem.eql(u8, op_name, "operator=") and inner.len >= 3) {
            try self.emitExpr(inner[1]);
            try self.write(" = ");
            try self.emitExpr(inner[2]);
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
        const args = inner[1..];
        const is_user_decl = callee_id != null and self.user_decl_ids.contains(callee_id.?);

        // 1. Lift C/C++ standard math, memory, and algorithm calls directly to Zig idioms!
        if (!is_user_decl) {
            if (findCalleeName(inner[0])) |cname| {
                if (try self.tryEmitLiftedStdCall(cname, args)) return;
            }
        }

        const ref_flags = if (callee_id) |cid| self.param_is_ref.get(cid) else null;
        const ptr_flags = if (callee_id) |cid| self.fn_param_is_ptr.get(cid) else null;
        const vt_flags = if (callee_id) |cid| self.fn_param_is_vtable.get(cid) else null;
        const variadic_fixed = if (callee_id) |cid| self.variadic_fn_fixed_params.get(cid) else null;

        // Unwrap FunctionToPointerDecay on direct callee so `foo(x)` doesn't become `(&foo)(x)`.
        const callee_expr = unwrapFunctionDecay(inner[0]);
        const is_extern_call = !is_user_decl or (callee_id != null and !self.decl_zig_names.contains(callee_id.?));
        try self.emitExpr(callee_expr);
        try self.write("(");
        try self.emitCallArgList(args, ref_flags, ptr_flags, vt_flags, variadic_fixed, is_extern_call);
        try self.write(")");
    }

    fn emitCallArgList(
        self: *CppTranslator,
        args: []const std.json.Value,
        ref_flags: ?[]const bool,
        ptr_flags: ?[]const bool,
        vt_flags: ?[]const bool,
        variadic_fixed: ?usize,
        is_extern_c_call: bool,
    ) anyerror!void {
        const fixed_limit = variadic_fixed orelse args.len;
        const fixed_count = @min(fixed_limit, args.len);

        for (args[0..fixed_count], 0..) |arg, idx| {
            if (idx > 0) try self.write(", ");
            const is_vt = vt_flags != null and idx < vt_flags.?.len and vt_flags.?[idx];
            const is_ref = !is_vt and ref_flags != null and idx < ref_flags.?.len and ref_flags.?[idx];
            const is_ptr = !is_vt and ((ptr_flags != null and idx < ptr_flags.?.len and ptr_flags.?[idx]) or is_extern_c_call);

            if (is_ref) {
                try self.emitArgForRef(arg);
            } else if (is_ptr and self.isNewArrayExpr(arg)) {
                try self.emitExpr(arg);
                try self.write(".ptr");
            } else {
                try self.emitExpr(arg);
            }
        }

        // Bundle trailing variadic arguments into a Zig tuple `.{ ... }` for user variadic fns!
        if (variadic_fixed != null) {
            if (fixed_count > 0) try self.write(", ");
            if (args.len > fixed_count) {
                try self.write(".{ ");
                for (args[fixed_count..], 0..) |varg, vidx| {
                    if (vidx > 0) try self.write(", ");
                    try self.emitExpr(varg);
                }
                try self.write(" }");
            } else {
                try self.write(".{}");
            }
        }
    }

    /// Lifts standard C/C++ math, memory, and utility calls directly into
    /// idiomatic Zig builtins (`@abs`, `@sqrt`, `@memcpy`, `@memset`, `@min`,
    /// `@max`, `std.mem.len`, `std.mem.swap`, etc.).
    fn tryEmitLiftedStdCall(
        self: *CppTranslator,
        raw_name: []const u8,
        args: []const std.json.Value,
    ) anyerror!bool {
        // 1-arg math builtins
        if (args.len == 1) {
            const unary_math = .{
                .{ "fabs", "@abs" },
                .{ "fabsf", "@abs" },
                .{ "fabsl", "@abs" },
                .{ "sqrt", "@sqrt" },
                .{ "sqrtf", "@sqrt" },
                .{ "sqrtl", "@sqrt" },
                .{ "ceil", "@ceil" },
                .{ "ceilf", "@ceil" },
                .{ "floor", "@floor" },
                .{ "floorf", "@floor" },
                .{ "trunc", "@trunc" },
                .{ "truncf", "@trunc" },
                .{ "round", "@round" },
                .{ "roundf", "@round" },
                .{ "sin", "@sin" },
                .{ "sinf", "@sin" },
                .{ "cos", "@cos" },
                .{ "cosf", "@cos" },
                .{ "exp", "@exp" },
                .{ "expf", "@exp" },
                .{ "log", "@log" },
                .{ "logf", "@log" },
            };
            inline for (unary_math) |entry| {
                if (std.mem.eql(u8, raw_name, entry[0])) {
                    try self.print("{s}(", .{entry[1]});
                    try self.emitExpr(args[0]);
                    try self.write(")");
                    return true;
                }
            }
            if (std.mem.eql(u8, raw_name, "strlen")) {
                self.uses_std = true;
                try self.write("std.mem.len(");
                try self.emitExpr(args[0]);
                const qt = ClangAst.getQualType(args[0]);
                if (isPointerType(qt)) try self.write(".?");
                try self.write(")");
                return true;
            }
        }

        // 2-arg std::min / std::max / std::swap
        if (args.len == 2) {
            if (std.mem.eql(u8, raw_name, "min")) {
                try self.write("@min(");
                try self.emitExpr(args[0]);
                try self.write(", ");
                try self.emitExpr(args[1]);
                try self.write(")");
                return true;
            }
            if (std.mem.eql(u8, raw_name, "max")) {
                try self.write("@max(");
                try self.emitExpr(args[0]);
                try self.write(", ");
                try self.emitExpr(args[1]);
                try self.write(")");
                return true;
            }
            if (std.mem.eql(u8, raw_name, "swap")) {
                self.uses_std = true;
                const elem_ty = try self.translateType(ClangAst.getQualType(args[0]), false);
                try self.print("std.mem.swap({s}, ", .{elem_ty});
                try self.emitArgForRef(args[0]);
                try self.write(", ");
                try self.emitArgForRef(args[1]);
                try self.write(")");
                return true;
            }
        }

        // 3-arg memory operations: memcpy / memmove / memset
        if (args.len == 3) {
            if (std.mem.eql(u8, raw_name, "memcpy") or std.mem.eql(u8, raw_name, "memmove")) {
                const builtin_name = if (std.mem.eql(u8, raw_name, "memcpy")) "@memcpy" else "@memmove";
                const dst = unwrapVoidBitCast(args[0]);
                const src = unwrapVoidBitCast(args[1]);
                const len_arg = args[2];

                if (extractTypedElementCount(len_arg)) |count_expr| {
                    try self.print("{s}(", .{builtin_name});
                    try self.emitSliceTarget(dst);
                    try self.write("[0..");
                    try self.emitIndexExpr(count_expr);
                    try self.write("], ");
                    try self.emitSliceTarget(src);
                    try self.write("[0..");
                    try self.emitIndexExpr(count_expr);
                    try self.write("])");
                    return true;
                }

                // Raw byte-count fallback: cast both pointers to `[*]u8` / `[*]const u8`.
                try self.print("{s}(@as([*]u8, @ptrCast(", .{builtin_name});
                try self.emitRawPtrNonNull(dst);
                try self.write("))[0..");
                try self.emitIndexExpr(len_arg);
                try self.write("], @as([*]const u8, @ptrCast(");
                try self.emitRawPtrNonNull(src);
                try self.write("))[0..");
                try self.emitIndexExpr(len_arg);
                try self.write("])");
                return true;
            }

            if (std.mem.eql(u8, raw_name, "memset")) {
                const dst = unwrapVoidBitCast(args[0]);
                const val_arg = args[1];
                const len_arg = args[2];
                const val_u = unwrapCastsAndParens(val_arg);
                const is_zero = std.mem.eql(u8, ClangAst.getKind(val_u), "IntegerLiteral") and
                    std.mem.eql(u8, ClangAst.getStr(val_u, "value") orelse "", "0");

                if (is_zero) {
                    if (extractTypedElementCount(len_arg)) |count_expr| {
                        try self.write("@memset(");
                        try self.emitSliceTarget(dst);
                        try self.write("[0..");
                        try self.emitIndexExpr(count_expr);
                        try self.write("], 0)");
                        return true;
                    }
                }
                try self.write("@memset(@as([*]u8, @ptrCast(");
                try self.emitRawPtrNonNull(dst);
                try self.write("))[0..");
                try self.emitIndexExpr(len_arg);
                try self.write("], @as(u8, @intCast(");
                try self.emitExpr(val_arg);
                try self.write(")))");
                return true;
            }
        }

        return false;
    }

    fn emitSliceTarget(self: *CppTranslator, expr: std.json.Value) anyerror!void {
        if (self.isNewArrayExpr(expr) or self.isExprIndexedPtr(expr)) {
            try self.emitExpr(expr);
            return;
        }
        try self.write("@as([*]");
        const elem_ty = try self.translatePointeeType(ClangAst.getQualType(expr));
        try self.print("{s}, @ptrCast(", .{elem_ty});
        try self.emitRawPtrNonNull(expr);
        try self.write("))");
    }

    fn emitRawPtrNonNull(self: *CppTranslator, expr: std.json.Value) anyerror!void {
        if (self.isNewArrayExpr(expr)) {
            try self.emitExpr(expr);
            try self.write(".ptr");
            return;
        }
        try self.emitExpr(expr);
        if (!self.isExprIndexedPtr(expr) and !self.isNewSingleExpr(expr)) {
            const qt = ClangAst.getQualType(expr);
            if (isPointerType(qt)) try self.write(".?");
        }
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

        if (std.mem.eql(u8, op, "=")) {
            // Assignment nested inside an expression (e.g. `while ((x = f()) != 0)`).
            try self.write("blk: { ");
            try self.emitExpr(inner[0]);
            try self.write(" = ");
            try self.emitExpr(inner[1]);
            try self.write("; break :blk ");
            try self.emitExpr(inner[0]);
            try self.write("; }");
            return;
        }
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
            // Pointer dereference: non-null `*T` (`new T`) uses `.*`, indexed
            // `[*]T`/`[]T` uses `[0]`, nullable `?*T` uses `.?.*`.
            const operand = inner[0];
            try self.emitExpr(operand);
            if (self.isNewSingleExpr(operand)) {
                try self.write(".*");
            } else if (self.isExprIndexedPtr(operand) or self.isNewArrayExpr(operand)) {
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
                try self.write("(blk: { const _old = ");
                try self.emitExpr(inner[0]);
                try self.write("; ");
                try self.emitExpr(inner[0]);
                try self.print(" {s}; break :blk _old; }})", .{step});
            } else {
                try self.write("(blk: { ");
                try self.emitExpr(inner[0]);
                try self.print(" {s}; break :blk ", .{step});
                try self.emitExpr(inner[0]);
                try self.write("; })");
            }
            return;
        }
        try self.emitExpr(inner[0]);
    }

    // -----------------------------------------------------------------------
    // Type Lowering
    // -----------------------------------------------------------------------

    /// Lowers a Clang `qualType` string into an idiomatic Zig type string.
    /// Handles STL lifting (`std::span`, `std::string_view`, `std::array`,
    /// `std::vector`, `std::optional`), VTable interfaces (`Base*` -> `?Base`,
    /// `const Base&` -> `Base`), references (`const T&` -> `*const T`, `T&` -> `*T`),
    /// raw pointers (`?*T` vs `[*]T`), function pointers, fixed arrays,
    /// array references (`const int (&)[4]`), primitives, and template specs.
    pub fn translateType(self: *CppTranslator, raw_qt: []const u8, is_indexed_ptr: bool) anyerror![]const u8 {
        return self.translateTypeEx(raw_qt, is_indexed_ptr, false);
    }

    fn translateExternType(self: *CppTranslator, raw_qt: []const u8) anyerror![]const u8 {
        return self.translateTypeEx(raw_qt, false, true);
    }

    fn translatePointeeType(self: *CppTranslator, raw_qt: []const u8) anyerror![]const u8 {
        var s = std.mem.trim(u8, raw_qt, " \t");
        if (std.mem.endsWith(u8, s, "*")) {
            s = std.mem.trimEnd(u8, s[0 .. s.len - 1], " \t");
        }
        if (std.mem.startsWith(u8, s, "const ")) {
            s = std.mem.trimStart(u8, s["const ".len..], " ");
        }
        return self.translateType(s, false);
    }

    fn translateTypeEx(
        self: *CppTranslator,
        raw_qt: []const u8,
        is_indexed_ptr: bool,
        is_extern_c: bool,
    ) anyerror![]const u8 {
        var s = std.mem.trim(u8, raw_qt, " \t");
        if (s.len == 0) return "anyopaque";

        // Strip C/C++ restrict qualifiers (`const char *__restrict` -> `const char *`).
        if (std.mem.find(u8, s, "__restrict") != null) {
            s = try std.mem.replaceOwned(u8, self.arena, s, "__restrict", "");
            s = std.mem.trim(u8, s, " \t");
        }
        if (std.mem.endsWith(u8, s, " restrict")) {
            s = std.mem.trimEnd(u8, s[0 .. s.len - " restrict".len], " \t");
        }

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

        // 1b. Reference to fixed array: e.g. `const int (&)[4]` -> `*const [4]i32`
        if (std.mem.find(u8, s, "(&)[")) |ref_arr_pos| {
            if (std.mem.endsWith(u8, s, "]")) {
                const elem_part = std.mem.trim(u8, s[0..ref_arr_pos], " ");
                const len_s = std.mem.trim(u8, s[ref_arr_pos + 4 .. s.len - 1], " ");
                const is_c = std.mem.startsWith(u8, elem_part, "const ");
                const elem_raw = if (is_c) std.mem.trimStart(u8, elem_part["const ".len..], " ") else elem_part;
                const elem_ty = try self.translateTypeEx(elem_raw, false, is_extern_c);
                return if (is_c)
                    try self.arena.print("*const [{s}]{s}", .{ len_s, elem_ty })
                else
                    try self.arena.print("*[{s}]{s}", .{ len_s, elem_ty });
            }
        }

        // 2. C++ Reference: `const T &` -> `*const T`, `T &` -> `*T`
        if (std.mem.endsWith(u8, s, "&&")) {
            const base = std.mem.trimEnd(u8, s[0 .. s.len - 2], " ");
            return try self.translatePointerOrRef(base, true, false, is_extern_c);
        }
        if (std.mem.endsWith(u8, s, "&")) {
            const base = std.mem.trimEnd(u8, s[0 .. s.len - 1], " ");
            return try self.translatePointerOrRef(base, true, false, is_extern_c);
        }

        // 3. C++ Pointer: `T *`
        if (std.mem.endsWith(u8, s, "*")) {
            const base = std.mem.trimEnd(u8, s[0 .. s.len - 1], " ");
            return try self.translatePointerOrRef(base, false, is_indexed_ptr, is_extern_c);
        }

        // 4. Fixed array: `T[N]`
        if (std.mem.endsWith(u8, stripped, "]")) {
            if (std.mem.findScalarLast(u8, stripped, '[')) |lbrack| {
                const elem_s = std.mem.trim(u8, stripped[0..lbrack], " ");
                const len_s = std.mem.trim(u8, stripped[lbrack + 1 .. stripped.len - 1], " ");
                const elem_ty = try self.translateTypeEx(elem_s, false, is_extern_c);
                return try self.arena.print("[{s}]{s}", .{ len_s, elem_ty });
            }
        }

        // 5. STL Lifting!
        if (std.mem.startsWith(u8, stripped, "std::span<") and std.mem.endsWith(u8, stripped, ">")) {
            const inner = std.mem.trim(u8, stripped["std::span<".len .. stripped.len - 1], " ");
            const is_c = std.mem.startsWith(u8, inner, "const ");
            const elem_raw = if (is_c) std.mem.trimStart(u8, inner["const ".len..], " ") else inner;
            const elem_ty = try self.translateTypeEx(elem_raw, false, false);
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
                const elem_ty = try self.translateTypeEx(inner[0..comma], false, false);
                const len_s = std.mem.trim(u8, inner[comma + 1 ..], " ");
                return try self.arena.print("[{s}]{s}", .{ len_s, elem_ty });
            }
        }
        if (std.mem.startsWith(u8, stripped, "std::vector<") and std.mem.endsWith(u8, stripped, ">")) {
            self.uses_std = true;
            const inner = stripped["std::vector<".len .. stripped.len - 1];
            const elem_ty = try self.translateTypeEx(inner, false, false);
            return try self.arena.print("std.ArrayListUnmanaged({s})", .{elem_ty});
        }
        if (std.mem.startsWith(u8, stripped, "std::optional<") and std.mem.endsWith(u8, stripped, ">")) {
            const inner = stripped["std::optional<".len .. stripped.len - 1];
            const elem_ty = try self.translateTypeEx(inner, false, false);
            return try self.arena.print("?{s}", .{elem_ty});
        }
        if (std.mem.startsWith(u8, stripped, "std::unique_ptr<") and std.mem.endsWith(u8, stripped, ">")) {
            const inner = stripped["std::unique_ptr<".len .. stripped.len - 1];
            const elem_ty = try self.translateTypeEx(inner, false, false);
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

        // For external C signatures referencing opaque system structs (e.g. `FILE`),
        // emit a minimal `pub const FILE = opaque {};` placeholder once.
        if (is_extern_c and !self.user_type_names.contains(clean) and
            std.mem.find(u8, clean, "::") == null and isSimpleIdent(clean))
        {
            try self.registerOpaqueCType(clean);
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
        is_extern_c: bool,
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

        // VTable Interface pointer/reference lowers directly to fat-pointer value
        // (`?Interface` for nullable pointers, `Interface` for non-null refs)!
        const clean_iface = stripTypeQualifiers(base);
        if (self.vtable_interfaces.get(clean_iface)) |iface| {
            const zig_iface = escapeZigIdent(iface.name);
            if (is_ref) return zig_iface;
            return try self.arena.print("?{s}", .{zig_iface});
        }

        if (!is_ref) {
            if (std.mem.eql(u8, base, "char") and is_const) {
                return "?[*:0]const u8";
            }
            if (std.mem.eql(u8, base, "void")) {
                return if (is_const) "?*const anyopaque" else "?*anyopaque";
            }
        }

        const inner_ty = try self.translateTypeEx(base, false, is_extern_c);
        if (is_ref) {
            return if (is_const)
                try self.arena.print("*const {s}", .{inner_ty})
            else
                try self.arena.print("*{s}", .{inner_ty});
        }
        // In `extern "c"` prototypes (like BLAS `dnrm2_(int *, double *, int *)`),
        // `[*c]T` accepts single pointers (`&n`), multi-pointers (`w`), slice `.ptr`,
        // and `null` seamlessly — except opaque types which must remain `?*T`.
        if (is_extern_c and !self.opaque_c_types_seen.contains(inner_ty)) {
            return if (is_const)
                try self.arena.print("[*c]const {s}", .{inner_ty})
            else
                try self.arena.print("[*c]{s}", .{inner_ty});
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
                var it = splitTopLevelCommas(params_s);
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
    // Auto-Extern Registration & Helpers
    // -----------------------------------------------------------------------

    fn recordAutoExternFn(self: *CppTranslator, name: []const u8, qt: []const u8) !void {
        if (name.len == 0 or std.mem.startsWith(u8, name, "operator")) return;
        const gop = try self.auto_extern_fns_seen.getOrPut(self.arena, name);
        if (!gop.found_existing) {
            try self.auto_extern_fns_list.append(self.arena, .{ .name = name, .qual_type = qt });
        }
    }

    fn recordAutoExternVar(self: *CppTranslator, name: []const u8, qt: []const u8) !void {
        if (name.len == 0) return;
        const gop = try self.auto_extern_vars_seen.getOrPut(self.arena, name);
        if (!gop.found_existing) {
            try self.auto_extern_vars_list.append(self.arena, .{ .name = name, .qual_type = qt });
        }
    }

    fn registerOpaqueCType(self: *CppTranslator, name: []const u8) !void {
        if (name.len == 0) return;
        const gop = try self.opaque_c_types_seen.getOrPut(self.arena, name);
        if (!gop.found_existing) {
            try self.opaque_c_types_list.append(self.arena, name);
        }
    }

    fn isVTableInterfaceRefOrPtr(self: *const CppTranslator, qt: []const u8) bool {
        const clean = stripTypeQualifiers(qt);
        return self.vtable_interfaces.contains(clean);
    }

    fn isArgVTableInterface(self: *const CppTranslator, arg: std.json.Value) bool {
        return self.isVTableInterfaceRefOrPtr(ClangAst.getQualType(arg));
    }

    fn typeHasConstructor(self: *const CppTranslator, qt: []const u8) bool {
        const clean = stripTypeQualifiers(qt);
        if (self.records_with_ctor.contains(clean)) return true;
        if (self.template_type_names.get(clean)) |mangled| {
            if (self.records_with_ctor.contains(mangled)) return true;
        }
        return false;
    }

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

    fn isStlVectorExpr(self: *const CppTranslator, expr: std.json.Value) bool {
        const unwrapped = unwrapCastsAndParens(expr);
        if (isStlVectorType(ClangAst.getQualType(unwrapped))) return true;
        if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr")) {
            if (ClangAst.getRefDecl(unwrapped)) |rd| {
                return self.stl_vector_ids.contains(ClangAst.getId(rd));
            }
        }
        return false;
    }

    fn isStlOptionalExpr(self: *const CppTranslator, expr: std.json.Value) bool {
        const unwrapped = unwrapCastsAndParens(expr);
        if (isStlOptionalType(ClangAst.getQualType(unwrapped))) return true;
        if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr")) {
            if (ClangAst.getRefDecl(unwrapped)) |rd| {
                return self.stl_optional_ids.contains(ClangAst.getId(rd));
            }
        }
        return false;
    }

    fn isNewArrayExpr(self: *const CppTranslator, expr: std.json.Value) bool {
        const unwrapped = unwrapCastsAndParens(expr);
        if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr")) {
            if (ClangAst.getRefDecl(unwrapped)) |rd| {
                return self.new_array_var_ids.contains(ClangAst.getId(rd));
            }
        }
        return false;
    }

    fn isNewSingleExpr(self: *const CppTranslator, expr: std.json.Value) bool {
        const unwrapped = unwrapCastsAndParens(expr);
        if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr")) {
            if (ClangAst.getRefDecl(unwrapped)) |rd| {
                return self.new_single_var_ids.contains(ClangAst.getId(rd));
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

    fn isExprIndexedOrArrayPtr(self: *const CppTranslator, expr: std.json.Value) bool {
        return self.isExprIndexedPtr(expr) or self.isNewArrayExpr(expr);
    }

    fn isLiftedVoidCall(self: *const CppTranslator, node: std.json.Value) bool {
        const kind = ClangAst.getKind(node);
        const inner = ClangAst.getInner(node);
        if (std.mem.eql(u8, kind, "CallExpr") and inner.len >= 1) {
            const cid = findCalleeRefId(inner[0]);
            if (cid == null or !self.user_decl_ids.contains(cid.?)) {
                if (findCalleeName(inner[0])) |cname| {
                    return std.mem.eql(u8, cname, "memcpy") or
                        std.mem.eql(u8, cname, "memmove") or
                        std.mem.eql(u8, cname, "memset") or
                        std.mem.eql(u8, cname, "swap");
                }
            }
        }
        if (std.mem.eql(u8, kind, "CXXMemberCallExpr") and inner.len >= 1 and
            std.mem.eql(u8, ClangAst.getKind(inner[0]), "MemberExpr"))
        {
            const m_inner = ClangAst.getInner(inner[0]);
            const mname = ClangAst.getStr(inner[0], "name") orelse "";
            if (m_inner.len > 0 and self.isStlVectorExpr(m_inner[0])) {
                return std.mem.eql(u8, mname, "push_back") or
                    std.mem.eql(u8, mname, "emplace_back") or
                    std.mem.eql(u8, mname, "pop_back") or
                    std.mem.eql(u8, mname, "clear") or
                    std.mem.eql(u8, mname, "reserve");
            }
            if (m_inner.len > 0 and self.isStlOptionalExpr(m_inner[0])) {
                return std.mem.eql(u8, mname, "reset");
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

fn mapCppOperatorName(raw: []const u8) ?[]const u8 {
    const table = .{
        .{ "operator+", "add" },
        .{ "operator-", "sub" },
        .{ "operator*", "mul" },
        .{ "operator/", "div" },
        .{ "operator%", "rem" },
        .{ "operator==", "eql" },
        .{ "operator!=", "notEql" },
        .{ "operator<", "lessThan" },
        .{ "operator<=", "lessOrEql" },
        .{ "operator>", "greaterThan" },
        .{ "operator>=", "greaterOrEql" },
        .{ "operator[]", "get" },
        .{ "operator()", "call" },
    };
    inline for (table) |entry| {
        if (std.mem.eql(u8, raw, entry[0])) return entry[1];
    }
    return null;
}

/// Builds `asFunction` / `asShape` from a base interface name (`function` / `Shape`).
fn makeAsInterfaceMethodName(arena: Allocator, base_name: []const u8) ![]const u8 {
    if (base_name.len == 0) return "asInterface";
    var buf: std.ArrayList(u8) = .empty;
    try buf.appendSlice(arena, "as");
    try buf.append(arena, std.ascii.toUpper(base_name[0]));
    try buf.appendSlice(arena, base_name[1..]);
    return try buf.toOwnedSlice(arena);
}

fn stripTypeQualifiers(qt: []const u8) []const u8 {
    var s = std.mem.trim(u8, qt, " \t");
    while (true) {
        if (std.mem.startsWith(u8, s, "const ")) {
            s = std.mem.trimStart(u8, s["const ".len..], " ");
        } else if (std.mem.startsWith(u8, s, "struct ")) {
            s = std.mem.trimStart(u8, s["struct ".len..], " ");
        } else if (std.mem.startsWith(u8, s, "class ")) {
            s = std.mem.trimStart(u8, s["class ".len..], " ");
        } else if (std.mem.endsWith(u8, s, "*") or std.mem.endsWith(u8, s, "&")) {
            s = std.mem.trimEnd(u8, s[0 .. s.len - 1], " ");
        } else if (std.mem.endsWith(u8, s, " const")) {
            s = std.mem.trimEnd(u8, s[0 .. s.len - " const".len], " ");
        } else {
            break;
        }
    }
    return s;
}

fn stripNoexcept(s: []const u8) []const u8 {
    var out = std.mem.trimEnd(u8, s, " \t");
    if (std.mem.findLast(u8, out, " noexcept(")) |idx| {
        out = std.mem.trimEnd(u8, out[0..idx], " \t");
    } else if (std.mem.endsWith(u8, out, " noexcept")) {
        out = std.mem.trimEnd(u8, out[0 .. out.len - " noexcept".len], " \t");
    }
    if (std.mem.findLast(u8, out, " throw(")) |idx| {
        out = std.mem.trimEnd(u8, out[0..idx], " \t");
    }
    return out;
}

/// Walks a `TypedefDecl`'s inner type nodes (`ElaboratedType` -> `RecordType` / `EnumType`)
/// to find the Clang ID of an anonymous struct/enum defined inline in `typedef struct { ... } Foo;`.
fn findTypedefTargetDeclId(node: std.json.Value) ?[]const u8 {
    for (ClangAst.getInner(node)) |child| {
        if (ClangAst.getObj(child)) |obj| {
            if (obj.get("decl")) |decl_val| {
                const did = ClangAst.getId(decl_val);
                if (did.len > 0) return did;
            }
        }
        if (findTypedefTargetDeclId(child)) |did| return did;
    }
    return null;
}

fn isSimpleIdent(s: []const u8) bool {
    if (s.len == 0) return false;
    if (!std.ascii.isAlphabetic(s[0]) and s[0] != '_') return false;
    for (s[1..]) |c| {
        if (!std.ascii.isAlphanumeric(c) and c != '_') return false;
    }
    return true;
}

const CommaSplitter = struct {
    s: []const u8,
    pos: usize = 0,

    fn next(self: *CommaSplitter) ?[]const u8 {
        if (self.pos > self.s.len) return null;
        if (self.pos == self.s.len) {
            self.pos += 1;
            return null;
        }
        const start = self.pos;
        var depth: usize = 0;
        while (self.pos < self.s.len) : (self.pos += 1) {
            switch (self.s[self.pos]) {
                '(', '<', '[' => depth += 1,
                ')', '>', ']' => if (depth > 0) {
                    depth -= 1;
                },
                ',' => if (depth == 0) {
                    const seg = self.s[start..self.pos];
                    self.pos += 1;
                    return seg;
                },
                else => {},
            }
        }
        const seg = self.s[start..self.s.len];
        self.pos = self.s.len + 1;
        return seg;
    }
};

fn splitTopLevelCommas(s: []const u8) CommaSplitter {
    return .{ .s = s };
}

fn unwrapFunctionDecay(node: std.json.Value) std.json.Value {
    if (std.mem.eql(u8, ClangAst.getKind(node), "ImplicitCastExpr") and
        std.mem.eql(u8, ClangAst.getStr(node, "castKind") orelse "", "FunctionToPointerDecay"))
    {
        const inner = ClangAst.getInner(node);
        if (inner.len > 0) return inner[0];
    }
    return node;
}

/// Unwraps C++ `void*` / `const void*` BitCast wrappers inserted by Clang when
/// passing typed pointers (`double*`) to `memcpy`/`memmove`/`memset`.
fn unwrapVoidBitCast(node: std.json.Value) std.json.Value {
    var cur = node;
    while (true) {
        if (std.mem.eql(u8, ClangAst.getKind(cur), "ImplicitCastExpr")) {
            const ck = ClangAst.getStr(cur, "castKind") orelse "";
            if (std.mem.eql(u8, ck, "BitCast") or std.mem.eql(u8, ck, "NoOp")) {
                const inner = ClangAst.getInner(cur);
                if (inner.len > 0) {
                    cur = inner[0];
                    continue;
                }
            }
        }
        return cur;
    }
}

/// Recognizes `sizeof(T) * count` or `count * sizeof(T)` byte-length arguments
/// passed to `memcpy`/`memmove`/`memset`, returning the `count` expression so
/// we can emit clean typed `@memcpy(dst[0..count], src[0..count])`.
fn extractTypedElementCount(len_node: std.json.Value) ?std.json.Value {
    const u = unwrapCastsAndParens(len_node);
    if (!std.mem.eql(u8, ClangAst.getKind(u), "BinaryOperator")) return null;
    if (!std.mem.eql(u8, ClangAst.getStr(u, "opcode") orelse "", "*")) return null;
    const inner = ClangAst.getInner(u);
    if (inner.len != 2) return null;
    const lhs = unwrapCastsAndParens(inner[0]);
    const rhs = unwrapCastsAndParens(inner[1]);
    if (std.mem.eql(u8, ClangAst.getKind(lhs), "UnaryExprOrTypeTraitExpr") and
        std.mem.eql(u8, ClangAst.getStr(lhs, "name") orelse "", "sizeof"))
    {
        return inner[1];
    }
    if (std.mem.eql(u8, ClangAst.getKind(rhs), "UnaryExprOrTypeTraitExpr") and
        std.mem.eql(u8, ClangAst.getStr(rhs, "name") orelse "", "sizeof"))
    {
        return inner[0];
    }
    return null;
}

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
        .{ "wchar_t", "i32" },
        .{ "char16_t", "u16" },
        .{ "char32_t", "u32" },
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
        .{ "__ptrdiff_t", "isize" },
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
    return std.mem.endsWith(u8, t, "&") or std.mem.find(u8, t, "(&)[") != null;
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

fn isStlVectorType(qt: []const u8) bool {
    return std.mem.find(u8, qt, "std::vector<") != null or
        std.mem.find(u8, qt, "std::__1::vector<") != null;
}

fn isStlOptionalType(qt: []const u8) bool {
    return std.mem.find(u8, qt, "std::optional<") != null or
        std.mem.find(u8, qt, "std::__1::optional<") != null;
}

fn innerAssignOp(node: std.json.Value) bool {
    const inner = ClangAst.getInner(node);
    if (inner.len < 1) return false;
    const op_name = findCalleeName(inner[0]) orelse return false;
    return std.mem.eql(u8, op_name, "operator=");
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
