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

/// Explicit Zig symbol import injected at file scope (e.g. `--import CFX_BitStream=cfx_bitstream.zig`
/// emits `const CFX_BitStream = @import("cfx_bitstream.zig").CFX_BitStream;`), allowing
/// auto-translated GoogleTest files to run directly against translated Zig modules.
pub const ExtraImport = struct {
    symbol: []const u8,
    module_path: []const u8,
};

pub const TranslateOptions = struct {
    /// Emit `// TODO(...)` comments for unsupported C++ constructs (exceptions,
    /// etc.) rather than aborting translation.
    emit_todos: bool = true,
    /// Format output using `std.zig.Ast.renderAlloc` when parse succeeds.
    format_output: bool = true,
    /// Optional Io handle used to read original C++ source files for comment
    /// preservation and explicit template-arg recovery. When null, source files
    /// are not read from disk.
    io: ?Io = null,
    /// Preserve leading C++ doc comments (`///`, `/** ... */`, `/*! ... */`)
    /// and regular comments (`//`, `/* ... */`) from user source files.
    preserve_comments: bool = true,
    /// Origin file paths parallel to `decls` (populated automatically by
    /// `translateJson` from `ClangAst.ParsedDecls.decl_files`).
    decl_files: []const ?[]const u8 = &.{},
    /// Optional symbol imports prepended at top-level (used for unit tests
    /// importing translated modules).
    extra_imports: []const ExtraImport = &.{},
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

    // Assemble final source with lazy `const std = @import("std");` (aliased to
    // `__zig_std` if user code declares a top-level `std`), optional user imports,
    // lazy CheckedNumeric helper if referenced, and only the exact external C
    // declarations actually referenced by user code.
    if (translator.uses_checked_numeric) {
        translator.uses_std = true;
    }
    var final_out: std.ArrayList(u8) = .empty;
    try final_out.appendSlice(scratch, "// Translated from C++20 to idiomatic Zig by zest translate-cpp.\n");
    if (translator.uses_std) {
        const import_line = try scratch.print("const {s} = @import(\"std\");\n", .{translator.std_alias});
        try final_out.appendSlice(scratch, import_line);
    }
    for (options.extra_imports) |imp| {
        const escaped_mod = try formatZigStringLiteral(scratch, imp.module_path);
        const imp_line = try scratch.print("const {s} = @import({s}).{s};\n", .{
            try escapeZigIdent(scratch, imp.symbol),
            escaped_mod,
            try escapeZigIdent(scratch, imp.symbol),
        });
        try final_out.appendSlice(scratch, imp_line);
    }
    if (translator.uses_std or options.extra_imports.len > 0) {
        try final_out.append(scratch, '\n');
    }
    if (translator.uses_checked_numeric) {
        try translator.emitCheckedNumericHelper(&final_out);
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

/// Metadata for a single pure-virtual method lowered into a Zig VTable slot
/// and matching interface wrapper / derived thunk.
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

/// Schema for a C++ pure-virtual abstract base class lowered into an idiomatic
/// Zig `std.mem.Allocator`-style fat-pointer interface (`ptr` + `vtable`).
const VTableInterfaceInfo = struct {
    name: []const u8,
    /// Namespace path where the interface lives, used to qualify cross-namespace
    /// references (e.g. `iface.IRead` from `impl`).
    ns_path: []const []const u8,
    methods: []const VTableMethodInfo,
    /// True when every virtual method on this interface is `const`-qualified,
    /// allowing `ptr: *const anyopaque` and `asX(self: *const Self)`.
    all_const: bool,
};

/// Active binding for a variable captured by an enclosing C++ `LambdaExpr`,
/// redirecting inner `DeclRefExpr`s to `__lam.<field_name>` (with `.*` for ref captures).
const LambdaCapture = struct {
    outer_var_id: []const u8,
    field_name: []const u8,
    is_ref: bool,
    is_new_array: bool = false,
};

/// Minimal signature captured from a Clang `referencedDecl` for an external C
/// function (e.g. `fputs`, `fflush`) called by user code without dumping headers.
const AutoExternFn = struct {
    name: []const u8,
    qual_type: []const u8,
};

/// Minimal type captured from a Clang `referencedDecl` for an external C global
/// variable (e.g. `stdout`, `stderr`) referenced by user code.
const AutoExternVar = struct {
    name: []const u8,
    qual_type: []const u8,
};

/// Directed pointer assignment/initialization edge (`dst <- src`) used to
/// propagate `indexed_ptr_ids` and `nullable_ptr_ids` across field initializers
/// (`PtrHolder(double* p_) : p(p_) {}`) and pointer copies (`int* saved = p;`).
const PtrFlowEdge = struct {
    dst: []const u8,
    src: []const u8,
};

const CppTranslator = struct {
    arena: Allocator,
    options: TranslateOptions,
    comments: Comments.SourceComments,
    out: std.ArrayList(u8) = .empty,

    /// Set true lazily whenever generated Zig references `std.` (e.g.
    /// `std.heap.c_allocator`, `std.ArrayListUnmanaged`, `std.mem.*`).
    uses_std: bool = false,

    /// Set true lazily whenever generated Zig references `CheckedNumeric(T)`
    /// (lifted from PDFium/Chromium `FX_SAFE_UINT32` / `CheckedNumeric<T>`).
    uses_checked_numeric: bool = false,

    /// Nesting depth inside C++ anonymous `namespace { ... }` blocks. When > 0,
    /// declarations are emitted privately (omitting `pub`) in the enclosing scope.
    in_anonymous_ns: usize = 0,

    /// Identifier bound to `@import("std")`. Defaults to `"std"`, switching to
    /// `"__zig_std"` if user code defines a top-level declaration named `"std"`.
    std_alias: []const u8 = "std",

    /// Monotonic counter for generating unique Zig labeled block names (`blk_0`,
    /// `blk_1`, ...) so nested block expressions never shadow each other.
    next_blk_id: usize = 0,

    /// Active source file path during Pass 1/Pass 2 for comment extraction.
    current_source_file: ?[]const u8 = null,

    // --- Pass 1 Symbol Tables (flat maps keyed by Clang hex node ID) ---

    /// Every Clang node ID declared inside user translation unit files.
    /// Any `referencedDecl.id` absent from this set belongs to a skipped
    /// system/external header and is eligible for builtin lifting or auto-extern.
    user_decl_ids: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps Clang decl ID -> AST node (used to attach forward-decl doc comments
    /// when emitting out-of-line `FunctionDecl` definitions).
    decl_nodes_by_id: std.StringHashMapUnmanaged(std.json.Value) = .empty,

    /// Maps `FunctionDecl` definition ID -> its earlier forward declaration node.
    forward_fn_decls: std.StringHashMapUnmanaged(std.json.Value) = .empty,

    /// Maps Clang decl ID -> resolved source file path (especially important
    /// for out-of-line method definitions emitted inside a header's struct).
    decl_source_files: std.StringHashMapUnmanaged([]const u8) = .empty,

    /// Maps Clang decl ID -> emitted Zig identifier (handles overload,
    /// template, operator, and shadowing disambiguation).
    decl_zig_names: std.StringHashMapUnmanaged([]const u8) = .empty,

    /// Maps Clang decl ID -> namespace path slice where the decl lives (for
    /// relative qualification like `detail.double_it` from inside `geom`).
    decl_ns_paths: std.StringHashMapUnmanaged([]const []const u8) = .empty,

    /// Maps static member constant `VarDecl` ID -> owning record name (e.g.
    /// `CRYPT_rc4_context::kPermutationLength` -> `"CRYPT_rc4_context"`).
    decl_owner_record: std.StringHashMapUnmanaged([]const u8) = .empty,

    /// Shared per-namespace overload counters keyed by joined namespace path
    /// (e.g. `"pdfium::agg"`) so reopened namespace blocks disambiguate cleanly.
    ns_scope_counts: std.StringHashMapUnmanaged(std.StringHashMapUnmanaged(usize)) = .empty,

    /// Maps local `VarDecl` ID -> void when returned directly (or via `std::move` /
    /// wrapper ctor) in any `ReturnStmt`, driving moved-flag RAII `defer` guards.
    returned_var_ids: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps returned local RAII/vector `VarDecl` ID -> its `<name>_moved` boolean
    /// flag identifier so `ReturnStmt` marks ownership transferred before returning.
    raii_moved_var_names: std.StringHashMapUnmanaged([]const u8) = .empty,

    /// Maps `ParmVarDecl` / `VarDecl` ID -> void when its type is `CheckedNumeric<T>`.
    checked_numeric_ids: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps record name (and ID) -> true if it declares at least one explicit constructor.
    records_with_ctor: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps Clang record ID or canonical name -> true if it defines a destructor.
    records_with_dtor: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps record name / qualified name -> ordered field names for named
    /// Zig struct literals when lowering `InitListExpr`.
    record_field_names: std.StringHashMapUnmanaged([]const []const u8) = .empty,

    /// Maps abstract/polymorphic interface name (and ID) -> VTable schema.
    vtable_interfaces: std.StringHashMapUnmanaged(VTableInterfaceInfo) = .empty,

    /// Maps derived concrete record ID -> ALL base VTable interface names (supports
    /// multiple interface inheritance like `class Cell : public IRead, public IWrite`).
    derived_from_interfaces: std.StringHashMapUnmanaged([]const []const u8) = .empty,

    /// Maps derived record ID -> non-VTable concrete base class names for TODO reporting.
    non_vtable_bases: std.StringHashMapUnmanaged([]const []const u8) = .empty,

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

    /// Maps `VarDecl` ID -> true if safely lowered from `new T[n]` to Zig `[]T`.
    new_array_var_ids: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps `VarDecl` ID -> true if safely lowered from `new T(...)` to Zig `*T`.
    new_single_var_ids: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps `VarDecl` ID -> true if `new`/`new[]` promotion to `[]T`/`*T` is unsafe
    /// (reassigned, null-checked, returned, pointer-arith'd, or aliased to another var).
    disqualified_new_vars: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps pointer `VarDecl` / `ParmVarDecl` ID -> true if compared against or assigned `null`,
    /// requiring an optional pointer type (`?[*]T` instead of non-null `[*]T`).
    nullable_ptr_ids: std.StringHashMapUnmanaged(void) = .empty,

    /// Pointer copy/assignment edges (`dst <- src`) for fixed-point usage propagation.
    ptr_flow_edges: std.ArrayList(PtrFlowEdge) = .empty,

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

    /// Maps `EnumDecl` name (and qualified name) -> Zig underlying integer type
    /// (`"i32"` by default or the fixed underlying type), so C++ enum-to-int
    /// `IntegralCast` emits `@intFromEnum(...)` cleanly.
    enum_underlying_types: std.StringHashMapUnmanaged([]const u8) = .empty,

    /// Maps C++ template specialization type string (e.g. "Box<int>", "geom::Box<int>")
    /// -> Zig struct name (e.g. "Box_i32").
    template_type_names: std.StringHashMapUnmanaged([]const u8) = .empty,

    /// Tracks namespace stack while emitting so we strip redundant local prefixes.
    ns_stack: std.ArrayList([]const u8) = .empty,

    /// Tracks active lambda capture bindings while emitting a lambda body.
    lambda_captures: std.ArrayList(LambdaCapture) = .empty,

    /// Field name holding captured enclosing `this` inside a `[this]` lambda (`__this`).
    captured_this_field: ?[]const u8 = null,

    /// Tracks current `CXXRecordDecl` name while emitting inside a struct.
    current_record: ?[]const u8 = null,

    /// Whether we are emitting inside a constructor body (turns `this->` into `self.`).
    in_ctor_body: bool = false,

    /// Whether the currently emitted function/method returns a C++ reference (`T&`).
    current_fn_returns_ref: bool = false,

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

    /// Set of ALL top-level declaration names (functions, types, namespaces, globals,
    /// plus `std_alias`) so parameters/locals never shadow file-scope Zig decls.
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
        // Pre-populate ALL top-level declaration names so parameters/locals
        // never shadow file-scope Zig decls. If user code itself declares a
        // top-level `std`, alias `@import("std")` to `__zig_std`.
        for (decls) |decl| {
            if (ClangAst.getBool(decl, "isImplicit")) continue;
            const dk = ClangAst.getKind(decl);
            if (std.mem.eql(u8, dk, "NamespaceDecl") and
                std.mem.eql(u8, ClangAst.getStr(decl, "name") orelse "", "std"))
            {
                continue;
            }
            if (ClangAst.getStr(decl, "name")) |gname| {
                if (gname.len > 0) {
                    if (std.mem.eql(u8, gname, "std")) {
                        self.std_alias = "__zig_std";
                    }
                    try self.top_level_global_names.put(self.arena, gname, {});
                }
            }
            if (std.mem.eql(u8, dk, "VarDecl")) {
                try self.top_level_var_ids.put(self.arena, ClangAst.getId(decl), {});
            } else if (std.mem.eql(u8, dk, "LinkageSpecDecl") or
                (std.mem.eql(u8, dk, "NamespaceDecl") and (ClangAst.getStr(decl, "name") == null or ClangAst.getStr(decl, "name").?.len == 0)))
            {
                // Anonymous namespaces and `extern "C"` blocks emit directly into
                // file scope, so register their top-level names & globals too.
                for (ClangAst.getInner(decl)) |child| {
                    if (ClangAst.getBool(child, "isImplicit")) continue;
                    if (ClangAst.getStr(child, "name")) |cname| {
                        if (cname.len > 0) try self.top_level_global_names.put(self.arena, cname, {});
                    }
                    if (std.mem.eql(u8, ClangAst.getKind(child), "VarDecl")) {
                        try self.top_level_var_ids.put(self.arena, ClangAst.getId(child), {});
                    }
                }
            }
        }
        for (self.options.extra_imports) |imp| {
            if (imp.symbol.len > 0) {
                try self.top_level_global_names.put(self.arena, imp.symbol, {});
            }
        }
        try self.top_level_global_names.put(self.arena, self.std_alias, {});

        var scope_counts: std.StringHashMapUnmanaged(usize) = .empty;
        for (decls, 0..) |decl, idx| {
            if (idx < decl_files.len) {
                if (decl_files[idx]) |f| self.current_source_file = f;
            }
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
        // Resolve per-function local/param shadowing cleanly against both
        // `top_level_global_names` and sibling locals in the same function.
        for (decls) |decl| {
            try self.resolveShadowingInSubtree(decl);
        }
        // Two usage passes propagate `indexed_ptr_ids` across call chains
        // (e.g. `TRON::tron(w)` -> `function::fun(w)` and `trcg(g,s,r)` -> `Hv(d,Hd)`).
        for (0..2) |_| {
            for (decls) |decl| {
                try self.analyzeUsage(decl);
            }
            try self.propagatePtrUsage();
            try self.syncDerivedInterfaceParamPtrs(decls);
        }
        // Remove any `new`/`new[]` variables disqualified by reassignment,
        // null checks, pointer arithmetic, return, or aliasing to another var.
        var disq_it = self.disqualified_new_vars.keyIterator();
        while (disq_it.next()) |key_ptr| {
            _ = self.new_array_var_ids.remove(key_ptr.*);
            _ = self.new_single_var_ids.remove(key_ptr.*);
        }
        try self.propagatePtrUsage();
    }

    fn indexDecl(
        self: *CppTranslator,
        node: std.json.Value,
        scope_counts: *std.StringHashMapUnmanaged(usize),
        owner_record_name: ?[]const u8,
    ) !void {
        const kind = ClangAst.getKind(node);
        if (ClangAst.getBool(node, "isImplicit")) return;

        // Let `current_source_file` flow forward across sibling declarations
        // (mirroring Clang's pre-order `LastLocFilename` compression).
        if (ClangAst.getNodeFile(node)) |nf| {
            if (!ClangAst.isSystemHeader(nf)) self.current_source_file = nf;
        }

        const node_id = ClangAst.getId(node);
        if (node_id.len > 0) {
            try self.user_decl_ids.put(self.arena, node_id, {});
            try self.decl_nodes_by_id.put(self.arena, node_id, node);
            if (self.current_source_file) |sf| {
                try self.decl_source_files.put(self.arena, node_id, sf);
            }
        }

        if (std.mem.eql(u8, kind, "NamespaceDecl") or std.mem.eql(u8, kind, "LinkageSpecDecl")) {
            const raw_ns = ClangAst.getStr(node, "name");
            const is_named_ns = std.mem.eql(u8, kind, "NamespaceDecl") and raw_ns != null and raw_ns.?.len > 0;
            if (is_named_ns) {
                const n = raw_ns.?;
                // Skip mock `namespace std` blocks so lifted STL decls are not
                // treated as user-defined functions/types.
                if (std.mem.eql(u8, n, "std")) return;
                try self.ns_stack.append(self.arena, n);
            }
            defer if (is_named_ns) {
                _ = self.ns_stack.pop();
            };

            // Named namespaces share an overload counter across all reopened blocks
            // of the same namespace path; anonymous namespaces and `extern "C"`
            // share the enclosing scope's overload counter directly.
            const child_counts = if (is_named_ns)
                try self.getOrCreateNsScopeCounts()
            else
                scope_counts;
            for (ClangAst.getInner(node)) |child| {
                try self.indexDecl(child, child_counts, null);
            }
            return;
        }

        if (std.mem.eql(u8, kind, "VarDecl")) {
            if (owner_record_name) |rn| {
                if (node_id.len > 0) {
                    try self.decl_owner_record.put(self.arena, node_id, rn);
                    try self.recordDeclNs(node_id);
                }
            } else if (node_id.len > 0) {
                try self.recordDeclNs(node_id);
            }
            return;
        }

        if (std.mem.eql(u8, kind, "EnumDecl")) {
            const eid = ClangAst.getId(node);
            const enum_name = ClangAst.getStr(node, "name") orelse "";
            const underlying_zig = if (ClangAst.getFixedUnderlyingType(node)) |ft|
                try self.translateType(ft, false)
            else
                "i32";
            if (enum_name.len > 0) {
                try self.user_type_names.put(self.arena, enum_name, {});
                try self.enum_underlying_types.put(self.arena, enum_name, underlying_zig);
                const qual_enum = try self.qualifyWithCurrentNs(enum_name);
                if (!std.mem.eql(u8, qual_enum, enum_name)) {
                    try self.enum_underlying_types.put(self.arena, qual_enum, underlying_zig);
                }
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
                try self.recordDeclNs(rec_id);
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
            var all_virtual_pure = true;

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
                        if (!ClangAst.getBool(child, "pure")) all_virtual_pure = false;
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

            // Register pure abstract interface classes (no fields + all virtual
            // methods are pure virtual) as idiomatic Zig VTable interfaces.
            if (ClangAst.getBool(node, "completeDefinition") and
                field_names.items.len == 0 and
                virtual_methods.items.len > 0 and
                all_virtual_pure and
                ClangAst.getBases(node).len == 0)
            {
                const ns_copy = try self.arena.dupe([]const u8, self.ns_stack.items);
                const info: VTableInterfaceInfo = .{
                    .name = rec_name,
                    .ns_path = ns_copy,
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

        if (std.mem.eql(u8, kind, "CXXMethodDecl") or std.mem.eql(u8, kind, "CXXConversionDecl")) {
            const qual_type = ClangAst.getQualType(node);
            const is_const = std.mem.endsWith(u8, std.mem.trimEnd(u8, qual_type, " "), "const");
            const id = ClangAst.getId(node);
            if (is_const) try self.method_is_const.put(self.arena, id, {});

            const raw_name = ClangAst.getStr(node, "name") orelse "";
            const is_op = (try mapCppOperatorName(self.arena, raw_name)) != null;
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
            const mapped_base = (try mapCppOperatorName(self.arena, raw_name)) orelse raw_name;
            const zig_name = try nextDisambiguatedName(self.arena, scope_counts, mapped_base);
            try self.decl_zig_names.put(self.arena, id, zig_name);
            try self.indexParams(node);
            return;
        }

        if (std.mem.eql(u8, kind, "FunctionDecl")) {
            const id = ClangAst.getId(node);
            if (ClangAst.getStr(node, "previousDecl")) |prev_id| {
                try self.out_of_line_defs.put(self.arena, prev_id, node);
                if (self.decl_nodes_by_id.get(prev_id)) |prev_node| {
                    try self.forward_fn_decls.put(self.arena, id, prev_node);
                }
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
            const mapped_base = (try mapCppOperatorName(self.arena, raw_name)) orelse raw_name;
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
            if (bases.len > 0) {
                var vt_bases: std.ArrayList([]const u8) = .empty;
                var other_bases: std.ArrayList([]const u8) = .empty;
                for (bases) |b| {
                    const bty = ClangAst.getQualType(b);
                    const clean_base = stripTypeQualifiers(bty);
                    if (self.vtable_interfaces.contains(clean_base)) {
                        try vt_bases.append(self.arena, clean_base);
                    } else if (clean_base.len > 0) {
                        try other_bases.append(self.arena, clean_base);
                    }
                }
                if (vt_bases.items.len > 0) {
                    try self.derived_from_interfaces.put(self.arena, ClangAst.getId(node), try vt_bases.toOwnedSlice(self.arena));
                }
                if (other_bases.items.len > 0) {
                    try self.non_vtable_bases.put(self.arena, ClangAst.getId(node), try other_bases.toOwnedSlice(self.arena));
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

    /// Resolves local variable and parameter shadowing per function body so any
    /// identifier colliding with a file-scope declaration picks the first unused
    /// `<name>_val`, `<name>_val_2`, ... avoiding sibling locals in the same function.
    fn resolveShadowingInSubtree(self: *CppTranslator, node: std.json.Value) !void {
        const kind = ClangAst.getKind(node);
        if (ClangAst.getBool(node, "isImplicit")) return;
        if (std.mem.eql(u8, kind, "NamespaceDecl") and
            std.mem.eql(u8, ClangAst.getStr(node, "name") orelse "", "std")) return;

        if (std.mem.eql(u8, kind, "FunctionDecl") or
            std.mem.eql(u8, kind, "CXXMethodDecl") or
            std.mem.eql(u8, kind, "CXXConstructorDecl") or
            std.mem.eql(u8, kind, "CXXDestructorDecl"))
        {
            const fn_id = ClangAst.getId(node);
            const fn_zig_name = self.decl_zig_names.get(fn_id) orelse
                (if (std.mem.eql(u8, kind, "CXXConstructorDecl"))
                    "init"
                else if (std.mem.eql(u8, kind, "CXXDestructorDecl"))
                    "deinit"
                else
                    (ClangAst.getStr(node, "name") orelse ""));
            var local_names: std.StringHashMapUnmanaged(void) = .empty;
            var decls_in_fn: std.ArrayList(std.json.Value) = .empty;
            try self.collectFnLocalDecls(node, &local_names, &decls_in_fn);
            for (decls_in_fn.items) |d| {
                const did = ClangAst.getId(d);
                if (self.top_level_var_ids.contains(did)) continue;
                const raw = ClangAst.getStr(d, "name") orelse continue;
                if (raw.len == 0 or std.mem.startsWith(u8, raw, "__")) continue;
                const shadows_enclosing = (fn_zig_name.len > 0 and std.mem.eql(u8, raw, fn_zig_name)) or
                    std.mem.eql(u8, raw, "Self");
                if (self.top_level_global_names.contains(raw) or shadows_enclosing) {
                    const chosen = try self.pickNonShadowingName(raw, &local_names);
                    try self.decl_zig_names.put(self.arena, did, chosen);
                    try local_names.put(self.arena, chosen, {});
                }
            }
            return;
        }
        for (ClangAst.getInner(node)) |c| {
            try self.resolveShadowingInSubtree(c);
        }
    }

    fn collectFnLocalDecls(
        self: *CppTranslator,
        node: std.json.Value,
        names: *std.StringHashMapUnmanaged(void),
        out_decls: *std.ArrayList(std.json.Value),
    ) !void {
        const kind = ClangAst.getKind(node);
        if (std.mem.eql(u8, kind, "ParmVarDecl") or std.mem.eql(u8, kind, "VarDecl")) {
            if (ClangAst.getStr(node, "name")) |nm| {
                if (nm.len > 0) try names.put(self.arena, nm, {});
            }
            try out_decls.append(self.arena, node);
        }
        for (ClangAst.getInner(node)) |c| {
            try self.collectFnLocalDecls(c, names, out_decls);
        }
    }

    fn pickNonShadowingName(
        self: *CppTranslator,
        base: []const u8,
        local_names: *const std.StringHashMapUnmanaged(void),
    ) ![]const u8 {
        const first = try self.arena.print("{s}_val", .{base});
        if (!self.top_level_global_names.contains(first) and !local_names.contains(first)) {
            return first;
        }
        var n: usize = 2;
        while (true) : (n += 1) {
            const cand = try self.arena.print("{s}_val_{d}", .{ base, n });
            if (!self.top_level_global_names.contains(cand) and !local_names.contains(cand)) {
                return cand;
            }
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
            if (self.derived_from_interfaces.get(ClangAst.getId(node))) |base_names| {
                for (base_names) |base_name| {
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
                const dqt = ClangAst.getDesugaredQualType(child);
                const is_ref = isReferenceType(qt);
                const is_ptr = isPointerType(qt);
                const pid = ClangAst.getId(child);
                try self.user_decl_ids.put(self.arena, pid, {});
                try ref_flags.append(self.arena, is_ref);
                try ptr_flags.append(self.arena, is_ptr);
                try param_ids.append(self.arena, pid);

                if (is_ref) try self.ref_var_ids.put(self.arena, pid, {});
                if (isStlLiftedType(qt) or isStlLiftedType(dqt)) try self.stl_lifted_ids.put(self.arena, pid, {});
                if (isStlVectorType(qt) or isStlVectorType(dqt)) try self.stl_vector_ids.put(self.arena, pid, {});
                if (isStlOptionalType(qt) or isStlOptionalType(dqt)) try self.stl_optional_ids.put(self.arena, pid, {});
                if (isCheckedNumericType(qt) or isCheckedNumericType(dqt)) try self.checked_numeric_ids.put(self.arena, pid, {});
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
    /// - which `new`/`new[]` local vars can safely lower to `[]T`/`*T` vs must stay raw ptrs
    /// - lambda `operator()` params/mutability and range-for container mutability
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
            const dqt = ClangAst.getDesugaredQualType(node);
            if (vid.len > 0) try self.user_decl_ids.put(self.arena, vid, {});
            if (isReferenceType(qt) and !self.isVTableInterfaceRefOrPtr(qt)) {
                try self.ref_var_ids.put(self.arena, vid, {});
            }
            if (isStlLiftedType(qt) or isStlLiftedType(dqt)) try self.stl_lifted_ids.put(self.arena, vid, {});
            if (isStlVectorType(qt) or isStlVectorType(dqt)) {
                try self.stl_vector_ids.put(self.arena, vid, {});
            }
            if (isStlOptionalType(qt) or isStlOptionalType(dqt)) try self.stl_optional_ids.put(self.arena, vid, {});
            if (isCheckedNumericType(qt) or isCheckedNumericType(dqt)) try self.checked_numeric_ids.put(self.arena, vid, {});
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
                    // Mutable lambdas require `var lam` so `lam.call(...)` can take `*@This()`.
                    if (isLambdaMutable(init_unwrapped)) {
                        try self.mutated_var_ids.put(self.arena, vid, {});
                    }
                } else if (isPointerType(qt)) {
                    // Aliasing a `new`/`new[]` var into another pointer var (`int* saved = p;`)
                    // disqualifies slice/non-null promotion so both pointers share compatible types.
                    try self.disqualifyNewVarIfDeclRef(inner[0]);
                    if (isNullLiteralExpr(inner[0])) {
                        try self.nullable_ptr_ids.put(self.arena, vid, {});
                    }
                    if (extractDeclOrMemberId(inner[0])) |src_id| {
                        try self.ptr_flow_edges.append(self.arena, .{ .dst = vid, .src = src_id });
                    }
                }
            }
            if (!isPointerType(qt) and !isReferenceType(qt) and
                !isStlLiftedType(qt) and !isStlVectorType(qt) and !isStlOptionalType(qt) and
                self.typeHasDestructor(qt))
            {
                // RAII `defer x.deinit()` requires `var x` for `*Self`.
                try self.mutated_var_ids.put(self.arena, vid, {});
            }
        } else if (std.mem.eql(u8, kind, "CXXCtorInitializer")) {
            if (ClangAst.getAnyInitId(node)) |dst_id| {
                if (inner.len > 0) {
                    if (extractDeclOrMemberId(inner[0])) |src_id| {
                        try self.ptr_flow_edges.append(self.arena, .{ .dst = dst_id, .src = src_id });
                    }
                }
            }
        } else if (std.mem.eql(u8, kind, "ReturnStmt")) {
            if (inner.len > 0) {
                try self.disqualifyNewVarIfDeclRef(inner[0]);
                if (extractReturnedVarId(inner[0])) |rid| {
                    try self.returned_var_ids.put(self.arena, rid, {});
                }
            }
        } else if (std.mem.eql(u8, kind, "CXXConstructExpr") or
            std.mem.eql(u8, kind, "CXXTemporaryObjectExpr"))
        {
            // Creating a mutable `pdfium::span<T>` over a local value array (`span(msglen)`)
            // takes `&msglen`, so mark the underlying array variable as mutated (`var`).
            // Do NOT mark an existing span parameter/variable mutated when copied by value!
            const qt = ClangAst.getQualType(node);
            const dqt = ClangAst.getDesugaredQualType(node);
            if ((isSpanType(qt) or isSpanType(dqt)) and !isConstSpanType(dqt) and !isConstSpanType(qt)) {
                if (inner.len >= 1) {
                    const a0 = unwrapCastsAndParens(inner[0]);
                    const a0_qt = ClangAst.getQualType(a0);
                    const a0_dqt = ClangAst.getDesugaredQualType(a0);
                    if (!self.isSpanExpr(inner[0]) and
                        (isFixedArrayType(a0_qt) or isFixedArrayType(a0_dqt) or isStdArrayType(a0_qt) or isStdArrayType(a0_dqt)))
                    {
                        try self.markExprMutated(inner[0]);
                    }
                }
            }
        } else if (std.mem.eql(u8, kind, "CXXForRangeStmt")) {
            // If the range-for loop variable is a non-const reference (`for (int& e : arr)`),
            // mark the underlying range expression as mutated so `arr` becomes `var`.
            if (inner.len >= 2) {
                var range_e: ?std.json.Value = null;
                var loop_v: ?std.json.Value = null;
                for (inner[0 .. inner.len - 1]) |c| {
                    if (!std.mem.eql(u8, ClangAst.getKind(c), "DeclStmt")) continue;
                    const di = ClangAst.getInner(c);
                    if (di.len == 0) continue;
                    const vd = di[0];
                    if (!std.mem.eql(u8, ClangAst.getKind(vd), "VarDecl")) continue;
                    const vn = ClangAst.getStr(vd, "name") orelse "";
                    if (std.mem.startsWith(u8, vn, "__range")) {
                        const vdi = ClangAst.getInner(vd);
                        if (vdi.len > 0) range_e = vdi[0];
                    } else if (!std.mem.startsWith(u8, vn, "__")) {
                        loop_v = vd;
                    }
                }
                if (range_e != null and loop_v != null) {
                    const lv_qt = ClangAst.getQualType(loop_v.?);
                    // Only value arrays (`[N]T` / `std::array`) require `var` when
                    // taking `|*e|` via `for (&arr)`; slices (`[]T`) iterate mutably as `const`.
                    if (isReferenceType(lv_qt) and !isConstPointee(lv_qt) and !self.isSpanExpr(range_e.?)) {
                        try self.markExprMutated(range_e.?);
                    }
                }
            }
        } else if (std.mem.eql(u8, kind, "ImplicitCastExpr")) {
            const cast_kind = ClangAst.getStr(node, "castKind") orelse "";
            if (std.mem.eql(u8, cast_kind, "PointerToBoolean") and inner.len >= 1) {
                try self.disqualifyNewVarIfDeclRef(inner[0]);
                try self.markPtrNullable(inner[0]);
            }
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
            // Index lambda `operator()` params & constness so `lam(ref_arg)`
            // marks ref arguments mutated and emits `&ref_arg` at call sites!
            if (inner.len >= 2 and std.mem.eql(u8, ClangAst.getKind(inner[0]), "CXXRecordDecl")) {
                var field_idx: usize = 0;
                const cap_exprs = inner[1 .. inner.len - 1];
                for (ClangAst.getInner(inner[0])) |m| {
                    const mk = ClangAst.getKind(m);
                    if (std.mem.eql(u8, mk, "CXXMethodDecl") and
                        std.mem.eql(u8, ClangAst.getStr(m, "name") orelse "", "operator()"))
                    {
                        const mid = ClangAst.getId(m);
                        if (mid.len > 0) {
                            try self.user_decl_ids.put(self.arena, mid, {});
                            try self.member_op_ids.put(self.arena, mid, {});
                            const mqt = ClangAst.getQualType(m);
                            if (std.mem.endsWith(u8, std.mem.trimEnd(u8, mqt, " "), "const")) {
                                try self.method_is_const.put(self.arena, mid, {});
                            }
                            try self.indexParams(m);
                        }
                    } else if (std.mem.eql(u8, mk, "FieldDecl")) {
                        if (field_idx < cap_exprs.len) {
                            const fqt = ClangAst.getQualType(m);
                            if (isReferenceType(fqt) and !std.mem.startsWith(u8, fqt, "const ")) {
                                try self.markExprMutated(cap_exprs[field_idx]);
                            }
                        }
                        field_idx += 1;
                    }
                }
            }
        } else if (std.mem.eql(u8, kind, "BinaryOperator") or
            std.mem.eql(u8, kind, "CompoundAssignOperator"))
        {
            const op = ClangAst.getStr(node, "opcode") orelse "";
            if (isAssignmentOp(op) and inner.len >= 1) {
                try self.markExprMutated(inner[0]);
                // Direct reassignment of a `new`/`new[]` pointer disqualifies `[]T`/`*T`.
                try self.disqualifyNewVarIfDeclRef(inner[0]);
                if (inner.len >= 2) {
                    if (isNullLiteralExpr(inner[1])) {
                        try self.markPtrNullable(inner[0]);
                    }
                    if (isPointerType(ClangAst.getQualType(inner[0]))) {
                        try self.disqualifyNewVarIfDeclRef(inner[1]);
                        if (extractDeclOrMemberId(inner[0])) |dst_id| {
                            if (extractDeclOrMemberId(inner[1])) |src_id| {
                                try self.ptr_flow_edges.append(self.arena, .{ .dst = dst_id, .src = src_id });
                            }
                        }
                    }
                }
            }
            if ((std.mem.eql(u8, op, "==") or std.mem.eql(u8, op, "!=")) and inner.len >= 2) {
                if (isNullLiteralExpr(inner[0])) {
                    try self.disqualifyNewVarIfDeclRef(inner[1]);
                    try self.markPtrNullable(inner[1]);
                } else if (isNullLiteralExpr(inner[1])) {
                    try self.disqualifyNewVarIfDeclRef(inner[0]);
                    try self.markPtrNullable(inner[0]);
                }
            }
            if ((std.mem.eql(u8, op, "+") or std.mem.eql(u8, op, "-") or
                std.mem.eql(u8, op, "+=") or std.mem.eql(u8, op, "-=")) and inner.len >= 1)
            {
                if (isPointerType(ClangAst.getQualType(inner[0]))) {
                    try self.markPtrIndexed(inner[0]);
                    try self.disqualifyNewVarIfDeclRef(inner[0]);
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
                    try self.disqualifyNewVarIfDeclRef(inner[0]);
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
                if (findCalleeName(inner[0])) |cname| {
                    if (std.mem.eql(u8, cname, "Copy") and inner.len == 3 and
                        self.isCopyableContainerExpr(inner[1]) and self.isCopyableContainerExpr(inner[2]))
                    {
                        if (!self.isSpanExpr(inner[2])) try self.markExprMutated(inner[2]);
                    } else if ((std.mem.eql(u8, cname, "Fill") or std.mem.eql(u8, cname, "fill")) and
                        inner.len == 3 and self.isCopyableContainerExpr(inner[1]))
                    {
                        if (!self.isSpanExpr(inner[1])) try self.markExprMutated(inner[1]);
                    } else if (std.mem.eql(u8, cname, "swap") and inner.len >= 3) {
                        try self.markExprMutated(inner[1]);
                        try self.markExprMutated(inner[2]);
                    }
                }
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
                const op_name = findCalleeName(inner[0]) orelse "";
                // Reassignment or compound assignment on any lifted/external type
                // (e.g. `data = data.subspan(fill)`, `pitch *= width`) mutates LHS!
                if (std.mem.eql(u8, op_name, "operator=") or isCompoundAssignOpName(op_name)) {
                    try self.markExprMutated(inner[1]);
                }
                // `std::ranges::fill(dst, val)` invokes `operator()` on CPO `fill`.
                if (std.mem.eql(u8, op_name, "operator()") and inner.len >= 4) {
                    const cpo_name = findCalleeName(inner[1]) orelse "";
                    if (std.mem.eql(u8, cpo_name, "fill")) {
                        if (!self.isSpanExpr(inner[2])) try self.markExprMutated(inner[2]);
                    }
                }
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

    /// Fixed-point propagation of `indexed_ptr_ids` (bidirectional across
    /// pointer assignments/ctor-inits) and `nullable_ptr_ids` (forward from
    /// source to destination) so e.g. `PtrHolder(double* p_) : p(p_) {}` matches
    /// `p: [*]f64` and `int* saved = mut_arr;` matches `?[*]i32`.
    fn propagatePtrUsage(self: *CppTranslator) !void {
        var changed = true;
        var iters: usize = 0;
        while (changed and iters < 16) : (iters += 1) {
            changed = false;
            for (self.ptr_flow_edges.items) |edge| {
                if (self.indexed_ptr_ids.contains(edge.dst) and !self.indexed_ptr_ids.contains(edge.src)) {
                    try self.indexed_ptr_ids.put(self.arena, edge.src, {});
                    changed = true;
                }
                if (self.indexed_ptr_ids.contains(edge.src) and !self.indexed_ptr_ids.contains(edge.dst)) {
                    try self.indexed_ptr_ids.put(self.arena, edge.dst, {});
                    changed = true;
                }
                if (self.nullable_ptr_ids.contains(edge.src) and !self.nullable_ptr_ids.contains(edge.dst)) {
                    try self.nullable_ptr_ids.put(self.arena, edge.dst, {});
                    changed = true;
                }
            }
        }
    }

    fn disqualifyNewVarIfDeclRef(self: *CppTranslator, expr: std.json.Value) !void {
        const u = unwrapCastsAndParens(expr);
        if (std.mem.eql(u8, ClangAst.getKind(u), "DeclRefExpr")) {
            if (ClangAst.getRefDecl(u)) |rd| {
                const rid = ClangAst.getId(rd);
                if (rid.len > 0) try self.disqualified_new_vars.put(self.arena, rid, {});
            }
        }
    }

    fn markPtrNullable(self: *CppTranslator, expr: std.json.Value) !void {
        const u = unwrapCastsAndParens(expr);
        if (std.mem.eql(u8, ClangAst.getKind(u), "DeclRefExpr")) {
            if (ClangAst.getRefDecl(u)) |rd| {
                const rid = ClangAst.getId(rd);
                if (rid.len > 0) try self.nullable_ptr_ids.put(self.arena, rid, {});
            }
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
                const base_u = unwrapCastsAndParens(sub[0]);
                const base_qt = ClangAst.getQualType(base_u);
                const base_dqt = ClangAst.getDesugaredQualType(base_u);
                if (!isPointerType(base_qt) and !isSpanType(base_qt) and !isSpanType(base_dqt) and !self.isNewArrayExpr(sub[0])) {
                    try self.markExprMutated(sub[0]);
                }
            }
        } else if (std.mem.eql(u8, k, "CXXOperatorCallExpr")) {
            // Deep mutability for `std::array` subscript writes (`ctx.total[0] = 0;`,
            // `iv[i] = ct[i];`): recurse into the base value container, while NOT
            // falsely marking slice/span headers (`data[i] = 0;`) as mutated.
            const sub = ClangAst.getInner(unwrapped);
            if (sub.len >= 2) {
                const op_name = findCalleeName(sub[0]) orelse "";
                if (std.mem.eql(u8, op_name, "operator[]")) {
                    const base_u = unwrapCastsAndParens(sub[1]);
                    const base_qt = ClangAst.getQualType(base_u);
                    const base_dqt = ClangAst.getDesugaredQualType(base_u);
                    if (!isPointerType(base_qt) and !isSpanType(base_qt) and !isSpanType(base_dqt) and !self.isStlVectorExpr(base_u)) {
                        try self.markExprMutated(sub[1]);
                    }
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
        // Pre-seed `current_source_file` from the first non-null decl file;
        // per-declaration origin files are also tracked in `decl_source_files`
        // so merged reopened namespaces keep accurate comment/range origins.
        if (decl_files.len > 0) {
            if (decl_files[0]) |f| self.current_source_file = f;
        }
        try self.emitDeclList(decls, 0, null);
    }

    /// Emits a compact, zero-allocation `CheckedNumeric(comptime T: type)` helper
    /// lazily (only when referenced by PDFium/Chromium `FX_SAFE_*` / `CheckedNumeric<T>`).
    ///
    /// Why `i128` intermediate + `toI128` unwrapping:
    /// Chromium's `base::CheckedNumeric<T>` supports:
    /// - mixed-sign arithmetic (e.g. `CheckedNumeric(u32)(10) += -3` == `7`,
    ///   `CheckedNumeric(u32)(0) *= -1` == `0`, while `2 += -5` becomes invalid),
    /// - `INT_MIN / -1` marking invalid rather than trapping, and
    /// - cross-type `CheckedNumeric<U>` operands in constructors and compound ops.
    /// Evaluating via `i128` + `std.math.cast(T, ...)` handles all three cleanly
    /// for every <=64-bit integer type with zero heap allocation.
    fn emitCheckedNumericHelper(self: *CppTranslator, dst: *std.ArrayList(u8)) !void {
        const helper = try self.arena.print(
            \\fn CheckedNumeric(comptime T: type) type {{
            \\    return struct {{
            \\        value: ?T = null,
            \\
            \\        const Self = @This();
            \\
            \\        fn toI128(v: anytype) ?i128 {{
            \\            const V = @TypeOf(v);
            \\            return switch (@typeInfo(V)) {{
            \\                .@"struct" => if (@hasField(V, "value")) blk: {{
            \\                    const inner = v.value orelse break :blk null;
            \\                    break :blk toI128(inner);
            \\                }} else null,
            \\                .int, .comptime_int => {s}.math.cast(i128, v),
            \\                else => null,
            \\            }};
            \\        }}
            \\
            \\        pub fn init(v: anytype) Self {{
            \\            const V = @TypeOf(v);
            \\            if (@typeInfo(V) == .@"struct" and @hasField(V, "value")) {{
            \\                const inner = v.value orelse return .{{ .value = null }};
            \\                return .{{ .value = {s}.math.cast(T, inner) }};
            \\            }}
            \\            return .{{ .value = {s}.math.cast(T, v) }};
            \\        }}
            \\
            \\        pub fn isValid(self: Self) bool {{
            \\            return self.value != null;
            \\        }}
            \\
            \\        pub fn valueOrDie(self: Self) T {{
            \\            return self.value orelse @panic("CheckedNumeric overflow");
            \\        }}
            \\
            \\        pub fn valueOrDefault(self: Self, default_val: T) T {{
            \\            return self.value orelse default_val;
            \\        }}
            \\
            \\        pub fn addAssign(self: *Self, rhs: anytype) void {{
            \\            const a = self.value orelse return;
            \\            const ai = {s}.math.cast(i128, a) orelse {{
            \\                self.value = null;
            \\                return;
            \\            }};
            \\            const bi = toI128(rhs) orelse {{
            \\                self.value = null;
            \\                return;
            \\            }};
            \\            const res = @addWithOverflow(ai, bi);
            \\            self.value = if (res[1] != 0) null else {s}.math.cast(T, res[0]);
            \\        }}
            \\
            \\        pub fn subAssign(self: *Self, rhs: anytype) void {{
            \\            const a = self.value orelse return;
            \\            const ai = {s}.math.cast(i128, a) orelse {{
            \\                self.value = null;
            \\                return;
            \\            }};
            \\            const bi = toI128(rhs) orelse {{
            \\                self.value = null;
            \\                return;
            \\            }};
            \\            const res = @subWithOverflow(ai, bi);
            \\            self.value = if (res[1] != 0) null else {s}.math.cast(T, res[0]);
            \\        }}
            \\
            \\        pub fn mulAssign(self: *Self, rhs: anytype) void {{
            \\            const a = self.value orelse return;
            \\            const ai = {s}.math.cast(i128, a) orelse {{
            \\                self.value = null;
            \\                return;
            \\            }};
            \\            const bi = toI128(rhs) orelse {{
            \\                self.value = null;
            \\                return;
            \\            }};
            \\            const res = @mulWithOverflow(ai, bi);
            \\            self.value = if (res[1] != 0) null else {s}.math.cast(T, res[0]);
            \\        }}
            \\
            \\        pub fn divAssign(self: *Self, rhs: anytype) void {{
            \\            const a = self.value orelse return;
            \\            const ai = {s}.math.cast(i128, a) orelse {{
            \\                self.value = null;
            \\                return;
            \\            }};
            \\            const bi = toI128(rhs) orelse {{
            \\                self.value = null;
            \\                return;
            \\            }};
            \\            if (bi == 0) {{
            \\                self.value = null;
            \\                return;
            \\            }}
            \\            const q = {s}.math.divTrunc(i128, ai, bi) catch {{
            \\                self.value = null;
            \\                return;
            \\            }};
            \\            self.value = {s}.math.cast(T, q);
            \\        }}
            \\    }};
            \\}}
            \\
            \\
        , .{
            self.std_alias, self.std_alias, self.std_alias,
            self.std_alias, self.std_alias, self.std_alias,
            self.std_alias, self.std_alias, self.std_alias,
            self.std_alias, self.std_alias, self.std_alias,
        });
        try dst.appendSlice(self.arena, helper);
    }

    /// Emits minimal `extern "c"` declarations (plus `opaque {}` placeholders for
    /// referenced C structs like `FILE`) ONLY for external system symbols actually
    /// called or referenced by user code, avoiding giant header dumps.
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
            const line = try self.arena.print("extern \"c\" var {s}: {s};\n", .{ try escapeZigIdent(self.arena, v.name), zig_ty });
            try decls_buf.appendSlice(self.arena, line);
        }
        for (self.auto_extern_fns_list.items) |f| {
            try self.emitAutoExternFnSig(&decls_buf, f);
        }

        for (self.opaque_c_types_list.items) |tname| {
            const line = try self.arena.print("pub const {s} = opaque {{}};\n", .{try escapeZigIdent(self.arena, tname)});
            try dst.appendSlice(self.arena, line);
        }
        try dst.appendSlice(self.arena, decls_buf.items);
        try dst.append(self.arena, '\n');
    }

    fn emitAutoExternFnSig(self: *CppTranslator, dst: *std.ArrayList(u8), f: AutoExternFn) !void {
        const qt = stripNoexcept(f.qual_type);
        const ret_s = extractReturnType(qt);
        const ret_ty = try self.translateExternType(ret_s);

        const prefix = try self.arena.print("extern \"c\" fn {s}(", .{try escapeZigIdent(self.arena, f.name)});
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
                    try self.emitMergedNamespace(decl, ns_name, merged_children.items, indent);
                    continue;
                }
            }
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

        const vis = self.declVisibility();
        try self.emitNodeComments(first_node, indent, true);
        try self.writeIndent(indent);
        try self.print("{s}const {s} = struct {{\n", .{ vis, try escapeZigIdent(self.arena, name) });
        try self.emitDeclList(children, indent + 1, null);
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
            try self.emitDeclList(ClangAst.getInner(node), indent, null);
            return;
        }
        try self.emitMergedNamespace(node, raw_name.?, ClangAst.getInner(node), indent);
    }

    fn declVisibility(self: *const CppTranslator) []const u8 {
        return if (self.in_anonymous_ns > 0) "" else "pub ";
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
        try self.print("{s}const {s} = {s};\n", .{ self.declVisibility(), try escapeZigIdent(self.arena, name), zig_ty });
    }

    fn emitGlobalVar(self: *CppTranslator, node: std.json.Value, indent: usize) !void {
        const name = ClangAst.getStr(node, "name") orelse return;
        const qt = ClangAst.getQualType(node);
        const dqt = ClangAst.getDesugaredQualType(node);
        const is_const = std.mem.startsWith(u8, qt, "const ") or ClangAst.getBool(node, "constexpr");
        const eff_qt = if (isStdArrayType(dqt) or isCheckedNumericType(dqt) or isSpanType(dqt)) dqt else qt;
        const zig_ty = try self.translateType(eff_qt, self.indexed_ptr_ids.contains(ClangAst.getId(node)));
        const kw = if (is_const) "const" else "var";

        try self.emitNodeComments(node, indent, true);
        try self.writeIndent(indent);
        try self.print("{s}{s} {s}: {s} = ", .{ self.declVisibility(), kw, try escapeZigIdent(self.arena, name), zig_ty });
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
        try self.print("{s}const {s} = enum({s}) {{\n", .{ self.declVisibility(), try escapeZigIdent(self.arena, name), underlying });

        for (ClangAst.getInner(node)) |child| {
            if (!std.mem.eql(u8, ClangAst.getKind(child), "EnumConstantDecl")) continue;
            const raw_name = ClangAst.getStr(child, "name") orelse continue;
            const tag = try toZigEnumTag(self.arena, raw_name);

            try self.emitNodeComments(child, indent + 1, true);
            try self.writeIndent(indent + 1);
            try self.print("{s}", .{try escapeZigIdent(self.arena, tag)});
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
                try self.print("{s}fn {s}(", .{ self.declVisibility(), try escapeZigIdent(self.arena, raw_name) });
                for (tparams.items, 0..) |tp, idx| {
                    if (idx > 0) try self.write(", ");
                    try self.print("comptime {s}: type", .{try escapeZigIdent(self.arena, tp)});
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
        try self.print("{s}const {s} = struct {{\n", .{ self.declVisibility(), try escapeZigIdent(self.arena, name) });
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
        try self.print("{s}const {s} = struct {{\n", .{ self.declVisibility(), try escapeZigIdent(self.arena, iface.name) });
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
            try self.print("{s}: *const fn (__ctx: {s}", .{ try escapeZigIdent(self.arena, m.zig_name), ctx_ptr_ty });
            for (m.param_ids, m.param_names, m.param_qts) |pid, pname, pqt| {
                const pty = try self.translateType(pqt, self.indexed_ptr_ids.contains(pid));
                try self.print(", {s}: {s}", .{ try escapeZigIdent(self.arena, pname), pty });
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
            try self.print("pub fn {s}(self: {s}", .{ try escapeZigIdent(self.arena, m.zig_name), try escapeZigIdent(self.arena, iface.name) });
            for (m.param_ids, m.param_names, m.param_qts) |pid, pname, pqt| {
                const pty = try self.translateType(pqt, self.indexed_ptr_ids.contains(pid));
                try self.print(", {s}: {s}", .{ try escapeZigIdent(self.arena, pname), pty });
            }
            try self.print(") {s} {{\n", .{ret_ty});

            try self.writeIndent(indent + 2);
            if (!std.mem.eql(u8, ret_ty, "void")) {
                try self.write("return ");
            }
            try self.print("self.vtable.{s}(self.ptr", .{try escapeZigIdent(self.arena, m.zig_name)});
            for (m.param_names) |pname| {
                try self.print(", {s}", .{try escapeZigIdent(self.arena, pname)});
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
        const as_name = try makeAsInterfaceMethodName(self.arena, iface.name);
        const qual_iface = try self.formatQualifiedInterfaceName(iface);
        const self_ptr = if (iface.all_const) "*const Self" else "*Self";
        const ctx_ptr = if (iface.all_const) "*const anyopaque" else "*anyopaque";

        try self.writeIndent(indent);
        try self.print("pub fn {s}(self: {s}) {s} {{\n", .{
            try escapeZigIdent(self.arena, as_name),
            self_ptr,
            qual_iface,
        });
        try self.writeIndent(indent + 1);
        try self.write("const Gen = struct {\n");

        for (iface.methods) |m| {
            const ret_ty = try self.translateType(m.ret_qt, false);
            try self.writeIndent(indent + 2);
            try self.print("fn {s}(__ctx: {s}", .{ try escapeZigIdent(self.arena, m.zig_name), ctx_ptr });
            for (m.param_ids, m.param_names, m.param_qts) |pid, pname, pqt| {
                const pty = try self.translateType(pqt, self.indexed_ptr_ids.contains(pid));
                try self.print(", {s}: {s}", .{ try escapeZigIdent(self.arena, pname), pty });
            }
            try self.print(") {s} {{\n", .{ret_ty});
            try self.writeIndent(indent + 3);
            const obj_ptr = if (m.is_const) "*const Self" else "*Self";
            try self.print("const obj: {s} = @ptrCast(@alignCast(__ctx));\n", .{obj_ptr});
            try self.writeIndent(indent + 3);
            if (!std.mem.eql(u8, ret_ty, "void")) {
                try self.write("return ");
            }
            try self.print("obj.{s}(", .{try escapeZigIdent(self.arena, m.zig_name)});
            for (m.param_names, 0..) |pname, idx| {
                if (idx > 0) try self.write(", ");
                try self.write(try escapeZigIdent(self.arena, pname));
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
            try self.print(".{s} = &Gen.{s},\n", .{ try escapeZigIdent(self.arena, m.zig_name), try escapeZigIdent(self.arena, m.zig_name) });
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

        if (self.options.emit_todos) {
            if (self.non_vtable_bases.get(rec_id)) |concrete_bases| {
                for (concrete_bases) |cb| {
                    try self.writeIndent(indent);
                    try self.print("// TODO(inheritance): concrete base class `{s}` fields/methods not automatically flattened\n", .{cb});
                }
            }
        }

        // Emit fields first (Zig requires fields before decls, or cleanly grouped).
        var has_fields = false;
        for (inner) |child| {
            if (std.mem.eql(u8, ClangAst.getKind(child), "FieldDecl")) {
                has_fields = true;
                const fname = ClangAst.getStr(child, "name") orelse continue;
                const fid = ClangAst.getId(child);
                const qt = ClangAst.getQualType(child);
                const dqt = ClangAst.getDesugaredQualType(child);
                const eff_qt = if (isStdArrayType(dqt) or isSpanType(dqt) or isCheckedNumericType(dqt) or isStlVectorType(dqt)) dqt else qt;
                const zig_ty = try self.translateType(eff_qt, self.indexed_ptr_ids.contains(fid));
                try self.emitNodeComments(child, indent, true);
                try self.writeIndent(indent);
                try self.print("{s}: {s},\n", .{ try escapeZigIdent(self.arena, fname), zig_ty });
            }
        }
        if (has_fields) try self.write("\n");

        try self.writeIndent(indent);
        try self.write("const Self = @This();\n\n");

        // Emit static member constants (`static constexpr int32_t kPermutationLength = 256;`),
        // constructors, destructor, and methods (attaching out-of-line bodies!).
        for (inner) |child| {
            if (ClangAst.getBool(child, "isImplicit")) continue;
            const ck = ClangAst.getKind(child);
            if (std.mem.eql(u8, ck, "VarDecl")) {
                try self.emitStaticMemberConst(child, indent);
            } else if (std.mem.eql(u8, ck, "CXXConstructorDecl")) {
                const def = self.out_of_line_defs.get(ClangAst.getId(child)) orelse child;
                try self.emitConstructor(child, def, indent);
            } else if (std.mem.eql(u8, ck, "CXXDestructorDecl")) {
                const def = self.out_of_line_defs.get(ClangAst.getId(child)) orelse child;
                try self.emitDestructor(child, def, indent);
            } else if (std.mem.eql(u8, ck, "CXXMethodDecl") or std.mem.eql(u8, ck, "CXXConversionDecl")) {
                const def = self.out_of_line_defs.get(ClangAst.getId(child)) orelse child;
                try self.emitMethod(child, def, indent, record_name);
            } else if (std.mem.eql(u8, ck, "EnumDecl") or std.mem.eql(u8, ck, "CXXRecordDecl")) {
                try self.emitDecl(child, indent, record_name);
            }
        }

        // Emit `as<Base>()` adapters for ALL VTable interfaces this class implements.
        if (self.derived_from_interfaces.get(rec_id)) |base_names| {
            for (base_names) |base_name| {
                try self.emitDerivedInterfaceAdapter(base_name, indent);
            }
        }
    }

    /// Emits a C++ `static constexpr` / `static` member variable inside its
    /// owning Zig struct container (`pub const kPermutationLength: i32 = 256;`).
    fn emitStaticMemberConst(self: *CppTranslator, node: std.json.Value, indent: usize) !void {
        const name = ClangAst.getStr(node, "name") orelse return;
        const qt = ClangAst.getQualType(node);
        const dqt = ClangAst.getDesugaredQualType(node);
        const is_const = std.mem.startsWith(u8, qt, "const ") or ClangAst.getBool(node, "constexpr");
        const eff_qt = if (isStdArrayType(dqt) or isSpanType(dqt) or isCheckedNumericType(dqt)) dqt else qt;
        const zig_ty = try self.translateType(eff_qt, false);
        const kw = if (is_const) "const" else "var";

        try self.emitNodeComments(node, indent, true);
        try self.writeIndent(indent);
        try self.print("pub {s} {s}: {s} = ", .{ kw, try escapeZigIdent(self.arena, name), zig_ty });
        const inner = ClangAst.getInner(node);
        if (inner.len > 0) {
            try self.emitExpr(inner[0]);
        } else {
            try self.write("undefined");
        }
        try self.write(";\n\n");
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
        try self.print("pub fn {s}(", .{try escapeZigIdent(self.arena, zig_name)});
        const params = try self.emitParamList(def_node, false, false);
        try self.write(") Self {\n");

        if (body_stmts.len == 0 and inits.items.len == 0) {
            try self.emitUnusedParamDiscards(params, indent + 1);
            try self.writeIndent(indent + 1);
            try self.write("return undefined;\n");
        } else if (body_stmts.len == 0 and inits.items.len > 0) {
            // Pure member-initializer constructor -> clean struct literal `return .{ ... };`
            try self.emitUnusedParamDiscards(params, indent + 1);
            try self.writeIndent(indent + 1);
            try self.write("return .{\n");
            for (inits.items) |ci| {
                const field_name = ClangAst.getAnyInitName(ci) orelse continue;
                const ci_inner = ClangAst.getInner(ci);
                if (ci_inner.len == 0) continue;
                try self.writeIndent(indent + 2);
                try self.print(".{s} = ", .{try escapeZigIdent(self.arena, field_name)});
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
                try self.print("self.{s} = ", .{try escapeZigIdent(self.arena, field_name)});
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
        const ret_qt = extractReturnType(qt);
        const ret_ty = try self.translateType(ret_qt, false);
        const prev_ret_ref = self.current_fn_returns_ref;
        self.current_fn_returns_ref = isReferenceType(ret_qt) and !self.isVTableInterfaceRefOrPtr(ret_qt);
        defer self.current_fn_returns_ref = prev_ret_ref;

        try self.emitNodeComments(decl_node, indent, true);
        if (!std.mem.eql(u8, ClangAst.getId(def_node), ClangAst.getId(decl_node))) {
            try self.emitNodeComments(def_node, indent, true);
        }

        if (is_pure and self.options.emit_todos) {
            try self.writeIndent(indent);
            try self.print("// TODO(virtual): pure virtual method `{s}`\n", .{zig_name});
        }

        try self.writeIndent(indent);
        try self.print("pub fn {s}(", .{try escapeZigIdent(self.arena, zig_name)});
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
                try self.print("_ = {s};\n", .{try escapeZigIdent(self.arena, p.name)});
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
                try self.print("{s}fn {s}(", .{ self.declVisibility(), try escapeZigIdent(self.arena, name) });
                for (tparams.items, 0..) |tp, idx| {
                    if (idx > 0) try self.write(", ");
                    try self.print("comptime {s}: type", .{try escapeZigIdent(self.arena, tp)});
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

        // Emit leading doc comments from any earlier forward declaration first,
        // then any comments directly attached to this definition.
        if (self.forward_fn_decls.get(id)) |fwd_node| {
            try self.emitNodeComments(fwd_node, indent, true);
        }
        try self.emitNodeComments(node, indent, true);

        // GoogleTest `TEST(Suite, Name)` marker function -> native Zig `test "Suite.Name" { ... }`!
        if (body != null and std.mem.startsWith(u8, zig_name, "__zest_gtest_test_")) {
            const raw_test = zig_name["__zest_gtest_test_".len..];
            const test_label = try std.mem.replaceOwned(u8, self.arena, raw_test, "__", ".");
            try self.writeIndent(indent);
            try self.print("test \"{s}\" {{\n", .{test_label});
            try self.emitCompoundContents(body.?, indent + 1);
            try self.writeIndent(indent);
            try self.write("}\n\n");
            return;
        }

        try self.writeIndent(indent);
        if (body == null) {
            const ret_ty = try self.translateExternType(extractReturnType(qt));
            try self.print("{s}extern \"c\" fn {s}(", .{ self.declVisibility(), try escapeZigIdent(self.arena, zig_name) });
            _ = try self.emitParamList(node, false, true);
            if (is_variadic) try self.write(", ...");
            try self.print(") {s};\n", .{ret_ty});
            return;
        }

        const ret_qt = extractReturnType(qt);
        const ret_dqt = extractReturnType(ClangAst.getDesugaredQualType(node));
        const eff_ret_qt = if (isCheckedNumericType(ret_dqt) or isSpanType(ret_dqt) or isStlVectorType(ret_dqt) or isStdArrayType(ret_dqt))
            ret_dqt
        else
            ret_qt;
        const ret_ty = try self.translateType(eff_ret_qt, false);
        const prev_ret_ref = self.current_fn_returns_ref;
        self.current_fn_returns_ref = isReferenceType(ret_qt) and !self.isVTableInterfaceRefOrPtr(ret_qt);
        defer self.current_fn_returns_ref = prev_ret_ref;
        if (is_extern_c) {
            try self.print("{s}export fn {s}(", .{ self.declVisibility(), try escapeZigIdent(self.arena, zig_name) });
        } else {
            try self.print("{s}fn {s}(", .{ self.declVisibility(), try escapeZigIdent(self.arena, zig_name) });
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
        /// Unique parameter name emitted in the signature when `is_reassigned`
        /// is true (e.g. `x_arg`, `x_arg_1`, ...) avoiding collisions with
        /// sibling parameters.
        arg_name: []const u8 = "",
        is_used: bool,
        /// True when a by-value C++ parameter is reassigned, address-taken, or
        /// mutated in the body (Zig parameters are immutable, so we emit
        /// `<arg_name>: T` in the signature and `var p = <arg_name>;` at entry).
        is_reassigned: bool = false,
    };

    fn emitParamList(
        self: *CppTranslator,
        fn_node: std.json.Value,
        has_leading: bool,
        is_extern_c_proto: bool,
    ) ![]const ParamInfo {
        // First collect every parameter name in this signature so any synthetic
        // `_arg` shadow name never collides with an existing parameter (`x`, `x_arg`).
        var used_param_names: std.StringHashMapUnmanaged(void) = .empty;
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

        const body_stmt = findCompoundStmt(fn_node);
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
            const eff_qt = if (isSpanType(dqt) or isCheckedNumericType(dqt) or isStdArrayType(dqt) or isStlVectorType(dqt) or isStrictNumericType(dqt))
                dqt
            else
                qt;
            const zig_ty = if (is_extern_c_proto)
                try self.translateExternType(qt)
            else
                try self.translateVarType(eff_qt, pid);
            // Clang leaves `isUsed: false` on parameters of uninstantiated
            // `FunctionTemplateDecl` patterns even when the body references them.
            const is_used = ClangAst.getBool(child, "isUsed") or
                (body_stmt != null and subtreeUsesDeclId(body_stmt.?, pid));
            const is_reassigned = !is_extern_c_proto and
                !self.ref_var_ids.contains(pid) and
                self.mutated_var_ids.contains(pid);

            var chosen_arg_name: []const u8 = "";
            if (is_reassigned) {
                chosen_arg_name = try pickUniqueParamShadowName(self.arena, pname, &used_param_names);
                try used_param_names.put(self.arena, chosen_arg_name, {});
                try self.print("{s}: {s}", .{ try escapeZigIdent(self.arena, chosen_arg_name), zig_ty });
            } else {
                try self.print("{s}: {s}", .{ try escapeZigIdent(self.arena, pname), zig_ty });
            }
            try params.append(self.arena, .{
                .name = pname,
                .arg_name = chosen_arg_name,
                .is_used = is_used,
                .is_reassigned = is_reassigned,
            });
            count += 1;
        }
        return try params.toOwnedSlice(self.arena);
    }

    /// Emits function/method/constructor parameter prologues:
    /// - Reassigned by-value params get `var p = <arg_name>;` so body mutations compile.
    /// - Unused params get `_ = p;` to satisfy Zig's unused-parameter check.
    fn emitUnusedParamDiscards(
        self: *CppTranslator,
        params: []const ParamInfo,
        indent: usize,
    ) !void {
        for (params) |p| {
            if (p.is_reassigned) {
                try self.writeIndent(indent);
                try self.print("var {s} = {s};\n", .{
                    try escapeZigIdent(self.arena, p.name),
                    try escapeZigIdent(self.arena, p.arg_name),
                });
            } else if (!p.is_used) {
                try self.writeIndent(indent);
                try self.print("_ = {s};\n", .{try escapeZigIdent(self.arena, p.name)});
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
            const inner = ClangAst.getInner(node);
            // If returning a local RAII/`std::vector` variable by value (or via
            // `std::move`), mark its move-guard flag before returning so `defer`
            // skips `.deinit()` on this path while still cleaning up on early returns.
            if (inner.len > 0) {
                if (extractReturnedVarId(inner[0])) |rid| {
                    if (self.raii_moved_var_names.get(rid)) |moved_flag| {
                        try self.writeIndent(indent);
                        try self.print("{s} = true;\n", .{try escapeZigIdent(self.arena, moved_flag)});
                    }
                }
            }
            try self.writeIndent(indent);
            if (inner.len > 0) {
                try self.write("return ");
                if (self.current_fn_returns_ref) {
                    const u = unwrapCastsAndParens(inner[0]);
                    if (std.mem.eql(u8, ClangAst.getKind(u), "UnaryOperator") and
                        std.mem.eql(u8, ClangAst.getStr(u, "opcode") orelse "", "*") and
                        ClangAst.getInner(u).len == 1 and
                        std.mem.eql(u8, ClangAst.getKind(unwrapCastsAndParens(ClangAst.getInner(u)[0])), "CXXThisExpr"))
                    {
                        try self.emitThisExpr();
                    } else {
                        try self.emitArgForRef(inner[0]);
                    }
                } else {
                    try self.emitExpr(inner[0]);
                }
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

    /// Lowers C++ `delete[] p` and `delete p` into `c_allocator.free(p)` /
    /// `c_allocator.destroy(p)` (with null guard for nullable raw pointers).
    fn emitDeleteStmt(self: *CppTranslator, node: std.json.Value, indent: usize) anyerror!void {
        const inner = ClangAst.getInner(node);
        if (inner.len == 0) return;
        self.uses_std = true;
        const is_array = ClangAst.getBool(node, "isArray") or ClangAst.getBool(node, "isArrayAsWritten");
        const target = inner[0];

        try self.writeIndent(indent);
        if (is_array) {
            if (self.isNewArrayExpr(target)) {
                try self.print("{s}.heap.c_allocator.free(", .{self.std_alias});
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
                try self.print("{s}.heap.c_allocator.destroy(", .{self.std_alias});
                try self.emitExpr(target);
                try self.write(");\n");
            } else {
                try self.write("if (");
                try self.emitExpr(target);
                try self.print(") |_p| {s}.heap.c_allocator.destroy(_p);\n", .{self.std_alias});
            }
        }
    }

    fn emitLocalVarDecl(self: *CppTranslator, node: std.json.Value, indent: usize) !void {
        const raw_name = ClangAst.getStr(node, "name") orelse return;
        const vid = ClangAst.getId(node);
        const name = self.decl_zig_names.get(vid) orelse raw_name;
        const qt = ClangAst.getQualType(node);
        const dqt = ClangAst.getDesugaredQualType(node);
        const eff_qt = if (isSpanType(dqt) or isCheckedNumericType(dqt) or isStdArrayType(dqt) or isStlVectorType(dqt) or isStrictNumericType(dqt))
            dqt
        else
            qt;
        const is_new_array = self.new_array_var_ids.contains(vid);
        const is_new_single = self.new_single_var_ids.contains(vid);
        const is_lambda = self.lambda_var_ids.contains(vid);
        const is_vec = (isStlVectorType(qt) or isStlVectorType(dqt)) and !isPointerType(qt) and !isReferenceType(qt);
        const is_dtor_obj = !is_vec and !isPointerType(qt) and !isReferenceType(qt) and
            !isStlLiftedType(qt) and !isStlLiftedType(dqt) and
            !isStlOptionalType(qt) and !isCheckedNumericType(dqt) and
            self.typeHasDestructor(qt);
        const is_mut = self.mutated_var_ids.contains(vid) or is_vec or is_dtor_obj;
        const is_ref = isReferenceType(qt) and !self.isVTableInterfaceRefOrPtr(qt);
        const kw = if (is_mut) "var" else "const";
        const inner = ClangAst.getInner(node);

        try self.emitNodeComments(node, indent, false);
        try self.writeIndent(indent);
        if (is_lambda) {
            try self.print("{s} {s} = ", .{ kw, try escapeZigIdent(self.arena, name) });
        } else if (is_new_array) {
            const elem_ty = try self.translatePointeeType(qt);
            try self.print("{s} {s}: []{s} = ", .{ kw, try escapeZigIdent(self.arena, name), elem_ty });
        } else if (is_new_single) {
            const elem_ty = try self.translatePointeeType(qt);
            try self.print("{s} {s}: *{s} = ", .{ kw, try escapeZigIdent(self.arena, name), elem_ty });
        } else {
            var eff_indexed = self.indexed_ptr_ids.contains(vid);
            var eff_nullable = self.nullable_ptr_ids.contains(vid);
            if (inner.len > 0 and isPointerType(qt) and !self.isVTableInterfaceRefOrPtr(qt)) {
                const init_u = unwrapCastsAndParens(inner[0]);
                if (std.mem.eql(u8, ClangAst.getKind(init_u), "DeclRefExpr")) {
                    if (ClangAst.getRefDecl(init_u)) |rd| {
                        const sid = ClangAst.getId(rd);
                        if (self.indexed_ptr_ids.contains(sid)) eff_indexed = true;
                        if (self.nullable_ptr_ids.contains(sid)) eff_nullable = true;
                    }
                }
            }
            const zig_ty = try self.translateTypeFull(eff_qt, eff_indexed, eff_nullable, false);
            try self.print("{s} {s}: {s} = ", .{ kw, try escapeZigIdent(self.arena, name), zig_ty });
        }

        if (inner.len > 0) {
            if (is_ref) {
                try self.emitArgForRef(inner[0]);
            } else {
                const init_u = unwrapCastsAndParens(inner[0]);
                if (std.mem.eql(u8, ClangAst.getKind(init_u), "CXXNewExpr")) {
                    // When a `new[]` var was disqualified from `[]T` promotion,
                    // extract `.ptr` from `alloc(...)` so it matches `[*]T`/`?[*]T`/`?*T`.
                    try self.emitNewExprEx(init_u, !is_new_array);
                } else {
                    try self.emitExpr(inner[0]);
                }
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
        // - `std::vector<T>` / `DataVector<T>` -> `defer v.deinit(c_allocator);`
        // - User class with destructor -> `defer x.deinit();`
        // When a local RAII object is returned on at least one path (directly or
        // via `std::move`), guard `defer` with `var <name>_moved: bool = false;`
        // so early-return paths free cleanly without causing UAF on the return path.
        if (is_vec or is_dtor_obj) {
            if (self.returned_var_ids.contains(vid)) {
                const moved_flag = try self.arena.print("{s}_moved", .{name});
                try self.raii_moved_var_names.put(self.arena, vid, moved_flag);
                try self.writeIndent(indent);
                try self.print("var {s}: bool = false;\n", .{try escapeZigIdent(self.arena, moved_flag)});
                try self.writeIndent(indent);
                if (is_vec) {
                    self.uses_std = true;
                    try self.print("defer if (!{s}) {s}.deinit({s}.heap.c_allocator);\n", .{
                        try escapeZigIdent(self.arena, moved_flag),
                        try escapeZigIdent(self.arena, name),
                        self.std_alias,
                    });
                } else {
                    try self.print("defer if (!{s}) {s}.deinit();\n", .{
                        try escapeZigIdent(self.arena, moved_flag),
                        try escapeZigIdent(self.arena, name),
                    });
                }
            } else if (is_vec) {
                self.uses_std = true;
                try self.writeIndent(indent);
                try self.print("defer {s}.deinit({s}.heap.c_allocator);\n", .{ try escapeZigIdent(self.arena, name), self.std_alias });
            } else {
                try self.writeIndent(indent);
                try self.print("defer {s}.deinit();\n", .{try escapeZigIdent(self.arena, name)});
            }
        }
    }

    /// Lowers C++11/20 range-based `for (T x : range)` / `for (T& x : range)`
    /// into native Zig `for (slice) |x|` / `for (&arr) |*x|`, handling by-value
    /// array references, `const std::span&` derefs, unused captures (`|_|`),
    /// and mutated by-value loop variables (shadowed into `var`).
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
        const lv_is_used = ClangAst.getBool(lv, "isUsed");
        const lv_val_mutated = !lv_is_ref and self.mutated_var_ids.contains(lvid);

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
            const re_qt = ClangAst.getQualType(re_u);
            const is_ref_decl = std.mem.eql(u8, ClangAst.getKind(re_u), "DeclRefExpr") and
                ClangAst.getRefDecl(re_u) != null and
                self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(re_u).?));
            const is_array_ref = is_ref_decl and (std.mem.find(u8, re_qt, "[") != null or std.mem.find(u8, re_qt, "std::array<") != null);
            const is_by_val_array = !is_ref_decl and !isPointerType(re_qt) and
                (std.mem.endsWith(u8, std.mem.trimEnd(u8, re_qt, " "), "]") or
                    std.mem.find(u8, re_qt, "std::array<") != null);

            if (is_array_ref) {
                // `const int (&arr)[4]` is already `*const [4]i32` which Zig iterates directly.
                try self.emitDeclRef(re_u, false);
            } else if (lv_is_ref and is_by_val_array) {
                // Zig requires `for (&arr) |*e|` for mutable pointer capture over a value array.
                try self.write("&");
                try self.emitExpr(re);
            } else {
                // `const std::span<T>& s` (`*const []T`) auto-derefs to `s.*` via `emitExpr`.
                try self.emitExpr(re);
            }
        }
        try self.write(") |");
        if (!lv_is_used) {
            try self.write("_| {\n");
            try self.emitStmtBody(body_stmt, indent + 1);
        } else if (lv_val_mutated) {
            const shadow_cap = try self.arena.print("__{s}_cap", .{lv_name});
            try self.print("{s}| {{\n", .{try escapeZigIdent(self.arena, shadow_cap)});
            try self.writeIndent(indent + 1);
            try self.print("var {s} = {s};\n", .{ try escapeZigIdent(self.arena, lv_name), try escapeZigIdent(self.arena, shadow_cap) });
            try self.emitStmtBody(body_stmt, indent + 1);
        } else {
            if (lv_is_ref) try self.write("*");
            try self.print("{s}| {{\n", .{try escapeZigIdent(self.arena, lv_name)});
            try self.emitStmtBody(body_stmt, indent + 1);
        }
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
        // Lift Chromium/PDFium `CHECK` / `CHECK_LE` / `CHECK_EQ` / `CHECK_NE`
        // expansions (`do { if (__builtin_expect(..., 0)) pdfium::ImmediateCrash(); } while (false);`)
        // into clean `if (<cond>) @panic("CHECK failed");` statements!
        if (try self.tryEmitCheckMacro(inner[0], inner[1], indent)) return;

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

    /// Recognizes `do { if (<cond>) pdfium::ImmediateCrash(); } while (false);`
    /// and emits `if (<unwrapped_cond>) @panic("CHECK failed");` preserving polarity.
    fn tryEmitCheckMacro(
        self: *CppTranslator,
        body: std.json.Value,
        loop_cond: std.json.Value,
        indent: usize,
    ) anyerror!bool {
        if (!isFalseLiteralExpr(loop_cond)) return false;
        const if_stmt: std.json.Value = blk: {
            if (std.mem.eql(u8, ClangAst.getKind(body), "IfStmt")) break :blk body;
            if (std.mem.eql(u8, ClangAst.getKind(body), "CompoundStmt")) {
                const stmts = ClangAst.getInner(body);
                if (stmts.len == 1 and std.mem.eql(u8, ClangAst.getKind(stmts[0]), "IfStmt")) {
                    break :blk stmts[0];
                }
            }
            return false;
        };
        const if_inner = ClangAst.getInner(if_stmt);
        if (if_inner.len != 2) return false;
        if (!stmtCallsImmediateCrash(if_inner[1])) return false;

        const clean_cond = unwrapCheckCond(if_inner[0]);
        try self.writeIndent(indent);
        try self.write("if (");
        try self.emitBoolExpr(clean_cond);
        try self.write(") @panic(\"CHECK failed\");\n");
        return true;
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
        if (subtreeUsesDeclId(body_node, var_id)) {
            try self.print(") |{s}| {{\n", .{try escapeZigIdent(self.arena, var_name)});
        } else {
            try self.write(") |_| {\n");
        }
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
                        try self.print(".{s}", .{try escapeZigIdent(self.arena, ec.variant_name)});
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
        // Lift glibc `assert(cond)` / PDFium `DCHECK(cond)` ternary expansions
        // `(cond ? (void)0 : __assert_fail(...))` -> `std.debug.assert(cond);`.
        if (try self.tryEmitAssertMacro(node, indent)) return;

        // Flatten C/C++ comma-operator statement expressions `(a, b, c);`
        // (common in macros like PDFium AES `ADD_ROUND_KEY_4()`) into sequential Zig statements.
        const comma_u = unwrapCastsAndParens(node);
        if (std.mem.eql(u8, ClangAst.getKind(comma_u), "BinaryOperator") and
            std.mem.eql(u8, ClangAst.getStr(comma_u, "opcode") orelse "", ","))
        {
            const c_in = ClangAst.getInner(comma_u);
            if (c_in.len == 2) {
                try self.emitExprStmt(c_in[0], indent);
                try self.emitExprStmt(c_in[1], indent);
                return;
            }
        }

        const kind = ClangAst.getKind(node);
        if (std.mem.eql(u8, kind, "UnaryOperator")) {
            const op = ClangAst.getStr(node, "opcode") orelse "";
            const inner = ClangAst.getInner(node);
            if ((std.mem.eql(u8, op, "++") or std.mem.eql(u8, op, "--")) and inner.len == 1) {
                const elem_ty = try self.translateType(ClangAst.getDesugaredQualType(inner[0]), false);
                const is_unsigned = isUnsignedIntZigType(elem_ty);
                try self.writeIndent(indent);
                try self.emitExpr(inner[0]);
                if (std.mem.eql(u8, op, "++")) {
                    try self.write(if (is_unsigned) " +%= 1;\n" else " += 1;\n");
                } else {
                    try self.write(if (is_unsigned) " -%= 1;\n" else " -= 1;\n");
                }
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

    /// Recognizes glibc/POSIX `assert(cond)` / `DCHECK(cond)` ternary macro
    /// expansions `(static_cast<bool>(cond) ? (void)0 : __assert_fail(...))`
    /// and lowers them to `std.debug.assert(<cond>);`.
    fn tryEmitAssertMacro(self: *CppTranslator, node: std.json.Value, indent: usize) anyerror!bool {
        const u = unwrapCastsAndParens(node);
        if (!std.mem.eql(u8, ClangAst.getKind(u), "ConditionalOperator")) return false;
        const inner = ClangAst.getInner(u);
        if (inner.len != 3) return false;
        if (exprCallsAssertFail(inner[2])) {
            self.uses_std = true;
            try self.writeIndent(indent);
            try self.print("{s}.debug.assert(", .{self.std_alias});
            try self.emitBoolExpr(inner[0]);
            try self.write(");\n");
            return true;
        }
        if (exprCallsAssertFail(inner[1])) {
            self.uses_std = true;
            try self.writeIndent(indent);
            try self.print("{s}.debug.assert(!(", .{self.std_alias});
            try self.emitBoolExpr(inner[0]);
            try self.write("));\n");
            return true;
        }
        return false;
    }

    /// Emits `lhs = rhs;` cleanly, flattening C++ chained assignments
    /// (`d = i = 3;` -> `i = 3; d = @as(f64, @floatFromInt(i));`) while
    /// preserving any implicit/explicit conversion wrappers around the inner RHS.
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
                try self.emitCastChainAround(rhs, rhs_u, r_in[0]);
                try self.write(";\n");
                return;
            }
        }
        try self.writeIndent(indent);
        try self.emitExpr(lhs);
        try self.write(" = ");
        const rhs_new = unwrapCastsAndParens(rhs);
        if (std.mem.eql(u8, ClangAst.getKind(rhs_new), "CXXNewExpr")) {
            try self.emitNewExprEx(rhs_new, !self.isNewArrayExpr(lhs));
        } else {
            try self.emitExpr(rhs);
        }
        try self.write(";\n");
    }

    /// Re-emits any cast wrappers (`ImplicitCastExpr`, `ParenExpr`, etc.) around
    /// `target_node` substituting `replacement` for `target_node` itself.
    fn emitCastChainAround(
        self: *CppTranslator,
        wrapper: std.json.Value,
        target_node: std.json.Value,
        replacement: std.json.Value,
    ) anyerror!void {
        const wid = ClangAst.getId(wrapper);
        const tid = ClangAst.getId(target_node);
        if (wid.len > 0 and std.mem.eql(u8, wid, tid)) {
            try self.emitExpr(replacement);
            return;
        }
        const wk = ClangAst.getKind(wrapper);
        const inner = ClangAst.getInner(wrapper);
        if (inner.len == 0) {
            try self.emitExpr(replacement);
            return;
        }
        if (std.mem.eql(u8, wk, "ImplicitCastExpr")) {
            const ck = ClangAst.getStr(wrapper, "castKind") orelse "";
            const dst_qt = ClangAst.getQualType(wrapper);
            const src_qt = ClangAst.getQualType(inner[0]);
            if (std.mem.eql(u8, ck, "FloatingToIntegral")) {
                const dst = try self.translateType(dst_qt, false);
                try self.print("@as({s}, @intFromFloat(", .{dst});
                try self.emitCastChainAround(inner[0], target_node, replacement);
                try self.write("))");
                return;
            }
            if (std.mem.eql(u8, ck, "IntegralToFloating")) {
                const dst = try self.translateType(dst_qt, false);
                try self.print("@as({s}, @floatFromInt(", .{dst});
                try self.emitCastChainAround(inner[0], target_node, replacement);
                try self.write("))");
                return;
            }
            if (std.mem.eql(u8, ck, "FloatingCast")) {
                const dst = try self.translateType(dst_qt, false);
                const src = try self.translateType(src_qt, false);
                if (!std.mem.eql(u8, dst, src)) {
                    try self.print("@as({s}, @floatCast(", .{dst});
                    try self.emitCastChainAround(inner[0], target_node, replacement);
                    try self.write("))");
                    return;
                }
            }
            if (std.mem.eql(u8, ck, "IntegralCast")) {
                const dst = try self.translateType(dst_qt, false);
                const src = try self.translateType(src_qt, false);
                if (!std.mem.eql(u8, dst, src)) {
                    try self.print("@as({s}, @intCast(", .{dst});
                    try self.emitCastChainAround(inner[0], target_node, replacement);
                    try self.write("))");
                    return;
                }
            }
        }
        try self.emitCastChainAround(inner[0], target_node, replacement);
    }

    fn emitLoopContinueExpr(self: *CppTranslator, node: std.json.Value) anyerror!void {
        const kind = ClangAst.getKind(node);
        if (std.mem.eql(u8, kind, "UnaryOperator")) {
            const op = ClangAst.getStr(node, "opcode") orelse "";
            const inner = ClangAst.getInner(node);
            if ((std.mem.eql(u8, op, "++") or std.mem.eql(u8, op, "--")) and inner.len == 1) {
                const elem_ty = try self.translateType(ClangAst.getDesugaredQualType(inner[0]), false);
                const is_unsigned = isUnsignedIntZigType(elem_ty);
                try self.emitExpr(inner[0]);
                if (std.mem.eql(u8, op, "++")) {
                    try self.write(if (is_unsigned) " +%= 1" else " += 1");
                } else {
                    try self.write(if (is_unsigned) " -%= 1" else " -= 1");
                }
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
            std.mem.eql(u8, kind, "CXXDefaultInitExpr") or
            std.mem.eql(u8, kind, "CXXRewrittenBinaryOperator"))
        {
            if (inner.len > 0) {
                try self.emitExpr(inner[0]);
            } else if (std.mem.eql(u8, kind, "CXXDefaultInitExpr")) {
                const qt = ClangAst.getDesugaredQualType(node);
                if (isPointerType(qt) or isStlOptionalType(qt)) {
                    try self.write("null");
                } else if (std.mem.eql(u8, qt, "bool")) {
                    try self.write("false");
                } else {
                    try self.write("0");
                }
            }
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
            try self.emitThisExpr();
        } else if (std.mem.eql(u8, kind, "DeclRefExpr")) {
            try self.emitDeclRef(node, true);
        } else if (std.mem.eql(u8, kind, "MemberExpr")) {
            try self.emitMemberExpr(node);
        } else if (std.mem.eql(u8, kind, "CXXConstructExpr") or
            std.mem.eql(u8, kind, "CXXTemporaryObjectExpr"))
        {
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
                // Unwrap ArrayToPointerDecay on fixed arrays so `arr[i]` doesn't become `(&arr)[i]`.
                const sub_base = unwrapArrayToPointerDecay(inner[0]);
                try self.emitExpr(sub_base);
                if (self.isExprIndexedPtr(inner[0]) and self.isExprNullablePtr(inner[0])) {
                    try self.write(".?");
                }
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
                // Zig rejects `if (runtime_cond) 27 else 0` when peer type
                // resolution yields comptime-only `comptime_int`/`comptime_float`.
                // Pin the then-branch with `@as(res_ty, ...)` so peer resolution
                // produces the concrete C++ result type (`u32`, `i32`, `f64`, ...).
                const cond_qt = ClangAst.getQualType(node);
                const cond_dqt = ClangAst.getDesugaredQualType(node);
                const raw_ty = try self.translateType(cond_qt, false);
                const res_ty = if (isNumericZigType(raw_ty)) raw_ty else try self.translateType(cond_dqt, false);
                const pin_numeric = (zigIntInfo(res_ty) != null and
                    isComptimeIntExpr(inner[1]) and isComptimeIntExpr(inner[2])) or
                    (isFloatZigType(res_ty) and
                        isComptimeFloatExpr(inner[1]) and isComptimeFloatExpr(inner[2]));
                try self.write("if (");
                try self.emitBoolExpr(inner[0]);
                try self.write(") ");
                if (pin_numeric) try self.print("@as({s}, ", .{res_ty});
                try self.emitExpr(inner[1]);
                if (pin_numeric) try self.write(")");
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

    /// Lowers C++ `new T[n]` and `new T(...)` into `c_allocator.alloc(T, n)` /
    /// `c_allocator.create(T)` expressions. When `as_raw_ptr` is true (e.g. for
    /// disqualified `new[]` vars kept as raw pointers), appends `.ptr` to `alloc`.
    fn emitNewExpr(self: *CppTranslator, node: std.json.Value) anyerror!void {
        try self.emitNewExprEx(node, false);
    }

    fn emitNewExprEx(self: *CppTranslator, node: std.json.Value, as_raw_ptr: bool) anyerror!void {
        self.uses_std = true;
        const qt = ClangAst.getQualType(node);
        const elem_ty = try self.translatePointeeType(qt);
        const is_array = ClangAst.getBool(node, "isArray");
        const inner = ClangAst.getInner(node);

        if (is_array) {
            if (as_raw_ptr) try self.write("(");
            try self.print("{s}.heap.c_allocator.alloc({s}, ", .{ self.std_alias, elem_ty });
            if (inner.len > 0) {
                try self.emitIndexExpr(inner[0]);
            } else {
                try self.write("0");
            }
            try self.write(") catch @panic(\"OOM\")");
            if (as_raw_ptr) try self.write(").ptr");
        } else {
            if (inner.len > 0) {
                const lbl = try self.allocBlkLabel();
                try self.print("{s}: {{ const _p = {s}.heap.c_allocator.create({s}) catch @panic(\"OOM\"); _p.* = ", .{
                    lbl,
                    self.std_alias,
                    elem_ty,
                });
                try self.emitExpr(inner[0]);
                try self.print("; break :{s} _p; }}", .{lbl});
            } else {
                try self.print("{s}.heap.c_allocator.create({s}) catch @panic(\"OOM\")", .{ self.std_alias, elem_ty });
            }
        }
    }

    fn emitThisExpr(self: *CppTranslator) !void {
        if (self.captured_this_field) |tf| {
            try self.print("__lam.{s}", .{tf});
        } else {
            try self.write("self");
        }
    }

    fn emitInitListExpr(self: *CppTranslator, node: std.json.Value) anyerror!void {
        const inner = ClangAst.getInner(node);
        const raw_qt = ClangAst.getQualType(node);
        const raw_dqt = ClangAst.getDesugaredQualType(node);

        // `std::span<T>{}` / `pdfium::span<T>{}` -> `&.{}` and `{ ptr, len }` -> `ptr[0..len]`
        if (isSpanType(raw_qt) or isSpanType(raw_dqt)) {
            if (inner.len == 0) {
                try self.write("&.{}");
                return;
            }
            if (inner.len == 2) {
                try self.emitSliceTarget(inner[0]);
                try self.write("[0..");
                try self.emitIndexExpr(inner[1]);
                try self.write("]");
                return;
            }
        }

        // `std::array<T, N> a = {{ ... }};`: Clang wraps the inner C array's
        // InitListExpr inside the outer struct's InitListExpr — unwrap it so Zig
        // receives a flat `.{ ... }` matching `[N]T`!
        if ((isStdArrayType(raw_qt) or isStdArrayType(raw_dqt)) and inner.len == 1 and
            std.mem.eql(u8, ClangAst.getKind(inner[0]), "InitListExpr"))
        {
            try self.emitInitListExpr(inner[0]);
            return;
        }

        // Empty braced zero-init for fixed C arrays or `std::array` (`uint8_t buf[32] = {};`)
        // -> `@splat(0)` (or `std.mem.zeroes(T)` for non-scalar elements) because
        // Zig forbids `.{}` for a non-zero-length `[N]T` array!
        if (inner.len == 0 and (isFixedArrayType(raw_qt) or isFixedArrayType(raw_dqt) or isStdArrayType(raw_qt) or isStdArrayType(raw_dqt))) {
            const zig_ty = try self.translateType(raw_dqt, false);
            if (std.mem.findScalar(u8, zig_ty, ']')) |rbrack| {
                const elem_ty = zig_ty[rbrack + 1 ..];
                if (isScalarZeroableZigType(elem_ty)) {
                    const zero_lit = if (std.mem.eql(u8, elem_ty, "bool")) "false" else "0";
                    try self.print("@splat({s})", .{zero_lit});
                    return;
                }
            }
            self.uses_std = true;
            try self.print("{s}.mem.zeroes({s})", .{ self.std_alias, zig_ty });
            return;
        }

        const qt = stripTypeQualifiers(raw_qt);
        if (self.record_field_names.get(qt)) |fields| {
            if (inner.len <= fields.len) {
                try self.write(".{ ");
                for (inner, 0..) |c, idx| {
                    if (idx > 0) try self.write(", ");
                    try self.print(".{s} = ", .{try escapeZigIdent(self.arena, fields[idx])});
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

    /// Lowers a C++ `LambdaExpr` (non-capturing, by-value, by-ref, `[this]`,
    /// `mutable`, and init-captures `[c = expr]`) into an inline anonymous Zig
    /// capture struct with a `pub fn call(...)` method and immediate instantiation.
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

        // Collect synthetic init-capture VarDecls referenced inside `body_stmt`
        // (Clang gives init-capture fields no name on `FieldDecl`, but the body
        // references a synthetic `VarDecl` not declared inside `body_stmt` or outer scope).
        var body_declared_ids: std.StringHashMapUnmanaged(void) = .empty;
        try self.collectBodyDeclaredVarIds(body_stmt, &body_declared_ids);
        for (ClangAst.getInner(op_fn)) |p| {
            if (std.mem.eql(u8, ClangAst.getKind(p), "ParmVarDecl")) {
                try body_declared_ids.put(self.arena, ClangAst.getId(p), {});
            }
        }
        const SyntheticRef = struct { id: []const u8, name: []const u8, qt: []const u8 };
        var init_cap_refs: std.ArrayList(SyntheticRef) = .empty;
        var init_cap_seen: std.StringHashMapUnmanaged(void) = .empty;
        try self.collectInitCaptureRefs(body_stmt, &body_declared_ids, &init_cap_seen, &init_cap_refs);
        var init_cap_used = try self.arena.alloc(bool, init_cap_refs.items.len);
        @memset(init_cap_used, false);

        const CapSpec = struct {
            outer_id: []const u8,
            field_name: []const u8,
            zig_ty: []const u8,
            is_ref: bool,
            is_this: bool,
            is_new_array: bool,
            init_expr: std.json.Value,
        };
        var specs: std.ArrayList(CapSpec) = .empty;
        var has_this_capture = false;
        const cap_count = @min(cap_fields.items.len, cap_inits.len);
        for (0..cap_count) |ci| {
            const f = cap_fields.items[ci];
            const init_e = cap_inits[ci];
            const fqt = ClangAst.getQualType(f);
            const is_ref = isReferenceType(fqt);
            const u = unwrapCastsAndParens(init_e);

            if (std.mem.eql(u8, ClangAst.getKind(u), "CXXThisExpr")) {
                has_this_capture = true;
                const pointee = try self.translatePointeeType(fqt);
                const this_ty = if (isConstPointee(fqt))
                    try self.arena.print("*const {s}", .{pointee})
                else
                    try self.arena.print("*{s}", .{pointee});
                try specs.append(self.arena, .{
                    .outer_id = "",
                    .field_name = "__this",
                    .zig_ty = this_ty,
                    .is_ref = false,
                    .is_this = true,
                    .is_new_array = false,
                    .init_expr = init_e,
                });
                continue;
            }

            var zig_ty = try self.translateType(fqt, false);
            var outer_id: []const u8 = "";
            var fname: []const u8 = try self.arena.print("cap{d}", .{ci});
            var is_new_arr = false;

            if (std.mem.eql(u8, ClangAst.getKind(u), "DeclRefExpr")) {
                if (ClangAst.getRefDecl(u)) |rd| {
                    outer_id = ClangAst.getId(rd);
                    const raw_fn = self.decl_zig_names.get(outer_id) orelse ClangAst.getStr(rd, "name") orelse fname;
                    fname = raw_fn;
                    // Mirror outer Zig type when capturing a `new[]` slice, `new` singleton,
                    // or indexed pointer so field type matches the captured binding.
                    if (!is_ref and self.new_array_var_ids.contains(outer_id)) {
                        const elem_ty = try self.translatePointeeType(fqt);
                        zig_ty = try self.arena.print("[]{s}", .{elem_ty});
                        is_new_arr = true;
                    } else if (!is_ref and self.new_single_var_ids.contains(outer_id)) {
                        const elem_ty = try self.translatePointeeType(fqt);
                        zig_ty = try self.arena.print("*{s}", .{elem_ty});
                    } else if (!is_ref and self.indexed_ptr_ids.contains(outer_id)) {
                        zig_ty = try self.translateVarType(fqt, outer_id);
                    }
                }
            } else {
                // Init-capture (`[c = x + 1]`): bind to the matching synthetic VarDecl
                // referenced inside the lambda body.
                var matched_idx: ?usize = null;
                for (init_cap_refs.items, 0..) |sr, sidx| {
                    if (!init_cap_used[sidx] and std.mem.eql(u8, stripTypeQualifiers(sr.qt), stripTypeQualifiers(fqt))) {
                        matched_idx = sidx;
                        break;
                    }
                }
                if (matched_idx == null) {
                    for (init_cap_refs.items, 0..) |_, sidx| {
                        if (!init_cap_used[sidx]) {
                            matched_idx = sidx;
                            break;
                        }
                    }
                }
                if (matched_idx) |mi| {
                    init_cap_used[mi] = true;
                    outer_id = init_cap_refs.items[mi].id;
                    fname = init_cap_refs.items[mi].name;
                }
            }
            try specs.append(self.arena, .{
                .outer_id = outer_id,
                .field_name = fname,
                .zig_ty = zig_ty,
                .is_ref = is_ref,
                .is_this = false,
                .is_new_array = is_new_arr,
                .init_expr = init_e,
            });
        }

        const prev_cap_len = self.lambda_captures.items.len;
        const prev_this = self.captured_this_field;
        errdefer {
            self.lambda_captures.shrinkRetainingCapacity(prev_cap_len);
            self.captured_this_field = prev_this;
        }
        if (has_this_capture) self.captured_this_field = "__this";
        for (specs.items) |sp| {
            if (sp.outer_id.len > 0) {
                try self.lambda_captures.append(self.arena, .{
                    .outer_var_id = sp.outer_id,
                    .field_name = sp.field_name,
                    .is_ref = sp.is_ref,
                    .is_new_array = sp.is_new_array,
                });
            }
        }

        const op_qt = ClangAst.getQualType(op_fn);
        const is_mut_lambda = !std.mem.endsWith(u8, std.mem.trimEnd(u8, op_qt, " "), "const");
        const ret_ty = try self.translateType(extractReturnType(op_qt), false);

        try self.write("(struct {\n");
        for (specs.items) |sp| {
            try self.print("    {s}: {s},\n", .{ try escapeZigIdent(self.arena, sp.field_name), sp.zig_ty });
        }
        if (is_mut_lambda) {
            try self.write("    pub fn call(__lam: *@This()");
        } else {
            try self.write("    pub fn call(__lam: @This()");
        }
        const params = try self.emitParamList(op_fn, true, false);
        try self.print(") {s} {{\n", .{ret_ty});
        try self.emitUnusedParamDiscards(params, 2);
        if (specs.items.len == 0) {
            try self.write("        _ = __lam;\n");
        }
        try self.emitCompoundContents(body_stmt, 2);
        // Pop capture scope BEFORE emitting capture initializer expressions
        // (which evaluate in the enclosing scope, not inside `self`).
        self.lambda_captures.shrinkRetainingCapacity(prev_cap_len);
        self.captured_this_field = prev_this;
        try self.write("    }\n}){");
        for (specs.items, 0..) |sp, idx| {
            if (idx > 0) try self.write(", ");
            try self.print(" .{s} = ", .{try escapeZigIdent(self.arena, sp.field_name)});
            if (sp.is_this) {
                try self.emitThisExpr();
            } else if (sp.is_ref) {
                try self.emitArgForRef(sp.init_expr);
            } else {
                try self.emitExpr(sp.init_expr);
            }
        }
        if (specs.items.len > 0) try self.write(" ");
        try self.write("}");
    }

    fn collectBodyDeclaredVarIds(
        self: *CppTranslator,
        node: std.json.Value,
        out_set: *std.StringHashMapUnmanaged(void),
    ) !void {
        if (std.mem.eql(u8, ClangAst.getKind(node), "VarDecl")) {
            const id = ClangAst.getId(node);
            if (id.len > 0) try out_set.put(self.arena, id, {});
        }
        for (ClangAst.getInner(node)) |c| {
            try self.collectBodyDeclaredVarIds(c, out_set);
        }
    }

    fn collectInitCaptureRefs(
        self: *CppTranslator,
        node: std.json.Value,
        body_declared: *const std.StringHashMapUnmanaged(void),
        seen: *std.StringHashMapUnmanaged(void),
        out_list: anytype,
    ) !void {
        if (std.mem.eql(u8, ClangAst.getKind(node), "DeclRefExpr")) {
            if (ClangAst.getRefDecl(node)) |rd| {
                const rid = ClangAst.getId(rd);
                if (rid.len > 0 and
                    std.mem.eql(u8, ClangAst.getKind(rd), "VarDecl") and
                    !self.user_decl_ids.contains(rid) and
                    !body_declared.contains(rid) and
                    !seen.contains(rid))
                {
                    const nm = ClangAst.getStr(rd, "name") orelse "";
                    if (nm.len > 0 and !std.mem.eql(u8, nm, "stdout") and !std.mem.eql(u8, nm, "stderr") and !std.mem.eql(u8, nm, "stdin")) {
                        try seen.put(self.arena, rid, {});
                        try out_list.append(self.arena, .{
                            .id = rid,
                            .name = nm,
                            .qt = ClangAst.getQualType(rd),
                        });
                    }
                }
            }
        }
        for (ClangAst.getInner(node)) |c| {
            try self.collectInitCaptureRefs(c, body_declared, seen, out_list);
        }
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
                const needs_const_cast = !iface.all_const and isConstPointee(src_qt);

                // `this` inside a derived method (`read_opt(this, k)`) -> `self.asIRead()` (non-null!).
                if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "CXXThisExpr")) {
                    if (needs_const_cast) {
                        try self.write("@constCast(");
                        try self.emitThisExpr();
                        try self.print(").{s}()", .{try escapeZigIdent(self.arena, as_name)});
                    } else {
                        try self.emitThisExpr();
                        try self.print(".{s}()", .{try escapeZigIdent(self.arena, as_name)});
                    }
                    return;
                }
                if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "UnaryOperator") and
                    std.mem.eql(u8, ClangAst.getStr(unwrapped, "opcode") orelse "", "&"))
                {
                    const u_in = ClangAst.getInner(unwrapped);
                    if (u_in.len >= 1) {
                        if (needs_const_cast) {
                            try self.write("@constCast(&");
                            try self.emitExpr(u_in[0]);
                            try self.print(").{s}()", .{try escapeZigIdent(self.arena, as_name)});
                        } else {
                            try self.emitExpr(u_in[0]);
                            try self.print(".{s}()", .{try escapeZigIdent(self.arena, as_name)});
                        }
                        return;
                    }
                }
                if (isPointerType(src_qt)) {
                    if (self.isNewSingleExpr(child)) {
                        // Non-null `*Derived` from `new Derived(...)`.
                        if (needs_const_cast) {
                            try self.write("@constCast(");
                            try self.emitExpr(child);
                            try self.print(").{s}()", .{try escapeZigIdent(self.arena, as_name)});
                        } else {
                            try self.emitExpr(child);
                            try self.print(".{s}()", .{try escapeZigIdent(self.arena, as_name)});
                        }
                    } else if (isPointerType(dst_qt)) {
                        // Nullable `Derived* -> Base*` preserves `null` safely!
                        try self.write("(if (");
                        try self.emitExpr(child);
                        if (needs_const_cast) {
                            try self.print(") |_p| @constCast(_p).{s}() else null)", .{try escapeZigIdent(self.arena, as_name)});
                        } else {
                            try self.print(") |_p| _p.{s}() else null)", .{try escapeZigIdent(self.arena, as_name)});
                        }
                    } else {
                        try self.emitExpr(child);
                        try self.print(".?.{s}()", .{try escapeZigIdent(self.arena, as_name)});
                    }
                    return;
                }
                // Value or C++ reference `Derived -> const Base&` / `Base&`.
                const is_ref_decl = std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr") and
                    ClangAst.getRefDecl(unwrapped) != null and
                    self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(unwrapped).?));
                if (needs_const_cast) {
                    if (is_ref_decl) {
                        try self.write("@constCast(");
                        try self.emitDeclRef(unwrapped, false);
                        try self.print(").{s}()", .{try escapeZigIdent(self.arena, as_name)});
                    } else {
                        // Safe only for const-view calls on a mixed-const interface.
                        try self.write("@constCast(&");
                        try self.emitExpr(child);
                        try self.print(").{s}()", .{try escapeZigIdent(self.arena, as_name)});
                    }
                } else if (is_ref_decl) {
                    try self.emitDeclRef(unwrapped, false);
                    try self.print(".{s}()", .{try escapeZigIdent(self.arena, as_name)});
                } else {
                    try self.emitExpr(child);
                    try self.print(".{s}()", .{try escapeZigIdent(self.arena, as_name)});
                }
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

        // Transparently unwrap `StrictNumeric<T>` user-defined conversions (`operator T()`).
        if (std.mem.eql(u8, cast_kind, "UserDefinedConversion") and
            std.mem.eql(u8, ClangAst.getKind(child), "CXXMemberCallExpr"))
        {
            const c_in = ClangAst.getInner(child);
            if (c_in.len >= 1 and std.mem.eql(u8, ClangAst.getKind(c_in[0]), "MemberExpr")) {
                const m_in = ClangAst.getInner(c_in[0]);
                if (m_in.len >= 1 and isStrictNumericNode(m_in[0])) {
                    try self.emitExpr(m_in[0]);
                    return;
                }
            }
        }

        const dst_dqt = ClangAst.getDesugaredQualType(node);
        const src_dqt = ClangAst.getDesugaredQualType(child);

        if (std.mem.eql(u8, cast_kind, "FloatingToIntegral")) {
            const dst = try self.translateType(dst_dqt, false);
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
            const dst = try self.translateType(dst_dqt, false);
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
            const dst = try self.translateType(dst_dqt, false);
            const src = try self.translateType(src_dqt, false);
            if (!std.mem.eql(u8, dst, src)) {
                try self.print("@as({s}, @floatCast(", .{dst});
                try self.emitExpr(child);
                try self.write("))");
                return;
            }
        }
        if (std.mem.eql(u8, cast_kind, "IntegralCast") or std.mem.eql(u8, cast_kind, "BooleanToIntegral")) {
            if (isPlainIntLiteralExpr(child)) {
                try self.emitExpr(child);
                return;
            }
            // Prefer exact stdint typedef names (`uint64_t` -> `u64`, `size_t` -> `usize`)
            // over desugared platform types (`unsigned long` -> `usize`) when both
            // map to Zig primitive integers.
            const dst_raw = try self.translateType(dst_qt, false);
            const dst = if (zigIntInfo(dst_raw) != null) dst_raw else try self.translateType(dst_dqt, false);
            const src_raw = try self.translateType(src_qt, false);
            const src = if (zigIntInfo(src_raw) != null) src_raw else try self.translateType(src_dqt, false);
            if (std.mem.eql(u8, src, "bool") or std.mem.eql(u8, src_dqt, "bool") or
                std.mem.eql(u8, cast_kind, "BooleanToIntegral"))
            {
                try self.print("@as({s}, @intFromBool(", .{dst});
                try self.emitExpr(child);
                try self.write("))");
                return;
            }
            // Enum -> integer conversion (`static_cast<uint32_t>(kLimit)` or implicit
            // unscoped enum promotion): extract the underlying int with `@intFromEnum`
            // first so Zig never rejects `@intCast(EnumVal)`.
            const clean_src_enum = stripTypeQualifiers(src_dqt);
            const enum_underlying = self.enum_underlying_types.get(src) orelse
                self.enum_underlying_types.get(clean_src_enum);
            if (enum_underlying) |eu| {
                if (std.mem.eql(u8, eu, dst)) {
                    try self.write("@intFromEnum(");
                    try self.emitExpr(child);
                    try self.write(")");
                } else {
                    try self.emitIntFromEnumConvert(child, eu, dst);
                }
                return;
            }
            if (!std.mem.eql(u8, dst, src)) {
                try self.emitIntConvert(child, src, dst);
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
            const dst = try self.translateType(dst_dqt, false);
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

        // Fixed-size C array decaying to a pointer (`uint8_t kData[8]` -> `const uint8_t*`)
        // requires `&kData` in Zig so `*const [8]u8` coerces to `[*]const u8`.
        // String literals in Zig are already `*const [N:0]u8`, so emit them directly.
        if (std.mem.eql(u8, cast_kind, "ArrayToPointerDecay") and !isStringLiteralExpr(child)) {
            const cu = unwrapCastsAndParens(child);
            const cu_qt = ClangAst.getQualType(cu);
            if (isFixedArrayType(cu_qt) and !isReferenceType(cu_qt)) {
                try self.write("&");
                try self.emitExpr(child);
                return;
            }
        }

        // Transparent casts: LValueToRValue, NoOp, NullToPointer, etc.
        try self.emitExpr(child);
    }

    /// Emits a sound C++20-semantics integer conversion from `src_zig` to `dst_zig`
    /// by delegating to `computeIntConvertWrap` (single source of truth shared with
    /// enum conversions and mixed-sign compound `/=` / `%=`).
    fn emitIntConvert(
        self: *CppTranslator,
        expr: std.json.Value,
        src_zig: []const u8,
        dst_zig: []const u8,
    ) anyerror!void {
        const wrap = try computeIntConvertWrap(self.arena, src_zig, dst_zig, isComptimeIntExpr(expr));
        try self.write(wrap.prefix);
        try self.emitExpr(expr);
        try self.write(wrap.suffix);
    }

    /// Emits a C++ enum-to-integer conversion by extracting `@intFromEnum(expr)`
    /// (of type `enum_underlying_zig`) and converting that integer to `dst_zig`
    /// using the exact same `computeIntConvertWrap` C++20 two's-complement rules.
    fn emitIntFromEnumConvert(
        self: *CppTranslator,
        expr: std.json.Value,
        enum_underlying_zig: []const u8,
        dst_zig: []const u8,
    ) anyerror!void {
        const wrap = try computeIntConvertWrap(self.arena, enum_underlying_zig, dst_zig, false);
        try self.write(wrap.prefix);
        try self.print("@as({s}, @intFromEnum(", .{enum_underlying_zig});
        try self.emitExpr(expr);
        try self.write("))");
        try self.write(wrap.suffix);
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
                    try self.print("__lam.{s}.*", .{try escapeZigIdent(self.arena, cap.field_name)});
                } else {
                    try self.print("__lam.{s}", .{try escapeZigIdent(self.arena, cap.field_name)});
                }
                return;
            }
        }

        if (self.enum_consts.get(rid)) |ec| {
            try self.print("{s}.{s}", .{ try escapeZigIdent(self.arena, ec.enum_name), try escapeZigIdent(self.arena, ec.variant_name) });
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
            try self.print("{s}.*", .{try escapeZigIdent(self.arena, name)});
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
                    try self.print("{s}.", .{try escapeZigIdent(self.arena, seg)});
                }
            } else if (common < self.ns_stack.items.len and target_ns.len > 0) {
                for (target_ns) |seg| {
                    try self.print("{s}.", .{try escapeZigIdent(self.arena, seg)});
                }
            }
        }

        // Qualify static member constants referenced from outside their owning struct
        // (e.g. `CRYPT_rc4_context::kPermutationLength` -> `CRYPT_rc4_context.kPermutationLength`).
        if (self.decl_owner_record.get(rid)) |owner_rec| {
            const same_rec = self.current_record != null and std.mem.eql(u8, self.current_record.?, owner_rec);
            if (!same_rec) {
                try self.print("{s}.", .{try escapeZigIdent(self.arena, owner_rec)});
            }
        }

        try self.write(try escapeZigIdent(self.arena, name));
    }

    fn emitMemberExpr(self: *CppTranslator, node: std.json.Value) anyerror!void {
        const inner = ClangAst.getInner(node);
        const field = ClangAst.getStr(node, "name") orelse return;
        const is_arrow = ClangAst.getBool(node, "isArrow");

        if (inner.len > 0) {
            const base = unwrapCastsAndParens(inner[0]);
            const base_kind = ClangAst.getKind(base);

            if (std.mem.eql(u8, base_kind, "CXXThisExpr")) {
                try self.emitThisExpr();
                try self.print(".{s}", .{try escapeZigIdent(self.arena, field)});
                return;
            }

            // When accessing a field on a C++ reference (`const Vec2& other; other.x`),
            // Zig auto-derefs `*const Vec2` on `.x` — emit `other.x` without `.*`!
            if (std.mem.eql(u8, base_kind, "DeclRefExpr")) {
                if (ClangAst.getRefDecl(base)) |rd| {
                    if (self.ref_var_ids.contains(ClangAst.getId(rd))) {
                        try self.emitDeclRef(base, false);
                        try self.print(".{s}", .{try escapeZigIdent(self.arena, field)});
                        return;
                    }
                }
            }

            try self.emitExpr(inner[0]);
            if (is_arrow and !self.isNewSingleExpr(inner[0])) {
                try self.print(".?.{s}", .{try escapeZigIdent(self.arena, field)});
            } else {
                try self.print(".{s}", .{try escapeZigIdent(self.arena, field)});
            }
            return;
        }
        try self.write(try escapeZigIdent(self.arena, field));
    }

    fn emitConstructExpr(self: *CppTranslator, node: std.json.Value) anyerror!void {
        const qt = ClangAst.getQualType(node);
        const dqt = ClangAst.getDesugaredQualType(node);
        const inner = ClangAst.getInner(node);
        const ctor_ty = ClangAst.getCtorType(node);

        // Count explicit non-defaulted arguments (ignore trailing `CXXDefaultArgExpr`).
        var explicit_len: usize = inner.len;
        while (explicit_len > 0 and std.mem.eql(u8, ClangAst.getKind(inner[explicit_len - 1]), "CXXDefaultArgExpr")) {
            explicit_len -= 1;
        }
        const args = inner[0..explicit_len];

        // Transparently unwrap `pdfium::StrictNumeric<T>` constructors.
        if (isStrictNumericType(qt) or isStrictNumericType(dqt)) {
            if (args.len >= 1) {
                try self.emitExpr(args[0]);
            } else {
                try self.write("0");
            }
            return;
        }

        // `CheckedNumeric<T>` / `FX_SAFE_UINT32` construction -> `CheckedNumeric(T).init(x)`.
        // Pass through directly ONLY when copying the exact same `CheckedNumeric(T)` type;
        // cross-type construction (`FX_SAFE_SIZE_T(safe_u32)`) must call `.init(safe_u32)`.
        if (isCheckedNumericType(qt) or isCheckedNumericType(dqt)) {
            const zig_ty = try self.translateType(if (isCheckedNumericType(dqt)) dqt else qt, false);
            if (args.len == 1 and self.isCheckedNumericExpr(args[0])) {
                const arg_dqt = ClangAst.getDesugaredQualType(args[0]);
                const arg_qt = ClangAst.getQualType(args[0]);
                const arg_zig = try self.translateType(if (isCheckedNumericType(arg_dqt)) arg_dqt else arg_qt, false);
                if (std.mem.eql(u8, zig_ty, arg_zig)) {
                    try self.emitExpr(args[0]);
                    return;
                }
            }
            if (args.len == 0) {
                try self.print("{s}.init(0)", .{zig_ty});
            } else {
                try self.print("{s}.init(", .{zig_ty});
                try self.emitExpr(args[0]);
                try self.write(")");
            }
            return;
        }

        // `pdfium::span` / `pdfium::raw_span` / `std::span` construction -> Zig slice!
        if (isSpanType(qt) or isSpanType(dqt)) {
            try self.emitSpanConstruct(qt, dqt, args);
            return;
        }

        // `std::vector<T>` / `DataVector<T>` construction:
        // - 0 args -> `.empty`
        // - copy/move -> pass through
        // - 1 integer count arg (`DataVector<uint8_t> digest(20);`) -> resize + zero-fill!
        if (isStlVectorType(qt) or isStlVectorType(dqt)) {
            if (args.len == 0) {
                try self.write(".empty");
                return;
            }
            if (args.len == 1 and (isCopyOrMoveCtor(ctor_ty, qt) or self.isStlVectorExpr(args[0]))) {
                try self.emitExpr(args[0]);
                return;
            }
            if (args.len == 1) {
                self.uses_std = true;
                const vec_ty = try self.translateType(if (isStlVectorType(dqt)) dqt else qt, false);
                const lbl = try self.allocBlkLabel();
                try self.print("({s}: {{ var _v: {s} = .empty; _v.resize({s}.heap.c_allocator, ", .{
                    lbl,
                    vec_ty,
                    self.std_alias,
                });
                try self.emitIndexExpr(args[0]);
                try self.print(") catch @panic(\"OOM\"); @memset(_v.items, 0); break :{s} _v; }})", .{lbl});
                return;
            }
        }

        // `std::optional<T>` construction -> `null` or inner value!
        if (isStlOptionalType(qt) or isStlOptionalType(dqt)) {
            if (args.len == 0) {
                try self.write("null");
                return;
            }
            const a0 = unwrapCastsAndParens(args[0]);
            if (std.mem.find(u8, ClangAst.getQualType(a0), "nullopt_t") != null) {
                try self.write("null");
                return;
            }
            try self.emitExpr(args[0]);
            return;
        }

        // Copy/move construction of a lifted STL slice/array or trivial single-arg copy ctor
        // lowers directly to the value expression itself.
        if (args.len == 1 and (isStlLiftedType(qt) or isStlLiftedType(dqt) or isCopyOrMoveCtor(ctor_ty, qt))) {
            try self.emitExpr(args[0]);
            return;
        }

        // Implicit default construction of a POD struct with no user constructor
        // (`regex_t re;`) lowers cleanly to `undefined` instead of nonexistent `.init()`.
        if (args.len == 0 and !self.typeHasConstructor(qt)) {
            try self.write("undefined");
            return;
        }

        const zig_ty = try self.translateType(qt, false);
        try self.print("{s}.init(", .{zig_ty});
        for (args, 0..) |arg, idx| {
            if (idx > 0) try self.write(", ");
            if (ctorParamIsRef(ctor_ty, idx) and !self.isArgVTableInterface(arg)) {
                try self.emitArgForRef(arg);
            } else if (ctorParamIsPtr(ctor_ty, idx) and self.isNewArrayExpr(arg)) {
                try self.emitExpr(arg);
                try self.write(".ptr");
            } else {
                try self.emitExpr(arg);
            }
        }
        try self.write(")");
    }

    /// Lowers C++ `pdfium::span` / `pdfium::raw_span` / `std::span` constructors
    /// directly into native Zig slice coercions without emitting fake `.init(...)` calls:
    /// - 0 args -> `&.{}`
    /// - 1 arg: span -> pass-through, vector -> `.items`, C/`std::array` -> `&arr`
    /// - 2 args `(ptr, len)` -> `@as([*]const T, &arr)[0..len]` (for fixed arrays,
    ///   preserving `UNSAFE_BUFFERS` over-length span semantics) or `ptr[0..len]`.
    fn emitSpanConstruct(
        self: *CppTranslator,
        qt: []const u8,
        dqt: []const u8,
        args: []const std.json.Value,
    ) anyerror!void {
        if (args.len == 0) {
            try self.write("&.{}");
            return;
        }
        if (args.len == 1) {
            const a0 = unwrapCastsAndParens(args[0]);
            if (std.mem.eql(u8, ClangAst.getKind(a0), "InitListExpr") and ClangAst.getInner(a0).len == 0) {
                try self.write("&.{}");
                return;
            }
            if (self.isSpanExpr(args[0])) {
                try self.emitExpr(args[0]);
                return;
            }
            if (self.isStlVectorExpr(args[0])) {
                try self.emitExpr(args[0]);
                try self.write(".items");
                return;
            }
            const a0_qt = ClangAst.getQualType(a0);
            const a0_dqt = ClangAst.getDesugaredQualType(a0);
            if (!isStringLiteralExpr(a0) and
                (isFixedArrayType(a0_qt) or isFixedArrayType(a0_dqt) or isStdArrayType(a0_qt) or isStdArrayType(a0_dqt)))
            {
                // If `a0` is already a C++ reference to array (`*const [N]T`), don't double-`&`.
                const is_ref_arr = std.mem.eql(u8, ClangAst.getKind(a0), "DeclRefExpr") and
                    ClangAst.getRefDecl(a0) != null and
                    self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(a0).?));
                if (is_ref_arr) {
                    try self.emitDeclRef(a0, false);
                } else {
                    try self.write("&");
                    try self.emitExpr(a0);
                }
                return;
            }
            try self.emitExpr(args[0]);
            return;
        }
        if (args.len >= 2) {
            const span_ty = try self.translateType(if (isSpanType(dqt)) dqt else qt, false);
            const ptr_is_const = std.mem.startsWith(u8, span_ty, "[]const ");
            const elem_ty = if (ptr_is_const) span_ty["[]const ".len..] else if (std.mem.startsWith(u8, span_ty, "[]")) span_ty["[]".len..] else "u8";
            if (isFixedArrayDecayExpr(args[0])) {
                const base_arr = unwrapArrayToPointerDecay(args[0]);
                if (ptr_is_const) {
                    try self.print("@as([*]const {s}, &", .{elem_ty});
                } else {
                    try self.print("@as([*]{s}, &", .{elem_ty});
                }
                try self.emitExpr(base_arr);
                try self.write(")[0..");
                try self.emitIndexExpr(args[1]);
                try self.write("]");
            } else {
                try self.emitSliceTarget(args[0]);
                try self.write("[0..");
                try self.emitIndexExpr(args[1]);
                try self.write("]");
            }
            return;
        }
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
                    try self.print(".append({s}.heap.c_allocator, ", .{self.std_alias});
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
                    try self.print(".ensureTotalCapacity({s}.heap.c_allocator, ", .{self.std_alias});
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

            // Lifting for `CheckedNumeric<T>` / `FX_SAFE_*` methods!
            if (m_inner.len > 0 and self.isCheckedNumericExpr(m_inner[0])) {
                if (std.mem.eql(u8, raw_method, "IsValid") and args.len == 0) {
                    try self.emitExpr(m_inner[0]);
                    try self.write(".isValid()");
                    return;
                }
                if (std.mem.eql(u8, raw_method, "ValueOrDie") and args.len == 0) {
                    try self.emitExpr(m_inner[0]);
                    try self.write(".valueOrDie()");
                    return;
                }
                if (std.mem.eql(u8, raw_method, "ValueOrDefault") and args.len == 1) {
                    try self.emitExpr(m_inner[0]);
                    try self.write(".valueOrDefault(");
                    try self.emitExpr(args[0]);
                    try self.write(")");
                    return;
                }
            }

            // STL / PDFium lifting for std::span / pdfium::span / pdfium::raw_span / std::string_view / std::array!
            if (m_inner.len > 0 and self.isStlLiftedExpr(m_inner[0])) {
                if ((std.mem.eql(u8, raw_method, "size") or std.mem.eql(u8, raw_method, "length")) and args.len == 0) {
                    try self.emitSpanBase(m_inner[0]);
                    try self.write(".len");
                    return;
                }
                if (std.mem.eql(u8, raw_method, "empty") and args.len == 0) {
                    try self.write("(");
                    try self.emitSpanBase(m_inner[0]);
                    try self.write(".len == 0)");
                    return;
                }
                if (std.mem.eql(u8, raw_method, "data") and args.len == 0) {
                    try self.emitSpanBase(m_inner[0]);
                    try self.write(".ptr");
                    return;
                }
                if (std.mem.eql(u8, raw_method, "first")) {
                    if (args.len == 1) {
                        try self.emitSpanBase(m_inner[0]);
                        try self.write("[0..");
                        try self.emitIndexExpr(args[0]);
                        try self.write("]");
                        return;
                    }
                    if (args.len == 0) {
                        const targs = try self.extractTemplateArgsFromNode(callee);
                        const n_str = if (targs.len >= 1)
                            stripCppIntSuffix(targs[0])
                        else
                            extractSpanStaticExtent(ClangAst.getDesugaredQualType(node)) orelse
                                extractSpanStaticExtent(ClangAst.getQualType(node)) orelse "0";
                        try self.emitSpanBase(m_inner[0]);
                        try self.print("[0..{s}]", .{n_str});
                        return;
                    }
                }
                if (std.mem.eql(u8, raw_method, "last")) {
                    if (args.len == 1) {
                        if (isTrivialExpr(m_inner[0])) {
                            try self.emitSpanBase(m_inner[0]);
                            try self.write("[");
                            try self.emitSpanBase(m_inner[0]);
                            try self.write(".len - ");
                            try self.emitIndexExpr(args[0]);
                            try self.write("..]");
                        } else {
                            const lbl = try self.allocBlkLabel();
                            try self.print("({s}: {{ const _s = ", .{lbl});
                            try self.emitExpr(m_inner[0]);
                            try self.write("; break :");
                            try self.print("{s} _s[_s.len - ", .{lbl});
                            try self.emitIndexExpr(args[0]);
                            try self.write("..]; })");
                        }
                        return;
                    }
                    if (args.len == 0) {
                        const targs = try self.extractTemplateArgsFromNode(callee);
                        const n_str = if (targs.len >= 1)
                            stripCppIntSuffix(targs[0])
                        else
                            extractSpanStaticExtent(ClangAst.getDesugaredQualType(node)) orelse "0";
                        if (isTrivialExpr(m_inner[0])) {
                            try self.emitSpanBase(m_inner[0]);
                            try self.write("[");
                            try self.emitSpanBase(m_inner[0]);
                            try self.print(".len - {s}..]", .{n_str});
                        } else {
                            const lbl = try self.allocBlkLabel();
                            try self.print("({s}: {{ const _s = ", .{lbl});
                            try self.emitExpr(m_inner[0]);
                            try self.print("; break :{s} _s[_s.len - {s}..]; }})", .{ lbl, n_str });
                        }
                        return;
                    }
                }
                if (std.mem.eql(u8, raw_method, "subspan")) {
                    // Strip trailing defaulted count args (`dynamic_extent`) from runtime subspan(off).
                    var rt_args = args;
                    while (rt_args.len > 0 and std.mem.eql(u8, ClangAst.getKind(rt_args[rt_args.len - 1]), "CXXDefaultArgExpr")) {
                        rt_args = rt_args[0 .. rt_args.len - 1];
                    }
                    if (rt_args.len == 1) {
                        try self.emitSpanBase(m_inner[0]);
                        try self.write("[");
                        try self.emitIndexExpr(rt_args[0]);
                        try self.write("..]");
                        return;
                    }
                    if (rt_args.len == 2) {
                        try self.emitSpanBase(m_inner[0]);
                        try self.write("[");
                        try self.emitIndexExpr(rt_args[0]);
                        try self.write("..][0..");
                        try self.emitIndexExpr(rt_args[1]);
                        try self.write("]");
                        return;
                    }
                    if (rt_args.len == 0) {
                        const targs = try self.extractTemplateArgsFromNode(callee);
                        const off_s = if (targs.len >= 1) stripCppIntSuffix(targs[0]) else "0";
                        try self.emitSpanBase(m_inner[0]);
                        try self.print("[{s}..]", .{off_s});
                        if (targs.len >= 2) {
                            const len_s = stripCppIntSuffix(targs[1]);
                            try self.print("[0..{s}]", .{len_s});
                        } else if (extractSpanStaticExtent(ClangAst.getDesugaredQualType(node))) |ext| {
                            // If return type has static extent (e.g. `subspan<O, N>()` where only
                            // extent was inferred) and targs didn't already emit `[0..N]`, check
                            // whether the call had 1 or 2 template args. When `targs.len == 1`
                            // (e.g. `data.subspan<64u>()`), DO NOT slice with extent — `data[64..]`
                            // already preserves the tail!
                            if (targs.len == 0) {
                                try self.print("[0..{s}]", .{ext});
                            }
                        }
                        return;
                    }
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
                    try self.emitThisExpr();
                    try self.print(".{s}(", .{try escapeZigIdent(self.arena, zig_method)});
                } else if (std.mem.eql(u8, ClangAst.getKind(base), "DeclRefExpr") and
                    ClangAst.getRefDecl(base) != null and
                    self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(base).?)))
                {
                    try self.emitDeclRef(base, false);
                    try self.print(".{s}(", .{try escapeZigIdent(self.arena, zig_method)});
                } else {
                    try self.emitExpr(m_inner[0]);
                    if (is_arrow and !self.isNewSingleExpr(m_inner[0])) {
                        try self.print(".?.{s}(", .{try escapeZigIdent(self.arena, zig_method)});
                    } else {
                        try self.print(".{s}(", .{try escapeZigIdent(self.arena, zig_method)});
                    }
                }
            } else {
                try self.emitThisExpr();
                try self.print(".{s}(", .{try escapeZigIdent(self.arena, zig_method)});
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
                try self.emitSpanBase(inner[1]);
                try self.write("[");
                try self.emitIndexExpr(inner[2]);
                try self.write("]");
                return;
            }
        }

        // 1b. Direct assignment on lifted spans / std::array / std::optional / std::vector
        // (e.g. `data = data.subspan(fill);` -> `data = data[fill..];` NOT `data.assign(...)`!)
        if (std.mem.eql(u8, op_name, "operator=") and inner.len >= 3) {
            if (self.isStlLiftedExpr(inner[1]) or self.isStlOptionalExpr(inner[1]) or self.isStlVectorExpr(inner[1])) {
                try self.emitExpr(inner[1]);
                try self.write(" = ");
                try self.emitExpr(inner[2]);
                return;
            }
            if (self.isCheckedNumericExpr(inner[1])) {
                try self.emitExpr(inner[1]);
                try self.write(" = ");
                if (self.isCheckedNumericExpr(inner[2])) {
                    try self.emitExpr(inner[2]);
                } else {
                    const cn_ty = try self.translateType(ClangAst.getDesugaredQualType(inner[1]), false);
                    try self.print("{s}.init(", .{cn_ty});
                    try self.emitExpr(inner[2]);
                    try self.write(")");
                }
                return;
            }
        }

        // 1c. `CheckedNumeric<T>` compound assignment operators (`+=`, `-=`, `*=`, `/=`)!
        if (inner.len >= 3 and self.isCheckedNumericExpr(inner[1])) {
            const cn_method: ?[]const u8 = if (std.mem.eql(u8, op_name, "operator+="))
                "addAssign"
            else if (std.mem.eql(u8, op_name, "operator-="))
                "subAssign"
            else if (std.mem.eql(u8, op_name, "operator*="))
                "mulAssign"
            else if (std.mem.eql(u8, op_name, "operator/="))
                "divAssign"
            else
                null;
            if (cn_method) |cm| {
                try self.emitExpr(inner[1]);
                try self.print(".{s}(", .{cm});
                try self.emitExpr(inner[2]);
                try self.write(")");
                return;
            }
        }

        // 1d. `std::ranges::fill(dst, val)` CPO invocation (`operator()` on `fill`)!
        if (std.mem.eql(u8, op_name, "operator()") and inner.len >= 4) {
            const cpo_name = findCalleeName(inner[1]) orelse "";
            if (std.mem.eql(u8, cpo_name, "fill")) {
                try self.write("@memset(");
                try self.emitSliceOrArrayArg(inner[2]);
                try self.write(", ");
                try self.emitExpr(inner[3]);
                try self.write(")");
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
            const cid = findCalleeRefId(inner[0]);
            const ref_flags = if (cid) |id| self.param_is_ref.get(id) else null;
            const ptr_flags = if (cid) |id| self.fn_param_is_ptr.get(id) else null;
            const vt_flags = if (cid) |id| self.fn_param_is_vtable.get(id) else null;
            const lhs_u = unwrapCastsAndParens(inner[1]);
            if (std.mem.eql(u8, ClangAst.getKind(lhs_u), "DeclRefExpr") and
                ClangAst.getRefDecl(lhs_u) != null and
                self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(lhs_u).?)))
            {
                try self.emitDeclRef(lhs_u, false);
            } else {
                try self.emitExpr(inner[1]);
            }
            try self.write(".call(");
            try self.emitCallArgList(inner[2..], ref_flags, ptr_flags, vt_flags, null, false);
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
                    try self.print(".{s}(", .{try escapeZigIdent(self.arena, zig_name)});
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

        // 1. Lift C/C++ standard math, memory, PDFium vocabulary, and GTest calls!
        if (!is_user_decl) {
            if (findCalleeName(inner[0])) |cname| {
                if (try self.tryEmitLiftedStdCall(node, inner[0], cname, args)) return;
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

    /// Emits a comma-separated call argument list, reconciling C++ reference
    /// parameters (`*T`/`*const T` via `emitArgForRef`), VTable interface values
    /// (passed by value without `&`), `new[]` slice-to-pointer decay (`.ptr`),
    /// and trailing variadic arguments bundled into a Zig tuple (`.{ ... }`).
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

    /// Lifts standard C/C++ math, memory, PDFium vocabulary (`fxcrt::Copy`,
    /// `fxcrt::Fill`, `fxcrt::Get/PutUInt*`, `FxAlignToBoundary<N>`,
    /// `std::numeric_limits<T>::max/min/lowest`, `std::to_array`), Chromium
    /// crash/branch builtins, and GoogleTest shim assertions (`__zest_expect_*`)
    /// directly into idiomatic Zig builtins and stdlib calls.
    fn tryEmitLiftedStdCall(
        self: *CppTranslator,
        call_node: std.json.Value,
        callee_node: std.json.Value,
        raw_name: []const u8,
        args: []const std.json.Value,
    ) anyerror!bool {
        // 0-arg calls: `std::numeric_limits<T>::max()` / `min()` / `lowest()`, `ImmediateCrash()`, `__builtin_trap()`.
        if (args.len == 0) {
            if (std.mem.eql(u8, raw_name, "ImmediateCrash")) {
                try self.write("@panic(\"CHECK failed\")");
                return true;
            }
            if (std.mem.eql(u8, raw_name, "__builtin_trap")) {
                try self.write("@trap()");
                return true;
            }
            if (std.mem.eql(u8, raw_name, "max") or
                std.mem.eql(u8, raw_name, "min") or
                std.mem.eql(u8, raw_name, "lowest"))
            {
                const callee_u = unwrapCastsAndParens(callee_node);
                if (std.mem.eql(u8, ClangAst.getKind(callee_u), "DeclRefExpr")) {
                    if (ClangAst.getRefDecl(callee_u)) |rd| {
                        if (std.mem.eql(u8, ClangAst.getKind(rd), "CXXMethodDecl")) {
                            const ret_zig = try self.translateType(ClangAst.getDesugaredQualType(call_node), false);
                            // Guard: ONLY lift `std::numeric_limits<T>::max/min/lowest`, never unrelated
                            // static methods like `ExternalMetric::max()`.
                            const is_num_limits = blk: {
                                if (self.getNodeSourceText(callee_u)) |src_txt| {
                                    break :blk std.mem.find(u8, src_txt, "numeric_limits") != null;
                                }
                                // Synthetic JSON fallback (no source file on disk): libc++'s
                                // `numeric_limits::max` uses typedef return `"type () ..."`.
                                break :blk std.mem.startsWith(u8, ClangAst.getQualType(rd), "type (");
                            };
                            if (is_num_limits and isNumericZigType(ret_zig)) {
                                self.uses_std = true;
                                if (isFloatZigType(ret_zig)) {
                                    if (std.mem.eql(u8, raw_name, "max")) {
                                        try self.print("{s}.math.floatMax({s})", .{ self.std_alias, ret_zig });
                                    } else if (std.mem.eql(u8, raw_name, "lowest")) {
                                        try self.print("-{s}.math.floatMax({s})", .{ self.std_alias, ret_zig });
                                    } else {
                                        try self.print("{s}.math.floatMin({s})", .{ self.std_alias, ret_zig });
                                    }
                                } else {
                                    if (std.mem.eql(u8, raw_name, "max")) {
                                        try self.print("{s}.math.maxInt({s})", .{ self.std_alias, ret_zig });
                                    } else {
                                        try self.print("{s}.math.minInt({s})", .{ self.std_alias, ret_zig });
                                    }
                                }
                                return true;
                            }
                        }
                    }
                }
            }
        }

        // GoogleTest shim assertions (`__zest_expect_*`) -> `try std.testing.expect*`!
        if (std.mem.startsWith(u8, raw_name, "__zest_expect_")) {
            self.uses_std = true;
            if (std.mem.eql(u8, raw_name, "__zest_expect_eq") and args.len == 2) {
                try self.print("try {s}.testing.expectEqual(", .{self.std_alias});
                try self.emitExpr(args[0]);
                try self.write(", ");
                try self.emitExpr(args[1]);
                try self.write(")");
                return true;
            }
            if (std.mem.eql(u8, raw_name, "__zest_expect_true") and args.len == 1) {
                try self.print("try {s}.testing.expect(", .{self.std_alias});
                try self.emitBoolExpr(args[0]);
                try self.write(")");
                return true;
            }
            if (std.mem.eql(u8, raw_name, "__zest_expect_false") and args.len == 1) {
                try self.print("try {s}.testing.expect(!(", .{self.std_alias});
                try self.emitBoolExpr(args[0]);
                try self.write("))");
                return true;
            }
            const cmp_ops = .{
                .{ "__zest_expect_ne", "!=" },
                .{ "__zest_expect_lt", "<" },
                .{ "__zest_expect_le", "<=" },
                .{ "__zest_expect_gt", ">" },
                .{ "__zest_expect_ge", ">=" },
            };
            inline for (cmp_ops) |entry| {
                if (std.mem.eql(u8, raw_name, entry[0]) and args.len == 2) {
                    try self.print("try {s}.testing.expect((", .{self.std_alias});
                    try self.emitExpr(args[0]);
                    try self.print(") {s} (", .{entry[1]});
                    try self.emitExpr(args[1]);
                    try self.write("))");
                    return true;
                }
            }
            if (std.mem.eql(u8, raw_name, "__zest_expect_near") and args.len == 3) {
                const a0_ty = try self.translateType(ClangAst.getDesugaredQualType(args[0]), false);
                try self.print("try {s}.testing.expectApproxEqAbs(", .{self.std_alias});
                if (isFloatZigType(a0_ty) and isNumericLiteral(unwrapCastsAndParens(args[0])) and isNumericLiteral(unwrapCastsAndParens(args[1]))) {
                    try self.print("@as({s}, ", .{a0_ty});
                    try self.emitExpr(args[0]);
                    try self.write(")");
                } else {
                    try self.emitExpr(args[0]);
                }
                try self.write(", ");
                try self.emitExpr(args[1]);
                try self.write(", ");
                try self.emitExpr(args[2]);
                try self.write(")");
                return true;
            }
        }

        // 1-arg math builtins, `strlen`, `FxAlignToBoundary<N>`, `fxcrt::GetUInt*`,
        // `std::to_array`, and transparent `std::move`/`std::forward`.
        if (args.len == 1) {
            if (std.mem.eql(u8, raw_name, "move") or std.mem.eql(u8, raw_name, "forward") or std.mem.eql(u8, raw_name, "to_array")) {
                try self.emitExpr(args[0]);
                return true;
            }
            if (std.mem.eql(u8, raw_name, "FxAlignToBoundary")) {
                self.uses_std = true;
                const targs = try self.extractTemplateArgsFromNode(unwrapFunctionDecay(callee_node));
                const align_s = if (targs.len >= 1) stripCppIntSuffix(targs[0]) else "8";
                try self.print("{s}.mem.alignForward(usize, ", .{self.std_alias});
                try self.emitIndexExpr(args[0]);
                try self.print(", {s})", .{align_s});
                return true;
            }
            const byte_reads = .{
                .{ "GetUInt16LSBFirst", "u16", "2", ".little" },
                .{ "GetUInt16MSBFirst", "u16", "2", ".big" },
                .{ "GetUInt32LSBFirst", "u32", "4", ".little" },
                .{ "GetUInt32MSBFirst", "u32", "4", ".big" },
                .{ "GetUInt64LSBFirst", "u64", "8", ".little" },
                .{ "GetUInt64MSBFirst", "u64", "8", ".big" },
            };
            inline for (byte_reads) |entry| {
                if (std.mem.eql(u8, raw_name, entry[0])) {
                    self.uses_std = true;
                    try self.print("{s}.mem.readInt({s}, (", .{ self.std_alias, entry[1] });
                    try self.emitExpr(args[0]);
                    try self.print(")[0..{s}], {s})", .{ entry[2], entry[3] });
                    return true;
                }
            }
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
                try self.print("{s}.mem.len(", .{self.std_alias});
                if (isStringLiteralExpr(args[0])) {
                    try self.write("@as([*:0]const u8, ");
                    try self.emitExpr(args[0]);
                    try self.write(")");
                } else {
                    const qt = std.mem.trim(u8, ClangAst.getQualType(args[0]), " ");
                    const is_const_cstr = std.mem.eql(u8, qt, "const char *") and
                        !isFixedArrayDecayExpr(args[0]) and !self.isNewArrayExpr(args[0]) and !self.isExprIndexedPtr(args[0]);
                    if (is_const_cstr) {
                        try self.emitRawPtrNonNull(args[0]);
                    } else {
                        try self.write("@as([*:0]const u8, @ptrCast(");
                        try self.emitRawPtrNonNull(args[0]);
                        try self.write("))");
                    }
                }
                try self.write(")");
                return true;
            }
        }

        // 2-arg std::min / std::max / std::swap / __builtin_expect / fxcrt::Copy / fxcrt::Fill / fxcrt::PutUInt*
        if (args.len == 2) {
            if (std.mem.eql(u8, raw_name, "__builtin_expect")) {
                try self.emitExpr(args[0]);
                return true;
            }
            if (std.mem.eql(u8, raw_name, "Copy") and
                self.isCopyableContainerExpr(args[0]) and
                self.isCopyableContainerExpr(args[1]))
            {
                // `fxcrt::Copy(src, dst)` -> `@memcpy(dst[0..src.len], src)`
                // Only lifted when both arguments are span/array/vector containers
                // so unrelated `Copy(int, int)` functions are never hijacked.
                if (isTrivialExpr(args[0])) {
                    try self.write("@memcpy((");
                    try self.emitSliceOrArrayArg(args[1]);
                    try self.write(")[0..(");
                    try self.emitSliceOrArrayArg(args[0]);
                    try self.write(").len], ");
                    try self.emitSliceOrArrayArg(args[0]);
                    try self.write(")");
                } else {
                    const lbl = try self.allocBlkLabel();
                    try self.print("({s}: {{ const _src = ", .{lbl});
                    try self.emitSliceOrArrayArg(args[0]);
                    try self.write("; @memcpy((");
                    try self.emitSliceOrArrayArg(args[1]);
                    try self.print(")[0.._src.len], _src); break :{s}; }})", .{lbl});
                }
                return true;
            }
            if ((std.mem.eql(u8, raw_name, "Fill") or std.mem.eql(u8, raw_name, "fill")) and
                self.isCopyableContainerExpr(args[0]))
            {
                try self.write("@memset(");
                try self.emitSliceOrArrayArg(args[0]);
                try self.write(", ");
                try self.emitExpr(args[1]);
                try self.write(")");
                return true;
            }
            const byte_writes = .{
                .{ "PutUInt16LSBFirst", "u16", "2", ".little" },
                .{ "PutUInt16MSBFirst", "u16", "2", ".big" },
                .{ "PutUInt32LSBFirst", "u32", "4", ".little" },
                .{ "PutUInt32MSBFirst", "u32", "4", ".big" },
                .{ "PutUInt64LSBFirst", "u64", "8", ".little" },
                .{ "PutUInt64MSBFirst", "u64", "8", ".big" },
            };
            inline for (byte_writes) |entry| {
                if (std.mem.eql(u8, raw_name, entry[0])) {
                    self.uses_std = true;
                    try self.print("{s}.mem.writeInt({s}, (", .{ self.std_alias, entry[1] });
                    try self.emitExpr(args[1]);
                    try self.print(")[0..{s}], ", .{entry[2]});
                    try self.emitExpr(args[0]);
                    try self.print(", {s})", .{entry[3]});
                    return true;
                }
            }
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
                try self.print("{s}.mem.swap(@TypeOf(", .{self.std_alias});
                try self.emitExpr(args[0]);
                try self.write("), ");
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

                // Typed `@memcpy`/`@memmove` is ONLY sound when dst, src, and `sizeof(T)`
                // all agree on the exact same non-void element type.
                if (extractTypedElementCount(len_arg)) |tc| {
                    const dst_elem = try self.translateElementOrPointeeType(ClangAst.getQualType(dst));
                    const src_elem = try self.translateElementOrPointeeType(ClangAst.getQualType(src));
                    const sz_elem = try self.translateType(tc.sizeof_qt, false);
                    if (dst_elem.len > 0 and !std.mem.eql(u8, dst_elem, "void") and
                        !std.mem.eql(u8, dst_elem, "anyopaque") and
                        std.mem.eql(u8, dst_elem, src_elem) and
                        std.mem.eql(u8, dst_elem, sz_elem))
                    {
                        if (isTrivialExpr(tc.count_expr)) {
                            try self.print("{s}(", .{builtin_name});
                            try self.emitSliceTarget(dst);
                            try self.write("[0..");
                            try self.emitIndexExpr(tc.count_expr);
                            try self.write("], ");
                            try self.emitSliceTarget(src);
                            try self.write("[0..");
                            try self.emitIndexExpr(tc.count_expr);
                            try self.write("])");
                        } else {
                            // Hoist non-trivial count expression once so side effects never double-evaluate.
                            const lbl = try self.allocBlkLabel();
                            try self.print("({s}: {{ const _n: usize = ", .{lbl});
                            try self.emitIndexExpr(tc.count_expr);
                            try self.print("; {s}(", .{builtin_name});
                            try self.emitSliceTarget(dst);
                            try self.write("[0.._n], ");
                            try self.emitSliceTarget(src);
                            try self.print("[0.._n]); break :{s}; }})", .{lbl});
                        }
                        return true;
                    }
                }

                // Raw byte-count fallback: cast both pointers to `[*]u8` / `[*]const u8`.
                if (isTrivialExpr(len_arg)) {
                    try self.print("{s}(@as([*]u8, @ptrCast(", .{builtin_name});
                    try self.emitRawPtrNonNull(dst);
                    try self.write("))[0..");
                    try self.emitIndexExpr(len_arg);
                    try self.write("], @as([*]const u8, @ptrCast(");
                    try self.emitRawPtrNonNull(src);
                    try self.write("))[0..");
                    try self.emitIndexExpr(len_arg);
                    try self.write("])");
                } else {
                    const lbl = try self.allocBlkLabel();
                    try self.print("({s}: {{ const _n: usize = ", .{lbl});
                    try self.emitIndexExpr(len_arg);
                    try self.print("; {s}(@as([*]u8, @ptrCast(", .{builtin_name});
                    try self.emitRawPtrNonNull(dst);
                    try self.write("))[0.._n], @as([*]const u8, @ptrCast(");
                    try self.emitRawPtrNonNull(src);
                    try self.print("))[0.._n]); break :{s}; }})", .{lbl});
                }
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
                    if (extractTypedElementCount(len_arg)) |tc| {
                        const dst_elem = try self.translateElementOrPointeeType(ClangAst.getQualType(dst));
                        const sz_elem = try self.translateType(tc.sizeof_qt, false);
                        if (dst_elem.len > 0 and std.mem.eql(u8, dst_elem, sz_elem) and
                            isScalarZeroableZigType(dst_elem))
                        {
                            const zero_lit = if (std.mem.eql(u8, dst_elem, "bool")) "false" else "0";
                            try self.write("@memset(");
                            try self.emitSliceTarget(dst);
                            try self.write("[0..");
                            try self.emitIndexExpr(tc.count_expr);
                            try self.print("], {s})", .{zero_lit});
                            return true;
                        }
                    }
                }
                try self.write("@memset(@as([*]u8, @ptrCast(");
                try self.emitRawPtrNonNull(dst);
                try self.write("))[0..");
                try self.emitIndexExpr(len_arg);
                if (is_zero) {
                    try self.write("], 0)");
                } else {
                    // C `memset` converts `int c` via `(unsigned char)c` (modulo 256),
                    // so negative values like `-1` must truncate bits rather than panic in `@intCast`.
                    try self.write("], @as(u8, @truncate(@as(u32, @bitCast(@as(i32, ");
                    try self.emitExpr(val_arg);
                    try self.write("))))))");
                }
                return true;
            }
        }

        return false;
    }

    /// Emits a sliceable target (`[]T`, `[N]T`, `[*]T`, or `[*]const T`) for typed
    /// `@memcpy`/`@memmove`/`@memset`, preserving `const` on read-only pointees
    /// and unwrapping nullable indexed pointers without losing array semantics.
    fn emitSliceTarget(self: *CppTranslator, expr: std.json.Value) anyerror!void {
        if (isFixedArrayDecayExpr(expr)) {
            try self.emitExpr(unwrapArrayToPointerDecay(expr));
            return;
        }
        if (self.isNewArrayExpr(expr) or isStringLiteralExpr(expr)) {
            try self.emitExpr(expr);
            return;
        }
        if (self.isExprIndexedPtr(expr)) {
            try self.emitExpr(expr);
            if (self.isExprNullablePtr(expr)) try self.write(".?");
            return;
        }
        const qt = ClangAst.getQualType(expr);
        const elem_ty = try self.translateElementOrPointeeType(qt);
        if (isConstPointee(qt)) {
            try self.print("@as([*]const {s}, @ptrCast(", .{elem_ty});
        } else {
            try self.print("@as([*]{s}, @ptrCast(", .{elem_ty});
        }
        try self.emitRawPtrNonNull(expr);
        try self.write("))");
    }

    /// Emits a guaranteed non-null raw pointer for `@ptrCast` / `std.mem.len`:
    /// extracts `.ptr` from `new[]` slices, takes `&arr` for fixed-size C arrays,
    /// preserves string literals directly, and unwraps nullable `?*T`/`?[*]T` via `.?`.
    fn emitRawPtrNonNull(self: *CppTranslator, expr: std.json.Value) anyerror!void {
        if (self.isNewArrayExpr(expr)) {
            try self.emitExpr(expr);
            try self.write(".ptr");
            return;
        }
        if (isStringLiteralExpr(expr)) {
            try self.emitExpr(expr);
            return;
        }
        if (isFixedArrayDecayExpr(expr)) {
            try self.write("&");
            try self.emitExpr(unwrapArrayToPointerDecay(expr));
            return;
        }
        try self.emitExpr(expr);
        if (self.isExprIndexedPtr(expr)) {
            if (self.isExprNullablePtr(expr)) try self.write(".?");
            return;
        }
        if (!self.isNewSingleExpr(expr) and !isAddressOfExpr(expr)) {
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
        const dqt = ClangAst.getDesugaredQualType(idx_node);
        const zig_ty = try self.translateType(dqt, false);
        if (std.mem.eql(u8, zig_ty, "usize") or isNumericLiteral(unwrapCastsAndParens(idx_node))) {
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
        const kind = ClangAst.getKind(node);
        const res_dqt = ClangAst.getDesugaredQualType(node);
        const res_zig = try self.translateType(res_dqt, false);
        const is_unsigned = isUnsignedIntZigType(res_zig);

        if (std.mem.eql(u8, op, ",")) {
            // Expression-level comma operator `(a, b)` -> labeled block expression.
            const lbl = try self.allocBlkLabel();
            try self.print("({s}: {{ ", .{lbl});
            try self.emitExprStmt(inner[0], 0);
            try self.print("break :{s} ", .{lbl});
            try self.emitExpr(inner[1]);
            try self.write("; })");
            return;
        }
        if (std.mem.eql(u8, op, "=")) {
            // Assignment nested inside an expression (e.g. `while ((x = f()) != 0)`).
            const lbl = try self.allocBlkLabel();
            try self.print("{s}: {{ ", .{lbl});
            try self.emitExpr(inner[0]);
            try self.write(" = ");
            try self.emitExpr(inner[1]);
            try self.print("; break :{s} ", .{lbl});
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
            if (isSignedIntZigType(res_zig)) {
                try self.write("@divTrunc(");
                try self.emitExpr(inner[0]);
                try self.write(", ");
                try self.emitExpr(inner[1]);
                try self.write(")");
                return;
            }
        }
        if (std.mem.eql(u8, op, "%")) {
            if (isSignedIntZigType(res_zig)) {
                try self.write("@rem(");
                try self.emitExpr(inner[0]);
                try self.write(", ");
                try self.emitExpr(inner[1]);
                try self.write(")");
                return;
            }
        }

        // Shift operators (`<<`, `>>`, `<<=`, `>>=`):
        // - If LHS is any comptime_int expression (`1 << n`, `((1u) << n)`, `0xff >> pos`),
        //   give it concrete Zig type `@as(res_zig, lhs)` so Zig knows `Log2Int(LHS)`.
        // - Non-comptime RHS shift counts require `@intCast(rhs)` in Zig.
        if (std.mem.eql(u8, op, "<<") or std.mem.eql(u8, op, ">>") or
            std.mem.eql(u8, op, "<<=") or std.mem.eql(u8, op, ">>="))
        {
            if (isComptimeIntExpr(inner[0]) and zigIntInfo(res_zig) != null) {
                try self.print("@as({s}, ", .{res_zig});
                try self.emitExpr(inner[0]);
                try self.write(")");
            } else {
                try self.emitExpr(inner[0]);
            }
            try self.print(" {s} ", .{op});
            // Only plain integer literals stay untyped `comptime_int`; compound
            // literal expressions (`32u - 5u`, `1 << 2`) now emit concrete Zig
            // types (`u32`/`i32`) and require `@intCast(...)` on shift RHS.
            if (isPlainIntLiteralExpr(inner[1])) {
                try self.emitExpr(inner[1]);
            } else {
                try self.write("@intCast(");
                try self.emitExpr(inner[1]);
                try self.write(")");
            }
            return;
        }

        // CompoundAssignOperator `/=` and `%=`:
        // 1. NEVER truncate RHS to `res_zig` before dividing/modding (`uint8_t(200) /= uint32_t(256)`
        //    must widen LHS to `u32`, divide `200 / 256 == 0`, then narrow back to `u8`).
        // 2. Zig forbids `/=` and `%=` on signed integers — lower to `lhs = @divTrunc(lhs, rhs)` / `@rem`.
        if (std.mem.eql(u8, kind, "CompoundAssignOperator") and
            (std.mem.eql(u8, op, "/=") or std.mem.eql(u8, op, "%=")))
        {
            const comp_dqt = ClangAst.getComputeLHSType(node);
            const rhs_dqt = ClangAst.getDesugaredQualType(inner[1]);
            const calc_zig = if (comp_dqt.len > 0)
                try self.translateType(comp_dqt, false)
            else
                try self.translateType(rhs_dqt, false);
            const needs_widen = zigIntInfo(res_zig) != null and zigIntInfo(calc_zig) != null and !std.mem.eql(u8, res_zig, calc_zig);
            const needs_signed_fn = isSignedIntZigType(calc_zig);
            if (needs_widen or needs_signed_fn) {
                const is_div = std.mem.eql(u8, op, "/=");
                if (isTrivialExpr(inner[0])) {
                    try self.emitExpr(inner[0]);
                    try self.write(" = ");
                    try self.emitCompoundDivRemRhs(inner[0], inner[1], res_zig, calc_zig, is_div, false);
                } else {
                    const lbl = try self.allocBlkLabel();
                    try self.print("({s}: {{ const _lhs = &(", .{lbl});
                    try self.emitExpr(inner[0]);
                    try self.write("); _lhs.* = ");
                    try self.emitCompoundDivRemRhs(inner[0], inner[1], res_zig, calc_zig, is_div, true);
                    try self.print("; break :{s}; }})", .{lbl});
                }
                return;
            }
        }

        // Map unsigned C++ arithmetic to Zig wrapping operators (`+%`, `-%`, `*%`,
        // `+%=`, `-%=`, `*%=`) so crypto/hash algorithms never trap in ReleaseSafe.
        const zig_op: []const u8 = if (is_unsigned) blk: {
            if (std.mem.eql(u8, op, "+")) break :blk "+%";
            if (std.mem.eql(u8, op, "-")) break :blk "-%";
            if (std.mem.eql(u8, op, "*")) break :blk "*%";
            if (std.mem.eql(u8, op, "+=")) break :blk "+%=";
            if (std.mem.eql(u8, op, "-=")) break :blk "-%=";
            if (std.mem.eql(u8, op, "*=")) break :blk "*%=";
            break :blk op;
        } else op;

        // CompoundAssignOperator where C++ promoted LHS to a wider/different type
        // for modulo-2^N commuting ops (`+`, `-`, `*`, `&`, `|`, `^`):
        // e.g. `u32 += usize` (`context->total[0] += data.size() << 3;`) or `u8 ^= i32`.
        if (std.mem.eql(u8, kind, "CompoundAssignOperator") and !isPlainIntLiteralExpr(inner[1])) {
            const rhs_dqt = ClangAst.getDesugaredQualType(inner[1]);
            const rhs_zig = try self.translateType(rhs_dqt, false);
            if (zigIntInfo(res_zig) != null and zigIntInfo(rhs_zig) != null and !std.mem.eql(u8, res_zig, rhs_zig)) {
                try self.emitExpr(inner[0]);
                try self.print(" {s} ", .{zig_op});
                try self.emitIntConvert(inner[1], rhs_zig, res_zig);
                return;
            }
            if (std.mem.eql(u8, rhs_zig, "bool") and zigIntInfo(res_zig) != null) {
                try self.emitExpr(inner[0]);
                try self.print(" {s} @as({s}, @intFromBool(", .{ zig_op, res_zig });
                try self.emitExpr(inner[1]);
                try self.write("))");
                return;
            }
        }

        // Zig forbids wrapping operators (`+%`, `-%`, `*%`) when BOTH operands are
        // untyped `comptime_int` (e.g. `1u + 2u`): give LHS concrete type `@as(res_zig, ...)`.
        const is_wrap_bin = is_unsigned and (std.mem.eql(u8, op, "+") or std.mem.eql(u8, op, "-") or std.mem.eql(u8, op, "*"));
        if (is_wrap_bin and isComptimeIntExpr(inner[0]) and isComptimeIntExpr(inner[1])) {
            try self.print("@as({s}, ", .{res_zig});
            try self.emitExpr(inner[0]);
            try self.write(")");
        } else {
            try self.emitExpr(inner[0]);
        }
        try self.print(" {s} ", .{zig_op});
        try self.emitExpr(inner[1]);
    }

    /// Emits the computed RHS for `CompoundAssignOperator` `/=` and `%=`:
    /// converts `lhs` from `res_zig` to `calc_zig` using full C++20 two's-complement
    /// rules (`computeIntConvertWrap`), computes `@divTrunc`/`@rem` (signed) or
    /// `/`/`%` (unsigned), and converts the quotient/remainder back to `res_zig`.
    fn emitCompoundDivRemRhs(
        self: *CppTranslator,
        lhs_node: std.json.Value,
        rhs_node: std.json.Value,
        res_zig: []const u8,
        calc_zig: []const u8,
        is_div: bool,
        use_ptr_lhs: bool,
    ) anyerror!void {
        const back_wrap = try computeIntConvertWrap(self.arena, calc_zig, res_zig, false);
        try self.write(back_wrap.prefix);

        if (isSignedIntZigType(calc_zig)) {
            try self.write(if (is_div) "@divTrunc(" else "@rem(");
            try self.emitWidenLhsForDiv(lhs_node, res_zig, calc_zig, use_ptr_lhs);
            try self.write(", ");
            try self.emitExpr(rhs_node);
            try self.write(")");
        } else {
            try self.emitWidenLhsForDiv(lhs_node, res_zig, calc_zig, use_ptr_lhs);
            try self.write(if (is_div) " / " else " % ");
            try self.emitExpr(rhs_node);
        }

        try self.write(back_wrap.suffix);
    }

    fn emitWidenLhsForDiv(
        self: *CppTranslator,
        lhs_node: std.json.Value,
        res_zig: []const u8,
        calc_zig: []const u8,
        use_ptr_lhs: bool,
    ) anyerror!void {
        const lhs_wrap = try computeIntConvertWrap(self.arena, res_zig, calc_zig, false);
        try self.write(lhs_wrap.prefix);
        if (use_ptr_lhs) try self.write("_lhs.*") else try self.emitExpr(lhs_node);
        try self.write(lhs_wrap.suffix);
    }

    fn emitUnaryOp(self: *CppTranslator, node: std.json.Value) anyerror!void {
        const inner = ClangAst.getInner(node);
        if (inner.len == 0) return;
        const op = ClangAst.getStr(node, "opcode") orelse return;

        if (std.mem.eql(u8, op, "*")) {
            // Pointer dereference: VTable interface pointer `?Shape` unwraps to
            // `Shape` via `.?` (no `.*`); non-null `*T` (`new T`) uses `.*`;
            // indexed `[*]T`/`[]T`/`?[*]T` uses `[0]`/`.?[0]`; nullable `?*T` uses `.?.*`.
            const operand = inner[0];
            if (self.isVTableInterfaceRefOrPtr(ClangAst.getQualType(operand))) {
                try self.emitExpr(operand);
                try self.write(".?");
                return;
            }
            try self.emitExpr(operand);
            if (self.isNewSingleExpr(operand)) {
                try self.write(".*");
            } else if (self.isNewArrayExpr(operand)) {
                try self.write("[0]");
            } else if (self.isExprIndexedPtr(operand)) {
                if (self.isExprNullablePtr(operand)) {
                    try self.write(".?[0]");
                } else {
                    try self.write("[0]");
                }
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
        if (std.mem.eql(u8, op, "-")) {
            const res_zig = try self.translateType(ClangAst.getDesugaredQualType(node), false);
            if (isUnsignedIntZigType(res_zig)) {
                // Zig forbids `-x` on unsigned types — use wrapping `-%` with
                // concrete `@as(res_zig, ...)` if the operand is `comptime_int`.
                try self.write("-%");
                if (isComptimeIntExpr(inner[0])) {
                    try self.print("@as({s}, ", .{res_zig});
                    try self.emitExpr(inner[0]);
                    try self.write(")");
                } else {
                    try self.emitExpr(inner[0]);
                }
            } else {
                try self.write("-");
                try self.emitExpr(inner[0]);
            }
            return;
        }
        if (std.mem.eql(u8, op, "~")) {
            const res_zig = try self.translateType(ClangAst.getDesugaredQualType(node), false);
            try self.write("~");
            if (isComptimeIntExpr(inner[0]) and zigIntInfo(res_zig) != null) {
                try self.print("@as({s}, ", .{res_zig});
                try self.emitExpr(inner[0]);
                try self.write(")");
            } else {
                try self.emitExpr(inner[0]);
            }
            return;
        }
        if (std.mem.eql(u8, op, "+")) {
            try self.emitExpr(inner[0]);
            return;
        }
        if (std.mem.eql(u8, op, "++") or std.mem.eql(u8, op, "--")) {
            // Expression-level `++x` / `x++` lowered to a uniquely labeled Zig block expression.
            const is_post = ClangAst.getBool(node, "isPostfix");
            const elem_ty = try self.translateType(ClangAst.getDesugaredQualType(inner[0]), false);
            const is_unsigned = isUnsignedIntZigType(elem_ty);
            const step = if (std.mem.eql(u8, op, "++"))
                (if (is_unsigned) "+%= 1" else "+= 1")
            else
                (if (is_unsigned) "-%= 1" else "-= 1");
            const lbl = try self.allocBlkLabel();
            if (is_post) {
                try self.print("({s}: {{ const _old = ", .{lbl});
                try self.emitExpr(inner[0]);
                try self.write("; ");
                try self.emitExpr(inner[0]);
                try self.print(" {s}; break :{s} _old; }})", .{ step, lbl });
            } else {
                try self.print("({s}: {{ ", .{lbl});
                try self.emitExpr(inner[0]);
                try self.print(" {s}; break :{s} ", .{ step, lbl });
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
        return self.translateTypeFull(raw_qt, is_indexed_ptr, false, false);
    }

    /// Lowers a variable/parameter's type using both its indexed-pointer and
    /// nullable-pointer usage flags (`[*]T` vs `?[*]T` vs `?*T`).
    fn translateVarType(self: *CppTranslator, raw_qt: []const u8, var_id: []const u8) anyerror![]const u8 {
        return self.translateTypeFull(
            raw_qt,
            self.indexed_ptr_ids.contains(var_id),
            self.nullable_ptr_ids.contains(var_id),
            false,
        );
    }

    fn translateExternType(self: *CppTranslator, raw_qt: []const u8) anyerror![]const u8 {
        return self.translateTypeFull(raw_qt, false, false, true);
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

    /// Translates the element type of either a pointer (`T *` / `const T *`) or
    /// fixed-size array (`T[N]` / `const T[N]`).
    fn translateElementOrPointeeType(self: *CppTranslator, raw_qt: []const u8) anyerror![]const u8 {
        var s = std.mem.trim(u8, raw_qt, " \t");
        if (std.mem.endsWith(u8, s, "]")) {
            if (std.mem.findScalarLast(u8, s, '[')) |lbrack| {
                s = std.mem.trim(u8, s[0..lbrack], " \t");
                if (std.mem.startsWith(u8, s, "const ")) {
                    s = std.mem.trimStart(u8, s["const ".len..], " ");
                }
                return self.translateType(s, false);
            }
        }
        return self.translatePointeeType(s);
    }

    fn translateTypeEx(
        self: *CppTranslator,
        raw_qt: []const u8,
        is_indexed_ptr: bool,
        is_extern_c: bool,
    ) anyerror![]const u8 {
        return self.translateTypeFull(raw_qt, is_indexed_ptr, false, is_extern_c);
    }

    fn translateTypeFull(
        self: *CppTranslator,
        raw_qt: []const u8,
        is_indexed_ptr: bool,
        is_nullable_ptr: bool,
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

        // Strip leading and trailing `const` for value types (re-applied for pointers/refs).
        var stripped = s;
        if (std.mem.startsWith(u8, stripped, "const ")) {
            stripped = std.mem.trimStart(u8, stripped["const ".len..], " ");
        }
        if (std.mem.endsWith(u8, stripped, " const")) {
            stripped = std.mem.trimEnd(u8, stripped[0 .. stripped.len - " const".len], " ");
        }

        // 1. Function pointer: e.g. `void (*)(const char *)`
        if (std.mem.find(u8, s, "(*)") != null) {
            return try self.translateFnPtrType(s, is_extern_c);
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
            return try self.translatePointerOrRef(base, true, false, false, is_extern_c);
        }
        if (std.mem.endsWith(u8, s, "&")) {
            const base = std.mem.trimEnd(u8, s[0 .. s.len - 1], " ");
            return try self.translatePointerOrRef(base, true, false, false, is_extern_c);
        }

        // 3. C++ Pointer: `T *`
        if (std.mem.endsWith(u8, s, "*")) {
            const base = std.mem.trimEnd(u8, s[0 .. s.len - 1], " ");
            return try self.translatePointerOrRef(base, false, is_indexed_ptr, is_nullable_ptr, is_extern_c);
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

        // 5. STL & PDFium Vocabulary Lifting (top-level comma splitting strips default args!)
        // 5a. Spans: `std::span<T[, E]>`, `pdfium::span<T[, E]>`, `pdfium::raw_span<T[, E]>`, `fxcrt::span<T[, E]>`
        if (extractSpanTemplateInner(stripped)) |inner| {
            var it = splitTopLevelCommas(inner);
            const first_arg = std.mem.trim(u8, it.next() orelse inner, " ");
            const is_c = std.mem.startsWith(u8, first_arg, "const ") or std.mem.endsWith(u8, first_arg, " const");
            var elem_raw = first_arg;
            if (std.mem.startsWith(u8, elem_raw, "const ")) {
                elem_raw = std.mem.trimStart(u8, elem_raw["const ".len..], " ");
            }
            if (std.mem.endsWith(u8, elem_raw, " const")) {
                elem_raw = std.mem.trimEnd(u8, elem_raw[0 .. elem_raw.len - " const".len], " ");
            }
            const elem_ty = try self.translateTypeEx(elem_raw, false, false);
            return if (is_c)
                try self.arena.print("[]const {s}", .{elem_ty})
            else
                try self.arena.print("[]{s}", .{elem_ty});
        }
        // 5b. `pdfium::StrictNumeric<T>` -> transparent `T`
        if (extractTemplateArg1(stripped, &.{
            "pdfium::internal::StrictNumeric<",
            "pdfium::StrictNumeric<",
            "StrictNumeric<",
        })) |inner_t| {
            return try self.translateTypeEx(inner_t, false, false);
        }
        // 5c. `pdfium::CheckedNumeric<T>` / `FX_SAFE_*` -> `CheckedNumeric(T)` (lazy helper!)
        if (extractCheckedNumericElem(stripped)) |cn_elem| {
            self.uses_checked_numeric = true;
            const elem_ty = try self.translateTypeEx(cn_elem, false, false);
            return try self.arena.print("CheckedNumeric({s})", .{elem_ty});
        }
        if (std.mem.eql(u8, stripped, "std::string_view") or
            std.mem.startsWith(u8, stripped, "std::basic_string_view<char"))
        {
            return "[]const u8";
        }
        if (std.mem.startsWith(u8, stripped, "std::array<") and std.mem.endsWith(u8, stripped, ">")) {
            const inner = stripped["std::array<".len .. stripped.len - 1];
            var it = splitTopLevelCommas(inner);
            var elem_raw = std.mem.trim(u8, it.next() orelse "", " ");
            const len_raw = stripCppIntSuffix(std.mem.trim(u8, it.next() orelse "", " "));
            // Strip C++ element-level `const` (`std::array<const uint8_t, 256>` -> `[256]u8`).
            if (std.mem.startsWith(u8, elem_raw, "const ")) {
                elem_raw = std.mem.trimStart(u8, elem_raw["const ".len..], " ");
            }
            if (std.mem.endsWith(u8, elem_raw, " const")) {
                elem_raw = std.mem.trimEnd(u8, elem_raw[0 .. elem_raw.len - " const".len], " ");
            }
            if (elem_raw.len > 0 and len_raw.len > 0) {
                const elem_ty = try self.translateTypeEx(elem_raw, false, false);
                return try self.arena.print("[{s}]{s}", .{ len_raw, elem_ty });
            }
        }
        if (extractTemplateArg1(stripped, &.{
            "std::vector<",
            "DataVector<",
            "fxcrt::DataVector<",
            "pdfium::DataVector<",
        })) |first_arg| {
            self.uses_std = true;
            const elem_ty = try self.translateTypeEx(first_arg, false, false);
            return try self.arena.print("{s}.ArrayListUnmanaged({s})", .{ self.std_alias, elem_ty });
        }
        if (std.mem.startsWith(u8, stripped, "std::optional<") and std.mem.endsWith(u8, stripped, ">")) {
            const inner = stripped["std::optional<".len .. stripped.len - 1];
            var it = splitTopLevelCommas(inner);
            const first_arg = std.mem.trim(u8, it.next() orelse inner, " ");
            const elem_ty = try self.translateTypeEx(first_arg, false, false);
            return try self.arena.print("?{s}", .{elem_ty});
        }
        if (std.mem.startsWith(u8, stripped, "std::unique_ptr<") and std.mem.endsWith(u8, stripped, ">")) {
            const inner = stripped["std::unique_ptr<".len .. stripped.len - 1];
            var it = splitTopLevelCommas(inner);
            const first_arg = std.mem.trim(u8, it.next() orelse inner, " ");
            const elem_ty = try self.translateTypeEx(first_arg, false, false);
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

        // Guaranteed-valid fallback sanitization: NEVER emit raw C++ template
        // syntax (`<`, `>`, `,`, spaces, `*`, `&`, `(`, `)`) into Zig code!
        if (hasInvalidZigTypePathChars(clean)) {
            return try sanitizeCppTypeToIdent(self.arena, clean);
        }

        // Replace `::` with `.` for cross-namespace references
        if (std.mem.find(u8, clean, "::") != null) {
            return try std.mem.replaceOwned(u8, self.arena, clean, "::", ".");
        }

        return try escapeZigIdent(self.arena, clean);
    }

    fn translatePointerOrRef(
        self: *CppTranslator,
        pointee_raw: []const u8,
        is_ref: bool,
        is_indexed: bool,
        is_nullable: bool,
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
        // (`?Interface` for nullable pointers, `Interface` for non-null refs),
        // qualified relative to the active namespace stack!
        const clean_iface = stripTypeQualifiers(base);
        if (self.vtable_interfaces.get(clean_iface)) |iface| {
            const zig_iface = try self.formatQualifiedInterfaceName(iface);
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
            if (is_nullable) {
                return if (is_const)
                    try self.arena.print("?[*]const {s}", .{inner_ty})
                else
                    try self.arena.print("?[*]{s}", .{inner_ty});
            }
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

    fn translateFnPtrType(self: *CppTranslator, s: []const u8, is_extern_c: bool) anyerror![]const u8 {
        const star_pos = std.mem.find(u8, s, "(*)") orelse return "?*const anyopaque";
        const ret_s = std.mem.trim(u8, s[0..star_pos], " ");
        const rest = std.mem.trim(u8, s[star_pos + 3 ..], " ");
        const ret_ty = try self.translateTypeEx(ret_s, false, is_extern_c);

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
                    const pty = try self.translateTypeEx(p, false, is_extern_c);
                    try buf.appendSlice(self.arena, pty);
                }
            }
        }
        if (is_extern_c) {
            try buf.appendSlice(self.arena, ") callconv(.c) ");
        } else {
            try buf.appendSlice(self.arena, ") ");
        }
        try buf.appendSlice(self.arena, ret_ty);
        return try buf.toOwnedSlice(self.arena);
    }

    // -----------------------------------------------------------------------
    // Auto-Extern Registration & Helpers
    // -----------------------------------------------------------------------

    fn recordAutoExternFn(self: *CppTranslator, name: []const u8, qt: []const u8) !void {
        if (name.len == 0 or std.mem.startsWith(u8, name, "operator")) return;
        // Skip compiler/assertion/GTest-shim builtins that are lifted or erased.
        if (std.mem.startsWith(u8, name, "__zest_expect_") or
            std.mem.eql(u8, name, "__builtin_expect") or
            std.mem.eql(u8, name, "__builtin_trap") or
            std.mem.eql(u8, name, "ImmediateCrash") or
            std.mem.eql(u8, name, "__assert_fail") or
            std.mem.eql(u8, name, "__assert_rtn"))
        {
            return;
        }
        // Never synthesize `extern "c"` for C++-only signatures (refs or namespace-qualified types)
        // or symbols already defined at file scope in the user's translation unit.
        if (std.mem.findScalar(u8, qt, '&') != null or std.mem.find(u8, qt, "::") != null) return;
        if (self.top_level_global_names.contains(name)) return;
        const gop = try self.auto_extern_fns_seen.getOrPut(self.arena, name);
        if (!gop.found_existing) {
            try self.auto_extern_fns_list.append(self.arena, .{ .name = name, .qual_type = qt });
        }
    }

    fn recordAutoExternVar(self: *CppTranslator, name: []const u8, qt: []const u8) !void {
        if (name.len == 0) return;
        if (self.top_level_global_names.contains(name)) return;
        const gop = try self.auto_extern_vars_seen.getOrPut(self.arena, name);
        if (!gop.found_existing) {
            try self.auto_extern_vars_list.append(self.arena, .{ .name = name, .qual_type = qt });
        }
    }

    fn allocBlkLabel(self: *CppTranslator) ![]const u8 {
        const id = self.next_blk_id;
        self.next_blk_id += 1;
        return try self.arena.print("blk_{d}", .{id});
    }

    /// Formats a VTable interface type name relative to `self.ns_stack` (e.g.
    /// `Shape` inside the same namespace, or `geo.Shape` from another scope).
    fn formatQualifiedInterfaceName(self: *CppTranslator, iface: VTableInterfaceInfo) ![]const u8 {
        var common: usize = 0;
        while (common < iface.ns_path.len and common < self.ns_stack.items.len and
            std.mem.eql(u8, iface.ns_path[common], self.ns_stack.items[common])) : (common += 1)
        {}
        if (common == iface.ns_path.len) {
            return try escapeZigIdent(self.arena, iface.name);
        }
        var buf: std.ArrayList(u8) = .empty;
        for (iface.ns_path[common..]) |seg| {
            try buf.appendSlice(self.arena, try escapeZigIdent(self.arena, seg));
            try buf.append(self.arena, '.');
        }
        try buf.appendSlice(self.arena, try escapeZigIdent(self.arena, iface.name));
        return try buf.toOwnedSlice(self.arena);
    }

    fn isExprNullablePtr(self: *const CppTranslator, expr: std.json.Value) bool {
        const unwrapped = unwrapCastsAndParens(expr);
        if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr")) {
            if (ClangAst.getRefDecl(unwrapped)) |rd| {
                return self.nullable_ptr_ids.contains(ClangAst.getId(rd));
            }
        }
        return false;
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
        if (isStlLiftedType(ClangAst.getQualType(unwrapped)) or
            isStlLiftedType(ClangAst.getDesugaredQualType(unwrapped))) return true;
        if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr")) {
            if (ClangAst.getRefDecl(unwrapped)) |rd| {
                return self.stl_lifted_ids.contains(ClangAst.getId(rd));
            }
        }
        return false;
    }

    fn isSpanExpr(self: *const CppTranslator, expr: std.json.Value) bool {
        const unwrapped = unwrapCastsAndParens(expr);
        if (isSpanType(ClangAst.getQualType(unwrapped)) or
            isSpanType(ClangAst.getDesugaredQualType(unwrapped))) return true;
        if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr")) {
            if (ClangAst.getRefDecl(unwrapped)) |rd| {
                return isSpanType(ClangAst.getQualType(rd)) or isSpanType(ClangAst.getDesugaredQualType(rd));
            }
        }
        _ = self;
        return false;
    }

    fn isCheckedNumericExpr(self: *const CppTranslator, expr: std.json.Value) bool {
        const unwrapped = unwrapCastsAndParens(expr);
        if (isCheckedNumericType(ClangAst.getQualType(unwrapped)) or
            isCheckedNumericType(ClangAst.getDesugaredQualType(unwrapped))) return true;
        if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr")) {
            if (ClangAst.getRefDecl(unwrapped)) |rd| {
                return self.checked_numeric_ids.contains(ClangAst.getId(rd));
            }
        }
        return false;
    }

    fn isStlVectorExpr(self: *const CppTranslator, expr: std.json.Value) bool {
        const unwrapped = unwrapCastsAndParens(expr);
        if (isStlVectorType(ClangAst.getQualType(unwrapped)) or
            isStlVectorType(ClangAst.getDesugaredQualType(unwrapped))) return true;
        if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr")) {
            if (ClangAst.getRefDecl(unwrapped)) |rd| {
                return self.stl_vector_ids.contains(ClangAst.getId(rd));
            }
        }
        return false;
    }

    fn isStlOptionalExpr(self: *const CppTranslator, expr: std.json.Value) bool {
        const unwrapped = unwrapCastsAndParens(expr);
        if (isStlOptionalType(ClangAst.getQualType(unwrapped)) or
            isStlOptionalType(ClangAst.getDesugaredQualType(unwrapped))) return true;
        if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr")) {
            if (ClangAst.getRefDecl(unwrapped)) |rd| {
                return self.stl_optional_ids.contains(ClangAst.getId(rd));
            }
        }
        return false;
    }

    /// Emits a span/array receiver expression safely parenthesized whenever it
    /// expands to a prefix `&arr` expression (so `(&md5_padding)[0..padn]` and
    /// `(&arr).len` always bind with the right Zig precedence).
    fn emitSpanBase(self: *CppTranslator, expr: std.json.Value) anyerror!void {
        const u = unwrapCastsAndParens(expr);
        const k = ClangAst.getKind(u);
        const needs_parens = std.mem.eql(u8, k, "CXXConstructExpr") or
            std.mem.eql(u8, k, "CXXTemporaryObjectExpr") or
            std.mem.eql(u8, k, "CXXFunctionalCastExpr") or
            std.mem.eql(u8, k, "UnaryOperator");
        if (needs_parens) try self.write("(");
        try self.emitExpr(expr);
        if (needs_parens) try self.write(")");
    }

    /// Emits a slice/array argument for `@memcpy` / `@memset` (`fxcrt::Copy`,
    /// `fxcrt::Fill`, `std::ranges::fill`): value C arrays and `std::array` are
    /// emitted as `&arr` (`*[N]T` / `*const [N]T`, which expose `.len` and
    /// coerce to slices), while spans and string literals already coerce directly.
    fn emitSliceOrArrayArg(self: *CppTranslator, expr: std.json.Value) anyerror!void {
        const u = unwrapCastsAndParens(expr);
        const qt = ClangAst.getQualType(u);
        const dqt = ClangAst.getDesugaredQualType(u);
        if (!self.isSpanExpr(expr) and !isStringLiteralExpr(u) and
            (isFixedArrayType(qt) or isFixedArrayType(dqt) or isStdArrayType(qt) or isStdArrayType(dqt)))
        {
            try self.write("&");
            try self.emitExpr(u);
            return;
        }
        try self.emitExpr(expr);
    }

    /// Returns the exact cached source text covering `node`'s byte range when
    /// both range endpoints live in the same file, or `null` otherwise.
    fn getNodeSourceText(self: *CppTranslator, node: std.json.Value) ?[]const u8 {
        const byte_range = ClangAst.getNodeByteRange(node) orelse return null;
        const file_path = byte_range.file orelse self.current_source_file orelse return null;
        return self.comments.getSourceSlice(file_path, byte_range.begin, byte_range.end);
    }

    /// Returns true if `expr` has a sliceable container/array/string type
    /// (`span`, `std::array`, fixed C array, `std::vector`/`DataVector`, or
    /// string literal) — used to guard bare-name `Copy`/`Fill`/`fill` lifting
    /// so unrelated user/external scalar functions are never hijacked.
    fn isCopyableContainerExpr(self: *const CppTranslator, expr: std.json.Value) bool {
        const u = unwrapCastsAndParens(expr);
        const qt = ClangAst.getQualType(u);
        const dqt = ClangAst.getDesugaredQualType(u);
        return self.isSpanExpr(expr) or
            self.isStlVectorExpr(expr) or
            isStringLiteralExpr(u) or
            isFixedArrayType(qt) or isFixedArrayType(dqt) or
            isStdArrayType(qt) or isStdArrayType(dqt);
    }

    /// Recovers explicit template arguments (`<8>`, `<0, 4>`, `<Ctx::kOff, Ctx::kLen>`)
    /// from a `MemberExpr` or `DeclRefExpr` call target by inspecting its exact
    /// same-file source range in `self.comments` with balanced `<...>` + `(...)`
    /// scanning (avoiding breakage on `<` inside parenthesized expressions like
    /// `subspan<4, (1 < 2 ? 4 : 8)>`), converting C++ `::` to Zig `.`, with
    /// fallback to AST `TemplateArgument` children for synthetic JSON tests.
    fn extractTemplateArgsFromNode(self: *CppTranslator, node: std.json.Value) ![]const []const u8 {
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

        const bounds = findTemplateArgListBounds(raw_slice, callee_name) orelse return &.{};
        if (bounds.close <= bounds.open + 1) return &.{};

        var out: std.ArrayList([]const u8) = .empty;
        var it = splitTopLevelCommas(raw_slice[bounds.open + 1 .. bounds.close]);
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

    fn getOrCreateNsScopeCounts(self: *CppTranslator) !*std.StringHashMapUnmanaged(usize) {
        const key = try self.qualifyWithCurrentNs("");
        const gop = try self.ns_scope_counts.getOrPut(self.arena, key);
        if (!gop.found_existing) {
            gop.value_ptr.* = .empty;
        }
        return gop.value_ptr;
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
                        std.mem.eql(u8, cname, "swap") or
                        (std.mem.eql(u8, cname, "Copy") and inner.len == 3 and
                            self.isCopyableContainerExpr(inner[1]) and self.isCopyableContainerExpr(inner[2])) or
                        ((std.mem.eql(u8, cname, "Fill") or std.mem.eql(u8, cname, "fill")) and inner.len == 3 and
                            self.isCopyableContainerExpr(inner[1])) or
                        std.mem.eql(u8, cname, "ImmediateCrash") or
                        std.mem.eql(u8, cname, "__builtin_trap") or
                        std.mem.startsWith(u8, cname, "PutUInt") or
                        std.mem.startsWith(u8, cname, "__zest_expect_");
                }
            }
        }
        if (std.mem.eql(u8, kind, "CXXOperatorCallExpr") and inner.len >= 2) {
            const op_name = findCalleeName(inner[0]) orelse "";
            if (std.mem.eql(u8, op_name, "operator()") and inner.len >= 4) {
                const cpo_name = findCalleeName(inner[1]) orelse "";
                if (std.mem.eql(u8, cpo_name, "fill")) return true;
            }
            if (self.isCheckedNumericExpr(inner[1]) and isCompoundAssignOpName(op_name)) {
                return true;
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

fn mapCppOperatorName(arena: Allocator, raw: []const u8) !?[]const u8 {
    const table = .{
        .{ "operator+", "add" },
        .{ "operator-", "sub" },
        .{ "operator*", "mul" },
        .{ "operator/", "div" },
        .{ "operator%", "rem" },
        .{ "operator+=", "addAssign" },
        .{ "operator-=", "subAssign" },
        .{ "operator*=", "mulAssign" },
        .{ "operator/=", "divAssign" },
        .{ "operator%=", "remAssign" },
        .{ "operator==", "eql" },
        .{ "operator!=", "notEql" },
        .{ "operator<", "lessThan" },
        .{ "operator<=", "lessOrEql" },
        .{ "operator>", "greaterThan" },
        .{ "operator>=", "greaterOrEql" },
        .{ "operator<=>", "order" },
        .{ "operator&", "bitAnd" },
        .{ "operator|", "bitOr" },
        .{ "operator^", "bitXor" },
        .{ "operator~", "bitNot" },
        .{ "operator!", "logicalNot" },
        .{ "operator&&", "logicalAnd" },
        .{ "operator||", "logicalOr" },
        .{ "operator&=", "bitAndAssign" },
        .{ "operator|=", "bitOrAssign" },
        .{ "operator^=", "bitXorAssign" },
        .{ "operator<<", "shl" },
        .{ "operator>>", "shr" },
        .{ "operator<<=", "shlAssign" },
        .{ "operator>>=", "shrAssign" },
        .{ "operator++", "inc" },
        .{ "operator--", "dec" },
        .{ "operator=", "assign" },
        .{ "operator->", "deref" },
        .{ "operator->*", "derefMember" },
        .{ "operator,", "comma" },
        .{ "operator[]", "get" },
        .{ "operator()", "call" },
        .{ "operator bool", "toBool" },
        .{ "operator new", "opNew" },
        .{ "operator delete", "opDelete" },
        .{ "operator new[]", "opNewArray" },
        .{ "operator delete[]", "opDeleteArray" },
    };
    inline for (table) |entry| {
        if (std.mem.eql(u8, raw, entry[0])) return entry[1];
    }
    if (std.mem.startsWith(u8, raw, "operator ")) {
        const target = std.mem.trim(u8, raw["operator ".len..], " \t");
        if (target.len > 0) {
            var buf: std.ArrayList(u8) = .empty;
            try buf.appendSlice(arena, "to_");
            for (target) |ch| {
                if (std.ascii.isAlphanumeric(ch) or ch == '_') {
                    try buf.append(arena, ch);
                } else {
                    try buf.append(arena, '_');
                }
            }
            return try buf.toOwnedSlice(arena);
        }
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
    if (std.mem.findLast(u8, out, " __attribute__(")) |idx| {
        out = std.mem.trimEnd(u8, out[0..idx], " \t");
    }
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

const TypedElementCount = struct {
    count_expr: std.json.Value,
    sizeof_qt: []const u8,
};

/// Recognizes `sizeof(T) * count` or `count * sizeof(T)` byte-length arguments
/// passed to `memcpy`/`memmove`/`memset`, returning both the `count` expression
/// and the `sizeof(T)` target qualType so callers can verify type agreement.
fn extractTypedElementCount(len_node: std.json.Value) ?TypedElementCount {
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
        const sqt = extractSizeofTargetQualType(lhs);
        if (sqt.len > 0) return .{ .count_expr = inner[1], .sizeof_qt = sqt };
    }
    if (std.mem.eql(u8, ClangAst.getKind(rhs), "UnaryExprOrTypeTraitExpr") and
        std.mem.eql(u8, ClangAst.getStr(rhs, "name") orelse "", "sizeof"))
    {
        const sqt = extractSizeofTargetQualType(rhs);
        if (sqt.len > 0) return .{ .count_expr = inner[0], .sizeof_qt = sqt };
    }
    return null;
}

fn extractSizeofTargetQualType(sizeof_node: std.json.Value) []const u8 {
    const at = getArgTypeQualType(sizeof_node);
    if (at.len > 0) return at;
    const inner = ClangAst.getInner(sizeof_node);
    if (inner.len > 0) return ClangAst.getQualType(inner[0]);
    return "";
}

fn isTrivialExpr(node: std.json.Value) bool {
    const u = unwrapCastsAndParens(node);
    const k = ClangAst.getKind(u);
    if (std.mem.eql(u8, k, "IntegerLiteral") or
        std.mem.eql(u8, k, "FloatingLiteral") or
        std.mem.eql(u8, k, "DeclRefExpr") or
        std.mem.eql(u8, k, "UnaryExprOrTypeTraitExpr"))
    {
        return true;
    }
    if (std.mem.eql(u8, k, "BinaryOperator")) {
        const op = ClangAst.getStr(u, "opcode") orelse "";
        if (isAssignmentOp(op)) return false;
        const inner = ClangAst.getInner(u);
        if (inner.len == 2) return isTrivialExpr(inner[0]) and isTrivialExpr(inner[1]);
    }
    return false;
}

fn isStringLiteralExpr(node: std.json.Value) bool {
    const u = unwrapCastsAndParens(node);
    return std.mem.eql(u8, ClangAst.getKind(u), "StringLiteral");
}

fn isFixedArrayDecayExpr(node: std.json.Value) bool {
    if (isStringLiteralExpr(node)) return false;
    var cur = node;
    while (true) {
        const k = ClangAst.getKind(cur);
        if (std.mem.eql(u8, k, "ImplicitCastExpr")) {
            const ck = ClangAst.getStr(cur, "castKind") orelse "";
            if (std.mem.eql(u8, ck, "ArrayToPointerDecay")) return true;
            const inner = ClangAst.getInner(cur);
            if (inner.len > 0) {
                cur = inner[0];
                continue;
            }
        } else if (std.mem.eql(u8, k, "ParenExpr")) {
            const inner = ClangAst.getInner(cur);
            if (inner.len > 0) {
                cur = inner[0];
                continue;
            }
        }
        break;
    }
    const qt = std.mem.trim(u8, ClangAst.getQualType(cur), " ");
    return std.mem.endsWith(u8, qt, "]") and !isReferenceType(qt);
}

fn isAddressOfExpr(node: std.json.Value) bool {
    const u = unwrapCastsAndParens(node);
    return std.mem.eql(u8, ClangAst.getKind(u), "UnaryOperator") and
        std.mem.eql(u8, ClangAst.getStr(u, "opcode") orelse "", "&");
}

fn isNullLiteralExpr(node: std.json.Value) bool {
    var cur = node;
    while (true) {
        const k = ClangAst.getKind(cur);
        if (std.mem.eql(u8, k, "CXXNullPtrLiteralExpr") or
            std.mem.eql(u8, k, "GNUNullExpr"))
        {
            return true;
        }
        if (std.mem.eql(u8, k, "ImplicitCastExpr")) {
            const ck = ClangAst.getStr(cur, "castKind") orelse "";
            if (std.mem.eql(u8, ck, "NullToPointer")) return true;
            const inner = ClangAst.getInner(cur);
            if (inner.len > 0) {
                cur = inner[0];
                continue;
            }
        } else if (std.mem.eql(u8, k, "ParenExpr") or std.mem.eql(u8, k, "CStyleCastExpr")) {
            const inner = ClangAst.getInner(cur);
            if (inner.len > 0) {
                cur = inner[0];
                continue;
            }
        }
        return false;
    }
}

fn isConstPointee(raw_qt: []const u8) bool {
    var s = std.mem.trim(u8, raw_qt, " \t");
    if (std.mem.endsWith(u8, s, "&&")) {
        s = std.mem.trimEnd(u8, s[0 .. s.len - 2], " ");
    } else if (std.mem.endsWith(u8, s, "&") or std.mem.endsWith(u8, s, "*")) {
        s = std.mem.trimEnd(u8, s[0 .. s.len - 1], " ");
    }
    return std.mem.startsWith(u8, s, "const ") or std.mem.endsWith(u8, s, " const");
}

fn isLambdaMutable(lambda_node: std.json.Value) bool {
    const inner = ClangAst.getInner(lambda_node);
    if (inner.len == 0 or !std.mem.eql(u8, ClangAst.getKind(inner[0]), "CXXRecordDecl")) return false;
    for (ClangAst.getInner(inner[0])) |m| {
        if (std.mem.eql(u8, ClangAst.getKind(m), "CXXMethodDecl") and
            std.mem.eql(u8, ClangAst.getStr(m, "name") orelse "", "operator()"))
        {
            const mqt = std.mem.trimEnd(u8, ClangAst.getQualType(m), " ");
            return !std.mem.endsWith(u8, mqt, "const");
        }
    }
    return false;
}

fn isScalarZeroableZigType(zig_ty: []const u8) bool {
    const scalars = .{
        "bool", "u8",  "i8",    "u16",   "i16", "u32", "i32",
        "u64",  "i64", "usize", "isize", "f32", "f64", "f80",
    };
    inline for (scalars) |ty| {
        if (std.mem.eql(u8, zig_ty, ty)) return true;
    }
    return false;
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

fn isUnsignedIntZigType(zig_ty: []const u8) bool {
    return std.mem.eql(u8, zig_ty, "u8") or
        std.mem.eql(u8, zig_ty, "u16") or
        std.mem.eql(u8, zig_ty, "u32") or
        std.mem.eql(u8, zig_ty, "u64") or
        std.mem.eql(u8, zig_ty, "usize");
}

fn isFloatZigType(zig_ty: []const u8) bool {
    return std.mem.eql(u8, zig_ty, "f32") or
        std.mem.eql(u8, zig_ty, "f64") or
        std.mem.eql(u8, zig_ty, "f80");
}

fn zigIntBitWidth(zig_ty: []const u8) ?u16 {
    if (std.mem.eql(u8, zig_ty, "i8") or std.mem.eql(u8, zig_ty, "u8")) return 8;
    if (std.mem.eql(u8, zig_ty, "i16") or std.mem.eql(u8, zig_ty, "u16")) return 16;
    if (std.mem.eql(u8, zig_ty, "i32") or std.mem.eql(u8, zig_ty, "u32")) return 32;
    if (std.mem.eql(u8, zig_ty, "i64") or std.mem.eql(u8, zig_ty, "u64") or
        std.mem.eql(u8, zig_ty, "isize") or std.mem.eql(u8, zig_ty, "usize")) return 64;
    return null;
}

fn unsignedZigTypeForWidth(bits: u16) []const u8 {
    return switch (bits) {
        8 => "u8",
        16 => "u16",
        32 => "u32",
        else => "u64",
    };
}

fn isReferenceType(qt: []const u8) bool {
    const t = std.mem.trimEnd(u8, qt, " ");
    return std.mem.endsWith(u8, t, "&") or std.mem.find(u8, t, "(&)[") != null;
}

fn isPointerType(qt: []const u8) bool {
    const t = std.mem.trimEnd(u8, qt, " ");
    return std.mem.endsWith(u8, t, "*") or std.mem.find(u8, t, "(*)") != null;
}

fn isFixedArrayType(qt: []const u8) bool {
    const t = std.mem.trim(u8, qt, " \t");
    return std.mem.endsWith(u8, t, "]") and std.mem.find(u8, t, "(&)[") == null;
}

fn isStdArrayType(qt: []const u8) bool {
    return std.mem.find(u8, qt, "std::array<") != null or
        std.mem.find(u8, qt, "std::__1::array<") != null;
}

fn isSpanType(qt: []const u8) bool {
    return std.mem.find(u8, qt, "std::span<") != null or
        std.mem.find(u8, qt, "std::__1::span<") != null or
        std.mem.find(u8, qt, "pdfium::span<") != null or
        std.mem.find(u8, qt, "pdfium::raw_span<") != null or
        std.mem.find(u8, qt, "fxcrt::span<") != null or
        std.mem.startsWith(u8, std.mem.trimStart(u8, qt, " "), "span<") or
        std.mem.startsWith(u8, std.mem.trimStart(u8, qt, " "), "const span<");
}

fn isConstSpanType(qt: []const u8) bool {
    const inner = extractSpanTemplateInner(stripTypeQualifiers(qt)) orelse return false;
    var it = splitTopLevelCommas(inner);
    const first_arg = std.mem.trim(u8, it.next() orelse inner, " ");
    return std.mem.startsWith(u8, first_arg, "const ") or std.mem.endsWith(u8, first_arg, " const");
}

fn extractSpanTemplateInner(stripped: []const u8) ?[]const u8 {
    if (!std.mem.endsWith(u8, stripped, ">")) return null;
    const prefixes = [_][]const u8{
        "std::span<",
        "std::__1::span<",
        "pdfium::span<",
        "pdfium::raw_span<",
        "fxcrt::span<",
        "span<",
        "raw_span<",
    };
    for (prefixes) |pfx| {
        if (std.mem.startsWith(u8, stripped, pfx)) {
            return std.mem.trim(u8, stripped[pfx.len .. stripped.len - 1], " ");
        }
    }
    return null;
}

fn extractTemplateArg1(stripped: []const u8, prefixes: []const []const u8) ?[]const u8 {
    if (!std.mem.endsWith(u8, stripped, ">")) return null;
    for (prefixes) |pfx| {
        if (std.mem.startsWith(u8, stripped, pfx)) {
            const inner = stripped[pfx.len .. stripped.len - 1];
            var it = splitTopLevelCommas(inner);
            const first = std.mem.trim(u8, it.next() orelse inner, " ");
            if (first.len > 0) return first;
        }
    }
    return null;
}

fn isStrictNumericType(qt: []const u8) bool {
    return std.mem.find(u8, qt, "StrictNumeric<") != null;
}

fn isStrictNumericNode(node: std.json.Value) bool {
    return isStrictNumericType(ClangAst.getQualType(node)) or
        isStrictNumericType(ClangAst.getDesugaredQualType(node));
}

fn isCheckedNumericType(qt: []const u8) bool {
    return std.mem.find(u8, qt, "CheckedNumeric<") != null or
        std.mem.eql(u8, stripTypeQualifiers(qt), "FX_SAFE_UINT32") or
        std.mem.eql(u8, stripTypeQualifiers(qt), "FX_SAFE_INT32") or
        std.mem.eql(u8, stripTypeQualifiers(qt), "FX_SAFE_SIZE_T") or
        std.mem.eql(u8, stripTypeQualifiers(qt), "FX_SAFE_UINT64") or
        std.mem.eql(u8, stripTypeQualifiers(qt), "FX_SAFE_INT64") or
        std.mem.eql(u8, stripTypeQualifiers(qt), "FX_SAFE_UINT8") or
        std.mem.eql(u8, stripTypeQualifiers(qt), "FX_SAFE_UINT16");
}

fn extractCheckedNumericElem(stripped: []const u8) ?[]const u8 {
    if (extractTemplateArg1(stripped, &.{
        "pdfium::internal::CheckedNumeric<",
        "pdfium::CheckedNumeric<",
        "base::CheckedNumeric<",
        "CheckedNumeric<",
    })) |elem| {
        return elem;
    }
    const aliases = .{
        .{ "FX_SAFE_UINT32", "uint32_t" },
        .{ "FX_SAFE_INT32", "int32_t" },
        .{ "FX_SAFE_SIZE_T", "size_t" },
        .{ "FX_SAFE_UINT64", "uint64_t" },
        .{ "FX_SAFE_INT64", "int64_t" },
        .{ "FX_SAFE_UINT8", "uint8_t" },
        .{ "FX_SAFE_UINT16", "uint16_t" },
    };
    inline for (aliases) |entry| {
        if (std.mem.eql(u8, stripped, entry[0])) return entry[1];
    }
    return null;
}

/// Extracts static extent `N` from a Clang span qualType like
/// `"pdfium::span<unsigned char, 64>"` -> `"64"`. Returns null for dynamic_extent.
fn extractSpanStaticExtent(qt: []const u8) ?[]const u8 {
    const inner = extractSpanTemplateInner(stripTypeQualifiers(qt)) orelse return null;
    var it = splitTopLevelCommas(inner);
    _ = it.next() orelse return null;
    const second = std.mem.trim(u8, it.next() orelse return null, " ");
    if (second.len == 0) return null;
    const cleaned = stripCppIntSuffix(second);
    // Reject dynamic_extent (`18446744073709551615` / `dynamic_extent`).
    if (cleaned.len == 0 or cleaned.len >= 18) return null;
    for (cleaned) |ch| {
        if (!std.ascii.isDigit(ch)) return null;
    }
    return cleaned;
}

/// Strips trailing C++ integer literal suffixes (`u`, `U`, `l`, `L`, `ul`, `UL`,
/// `ull`, `ULL`, `z`, `zu`) from numeric tokens like `"64u"` or `"4UL"` -> `"64"`, `"4"`.
fn stripCppIntSuffix(tok: []const u8) []const u8 {
    const t = std.mem.trim(u8, tok, " \t");
    if (t.len == 0 or !std.ascii.isDigit(t[0])) return t;
    var end = t.len;
    while (end > 0) {
        const ch = t[end - 1];
        if (ch == 'u' or ch == 'U' or ch == 'l' or ch == 'L' or ch == 'z' or ch == 'Z') {
            end -= 1;
        } else {
            break;
        }
    }
    return t[0..end];
}

fn hasInvalidZigTypePathChars(s: []const u8) bool {
    for (s) |ch| {
        switch (ch) {
            '<', '>', ',', ' ', '\t', '*', '&', '(', ')', '[', ']', '~', '+', '-', '/' => return true,
            else => {},
        }
    }
    return false;
}

/// Guaranteed-valid fallback mangler: converts any unresolved C++ template or
/// qualified type string (e.g. `UnknownExternalPair<int, float>`) into a clean,
/// syntactically valid Zig identifier (`UnknownExternalPair_int_float`) so raw
/// C++ `<...>` syntax can NEVER break `zig ast-check`.
fn sanitizeCppTypeToIdent(arena: Allocator, raw: []const u8) ![]const u8 {
    var buf: std.ArrayList(u8) = .empty;
    var prev_underscore = false;
    for (raw) |ch| {
        if (std.ascii.isAlphanumeric(ch)) {
            if (buf.items.len == 0 and std.ascii.isDigit(ch)) {
                try buf.append(arena, '_');
            }
            try buf.append(arena, ch);
            prev_underscore = false;
        } else {
            if (buf.items.len > 0 and !prev_underscore) {
                try buf.append(arena, '_');
                prev_underscore = true;
            }
        }
    }
    while (buf.items.len > 0 and buf.items[buf.items.len - 1] == '_') {
        _ = buf.pop();
    }
    if (buf.items.len == 0) return "OpaqueCppType";
    return try escapeZigIdent(arena, try buf.toOwnedSlice(arena));
}

fn extractDeclOrMemberId(expr: std.json.Value) ?[]const u8 {
    const u = unwrapCastsAndParens(expr);
    const k = ClangAst.getKind(u);
    if (std.mem.eql(u8, k, "DeclRefExpr")) {
        if (ClangAst.getRefDecl(u)) |rd| {
            const id = ClangAst.getId(rd);
            return if (id.len > 0) id else null;
        }
    } else if (std.mem.eql(u8, k, "MemberExpr")) {
        return ClangAst.getReferencedMemberDeclId(u);
    }
    return null;
}

fn isStlLiftedType(qt: []const u8) bool {
    return isSpanType(qt) or
        std.mem.find(u8, qt, "std::string_view") != null or
        std.mem.find(u8, qt, "std::__1::string_view") != null or
        std.mem.find(u8, qt, "std::basic_string_view<") != null or
        isStdArrayType(qt);
}

fn isStlVectorType(qt: []const u8) bool {
    return std.mem.find(u8, qt, "std::vector<") != null or
        std.mem.find(u8, qt, "std::__1::vector<") != null or
        std.mem.find(u8, qt, "DataVector<") != null;
}

fn isStlOptionalType(qt: []const u8) bool {
    return std.mem.find(u8, qt, "std::optional<") != null or
        std.mem.find(u8, qt, "std::__1::optional<") != null;
}

fn isCompoundAssignOpName(op_name: []const u8) bool {
    return std.mem.eql(u8, op_name, "operator+=") or
        std.mem.eql(u8, op_name, "operator-=") or
        std.mem.eql(u8, op_name, "operator*=") or
        std.mem.eql(u8, op_name, "operator/=") or
        std.mem.eql(u8, op_name, "operator%=") or
        std.mem.eql(u8, op_name, "operator&=") or
        std.mem.eql(u8, op_name, "operator|=") or
        std.mem.eql(u8, op_name, "operator^=") or
        std.mem.eql(u8, op_name, "operator<<=") or
        std.mem.eql(u8, op_name, "operator>>=");
}

fn innerAssignOp(node: std.json.Value) bool {
    const inner = ClangAst.getInner(node);
    if (inner.len < 1) return false;
    const op_name = findCalleeName(inner[0]) orelse return false;
    return std.mem.eql(u8, op_name, "operator=");
}

fn unwrapArrayToPointerDecay(node: std.json.Value) std.json.Value {
    if (std.mem.eql(u8, ClangAst.getKind(node), "ImplicitCastExpr") and
        std.mem.eql(u8, ClangAst.getStr(node, "castKind") orelse "", "ArrayToPointerDecay"))
    {
        const inner = ClangAst.getInner(node);
        if (inner.len > 0) return inner[0];
    }
    return node;
}

fn isFalseLiteralExpr(node: std.json.Value) bool {
    const u = unwrapCastsAndParens(node);
    const k = ClangAst.getKind(u);
    if (std.mem.eql(u8, k, "CXXBoolLiteralExpr")) return !ClangAst.getBool(u, "value");
    if (std.mem.eql(u8, k, "IntegerLiteral")) return std.mem.eql(u8, ClangAst.getStr(u, "value") orelse "", "0");
    return false;
}

fn stmtCallsImmediateCrash(stmt: std.json.Value) bool {
    var cur = stmt;
    if (std.mem.eql(u8, ClangAst.getKind(cur), "CompoundStmt")) {
        const inner = ClangAst.getInner(cur);
        if (inner.len != 1) return false;
        cur = inner[0];
    }
    const u = unwrapCastsAndParens(cur);
    if (!std.mem.eql(u8, ClangAst.getKind(u), "CallExpr")) return false;
    const inner = ClangAst.getInner(u);
    if (inner.len == 0) return false;
    const cname = findCalleeName(inner[0]) orelse return false;
    return std.mem.eql(u8, cname, "ImmediateCrash");
}

/// Unwraps `__builtin_expect(expr, 0)` and redundant `!!` double negations from
/// Chromium `CHECK` conditions while preserving exact failure polarity.
fn unwrapCheckCond(node: std.json.Value) std.json.Value {
    var cur = unwrapCastsAndParens(node);
    if (std.mem.eql(u8, ClangAst.getKind(cur), "CallExpr")) {
        const inner = ClangAst.getInner(cur);
        if (inner.len >= 2) {
            if (findCalleeName(inner[0])) |cname| {
                if (std.mem.eql(u8, cname, "__builtin_expect")) {
                    cur = unwrapCastsAndParens(inner[1]);
                }
            }
        }
    }
    // Simplify `!!(x)` -> `x` while leaving a single `!x` intact.
    if (std.mem.eql(u8, ClangAst.getKind(cur), "UnaryOperator") and
        std.mem.eql(u8, ClangAst.getStr(cur, "opcode") orelse "", "!"))
    {
        const inner_first = ClangAst.getInner(cur);
        if (inner_first.len == 1) {
            const inner1 = unwrapCastsAndParens(inner_first[0]);
            if (std.mem.eql(u8, ClangAst.getKind(inner1), "UnaryOperator") and
                std.mem.eql(u8, ClangAst.getStr(inner1, "opcode") orelse "", "!"))
            {
                const inner_second = ClangAst.getInner(inner1);
                if (inner_second.len == 1) return unwrapCastsAndParens(inner_second[0]);
            }
        }
    }
    return cur;
}

fn exprCallsAssertFail(node: std.json.Value) bool {
    const u = unwrapCastsAndParens(node);
    if (!std.mem.eql(u8, ClangAst.getKind(u), "CallExpr")) return false;
    const inner = ClangAst.getInner(u);
    if (inner.len == 0) return false;
    const cname = findCalleeName(inner[0]) orelse return false;
    return std.mem.eql(u8, cname, "__assert_fail") or
        std.mem.eql(u8, cname, "__assert_rtn") or
        std.mem.eql(u8, cname, "_wassert");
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

/// Returns true if any `DeclRefExpr` inside `node` references `target_id`.
/// Used by `tryEmitRangeFor` to emit `|_|` when a counting loop ignores its
/// index variable (avoiding Zig's `error: unused capture`).
fn subtreeUsesDeclId(node: std.json.Value, target_id: []const u8) bool {
    if (target_id.len == 0) return true;
    if (std.mem.eql(u8, ClangAst.getKind(node), "DeclRefExpr")) {
        if (ClangAst.getRefDecl(node)) |rd| {
            if (std.mem.eql(u8, ClangAst.getId(rd), target_id)) return true;
        }
    }
    for (ClangAst.getInner(node)) |c| {
        if (subtreeUsesDeclId(c, target_id)) return true;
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
    var it = splitTopLevelCommas(params);
    var cur: usize = 0;
    while (it.next()) |p| : (cur += 1) {
        if (cur == idx) return isReferenceType(p);
    }
    return false;
}

fn ctorParamIsPtr(ctor_ty: []const u8, idx: usize) bool {
    const lp = std.mem.findScalar(u8, ctor_ty, '(') orelse return false;
    const rp = std.mem.findScalarLast(u8, ctor_ty, ')') orelse return false;
    if (rp <= lp) return false;
    const params = ctor_ty[lp + 1 .. rp];
    var it = splitTopLevelCommas(params);
    var cur: usize = 0;
    while (it.next()) |p| : (cur += 1) {
        if (cur == idx) return isPointerType(p);
    }
    return false;
}

fn isNumericLiteral(node: std.json.Value) bool {
    const k = ClangAst.getKind(node);
    return std.mem.eql(u8, k, "IntegerLiteral") or std.mem.eql(u8, k, "FloatingLiteral");
}

/// Returns true for a pure integer/character literal optionally wrapped in
/// `ConstantExpr` or `ParenExpr` (never unary `-` or `~`, which require
/// concrete integer typing when cast to unsigned).
fn isPlainIntLiteralExpr(node: std.json.Value) bool {
    var cur = node;
    while (true) {
        const k = ClangAst.getKind(cur);
        if (std.mem.eql(u8, k, "IntegerLiteral") or std.mem.eql(u8, k, "CharacterLiteral")) {
            return true;
        }
        if (std.mem.eql(u8, k, "ConstantExpr") or std.mem.eql(u8, k, "ParenExpr")) {
            const inner = ClangAst.getInner(cur);
            if (inner.len > 0) {
                cur = inner[0];
                continue;
            }
        }
        return false;
    }
}

/// Returns true when `node` emits a Zig `comptime_int` expression (literals,
/// `ConstantExpr`, parens, unary `-`/`+`/`~`, comptime binary ops, or ternary
/// with comptime branches), which MUST be pinned via `@as(T, ...)` before
/// `@bitCast`, `@truncate`, shifts, or unsigned wrapping arithmetic.
fn isComptimeIntExpr(node: std.json.Value) bool {
    const k = ClangAst.getKind(node);
    if (std.mem.eql(u8, k, "IntegerLiteral") or std.mem.eql(u8, k, "CharacterLiteral")) {
        return true;
    }
    if (std.mem.eql(u8, k, "ConstantExpr") or
        std.mem.eql(u8, k, "ParenExpr") or
        std.mem.eql(u8, k, "ExprWithCleanups") or
        std.mem.eql(u8, k, "MaterializeTemporaryExpr"))
    {
        const inner = ClangAst.getInner(node);
        return inner.len > 0 and isComptimeIntExpr(inner[0]);
    }
    if (std.mem.eql(u8, k, "UnaryOperator")) {
        const op = ClangAst.getStr(node, "opcode") orelse "";
        if (std.mem.eql(u8, op, "-") or std.mem.eql(u8, op, "+") or std.mem.eql(u8, op, "~")) {
            const inner = ClangAst.getInner(node);
            return inner.len > 0 and isComptimeIntExpr(inner[0]);
        }
        return false;
    }
    if (std.mem.eql(u8, k, "BinaryOperator")) {
        const inner = ClangAst.getInner(node);
        return inner.len == 2 and isComptimeIntExpr(inner[0]) and isComptimeIntExpr(inner[1]);
    }
    if (std.mem.eql(u8, k, "ImplicitCastExpr")) {
        const ck = ClangAst.getStr(node, "castKind") orelse "";
        const inner = ClangAst.getInner(node);
        if (inner.len > 0 and (std.mem.eql(u8, ck, "NoOp") or std.mem.eql(u8, ck, "IntegralCast"))) {
            return isPlainIntLiteralExpr(inner[0]);
        }
    }
    return false;
}

/// Returns true when `node` emits a Zig `comptime_float` expression (floating
/// literal, `ConstantExpr`, parens, unary `-`/`+`, or literal float/int-to-float
/// cast), which must be pinned to a concrete float type in runtime ternaries.
fn isComptimeFloatExpr(node: std.json.Value) bool {
    const k = ClangAst.getKind(node);
    if (std.mem.eql(u8, k, "FloatingLiteral")) return true;
    if (std.mem.eql(u8, k, "ConstantExpr") or
        std.mem.eql(u8, k, "ParenExpr") or
        std.mem.eql(u8, k, "ExprWithCleanups") or
        std.mem.eql(u8, k, "MaterializeTemporaryExpr"))
    {
        const inner = ClangAst.getInner(node);
        return inner.len > 0 and isComptimeFloatExpr(inner[0]);
    }
    if (std.mem.eql(u8, k, "UnaryOperator")) {
        const op = ClangAst.getStr(node, "opcode") orelse "";
        if (std.mem.eql(u8, op, "-") or std.mem.eql(u8, op, "+")) {
            const inner = ClangAst.getInner(node);
            return inner.len > 0 and isComptimeFloatExpr(inner[0]);
        }
        return false;
    }
    if (std.mem.eql(u8, k, "BinaryOperator")) {
        const inner = ClangAst.getInner(node);
        return inner.len == 2 and isComptimeFloatExpr(inner[0]) and isComptimeFloatExpr(inner[1]);
    }
    if (std.mem.eql(u8, k, "ImplicitCastExpr")) {
        const ck = ClangAst.getStr(node, "castKind") orelse "";
        const inner = ClangAst.getInner(node);
        if (inner.len > 0 and (std.mem.eql(u8, ck, "NoOp") or
            std.mem.eql(u8, ck, "FloatingCast") or
            std.mem.eql(u8, ck, "IntegralToFloating")))
        {
            return isNumericLiteral(inner[0]) or isComptimeFloatExpr(inner[0]);
        }
    }
    return false;
}

/// Bit-width, signedness, and pointer-size metadata for Zig primitive integers.
/// Keeping `is_ptr_sized` distinct from fixed 64-bit prevents emitting invalid
/// `@bitCast` pairs between `i64`/`u64` and `isize`/`usize` on 32-bit targets.
const ZigIntInfo = struct {
    bits: u16,
    is_unsigned: bool,
    is_ptr_sized: bool = false,
};

fn zigIntInfo(zig_ty: []const u8) ?ZigIntInfo {
    if (std.mem.eql(u8, zig_ty, "u8")) return .{ .bits = 8, .is_unsigned = true };
    if (std.mem.eql(u8, zig_ty, "u16")) return .{ .bits = 16, .is_unsigned = true };
    if (std.mem.eql(u8, zig_ty, "u32")) return .{ .bits = 32, .is_unsigned = true };
    if (std.mem.eql(u8, zig_ty, "u64")) return .{ .bits = 64, .is_unsigned = true };
    if (std.mem.eql(u8, zig_ty, "u128")) return .{ .bits = 128, .is_unsigned = true };
    if (std.mem.eql(u8, zig_ty, "usize")) return .{ .bits = 64, .is_unsigned = true, .is_ptr_sized = true };
    if (std.mem.eql(u8, zig_ty, "i8")) return .{ .bits = 8, .is_unsigned = false };
    if (std.mem.eql(u8, zig_ty, "i16")) return .{ .bits = 16, .is_unsigned = false };
    if (std.mem.eql(u8, zig_ty, "i32")) return .{ .bits = 32, .is_unsigned = false };
    if (std.mem.eql(u8, zig_ty, "i64")) return .{ .bits = 64, .is_unsigned = false };
    if (std.mem.eql(u8, zig_ty, "i128")) return .{ .bits = 128, .is_unsigned = false };
    if (std.mem.eql(u8, zig_ty, "isize")) return .{ .bits = 64, .is_unsigned = false, .is_ptr_sized = true };
    return null;
}

fn signedZigTypeForInfo(info: ZigIntInfo) []const u8 {
    if (info.is_ptr_sized) return "isize";
    return switch (info.bits) {
        8 => "i8",
        16 => "i16",
        32 => "i32",
        64 => "i64",
        128 => "i128",
        else => "isize",
    };
}

fn unsignedZigTypeForInfo(info: ZigIntInfo) []const u8 {
    if (info.is_ptr_sized) return "usize";
    return switch (info.bits) {
        8 => "u8",
        16 => "u16",
        32 => "u32",
        64 => "u64",
        128 => "u128",
        else => "usize",
    };
}

fn isNumericZigType(zig_ty: []const u8) bool {
    return zigIntInfo(zig_ty) != null or isFloatZigType(zig_ty);
}

/// Prefix/suffix pair emitted around an integer expression to convert it from
/// `src_zig` to `dst_zig` with exact C++20 two's-complement semantics.
const IntConvertWrap = struct {
    prefix: []const u8,
    suffix: []const u8,
};

/// Single source of truth for C++20 integer conversions across `emitIntConvert`,
/// `emitIntFromEnumConvert`, and mixed-sign compound `/=` / `%=`:
/// - `wrap_src = true` pins untyped `comptime_int` operands to `@as(src_zig, ...)`
///   before `@bitCast` or `@truncate`.
/// - Same-width (or both pointer-sized) sign flips use `@bitCast`.
/// - Pointer-sized (`isize`/`usize`) <-> fixed 64-bit (`i64`/`u64`) conversions
///   stay target-width agnostic (valid on both 32-bit and 64-bit targets).
/// - Signed-to-wider-unsigned sign-extends to destination-width signed first,
///   then `@bitCast`s (matching C++ sign-extension + modulo-2^N without trapping).
/// - Narrowing (signed or unsigned, same or mixed sign) uses `@truncate` + `@bitCast`.
fn computeIntConvertWrap(
    arena: Allocator,
    src_zig: []const u8,
    dst_zig: []const u8,
    wrap_src: bool,
) !IntConvertWrap {
    if (std.mem.eql(u8, src_zig, dst_zig)) {
        return .{ .prefix = "", .suffix = "" };
    }
    const src_info = zigIntInfo(src_zig);
    const dst_info = zigIntInfo(dst_zig);
    if (src_info != null and dst_info != null) {
        const si = src_info.?;
        const di = dst_info.?;
        const src_open = if (wrap_src) try arena.print("@as({s}, ", .{src_zig}) else "";
        const src_close = if (wrap_src) ")" else "";

        // 1. Same concrete width (or both pointer-sized) sign flip -> `@bitCast`.
        if ((si.is_ptr_sized == di.is_ptr_sized) and si.bits == di.bits and si.is_unsigned != di.is_unsigned) {
            return .{
                .prefix = try arena.print("@as({s}, @bitCast({s}", .{ dst_zig, src_open }),
                .suffix = try arena.print("{s}))", .{src_close}),
            };
        }

        // 2. Pointer-sized <-> 64-bit conversions (target-width agnostic for 32/64-bit).
        if (si.is_ptr_sized != di.is_ptr_sized and si.bits == 64 and di.bits == 64) {
            if (di.is_ptr_sized) {
                if (!si.is_unsigned and di.is_unsigned) {
                    return .{
                        .prefix = try arena.print("@as(usize, @truncate(@as(u64, @bitCast({s}", .{src_open}),
                        .suffix = try arena.print("{s}))))", .{src_close}),
                    };
                } else if (si.is_unsigned and !di.is_unsigned) {
                    return .{
                        .prefix = try arena.print("@as(isize, @bitCast(@as(usize, @truncate({s}", .{src_open}),
                        .suffix = try arena.print("{s}))))", .{src_close}),
                    };
                } else {
                    return .{
                        .prefix = try arena.print("@as({s}, @truncate({s}", .{ dst_zig, src_open }),
                        .suffix = try arena.print("{s}))", .{src_close}),
                    };
                }
            } else {
                if (!si.is_unsigned and di.is_unsigned) {
                    return .{ .prefix = "@as(u64, @bitCast(@as(i64, @intCast(", .suffix = "))))" };
                } else if (si.is_unsigned and !di.is_unsigned) {
                    return .{ .prefix = "@as(i64, @bitCast(@as(u64, @intCast(", .suffix = "))))" };
                } else {
                    return .{
                        .prefix = try arena.print("@as({s}, @intCast(", .{dst_zig}),
                        .suffix = "))",
                    };
                }
            }
        }

        // 3. Signed-to-wider-unsigned (`i32` -> `u64`/`usize`, `i8` -> `u32`, etc.).
        if (!si.is_unsigned and di.is_unsigned and di.bits > si.bits) {
            const signed_dst = signedZigTypeForInfo(di);
            return .{
                .prefix = try arena.print("@as({s}, @bitCast(@as({s}, @intCast({s}", .{ dst_zig, signed_dst, src_open }),
                .suffix = try arena.print("{s}))))", .{src_close}),
            };
        }

        // 4. Narrowing (`di.bits < si.bits`).
        if (di.bits < si.bits) {
            if (si.is_unsigned == di.is_unsigned) {
                return .{
                    .prefix = try arena.print("@as({s}, @truncate({s}", .{ dst_zig, src_open }),
                    .suffix = try arena.print("{s}))", .{src_close}),
                };
            }
            if (di.is_unsigned and !si.is_unsigned) {
                const same_u = unsignedZigTypeForInfo(si);
                return .{
                    .prefix = try arena.print("@as({s}, @truncate(@as({s}, @bitCast({s}", .{ dst_zig, same_u, src_open }),
                    .suffix = try arena.print("{s}))))", .{src_close}),
                };
            }
            if (!di.is_unsigned and si.is_unsigned) {
                const same_u = unsignedZigTypeForInfo(di);
                return .{
                    .prefix = try arena.print("@as({s}, @bitCast(@as({s}, @truncate({s}", .{ dst_zig, same_u, src_open }),
                    .suffix = try arena.print("{s}))))", .{src_close}),
                };
            }
        }
    }
    return .{
        .prefix = try arena.print("@as({s}, @intCast(", .{dst_zig}),
        .suffix = "))",
    };
}

/// Recursively unwraps casts, parens, temporaries, single-arg constructors
/// (including `std::optional(v)` and copy/move ctors), and `std::move(v)` /
/// `std::forward(v)` calls in a `ReturnStmt` to locate the underlying returned
/// local variable ID so RAII/vector cleanup defers can be guarded cleanly.
fn extractReturnedVarId(expr: std.json.Value) ?[]const u8 {
    var cur = expr;
    while (true) {
        const k = ClangAst.getKind(cur);
        if (std.mem.eql(u8, k, "DeclRefExpr")) {
            if (ClangAst.getRefDecl(cur)) |rd| {
                const id = ClangAst.getId(rd);
                return if (id.len > 0) id else null;
            }
            return null;
        }
        if (std.mem.eql(u8, k, "ImplicitCastExpr") or
            std.mem.eql(u8, k, "ParenExpr") or
            std.mem.eql(u8, k, "ExprWithCleanups") or
            std.mem.eql(u8, k, "MaterializeTemporaryExpr") or
            std.mem.eql(u8, k, "CXXBindTemporaryExpr") or
            std.mem.eql(u8, k, "ConstantExpr"))
        {
            const inner = ClangAst.getInner(cur);
            if (inner.len > 0) {
                cur = inner[0];
                continue;
            }
            return null;
        }
        if (std.mem.eql(u8, k, "CXXConstructExpr") or
            std.mem.eql(u8, k, "CXXFunctionalCastExpr") or
            std.mem.eql(u8, k, "CXXTemporaryObjectExpr"))
        {
            const inner = ClangAst.getInner(cur);
            if (inner.len == 1) {
                cur = inner[0];
                continue;
            }
            return null;
        }
        if (std.mem.eql(u8, k, "CallExpr")) {
            const inner = ClangAst.getInner(cur);
            if (inner.len == 2) {
                if (findCalleeName(inner[0])) |cname| {
                    if (std.mem.eql(u8, cname, "move") or std.mem.eql(u8, cname, "forward")) {
                        cur = inner[1];
                        continue;
                    }
                }
            }
            return null;
        }
        return null;
    }
}

/// Picks a parameter shadow name (`<p>_arg`, `<p>_arg_1`, ...) guaranteed not
/// to collide with any other parameter name in the same function signature.
fn pickUniqueParamShadowName(
    arena: Allocator,
    pname: []const u8,
    used: *const std.StringHashMapUnmanaged(void),
) ![]const u8 {
    const base = try arena.print("{s}_arg", .{pname});
    if (!used.contains(base)) return base;
    var suffix: usize = 1;
    while (true) : (suffix += 1) {
        const cand = try arena.print("{s}_arg_{d}", .{ pname, suffix });
        if (!used.contains(cand)) return cand;
    }
}

/// Formats `s` as a safely escaped Zig string literal (`"..."`), escaping
/// quotes, backslashes, control characters, and non-printable bytes so user
/// `--import` paths can never inject arbitrary Zig syntax.
fn formatZigStringLiteral(arena: Allocator, s: []const u8) ![]const u8 {
    var buf: std.ArrayList(u8) = .empty;
    try buf.append(arena, '"');
    for (s) |ch| {
        switch (ch) {
            '"' => try buf.appendSlice(arena, "\\\""),
            '\\' => try buf.appendSlice(arena, "\\\\"),
            '\n' => try buf.appendSlice(arena, "\\n"),
            '\r' => try buf.appendSlice(arena, "\\r"),
            '\t' => try buf.appendSlice(arena, "\\t"),
            else => {
                if (ch >= 0x20 and ch < 0x7f) {
                    try buf.append(arena, ch);
                } else {
                    const hex = try arena.print("\\x{x:0>2}", .{ch});
                    try buf.appendSlice(arena, hex);
                }
            },
        }
    }
    try buf.append(arena, '"');
    return try buf.toOwnedSlice(arena);
}

const AngleBounds = struct {
    open: usize,
    close: usize,
};

/// Finds the balanced `<...>` template argument list belonging to `callee_name`
/// inside `raw_slice`, handling `<` inside parenthesized expressions (such as
/// `subspan<4, (1 < 2 ? 4 : 8)>`), nested templates, and chained calls.
fn findTemplateArgListBounds(raw_slice: []const u8, callee_name: []const u8) ?AngleBounds {
    const trimmed_end = std.mem.trimEnd(u8, raw_slice, " \t\r\n").len;
    var best: ?AngleBounds = null;

    if (callee_name.len > 0) {
        var pos: usize = 0;
        while (pos + callee_name.len < raw_slice.len) {
            const rel = std.mem.find(u8, raw_slice[pos..], callee_name) orelse break;
            const match_start = pos + rel;
            const match_end = match_start + callee_name.len;
            pos = match_start + 1;

            // Ensure identifier boundary before `callee_name`.
            if (match_start > 0 and isIdentChar(raw_slice[match_start - 1])) continue;

            // Skip optional horizontal/line whitespace between name and `<`.
            var lt = match_end;
            while (lt < raw_slice.len and std.ascii.isWhitespace(raw_slice[lt])) : (lt += 1) {}
            if (lt >= raw_slice.len or raw_slice[lt] != '<') continue;
            // Reject `<<` shift operator.
            if (lt + 1 < raw_slice.len and raw_slice[lt + 1] == '<') continue;

            if (findMatchingAngleClose(raw_slice, lt)) |gt| {
                best = .{ .open = lt, .close = gt };
                // Exact match ending at the final `>` of this expression wins immediately.
                if (gt + 1 == trimmed_end) return best;
            }
        }
        return best;
    }

    // Fallback when `callee_name` is unknown: locate the balanced `<...>` whose
    // closing `>` ends at `trimmed_end - 1`.
    var i: usize = 0;
    while (i < raw_slice.len) : (i += 1) {
        if (raw_slice[i] == '<' and (i + 1 >= raw_slice.len or raw_slice[i + 1] != '<')) {
            if (findMatchingAngleClose(raw_slice, i)) |gt| {
                best = .{ .open = i, .close = gt };
                if (gt + 1 == trimmed_end) return best;
            }
        }
    }
    return best;
}

fn findMatchingAngleClose(slice: []const u8, open_idx: usize) ?usize {
    var angle_depth: usize = 0;
    var paren_depth: usize = 0;
    var bracket_depth: usize = 0;
    var i: usize = open_idx;
    while (i < slice.len) : (i += 1) {
        const ch = slice[i];
        if (ch == '"' or ch == '\'') {
            const quote = ch;
            i += 1;
            while (i < slice.len) : (i += 1) {
                if (slice[i] == '\\' and i + 1 < slice.len) {
                    i += 1;
                    continue;
                }
                if (slice[i] == quote) break;
            }
            continue;
        }
        switch (ch) {
            '(' => paren_depth += 1,
            ')' => paren_depth -|= 1,
            '[' => bracket_depth += 1,
            ']' => bracket_depth -|= 1,
            '<' => {
                if (paren_depth == 0 and bracket_depth == 0) {
                    if (i + 1 < slice.len and slice[i + 1] == '<') {
                        i += 1;
                        continue;
                    }
                    angle_depth += 1;
                }
            },
            '>' => {
                if (paren_depth == 0 and bracket_depth == 0) {
                    if (angle_depth == 0) return null;
                    angle_depth -= 1;
                    if (angle_depth == 0) return i;
                }
            },
            else => {},
        }
    }
    return null;
}

fn isIdentChar(ch: u8) bool {
    return std.ascii.isAlphanumeric(ch) or ch == '_';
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

fn escapeZigIdent(arena: Allocator, name: []const u8) ![]const u8 {
    if (name.len == 0) return "_";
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
    if (isSimpleIdent(name)) return name;
    var buf: std.ArrayList(u8) = .empty;
    try buf.appendSlice(arena, "@\"");
    for (name) |ch| {
        switch (ch) {
            '"' => try buf.appendSlice(arena, "\\\""),
            '\\' => try buf.appendSlice(arena, "\\\\"),
            '\n' => try buf.appendSlice(arena, "\\n"),
            '\r' => try buf.appendSlice(arena, "\\r"),
            '\t' => try buf.appendSlice(arena, "\\t"),
            else => {
                if (ch >= 0x20 and ch < 0x7f) {
                    try buf.append(arena, ch);
                } else {
                    try buf.append(arena, '_');
                }
            },
        }
    }
    try buf.append(arena, '"');
    return try buf.toOwnedSlice(arena);
}
