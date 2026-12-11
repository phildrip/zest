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
    /// Zero-DOM external symbol index from skipped local project headers
    /// (populated automatically by `translateJson`).
    external_symbols: []const ClangAst.ExternalSymbol = &.{},
    /// Automatically emit `@import("<rel_stem>.zig")` declarations for unresolved
    /// symbols defined in skipped local project headers.
    auto_imports: bool = false,
    /// Destination `.zig` path being written (used to compute relative import
    /// paths for `auto_imports`).
    output_file: ?[]const u8 = null,
    /// Main C++ source path (populated automatically by `translateJson` for
    /// self-import / paired-header guards).
    source_file: ?[]const u8 = null,
    /// Project root directory (used to map local header paths to relative stems).
    project_root: ?[]const u8 = null,
    /// Output root directory mirroring `project_root` in multi-file batch mode.
    out_dir: ?[]const u8 = null,
};

pub const TranslateResult = struct {
    /// Translated Zig source code (caller owns memory via `allocator`).
    zig_source: []u8,
    /// Number of `std.zig.Ast` parse errors in `zig_source` (0 means valid Zig syntax).
    parse_error_count: usize,
    /// Deduplicated local header file paths referenced by `auto_imports`
    /// (caller owns slice and each string via `allocator`; empty when `auto_imports == false`).
    referenced_headers: []const []const u8 = &.{},

    pub fn deinit(self: *const TranslateResult, allocator: Allocator) void {
        allocator.free(self.zig_source);
        for (self.referenced_headers) |h| allocator.free(h);
        if (self.referenced_headers.len > 0) allocator.free(self.referenced_headers);
    }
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

    // Run demand-driven external emission into a scratch buffer BEFORE checking
    // lazy import/helper flags so `uses_std` / `uses_pair` / `uses_string_helpers` /
    // `uses_map_helpers` / `uses_checked_numeric` triggered while resolving
    // demanded external typedefs or function signatures emit their headers!
    var auto_externs_buf: std.ArrayList(u8) = .empty;
    try translator.emitAutoExterns(&auto_externs_buf);

    // Assemble final source with lazy `const std = @import("std");` (aliased to
    // `__zig_std` if user code declares a top-level `std`), optional user imports,
    // auto-wired cross-module imports, lazy CheckedNumeric / zest_gmock helpers,
    // and only the exact external C declarations actually referenced by user code.
    if (translator.uses_checked_numeric or translator.uses_gmock or translator.uses_string_helpers or translator.uses_wstring_helpers or translator.uses_map_helpers) {
        translator.uses_std = true;
    }
    if (translator.uses_map_helpers) {
        translator.uses_default_init = true;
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
    const had_auto_imports = try translator.emitAutoImports(&final_out);
    if (translator.uses_std or options.extra_imports.len > 0 or had_auto_imports) {
        try final_out.append(scratch, '\n');
    }
    if (translator.uses_checked_numeric) {
        try translator.emitCheckedNumericHelper(&final_out);
    }
    if (translator.uses_pair) {
        try final_out.appendSlice(scratch,
            \\fn ZestPair(comptime First: type, comptime Second: type) type {
            \\    return struct {
            \\        first: First,
            \\        second: Second,
            \\    };
            \\}
            \\
            \\
        );
    }
    if (translator.uses_default_init or translator.uses_gmock) {
        try translator.emitDefaultInitHelper(&final_out);
    }
    if (translator.uses_string_helpers or translator.uses_wstring_helpers) {
        try translator.emitStringHelper(&final_out);
    }
    if (translator.uses_map_helpers) {
        try translator.emitMapHelper(&final_out);
    }
    if (translator.uses_gmock) {
        try translator.emitGmockHelper(&final_out);
    }
    try final_out.appendSlice(scratch, auto_externs_buf.items);
    try translator.appendBodyWithNsInjections(&final_out);

    // Reference any top-level namespaces that contain lifted `test "..."` blocks
    // so `zig test` discovers and executes them automatically.
    if (translator.namespaces_with_tests_list.items.len > 0) {
        try final_out.appendSlice(scratch, "\ntest {\n");
        for (translator.namespaces_with_tests_list.items) |ns_name| {
            const line = try scratch.print("    _ = {s};\n", .{try escapeZigIdent(scratch, ns_name)});
            try final_out.appendSlice(scratch, line);
        }
        try final_out.appendSlice(scratch, "}\n");
    }

    const raw_source = try final_out.toOwnedSlice(scratch);

    // Copy deduplicated referenced local header paths into caller's allocator.
    var ref_hdrs: []const []const u8 = &.{};
    if (translator.auto_import_mods_list.items.len > 0) {
        const list = try allocator.alloc([]const u8, translator.auto_import_mods_list.items.len);
        var filled: usize = 0;
        errdefer {
            for (list[0..filled]) |h| allocator.free(h);
            allocator.free(list);
        }
        for (translator.auto_import_mods_list.items) |m| {
            list[filled] = try allocator.dupe(u8, m.header_file);
            filled += 1;
        }
        ref_hdrs = list;
    }
    errdefer {
        for (ref_hdrs) |h| allocator.free(h);
        if (ref_hdrs.len > 0) allocator.free(ref_hdrs);
    }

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
            .referenced_headers = ref_hdrs,
        };
    }

    return .{
        .zig_source = try allocator.dupe(u8, raw_source),
        .parse_error_count = err_count,
        .referenced_headers = ref_hdrs,
    };
}

/// Convenience entry point: translates pre-filtered Clang AST declarations
/// (from either `ClangAst.streamClangAstDecls` or `ClangAst.extractUserDecls`)
/// directly to idiomatic Zig.
pub fn translateParsed(
    allocator: Allocator,
    parsed: *const ClangAst.ParsedDecls,
    source_file: ?[]const u8,
    options: TranslateOptions,
) !TranslateResult {
    var opts = options;
    opts.decl_files = parsed.decl_files;
    opts.external_symbols = parsed.external_symbols;
    if (opts.source_file == null) opts.source_file = source_file;
    return translateDecls(allocator, parsed.decls, opts);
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
    return translateParsed(allocator, &parsed, filter.source_file, options);
}

/// Metadata for an `EnumConstantDecl` recorded in Pass 1.
///
/// Tracks `enum_decl_id` in addition to `enum_name` so `typedef enum { ... } Name;`
/// (whose `TypedefDecl` is indexed after its anonymous `EnumDecl`) resolves to
/// `Name.variant`, while true anonymous enums (`enum { MODE_A = 1 };`) have an
/// empty resolved enum name and emit direct top-level `pub const MODE_A: T = 1;`
/// constants referenced as `MODE_A`.
const EnumConstInfo = struct {
    enum_decl_id: []const u8,
    enum_name: []const u8,
    variant_name: []const u8,
    raw_name: []const u8,
    underlying_zig: []const u8,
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

/// Embedded concrete C++ base-class subobject on a derived Zig struct.
///
/// Why this exists:
/// Concrete C++ base classes carry state and non-virtual methods that cannot be
/// represented as fat-pointer VTables. Embedding each concrete base as a named
/// field (`base` for a single concrete base when unshadowed, or `base_<Name>`
/// for multiple bases / collisions) preserves exact storage, base constructor
/// initialization (`CXXCtorInitializer.baseInit`), inherited field/method
/// routing, and `DerivedToBase` pointer/reference/value projections.
const ConcreteBaseInfo = struct {
    /// Stripped C++ base type name (e.g. `"Base"`, `"ns::Base"`).
    base_clean_name: []const u8,
    /// Unqualified base name after last `::` (for matching unqualified `baseInit`).
    base_bare_name: []const u8,
    /// Zig type emitted for the embedded field.
    base_zig_ty: []const u8,
    /// Embedded Zig field name on the derived struct (`"base"` or `"base_<Name>"`).
    field_name: []const u8,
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

/// Demand category for an external header symbol lazily pulled into standalone
/// Zig output via demand-driven tree-shaking (`auto_imports == false`).
const ExternalDemandKind = enum {
    /// Referenced only behind pointers (`*T`/`?*T`) -> emits `opaque {}` unless
    /// resolved to a concrete typedef or upgraded to `value_type`.
    pointer_type,
    /// Referenced by value, as an embedded `base:` field, in an array/slice/
    /// container element, or behind `[*c]T` -> must be a sized `extern struct {}`
    /// or resolved typedef (never `opaque {}`).
    value_type,
    /// Unscoped external enum constant (`REG_ESPACE`, `CV_SHAPE_ELLIPSE`, ...)
    /// -> emits exact `pub const NAME: <IntType> = <val>;`.
    enum_const,
    /// External class template instantiated as `Name(Arg0, ...)` -> emits
    /// `pub fn Name(comptime _P0: anytype, ...) type { ... return extern struct {}; }`.
    template_fn,
    /// External C++ (namespaced, ref-taking, or templated) function -> emits a
    /// typed Zig stub function so call sites resolve cleanly.
    cpp_func,
};

/// Single demand-queued external declaration collected during Pass 2 and
/// transitively closed during `emitAutoExterns`.
const DemandedExternal = struct {
    /// Emitted path: bare `"IplImage"` at file scope, or `"cv.Mat"` / `"CFX_Path.Point"`.
    emit_path: []const u8,
    /// Lookup name in `ext_sym_by_qual` / `ext_sym_by_name`.
    lookup_name: []const u8,
    /// Optional Clang decl hex ID for O(1) lookup in `ext_sym_by_id`.
    lookup_id: []const u8 = "",
    kind: ExternalDemandKind,
    /// Number of comptime arguments for `.template_fn`.
    template_arity: usize = 0,
    /// Clang function `qualType` for `.cpp_func`.
    fn_qt: []const u8 = "",
    /// Evaluated integer literal string for `.enum_const` (when known).
    enum_val: ?[]const u8 = null,
};

/// Recorded splice position in `CppTranslator.out` immediately before the
/// closing `};` of a top-level user namespace, allowing demand-driven external
/// members belonging to that namespace to be injected without duplicate structs.
const NsInjectPoint = struct {
    ns_name: []const u8,
    offset: usize,
};

/// Directed pointer assignment/initialization edge (`dst <- src`) used to
/// propagate `indexed_ptr_ids` and `nullable_ptr_ids` across field initializers
/// (`PtrHolder(double* p_) : p(p_) {}`) and pointer copies (`int* saved = p;`).
const PtrFlowEdge = struct {
    dst: []const u8,
    src: []const u8,
};

/// Single template parameter descriptor for a `ClassTemplateDecl` (either a type
/// parameter `class T` or a non-type parameter `unsigned S = 6`).
const TemplateParamInfo = struct {
    name: []const u8,
    is_type: bool,
    /// Zig type for non-type parameters (e.g. `"u32"`), empty for type parameters.
    value_zig_type: []const u8 = "",
    /// Optional C++ default argument literal/type (e.g. `"6"` for `unsigned S = 6`).
    default_arg: ?[]const u8 = null,
};

/// Metadata for a known local or imported `ClassTemplateDecl`, enabling
/// `TemplateName<Arg1, Arg2>` to lower into Zig `comptime` generic calls
/// `TemplateName(ZigArg1, ZigArg2)` with trailing default arguments filled in.
const ClassTemplateInfo = struct {
    name: []const u8,
    params: []const TemplateParamInfo,
};

/// Deduplicated auto-imported local header module entry.
const AutoImportModule = struct {
    header_file: []const u8,
    alias: []const u8,
    zig_import_path: []const u8,
};

/// Single symbol binding re-exported from an auto-imported module.
const AutoImportBinding = struct {
    local_name: []const u8,
    mod_alias: []const u8,
    /// Member path inside the imported Zig module (e.g. `"Vec3"` or `"pdfium.agg.pod_deque"`).
    member_path: []const u8,
    /// Full C++ namespace path (e.g. `"pdfium::agg"` or `"ns::a"`) when the
    /// binding must be emitted inside a nested namespace re-export tree, or `""`
    /// for a direct file-scope `const <local_name> = ...;`.
    ns_path: []const u8 = "",
};

/// Parameterized test values recorded from `INSTANTIATE_TEST_SUITE_P(Prefix, Fixture, Values(...))`.
const ParamTestInstantiation = struct {
    prefix: []const u8,
    value_nodes: []const std.json.Value,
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
    uses_pair: bool = false,
    uses_default_init: bool = false,
    uses_string_helpers: bool = false,
    /// Set true lazily whenever generated Zig references `zest_wstr` (`std::wstring`
    /// lifted to `std.ArrayListUnmanaged(i32)`).
    uses_wstring_helpers: bool = false,
    /// Set true lazily whenever generated Zig references `zest_map` (lifted
    /// `std::map`/`std::unordered_map` owning string keys & owned values safely).
    uses_map_helpers: bool = false,

    /// Set true lazily whenever generated Zig uses `zest_gmock` matchers or
    /// `TEST_F`/`TEST_P` fixture runners.
    uses_gmock: bool = false,

    /// Top-level namespaces that contain lifted `test "..."` blocks so a root
    /// `test { _ = <ns>; }` reference triggers Zig's test discovery.
    namespaces_with_tests_seen: std.StringHashMapUnmanaged(void) = .empty,
    namespaces_with_tests_list: std.ArrayList([]const u8) = .empty,

    /// Nesting depth inside C++ anonymous `namespace { ... }` blocks. When > 0,
    /// declarations are emitted privately (omitting `pub`) in the enclosing scope.
    in_anonymous_ns: usize = 0,

    /// Nesting depth inside `extern "C" { ... }` (`LinkageSpecDecl` with
    /// `language == "C"`), used in Pass 1 to tag C-linkage functions and structs
    /// so paired-header declarations propagate onto `.cpp` definitions.
    in_extern_c: usize = 0,

    /// Active Zig labeled-block name for the enclosing `switch` arm when that arm
    /// contains an early `break;` targeting the `switch` rather than an outer loop.
    /// Cleared while emitting nested loops/lambdas so their `break;` stays local.
    active_switch_break_label: ?[]const u8 = null,

    /// Monotonic counter for generating unique `sw_N` switch-arm block labels.
    next_switch_lbl_id: usize = 0,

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

    /// Maps static member `VarDecl` / `CXXMethodDecl` / `EnumConstantDecl` ID ->
    /// owning record nesting path (e.g. `&.{ "Outer", "Inner" }` for
    /// `Outer::Inner::make`) so cross-scope references emit `Outer.Inner.make`.
    decl_owner_record_path: std.StringHashMapUnmanaged([]const []const u8) = .empty,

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
    /// Maps `"<record_name>|<param_count>"` -> Zig constructor name (`"init"`,
    /// `"init_2"`, ...) so `emitConstructExpr` dispatches overloaded constructors cleanly.
    record_ctor_by_arity: std.StringHashMapUnmanaged([]const u8) = .empty,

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

    /// Maps forward `extern` global `VarDecl` ID (`previousDecl`) -> defining
    /// `VarDecl` node so paired-header `extern const T kFoo;` + `.cpp` definition
    /// never emit duplicate Zig declarations.
    out_of_line_var_defs: std.StringHashMapUnmanaged(std.json.Value) = .empty,

    /// Maps function-local `static` `VarDecl` ID -> its synthesized container
    /// storage path (`"_static_<name>.val"`) so `&local_static` and reads/writes
    /// target persistent static storage instead of an expiring stack variable.
    static_local_var_paths: std.StringHashMapUnmanaged([]const u8) = .empty,
    /// Monotonic counter ensuring unique `_static_<name>` container names when
    /// sibling blocks or enclosing scopes already use `_static_<name>`.
    static_local_container_seq: usize = 0,

    /// Maps duplicate-value alias `EnumConstantDecl` Clang ID -> the canonical
    /// first enum tag name (e.g. `kLast` -> `"k_luminosity"`) so `switch` prongs
    /// emit valid `.k_luminosity` tags instead of non-tag `.k_last`.
    enum_alias_canonical_tag: std.StringHashMapUnmanaged([]const u8) = .empty,

    /// Parallel stack of per-namespace declaration name sets mirroring `ns_stack`
    /// so nested namespaces resolve exact outer-vs-inner namespace ambiguity.
    ns_decl_sets_stack: std.ArrayList(std.StringHashMapUnmanaged(void)) = .empty,

    /// Set of top-level named user namespaces emitted by this TU (e.g. `"cv"`,
    /// `"tesseract"`), used so demand-driven external members under those
    /// namespaces splice cleanly into the existing namespace struct.
    user_ns_names: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps top-level namespace name -> set of declaration names directly emitted
    /// inside that namespace (populated in Pass 1 for namespace injection dedup
    /// and namespace-vs-file-scope ambiguity detection).
    user_ns_decl_names: std.StringHashMapUnmanaged(std.StringHashMapUnmanaged(void)) = .empty,

    /// Recorded splice offsets immediately before `};` of top-level user namespaces.
    ns_inject_points: std.ArrayList(NsInjectPoint) = .empty,

    /// Rendered Zig declaration snippets to splice into top-level user namespaces.
    ns_inject_snippets: std.StringHashMapUnmanaged(std.ArrayList([]const u8)) = .empty,

    /// Maps function/method/ctor ID -> slice of booleans (true if param i is a C++ `&` ref).
    param_is_ref: std.StringHashMapUnmanaged([]const bool) = .empty,

    /// Maps function/method/ctor ID -> slice of `ParmVarDecl` IDs (for call-site
    /// `indexed_ptr` propagation to pure virtual / forward-declared parameters).
    fn_param_ids: std.StringHashMapUnmanaged([]const []const u8) = .empty,

    /// Maps function/method/ctor ID -> slice of booleans (true if param i is a raw pointer).
    fn_param_is_ptr: std.StringHashMapUnmanaged([]const bool) = .empty,

    /// Maps function/method/ctor ID -> slice of booleans (true if param i is a VTable interface).
    fn_param_is_vtable: std.StringHashMapUnmanaged([]const bool) = .empty,

    /// Maps function/method/ctor ID -> slice of optional default-argument AST nodes
    /// (indexed by parameter position) for `CXXDefaultArgExpr` fallback resolution
    /// when a Clang JSON dump omits `CXXDefaultArgExpr.inner`.
    fn_param_default_exprs: std.StringHashMapUnmanaged([]const ?std.json.Value) = .empty,

    /// Maps `"{record}|{arity}"` -> `CXXConstructorDecl` ID so user constructor
    /// `CXXConstructExpr` calls can fall back to `fn_param_default_exprs`.
    record_ctor_id_by_arity: std.StringHashMapUnmanaged([]const u8) = .empty,

    /// Clang IDs of `FunctionDecl`s declared inside `extern "C"` (propagated across
    /// `previousDecl` chains from paired headers onto `.cpp` definitions).
    extern_c_func_ids: std.StringHashMapUnmanaged(void) = .empty,

    /// Clang IDs and names of `CXXRecordDecl`s declared inside `extern "C"` blocks
    /// so C API structs/unions emit `extern struct` / `extern union`.
    extern_c_record_ids: std.StringHashMapUnmanaged(void) = .empty,
    extern_c_record_names: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps anonymous `EnumDecl` ID -> its underlying Zig integer type (`"i32"` or
    /// fixed underlying type), allowing `TypedefDecl` to register `enum_underlying_types`.
    enum_decl_underlying_by_id: std.StringHashMapUnmanaged([]const u8) = .empty,

    /// Maps anonymous `CXXRecordDecl` ID -> its ordered field names so C-style
    /// `typedef struct { int x; int y; } Name;` records register `record_field_names`
    /// for named Zig struct literal initialization (`.{ .x = 3, .y = 4 }`).
    anon_record_fields_by_id: std.StringHashMapUnmanaged([]const []const u8) = .empty,

    /// Set of record names (bare and namespace-qualified) that own by-value
    /// `std::vector` / `std::string` / `std::wstring` fields (initialized to `.empty`
    /// in Zig), so implicit default construction emits `zestDefaultInit(T)` instead
    /// of uninitialized `undefined` garbage.
    records_with_owned_fields: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps record names (qualified, and bare when at global scope or unclaimed)
    /// -> complete `CXXRecordDecl` AST node so `isRecordCAbiCompatible` and
    /// `recordHasOwnedFields` can inspect nested by-value record fields transitively.
    record_nodes_by_name: std.StringHashMapUnmanaged(std.json.Value) = .empty,

    /// Concrete (non-VTable, non-GTest) base-class subobjects embedded on derived
    /// structs, keyed by derived `CXXRecordDecl` ID and by derived record name
    /// (bare and namespace-qualified) for `baseInit`, forwarding methods, and
    /// transitive `DerivedToBase` field-chain projection.
    concrete_bases_by_id: std.StringHashMapUnmanaged([]const ConcreteBaseInfo) = .empty,
    concrete_bases_by_name: std.StringHashMapUnmanaged([]const ConcreteBaseInfo) = .empty,

    /// Maps variadic user function/method ID -> count of fixed params before `...`.
    variadic_fn_fixed_params: std.StringHashMapUnmanaged(usize) = .empty,

    /// Maps `CXXMethodDecl` ID -> true if it is an overloaded member operator.
    member_op_ids: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps `ParmVarDecl` / `VarDecl` ID -> true if its C++ type is a reference (`&`).
    ref_var_ids: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps `ParmVarDecl` / `VarDecl` ID -> true if its C++ type is an STL lifted
    /// slice/array type (`std::span`, `std::string_view`, `std::array`).
    stl_lifted_ids: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps `ParmVarDecl` / `VarDecl` ID -> true if its C++ type is `std::vector<T>` or `std::string`.
    stl_vector_ids: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps `ParmVarDecl` / `VarDecl` ID -> true if its C++ type is `std::string` (`std::basic_string<char, ...>`).
    stl_string_ids: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps `ParmVarDecl` / `VarDecl` ID -> true if its C++ type is `std::wstring` (`std::basic_string<wchar_t, ...>`).
    stl_wstring_ids: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps `ParmVarDecl` / `VarDecl` ID -> true if its C++ type is `std::map<K, V>`
    /// or `std::unordered_map<K, V>` (and `stl_string_map_ids` when `K` is `std::string`).
    stl_map_ids: std.StringHashMapUnmanaged(void) = .empty,
    stl_string_map_ids: std.StringHashMapUnmanaged(void) = .empty,

    /// Most recently seen unnamed complete `CXXRecordDecl` in Pass 1 so an
    /// immediately-following `VarDecl` (`static constexpr struct { ... } hb_max{};`)
    /// binds a clean synthetic Zig struct name (`HbMaxFunctor`) instead of `unnamed_at_...`.
    last_anon_record_node: ?std.json.Value = null,
    /// Maps Clang's stripped anonymous-record `qualType` (e.g. `"(unnamed at file.cc:12:18)"`)
    /// -> synthetic Zig struct name (e.g. `"HbMaxFunctor"`).
    anon_record_type_names: std.StringHashMapUnmanaged([]const u8) = .empty,
    /// Set of anonymous `CXXRecordDecl` IDs that define an `operator()` method.
    anon_record_has_call_op: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps `BindingDecl` ID -> true when referenced by at least one `DeclRefExpr`
    /// in the function body (Clang does not always set `isUsed` on struct/array `BindingDecl`s).
    used_binding_ids: std.StringHashMapUnmanaged(void) = .empty,

    /// Monotonic counter for synthetic `__decomp_N` locals emitted by C++17 structured bindings.
    decomp_counter: usize = 0,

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

    /// Active enclosing `CXXRecordDecl` nesting path during Pass 1 and Pass 2
    /// (mirrors `ns_stack`), used for cross-scope static member qualification
    /// and multi-level nested record metadata (`Outer::Inner::Leaf`).
    record_stack: std.ArrayList([]const u8) = .empty,

    /// Stack of active `@This()` alias identifiers for enclosing structs during
    /// shadowing resolution and emission: `"Self"` at depth 0 (preserving 100%
    /// backwards compatibility on top-level records), and `<RecordName>Self`
    /// (disambiguated with `_2`, `_3`, ... on collision) at depth >= 1 so nested
    /// structs never trigger Zig `error: ambiguous reference: Self`.
    record_self_aliases: std.ArrayList([]const u8) = .empty,

    /// Maps `CXXRecordDecl` Clang ID -> resolved `@This()` alias identifier so
    /// Pass 1 shadowing resolution and Pass 2 emission agree on the exact alias.
    record_self_alias_by_id: std.StringHashMapUnmanaged([]const u8) = .empty,

    /// Stack of per-container declaration name sets representing all active
    /// enclosing Zig containers (file scope, merged namespaces, outer structs,
    /// current struct). Checked during Pass 1 local/parameter shadowing
    /// resolution and Pass 2 synthetic parameter emission (`_arg`, forwarding
    /// methods, VTable adapters).
    enclosing_container_decls: std.ArrayList(std.StringHashMapUnmanaged(void)) = .empty,

    /// Stack of resolved parameter/local/binding identifier sets for active
    /// enclosing functions, methods, constructors, destructors, tests, and
    /// lambdas during Pass 2 emission so a reassigned parameter's synthetic
    /// `_arg` name inside a nested lambda never shadows an outer function local.
    enclosing_fn_locals: std.ArrayList(std.StringHashMapUnmanaged(void)) = .empty,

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

    /// Known local and imported `ClassTemplateDecl` metadata keyed by bare and
    /// namespace-qualified name (e.g. `"CFX_STemplate"`, `"pdfium::agg::pod_deque"`).
    class_templates: std.StringHashMapUnmanaged(ClassTemplateInfo) = .empty,
    /// Complete `ClassTemplateSpecializationDecl` nodes grouped by qualified template
    /// name so specializations attached by Clang to an earlier forward declaration
    /// (`template <class T> class Pt;`) are emitted once alongside the definition.
    class_template_specs: std.StringHashMapUnmanaged(std.ArrayList(std.json.Value)) = .empty,
    /// Tracks whether each key in `class_templates` came from a complete definition
    /// (preventing forward declarations from overwriting definitions, while allowing
    /// later definitions to replace earlier forward declarations).
    class_template_is_def: std.StringHashMapUnmanaged(bool) = .empty,

    /// Candidate auto-imported file-scope names populated in Pass 1 (when
    /// `options.auto_imports` is true) so local variables/parameters never shadow
    /// symbols auto-imported during Pass 2.
    external_import_names: std.StringHashMapUnmanaged(void) = .empty,

    /// Clang IDs of `void` functions/methods whose bodies contain GTest/GMock
    /// assertions (`EXPECT_*` / `EXPECT_THAT`) or call another such helper,
    /// automatically promoted to `!void` with `try` at call sites.
    fn_returns_error: std.StringHashMapUnmanaged(void) = .empty,

    /// True while emitting inside a `test "..."` block or a `!void` function/method
    /// where `try` is valid (false inside plain non-error-returning functions).
    current_fn_can_try: bool = false,

    /// Active template parameter names while emitting a generic `ClassTemplateDecl`
    /// body, preventing template parameters from being misclassified as externals.
    active_template_params: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps non-type template parameter names (e.g. `"S"`) -> concrete value text
    /// (e.g. `"6"`) while emitting a `ClassTemplateSpecializationDecl`, allowing
    /// uninstantiated `TemplateInstantiationPattern` static constants to resolve.
    active_spec_nontype_vals: std.StringHashMapUnmanaged([]const u8) = .empty,

    /// Indexed external header symbols from `options.external_symbols`
    /// (excluding pure lifted vocabulary headers). Keyed by Clang decl ID,
    /// bare name, and `"ns::Name"`, preferring full definitions (`is_definition == true`).
    ext_sym_by_id: std.StringHashMapUnmanaged(ClangAst.ExternalSymbol) = .empty,
    ext_sym_by_name: std.StringHashMapUnmanaged(ClangAst.ExternalSymbol) = .empty,
    ext_sym_by_qual: std.StringHashMapUnmanaged(ClangAst.ExternalSymbol) = .empty,

    /// Flat demand-driven external declaration queue (O(1) lookup/upgrade by
    /// `emit_path`, preserving deterministic emission order).
    demanded_ext_index: std.StringHashMapUnmanaged(usize) = .empty,
    demanded_ext_list: std.ArrayList(DemandedExternal) = .empty,
    /// Monotonic counter incremented whenever `demandExternalType` upgrades a
    /// `.pointer_type` entry to `.value_type`, driving multi-hop typedef upgrade
    /// convergence in `emitAutoExterns` Phase 1b.
    demanded_ext_upgrade_count: usize = 0,
    /// Active typedef names currently being resolved during `emitAutoExterns`
    /// fixpoint closure (guards against self-referential typedef cycles).
    resolving_ext_typedefs: std.StringHashMapUnmanaged(void) = .empty,
    /// True while emitting `emitAutoExterns` so `translateTypeFull` uses
    /// file-scope context and still records transitive external demands.
    in_auto_extern_emit: bool = false,

    /// Auto-imported local modules and symbol bindings collected during Pass 2.
    auto_import_mods_seen: std.StringHashMapUnmanaged([]const u8) = .empty,
    auto_import_mods_list: std.ArrayList(AutoImportModule) = .empty,
    auto_import_bindings_seen: std.StringHashMapUnmanaged(void) = .empty,
    auto_import_bindings_list: std.ArrayList(AutoImportBinding) = .empty,

    /// Parameterized `TEST_P` instantiations keyed by fixture class name.
    param_test_instantiations: std.StringHashMapUnmanaged(std.ArrayList(ParamTestInstantiation)) = .empty,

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
            // Pure forward declarations (`class Foo;`) are not emitted into Zig,
            // so do not reserve their names in `top_level_global_names` (allowing
            // `--auto-imports` to wire them from their defining local header).
            if (std.mem.eql(u8, dk, "CXXRecordDecl") and
                !ClangAst.getBool(decl, "completeDefinition") and
                ClangAst.getInner(decl).len == 0)
            {
                continue;
            }
            if (ClangAst.getStr(decl, "name")) |gname| {
                if (gname.len > 0) {
                    if (std.mem.eql(u8, gname, "std")) {
                        self.std_alias = "__zig_std";
                    }
                    try self.top_level_global_names.put(self.arena, gname, {});
                    if (std.mem.eql(u8, dk, "NamespaceDecl")) {
                        try self.user_ns_names.put(self.arena, gname, {});
                    }
                }
            }
            if (std.mem.eql(u8, dk, "VarDecl")) {
                try self.top_level_var_ids.put(self.arena, ClangAst.getId(decl), {});
            } else if (std.mem.eql(u8, dk, "EnumDecl") and (ClangAst.getStr(decl, "name") == null or ClangAst.getStr(decl, "name").?.len == 0)) {
                // Anonymous top-level enum constants emit directly as file-scope
                // `pub const NAME: T = ...;` decls, so reserve their names against shadowing.
                for (ClangAst.getInner(decl)) |ec| {
                    if (std.mem.eql(u8, ClangAst.getKind(ec), "EnumConstantDecl")) {
                        if (ClangAst.getStr(ec, "name")) |ec_name| {
                            if (ec_name.len > 0) try self.top_level_global_names.put(self.arena, ec_name, {});
                        }
                    }
                }
            } else if (std.mem.eql(u8, dk, "LinkageSpecDecl") or
                (std.mem.eql(u8, dk, "NamespaceDecl") and (ClangAst.getStr(decl, "name") == null or ClangAst.getStr(decl, "name").?.len == 0)))
            {
                // Anonymous namespaces and `extern "C"` blocks emit directly into
                // file scope, so register their top-level names & globals too
                // (skipping pure forward-declared `CXXRecordDecl`s).
                for (ClangAst.getInner(decl)) |child| {
                    if (ClangAst.getBool(child, "isImplicit")) continue;
                    const ck = ClangAst.getKind(child);
                    if (std.mem.eql(u8, ck, "CXXRecordDecl") and
                        !ClangAst.getBool(child, "completeDefinition") and
                        ClangAst.getInner(child).len == 0)
                    {
                        continue;
                    }
                    if (ClangAst.getStr(child, "name")) |cname| {
                        if (cname.len > 0) try self.top_level_global_names.put(self.arena, cname, {});
                    }
                    if (std.mem.eql(u8, ck, "VarDecl")) {
                        try self.top_level_var_ids.put(self.arena, ClangAst.getId(child), {});
                    } else if (std.mem.eql(u8, ck, "EnumDecl") and (ClangAst.getStr(child, "name") == null or ClangAst.getStr(child, "name").?.len == 0)) {
                        for (ClangAst.getInner(child)) |ec| {
                            if (std.mem.eql(u8, ClangAst.getKind(ec), "EnumConstantDecl")) {
                                if (ClangAst.getStr(ec, "name")) |ec_name| {
                                    if (ec_name.len > 0) try self.top_level_global_names.put(self.arena, ec_name, {});
                                }
                            }
                        }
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

        try self.indexExternalSymbols();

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
        // Detect `void` functions/methods containing GTest/GMock assertions (or
        // transitively calling such helpers) so they emit `!void` and `try` calls.
        for (0..2) |_| {
            for (decls) |decl| {
                try self.indexErrorReturningFns(decl);
            }
        }
        // Pre-scan referenced external root identifiers (e.g. `model`, `IplImage`,
        // `uchar`, `REG_ESPACE`, `cv`) BEFORE shadowing resolution so function
        // parameters and locals never shadow demand-emitted file-scope declarations.
        if (!self.options.auto_imports) {
            try self.prescanDemandedExternalRoots(decls);
        }
        // Resolve per-function local/param shadowing cleanly against file-scope
        // globals, external imports, all enclosing namespace/struct declarations
        // (including out-of-line methods on records), active `@This()` aliases,
        // and outer lexical variables within the same function.
        try self.resolveShadowingInDeclList(decls);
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
            const is_c_linkage = std.mem.eql(u8, kind, "LinkageSpecDecl") and
                std.mem.eql(u8, ClangAst.getStr(node, "language") orelse "C", "C");
            if (is_c_linkage) self.in_extern_c += 1;
            defer if (is_c_linkage) {
                self.in_extern_c -= 1;
            };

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
            if (ClangAst.getStr(node, "previousDecl")) |prev_id| {
                // Only mark `prev_id` as superseded by a later non-member definition:
                // - Never let a trailing `extern const T x;` redeclaration drop an
                //   earlier initialized definition (`inner.len == 0` with `extern`).
                // - Never corrupt class static member ownership/namespace paths.
                const is_extern_fwd = std.mem.eql(u8, ClangAst.getStr(node, "storageClass") orelse "", "extern") and
                    ClangAst.getInner(node).len == 0;
                const is_class_static = self.decl_owner_record_path.contains(prev_id) or
                    self.record_stack.items.len > 0;
                if (!is_extern_fwd and !is_class_static) {
                    try self.out_of_line_var_defs.put(self.arena, prev_id, node);
                    try self.user_decl_ids.put(self.arena, prev_id, {});
                    try self.recordDeclNs(prev_id);
                }
            }
            if (self.record_stack.items.len > 0) {
                if (node_id.len > 0) {
                    const rpath = try self.arena.dupe([]const u8, self.record_stack.items);
                    try self.decl_owner_record_path.put(self.arena, node_id, rpath);
                    try self.recordDeclNs(node_id);
                }
            } else if (node_id.len > 0) {
                try self.recordDeclNs(node_id);
            }
            // Pair an anonymous functor/struct global (`static constexpr struct { ... } hb_max{};`
            // or `static constexpr struct { int x; } pair_arr[2] = { ... };`) with its preceding
            // unnamed `CXXRecordDecl` so both emit a clean named Zig struct!
            if (self.last_anon_record_node) |anon_node| {
                if (ClangAst.getStr(node, "name")) |vname| {
                    const qt = ClangAst.getQualType(node);
                    const elem_qt = stripFixedArrayDims(qt);
                    const clean_qt = stripTypeQualifiers(elem_qt);
                    if (isAnonymousRecordQualType(clean_qt)) {
                        const anon_id = ClangAst.getId(anon_node);
                        if (!self.decl_zig_names.contains(anon_id)) {
                            const has_call_op = self.anon_record_has_call_op.contains(anon_id);
                            const raw_synth = try makeAnonRecordTypeName(self.arena, vname, has_call_op);
                            const synth_name = try nextDisambiguatedName(self.arena, scope_counts, raw_synth);
                            if (anon_id.len > 0) {
                                try self.decl_zig_names.put(self.arena, anon_id, synth_name);
                                try self.recordDeclNs(anon_id);
                            }
                            try self.anon_record_type_names.put(self.arena, clean_qt, synth_name);
                            try self.user_type_names.put(self.arena, synth_name, {});
                            try self.record_nodes_by_name.put(self.arena, synth_name, anon_node);
                            if (self.anon_record_fields_by_id.get(anon_id)) |afields| {
                                try self.record_field_names.put(self.arena, synth_name, afields);
                                try self.record_field_names.put(self.arena, clean_qt, afields);
                            }
                        }
                        self.last_anon_record_node = null;
                    }
                }
            }
            return;
        }

        if (std.mem.eql(u8, kind, "EnumDecl")) {
            const eid = ClangAst.getId(node);
            const enum_name = ClangAst.getStr(node, "name") orelse "";
            const underlying_zig = try self.inferEnumUnderlyingZigType(node);
            if (eid.len > 0) {
                try self.enum_decl_underlying_by_id.put(self.arena, eid, underlying_zig);
            }
            if (enum_name.len > 0) {
                try self.user_type_names.put(self.arena, enum_name, {});
                try self.enum_underlying_types.put(self.arena, enum_name, underlying_zig);
                const qual_enum = try self.qualifyWithCurrentNs(enum_name);
                if (!std.mem.eql(u8, qual_enum, enum_name)) {
                    try self.enum_underlying_types.put(self.arena, qual_enum, underlying_zig);
                }
                if (eid.len > 0) try self.decl_zig_names.put(self.arena, eid, enum_name);
            }
            // Track evaluated enumerator values in Pass 1 to detect duplicate-value
            // aliases (`kLast = kLuminosity`) so `emitSwitchCaseValue` emits the
            // canonical Zig enum tag (`.k_luminosity`) instead of invalid `.k_last`.
            var seen_enum_vals: std.AutoHashMapUnmanaged(i128, []const u8) = .empty;
            var next_enum_val: ?i128 = 0;
            for (ClangAst.getInner(node)) |child| {
                if (std.mem.eql(u8, ClangAst.getKind(child), "EnumConstantDecl")) {
                    const cid = ClangAst.getId(child);
                    try self.user_decl_ids.put(self.arena, cid, {});
                    if (cid.len > 0) {
                        try self.recordDeclNs(cid);
                        if (self.record_stack.items.len > 0) {
                            const rpath = try self.arena.dupe([]const u8, self.record_stack.items);
                            try self.decl_owner_record_path.put(self.arena, cid, rpath);
                        }
                    }
                    // Record Clang's `(unnamed enum at ...)` / `ns::(unnamed enum at ...)`
                    // qualType -> underlying Zig int type so `auto x = MODE_A;` resolves
                    // cleanly to `i32`/`u32`/`i64`/`u64` rather than a bogus sanitized ident.
                    const ec_qt = stripTypeQualifiers(ClangAst.getQualType(child));
                    if (isAnonymousEnumQualType(ec_qt)) {
                        try self.enum_underlying_types.put(self.arena, ec_qt, underlying_zig);
                    }
                    const cname = ClangAst.getStr(child, "name") orelse continue;
                    const tag = try toZigEnumTag(self.arena, cname);
                    const c_inner = ClangAst.getInner(child);
                    var eval_val: ?i128 = null;
                    if (c_inner.len > 0) {
                        if (extractConstantExprValue(c_inner[0])) |vs| {
                            eval_val = std.fmt.parseInt(i128, vs, 10) catch null;
                        }
                    } else {
                        eval_val = next_enum_val;
                    }
                    if (eval_val) |ev| {
                        if (seen_enum_vals.get(ev)) |first_tag| {
                            if (cid.len > 0) {
                                try self.enum_alias_canonical_tag.put(self.arena, cid, first_tag);
                            }
                        } else {
                            try seen_enum_vals.put(self.arena, ev, tag);
                        }
                        next_enum_val = std.math.add(i128, ev, 1) catch null;
                    } else {
                        next_enum_val = null;
                    }
                    try self.enum_consts.put(self.arena, cid, .{
                        .enum_decl_id = eid,
                        .enum_name = enum_name,
                        .variant_name = tag,
                        .raw_name = cname,
                        .underlying_zig = underlying_zig,
                    });
                }
            }
            return;
        }

        if (std.mem.eql(u8, kind, "TypeAliasDecl") or std.mem.eql(u8, kind, "TypedefDecl")) {
            if (ClangAst.getStr(node, "name")) |tname| {
                try self.user_type_names.put(self.arena, tname, {});
                // Handle C-style `typedef struct { ... } Name;` and `typedef enum { ... } Name;`
                // by assigning the typedef's name to the underlying anonymous record/enum ID
                // and propagating namespace-scoped `extern "C"` linkage and enum underlying types.
                if (findTypedefTargetDeclId(node)) |target_id| {
                    if (self.in_extern_c > 0) {
                        try self.extern_c_record_ids.put(self.arena, target_id, {});
                        if (tname.len > 0) {
                            const qual_tname = try self.qualifyWithCurrentNs(tname);
                            try self.extern_c_record_names.put(self.arena, qual_tname, {});
                        }
                    }
                    if (self.enum_decl_underlying_by_id.get(target_id)) |eu| {
                        try self.enum_underlying_types.put(self.arena, tname, eu);
                        const qual_enum = try self.qualifyWithCurrentNs(tname);
                        if (!std.mem.eql(u8, qual_enum, tname)) {
                            try self.enum_underlying_types.put(self.arena, qual_enum, eu);
                        }
                    }
                    if (self.anon_record_fields_by_id.get(target_id)) |afields| {
                        if (self.ns_stack.items.len == 0 or !self.record_field_names.contains(tname)) {
                            try self.record_field_names.put(self.arena, tname, afields);
                        }
                        if (self.ns_stack.items.len > 0) {
                            const qual = try self.qualifyWithCurrentNs(tname);
                            try self.record_field_names.put(self.arena, qual, afields);
                        }
                    }
                    if (self.decl_nodes_by_id.get(target_id)) |target_node| {
                        if (std.mem.eql(u8, ClangAst.getKind(target_node), "CXXRecordDecl")) {
                            if (self.ns_stack.items.len == 0 or !self.record_nodes_by_name.contains(tname)) {
                                try self.record_nodes_by_name.put(self.arena, tname, target_node);
                            }
                            if (self.ns_stack.items.len > 0) {
                                const qual = try self.qualifyWithCurrentNs(tname);
                                try self.record_nodes_by_name.put(self.arena, qual, target_node);
                            }
                        }
                    }
                    if (!self.decl_zig_names.contains(target_id)) {
                        try self.decl_zig_names.put(self.arena, target_id, tname);
                        try self.anonymous_typedef_targets.put(self.arena, ClangAst.getId(node), {});
                    }
                    self.last_anon_record_node = null;
                }
            }
            return;
        }

        if (std.mem.eql(u8, kind, "CXXRecordDecl") or
            std.mem.eql(u8, kind, "ClassTemplateSpecializationDecl"))
        {
            const rec_id = ClangAst.getId(node);
            const raw_rec_name = ClangAst.getStr(node, "name");
            // Tag `extern "C"` structs/unions BEFORE early-returning on forward
            // declarations or anonymous `typedef struct { ... } Foo;` records so
            // C ABI `extern struct`/`extern union` layout always propagates.
            // Scope `extern_c_record_names` by enclosing namespace so a global
            // `extern "C" { struct Header { ... }; }` never collides with
            // `namespace internal { struct Header { std::string s; }; }`.
            const prev_is_extern_c = if (ClangAst.getStr(node, "previousDecl")) |pid|
                self.extern_c_record_ids.contains(pid)
            else
                false;
            if (std.mem.eql(u8, kind, "CXXRecordDecl") and (self.in_extern_c > 0 or prev_is_extern_c)) {
                if (rec_id.len > 0) try self.extern_c_record_ids.put(self.arena, rec_id, {});
                if (raw_rec_name) |rn| {
                    if (rn.len > 0) {
                        const qual_rn = try self.qualifyWithCurrentNs(rn);
                        try self.extern_c_record_names.put(self.arena, qual_rn, {});
                    }
                }
            }

            // Skip pure forward declarations (`class Foo;`) so they do not mask
            // cross-module `--auto-imports` from their defining headers.
            if (std.mem.eql(u8, kind, "CXXRecordDecl") and
                !ClangAst.getBool(node, "completeDefinition") and
                ClangAst.getInner(node).len == 0)
            {
                return;
            }
            const rec_name = if (std.mem.eql(u8, kind, "ClassTemplateSpecializationDecl"))
                try self.mangleSpecializationName(node)
            else
                raw_rec_name orelse {
                    // Anonymous C `typedef struct { ... } Name;` or C++ anonymous
                    // functor global `static constexpr struct { ... operator()(...) } hb_max{};`:
                    // capture field names AND index member methods (like `operator()` -> `call`)
                    // so the following `TypedefDecl` or `VarDecl` adopts a clean Zig struct name.
                    if (rec_id.len > 0) {
                        var anon_fields: std.ArrayList([]const u8) = .empty;
                        var anon_member_counts: std.StringHashMapUnmanaged(usize) = .empty;
                        for (ClangAst.getInner(node)) |child| {
                            const ck = ClangAst.getKind(child);
                            if (std.mem.eql(u8, ck, "FieldDecl")) {
                                if (ClangAst.getStr(child, "name")) |fnm| {
                                    try anon_fields.append(self.arena, fnm);
                                }
                                const fid = ClangAst.getId(child);
                                if (fid.len > 0) try self.user_decl_ids.put(self.arena, fid, {});
                            } else if (!ClangAst.getBool(child, "isImplicit")) {
                                if (std.mem.eql(u8, ClangAst.getStr(child, "name") orelse "", "operator()")) {
                                    try self.anon_record_has_call_op.put(self.arena, rec_id, {});
                                }
                                try self.indexDecl(child, &anon_member_counts, null);
                            }
                        }
                        if (anon_fields.items.len > 0) {
                            try self.anon_record_fields_by_id.put(self.arena, rec_id, try anon_fields.toOwnedSlice(self.arena));
                        }
                        if (ClangAst.getBool(node, "completeDefinition")) {
                            self.last_anon_record_node = node;
                        }
                    }
                    return;
                };

            try self.record_stack.append(self.arena, rec_name);
            defer _ = self.record_stack.pop();

            if (rec_id.len > 0) {
                try self.decl_zig_names.put(self.arena, rec_id, rec_name);
                try self.recordDeclNs(rec_id);
            }
            try self.user_type_names.put(self.arena, rec_name, {});
            if (ClangAst.getBool(node, "completeDefinition")) {
                if ((self.ns_stack.items.len == 0 and self.record_stack.items.len == 1) or !self.record_nodes_by_name.contains(rec_name)) {
                    try self.record_nodes_by_name.put(self.arena, rec_name, node);
                }
                if (self.record_stack.items.len > 1) {
                    const full_rec = try std.mem.join(self.arena, "::", self.record_stack.items);
                    try self.record_nodes_by_name.put(self.arena, full_rec, node);
                    if (self.ns_stack.items.len > 0) {
                        const qfull = try self.qualifyWithCurrentNs(full_rec);
                        try self.record_nodes_by_name.put(self.arena, qfull, node);
                    }
                }
                if (self.ns_stack.items.len > 0) {
                    const qual_rn = try self.qualifyWithCurrentNs(rec_name);
                    try self.record_nodes_by_name.put(self.arena, qual_rn, node);
                }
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
                    const fqt = ClangAst.getQualType(child);
                    const fdqt = ClangAst.getDesugaredQualType(child);
                    if (!isPointerType(fqt) and !isReferenceType(fqt) and
                        (isStlVectorType(fqt) or isStlVectorType(fdqt) or isAnyStlStringType(fqt) or isAnyStlStringType(fdqt) or isStlMapType(fqt) or isStlMapType(fdqt)))
                    {
                        try self.records_with_owned_fields.put(self.arena, rec_name, {});
                        if (self.ns_stack.items.len > 0) {
                            const qual_rn = try self.qualifyWithCurrentNs(rec_name);
                            try self.records_with_owned_fields.put(self.arena, qual_rn, {});
                        }
                    }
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
                // Global records own the unqualified name; namespaced records
                // always register under their qualified name and only populate the
                // bare fallback if no global record already claimed it.
                if ((self.ns_stack.items.len == 0 and self.record_stack.items.len == 1) or !self.record_field_names.contains(rec_name)) {
                    try self.record_field_names.put(self.arena, rec_name, fn_slice);
                }
                if (self.record_stack.items.len > 1) {
                    const full_nested = try std.mem.join(self.arena, "::", self.record_stack.items);
                    try self.record_field_names.put(self.arena, full_nested, fn_slice);
                    if (self.ns_stack.items.len > 0) {
                        const qfull = try self.qualifyWithCurrentNs(full_nested);
                        try self.record_field_names.put(self.arena, qfull, fn_slice);
                    }
                }
                if (owner_record_name) |orn| {
                    const nested = try self.arena.print("{s}::{s}", .{ orn, rec_name });
                    try self.record_field_names.put(self.arena, nested, fn_slice);
                    if (self.ns_stack.items.len > 0) {
                        const qnested = try self.qualifyWithCurrentNs(nested);
                        try self.record_field_names.put(self.arena, qnested, fn_slice);
                    }
                }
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
            var pattern_fn: ?std.json.Value = null;
            for (ClangAst.getInner(node)) |child| {
                const ck = ClangAst.getKind(child);
                const is_fn = std.mem.eql(u8, ck, "FunctionDecl");
                const is_method = std.mem.eql(u8, ck, "CXXMethodDecl") or std.mem.eql(u8, ck, "CXXConversionDecl");
                if (is_fn or is_method) {
                    // Only specializations carry TemplateArgument children.
                    if (hasTemplateArgs(child)) {
                        spec_count += 1;
                        const raw_spec_name = try self.mangleSpecializationName(child);
                        const spec_name = try nextDisambiguatedName(self.arena, scope_counts, raw_spec_name);
                        const cid = ClangAst.getId(child);
                        try self.user_decl_ids.put(self.arena, cid, {});
                        try self.decl_zig_names.put(self.arena, cid, spec_name);
                        try self.recordDeclNs(cid);
                        if (is_method) {
                            const mqt = ClangAst.getQualType(child);
                            if (std.mem.endsWith(u8, std.mem.trimEnd(u8, mqt, " "), "const")) {
                                try self.method_is_const.put(self.arena, cid, {});
                            }
                            if ((try mapCppOperatorNameEx(self.arena, base_name, true, countParmVarDecls(child))) != null) {
                                try self.member_op_ids.put(self.arena, cid, {});
                            }
                        }
                        try self.indexParams(child);
                    } else {
                        pattern_fn = child;
                    }
                }
            }
            if (spec_count == 0) {
                const tid = ClangAst.getId(node);
                const is_member_tpl = owner_record_name != null;
                const p_count = if (pattern_fn) |pfn| countParmVarDecls(pfn) else 0;
                const mapped_base = (try mapCppOperatorNameEx(self.arena, base_name, is_member_tpl, p_count)) orelse base_name;
                const zig_name = try nextDisambiguatedName(self.arena, scope_counts, mapped_base);
                try self.decl_zig_names.put(self.arena, tid, zig_name);
                try self.recordDeclNs(tid);
                if (pattern_fn) |pfn| {
                    const pid = ClangAst.getId(pfn);
                    if (pid.len > 0) {
                        try self.decl_zig_names.put(self.arena, pid, zig_name);
                        try self.recordDeclNs(pid);
                    }
                    try self.indexParams(pfn);
                }
            }
            return;
        }

        if (std.mem.eql(u8, kind, "ClassTemplateDecl")) {
            const tpl_name = ClangAst.getStr(node, "name") orelse "";
            const spec_key = if (self.ns_stack.items.len > 0)
                try self.qualifyWithCurrentNs(tpl_name)
            else
                tpl_name;
            var has_complete_body = false;
            for (ClangAst.getInner(node)) |child| {
                const ck = ClangAst.getKind(child);
                if (std.mem.eql(u8, ck, "CXXRecordDecl") and ClangAst.getBool(child, "completeDefinition")) {
                    has_complete_body = true;
                } else if (std.mem.eql(u8, ck, "ClassTemplateSpecializationDecl") and ClangAst.getBool(child, "completeDefinition")) {
                    if (spec_key.len > 0) {
                        const gop = try self.class_template_specs.getOrPut(self.arena, spec_key);
                        if (!gop.found_existing) gop.value_ptr.* = .empty;
                        try gop.value_ptr.append(self.arena, child);
                    }
                }
            }
            if (tpl_name.len > 0 and has_complete_body) {
                var tparams: std.ArrayList(TemplateParamInfo) = .empty;
                for (ClangAst.getInner(node)) |child| {
                    const ck = ClangAst.getKind(child);
                    if (std.mem.eql(u8, ck, "TemplateTypeParmDecl")) {
                        const pname = ClangAst.getStr(child, "name") orelse "T";
                        var def_arg: ?[]const u8 = null;
                        if (ClangAst.getObj(child)) |obj| {
                            if (obj.get("defaultArg")) |da| {
                                const da_qt = ClangAst.getQualType(da);
                                if (da_qt.len > 0) def_arg = da_qt;
                            }
                        }
                        try tparams.append(self.arena, .{
                            .name = pname,
                            .is_type = true,
                            .default_arg = def_arg,
                        });
                    } else if (std.mem.eql(u8, ck, "NonTypeTemplateParmDecl")) {
                        const pname = ClangAst.getStr(child, "name") orelse "N";
                        const pqt = ClangAst.getQualType(child);
                        const zig_vty = if (pqt.len > 0) try self.translateType(pqt, false) else "usize";
                        const def_arg = try extractNonTypeDefaultLiteral(self.arena, child);
                        try tparams.append(self.arena, .{
                            .name = pname,
                            .is_type = false,
                            .value_zig_type = zig_vty,
                            .default_arg = def_arg,
                        });
                    }
                }
                const info: ClassTemplateInfo = .{
                    .name = tpl_name,
                    .params = try tparams.toOwnedSlice(self.arena),
                };
                try self.class_templates.put(self.arena, tpl_name, info);
                try self.class_template_is_def.put(self.arena, tpl_name, true);
                try self.user_type_names.put(self.arena, tpl_name, {});
                if (self.ns_stack.items.len > 0) {
                    try self.class_templates.put(self.arena, spec_key, info);
                    try self.class_template_is_def.put(self.arena, spec_key, true);
                }
            }
            for (ClangAst.getInner(node)) |child| {
                const ck = ClangAst.getKind(child);
                if ((std.mem.eql(u8, ck, "ClassTemplateSpecializationDecl") or
                    std.mem.eql(u8, ck, "CXXRecordDecl")) and
                    ClangAst.getBool(child, "completeDefinition"))
                {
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
                    if (self.record_stack.items.len > 1) {
                        const full_rn = try std.mem.join(self.arena, "::", self.record_stack.items);
                        try self.records_with_dtor.put(self.arena, full_rn, {});
                        if (self.ns_stack.items.len > 0) {
                            const qfull = try self.qualifyWithCurrentNs(full_rn);
                            try self.records_with_dtor.put(self.arena, qfull, {});
                        }
                    }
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
                try self.propagateParamDefaultExprs(prev_id, id);
                return;
            }
            const ctor_id = ClangAst.getId(node);
            const zig_name = try nextDisambiguatedName(self.arena, scope_counts, "init");
            try self.decl_zig_names.put(self.arena, ctor_id, zig_name);
            if (owner_record_name) |rn| {
                try self.records_with_ctor.put(self.arena, rn, {});
                var arity: usize = 0;
                for (ClangAst.getInner(node)) |c| {
                    if (std.mem.eql(u8, ClangAst.getKind(c), "ParmVarDecl")) arity += 1;
                }
                const akey = try self.arena.print("{s}|{d}", .{ rn, arity });
                if (!self.record_ctor_by_arity.contains(akey)) {
                    try self.record_ctor_by_arity.put(self.arena, akey, zig_name);
                    if (ctor_id.len > 0) try self.record_ctor_id_by_arity.put(self.arena, akey, ctor_id);
                }
                if (self.record_stack.items.len > 1) {
                    const full_rn = try std.mem.join(self.arena, "::", self.record_stack.items);
                    try self.records_with_ctor.put(self.arena, full_rn, {});
                    const fkey = try self.arena.print("{s}|{d}", .{ full_rn, arity });
                    if (!self.record_ctor_by_arity.contains(fkey)) {
                        try self.record_ctor_by_arity.put(self.arena, fkey, zig_name);
                        if (ctor_id.len > 0) try self.record_ctor_id_by_arity.put(self.arena, fkey, ctor_id);
                    }
                    if (self.ns_stack.items.len > 0) {
                        const qfull = try self.qualifyWithCurrentNs(full_rn);
                        try self.records_with_ctor.put(self.arena, qfull, {});
                        const qfkey = try self.arena.print("{s}|{d}", .{ qfull, arity });
                        if (!self.record_ctor_by_arity.contains(qfkey)) {
                            try self.record_ctor_by_arity.put(self.arena, qfkey, zig_name);
                            if (ctor_id.len > 0) try self.record_ctor_id_by_arity.put(self.arena, qfkey, ctor_id);
                        }
                    }
                }
                if (self.ns_stack.items.len > 0) {
                    const qn = try self.qualifyWithCurrentNs(rn);
                    try self.records_with_ctor.put(self.arena, qn, {});
                    const qakey = try self.arena.print("{s}|{d}", .{ qn, arity });
                    if (!self.record_ctor_by_arity.contains(qakey)) {
                        try self.record_ctor_by_arity.put(self.arena, qakey, zig_name);
                        if (ctor_id.len > 0) try self.record_ctor_id_by_arity.put(self.arena, qakey, ctor_id);
                    }
                }
            }
            try self.indexParams(node);
            return;
        }

        if (std.mem.eql(u8, kind, "CXXMethodDecl") or std.mem.eql(u8, kind, "CXXConversionDecl")) {
            const qual_type = ClangAst.getQualType(node);
            const is_const = std.mem.endsWith(u8, std.mem.trimEnd(u8, qual_type, " "), "const");
            const is_static = std.mem.eql(u8, ClangAst.getStr(node, "storageClass") orelse "", "static");
            const id = ClangAst.getId(node);
            if (is_const) try self.method_is_const.put(self.arena, id, {});

            const raw_name = ClangAst.getStr(node, "name") orelse "";
            const param_count = countParmVarDecls(node);
            const is_op = (try mapCppOperatorNameEx(self.arena, raw_name, true, param_count)) != null;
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
                try self.propagateParamDefaultExprs(prev_id, id);
                if (self.decl_zig_names.get(prev_id)) |zn| {
                    try self.decl_zig_names.put(self.arena, id, zn);
                } else if (raw_name.len > 0) {
                    const mapped_base = (try mapCppOperatorNameEx(self.arena, raw_name, true, param_count)) orelse raw_name;
                    const zig_name = try nextDisambiguatedName(self.arena, scope_counts, mapped_base);
                    try self.decl_zig_names.put(self.arena, id, zig_name);
                    try self.decl_zig_names.put(self.arena, prev_id, zig_name);
                }
                if (self.decl_owner_record_path.get(prev_id)) |rpath| {
                    try self.decl_owner_record_path.put(self.arena, id, rpath);
                }
                if (self.decl_ns_paths.get(prev_id)) |ns| {
                    try self.decl_ns_paths.put(self.arena, id, ns);
                } else {
                    try self.recordDeclNs(id);
                    try self.recordDeclNs(prev_id);
                }
                return;
            }
            if (raw_name.len == 0) return;
            const mapped_base = (try mapCppOperatorNameEx(self.arena, raw_name, true, param_count)) orelse raw_name;
            const zig_name = try nextDisambiguatedName(self.arena, scope_counts, mapped_base);
            try self.decl_zig_names.put(self.arena, id, zig_name);
            if (is_static and self.record_stack.items.len > 0 and id.len > 0) {
                const rpath = try self.arena.dupe([]const u8, self.record_stack.items);
                try self.decl_owner_record_path.put(self.arena, id, rpath);
                try self.recordDeclNs(id);
            }
            try self.indexParams(node);
            return;
        }

        if (std.mem.eql(u8, kind, "FunctionDecl")) {
            const id = ClangAst.getId(node);
            const storage = ClangAst.getStr(node, "storageClass") orelse "";
            const is_static = std.mem.eql(u8, storage, "static");
            if (self.in_extern_c > 0 and !is_static and id.len > 0) {
                try self.extern_c_func_ids.put(self.arena, id, {});
            }
            if (ClangAst.getStr(node, "previousDecl")) |prev_id| {
                try self.out_of_line_defs.put(self.arena, prev_id, node);
                try self.user_decl_ids.put(self.arena, prev_id, {});
                if (!is_static and (self.in_extern_c > 0 or self.extern_c_func_ids.contains(prev_id))) {
                    if (id.len > 0) try self.extern_c_func_ids.put(self.arena, id, {});
                    try self.extern_c_func_ids.put(self.arena, prev_id, {});
                }
                if (self.decl_nodes_by_id.get(prev_id)) |prev_node| {
                    try self.forward_fn_decls.put(self.arena, id, prev_node);
                }
                if (self.decl_zig_names.get(prev_id)) |zn| {
                    try self.decl_zig_names.put(self.arena, id, zn);
                } else if (ClangAst.getStr(node, "name")) |raw_name| {
                    // Forward declaration lived in a skipped header: still assign
                    // a disambiguated Zig name so overloaded `.cpp` definitions
                    // (`getContinuousSize2D`, etc.) never collide, and bind it
                    // onto `prev_id` so call sites referencing the header decl
                    // resolve to the exact emitted Zig function & namespace!
                    const mapped_base = (try mapCppOperatorNameEx(self.arena, raw_name, false, countParmVarDecls(node))) orelse raw_name;
                    const zig_name = try nextDisambiguatedName(self.arena, scope_counts, mapped_base);
                    try self.decl_zig_names.put(self.arena, id, zig_name);
                    try self.decl_zig_names.put(self.arena, prev_id, zig_name);
                }
                if (self.decl_ns_paths.get(prev_id)) |ns| {
                    try self.decl_ns_paths.put(self.arena, id, ns);
                } else {
                    try self.recordDeclNs(id);
                    try self.recordDeclNs(prev_id);
                }
                try self.indexParams(node);
                if (self.param_is_ref.get(id)) |flags| try self.param_is_ref.put(self.arena, prev_id, flags);
                if (self.fn_param_ids.get(id)) |pids| try self.fn_param_ids.put(self.arena, prev_id, pids);
                if (self.fn_param_is_ptr.get(id)) |pptr| try self.fn_param_is_ptr.put(self.arena, prev_id, pptr);
                if (self.variadic_fn_fixed_params.get(id)) |fc| try self.variadic_fn_fixed_params.put(self.arena, prev_id, fc);
                try self.propagateParamDefaultExprs(prev_id, id);
                return;
            }
            const raw_name = ClangAst.getStr(node, "name") orelse return;
            // Index `INSTANTIATE_TEST_SUITE_P(Prefix, Fixture, Values(...))` markers
            // before Pass 2 emits `TEST_P` records (even if declared later in the file).
            if (std.mem.startsWith(u8, raw_name, "__zest_gtest_inst_")) {
                try self.indexParamTestInstantiation(raw_name, node);
            }
            const mapped_base = (try mapCppOperatorNameEx(self.arena, raw_name, false, countParmVarDecls(node))) orelse raw_name;
            const zig_name = try nextDisambiguatedName(self.arena, scope_counts, mapped_base);
            try self.decl_zig_names.put(self.arena, id, zig_name);
            try self.recordDeclNs(id);
            try self.indexParams(node);
            return;
        }
    }

    /// Indexes both pure-virtual VTable interface bases and concrete embedded
    /// base-class subobjects for every `CXXRecordDecl` in the translation unit.
    ///
    /// Tracks `ns_stack` so `concrete_bases_by_name` is populated under both
    /// bare and namespace-qualified names, and assigns collision-free embedded
    /// field names (`base` for a single concrete base when no own `FieldDecl`
    /// is named `base`, otherwise `base_<SanitizedBase>`).
    fn indexDerivedInterfaces(self: *CppTranslator, node: std.json.Value) !void {
        const kind = ClangAst.getKind(node);
        if (ClangAst.getBool(node, "isImplicit")) return;
        if (std.mem.eql(u8, kind, "NamespaceDecl")) {
            const ns_name = ClangAst.getStr(node, "name") orelse "";
            if (std.mem.eql(u8, ns_name, "std")) return;
            if (ns_name.len > 0) {
                try self.ns_stack.append(self.arena, ns_name);
            }
            defer if (ns_name.len > 0) {
                _ = self.ns_stack.pop();
            };
            for (ClangAst.getInner(node)) |c| {
                try self.indexDerivedInterfaces(c);
            }
            return;
        }

        if (std.mem.eql(u8, kind, "CXXRecordDecl")) {
            const rec_id = ClangAst.getId(node);
            const rec_name = ClangAst.getStr(node, "name") orelse "";
            const is_gtest_synth = std.mem.startsWith(u8, rec_name, "__zest_gtest_fixture_") or
                std.mem.startsWith(u8, rec_name, "__zest_gtest_param_");
            const bases = ClangAst.getBases(node);
            if (bases.len > 0) {
                var vt_bases: std.ArrayList([]const u8) = .empty;
                var other_bases: std.ArrayList([]const u8) = .empty;
                for (bases) |b| {
                    const bty = ClangAst.getQualType(b);
                    const clean_base = stripTypeQualifiers(bty);
                    if (self.vtable_interfaces.contains(clean_base)) {
                        try vt_bases.append(self.arena, clean_base);
                    } else if (clean_base.len > 0 and !isGtestBaseType(clean_base)) {
                        try other_bases.append(self.arena, clean_base);
                    }
                }
                if (vt_bases.items.len > 0) {
                    try self.derived_from_interfaces.put(self.arena, rec_id, try vt_bases.toOwnedSlice(self.arena));
                }
                if (other_bases.items.len > 0) {
                    const other_slice = try other_bases.toOwnedSlice(self.arena);
                    try self.non_vtable_bases.put(self.arena, rec_id, other_slice);

                    if (!is_gtest_synth) {
                        var own_fields: std.StringHashMapUnmanaged(void) = .empty;
                        for (ClangAst.getInner(node)) |ch| {
                            if (std.mem.eql(u8, ClangAst.getKind(ch), "FieldDecl")) {
                                if (ClangAst.getStr(ch, "name")) |fnm| {
                                    try own_fields.put(self.arena, fnm, {});
                                }
                            }
                        }

                        var cb_list: std.ArrayList(ConcreteBaseInfo) = .empty;
                        var used_base_fields: std.StringHashMapUnmanaged(void) = .empty;
                        for (other_slice) |cb_clean| {
                            const bare = bareNameAfterColons(cb_clean);
                            const base_zig_ty = try self.translateType(cb_clean, false);
                            var candidate: []const u8 = if (other_slice.len == 1 and !own_fields.contains("base"))
                                "base"
                            else
                                try self.makeConcreteBaseFieldName(bare);
                            if (own_fields.contains(candidate) or used_base_fields.contains(candidate)) {
                                var suffix: usize = 1;
                                while (true) : (suffix += 1) {
                                    const alt = try self.arena.print("{s}_{d}", .{ candidate, suffix });
                                    if (!own_fields.contains(alt) and !used_base_fields.contains(alt)) {
                                        candidate = alt;
                                        break;
                                    }
                                }
                            }
                            try used_base_fields.put(self.arena, candidate, {});
                            try cb_list.append(self.arena, .{
                                .base_clean_name = cb_clean,
                                .base_bare_name = bare,
                                .base_zig_ty = base_zig_ty,
                                .field_name = candidate,
                            });
                        }
                        const cb_slice = try cb_list.toOwnedSlice(self.arena);
                        if (rec_id.len > 0) {
                            try self.concrete_bases_by_id.put(self.arena, rec_id, cb_slice);
                        }
                        if (rec_name.len > 0) {
                            if (self.ns_stack.items.len == 0 or !self.concrete_bases_by_name.contains(rec_name)) {
                                try self.concrete_bases_by_name.put(self.arena, rec_name, cb_slice);
                            }
                            if (self.ns_stack.items.len > 0) {
                                const qual_rn = try self.qualifyWithCurrentNs(rec_name);
                                try self.concrete_bases_by_name.put(self.arena, qual_rn, cb_slice);
                            }
                        }
                    }
                }
            }
        }
        for (ClangAst.getInner(node)) |c| {
            try self.indexDerivedInterfaces(c);
        }
    }

    /// Formats a sanitized Zig embedded field name `base_<Name>` for a concrete
    /// base class (used when a class has multiple concrete bases or already
    /// declares its own field named `base`).
    fn makeConcreteBaseFieldName(self: *CppTranslator, base_bare: []const u8) ![]const u8 {
        var buf: std.ArrayList(u8) = .empty;
        try buf.appendSlice(self.arena, "base_");
        for (base_bare) |ch| {
            if (std.ascii.isAlphanumeric(ch) or ch == '_') {
                try buf.append(self.arena, ch);
            } else {
                try buf.append(self.arena, '_');
            }
        }
        return try buf.toOwnedSlice(self.arena);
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

    /// Returns the active `@This()` alias identifier for the innermost struct
    /// currently being analyzed or emitted (`"Self"` for top-level records at
    /// depth 0; `<RecordName>Self` — or `<RecordName>Self_2`, ... — at depth >= 1).
    fn currentSelfAlias(self: *const CppTranslator) []const u8 {
        if (self.record_self_aliases.items.len > 0) {
            return self.record_self_aliases.items[self.record_self_aliases.items.len - 1];
        }
        return "Self";
    }

    /// Returns true if `name` collides with any active enclosing Zig container
    /// declaration (file-scope globals, external imports, enclosing namespaces,
    /// enclosing structs, current struct, or any active `@This()` alias).
    fn shadowsEnclosingDecl(self: *const CppTranslator, name: []const u8) bool {
        if (self.top_level_global_names.contains(name)) return true;
        if (self.external_import_names.contains(name)) return true;
        for (self.enclosing_container_decls.items) |*scope_set| {
            if (scope_set.contains(name)) return true;
        }
        for (self.record_self_aliases.items) |alias| {
            if (std.mem.eql(u8, alias, name)) return true;
        }
        return false;
    }

    /// Returns true if `name` is declared in any container strictly OUTSIDE the
    /// innermost container on `enclosing_container_decls` (used when referencing a
    /// current-struct static member whose bare name would be ambiguous in Zig due
    /// to an enclosing struct, namespace, or file-scope declaration).
    fn shadowsOuterContainerDecl(self: *const CppTranslator, name: []const u8) bool {
        if (self.enclosing_container_decls.items.len > 1) {
            if (self.top_level_global_names.contains(name)) return true;
            if (self.external_import_names.contains(name)) return true;
            for (self.enclosing_container_decls.items[0 .. self.enclosing_container_decls.items.len - 1]) |*scope_set| {
                if (scope_set.contains(name)) return true;
            }
        }
        return false;
    }

    /// Returns true if `name` collides with any active enclosing function/method/
    /// test/lambda local or parameter during Pass 2 emission.
    fn shadowsEnclosingFnLocal(self: *const CppTranslator, name: []const u8) bool {
        for (self.enclosing_fn_locals.items) |*scope_set| {
            if (scope_set.contains(name)) return true;
        }
        return false;
    }

    /// Collects the emitted struct field names (`FieldDecl`, embedded concrete
    /// base subobject fields, and `__zest_param_`) for `node`. Kept separate from
    /// `enclosing_container_decls` because Zig fields do not shadow parameters or
    /// locals, but a struct's own `@This()` alias (`const InnerSelf = @This();`)
    /// MUST NOT collide with any field on the same struct.
    fn collectRecordFieldNames(
        self: *CppTranslator,
        node: std.json.Value,
        out: *std.StringHashMapUnmanaged(void),
    ) !void {
        const rec_id = ClangAst.getId(node);
        for (ClangAst.getBases(node)) |base| {
            const clean_bqt = stripTypeQualifiers(ClangAst.getQualType(base));
            if (extractTemplateArg1(clean_bqt, &.{
                "testing::TestWithParam<",
                "::testing::TestWithParam<",
                "TestWithParam<",
            }) != null) {
                try out.put(self.arena, "__zest_param_", {});
                break;
            }
        }
        if (self.concrete_bases_by_id.get(rec_id)) |cbases| {
            for (cbases) |cb| {
                if (cb.field_name.len > 0) try out.put(self.arena, cb.field_name, {});
            }
        }
        for (ClangAst.getInner(node)) |child| {
            if (std.mem.eql(u8, ClangAst.getKind(child), "FieldDecl")) {
                if (ClangAst.getStr(child, "name")) |fname| {
                    if (fname.len > 0) try out.put(self.arena, fname, {});
                }
            }
        }
    }

    /// Chooses a collision-free `@This()` alias for a `CXXRecordDecl`:
    /// - Top-level records (`record_self_aliases.items.len == 0`) always use `"Self"`
    ///   for 100% backwards compatibility.
    /// - Nested records (depth >= 1) use `<SanitizedRecordName>Self` (falling back
    ///   to `<Name>Self_2`, `<Name>Self_3`, ...) so nested structs never collide
    ///   with an enclosing struct's `Self` or another ancestor's alias (e.g.
    ///   `Root::Node::Wrap::Node`), nor with any member declaration or struct field.
    fn chooseRecordSelfAlias(
        self: *CppTranslator,
        record_name: []const u8,
        own_decls: *const std.StringHashMapUnmanaged(void),
        own_fields: *const std.StringHashMapUnmanaged(void),
    ) ![]const u8 {
        if (self.record_self_aliases.items.len == 0) {
            return "Self";
        }
        var prefix_buf: std.ArrayList(u8) = .empty;
        for (record_name) |ch| {
            if (std.ascii.isAlphanumeric(ch) or ch == '_') {
                try prefix_buf.append(self.arena, ch);
            } else {
                try prefix_buf.append(self.arena, '_');
            }
        }
        const prefix: []const u8 = if (prefix_buf.items.len > 0) prefix_buf.items else "Nested";
        const first = try self.arena.print("{s}Self", .{prefix});
        if (!self.shadowsEnclosingDecl(first) and !own_decls.contains(first) and !own_fields.contains(first)) {
            return first;
        }
        var n: usize = 2;
        while (true) : (n += 1) {
            const cand = try self.arena.print("{s}Self_{d}", .{ prefix, n });
            if (!self.shadowsEnclosingDecl(cand) and !own_decls.contains(cand) and !own_fields.contains(cand)) {
                return cand;
            }
        }
    }

    /// Collects all Zig container-level declaration names emitted directly by a
    /// declaration list (file scope or merged namespace body). Mirrors `emitDeclList`
    /// so reopened namespaces, anonymous namespaces, `extern "C"` blocks, anonymous
    /// enum constants, and overload-disambiguated functions are all captured.
    fn collectContainerDeclListNames(
        self: *CppTranslator,
        decls: []const std.json.Value,
        out: *std.StringHashMapUnmanaged(void),
    ) anyerror!void {
        for (decls) |decl| {
            if (ClangAst.getBool(decl, "isImplicit")) continue;
            const dk = ClangAst.getKind(decl);
            const id = ClangAst.getId(decl);
            if (std.mem.eql(u8, dk, "NamespaceDecl")) {
                const raw_ns = ClangAst.getStr(decl, "name");
                if (raw_ns == null or raw_ns.?.len == 0) {
                    try self.collectContainerDeclListNames(ClangAst.getInner(decl), out);
                } else if (!std.mem.eql(u8, raw_ns.?, "std")) {
                    try out.put(self.arena, raw_ns.?, {});
                }
            } else if (std.mem.eql(u8, dk, "LinkageSpecDecl")) {
                try self.collectContainerDeclListNames(ClangAst.getInner(decl), out);
            } else if (std.mem.eql(u8, dk, "CXXRecordDecl")) {
                if (!ClangAst.getBool(decl, "completeDefinition") and ClangAst.getInner(decl).len == 0) continue;
                const rname = self.decl_zig_names.get(id) orelse ClangAst.getStr(decl, "name") orelse "";
                if (rname.len == 0 or
                    std.mem.startsWith(u8, rname, "__zest_gtest_fixture_") or
                    std.mem.startsWith(u8, rname, "__zest_gtest_param_")) continue;
                try out.put(self.arena, rname, {});
            } else if (std.mem.eql(u8, dk, "ClassTemplateDecl")) {
                if (ClangAst.getStr(decl, "name")) |tname| {
                    if (tname.len > 0) try out.put(self.arena, tname, {});
                }
                for (ClangAst.getInner(decl)) |child| {
                    if (std.mem.eql(u8, ClangAst.getKind(child), "ClassTemplateSpecializationDecl") and
                        ClangAst.getBool(child, "completeDefinition"))
                    {
                        const sid = ClangAst.getId(child);
                        const sname = self.decl_zig_names.get(sid) orelse try self.mangleSpecializationName(child);
                        if (sname.len > 0) try out.put(self.arena, sname, {});
                    }
                }
            } else if (std.mem.eql(u8, dk, "FunctionDecl")) {
                if (!hasCompoundStmt(decl) and self.out_of_line_defs.contains(id)) continue;
                const fname = self.decl_zig_names.get(id) orelse ClangAst.getStr(decl, "name") orelse "";
                if (fname.len > 0 and !std.mem.startsWith(u8, fname, "__zest_gtest_")) {
                    try out.put(self.arena, fname, {});
                }
            } else if (std.mem.eql(u8, dk, "FunctionTemplateDecl")) {
                var had_specs = false;
                var pattern_name: ?[]const u8 = null;
                for (ClangAst.getInner(decl)) |child| {
                    if (std.mem.eql(u8, ClangAst.getKind(child), "FunctionDecl")) {
                        if (hasTemplateArgs(child)) {
                            had_specs = true;
                            const cid = ClangAst.getId(child);
                            const cname = self.decl_zig_names.get(cid) orelse ClangAst.getStr(child, "name") orelse "";
                            if (cname.len > 0) try out.put(self.arena, cname, {});
                        } else {
                            pattern_name = ClangAst.getStr(child, "name");
                        }
                    }
                }
                if (!had_specs) {
                    if (pattern_name) |pn| {
                        if (pn.len > 0) try out.put(self.arena, pn, {});
                    }
                }
            } else if (std.mem.eql(u8, dk, "EnumDecl")) {
                const ename = self.decl_zig_names.get(id) orelse ClangAst.getStr(decl, "name") orelse "";
                if (ename.len > 0) {
                    try out.put(self.arena, ename, {});
                } else {
                    for (ClangAst.getInner(decl)) |ec| {
                        if (std.mem.eql(u8, ClangAst.getKind(ec), "EnumConstantDecl")) {
                            if (ClangAst.getStr(ec, "name")) |ec_name| {
                                if (ec_name.len > 0) try out.put(self.arena, ec_name, {});
                            }
                        }
                    }
                }
            } else if (std.mem.eql(u8, dk, "TypeAliasDecl") or std.mem.eql(u8, dk, "TypedefDecl")) {
                if (self.anonymous_typedef_targets.contains(id)) continue;
                if (ClangAst.getStr(decl, "name")) |tname| {
                    const clean_qt = stripTypeQualifiers(ClangAst.getQualType(decl));
                    if (tname.len > 0 and !std.mem.eql(u8, clean_qt, tname)) {
                        try out.put(self.arena, tname, {});
                    }
                }
            } else if (std.mem.eql(u8, dk, "VarDecl")) {
                if (ClangAst.getStr(decl, "name")) |vname| {
                    if (vname.len > 0 and !std.mem.startsWith(u8, vname, "__zest_gtest_")) {
                        try out.put(self.arena, vname, {});
                    }
                }
            }
        }
    }

    /// Collects all Zig container-level declaration names emitted directly inside
    /// `emitRecordMembers(node)` (excluding struct fields, which are accessed via
    /// `self.<field>` and do not shadow locals/parameters in Zig, and excluding the
    /// record's own `@This()` alias so `chooseRecordSelfAlias` can check collisions
    /// against own members first).
    fn collectRecordContainerDeclNames(
        self: *CppTranslator,
        node: std.json.Value,
        out: *std.StringHashMapUnmanaged(void),
    ) anyerror!void {
        const inner = ClangAst.getInner(node);
        const rec_id = ClangAst.getId(node);

        var is_gtest_fixture = false;
        var has_test_param = false;
        for (ClangAst.getBases(node)) |base| {
            const clean_bqt = stripTypeQualifiers(ClangAst.getQualType(base));
            if (std.mem.eql(u8, clean_bqt, "testing::Test") or
                std.mem.eql(u8, clean_bqt, "::testing::Test") or
                std.mem.eql(u8, clean_bqt, "Test"))
            {
                is_gtest_fixture = true;
            }
            if (extractTemplateArg1(clean_bqt, &.{
                "testing::TestWithParam<",
                "::testing::TestWithParam<",
                "TestWithParam<",
            }) != null) {
                is_gtest_fixture = true;
                has_test_param = true;
                break;
            }
        }
        if (has_test_param) {
            try out.put(self.arena, "GetParam", {});
        }

        var has_owned_vec_fields = false;
        for (inner) |child| {
            if (ClangAst.getBool(child, "isImplicit")) continue;
            const ck = ClangAst.getKind(child);
            const cid = ClangAst.getId(child);
            if (std.mem.eql(u8, ck, "FieldDecl")) {
                const qt = ClangAst.getQualType(child);
                const dqt = ClangAst.getDesugaredQualType(child);
                if (!isPointerType(qt) and !isReferenceType(qt) and
                    (isStlVectorType(qt) or isStlVectorType(dqt) or isAnyStlStringType(qt) or isAnyStlStringType(dqt) or isStlMapType(qt) or isStlMapType(dqt)))
                {
                    has_owned_vec_fields = true;
                }
            } else if (std.mem.eql(u8, ck, "VarDecl")) {
                if (ClangAst.getStr(child, "name")) |vn| {
                    if (vn.len > 0) try out.put(self.arena, vn, {});
                }
            } else if (std.mem.eql(u8, ck, "CXXConstructorDecl")) {
                if (ClangAst.getBool(child, "explicitlyDeleted")) continue;
                const def = self.out_of_line_defs.get(cid) orelse child;
                if (ClangAst.getBool(def, "explicitlyDeleted")) continue;
                const zn = self.decl_zig_names.get(cid) orelse "init";
                try out.put(self.arena, zn, {});
            } else if (std.mem.eql(u8, ck, "CXXDestructorDecl")) {
                if (ClangAst.getBool(child, "explicitlyDeleted")) continue;
                try out.put(self.arena, "deinit", {});
            } else if (std.mem.eql(u8, ck, "CXXMethodDecl") or std.mem.eql(u8, ck, "CXXConversionDecl")) {
                if (ClangAst.getBool(child, "explicitlyDeleted")) continue;
                const def = self.out_of_line_defs.get(cid) orelse child;
                if (ClangAst.getBool(def, "explicitlyDeleted")) continue;
                const raw_mname = ClangAst.getStr(child, "name") orelse continue;
                const zn = self.decl_zig_names.get(cid) orelse
                    (try mapCppOperatorNameEx(self.arena, raw_mname, true, countParmVarDecls(def))) orelse
                    raw_mname;
                if (zn.len > 0) try out.put(self.arena, zn, {});
            } else if (std.mem.eql(u8, ck, "FunctionTemplateDecl")) {
                if (self.anon_record_has_call_op.contains(rec_id)) {
                    var had_specs = false;
                    var pat_name: ?[]const u8 = null;
                    for (ClangAst.getInner(child)) |mc| {
                        if (std.mem.eql(u8, ClangAst.getKind(mc), "CXXMethodDecl")) {
                            if (hasTemplateArgs(mc)) {
                                had_specs = true;
                                const mcid = ClangAst.getId(mc);
                                const raw_m = ClangAst.getStr(mc, "name") orelse "";
                                const mzn = self.decl_zig_names.get(mcid) orelse
                                    (try mapCppOperatorNameEx(self.arena, raw_m, true, countParmVarDecls(mc))) orelse
                                    raw_m;
                                if (mzn.len > 0) try out.put(self.arena, mzn, {});
                            } else {
                                const raw_m = ClangAst.getStr(mc, "name") orelse "";
                                pat_name = (try mapCppOperatorNameEx(self.arena, raw_m, true, countParmVarDecls(mc))) orelse raw_m;
                            }
                        }
                    }
                    if (!had_specs) {
                        if (pat_name) |pn| {
                            if (pn.len > 0) try out.put(self.arena, pn, {});
                        }
                    }
                }
            } else if (std.mem.eql(u8, ck, "TypeAliasDecl") or std.mem.eql(u8, ck, "TypedefDecl")) {
                if (self.anonymous_typedef_targets.contains(cid)) continue;
                if (ClangAst.getStr(child, "name")) |tn| {
                    const clean_qt = stripTypeQualifiers(ClangAst.getQualType(child));
                    if (tn.len > 0 and !std.mem.eql(u8, clean_qt, tn)) {
                        try out.put(self.arena, tn, {});
                    }
                }
            } else if (std.mem.eql(u8, ck, "EnumDecl")) {
                const en = self.decl_zig_names.get(cid) orelse ClangAst.getStr(child, "name") orelse "";
                if (en.len > 0) {
                    try out.put(self.arena, en, {});
                } else {
                    for (ClangAst.getInner(child)) |ec| {
                        if (std.mem.eql(u8, ClangAst.getKind(ec), "EnumConstantDecl")) {
                            if (ClangAst.getStr(ec, "name")) |ec_name| {
                                if (ec_name.len > 0) try out.put(self.arena, ec_name, {});
                            }
                        }
                    }
                }
            } else if (std.mem.eql(u8, ck, "CXXRecordDecl")) {
                if (!ClangAst.getBool(child, "completeDefinition") and ClangAst.getInner(child).len == 0) continue;
                const rn = self.decl_zig_names.get(cid) orelse ClangAst.getStr(child, "name") orelse "";
                if (rn.len > 0) try out.put(self.arena, rn, {});
            }
        }
        if (is_gtest_fixture and has_owned_vec_fields) {
            try out.put(self.arena, "deinit", {});
        }
        if (self.concrete_bases_by_id.get(rec_id)) |cbases| {
            try self.collectInheritedForwardingDeclNames(node, cbases, out);
        }
        if (self.derived_from_interfaces.get(rec_id)) |base_names| {
            for (base_names) |bname| {
                if (self.vtable_interfaces.get(bname)) |iface| {
                    const as_name = try makeAsInterfaceMethodName(self.arena, iface.name);
                    try out.put(self.arena, as_name, {});
                }
            }
        }
    }

    /// Collects the Zig method names that `emitInheritedForwardingMethods` will
    /// synthesize on `derived_node` from its transitive concrete base classes so
    /// derived method parameters/locals never shadow forwarded base methods.
    fn collectInheritedForwardingDeclNames(
        self: *CppTranslator,
        derived_node: std.json.Value,
        direct_bases: []const ConcreteBaseInfo,
        out: *std.StringHashMapUnmanaged(void),
    ) anyerror!void {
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
        for (direct_bases) |cb| {
            try self.collectForwardingNamesForBase(cb.base_clean_name, cb.base_bare_name, &defined, out, 0);
        }
    }

    fn collectForwardingNamesForBase(
        self: *CppTranslator,
        base_clean: []const u8,
        base_bare: []const u8,
        defined: *std.StringHashMapUnmanaged(void),
        out: *std.StringHashMapUnmanaged(void),
        depth: usize,
    ) anyerror!void {
        if (depth >= 8) return;
        const base_node = self.record_nodes_by_name.get(base_clean) orelse
            self.record_nodes_by_name.get(base_bare) orelse return;
        for (ClangAst.getInner(base_node)) |ch| {
            if (ClangAst.getBool(ch, "isImplicit")) continue;
            if (ClangAst.getBool(ch, "explicitlyDeleted")) continue;
            if (!std.mem.eql(u8, ClangAst.getKind(ch), "CXXMethodDecl")) continue;
            if (!std.mem.eql(u8, ClangAst.getStr(ch, "access") orelse "public", "public")) continue;
            if (std.mem.eql(u8, ClangAst.getStr(ch, "storageClass") orelse "", "static")) continue;
            if (ClangAst.getBool(ch, "pure") or ClangAst.getBool(ch, "variadic")) continue;
            const raw_mname = ClangAst.getStr(ch, "name") orelse continue;
            if (std.mem.eql(u8, raw_mname, "operator=")) continue;
            const decl_id = ClangAst.getId(ch);
            const def = self.out_of_line_defs.get(decl_id) orelse ch;
            if (ClangAst.getBool(def, "explicitlyDeleted")) continue;
            const zig_name = self.decl_zig_names.get(decl_id) orelse
                (try mapCppOperatorNameEx(self.arena, raw_mname, true, countParmVarDecls(def))) orelse
                raw_mname;
            if (defined.contains(zig_name)) continue;
            try defined.put(self.arena, zig_name, {});
            try out.put(self.arena, zig_name, {});
        }
        const base_id = ClangAst.getId(base_node);
        if (self.concrete_bases_by_id.get(base_id)) |grand_bases| {
            for (grand_bases) |gb| {
                try self.collectForwardingNamesForBase(gb.base_clean_name, gb.base_bare_name, defined, out, depth + 1);
            }
        }
    }

    /// Walks a declaration list (file scope or merged namespace), pushing its
    /// emitted container declarations onto `enclosing_container_decls` before
    /// resolving every nested namespace, struct (including out-of-line method
    /// bodies), and function body so no parameter or local ever shadows an
    /// enclosing Zig container declaration or outer lexical variable.
    fn resolveShadowingInDeclList(
        self: *CppTranslator,
        decls: []const std.json.Value,
    ) anyerror!void {
        var scope_decls: std.StringHashMapUnmanaged(void) = .empty;
        try self.collectContainerDeclListNames(decls, &scope_decls);
        try self.enclosing_container_decls.append(self.arena, scope_decls);
        defer _ = self.enclosing_container_decls.pop();

        try self.resolveShadowingInDeclListItems(decls);
    }

    fn resolveShadowingInDeclListItems(
        self: *CppTranslator,
        decls: []const std.json.Value,
    ) anyerror!void {
        var visited_ns: std.StringHashMapUnmanaged(void) = .empty;
        for (decls, 0..) |decl, idx| {
            if (ClangAst.getBool(decl, "isImplicit")) continue;
            const dk = ClangAst.getKind(decl);
            if (std.mem.eql(u8, dk, "NamespaceDecl")) {
                const raw_ns = ClangAst.getStr(decl, "name");
                if (raw_ns == null or raw_ns.?.len == 0) {
                    // Anonymous namespaces emit directly into the enclosing container.
                    try self.resolveShadowingInDeclListItems(ClangAst.getInner(decl));
                    continue;
                }
                const ns_name = raw_ns.?;
                if (std.mem.eql(u8, ns_name, "std")) continue;
                if (visited_ns.contains(ns_name)) continue;
                try visited_ns.put(self.arena, ns_name, {});

                var merged_children: std.ArrayList(std.json.Value) = .empty;
                for (decls[idx..]) |other| {
                    if (ClangAst.getBool(other, "isImplicit")) continue;
                    if (!std.mem.eql(u8, ClangAst.getKind(other), "NamespaceDecl")) continue;
                    const oname = ClangAst.getStr(other, "name") orelse continue;
                    if (!std.mem.eql(u8, oname, ns_name)) continue;
                    try merged_children.appendSlice(self.arena, ClangAst.getInner(other));
                }
                try self.resolveShadowingInDeclList(merged_children.items);
            } else if (std.mem.eql(u8, dk, "LinkageSpecDecl")) {
                try self.resolveShadowingInDeclListItems(ClangAst.getInner(decl));
            } else if (std.mem.eql(u8, dk, "CXXRecordDecl")) {
                try self.resolveShadowingInRecord(decl, false);
            } else if (std.mem.eql(u8, dk, "ClassTemplateDecl")) {
                try self.resolveShadowingInClassTemplate(decl);
            } else if (std.mem.eql(u8, dk, "FunctionDecl")) {
                if (!hasCompoundStmt(decl) and self.out_of_line_defs.contains(ClangAst.getId(decl))) continue;
                try self.resolveShadowingInFn(decl, false, &.{});
            } else if (std.mem.eql(u8, dk, "FunctionTemplateDecl")) {
                try self.resolveShadowingInFnTemplate(decl, false);
            }
            // Out-of-line `CXXMethodDecl`/`CXXConstructorDecl`/`CXXDestructorDecl`
            // are skipped here because Pass 2 emits them inside their owning
            // `CXXRecordDecl`, where `resolveShadowingInRecord` resolves them
            // with full enclosing struct/namespace container context.
        }
    }

    fn resolveShadowingInClassTemplate(self: *CppTranslator, node: std.json.Value) anyerror!void {
        var tparams: std.ArrayList([]const u8) = .empty;
        for (ClangAst.getInner(node)) |child| {
            const ck = ClangAst.getKind(child);
            if (std.mem.eql(u8, ck, "TemplateTypeParmDecl") or std.mem.eql(u8, ck, "NonTypeTemplateParmDecl")) {
                if (ClangAst.getStr(child, "name")) |tp| {
                    if (tp.len > 0) try tparams.append(self.arena, tp);
                }
            }
        }
        for (ClangAst.getInner(node)) |child| {
            const ck = ClangAst.getKind(child);
            if (std.mem.eql(u8, ck, "ClassTemplateSpecializationDecl") and ClangAst.getBool(child, "completeDefinition")) {
                try self.resolveShadowingInRecord(child, true);
            } else if (std.mem.eql(u8, ck, "CXXRecordDecl") and ClangAst.getBool(child, "completeDefinition")) {
                // Inside generic `pub fn Tpl(comptime T: type) type { return struct { ... }; }`,
                // template parameter names are in scope for every method of the returned struct.
                var tp_set: std.StringHashMapUnmanaged(void) = .empty;
                for (tparams.items) |tp| try tp_set.put(self.arena, tp, {});
                try self.enclosing_container_decls.append(self.arena, tp_set);
                defer _ = self.enclosing_container_decls.pop();
                try self.resolveShadowingInRecord(child, false);
            }
        }
    }

    fn resolveShadowingInFnTemplate(self: *CppTranslator, node: std.json.Value, is_member: bool) anyerror!void {
        var tparams: std.ArrayList([]const u8) = .empty;
        var had_specs = false;
        var pattern_fn: ?std.json.Value = null;
        for (ClangAst.getInner(node)) |child| {
            const ck = ClangAst.getKind(child);
            if (std.mem.eql(u8, ck, "TemplateTypeParmDecl") or std.mem.eql(u8, ck, "NonTypeTemplateParmDecl")) {
                if (ClangAst.getStr(child, "name")) |tp| {
                    if (tp.len > 0) try tparams.append(self.arena, tp);
                }
            } else if (std.mem.eql(u8, ck, "FunctionDecl") or std.mem.eql(u8, ck, "CXXMethodDecl")) {
                if (hasTemplateArgs(child)) {
                    had_specs = true;
                    const is_static = std.mem.eql(u8, ClangAst.getStr(child, "storageClass") orelse "", "static");
                    try self.resolveShadowingInFn(child, is_member and !is_static, &.{});
                } else {
                    pattern_fn = child;
                }
            }
        }
        if (!had_specs) {
            if (pattern_fn) |pfn| {
                const is_static = std.mem.eql(u8, ClangAst.getStr(pfn, "storageClass") orelse "", "static");
                try self.resolveShadowingInFn(pfn, is_member and !is_static, tparams.items);
            }
        }
    }

    /// Resolves `@This()` alias selection and parameter/local shadowing for a
    /// `CXXRecordDecl` (and recursively all nested records and out-of-line
    /// member definitions owned by it).
    fn resolveShadowingInRecord(
        self: *CppTranslator,
        node: std.json.Value,
        is_specialization: bool,
    ) anyerror!void {
        const inner = ClangAst.getInner(node);
        if (is_specialization and !ClangAst.getBool(node, "completeDefinition")) return;
        if (!ClangAst.getBool(node, "completeDefinition") and inner.len == 0) return;

        const rec_id = ClangAst.getId(node);
        const rec_name = self.decl_zig_names.get(rec_id) orelse
            (if (is_specialization) try self.mangleSpecializationName(node) else ClangAst.getStr(node, "name") orelse "AnonymousStruct");

        // GTest `TEST_F`/`TEST_P` shim subclasses emit `test "..." { const __body = struct { fn run(self: *Fixture) ... }; };`
        // directly in the enclosing scope (not as a struct of their own).
        if (!is_specialization and
            (std.mem.startsWith(u8, rec_name, "__zest_gtest_fixture_") or
                std.mem.startsWith(u8, rec_name, "__zest_gtest_param_")))
        {
            const body_method_name = if (std.mem.startsWith(u8, rec_name, "__zest_gtest_param_"))
                "__zest_param_body"
            else
                "__zest_fixture_body";
            for (inner) |child| {
                if (std.mem.eql(u8, ClangAst.getKind(child), "CXXMethodDecl") and
                    std.mem.eql(u8, ClangAst.getStr(child, "name") orelse "", body_method_name))
                {
                    const def = self.out_of_line_defs.get(ClangAst.getId(child)) orelse child;
                    try self.resolveShadowingInFn(def, true, &.{ "__body", "run" });
                    break;
                }
            }
            return;
        }

        // Pure VTable interfaces emit only synthesized forwarding thunks (no user bodies).
        if (!is_specialization and self.vtable_interfaces.contains(rec_id)) return;

        var rec_decls: std.StringHashMapUnmanaged(void) = .empty;
        try self.collectRecordContainerDeclNames(node, &rec_decls);
        var own_fields: std.StringHashMapUnmanaged(void) = .empty;
        try self.collectRecordFieldNames(node, &own_fields);
        const self_alias = try self.chooseRecordSelfAlias(rec_name, &rec_decls, &own_fields);
        if (rec_id.len > 0) {
            try self.record_self_alias_by_id.put(self.arena, rec_id, self_alias);
        }
        try rec_decls.put(self.arena, self_alias, {});

        try self.enclosing_container_decls.append(self.arena, rec_decls);
        defer _ = self.enclosing_container_decls.pop();
        try self.record_self_aliases.append(self.arena, self_alias);
        defer _ = self.record_self_aliases.pop();

        for (inner) |child| {
            if (ClangAst.getBool(child, "isImplicit")) continue;
            const ck = ClangAst.getKind(child);
            const cid = ClangAst.getId(child);
            if (std.mem.eql(u8, ck, "CXXConstructorDecl")) {
                if (ClangAst.getBool(child, "explicitlyDeleted")) continue;
                const def = self.out_of_line_defs.get(cid) orelse child;
                if (ClangAst.getBool(def, "explicitlyDeleted")) continue;
                try self.resolveShadowingInFn(def, true, &.{});
            } else if (std.mem.eql(u8, ck, "CXXDestructorDecl")) {
                if (ClangAst.getBool(child, "explicitlyDeleted")) continue;
                const def = self.out_of_line_defs.get(cid) orelse child;
                try self.resolveShadowingInFn(def, true, &.{});
            } else if (std.mem.eql(u8, ck, "CXXMethodDecl") or std.mem.eql(u8, ck, "CXXConversionDecl")) {
                if (ClangAst.getBool(child, "explicitlyDeleted")) continue;
                const def = self.out_of_line_defs.get(cid) orelse child;
                if (ClangAst.getBool(def, "explicitlyDeleted")) continue;
                const is_static = std.mem.eql(u8, ClangAst.getStr(child, "storageClass") orelse "", "static");
                try self.resolveShadowingInFn(def, !is_static, &.{});
            } else if (std.mem.eql(u8, ck, "FunctionTemplateDecl")) {
                if (self.anon_record_has_call_op.contains(rec_id)) {
                    try self.resolveShadowingInFnTemplate(child, true);
                }
            } else if (std.mem.eql(u8, ck, "CXXRecordDecl")) {
                try self.resolveShadowingInRecord(child, false);
            }
        }
    }

    /// Resolves parameter, local variable, range-for capture, structured-binding,
    /// and nested-block shadowing inside a single function/method/ctor/dtor body.
    ///
    /// Tracks active lexical bindings with block-scoped push/pop so sibling
    /// blocks (`{ var i = 0; } { var i = 0; }`) stay clean while inner blocks
    /// shadowing outer locals/params or ANY enclosing container declaration get
    /// deterministic `<name>_val` / `<name>_val_2` renames stored in `decl_zig_names`.
    fn resolveShadowingInFn(
        self: *CppTranslator,
        fn_node: std.json.Value,
        has_self_receiver: bool,
        extra_enclosing: []const []const u8,
    ) anyerror!void {
        const kind = ClangAst.getKind(fn_node);
        const fn_id = ClangAst.getId(fn_node);
        const fn_zig_name = self.decl_zig_names.get(fn_id) orelse
            (if (std.mem.eql(u8, kind, "CXXConstructorDecl"))
                "init"
            else if (std.mem.eql(u8, kind, "CXXDestructorDecl"))
                "deinit"
            else
                (ClangAst.getStr(fn_node, "name") orelse ""));

        var all_fn_names: std.StringHashMapUnmanaged(void) = .empty;
        try self.collectFnLocalNames(fn_node, &all_fn_names);

        var active_lexical: std.ArrayList([]const u8) = .empty;
        if (has_self_receiver) {
            try active_lexical.append(self.arena, "self");
        }
        for (extra_enclosing) |en| {
            try active_lexical.append(self.arena, en);
        }

        // First bind function parameters (including unnamed params synthesized as
        // `arg{idx}`) into the outermost lexical scope so synthetic `arg0`/`arg1`
        // names never shadow enclosing decls or collide with later named params/locals.
        var p_idx: usize = 0;
        for (ClangAst.getInner(fn_node)) |child| {
            if (!std.mem.eql(u8, ClangAst.getKind(child), "ParmVarDecl")) continue;
            defer p_idx += 1;
            const did = ClangAst.getId(child);
            const raw = ClangAst.getStr(child, "name") orelse "";
            if (raw.len > 0 and std.mem.startsWith(u8, raw, "__")) continue;
            const is_unnamed = raw.len == 0;
            const base_name = if (!is_unnamed) raw else try self.arena.print("arg{d}", .{p_idx});
            const shadows_self_fn = fn_zig_name.len > 0 and std.mem.eql(u8, base_name, fn_zig_name);
            const collides = self.shadowsEnclosingDecl(base_name) or
                shadows_self_fn or
                sliceContainsStr(active_lexical.items, base_name) or
                (is_unnamed and all_fn_names.contains(base_name));
            if (collides) {
                const chosen = try self.pickNonShadowingName(base_name, &all_fn_names, active_lexical.items, fn_zig_name);
                if (did.len > 0) try self.decl_zig_names.put(self.arena, did, chosen);
                try all_fn_names.put(self.arena, chosen, {});
                try active_lexical.append(self.arena, chosen);
            } else {
                if (is_unnamed and did.len > 0) {
                    try self.decl_zig_names.put(self.arena, did, base_name);
                }
                try all_fn_names.put(self.arena, base_name, {});
                try active_lexical.append(self.arena, base_name);
            }
        }

        // Resolve constructor member initializers and the function body.
        for (ClangAst.getInner(fn_node)) |child| {
            const ck = ClangAst.getKind(child);
            if (std.mem.eql(u8, ck, "ParmVarDecl")) continue;
            try self.resolveShadowingInStmt(child, &all_fn_names, &active_lexical, fn_zig_name);
        }
    }

    fn resolveShadowingInStmt(
        self: *CppTranslator,
        node: std.json.Value,
        all_fn_names: *std.StringHashMapUnmanaged(void),
        active_lexical: *std.ArrayList([]const u8),
        fn_zig_name: []const u8,
    ) anyerror!void {
        const kind = ClangAst.getKind(node);
        if (kind.len == 0) return;

        // Block-introducing statements save/restore `active_lexical` so sibling
        // blocks do not falsely collide while nested blocks catch outer shadows.
        if (std.mem.eql(u8, kind, "CompoundStmt") or
            std.mem.eql(u8, kind, "ForStmt") or
            std.mem.eql(u8, kind, "CXXForRangeStmt") or
            std.mem.eql(u8, kind, "IfStmt") or
            std.mem.eql(u8, kind, "WhileStmt") or
            std.mem.eql(u8, kind, "DoStmt") or
            std.mem.eql(u8, kind, "SwitchStmt"))
        {
            const saved_len = active_lexical.items.len;
            defer active_lexical.shrinkRetainingCapacity(saved_len);
            for (ClangAst.getInner(node)) |c| {
                try self.resolveShadowingInStmt(c, all_fn_names, active_lexical, fn_zig_name);
            }
            return;
        }

        // LambdaExpr emits `(struct { pub fn call(__lam: ..., <params>) { <body> } }){ <captures> }`.
        // Visit capture initializers in the outer scope, then resolve `op_fn` params
        // and `body_stmt` once (avoiding double-visiting `inner[0]`'s `CompoundStmt`).
        if (std.mem.eql(u8, kind, "LambdaExpr")) {
            const inner = ClangAst.getInner(node);
            if (inner.len < 2) return;
            for (inner[1 .. inner.len - 1]) |cap_init| {
                try self.resolveShadowingInStmt(cap_init, all_fn_names, active_lexical, fn_zig_name);
            }
            const saved_len = active_lexical.items.len;
            defer active_lexical.shrinkRetainingCapacity(saved_len);
            try active_lexical.append(self.arena, "call");
            try active_lexical.append(self.arena, "__lam");
            const rec = inner[0];
            for (ClangAst.getInner(rec)) |m| {
                if (std.mem.eql(u8, ClangAst.getKind(m), "CXXMethodDecl") and
                    std.mem.eql(u8, ClangAst.getStr(m, "name") orelse "", "operator()"))
                {
                    var lam_p_idx: usize = 0;
                    for (ClangAst.getInner(m)) |p| {
                        if (!std.mem.eql(u8, ClangAst.getKind(p), "ParmVarDecl")) continue;
                        defer lam_p_idx += 1;
                        const pid = ClangAst.getId(p);
                        const raw = ClangAst.getStr(p, "name") orelse "";
                        if (raw.len > 0 and std.mem.startsWith(u8, raw, "__")) continue;
                        const is_unnamed = raw.len == 0;
                        const base_name = if (!is_unnamed) raw else try self.arena.print("arg{d}", .{lam_p_idx});
                        const shadows_self_fn = fn_zig_name.len > 0 and std.mem.eql(u8, base_name, fn_zig_name);
                        const collides = self.shadowsEnclosingDecl(base_name) or
                            shadows_self_fn or
                            sliceContainsStr(active_lexical.items, base_name) or
                            (is_unnamed and all_fn_names.contains(base_name));
                        if (collides) {
                            const chosen = try self.pickNonShadowingName(base_name, all_fn_names, active_lexical.items, fn_zig_name);
                            if (pid.len > 0) try self.decl_zig_names.put(self.arena, pid, chosen);
                            try all_fn_names.put(self.arena, chosen, {});
                            try active_lexical.append(self.arena, chosen);
                        } else {
                            if (is_unnamed and pid.len > 0) {
                                try self.decl_zig_names.put(self.arena, pid, base_name);
                            }
                            try all_fn_names.put(self.arena, base_name, {});
                            try active_lexical.append(self.arena, base_name);
                        }
                    }
                    break;
                }
            }
            try self.resolveShadowingInStmt(inner[inner.len - 1], all_fn_names, active_lexical, fn_zig_name);
            return;
        }

        if (std.mem.eql(u8, kind, "CXXRecordDecl")) {
            try self.resolveShadowingInRecord(node, false);
            return;
        }

        if (std.mem.eql(u8, kind, "VarDecl") or std.mem.eql(u8, kind, "BindingDecl")) {
            // Visit initializer expressions before binding this variable's name.
            for (ClangAst.getInner(node)) |c| {
                try self.resolveShadowingInStmt(c, all_fn_names, active_lexical, fn_zig_name);
            }
            const did = ClangAst.getId(node);
            if (self.top_level_var_ids.contains(did)) return;
            const raw = ClangAst.getStr(node, "name") orelse return;
            if (raw.len == 0 or std.mem.startsWith(u8, raw, "__")) return;
            const shadows_self_fn = fn_zig_name.len > 0 and std.mem.eql(u8, raw, fn_zig_name);
            if (self.shadowsEnclosingDecl(raw) or shadows_self_fn or sliceContainsStr(active_lexical.items, raw)) {
                const chosen = try self.pickNonShadowingName(raw, all_fn_names, active_lexical.items, fn_zig_name);
                try self.decl_zig_names.put(self.arena, did, chosen);
                try all_fn_names.put(self.arena, chosen, {});
                try active_lexical.append(self.arena, chosen);
            } else {
                try active_lexical.append(self.arena, raw);
            }
            return;
        }

        for (ClangAst.getInner(node)) |c| {
            try self.resolveShadowingInStmt(c, all_fn_names, active_lexical, fn_zig_name);
        }
    }

    fn collectFnLocalNames(
        self: *CppTranslator,
        node: std.json.Value,
        names: *std.StringHashMapUnmanaged(void),
    ) anyerror!void {
        const kind = ClangAst.getKind(node);
        if (std.mem.eql(u8, kind, "ParmVarDecl") or
            std.mem.eql(u8, kind, "VarDecl") or
            std.mem.eql(u8, kind, "BindingDecl"))
        {
            if (ClangAst.getStr(node, "name")) |nm| {
                if (nm.len > 0 and !std.mem.startsWith(u8, nm, "__")) {
                    try names.put(self.arena, nm, {});
                }
            }
        }
        for (ClangAst.getInner(node)) |c| {
            try self.collectFnLocalNames(c, names);
        }
    }

    fn sliceContainsStr(haystack: []const []const u8, needle: []const u8) bool {
        for (haystack) |item| {
            if (std.mem.eql(u8, item, needle)) return true;
        }
        return false;
    }

    fn pickNonShadowingName(
        self: *CppTranslator,
        base: []const u8,
        local_names: *const std.StringHashMapUnmanaged(void),
        active_lexical: []const []const u8,
        fn_zig_name: []const u8,
    ) ![]const u8 {
        const first = try self.arena.print("{s}_val", .{base});
        if (!self.shadowsEnclosingDecl(first) and
            !(fn_zig_name.len > 0 and std.mem.eql(u8, first, fn_zig_name)) and
            !local_names.contains(first) and
            !sliceContainsStr(active_lexical, first))
        {
            return first;
        }
        var n: usize = 2;
        while (true) : (n += 1) {
            const cand = try self.arena.print("{s}_val_{d}", .{ base, n });
            if (!self.shadowsEnclosingDecl(cand) and
                !(fn_zig_name.len > 0 and std.mem.eql(u8, cand, fn_zig_name)) and
                !local_names.contains(cand) and
                !sliceContainsStr(active_lexical, cand))
            {
                return cand;
            }
        }
    }

    /// Picks a collision-free parameter name for synthesized wrappers (forwarding
    /// methods, VTable interface thunks, and VTable adapter `Gen` thunks) where no
    /// user body references the parameter ID, avoiding enclosing container decls,
    /// `extra_forbidden` names, and already-used parameter names.
    fn pickSafeWrapperParamName(
        self: *CppTranslator,
        raw: []const u8,
        extra_forbidden: *const std.StringHashMapUnmanaged(void),
        used_params: *const std.StringHashMapUnmanaged(void),
    ) ![]const u8 {
        if (!self.shadowsEnclosingDecl(raw) and
            !extra_forbidden.contains(raw) and
            !used_params.contains(raw) and
            !std.mem.eql(u8, raw, "self"))
        {
            return raw;
        }
        const first = try self.arena.print("{s}_val", .{raw});
        if (!self.shadowsEnclosingDecl(first) and
            !extra_forbidden.contains(first) and
            !used_params.contains(first) and
            !std.mem.eql(u8, first, "self"))
        {
            return first;
        }
        var n: usize = 2;
        while (true) : (n += 1) {
            const cand = try self.arena.print("{s}_val_{d}", .{ raw, n });
            if (!self.shadowsEnclosingDecl(cand) and
                !extra_forbidden.contains(cand) and
                !used_params.contains(cand) and
                !std.mem.eql(u8, cand, "self"))
            {
                return cand;
            }
        }
    }

    /// Collects resolved Zig parameter/local/binding names within `node` without
    /// descending into nested `LambdaExpr` or `CXXRecordDecl` bodies, so Pass 2
    /// `enclosing_fn_locals` accurately reflects bindings in scope for nested lambdas.
    fn collectResolvedFnLocalNames(
        self: *CppTranslator,
        node: std.json.Value,
        names: *std.StringHashMapUnmanaged(void),
    ) anyerror!void {
        const kind = ClangAst.getKind(node);
        if (std.mem.eql(u8, kind, "LambdaExpr") or std.mem.eql(u8, kind, "CXXRecordDecl")) return;
        if (std.mem.eql(u8, kind, "ParmVarDecl") or
            std.mem.eql(u8, kind, "VarDecl") or
            std.mem.eql(u8, kind, "BindingDecl"))
        {
            const did = ClangAst.getId(node);
            const raw = ClangAst.getStr(node, "name") orelse "";
            const resolved = self.decl_zig_names.get(did) orelse raw;
            if (resolved.len > 0 and !std.mem.startsWith(u8, resolved, "__")) {
                try names.put(self.arena, resolved, {});
            }
        }
        for (ClangAst.getInner(node)) |c| {
            try self.collectResolvedFnLocalNames(c, names);
        }
    }

    /// Pushes the resolved parameter/local/binding identifiers of the current
    /// function/method/test/lambda onto `enclosing_fn_locals` before emitting its
    /// body so nested lambdas' reassigned `_arg` params never shadow outer locals.
    fn pushEnclosingFnLocals(
        self: *CppTranslator,
        body_opt: ?std.json.Value,
        params: []const ParamInfo,
        extra: []const []const u8,
    ) !void {
        var set: std.StringHashMapUnmanaged(void) = .empty;
        for (params) |p| {
            if (p.name.len > 0) try set.put(self.arena, p.name, {});
            if (p.arg_name.len > 0) try set.put(self.arena, p.arg_name, {});
        }
        for (extra) |e| {
            if (e.len > 0) try set.put(self.arena, e, {});
        }
        if (body_opt) |bs| {
            try self.collectResolvedFnLocalNames(bs, &set);
        }
        try self.enclosing_fn_locals.append(self.arena, set);
    }

    /// Picks a reassigned-parameter shadow name (`<p>_arg`, `<p>_arg_1`, ...)
    /// guaranteed not to collide with any other parameter/local in the function,
    /// any outer enclosing function/lambda local (`enclosing_fn_locals`), OR any
    /// enclosing Zig container declaration (methods, constants, types, namespaces,
    /// file-scope globals, or active `@This()` aliases).
    fn pickUniqueParamShadowName(
        self: *CppTranslator,
        pname: []const u8,
        used: *const std.StringHashMapUnmanaged(void),
    ) ![]const u8 {
        const base = try self.arena.print("{s}_arg", .{pname});
        if (!used.contains(base) and !self.shadowsEnclosingDecl(base) and !self.shadowsEnclosingFnLocal(base)) return base;
        var suffix: usize = 1;
        while (true) : (suffix += 1) {
            const cand = try self.arena.print("{s}_arg_{d}", .{ pname, suffix });
            if (!used.contains(cand) and !self.shadowsEnclosingDecl(cand) and !self.shadowsEnclosingFnLocal(cand)) return cand;
        }
    }

    /// Walks user functions and methods to detect `void`-returning routines whose
    /// bodies contain GTest/GMock assertions (`__zest_expect_*`) or call another
    /// already-detected error-returning test helper, promoting them to `!void`.
    fn indexErrorReturningFns(self: *CppTranslator, node: std.json.Value) !void {
        const kind = ClangAst.getKind(node);
        if (ClangAst.getBool(node, "isImplicit")) return;
        if (std.mem.eql(u8, kind, "FunctionDecl") or std.mem.eql(u8, kind, "CXXMethodDecl")) {
            const raw_name = ClangAst.getStr(node, "name") orelse "";
            if (!std.mem.startsWith(u8, raw_name, "__zest_gtest_")) {
                const ret_qt = std.mem.trim(u8, extractReturnType(ClangAst.getQualType(node)), " \t");
                if (std.mem.eql(u8, ret_qt, "void")) {
                    if (findCompoundStmt(node)) |bs| {
                        if (self.subtreeHasTestAssert(bs)) {
                            const id = ClangAst.getId(node);
                            if (id.len > 0) try self.fn_returns_error.put(self.arena, id, {});
                            if (ClangAst.getStr(node, "previousDecl")) |prev_id| {
                                try self.fn_returns_error.put(self.arena, prev_id, {});
                            }
                        }
                    }
                }
            }
        }
        for (ClangAst.getInner(node)) |c| {
            try self.indexErrorReturningFns(c);
        }
    }

    fn subtreeHasTestAssert(self: *const CppTranslator, node: std.json.Value) bool {
        const k = ClangAst.getKind(node);
        const inner = ClangAst.getInner(node);
        if (std.mem.eql(u8, k, "CallExpr") and inner.len >= 1) {
            if (findCalleeName(inner[0])) |cname| {
                if (std.mem.startsWith(u8, cname, "__zest_expect_")) return true;
            }
            if (findCalleeRefId(inner[0])) |cid| {
                if (self.fn_returns_error.contains(cid)) return true;
            }
        }
        if (std.mem.eql(u8, k, "CXXMemberCallExpr") and inner.len >= 1 and
            std.mem.eql(u8, ClangAst.getKind(inner[0]), "MemberExpr"))
        {
            if (ClangAst.getReferencedMemberDeclId(inner[0])) |mid| {
                if (self.fn_returns_error.contains(mid)) return true;
            }
        }
        for (inner) |c| {
            if (self.subtreeHasTestAssert(c)) return true;
        }
        return false;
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

    /// Merges parameter default-argument expressions bidirectionally across a
    /// `previousDecl` -> redeclaration/definition pair so default values written
    /// on a forward declaration in a header remain available when calls target the
    /// definition ID (and vice versa).
    fn propagateParamDefaultExprs(self: *CppTranslator, prev_id: []const u8, cur_id: []const u8) !void {
        const prev_defs = self.fn_param_default_exprs.get(prev_id);
        const cur_defs = self.fn_param_default_exprs.get(cur_id);
        if (prev_defs == null and cur_defs == null) return;
        if (prev_defs != null and cur_defs == null) {
            try self.fn_param_default_exprs.put(self.arena, cur_id, prev_defs.?);
            return;
        }
        if (prev_defs == null and cur_defs != null) {
            try self.fn_param_default_exprs.put(self.arena, prev_id, cur_defs.?);
            return;
        }
        const max_len = @max(prev_defs.?.len, cur_defs.?.len);
        const merged = try self.arena.alloc(?std.json.Value, max_len);
        for (0..max_len) |i| {
            const c_val = if (i < cur_defs.?.len) cur_defs.?[i] else null;
            const p_val = if (i < prev_defs.?.len) prev_defs.?[i] else null;
            merged[i] = c_val orelse p_val;
        }
        try self.fn_param_default_exprs.put(self.arena, prev_id, merged);
        try self.fn_param_default_exprs.put(self.arena, cur_id, merged);
    }

    fn indexParams(self: *CppTranslator, fn_node: std.json.Value) !void {
        var ref_flags: std.ArrayList(bool) = .empty;
        var ptr_flags: std.ArrayList(bool) = .empty;
        var param_ids: std.ArrayList([]const u8) = .empty;
        var default_exprs: std.ArrayList(?std.json.Value) = .empty;
        var has_any_default = false;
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

                const p_inner = ClangAst.getInner(child);
                if (p_inner.len > 0) {
                    try default_exprs.append(self.arena, p_inner[0]);
                    has_any_default = true;
                } else {
                    try default_exprs.append(self.arena, null);
                }

                if (is_ref) try self.ref_var_ids.put(self.arena, pid, {});
                if (isStlLiftedType(qt) or isStlLiftedType(dqt)) try self.stl_lifted_ids.put(self.arena, pid, {});
                if (isStlVectorType(qt) or isStlVectorType(dqt) or isAnyStlStringType(qt) or isAnyStlStringType(dqt)) try self.stl_vector_ids.put(self.arena, pid, {});
                if (isStlMapType(qt) or isStlMapType(dqt)) {
                    try self.stl_map_ids.put(self.arena, pid, {});
                    if (isStlStringKeyMapType(qt) or isStlStringKeyMapType(dqt)) {
                        try self.stl_string_map_ids.put(self.arena, pid, {});
                    }
                }
                if (isStlStringType(qt) or isStlStringType(dqt)) try self.stl_string_ids.put(self.arena, pid, {});
                if (isStlWStringType(qt) or isStlWStringType(dqt)) try self.stl_wstring_ids.put(self.arena, pid, {});
                if (isStlOptionalType(qt) or isStlOptionalType(dqt)) try self.stl_optional_ids.put(self.arena, pid, {});
                if (isCheckedNumericType(qt) or isCheckedNumericType(dqt)) try self.checked_numeric_ids.put(self.arena, pid, {});
                count += 1;
            }
        }
        const fn_id = ClangAst.getId(fn_node);
        try self.param_is_ref.put(self.arena, fn_id, try ref_flags.toOwnedSlice(self.arena));
        try self.fn_param_is_ptr.put(self.arena, fn_id, try ptr_flags.toOwnedSlice(self.arena));
        try self.fn_param_ids.put(self.arena, fn_id, try param_ids.toOwnedSlice(self.arena));
        if (has_any_default) {
            try self.fn_param_default_exprs.put(self.arena, fn_id, try default_exprs.toOwnedSlice(self.arena));
        }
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
            if (isStlVectorType(qt) or isStlVectorType(dqt) or isAnyStlStringType(qt) or isAnyStlStringType(dqt)) {
                try self.stl_vector_ids.put(self.arena, vid, {});
            }
            if (isStlStringType(qt) or isStlStringType(dqt)) {
                try self.stl_string_ids.put(self.arena, vid, {});
            }
            if (isStlWStringType(qt) or isStlWStringType(dqt)) {
                try self.stl_wstring_ids.put(self.arena, vid, {});
            }
            if (isStlMapType(qt) or isStlMapType(dqt)) {
                try self.stl_map_ids.put(self.arena, vid, {});
                if (isStlStringKeyMapType(qt) or isStlStringKeyMapType(dqt)) {
                    try self.stl_string_map_ids.put(self.arena, vid, {});
                }
            }
            if (isStlOptionalType(qt) or isStlOptionalType(dqt)) try self.stl_optional_ids.put(self.arena, vid, {});
            if (isCheckedNumericType(qt) or isCheckedNumericType(dqt)) try self.checked_numeric_ids.put(self.arena, vid, {});
            if (std.mem.startsWith(u8, qt, "(lambda at ")) {
                try self.lambda_var_ids.put(self.arena, vid, {});
            }

            if (inner.len == 0 and !isVaListType(qt) and !isVaListType(dqt)) {
                // Uninitialized local (`var x: T = undefined;`) must be `var`
                // (except `va_list` locals initialized only via `va_start`).
                try self.mutated_var_ids.put(self.arena, vid, {});
            } else if (inner.len > 0) {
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
                !isStlLiftedType(qt) and !isStlVectorType(qt) and !isAnyStlStringType(qt) and !isStlOptionalType(qt) and
                self.typeHasDestructor(qt))
            {
                // RAII `defer x.deinit()` requires `var x` for `*Self`.
                try self.mutated_var_ids.put(self.arena, vid, {});
            }
        } else if (std.mem.eql(u8, kind, "DecompositionDecl")) {
            // C++17 structured binding (`auto [a, b] = expr;` or `auto& [a, b] = expr;`):
            // Register each child `BindingDecl` in `user_decl_ids` (and `ref_var_ids`
            // when the decomposition is a mutable reference so `a = v` mutates in-place).
            // Only recurse into the initializer child — never into Clang's synthetic
            // `VarDecl`/`CallExpr` sub-nodes inside each `BindingDecl`.
            const decomp_qt = ClangAst.getQualType(node);
            const is_mut_ref = isReferenceType(decomp_qt) and !isConstPointee(decomp_qt);
            var init_expr: ?std.json.Value = null;
            for (inner) |c| {
                if (std.mem.eql(u8, ClangAst.getKind(c), "BindingDecl")) {
                    const bid = ClangAst.getId(c);
                    if (bid.len > 0) {
                        try self.user_decl_ids.put(self.arena, bid, {});
                        if (is_mut_ref) {
                            try self.ref_var_ids.put(self.arena, bid, {});
                        }
                        const bqt = getBindingQualType(c);
                        const bdqt = getBindingDesugaredQualType(c);
                        if (isStlLiftedType(bqt) or isStlLiftedType(bdqt)) try self.stl_lifted_ids.put(self.arena, bid, {});
                        if (isStlVectorType(bqt) or isStlVectorType(bdqt) or isAnyStlStringType(bqt) or isAnyStlStringType(bdqt)) try self.stl_vector_ids.put(self.arena, bid, {});
                        if (isStlStringType(bqt) or isStlStringType(bdqt)) try self.stl_string_ids.put(self.arena, bid, {});
                        if (isStlWStringType(bqt) or isStlWStringType(bdqt)) try self.stl_wstring_ids.put(self.arena, bid, {});
                        if (isStlOptionalType(bqt) or isStlOptionalType(bdqt)) try self.stl_optional_ids.put(self.arena, bid, {});
                    }
                } else if (init_expr == null) {
                    init_expr = c;
                }
            }
            if (init_expr) |ie| {
                if (is_mut_ref) {
                    try self.markExprMutated(ie);
                }
                try self.analyzeUsage(ie);
            }
            return;
        } else if (std.mem.eql(u8, kind, "DeclRefExpr")) {
            if (ClangAst.getRefDecl(node)) |rd| {
                if (std.mem.eql(u8, ClangAst.getKind(rd), "BindingDecl")) {
                    const bid = ClangAst.getId(rd);
                    if (bid.len > 0) try self.used_binding_ids.put(self.arena, bid, {});
                }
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
                    const vk = ClangAst.getKind(vd);
                    if (std.mem.eql(u8, vk, "DecompositionDecl")) {
                        loop_v = vd;
                        continue;
                    }
                    if (!std.mem.eql(u8, vk, "VarDecl")) continue;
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
                // Analyze loop variable metadata, range expression, and body explicitly
                // WITHOUT letting `VarDecl`'s `inner.len == 0` rule falsely mark an
                // uninstantiated template range-for loop var (`for (auto x : v)`) mutated!
                if (loop_v) |lv| {
                    const lvk = ClangAst.getKind(lv);
                    if (std.mem.eql(u8, lvk, "DecompositionDecl")) {
                        try self.analyzeUsage(lv);
                    } else if (std.mem.eql(u8, lvk, "VarDecl")) {
                        const lvid = ClangAst.getId(lv);
                        const lv_qt = ClangAst.getQualType(lv);
                        const lv_dqt = ClangAst.getDesugaredQualType(lv);
                        if (lvid.len > 0) try self.user_decl_ids.put(self.arena, lvid, {});
                        if (isReferenceType(lv_qt) and !self.isVTableInterfaceRefOrPtr(lv_qt)) {
                            try self.ref_var_ids.put(self.arena, lvid, {});
                        }
                        if (isStlLiftedType(lv_qt) or isStlLiftedType(lv_dqt)) try self.stl_lifted_ids.put(self.arena, lvid, {});
                        if (isStlVectorType(lv_qt) or isStlVectorType(lv_dqt) or isAnyStlStringType(lv_qt) or isAnyStlStringType(lv_dqt)) {
                            try self.stl_vector_ids.put(self.arena, lvid, {});
                        }
                        if (isStlStringType(lv_qt) or isStlStringType(lv_dqt)) try self.stl_string_ids.put(self.arena, lvid, {});
                        if (isStlWStringType(lv_qt) or isStlWStringType(lv_dqt)) try self.stl_wstring_ids.put(self.arena, lvid, {});
                        if (isStlOptionalType(lv_qt) or isStlOptionalType(lv_dqt)) try self.stl_optional_ids.put(self.arena, lvid, {});
                    }
                }
                if (range_e) |re| try self.analyzeUsage(re);
                try self.analyzeUsage(inner[inner.len - 1]);
                return;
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
                const dst_qt = ClangAst.getQualType(node);
                const base_clean = stripTypeQualifiers(dst_qt);
                const needs_mut = if (self.vtable_interfaces.get(base_clean)) |iface|
                    !iface.all_const
                else
                    !isConstPointee(dst_qt) and !std.mem.startsWith(u8, std.mem.trimStart(u8, dst_qt, " "), "const ");
                if (needs_mut) {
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
                const mname = ClangAst.getStr(mexpr, "name") orelse "";
                const m_inner = ClangAst.getInner(mexpr);
                const is_lifted_readonly = m_inner.len >= 1 and
                    self.isLiftedReadOnlyMemberCall(m_inner[0], mname);
                const is_const_call = self.method_is_const.contains(mdecl_id) or
                    isBaseConstCast(mexpr) or
                    is_lifted_readonly;
                if (!is_const_call) {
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
                // Passing a fixed-size C array by pointer decay to a non-const
                // pointer parameter (e.g. `memcpy(wbuf, ...)` or `copy_offset(dst, ...)`)
                // requires `var` so `&dst` yields `*[N]T`. Require `isPointerType(arg_qt)`
                // so non-decayed `T[N]` arguments (`std::to_array`, `std::move`,
                // `std::forward`) stay `const`, and skip lifted STL algorithms
                // whose mutability is handled explicitly below (`equal`, `copy`,
                // `fill`, `Copy`, `Fill`).
                const call_cid = findCalleeRefId(inner[0]);
                const call_cname = findCalleeName(inner[0]) orelse "";
                const is_lifted_stl_algo = (call_cid == null or !self.user_decl_ids.contains(call_cid.?)) and
                    (std.mem.eql(u8, call_cname, "equal") or
                    std.mem.eql(u8, call_cname, "copy") or
                    std.mem.eql(u8, call_cname, "fill") or
                    std.mem.eql(u8, call_cname, "Copy") or
                    std.mem.eql(u8, call_cname, "Fill"));
                if (!is_lifted_stl_algo) {
                    for (inner[1..]) |arg| {
                        const aqt = ClangAst.getQualType(arg);
                        if (isPointerType(aqt) and !isConstPointee(aqt) and isFixedArrayDecayExpr(arg)) {
                            try self.markExprMutated(unwrapArrayToPointerDecay(arg));
                        }
                    }
                }
                if (findCalleeName(inner[0])) |cname| {
                    if (std.mem.eql(u8, cname, "Copy") and inner.len == 3 and
                        self.isCopyableContainerExpr(inner[1]) and self.isCopyableContainerExpr(inner[2]))
                    {
                        if (!self.isSpanExpr(inner[2])) try self.markExprMutated(inner[2]);
                    } else if ((std.mem.eql(u8, cname, "Fill") or std.mem.eql(u8, cname, "fill")) and
                        inner.len == 3 and self.isCopyableContainerExpr(inner[1]))
                    {
                        if (!self.isSpanExpr(inner[1])) try self.markExprMutated(inner[1]);
                    } else if (std.mem.eql(u8, cname, "copy") and inner.len == 4) {
                        if (extractBeginEndTarget(inner[3])) |be| {
                            if (!self.isSpanExpr(be.target)) try self.markExprMutated(be.target);
                        } else if (!self.isSpanExpr(inner[3])) {
                            try self.markExprMutated(inner[3]);
                        }
                    } else if (std.mem.eql(u8, cname, "fill") and inner.len == 4) {
                        if (extractBeginEndTarget(inner[1])) |be| {
                            if (!self.isSpanExpr(be.target)) try self.markExprMutated(be.target);
                        } else if (isFixedArrayDecayExpr(inner[1])) {
                            try self.markExprMutated(unwrapArrayToPointerDecay(inner[1]));
                        } else if (!self.isSpanExpr(inner[1])) {
                            try self.markExprMutated(inner[1]);
                        }
                    } else if (std.mem.eql(u8, cname, "move") and inner.len == 2) {
                        // `std::move(v)` on a `std::vector` / `std::string` / `std::map` resets the moved-from
                        // source to `.empty` so `defer deinit()` never double-frees; mark `v` mutable.
                        if (self.isStlVectorExpr(inner[1]) or self.isStlMapExpr(inner[1])) {
                            try self.markExprMutated(inner[1]);
                        }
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
                // Also `std::map::operator[]` (`m[k]`, `h.m[k]`) default-inserts on miss
                // and returns a mutable reference, so it always mutates the map receiver!
                if (std.mem.eql(u8, op_name, "operator=") or isCompoundAssignOpName(op_name) or
                    (std.mem.eql(u8, op_name, "operator[]") and self.isStlMapExpr(inner[1])))
                {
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
            const sub = ClangAst.getInner(unwrapped);
            if (!ClangAst.getBool(unwrapped, "isArrow")) {
                if (sub.len >= 1) try self.markExprMutated(sub[0]);
            } else if (sub.len >= 1 and isFixedArrayDecayExpr(sub[0])) {
                // `arr->field = val` on a fixed-size C array decays `arr` to `&arr`,
                // requiring `var arr` so `(&arr)[0]` is mutable.
                try self.markExprMutated(unwrapArrayToPointerDecay(sub[0]));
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
        } else if (std.mem.eql(u8, k, "CallExpr")) {
            // Mutating `std::get<I>(t) = val;` / `std::get<T>(t) = val;` requires `var t`.
            const sub = ClangAst.getInner(unwrapped);
            if (sub.len >= 2) {
                if (findCalleeName(sub[0])) |cname| {
                    if (std.mem.eql(u8, cname, "get")) {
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
        var root_decls: std.StringHashMapUnmanaged(void) = .empty;
        try self.collectContainerDeclListNames(decls, &root_decls);
        try self.enclosing_container_decls.append(self.arena, root_decls);
        defer _ = self.enclosing_container_decls.pop();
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
            \\
            \\        pub fn remAssign(self: *Self, rhs: anytype) void {{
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
            \\            if (@typeInfo(T).int.signedness == .signed and a == {s}.math.minInt(T) and bi == -1) {{
            \\                self.value = null;
            \\                return;
            \\            }}
            \\            const q = {s}.math.divTrunc(i128, ai, bi) catch {{
            \\                self.value = null;
            \\                return;
            \\            }};
            \\            const r = ai - q * bi;
            \\            self.value = {s}.math.cast(T, r);
            \\        }}
            \\
            \\        pub fn shlAssign(self: *Self, rhs: anytype) void {{
            \\            const a = self.value orelse return;
            \\            const bi = toI128(rhs) orelse {{
            \\                self.value = null;
            \\                return;
            \\            }};
            \\            const bits: i128 = @bitSizeOf(T);
            \\            if (a < 0 or bi < 0 or bi >= bits) {{
            \\                self.value = null;
            \\                return;
            \\            }}
            \\            const sh: {s}.math.Log2Int(T) = @intCast(bi);
            \\            const shifted = @shlWithOverflow(a, sh);
            \\            if (shifted[1] != 0 or shifted[0] < 0 or (shifted[0] >> sh) != a) {{
            \\                self.value = null;
            \\                return;
            \\            }}
            \\            self.value = shifted[0];
            \\        }}
            \\
            \\        pub fn shrAssign(self: *Self, rhs: anytype) void {{
            \\            const a = self.value orelse return;
            \\            const bi = toI128(rhs) orelse {{
            \\                self.value = null;
            \\                return;
            \\            }};
            \\            const bits: i128 = @bitSizeOf(T);
            \\            if (bi < 0 or bi >= bits) {{
            \\                self.value = null;
            \\                return;
            \\            }}
            \\            const sh: {s}.math.Log2Int(T) = @intCast(bi);
            \\            self.value = a >> sh;
            \\        }}
            \\
            \\        pub fn bitOrAssign(self: *Self, rhs: anytype) void {{
            \\            const a = self.value orelse return;
            \\            const bi = toI128(rhs) orelse {{
            \\                self.value = null;
            \\                return;
            \\            }};
            \\            const b = {s}.math.cast(T, bi) orelse {{
            \\                self.value = null;
            \\                return;
            \\            }};
            \\            self.value = a | b;
            \\        }}
            \\
            \\        pub fn bitAndAssign(self: *Self, rhs: anytype) void {{
            \\            const a = self.value orelse return;
            \\            const bi = toI128(rhs) orelse {{
            \\                self.value = null;
            \\                return;
            \\            }};
            \\            const b = {s}.math.cast(T, bi) orelse {{
            \\                self.value = null;
            \\                return;
            \\            }};
            \\            self.value = a & b;
            \\        }}
            \\
            \\        pub fn bitXorAssign(self: *Self, rhs: anytype) void {{
            \\            const a = self.value orelse return;
            \\            const bi = toI128(rhs) orelse {{
            \\                self.value = null;
            \\                return;
            \\            }};
            \\            const b = {s}.math.cast(T, bi) orelse {{
            \\                self.value = null;
            \\                return;
            \\            }};
            \\            self.value = a ^ b;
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
            self.std_alias, self.std_alias, self.std_alias,
            self.std_alias, self.std_alias, self.std_alias,
            self.std_alias, self.std_alias, self.std_alias,
        });
        try dst.appendSlice(self.arena, helper);
    }

    /// Indexes external symbols recorded from skipped non-system local project
    /// headers, filtering out pure lifted vocabulary headers (`span.h`,
    /// `byteorder.h`, `unowned_ptr.h`, etc.), registering external enums (so
    /// `@intFromEnum` casts emit cleanly) and external `ClassTemplateDecl`s
    /// (preserving explicit `is_non_type` parameter flags and allowing definitions
    /// to replace earlier forward declarations).
    fn indexExternalSymbols(self: *CppTranslator) !void {
        for (self.options.external_symbols) |sym| {
            if (isLiftedVocabularyHeader(sym.file)) continue;
            if (sym.name.len == 0) continue;

            if (sym.decl_id.len > 0) {
                try self.ext_sym_by_id.put(self.arena, sym.decl_id, sym);
            }

            // Register external enums in `enum_underlying_types` ONLY in
            // `--auto-imports` mode (where imported modules emit real Zig `enum`
            // types). In standalone demand-driven mode, unscoped external enum
            // constants emit as direct integer `pub const NAME: T = <val>;` so
            // they must NOT be wrapped in `@intFromEnum(...)`.
            if (sym.is_enum and self.options.auto_imports and !sym.is_system_header) {
                if (!self.enum_underlying_types.contains(sym.name)) {
                    try self.enum_underlying_types.put(self.arena, sym.name, "i32");
                }
                if (sym.ns_prefix.len > 0) {
                    const qual = try self.arena.print("{s}::{s}", .{ sym.ns_prefix, sym.name });
                    if (!self.enum_underlying_types.contains(qual)) {
                        try self.enum_underlying_types.put(self.arena, qual, "i32");
                    }
                }
            }

            // Register external ClassTemplateDecl metadata (even when `auto_imports`
            // is false, so comptime generic calls work cleanly with `--import` or
            // demand-driven generic stubs). Allow a full definition to replace an
            // earlier forward declaration, and never overwrite a def with a fwd decl.
            if (sym.is_class_template) {
                const existing_is_def = self.class_template_is_def.get(sym.name) orelse false;
                const should_set = !self.class_templates.contains(sym.name) or (!existing_is_def and sym.is_definition);
                if (should_set) {
                    var params: std.ArrayList(TemplateParamInfo) = .empty;
                    for (sym.template_params, 0..) |tp, pidx| {
                        try params.append(self.arena, .{
                            .name = try self.arena.print("P{d}", .{pidx}),
                            .is_type = !tp.is_non_type,
                            .value_zig_type = if (tp.is_non_type) "usize" else "",
                            .default_arg = tp.default_arg,
                        });
                    }
                    const info: ClassTemplateInfo = .{
                        .name = sym.name,
                        .params = try params.toOwnedSlice(self.arena),
                    };
                    try self.class_templates.put(self.arena, sym.name, info);
                    try self.class_template_is_def.put(self.arena, sym.name, sym.is_definition);
                    if (sym.ns_prefix.len > 0) {
                        const qual = try self.arena.print("{s}::{s}", .{ sym.ns_prefix, sym.name });
                        const q_is_def = self.class_template_is_def.get(qual) orelse false;
                        if (!self.class_templates.contains(qual) or (!q_is_def and sym.is_definition)) {
                            try self.class_templates.put(self.arena, qual, info);
                            try self.class_template_is_def.put(self.arena, qual, sym.is_definition);
                        }
                    }
                }
            }

            if (sym.is_namespace) continue;

            // Reserve candidate auto-import root names before Pass 1 shadow analysis
            // (local project headers only — never system headers).
            if (self.options.auto_imports and !sym.is_system_header) {
                if (sym.ns_prefix.len > 0) {
                    const first_sep = std.mem.find(u8, sym.ns_prefix, "::") orelse sym.ns_prefix.len;
                    const root_ns = sym.ns_prefix[0..first_sep];
                    if (root_ns.len > 0) try self.external_import_names.put(self.arena, root_ns, {});
                }
                if (sym.ns_prefix.len == 0 or sym.enum_owner.len > 0) {
                    try self.external_import_names.put(self.arena, sym.name, {});
                }
            }

            // Prefer full definitions (and local project headers over system headers)
            // over bare forward declarations (`class Foo;`).
            if (self.ext_sym_by_name.get(sym.name)) |existing| {
                const better = (!existing.is_definition and sym.is_definition) or
                    (existing.is_system_header and !sym.is_system_header and sym.is_definition);
                if (better) {
                    try self.ext_sym_by_name.put(self.arena, sym.name, sym);
                }
            } else {
                try self.ext_sym_by_name.put(self.arena, sym.name, sym);
            }

            if (sym.ns_prefix.len > 0) {
                const qual = try self.arena.print("{s}::{s}", .{ sym.ns_prefix, sym.name });
                if (self.ext_sym_by_qual.get(qual)) |existing| {
                    const better = (!existing.is_definition and sym.is_definition) or
                        (existing.is_system_header and !sym.is_system_header and sym.is_definition);
                    if (better) {
                        try self.ext_sym_by_qual.put(self.arena, qual, sym);
                    }
                } else {
                    try self.ext_sym_by_qual.put(self.arena, qual, sym);
                }
            }
        }
    }

    /// Extracts parameter value expressions from a `__zest_gtest_inst_<Prefix>__<Fixture>`
    /// helper function generated by `INSTANTIATE_TEST_SUITE_P(Prefix, Fixture, Values(...))`.
    fn indexParamTestInstantiation(self: *CppTranslator, raw_name: []const u8, fn_node: std.json.Value) !void {
        const rest = raw_name["__zest_gtest_inst_".len..];
        const sep = std.mem.find(u8, rest, "__") orelse return;
        const prefix = rest[0..sep];
        const fixture = rest[sep + 2 ..];
        if (fixture.len == 0) return;

        var values_list: std.ArrayList(std.json.Value) = .empty;
        try collectValuesCallArgs(self.arena, fn_node, &values_list);
        if (values_list.items.len == 0) return;

        const gop = try self.param_test_instantiations.getOrPut(self.arena, fixture);
        if (!gop.found_existing) {
            gop.value_ptr.* = .empty;
        }
        try gop.value_ptr.append(self.arena, .{
            .prefix = prefix,
            .value_nodes = try values_list.toOwnedSlice(self.arena),
        });
    }

    /// Records a referenced external local-header symbol for automatic
    /// `@import("<rel_stem>.zig")` emission, guarding against self-imports,
    /// deduplicating module aliases cleanly (`_imp_foo_2`, `_imp_foo_3`, ...),
    /// and preserving multi-level namespace paths for nested re-export trees.
    fn recordAutoImport(self: *CppTranslator, sym: ClangAst.ExternalSymbol, emit_under_ns: bool) !void {
        if (!self.options.auto_imports) return;
        if (sym.is_system_header) return;
        if (isLiftedVocabularyHeader(sym.file)) return;

        // Guard against self-imports (paired header or identical target `.zig` path).
        if (self.options.source_file) |sf| {
            const norm_hdr = try normalizePosixPath(self.arena, sym.file);
            const norm_src = try normalizePosixPath(self.arena, sf);
            if (std.mem.eql(u8, norm_hdr, norm_src) or ClangAst.isPairedHeader(norm_hdr, norm_src)) {
                return;
            }
        }
        const target_zig = try computeTargetZigPath(
            self.arena,
            sym.file,
            self.options.project_root,
            self.options.out_dir,
        );
        if (self.options.output_file) |out_f| {
            const norm_out = try normalizePosixPath(self.arena, out_f);
            if (std.mem.eql(u8, target_zig, norm_out)) return;
        }

        const ns_path: []const u8 = if (emit_under_ns and sym.ns_prefix.len > 0) sym.ns_prefix else "";
        if (ns_path.len > 0) {
            const first_sep = std.mem.find(u8, ns_path, "::") orelse ns_path.len;
            const ns_root = ns_path[0..first_sep];
            if (self.top_level_global_names.contains(ns_root)) return;
        } else {
            if (self.top_level_global_names.contains(sym.name)) return;
        }

        const dedup_key = if (ns_path.len > 0)
            try self.arena.print("{s}::{s}", .{ ns_path, sym.name })
        else
            sym.name;
        if (self.auto_import_bindings_seen.contains(dedup_key)) return;
        try self.auto_import_bindings_seen.put(self.arena, dedup_key, {});

        // Obtain or allocate a unique `_imp_<stem>` module alias for `sym.file`.
        const mod_alias = if (self.auto_import_mods_seen.get(sym.file)) |existing|
            existing
        else blk: {
            const rel_zig = try computeRelativeZigImportPath(
                self.arena,
                sym.file,
                self.options.project_root,
                self.options.out_dir,
                self.options.output_file,
            );
            const base_name = std.fs.path.basename(sym.file);
            const ext = std.fs.path.extension(base_name);
            const stem = base_name[0 .. base_name.len - ext.len];
            var alias_buf: std.ArrayList(u8) = .empty;
            try alias_buf.appendSlice(self.arena, "_imp_");
            for (stem) |ch| {
                try alias_buf.append(self.arena, if (std.ascii.isAlphanumeric(ch) or ch == '_') ch else '_');
            }
            const base_alias = try alias_buf.toOwnedSlice(self.arena);
            var candidate = base_alias;
            var suffix: usize = 2;
            while (self.top_level_global_names.contains(candidate) or self.autoImportAliasUsed(candidate)) : (suffix += 1) {
                candidate = try self.arena.print("{s}_{d}", .{ base_alias, suffix });
            }
            try self.auto_import_mods_seen.put(self.arena, sym.file, candidate);
            try self.auto_import_mods_list.append(self.arena, .{
                .header_file = sym.file,
                .alias = candidate,
                .zig_import_path = rel_zig,
            });
            break :blk candidate;
        };

        // Build member path inside the imported Zig module (e.g. `pdfium.agg.pod_deque`).
        var mpath: std.ArrayList(u8) = .empty;
        if (sym.ns_prefix.len > 0) {
            var ns_it = std.mem.splitSequence(u8, sym.ns_prefix, "::");
            while (ns_it.next()) |seg| {
                if (seg.len == 0) continue;
                try mpath.appendSlice(self.arena, try escapeZigIdent(self.arena, seg));
                try mpath.append(self.arena, '.');
            }
        }
        if (sym.enum_owner.len > 0) {
            try mpath.appendSlice(self.arena, try escapeZigIdent(self.arena, sym.enum_owner));
            try mpath.append(self.arena, '.');
            try mpath.appendSlice(self.arena, try escapeZigIdent(self.arena, try toZigEnumTag(self.arena, sym.name)));
        } else {
            try mpath.appendSlice(self.arena, try escapeZigIdent(self.arena, sym.name));
        }

        try self.auto_import_bindings_list.append(self.arena, .{
            .local_name = sym.name,
            .mod_alias = mod_alias,
            .member_path = try mpath.toOwnedSlice(self.arena),
            .ns_path = ns_path,
        });
    }

    fn autoImportAliasUsed(self: *const CppTranslator, alias: []const u8) bool {
        for (self.auto_import_mods_list.items) |m| {
            if (std.mem.eql(u8, m.alias, alias)) return true;
        }
        return false;
    }

    const NsTreeNode = struct {
        name: []const u8,
        children: std.ArrayList(*NsTreeNode) = .empty,
        leaves: std.ArrayList(AutoImportBinding) = .empty,
    };

    /// Emits deduplicated `@import("<rel>.zig")` declarations, direct file-scope
    /// bindings, and a recursive namespace re-export tree for multi-level
    /// qualified imports (`ns.a.Item`, `ns.b.Item`, `pdfium.agg.pod_deque`).
    fn emitAutoImports(self: *CppTranslator, dst: *std.ArrayList(u8)) !bool {
        if (self.auto_import_mods_list.items.len == 0) return false;

        for (self.auto_import_mods_list.items) |m| {
            const escaped_mod = try formatZigStringLiteral(self.arena, m.zig_import_path);
            const line = try self.arena.print("const {s} = @import({s});\n", .{ m.alias, escaped_mod });
            try dst.appendSlice(self.arena, line);
        }

        var root_nodes: std.ArrayList(*NsTreeNode) = .empty;
        for (self.auto_import_bindings_list.items) |b| {
            if (b.ns_path.len == 0) {
                const line = try self.arena.print("const {s} = {s}.{s};\n", .{
                    try escapeZigIdent(self.arena, b.local_name),
                    b.mod_alias,
                    b.member_path,
                });
                try dst.appendSlice(self.arena, line);
            } else {
                var cur_list = &root_nodes;
                var cur_node: ?*NsTreeNode = null;
                var seg_it = std.mem.splitSequence(u8, b.ns_path, "::");
                while (seg_it.next()) |seg| {
                    if (seg.len == 0) continue;
                    var found: ?*NsTreeNode = null;
                    for (cur_list.items) |n| {
                        if (std.mem.eql(u8, n.name, seg)) {
                            found = n;
                            break;
                        }
                    }
                    if (found == null) {
                        const created = try self.arena.create(NsTreeNode);
                        created.* = .{ .name = seg };
                        try cur_list.append(self.arena, created);
                        found = created;
                    }
                    cur_node = found;
                    cur_list = &found.?.children;
                }
                if (cur_node) |leaf_ns| {
                    var dup = false;
                    for (leaf_ns.leaves.items) |ex| {
                        if (std.mem.eql(u8, ex.local_name, b.local_name)) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) try leaf_ns.leaves.append(self.arena, b);
                }
            }
        }

        for (root_nodes.items) |rn| {
            try self.emitNsTreeNode(dst, rn, 0);
        }
        return true;
    }

    fn emitNsTreeNode(self: *CppTranslator, dst: *std.ArrayList(u8), node: *const NsTreeNode, depth: usize) !void {
        for (0..depth) |_| try dst.appendSlice(self.arena, "    ");
        const vis = if (depth == 0) "" else "pub ";
        const hdr = try self.arena.print("{s}const {s} = struct {{\n", .{ vis, try escapeZigIdent(self.arena, node.name) });
        try dst.appendSlice(self.arena, hdr);
        for (node.leaves.items) |b| {
            for (0..depth + 1) |_| try dst.appendSlice(self.arena, "    ");
            const line = try self.arena.print("pub const {s} = {s}.{s};\n", .{
                try escapeZigIdent(self.arena, b.local_name),
                b.mod_alias,
                b.member_path,
            });
            try dst.appendSlice(self.arena, line);
        }
        for (node.children.items) |child| {
            try self.emitNsTreeNode(dst, child, depth + 1);
        }
        for (0..depth) |_| try dst.appendSlice(self.arena, "    ");
        try dst.appendSlice(self.arena, "};\n");
    }

    /// Emits lazy `zest_map` runtime helpers for lifted `std::map<K, V>` and
    /// `std::unordered_map<K, V>` containers (`AutoHashMapUnmanaged` /
    /// `StringHashMapUnmanaged`).
    ///
    /// Why this exists:
    /// 1. String-keyed maps (`K == []const u8`) MUST own heap-duped copies of
    ///    inserted keys — storing a borrowed `std::string.items` slice causes
    ///    use-after-free as soon as the key variable is mutated or destroyed.
    ///    `put` / `insert` / `getOrPutPtr` dupe the key ONLY when `!found_existing`
    ///    so overwrites never leak keys, and `erase` / `clear` / `deinit` free
    ///    every duped key slice.
    /// 2. Maps holding owned container values (`std::string`, `std::vector`,
    ///    nested `std::map`, or user types with `deinit(*Self)`) must recursively
    ///    deinit values on overwrite, failed `insert`, `erase`, `clear`, and `deinit`
    ///    to prevent leaks.
    /// 3. `getOrPutPtr(&m, k).*` yields a genuine mutable Zig lvalue supporting
    ///    `m[k] += 5`, `m[k]++`, `ms[k] = "hi"`, and `mv[k].push_back(7)`.
    fn emitMapHelper(self: *CppTranslator, dst: *std.ArrayList(u8)) !void {
        const s = try self.arena.print(
            \\const zest_map = struct {{
            \\    fn deinitValue(v: anytype) void {{
            \\        const V = @TypeOf(v.*);
            \\        if (@typeInfo(V) != .@"struct") return;
            \\        if (@hasField(V, "metadata") and @hasDecl(V, "KV") and @hasDecl(V, "deinit")) {{
            \\            deinit(v);
            \\            return;
            \\        }}
            \\        if (@hasField(V, "items") and @hasField(V, "capacity") and @hasDecl(V, "deinit")) {{
            \\            v.deinit({0s}.heap.c_allocator);
            \\            return;
            \\        }}
            \\        if (@hasDecl(V, "deinit")) {{
            \\            const fn_info = @typeInfo(@TypeOf(V.deinit));
            \\            if (fn_info == .@"fn" and fn_info.@"fn".param_types.len == 1) {{
            \\                v.deinit();
            \\            }}
            \\        }}
            \\    }}
            \\
            \\    pub fn cloneValue(v: anytype) @TypeOf(v.*) {{
            \\        const V = @TypeOf(v.*);
            \\        if (@typeInfo(V) == .@"struct") {{
            \\            if (@hasField(V, "metadata") and @hasDecl(V, "KV") and @hasDecl(V, "deinit")) {{
            \\                return clone(v);
            \\            }}
            \\            if (@hasField(V, "items") and @hasField(V, "capacity") and @hasDecl(V, "appendSlice")) {{
            \\                var out: V = .empty;
            \\                out.appendSlice({0s}.heap.c_allocator, v.items) catch @panic("OOM");
            \\                return out;
            \\            }}
            \\        }}
            \\        return v.*;
            \\    }}
            \\
            \\    pub fn put(m: anytype, key: anytype, val: anytype) void {{
            \\        const Map = @TypeOf(m.*);
            \\        const K = @FieldType(Map.KV, "key");
            \\        const gop = m.getOrPut({0s}.heap.c_allocator, key) catch @panic("OOM");
            \\        if (gop.found_existing) {{
            \\            deinitValue(gop.value_ptr);
            \\        }} else if (K == []const u8) {{
            \\            gop.key_ptr.* = {0s}.heap.c_allocator.dupe(u8, key) catch @panic("OOM");
            \\        }}
            \\        gop.value_ptr.* = val;
            \\    }}
            \\
            \\    pub fn insert(m: anytype, key: anytype, val: anytype) bool {{
            \\        const Map = @TypeOf(m.*);
            \\        const K = @FieldType(Map.KV, "key");
            \\        const V = @FieldType(Map.KV, "value");
            \\        const gop = m.getOrPut({0s}.heap.c_allocator, key) catch @panic("OOM");
            \\        if (!gop.found_existing) {{
            \\            if (K == []const u8) {{
            \\                gop.key_ptr.* = {0s}.heap.c_allocator.dupe(u8, key) catch @panic("OOM");
            \\            }}
            \\            gop.value_ptr.* = val;
            \\            return true;
            \\        }}
            \\        var dropped: V = val;
            \\        deinitValue(&dropped);
            \\        return false;
            \\    }}
            \\
            \\    pub fn getOrPutPtr(m: anytype, key: anytype) *@FieldType(@TypeOf(m.*).KV, "value") {{
            \\        const Map = @TypeOf(m.*);
            \\        const K = @FieldType(Map.KV, "key");
            \\        const V = @FieldType(Map.KV, "value");
            \\        const gop = m.getOrPut({0s}.heap.c_allocator, key) catch @panic("OOM");
            \\        if (!gop.found_existing) {{
            \\            if (K == []const u8) {{
            \\                gop.key_ptr.* = {0s}.heap.c_allocator.dupe(u8, key) catch @panic("OOM");
            \\            }}
            \\            gop.value_ptr.* = zestDefaultInit(V);
            \\        }}
            \\        return gop.value_ptr;
            \\    }}
            \\
            \\    pub fn erase(m: anytype, key: anytype) usize {{
            \\        const Map = @TypeOf(m.*);
            \\        const K = @FieldType(Map.KV, "key");
            \\        if (m.fetchRemove(key)) |kv| {{
            \\            if (K == []const u8) {{
            \\                {0s}.heap.c_allocator.free(kv.key);
            \\            }}
            \\            var v = kv.value;
            \\            deinitValue(&v);
            \\            return 1;
            \\        }}
            \\        return 0;
            \\    }}
            \\
            \\    pub fn clear(m: anytype) void {{
            \\        const Map = @TypeOf(m.*);
            \\        const K = @FieldType(Map.KV, "key");
            \\        var it = m.iterator();
            \\        while (it.next()) |entry| {{
            \\            if (K == []const u8) {{
            \\                {0s}.heap.c_allocator.free(entry.key_ptr.*);
            \\            }}
            \\            deinitValue(entry.value_ptr);
            \\        }}
            \\        m.clearRetainingCapacity();
            \\    }}
            \\
            \\    pub fn clone(src: anytype) @TypeOf(src.*) {{
            \\        const Map = @TypeOf(src.*);
            \\        const K = @FieldType(Map.KV, "key");
            \\        var out: Map = .empty;
            \\        var it = src.iterator();
            \\        while (it.next()) |entry| {{
            \\            const k = if (K == []const u8)
            \\                {0s}.heap.c_allocator.dupe(u8, entry.key_ptr.*) catch @panic("OOM")
            \\            else
            \\                entry.key_ptr.*;
            \\            out.put({0s}.heap.c_allocator, k, cloneValue(entry.value_ptr)) catch @panic("OOM");
            \\        }}
            \\        return out;
            \\    }}
            \\
            \\    pub fn deinit(m: anytype) void {{
            \\        clear(m);
            \\        m.deinit({0s}.heap.c_allocator);
            \\    }}
            \\}};
            \\
            \\
        , .{self.std_alias});
        try dst.appendSlice(self.arena, s);
    }

    /// Lazily emits `zestDefaultInit(comptime T: type) T`, safely value-initializing
    /// any Zig type (including structs holding `std.ArrayListUnmanaged`, nested 0-arg
    /// `init()` structs, non-zero enums, sentinel slices, arrays, and tuples) where
    /// `std.mem.zeroes` would fail to compile.
    fn emitDefaultInitHelper(self: *CppTranslator, dst: *std.ArrayList(u8)) !void {
        try dst.appendSlice(self.arena,
            \\fn zestDefaultInit(comptime T: type) T {
            \\    return switch (@typeInfo(T)) {
            \\        .@"struct" => |si| blk: {
            \\            if (@hasDecl(T, "empty") and @TypeOf(T.empty) == T) break :blk T.empty;
            \\            if (@hasDecl(T, "init")) {
            \\                const fn_info = @typeInfo(@TypeOf(T.init));
            \\                if (fn_info == .@"fn" and fn_info.@"fn".param_types.len == 0) {
            \\                    const ret = fn_info.@"fn".return_type orelse void;
            \\                    if (ret == T) break :blk T.init();
            \\                }
            \\            }
            \\            var val: T = undefined;
            \\            inline for (si.field_names, si.field_types, si.field_attrs) |fname, FType, fattrs| {
            \\                if (fattrs.defaultValue(FType)) |dv| {
            \\                    @field(val, fname) = dv;
            \\                } else {
            \\                    @field(val, fname) = zestDefaultInit(FType);
            \\                }
            \\            }
            \\            break :blk val;
            \\        },
            \\        .array => |ai| blk: {
            \\            var a: [ai.len]ai.child = undefined;
            \\            for (&a) |*e| e.* = zestDefaultInit(ai.child);
            \\            break :blk a;
            \\        },
            \\        .@"enum" => |ei| if (ei.field_values.len > 0) @enumFromInt(ei.field_values[0]) else undefined,
            \\        .int => 0,
            \\        .float => 0.0,
            \\        .bool => false,
            \\        .optional => null,
            \\        .pointer => |pi| blk: {
            \\            if (pi.size == .slice) {
            \\                if (pi.sentinel()) |s_val| {
            \\                    const empty_s: [0:s_val]pi.child = .{};
            \\                    break :blk &empty_s;
            \\                }
            \\                break :blk &.{};
            \\            }
            \\            break :blk undefined;
            \\        },
            \\        else => undefined,
            \\    };
            \\}
            \\
            \\
        );
    }

    /// Lazily emits the generic `ZestBasicStr(comptime Elem: type)` helper plus
    /// `zest_str` (`u8` for `std::string`) and/or `zest_wstr` (`i32` for
    /// `std::wstring`), maintaining the trailing-NUL invariant
    /// (`capacity > items.len and items.ptr[items.len] == 0`) so `c_str()` is O(1)
    /// even on `const` refs and copy/move/append/self-append never alias or leak.
    fn emitStringHelper(self: *CppTranslator, dst: *std.ArrayList(u8)) !void {
        const s = self.std_alias;
        const helper = try self.arena.print(
            \\fn ZestBasicStr(comptime Elem: type) type {{
            \\    return struct {{
            \\        const List = {s}.ArrayListUnmanaged(Elem);
            \\        const empty_cstr = [_:0]Elem{{}};
            \\
            \\        fn writeNul(buf: *List) void {{
            \\            if (buf.capacity > buf.items.len) {{
            \\                buf.items.ptr[buf.items.len] = 0;
            \\            }}
            \\        }}
            \\
            \\        pub fn asSlice(val: anytype) []const Elem {{
            \\            const T = @TypeOf(val);
            \\            return switch (@typeInfo(T)) {{
            \\                .optional => if (val) |p| asSlice(p) else &.{{}},
            \\                .pointer => |p| switch (p.size) {{
            \\                    .slice => val,
            \\                    .one => switch (@typeInfo(p.child)) {{
            \\                        .array => {s}.mem.sliceTo(val, 0),
            \\                        else => if (@typeInfo(p.child) == .@"struct" and @hasField(p.child, "items")) val.items else @compileError("expected string source"),
            \\                    }},
            \\                    .many, .c => blk: {{
            \\                        if (p.size == .c and val == null) break :blk &.{{}};
            \\                        break :blk if (p.sentinel_ptr != null) {s}.mem.span(val) else {s}.mem.sliceTo(val, 0);
            \\                    }},
            \\                }},
            \\                .@"struct" => if (@hasField(T, "items")) val.items else @compileError("expected string source"),
            \\                else => @compileError("expected string source"),
            \\            }};
            \\        }}
            \\
            \\        pub const asBytes = asSlice;
            \\
            \\        pub fn fromSlice(slice: []const Elem) List {{
            \\            var buf: List = .empty;
            \\            if (slice.len == 0) return buf;
            \\            if (@inComptime()) {{
            \\                buf.items = @constCast(slice);
            \\                return buf;
            \\            }}
            \\            buf.ensureTotalCapacity({s}.heap.c_allocator, slice.len + 1) catch @panic("OOM");
            \\            buf.appendSliceAssumeCapacity(slice);
            \\            buf.items.ptr[buf.items.len] = 0;
            \\            return buf;
            \\        }}
            \\
            \\        pub fn fromCStr(cs: anytype) List {{
            \\            return fromSlice(asSlice(cs));
            \\        }}
            \\
            \\        pub fn fromFill(count: usize, ch: Elem) List {{
            \\            var buf: List = .empty;
            \\            if (count == 0) return buf;
            \\            buf.ensureTotalCapacity({s}.heap.c_allocator, count + 1) catch @panic("OOM");
            \\            buf.resize({s}.heap.c_allocator, count) catch @panic("OOM");
            \\            @memset(buf.items, ch);
            \\            buf.items.ptr[buf.items.len] = 0;
            \\            return buf;
            \\        }}
            \\
            \\        pub fn assignSlice(dst: *List, slice: []const Elem) void {{
            \\            if (dst.items.ptr == slice.ptr and dst.items.len == slice.len) return;
            \\            if (dst.capacity > 0 and slice.len > 0) {{
            \\                const dst_start = @intFromPtr(dst.items.ptr);
            \\                const dst_end = dst_start + dst.capacity * @sizeOf(Elem);
            \\                const src_start = @intFromPtr(slice.ptr);
            \\                if (src_start >= dst_start and src_start < dst_end) {{
            \\                    const fresh = fromSlice(slice);
            \\                    dst.deinit({s}.heap.c_allocator);
            \\                    dst.* = fresh;
            \\                    return;
            \\                }}
            \\            }}
            \\            dst.clearRetainingCapacity();
            \\            if (slice.len == 0) {{
            \\                writeNul(dst);
            \\                return;
            \\            }}
            \\            dst.ensureTotalCapacity({s}.heap.c_allocator, slice.len + 1) catch @panic("OOM");
            \\            dst.appendSliceAssumeCapacity(slice);
            \\            dst.items.ptr[dst.items.len] = 0;
            \\        }}
            \\
            \\        pub fn assignCStr(dst: *List, cs: anytype) void {{
            \\            assignSlice(dst, asSlice(cs));
            \\        }}
            \\
            \\        pub fn assignCopy(dst: *List, src: *const List) void {{
            \\            if (dst == src) return;
            \\            assignSlice(dst, src.items);
            \\        }}
            \\
            \\        pub fn appendSlice(dst: *List, slice: []const Elem) void {{
            \\            if (slice.len == 0) return;
            \\            const new_len = dst.items.len + slice.len;
            \\            if (dst.capacity > 0) {{
            \\                const dst_start = @intFromPtr(dst.items.ptr);
            \\                const dst_end = dst_start + dst.capacity * @sizeOf(Elem);
            \\                const src_start = @intFromPtr(slice.ptr);
            \\                if (src_start >= dst_start and src_start < dst_end) {{
            \\                    const off = (src_start - dst_start) / @sizeOf(Elem);
            \\                    dst.ensureTotalCapacity({s}.heap.c_allocator, new_len + 1) catch @panic("OOM");
            \\                    dst.appendSliceAssumeCapacity(dst.items.ptr[off .. off + slice.len]);
            \\                    dst.items.ptr[dst.items.len] = 0;
            \\                    return;
            \\                }}
            \\            }}
            \\            dst.ensureTotalCapacity({s}.heap.c_allocator, new_len + 1) catch @panic("OOM");
            \\            dst.appendSliceAssumeCapacity(slice);
            \\            dst.items.ptr[dst.items.len] = 0;
            \\        }}
            \\
            \\        pub fn append(dst: *List, val: anytype) void {{
            \\            appendSlice(dst, asSlice(val));
            \\        }}
            \\
            \\        pub fn appendFill(dst: *List, count: usize, ch: Elem) void {{
            \\            if (count == 0) return;
            \\            const old_len = dst.items.len;
            \\            dst.ensureTotalCapacity({s}.heap.c_allocator, old_len + count + 1) catch @panic("OOM");
            \\            dst.resize({s}.heap.c_allocator, old_len + count) catch @panic("OOM");
            \\            @memset(dst.items[old_len..], ch);
            \\            dst.items.ptr[dst.items.len] = 0;
            \\        }}
            \\
            \\        pub fn concat(a: anytype, b: anytype) List {{
            \\            const TA = @TypeOf(a);
            \\            const TB = @TypeOf(b);
            \\            const a_single = comptime (TA == Elem or TA == comptime_int);
            \\            const b_single = comptime (TB == Elem or TB == comptime_int);
            \\            const a_buf = if (a_single) [_]Elem{{@as(Elem, a)}} else {{}};
            \\            const b_buf = if (b_single) [_]Elem{{@as(Elem, b)}} else {{}};
            \\            const sa: []const Elem = if (a_single) a_buf[0..] else asSlice(a);
            \\            const sb: []const Elem = if (b_single) b_buf[0..] else asSlice(b);
            \\            const total = sa.len + sb.len;
            \\            var buf: List = .empty;
            \\            if (total == 0) return buf;
            \\            buf.ensureTotalCapacity({s}.heap.c_allocator, total + 1) catch @panic("OOM");
            \\            buf.appendSliceAssumeCapacity(sa);
            \\            buf.appendSliceAssumeCapacity(sb);
            \\            buf.items.ptr[buf.items.len] = 0;
            \\            return buf;
            \\        }}
            \\
            \\        pub fn resize(dst: *List, new_len: usize, fill: Elem) void {{
            \\            const old_len = dst.items.len;
            \\            if (new_len > 0) {{
            \\                dst.ensureTotalCapacity({s}.heap.c_allocator, new_len + 1) catch @panic("OOM");
            \\            }}
            \\            dst.resize({s}.heap.c_allocator, new_len) catch @panic("OOM");
            \\            if (new_len > old_len) @memset(dst.items[old_len..], fill);
            \\            writeNul(dst);
            \\        }}
            \\
            \\        pub fn pushBack(dst: *List, ch: Elem) void {{
            \\            dst.ensureTotalCapacity({s}.heap.c_allocator, dst.items.len + 2) catch @panic("OOM");
            \\            dst.appendAssumeCapacity(ch);
            \\            dst.items.ptr[dst.items.len] = 0;
            \\        }}
            \\
            \\        pub fn popBack(dst: *List) void {{
            \\            _ = dst.pop();
            \\            writeNul(dst);
            \\        }}
            \\
            \\        pub fn reserve(dst: *List, new_cap: usize) void {{
            \\            if (new_cap > 0) {{
            \\                dst.ensureTotalCapacity({s}.heap.c_allocator, new_cap + 1) catch @panic("OOM");
            \\            }}
            \\            writeNul(dst);
            \\        }}
            \\
            \\        pub fn clear(dst: *List) void {{
            \\            dst.clearRetainingCapacity();
            \\            writeNul(dst);
            \\        }}
            \\
            \\        pub fn cStr(buf: anytype) [*:0]const Elem {{
            \\            if (buf.items.len == 0) return &empty_cstr;
            \\            if (buf.capacity > buf.items.len and buf.items.ptr[buf.items.len] == 0) {{
            \\                return @ptrCast(buf.items.ptr);
            \\            }}
            \\            const T = @TypeOf(buf);
            \\            if (comptime @typeInfo(T) == .pointer and !@typeInfo(T).pointer.attrs.@"const") {{
            \\                buf.ensureTotalCapacity({s}.heap.c_allocator, buf.items.len + 1) catch @panic("OOM");
            \\                buf.items.ptr[buf.items.len] = 0;
            \\                return @ptrCast(buf.items.ptr);
            \\            }}
            \\            @panic("std::basic_string buffer missing trailing NUL");
            \\        }}
            \\    }};
            \\}}
            \\
        , .{ s, s, s, s, s, s, s, s, s, s, s, s, s, s, s, s, s, s, s });
        try dst.appendSlice(self.arena, helper);
        if (self.uses_string_helpers) {
            try dst.appendSlice(self.arena, "const zest_str = ZestBasicStr(u8);\n");
        }
        if (self.uses_wstring_helpers) {
            try dst.appendSlice(self.arena, "const zest_wstr = ZestBasicStr(i32);\n");
        }
        try dst.appendSlice(self.arena, "\n");
    }

    /// Lazily emits a compact, zero-allocation `comptime` GMock matcher and
    /// `TEST_F`/`TEST_P` fixture runner namespace (`zest_gmock`). Emitted ONLY
    /// when translated code uses `EXPECT_THAT`, GMock matchers, `EXPECT_STREQ`,
    /// `TEST_F`, or `TEST_P`.
    fn emitGmockHelper(self: *CppTranslator, dst: *std.ArrayList(u8)) !void {
        const s = self.std_alias;
        const helper = try self.arena.print(
            \\const zest_gmock = struct {{
            \\    pub fn expectThat(actual: anytype, matcher: anytype) !void {{
            \\        try {s}.testing.expect(matcher.matches(actual));
            \\    }}
            \\
            \\    pub fn expectStrEq(a: anytype, b: anytype) !void {{
            \\        const sa = asConstBytesPtr(&a);
            \\        const sb = asConstBytesPtr(&b);
            \\        if (sa == null and sb == null) return;
            \\        if (sa == null or sb == null) return error.TestExpectedEqual;
            \\        try {s}.testing.expectEqualStrings(sa.?, sb.?);
            \\    }}
            \\
            \\    pub fn expectStrNe(a: anytype, b: anytype) !void {{
            \\        const sa = asConstBytesPtr(&a);
            \\        const sb = asConstBytesPtr(&b);
            \\        if (sa == null and sb == null) return error.TestUnexpectedResult;
            \\        if (sa == null or sb == null) return;
            \\        try {s}.testing.expect(!{s}.mem.eql(u8, sa.?, sb.?));
            \\    }}
            \\
            \\    fn isMatcherType(comptime T: type) bool {{
            \\        return @typeInfo(T) == .@"struct" and @hasDecl(T, "matches");
            \\    }}
            \\
            \\    fn isContainerType(comptime T: type) bool {{
            \\        return switch (@typeInfo(T)) {{
            \\            .array => true,
            \\            .pointer => |p| switch (p.size) {{
            \\                .slice => true,
            \\                .one => @typeInfo(p.child) == .array or (@typeInfo(p.child) == .@"struct" and @hasField(p.child, "items")),
            \\                else => false,
            \\            }},
            \\            .@"struct" => @hasField(T, "items"),
            \\            else => false,
            \\        }};
            \\    }}
            \\
            \\    fn containerLen(val: anytype) usize {{
            \\        const T = @TypeOf(val);
            \\        return switch (@typeInfo(T)) {{
            \\            .array => |a| a.len,
            \\            .pointer => |p| switch (p.size) {{
            \\                .slice => val.len,
            \\                .one => switch (@typeInfo(p.child)) {{
            \\                    .array => |a| a.len,
            \\                    else => if (@hasField(p.child, "items")) val.items.len else @compileError("unsupported container"),
            \\                }},
            \\                else => @compileError("unsupported pointer container"),
            \\            }},
            \\            .@"struct" => if (@hasField(T, "items")) val.items.len else @compileError("unsupported struct container"),
            \\            else => @compileError("unsupported container type"),
            \\        }};
            \\    }}
            \\
            \\    fn containerAt(val: anytype, idx: usize) containerElem(@TypeOf(val)) {{
            \\        const T = @TypeOf(val);
            \\        return switch (@typeInfo(T)) {{
            \\            .array => val[idx],
            \\            .pointer => |p| switch (p.size) {{
            \\                .slice => val[idx],
            \\                .one => switch (@typeInfo(p.child)) {{
            \\                    .array => val[idx],
            \\                    else => val.items[idx],
            \\                }},
            \\                else => unreachable,
            \\            }},
            \\            .@"struct" => val.items[idx],
            \\            else => unreachable,
            \\        }};
            \\    }}
            \\
            \\    fn containerElem(comptime T: type) type {{
            \\        return switch (@typeInfo(T)) {{
            \\            .array => |a| a.child,
            \\            .pointer => |p| switch (p.size) {{
            \\                .slice => p.child,
            \\                .one => switch (@typeInfo(p.child)) {{
            \\                    .array => |a| a.child,
            \\                    else => @typeInfo(@FieldType(p.child, "items")).pointer.child,
            \\                }},
            \\                else => @compileError("unsupported pointer container"),
            \\            }},
            \\            .@"struct" => @typeInfo(@FieldType(T, "items")).pointer.child,
            \\            else => @compileError("unsupported container type"),
            \\        }};
            \\    }}
            \\
            \\    /// Borrows a byte slice view from a caller-owned pointer `&val` so
            \\    /// stack arrays `[N]u8` never return a dangling local stack slice,
            \\    /// and nullable C-strings (`?[*:0]const u8`) return `null` cleanly.
            \\    fn asConstBytesPtr(val_ptr: anytype) ?[]const u8 {{
            \\        const T = @TypeOf(val_ptr.*);
            \\        return switch (@typeInfo(T)) {{
            \\            .optional => if (val_ptr.*) |inner| asConstBytesPtr(&inner) else null,
            \\            .pointer => |p| switch (p.size) {{
            \\                .slice => val_ptr.*,
            \\                .one => switch (@typeInfo(p.child)) {{
            \\                    .array => val_ptr.*[0..],
            \\                    else => @compileError("expected byte slice"),
            \\                }},
            \\                .c, .many => {s}.mem.span(val_ptr.*),
            \\            }},
            \\            .array => val_ptr[0..],
            \\            .@"struct" => if (@hasField(T, "items")) val_ptr.items else @compileError("expected byte slice"),
            \\            else => @compileError("expected byte slice"),
            \\        }};
            \\    }}
            \\
            \\    fn isNumericType(comptime T: type) bool {{
            \\        return switch (@typeInfo(T)) {{
            \\            .int, .comptime_int, .float, .comptime_float => true,
            \\            else => false,
            \\        }};
            \\    }}
            \\
            \\    /// IEEE-754 safe numeric comparison: returns `null` when either operand
            \\    /// is `NaN` so `Eq`/`Lt`/`Le`/`Gt`/`Ge` evaluate to `false` and `Ne` to `true`.
            \\    fn cmpOrder(a: anytype, b: anytype) ?{s}.math.Order {{
            \\        const A = @TypeOf(a);
            \\        const B = @TypeOf(b);
            \\        if (comptime (@typeInfo(A) == .float or @typeInfo(A) == .comptime_float or
            \\            @typeInfo(B) == .float or @typeInfo(B) == .comptime_float))
            \\        {{
            \\            const af: f64 = if (@typeInfo(A) == .int or @typeInfo(A) == .comptime_int) @floatFromInt(a) else @floatCast(a);
            \\            const bf: f64 = if (@typeInfo(B) == .int or @typeInfo(B) == .comptime_int) @floatFromInt(b) else @floatCast(b);
            \\            if ({s}.math.isNan(af) or {s}.math.isNan(bf)) return null;
            \\            return {s}.math.order(af, bf);
            \\        }}
            \\        const ai: i128 = @intCast(a);
            \\        const bi: i128 = @intCast(b);
            \\        return {s}.math.order(ai, bi);
            \\    }}
            \\
            \\    fn valueEql(actual: anytype, expected: anytype) bool {{
            \\        const E = @TypeOf(expected);
            \\        if (comptime isMatcherType(E)) return expected.matches(actual);
            \\        const A = @TypeOf(actual);
            \\        if (comptime isNumericType(A) and isNumericType(E)) {{
            \\            return cmpOrder(actual, expected) == .eq;
            \\        }}
            \\        if (comptime isContainerType(A) and isContainerType(E)) {{
            \\            const n = containerLen(actual);
            \\            if (n != containerLen(expected)) return false;
            \\            for (0..n) |i| {{
            \\                if (!valueEql(containerAt(actual, i), containerAt(expected, i))) return false;
            \\            }}
            \\            return true;
            \\        }}
            \\        return {s}.meta.eql(actual, expected);
            \\    }}
            \\
            \\    pub fn ElementsAre(expected: anytype) ElementsAreMatcher(@TypeOf(expected)) {{
            \\        return .{{ .expected = expected }};
            \\    }}
            \\    fn ElementsAreMatcher(comptime TupleT: type) type {{
            \\        return struct {{
            \\            expected: TupleT,
            \\            pub fn matches(self: @This(), actual: anytype) bool {{
            \\                const field_names = @typeInfo(TupleT).@"struct".field_names;
            \\                if (containerLen(actual) != field_names.len) return false;
            \\                inline for (field_names, 0..) |fname, i| {{
            \\                    if (!valueEql(containerAt(actual, i), @field(self.expected, fname))) return false;
            \\                }}
            \\                return true;
            \\            }}
            \\        }};
            \\    }}
            \\
            \\    pub fn ElementsAreArray(expected: anytype) ElementsAreArrayMatcher(@TypeOf(expected)) {{
            \\        return .{{ .expected = expected }};
            \\    }}
            \\    fn ElementsAreArrayMatcher(comptime ArrT: type) type {{
            \\        return struct {{
            \\            expected: ArrT,
            \\            pub fn matches(self: @This(), actual: anytype) bool {{
            \\                const n = containerLen(self.expected);
            \\                if (containerLen(actual) != n) return false;
            \\                for (0..n) |i| {{
            \\                    if (!valueEql(containerAt(actual, i), containerAt(self.expected, i))) return false;
            \\                }}
            \\                return true;
            \\            }}
            \\        }};
            \\    }}
            \\
            \\    pub fn AllOf(matchers: anytype) AllOfMatcher(@TypeOf(matchers)) {{
            \\        return .{{ .matchers = matchers }};
            \\    }}
            \\    fn AllOfMatcher(comptime TupleT: type) type {{
            \\        return struct {{
            \\            matchers: TupleT,
            \\            pub fn matches(self: @This(), actual: anytype) bool {{
            \\                inline for (@typeInfo(TupleT).@"struct".field_names) |fname| {{
            \\                    if (!@field(self.matchers, fname).matches(actual)) return false;
            \\                }}
            \\                return true;
            \\            }}
            \\        }};
            \\    }}
            \\
            \\    pub fn AnyOf(matchers: anytype) AnyOfMatcher(@TypeOf(matchers)) {{
            \\        return .{{ .matchers = matchers }};
            \\    }}
            \\    fn AnyOfMatcher(comptime TupleT: type) type {{
            \\        return struct {{
            \\            matchers: TupleT,
            \\            pub fn matches(self: @This(), actual: anytype) bool {{
            \\                inline for (@typeInfo(TupleT).@"struct".field_names) |fname| {{
            \\                    if (@field(self.matchers, fname).matches(actual)) return true;
            \\                }}
            \\                return false;
            \\            }}
            \\        }};
            \\    }}
            \\
            \\    pub fn Not(inner: anytype) NotMatcher(@TypeOf(inner)) {{
            \\        return .{{ .inner = inner }};
            \\    }}
            \\    fn NotMatcher(comptime InnerT: type) type {{
            \\        return struct {{
            \\            inner: InnerT,
            \\            pub fn matches(self: @This(), actual: anytype) bool {{
            \\                return !self.inner.matches(actual);
            \\            }}
            \\        }};
            \\    }}
            \\
            \\    pub fn Eq(expected: anytype) CmpMatcher(@TypeOf(expected), .eq) {{
            \\        return .{{ .expected = expected }};
            \\    }}
            \\    pub fn Ne(expected: anytype) CmpMatcher(@TypeOf(expected), .ne) {{
            \\        return .{{ .expected = expected }};
            \\    }}
            \\    pub fn Gt(expected: anytype) CmpMatcher(@TypeOf(expected), .gt) {{
            \\        return .{{ .expected = expected }};
            \\    }}
            \\    pub fn Ge(expected: anytype) CmpMatcher(@TypeOf(expected), .ge) {{
            \\        return .{{ .expected = expected }};
            \\    }}
            \\    pub fn Lt(expected: anytype) CmpMatcher(@TypeOf(expected), .lt) {{
            \\        return .{{ .expected = expected }};
            \\    }}
            \\    pub fn Le(expected: anytype) CmpMatcher(@TypeOf(expected), .le) {{
            \\        return .{{ .expected = expected }};
            \\    }}
            \\    fn CmpMatcher(comptime T: type, comptime op: enum {{ eq, ne, gt, ge, lt, le }}) type {{
            \\        return struct {{
            \\            expected: T,
            \\            pub fn matches(self: @This(), actual: anytype) bool {{
            \\                return switch (op) {{
            \\                    .eq => valueEql(actual, self.expected),
            \\                    .ne => !valueEql(actual, self.expected),
            \\                    .gt => cmpOrder(actual, self.expected) == .gt,
            \\                    .ge => if (cmpOrder(actual, self.expected)) |o| o != .lt else false,
            \\                    .lt => cmpOrder(actual, self.expected) == .lt,
            \\                    .le => if (cmpOrder(actual, self.expected)) |o| o != .gt else false,
            \\                }};
            \\            }}
            \\        }};
            \\    }}
            \\
            \\    pub fn IsEmpty() IsEmptyMatcher {{
            \\        return .{{}};
            \\    }}
            \\    const IsEmptyMatcher = struct {{
            \\        pub fn matches(_: @This(), actual: anytype) bool {{
            \\            return containerLen(actual) == 0;
            \\        }}
            \\    }};
            \\
            \\    pub fn SizeIs(expected: anytype) SizeIsMatcher(@TypeOf(expected)) {{
            \\        return .{{ .expected = expected }};
            \\    }}
            \\    fn SizeIsMatcher(comptime T: type) type {{
            \\        return struct {{
            \\            expected: T,
            \\            pub fn matches(self: @This(), actual: anytype) bool {{
            \\                return valueEql(containerLen(actual), self.expected);
            \\            }}
            \\        }};
            \\    }}
            \\
            \\    pub fn HasSubstr(needle: anytype) HasSubstrMatcher(@TypeOf(needle)) {{
            \\        return .{{ .needle = needle }};
            \\    }}
            \\    fn HasSubstrMatcher(comptime NeedleT: type) type {{
            \\        return struct {{
            \\            needle: NeedleT,
            \\            pub fn matches(self: @This(), actual: anytype) bool {{
            \\                const hay = asConstBytesPtr(&actual) orelse return false;
            \\                const ndl = asConstBytesPtr(&self.needle) orelse return false;
            \\                return {s}.mem.find(u8, hay, ndl) != null;
            \\            }}
            \\        }};
            \\    }}
            \\
            \\    pub fn Optional(inner: anytype) OptionalMatcher(@TypeOf(inner)) {{
            \\        return .{{ .inner = inner }};
            \\    }}
            \\    fn OptionalMatcher(comptime InnerT: type) type {{
            \\        return struct {{
            \\            inner: InnerT,
            \\            pub fn matches(self: @This(), actual: anytype) bool {{
            \\                const v = actual orelse return false;
            \\                return valueEql(v, self.inner);
            \\            }}
            \\        }};
            \\    }}
            \\
            \\    fn initFixture(comptime Fixture: type) Fixture {{
            \\        return zestDefaultInit(Fixture);
            \\    }}
            \\
            \\    fn callFixtureHook(f: anytype, comptime hook_name: []const u8) anyerror!void {{
            \\        const T = @TypeOf(f.*);
            \\        const FnT = @TypeOf(@field(T, hook_name));
            \\        const ret_ty = @typeInfo(FnT).@"fn".return_type orelse void;
            \\        if (comptime @typeInfo(ret_ty) == .error_union) {{
            \\            try @field(T, hook_name)(f);
            \\        }} else {{
            \\            @field(T, hook_name)(f);
            \\        }}
            \\    }}
            \\
            \\    fn callFixtureHookNoErr(f: anytype, comptime hook_name: []const u8) void {{
            \\        const T = @TypeOf(f.*);
            \\        const FnT = @TypeOf(@field(T, hook_name));
            \\        const ret_ty = @typeInfo(FnT).@"fn".return_type orelse void;
            \\        if (comptime @typeInfo(ret_ty) == .error_union) {{
            \\            @field(T, hook_name)(f) catch {{}};
            \\        }} else {{
            \\            @field(T, hook_name)(f);
            \\        }}
            \\    }}
            \\
            \\    pub fn runFixture(comptime Fixture: type, comptime body: fn (*Fixture) anyerror!void) !void {{
            \\        var f: Fixture = initFixture(Fixture);
            \\        defer if (@hasDecl(Fixture, "deinit")) f.deinit();
            \\        if (@hasDecl(Fixture, "SetUp")) try callFixtureHook(&f, "SetUp");
            \\        var torn_down = false;
            \\        defer if (!torn_down and @hasDecl(Fixture, "TearDown")) callFixtureHookNoErr(&f, "TearDown");
            \\        try body(&f);
            \\        if (@hasDecl(Fixture, "TearDown")) {{
            \\            torn_down = true;
            \\            try callFixtureHook(&f, "TearDown");
            \\        }}
            \\    }}
            \\
            \\    pub fn runParamFixture(comptime Fixture: type, param: anytype, comptime body: fn (*Fixture) anyerror!void) !void {{
            \\        var f: Fixture = initFixture(Fixture);
            \\        defer if (@hasDecl(Fixture, "deinit")) f.deinit();
            \\        f.__zest_param_ = param;
            \\        if (@hasDecl(Fixture, "SetUp")) try callFixtureHook(&f, "SetUp");
            \\        var torn_down = false;
            \\        defer if (!torn_down and @hasDecl(Fixture, "TearDown")) callFixtureHookNoErr(&f, "TearDown");
            \\        try body(&f);
            \\        if (@hasDecl(Fixture, "TearDown")) {{
            \\            torn_down = true;
            \\            try callFixtureHook(&f, "TearDown");
            \\        }}
            \\    }}
            \\}};
            \\
            \\
        , .{ s, s, s, s, s, s, s, s, s, s, s, s });
        try dst.appendSlice(self.arena, helper);
    }

    /// Emits minimal `extern "c"` declarations plus demand-driven external header
    /// declarations (exact typedefs, evaluated enum constants, `opaque {}` vs
    /// sized `extern struct {}` records/bases, generic template stubs, external
    /// C++ functions, and recursive external namespace containers) ONLY for
    /// symbols transitively referenced by user code.
    ///
    /// Two-phase architecture (prevents stale `opaque {}` and duplicate containers):
    /// 1. **Phase 1 (Bounded Fixpoint Discovery):** Walks `auto_extern_vars_list`,
    ///    `auto_extern_fns_list`, and up to 8 rounds of `demanded_ext_list` so
    ///    every transitive typedef target, `cpp_func` return type, and
    ///    `.pointer_type` -> `.value_type` upgrade settles BEFORE anything is rendered.
    /// 2. **Phase 2 (Final Rendering + Container Merging):** Records every prefix
    ///    path that has nested children (e.g. `ExtPath` when `ExtPath.Point` is
    ///    demanded, `cv.Mat` when `cv.Mat.MSize` is demanded) and merges the
    ///    record type and its nested members into ONE `pub const X = extern struct { ... };`.
    fn emitAutoExterns(self: *CppTranslator, dst: *std.ArrayList(u8)) !void {
        const has_any = self.opaque_c_types_list.items.len > 0 or
            self.auto_extern_vars_list.items.len > 0 or
            self.auto_extern_fns_list.items.len > 0 or
            self.demanded_ext_list.items.len > 0;
        if (!has_any) return;

        const prev_in_auto = self.in_auto_extern_emit;
        self.in_auto_extern_emit = true;
        defer self.in_auto_extern_emit = prev_in_auto;

        // Phase 1a: Pre-scan `auto_extern_vars` and `auto_extern_fns` signatures
        // to queue any demanded/opaque external types they reference.
        var discard_buf: std.ArrayList(u8) = .empty;
        for (self.auto_extern_vars_list.items) |v| {
            _ = try self.translateExternType(v.qual_type);
        }
        for (self.auto_extern_fns_list.items) |f| {
            discard_buf.clearRetainingCapacity();
            try self.emitAutoExternFnSig(&discard_buf, f);
        }

        // Phase 1b: Bounded 8-round fixpoint discovery over `demanded_ext_list`.
        // Re-scans newly queued entries AND any entry upgraded from `.pointer_type`
        // to `.value_type` so multi-hop typedef chains (`Val*` -> `typedef Val A1;`
        // -> `typedef A1 A2; A2 v;`) propagate `.value_type` all the way to `Val`
        // before Phase 2 renders any declarations.
        var scanned_kinds: std.ArrayList(ExternalDemandKind) = .empty;
        var round: usize = 0;
        while (round < 8) : (round += 1) {
            const prev_len = self.demanded_ext_list.items.len;
            const prev_upgrades = self.demanded_ext_upgrade_count;
            var idx: usize = 0;
            while (idx < prev_len) : (idx += 1) {
                const item = self.demanded_ext_list.items[idx];
                if (idx < scanned_kinds.items.len and scanned_kinds.items[idx] == item.kind) {
                    continue;
                }
                if (idx < scanned_kinds.items.len) {
                    scanned_kinds.items[idx] = item.kind;
                } else {
                    try scanned_kinds.append(self.arena, item.kind);
                }
                if (item.emit_path.len == 0) continue;
                const dot_pos = std.mem.findScalarLast(u8, item.emit_path, '.');
                const ns_prefix_dot = if (dot_pos) |dp| item.emit_path[0..dp] else "";
                const leaf_name = if (dot_pos) |dp| item.emit_path[dp + 1 ..] else item.emit_path;
                if (leaf_name.len == 0 or !isSimpleIdent(leaf_name)) continue;
                _ = try self.renderDemandedExternal(item, leaf_name, ns_prefix_dot);
            }
            if (self.demanded_ext_list.items.len == prev_len and
                self.demanded_ext_upgrade_count == prev_upgrades)
            {
                break;
            }
        }

        // Collect all prefix paths that own nested external children (e.g.
        // `"ExtPath"` for `"ExtPath.Point"`, `"cv"` and `"cv.Mat"` for `"cv.Mat.MSize"`)
        // so we emit ONE merged `extern struct` container instead of colliding
        // a standalone leaf decl with a container decl of the same name.
        var container_paths: std.StringHashMapUnmanaged(void) = .empty;
        for (self.demanded_ext_list.items) |item| {
            var p = item.emit_path;
            while (std.mem.findScalarLast(u8, p, '.')) |dp| {
                const prefix = p[0..dp];
                if (prefix.len == 0) break;
                try container_paths.put(self.arena, prefix, {});
                p = prefix;
            }
        }

        // Phase 2a: Render `extern "c"` vars and functions NOW that all transitive
        // typedefs and opaque/value upgrades have settled (so `isOpaqueExternalType`
        // sees `MyFile -> OpaqueFileImpl` and keeps `?*MyFile` instead of `[*c]MyFile`).
        var extern_decls_buf: std.ArrayList(u8) = .empty;
        for (self.auto_extern_vars_list.items) |v| {
            const zig_ty = try self.translateExternType(v.qual_type);
            const line = try self.arena.print("extern \"c\" var {s}: {s};\n", .{ try escapeZigIdent(self.arena, v.name), zig_ty });
            try extern_decls_buf.appendSlice(self.arena, line);
        }
        for (self.auto_extern_fns_list.items) |f| {
            try self.emitAutoExternFnSig(&extern_decls_buf, f);
        }

        // Phase 2b: Render all settled demanded externals into root decls,
        // user-namespace splices, or merged `NsExtNode` containers.
        const NsExtNode = struct {
            name: []const u8,
            children: std.ArrayList(*@This()) = .empty,
            decls: std.ArrayList([]const u8) = .empty,
        };
        var root_ext_decls: std.ArrayList([]const u8) = .empty;
        var root_ns_nodes: std.ArrayList(*NsExtNode) = .empty;
        var emitted_keys: std.StringHashMapUnmanaged(void) = .empty;
        var fg_it = self.top_level_global_names.keyIterator();
        while (fg_it.next()) |k| {
            try emitted_keys.put(self.arena, k.*, {});
        }
        var afn_it = self.auto_extern_fns_seen.keyIterator();
        while (afn_it.next()) |k| {
            try emitted_keys.put(self.arena, k.*, {});
        }
        var avar_it = self.auto_extern_vars_seen.keyIterator();
        while (avar_it.next()) |k| {
            try emitted_keys.put(self.arena, k.*, {});
        }

        for (self.demanded_ext_list.items) |item| {
            if (item.emit_path.len == 0) continue;
            if (emitted_keys.contains(item.emit_path)) continue;
            // If this path also owns nested external children (`ExtPath` + `ExtPath.Point`,
            // `cv.Mat` + `cv.Mat.MSize`), skip the standalone leaf decl — `NsExtNode`
            // emits it once as `pub const ExtPath = extern struct { pub const Point = ...; };`.
            if (container_paths.contains(item.emit_path)) continue;

            const dot_pos = std.mem.findScalarLast(u8, item.emit_path, '.');
            const ns_prefix_dot = if (dot_pos) |dp| item.emit_path[0..dp] else "";
            const leaf_name = if (dot_pos) |dp| item.emit_path[dp + 1 ..] else item.emit_path;
            if (leaf_name.len == 0 or !isSimpleIdent(leaf_name)) continue;

            const root_seg = if (ns_prefix_dot.len > 0)
                ns_prefix_dot[0 .. std.mem.findScalar(u8, ns_prefix_dot, '.') orelse ns_prefix_dot.len]
            else
                leaf_name;

            const splice_into_user_ns = ns_prefix_dot.len > 0 and
                std.mem.findScalar(u8, ns_prefix_dot, '.') == null and
                self.user_ns_names.contains(root_seg);
            if (splice_into_user_ns) {
                if (self.user_ns_decl_names.get(root_seg)) |ns_set| {
                    if (ns_set.contains(leaf_name)) continue;
                }
            } else if (ns_prefix_dot.len > 0 and
                self.top_level_global_names.contains(root_seg) and
                !self.user_ns_names.contains(root_seg))
            {
                continue;
            }

            try emitted_keys.put(self.arena, item.emit_path, {});

            const rendered = (try self.renderDemandedExternal(item, leaf_name, ns_prefix_dot)) orelse continue;

            if (splice_into_user_ns) {
                const gop = try self.ns_inject_snippets.getOrPut(self.arena, root_seg);
                if (!gop.found_existing) gop.value_ptr.* = .empty;
                try gop.value_ptr.append(self.arena, rendered);
            } else if (ns_prefix_dot.len == 0) {
                try root_ext_decls.append(self.arena, rendered);
            } else {
                var cur_list = &root_ns_nodes;
                var cur_node: ?*NsExtNode = null;
                var seg_it = std.mem.splitScalar(u8, ns_prefix_dot, '.');
                while (seg_it.next()) |seg| {
                    if (seg.len == 0) continue;
                    var found: ?*NsExtNode = null;
                    for (cur_list.items) |n| {
                        if (std.mem.eql(u8, n.name, seg)) {
                            found = n;
                            break;
                        }
                    }
                    if (found == null) {
                        const created = try self.arena.create(NsExtNode);
                        created.* = .{ .name = seg };
                        try cur_list.append(self.arena, created);
                        found = created;
                    }
                    cur_node = found;
                    cur_list = &found.?.children;
                }
                if (cur_node) |leaf_ns| {
                    try leaf_ns.decls.append(self.arena, rendered);
                }
            }
        }

        // Emit `opaque_c_types_list` entries not already emitted via `demanded_ext_list`
        // or merged into a container node.
        for (self.opaque_c_types_list.items) |tname| {
            if (emitted_keys.contains(tname) or container_paths.contains(tname)) continue;
            try emitted_keys.put(self.arena, tname, {});
            const line = try self.arena.print("pub const {s} = opaque {{}};\n", .{try escapeZigIdent(self.arena, tname)});
            try dst.appendSlice(self.arena, line);
        }
        for (root_ext_decls.items) |decl_src| {
            try dst.appendSlice(self.arena, decl_src);
        }
        // Emit synthesized external namespace / nested-type containers as `extern struct`
        // so containers that also double as record types (`ExtPath`, `cv.Mat`) are
        // valid both by value, behind pointers, and in `extern "c"` prototypes!
        const NsEmitter = struct {
            fn emit(arena: Allocator, out: *std.ArrayList(u8), node: *const NsExtNode, depth: usize) !void {
                for (0..depth) |_| try out.appendSlice(arena, "    ");
                const hdr = try arena.print("pub const {s} = extern struct {{\n", .{try escapeZigIdent(arena, node.name)});
                try out.appendSlice(arena, hdr);
                for (node.decls.items) |d| {
                    var lines = std.mem.splitScalar(u8, d, '\n');
                    while (lines.next()) |ln| {
                        if (ln.len == 0) continue;
                        for (0..depth + 1) |_| try out.appendSlice(arena, "    ");
                        try out.appendSlice(arena, ln);
                        try out.append(arena, '\n');
                    }
                }
                for (node.children.items) |ch| {
                    try emit(arena, out, ch, depth + 1);
                }
                for (0..depth) |_| try out.appendSlice(arena, "    ");
                try out.appendSlice(arena, "};\n");
            }
        };
        for (root_ns_nodes.items) |rn| {
            if (self.user_ns_names.contains(rn.name)) {
                // Multi-level external paths rooted in an existing top-level user
                // namespace (e.g. `cv.Mat.MSize`, `cv.detail.Helper` when the TU
                // opens `namespace cv`) splice their direct children/decls into
                // that namespace instead of emitting a duplicate `pub const cv`.
                const ns_existing = self.user_ns_decl_names.get(rn.name);
                const gop = try self.ns_inject_snippets.getOrPut(self.arena, rn.name);
                if (!gop.found_existing) gop.value_ptr.* = .empty;
                for (rn.decls.items) |d| {
                    try gop.value_ptr.append(self.arena, d);
                }
                for (rn.children.items) |ch| {
                    if (ns_existing) |ns_set| {
                        if (ns_set.contains(ch.name)) continue;
                    }
                    var ch_buf: std.ArrayList(u8) = .empty;
                    try NsEmitter.emit(self.arena, &ch_buf, ch, 0);
                    try gop.value_ptr.append(self.arena, try ch_buf.toOwnedSlice(self.arena));
                }
                continue;
            }
            if (emitted_keys.contains(rn.name)) continue;
            try emitted_keys.put(self.arena, rn.name, {});
            try NsEmitter.emit(self.arena, dst, rn, 0);
        }
        try dst.appendSlice(self.arena, extern_decls_buf.items);
        try dst.append(self.arena, '\n');
    }

    /// Renders a single `DemandedExternal` entry into its Zig declaration string.
    fn renderDemandedExternal(
        self: *CppTranslator,
        item: DemandedExternal,
        leaf_name: []const u8,
        ns_prefix_dot: []const u8,
    ) !?[]const u8 {
        const escaped_leaf = try escapeZigIdent(self.arena, leaf_name);
        switch (item.kind) {
            .enum_const => {
                const val_s = item.enum_val orelse "0";
                const int_ty = inferIntTypeForConstStr(val_s);
                return try self.arena.print("pub const {s}: {s} = {s};\n", .{ escaped_leaf, int_ty, val_s });
            },
            .template_fn => {
                const arity = item.template_arity;
                var buf: std.ArrayList(u8) = .empty;
                try buf.appendSlice(self.arena, try self.arena.print("pub fn {s}(", .{escaped_leaf}));
                for (0..arity) |idx| {
                    if (idx > 0) try buf.appendSlice(self.arena, ", ");
                    try buf.appendSlice(self.arena, try self.arena.print("comptime _P{d}: anytype", .{idx}));
                }
                try buf.appendSlice(self.arena, ") type {\n");
                for (0..arity) |idx| {
                    try buf.appendSlice(self.arena, try self.arena.print("    _ = _P{d};\n", .{idx}));
                }
                try buf.appendSlice(self.arena, "    return extern struct {};\n}\n");
                return try buf.toOwnedSlice(self.arena);
            },
            .cpp_func => {
                const qt = stripNoexcept(item.fn_qt);
                const ret_s = extractReturnType(qt);
                var ret_ty = if (ret_s.len > 0) try self.translateTypeFull(ret_s, false, false, false) else "void";
                // If emitting inside a namespace container (`pub const cv = struct { ... }`)
                // and `ret_ty` is a bare type name ALSO present inside that namespace
                // (e.g. `cv.Mat` while a file-scope `Mat` also exists), qualify as
                // `cv.Mat` so Zig never triggers `error: ambiguous reference`.
                if (ns_prefix_dot.len > 0 and isSimpleIdent(ret_ty)) {
                    const ns_ret = try self.arena.print("{s}.{s}", .{ ns_prefix_dot, ret_ty });
                    if (self.demanded_ext_index.contains(ns_ret)) {
                        ret_ty = ns_ret;
                    }
                }
                var param_count: usize = 0;
                var is_variadic = false;
                if (std.mem.findScalar(u8, qt, '(')) |lp| {
                    if (std.mem.findScalarLast(u8, qt, ')')) |rp| {
                        if (rp > lp) {
                            const params_s = std.mem.trim(u8, qt[lp + 1 .. rp], " \t");
                            if (params_s.len > 0 and !std.mem.eql(u8, params_s, "void")) {
                                var it = splitTopLevelCommas(params_s);
                                while (it.next()) |raw_p| {
                                    const p = std.mem.trim(u8, raw_p, " \t");
                                    if (p.len == 0) continue;
                                    if (std.mem.eql(u8, p, "...")) {
                                        is_variadic = true;
                                    } else {
                                        param_count += 1;
                                    }
                                }
                            }
                        }
                    }
                }
                var buf: std.ArrayList(u8) = .empty;
                try buf.appendSlice(self.arena, try self.arena.print("pub fn {s}(", .{escaped_leaf}));
                for (0..param_count) |idx| {
                    if (idx > 0) try buf.appendSlice(self.arena, ", ");
                    try buf.appendSlice(self.arena, try self.arena.print("_a{d}: anytype", .{idx}));
                }
                if (is_variadic) {
                    if (param_count > 0) try buf.appendSlice(self.arena, ", ");
                    try buf.appendSlice(self.arena, "_zest_varargs: anytype");
                }
                try buf.appendSlice(self.arena, try self.arena.print(") {s} {{\n", .{ret_ty}));
                for (0..param_count) |idx| {
                    try buf.appendSlice(self.arena, try self.arena.print("    _ = _a{d};\n", .{idx}));
                }
                if (is_variadic) {
                    try buf.appendSlice(self.arena, "    _ = _zest_varargs;\n");
                }
                try buf.appendSlice(self.arena, "    @panic(\"external C++ function\");\n}\n");
                return try buf.toOwnedSlice(self.arena);
            },
            .pointer_type, .value_type => {
                // Resolve against indexed skipped-header symbols first: exact
                // typedefs/using aliases and enums emit their real Zig types!
                const sym_opt: ?ClangAst.ExternalSymbol = blk: {
                    if (item.lookup_id.len > 0) {
                        if (self.ext_sym_by_id.get(item.lookup_id)) |s| break :blk s;
                    }
                    if (item.lookup_name.len > 0) {
                        if (self.ext_sym_by_qual.get(item.lookup_name)) |s| break :blk s;
                        if (self.ext_sym_by_name.get(item.lookup_name)) |s| break :blk s;
                    }
                    if (self.ext_sym_by_name.get(leaf_name)) |s| break :blk s;
                    break :blk null;
                };
                if (sym_opt) |sym| {
                    if (sym.kind == .typedef) {
                        const raw_target = if (sym.qual_type.len > 0) sym.qual_type else sym.desugared_qual_type;
                        const clean_t = stripTypeQualifiers(raw_target);
                        // Avoid self-referential typedef cycles (`typedef struct Foo Foo;` or mutual typedefs).
                        if (raw_target.len > 0 and
                            !std.mem.eql(u8, clean_t, leaf_name) and
                            !isAnonymousRecordQualType(clean_t) and
                            !isAnonymousEnumQualType(clean_t) and
                            !self.resolving_ext_typedefs.contains(item.emit_path))
                        {
                            try self.resolving_ext_typedefs.put(self.arena, item.emit_path, {});
                            defer _ = self.resolving_ext_typedefs.remove(item.emit_path);
                            const eff_t = if (shouldPreferDesugaredType(raw_target, sym.desugared_qual_type))
                                sym.desugared_qual_type
                            else
                                raw_target;
                            // Propagate pointer-only vs by-value demand through typedef
                            // aliases (`MyFile*` -> `OpaqueFileImpl` stays `.pointer_type`,
                            // while `TransitiveAlias v` upgrades `TransitiveVal` -> `.value_type`!).
                            const resolved = try self.translateTypeInternal(eff_t, false, false, false, item.kind == .pointer_type);
                            if (!std.mem.eql(u8, resolved, escaped_leaf) and !std.mem.eql(u8, resolved, item.emit_path)) {
                                return try self.arena.print("pub const {s} = {s};\n", .{ escaped_leaf, resolved });
                            }
                        }
                    } else if (sym.kind == .enum_decl) {
                        const under = if (sym.qual_type.len > 0)
                            try self.translateTypeFull(sym.qual_type, false, false, false)
                        else
                            "i32";
                        return try self.arena.print("pub const {s} = {s};\n", .{ escaped_leaf, under });
                    } else if (sym.kind == .enum_const) {
                        const val_s = sym.enum_const_value orelse "0";
                        const int_ty = inferIntTypeForConstStr(val_s);
                        return try self.arena.print("pub const {s}: {s} = {s};\n", .{ escaped_leaf, int_ty, val_s });
                    } else if (sym.kind == .record and sym.is_union) {
                        return try self.arena.print("pub const {s} = extern union {{ _raw: u8 }};\n", .{escaped_leaf});
                    }
                }
                if (item.kind == .value_type) {
                    return try self.arena.print("pub const {s} = extern struct {{}};\n", .{escaped_leaf});
                }
                return try self.arena.print("pub const {s} = opaque {{}};\n", .{escaped_leaf});
            },
        }
    }

    /// Appends `self.out` to `dst`, splicing any demand-driven external members
    /// belonging to top-level user namespaces right before each namespace's
    /// closing `};` in a single linear forward pass (zero O(N^2) shifting).
    fn appendBodyWithNsInjections(self: *CppTranslator, dst: *std.ArrayList(u8)) !void {
        if (self.ns_inject_snippets.count() == 0 or self.ns_inject_points.items.len == 0) {
            try dst.appendSlice(self.arena, self.out.items);
            return;
        }
        var last_pos: usize = 0;
        for (self.ns_inject_points.items) |pt| {
            if (pt.offset < last_pos or pt.offset > self.out.items.len) continue;
            try dst.appendSlice(self.arena, self.out.items[last_pos..pt.offset]);
            if (self.ns_inject_snippets.get(pt.ns_name)) |snippets| {
                for (snippets.items) |snip| {
                    var lines = std.mem.splitScalar(u8, snip, '\n');
                    while (lines.next()) |ln| {
                        if (ln.len == 0) continue;
                        try dst.appendSlice(self.arena, "    ");
                        try dst.appendSlice(self.arena, ln);
                        try dst.append(self.arena, '\n');
                    }
                }
            }
            last_pos = pt.offset;
        }
        if (last_pos < self.out.items.len) {
            try dst.appendSlice(self.arena, self.out.items[last_pos..]);
        }
    }

    /// Pass 1 pre-scan collecting file-scope root identifiers of external types,
    /// constants, functions, and namespaces referenced by user declarations BEFORE
    /// `resolveShadowingInDeclList` runs. Prevents Zig parameter/local shadowing
    /// errors against demand-emitted file-scope declarations (e.g. `model: ?*const model`
    /// colliding with `pub const model = opaque {};`).
    fn prescanDemandedExternalRoots(self: *CppTranslator, decls: []const std.json.Value) !void {
        for (decls) |decl| {
            try self.prescanNodeExternalRoots(decl, 0);
        }
    }

    fn prescanNodeExternalRoots(self: *CppTranslator, node: std.json.Value, depth: usize) anyerror!void {
        if (depth > 48) return;
        const kind = ClangAst.getKind(node);
        if (kind.len == 0) return;

        // Inspect `type.qualType` on decls and casts for external type root names.
        const qt = ClangAst.getQualType(node);
        if (qt.len > 0) {
            try self.prescanQualTypeRoot(qt);
        }

        // Inspect concrete base classes on `CXXRecordDecl`.
        if (std.mem.eql(u8, kind, "CXXRecordDecl")) {
            for (ClangAst.getBases(node)) |b| {
                const bqt = ClangAst.getQualType(b);
                if (bqt.len > 0) try self.prescanQualTypeRoot(bqt);
            }
        }

        // Inspect `DeclRefExpr` targeting external symbols (skipped-header
        // functions, enum constants, or indexed external globals — NEVER local
        // `VarDecl`s or `ParmVarDecl`s whose IDs are not in `user_decl_ids`).
        if (std.mem.eql(u8, kind, "DeclRefExpr")) {
            if (ClangAst.getRefDecl(node)) |rd| {
                const rid = ClangAst.getId(rd);
                const rkind = ClangAst.getKind(rd);
                const is_external_kind = std.mem.eql(u8, rkind, "FunctionDecl") or
                    std.mem.eql(u8, rkind, "EnumConstantDecl") or
                    (std.mem.eql(u8, rkind, "VarDecl") and self.ext_sym_by_id.contains(rid));
                if (is_external_kind and rid.len > 0 and !self.user_decl_ids.contains(rid)) {
                    if (ClangAst.getStr(rd, "name")) |rname| {
                        if (rname.len > 0 and isSimpleIdent(rname) and
                            !std.mem.startsWith(u8, rname, "operator") and
                            !self.top_level_global_names.contains(rname))
                        {
                            if (self.ext_sym_by_id.get(rid)) |es| {
                                if (es.ns_prefix.len > 0) {
                                    const sep = std.mem.find(u8, es.ns_prefix, "::") orelse es.ns_prefix.len;
                                    const root_ns = es.ns_prefix[0..sep];
                                    if (root_ns.len > 0 and !self.user_ns_names.contains(root_ns)) {
                                        try self.external_import_names.put(self.arena, root_ns, {});
                                    }
                                } else {
                                    try self.external_import_names.put(self.arena, rname, {});
                                }
                            } else {
                                try self.external_import_names.put(self.arena, rname, {});
                            }
                        }
                    }
                }
            }
        }

        for (ClangAst.getInner(node)) |child| {
            try self.prescanNodeExternalRoots(child, depth + 1);
        }
    }

    fn prescanQualTypeRoot(self: *CppTranslator, raw_qt: []const u8) !void {
        // Peel pointers, refs, const, array dims, and `struct`/`class`/`enum`.
        var s = std.mem.trim(u8, raw_qt, " \t");
        if (s.len == 0) return;
        // Skip function types (their params are scanned on individual `ParmVarDecl` nodes).
        if (std.mem.findScalar(u8, s, '(') != null) return;
        if (std.mem.find(u8, s, "std::") != null) return;
        while (s.len > 0) {
            if (std.mem.endsWith(u8, s, "*") or std.mem.endsWith(u8, s, "&")) {
                s = std.mem.trimEnd(u8, s[0 .. s.len - 1], " \t");
                continue;
            }
            if (std.mem.endsWith(u8, s, " const")) {
                s = std.mem.trimEnd(u8, s[0 .. s.len - " const".len], " \t");
                continue;
            }
            if (std.mem.endsWith(u8, s, "]")) {
                if (std.mem.findScalarLast(u8, s, '[')) |lb| {
                    s = std.mem.trimEnd(u8, s[0..lb], " \t");
                    continue;
                }
            }
            break;
        }
        s = stripTypeQualifiers(s);
        if (s.len == 0) return;
        if (std.mem.findScalar(u8, s, '<')) |lt| {
            s = std.mem.trimEnd(u8, s[0..lt], " \t");
        }
        const root = if (std.mem.find(u8, s, "::")) |sep| s[0..sep] else s;
        if (root.len == 0 or !isSimpleIdent(root)) return;
        if (mapPrimitiveType(root) != null) return;
        if (isVaListType(root) or isSimdVectorTypedef(root)) return;
        if (self.user_type_names.contains(root) or self.top_level_global_names.contains(root)) return;
        // Reserve this external root name against parameter/local shadowing!
        if (self.ext_sym_by_name.contains(root) or std.mem.find(u8, raw_qt, "struct ") != null or
            std.mem.find(u8, raw_qt, "class ") != null or std.mem.find(u8, raw_qt, "enum ") != null)
        {
            try self.external_import_names.put(self.arena, root, {});
        }
    }

    /// Queues an external type (`emit_path` such as `"IplImage"`, `"uchar"`,
    /// `"cv.Mat"`, `"CFX_Path.Point"`) for demand-driven emission. Upgrades an
    /// earlier `.pointer_type` (`opaque {}`) entry to `.value_type` (`extern struct {}`)
    /// in O(1) if the type is subsequently used by value or as a `base:` field.
    fn demandExternalType(
        self: *CppTranslator,
        emit_path: []const u8,
        lookup_name: []const u8,
        behind_ptr: bool,
    ) !void {
        if (emit_path.len == 0) return;
        if (isZigReservedOrBuiltinTypeName(emit_path)) return;
        const root_seg = emit_path[0 .. std.mem.findScalar(u8, emit_path, '.') orelse emit_path.len];
        if (std.mem.eql(u8, root_seg, self.std_alias) or
            std.mem.eql(u8, root_seg, "Self") or
            std.mem.eql(u8, root_seg, "CheckedNumeric") or
            std.mem.eql(u8, root_seg, "ZestPair") or
            std.mem.eql(u8, root_seg, "zest_str") or
            std.mem.eql(u8, root_seg, "zest_wstr") or
            std.mem.eql(u8, root_seg, "zest_map") or
            std.mem.eql(u8, root_seg, "zest_gmock"))
        {
            return;
        }
        // If `emit_path` is a bare type already defined at file scope or inside
        // an enclosing user container, do not synthesize a duplicate external.
        if (std.mem.findScalar(u8, emit_path, '.') == null) {
            if (self.top_level_global_names.contains(emit_path) or
                self.user_type_names.contains(emit_path))
            {
                return;
            }
        } else {
            // If `emit_path` starts with a user record/struct name (e.g. `Self.Point`
            // or `Outer.Inner`), do not treat it as an external namespace.
            if (self.user_type_names.contains(root_seg) and !self.user_ns_names.contains(root_seg)) {
                return;
            }
        }
        const desired: ExternalDemandKind = if (behind_ptr) .pointer_type else .value_type;
        if (self.demanded_ext_index.get(emit_path)) |idx| {
            if (self.demanded_ext_list.items[idx].kind == .pointer_type and desired == .value_type) {
                self.demanded_ext_list.items[idx].kind = .value_type;
                self.demanded_ext_upgrade_count += 1;
            }
            return;
        }
        const idx = self.demanded_ext_list.items.len;
        try self.demanded_ext_index.put(self.arena, emit_path, idx);
        try self.demanded_ext_list.append(self.arena, .{
            .emit_path = emit_path,
            .lookup_name = lookup_name,
            .kind = desired,
        });
    }

    /// Queues an unscoped external `EnumConstantDecl` (`REG_ESPACE`, `CV_SHAPE_ELLIPSE`,
    /// `MCSVM_CS`, `ABORT`, ...) with its exact Clang-evaluated integer value.
    fn demandExternalEnumConst(self: *CppTranslator, decl_id: []const u8, raw_name: []const u8) !void {
        if (raw_name.len == 0 or !isSimpleIdent(raw_name)) return;
        if (self.top_level_global_names.contains(raw_name)) return;
        if (self.demanded_ext_index.contains(raw_name)) return;

        const sym_opt = (if (decl_id.len > 0) self.ext_sym_by_id.get(decl_id) else null) orelse
            try self.lookupExternalSymbol(raw_name);
        const val_s: ?[]const u8 = if (sym_opt) |s| s.enum_const_value else null;

        const idx = self.demanded_ext_list.items.len;
        try self.demanded_ext_index.put(self.arena, raw_name, idx);
        try self.demanded_ext_list.append(self.arena, .{
            .emit_path = raw_name,
            .lookup_name = raw_name,
            .lookup_id = decl_id,
            .kind = .enum_const,
            .enum_val = val_s,
        });
    }

    /// Queues an external class template (`AutoBuffer`, `GENERIC_2D_ARRAY`,
    /// `cv.Point_`, `cv.Vec`, ...) to emit a clean Zig comptime generic stub.
    fn demandExternalTemplate(
        self: *CppTranslator,
        emit_path: []const u8,
        lookup_name: []const u8,
        arity: usize,
    ) !void {
        if (emit_path.len == 0) return;
        if (self.demanded_ext_index.get(emit_path)) |idx| {
            // Keep existing `.template_fn` (or upgrade a `.pointer_type`/`.value_type`
            // if the template name was seen earlier).
            if (self.demanded_ext_list.items[idx].kind != .template_fn) {
                self.demanded_ext_list.items[idx].kind = .template_fn;
                self.demanded_ext_list.items[idx].template_arity = arity;
            }
            return;
        }
        const idx = self.demanded_ext_list.items.len;
        try self.demanded_ext_index.put(self.arena, emit_path, idx);
        try self.demanded_ext_list.append(self.arena, .{
            .emit_path = emit_path,
            .lookup_name = lookup_name,
            .kind = .template_fn,
            .template_arity = arity,
        });
    }

    /// Queues an external C++ function (`extns::extAlloc`, `cv::error`,
    /// `pdfium::span_from_ref`, ...) and returns the relative namespace dot-prefix
    /// (e.g. `"extns"` or `""` when already inside the same namespace or at file scope)
    /// that `emitDeclRef` should prepend at the call site.
    fn demandExternalCppFunc(
        self: *CppTranslator,
        decl_id: []const u8,
        raw_name: []const u8,
        fn_qt: []const u8,
        ext_sym_opt: ?ClangAst.ExternalSymbol,
    ) ![]const u8 {
        if (raw_name.len == 0 or !isSimpleIdent(raw_name)) return "";
        if (std.mem.startsWith(u8, raw_name, "__zest_expect_") or
            std.mem.eql(u8, raw_name, "__builtin_expect") or
            std.mem.eql(u8, raw_name, "__builtin_trap") or
            std.mem.eql(u8, raw_name, "ImmediateCrash") or
            std.mem.eql(u8, raw_name, "__assert_fail") or
            std.mem.eql(u8, raw_name, "__assert_rtn"))
        {
            return "";
        }

        // Determine emit path and relative call-site prefix from `ext_sym.ns_prefix`.
        var emit_path: []const u8 = raw_name;
        var call_prefix: []const u8 = "";
        if (ext_sym_opt) |es| {
            if (es.ns_prefix.len > 0) {
                const ns_dot = try std.mem.replaceOwned(u8, self.arena, es.ns_prefix, "::", ".");
                emit_path = try self.arena.print("{s}.{s}", .{ ns_dot, raw_name });
                const cur_ns_dot = if (self.ns_stack.items.len > 0)
                    try std.mem.join(self.arena, ".", self.ns_stack.items)
                else
                    "";
                if (!std.mem.eql(u8, ns_dot, cur_ns_dot)) {
                    call_prefix = ns_dot;
                }
            }
        }

        if (std.mem.findScalar(u8, emit_path, '.') == null and self.top_level_global_names.contains(emit_path)) {
            return call_prefix;
        }
        if (!self.demanded_ext_index.contains(emit_path)) {
            const idx = self.demanded_ext_list.items.len;
            try self.demanded_ext_index.put(self.arena, emit_path, idx);
            try self.demanded_ext_list.append(self.arena, .{
                .emit_path = emit_path,
                .lookup_name = raw_name,
                .lookup_id = decl_id,
                .kind = .cpp_func,
                .fn_qt = fn_qt,
            });
        }
        return call_prefix;
    }

    /// Returns true when a `CXXMemberCallExpr` invokes a read-only lifted STL /
    /// vocabulary accessor (`std::optional::has_value`/`value`, `span::size`/`subspan`,
    /// `unique_ptr::get`, `CheckedNumeric::IsValid`/`ValueOrDie`) that lowers to
    /// non-mutating Zig syntax and therefore must NOT force `var` on the receiver.
    fn isLiftedReadOnlyMemberCall(self: *const CppTranslator, recv: std.json.Value, mname: []const u8) bool {
        if (self.isStlOptionalExpr(recv)) {
            return std.mem.eql(u8, mname, "has_value") or
                std.mem.eql(u8, mname, "value") or
                std.mem.eql(u8, mname, "value_or") or
                std.mem.eql(u8, mname, "operator bool");
        }
        if (self.isSmartPtrExpr(recv)) {
            return std.mem.eql(u8, mname, "get") or
                std.mem.eql(u8, mname, "Get") or
                std.mem.eql(u8, mname, "operator bool");
        }
        if (self.isCheckedNumericExpr(recv)) {
            return std.mem.eql(u8, mname, "IsValid") or
                std.mem.eql(u8, mname, "ValueOrDie") or
                std.mem.eql(u8, mname, "ValueOrDefault") or
                std.mem.eql(u8, mname, "Cast") or
                std.mem.eql(u8, mname, "AssignIfValid");
        }
        if (self.isStlLiftedExpr(recv)) {
            return std.mem.eql(u8, mname, "size") or
                std.mem.eql(u8, mname, "length") or
                std.mem.eql(u8, mname, "empty") or
                std.mem.eql(u8, mname, "data") or
                std.mem.eql(u8, mname, "front") or
                std.mem.eql(u8, mname, "back") or
                std.mem.eql(u8, mname, "subspan") or
                std.mem.eql(u8, mname, "first") or
                std.mem.eql(u8, mname, "last") or
                std.mem.eql(u8, mname, "begin") or
                std.mem.eql(u8, mname, "end") or
                std.mem.eql(u8, mname, "cbegin") or
                std.mem.eql(u8, mname, "cend") or
                std.mem.eql(u8, mname, "size_bytes") or
                std.mem.eql(u8, mname, "substr") or
                std.mem.eql(u8, mname, "find") or
                std.mem.eql(u8, mname, "compare") or
                std.mem.eql(u8, mname, "starts_with") or
                std.mem.eql(u8, mname, "ends_with");
        }
        return false;
    }

    /// Returns the exact enclosing namespace dot-prefix (e.g. `"outer_ns"` rather
    /// than `"outer_ns.inner_ns"`) where `name` is declared when `name` is ALSO
    /// declared at file scope (e.g. `using Shared = outer_ns::Shared;`), so
    /// sibling and nested-namespace references qualify to the actual owner.
    fn findAmbiguousNsPrefix(self: *CppTranslator, name: []const u8) !?[]const u8 {
        const depth = @min(self.ns_stack.items.len, self.ns_decl_sets_stack.items.len);
        var i: usize = depth;
        while (i > 0) {
            i -= 1;
            if (self.ns_decl_sets_stack.items[i].contains(name)) {
                return try std.mem.join(self.arena, ".", self.ns_stack.items[0 .. i + 1]);
            }
        }
        return null;
    }

    /// Returns true if `name` is declared in ANY active enclosing Zig container
    /// (current struct, enclosing structs, or enclosing namespaces).
    fn isDeclaredInEnclosingContainer(self: *const CppTranslator, name: []const u8) bool {
        if (self.in_auto_extern_emit) return false;
        for (self.enclosing_container_decls.items) |*scope_set| {
            if (scope_set.contains(name)) return true;
        }
        return false;
    }

    /// Returns true when `inner_ty` is an opaque external C/C++ type — following
    /// bounded external typedef chains (`typedef struct _IO_FILE FILE;`), matching
    /// `renderDemandedExternal`'s `opaque {}` fallback for self-referential and
    /// anonymous struct/enum typedefs (`typedef struct Ctx Ctx;`,
    /// `typedef struct { ... } AnonCtx;`), while returning `false` for pointer/ref
    /// typedefs (`typedef OpaqueImpl *Handle;`) that have concrete pointer size.
    fn isOpaqueExternalType(self: *const CppTranslator, inner_ty: []const u8) bool {
        var cur = inner_ty;
        var depth: usize = 0;
        while (depth < 8) : (depth += 1) {
            if (self.opaque_c_types_seen.contains(cur)) return true;
            if (self.demanded_ext_index.get(cur)) |idx| {
                const item = self.demanded_ext_list.items[idx];
                if (item.kind == .pointer_type) {
                    const sym = self.ext_sym_by_name.get(cur);
                    if (sym == null or (sym.?.kind == .record and !sym.?.is_union)) return true;
                    if (sym.?.kind == .typedef) {
                        const raw_t = if (sym.?.qual_type.len > 0) sym.?.qual_type else sym.?.desugared_qual_type;
                        var trimmed_t = std.mem.trim(u8, raw_t, " \t");
                        if (std.mem.endsWith(u8, trimmed_t, " const")) {
                            trimmed_t = std.mem.trimEnd(u8, trimmed_t[0 .. trimmed_t.len - " const".len], " \t");
                        }
                        if (std.mem.endsWith(u8, trimmed_t, "*") or std.mem.endsWith(u8, trimmed_t, "&")) {
                            return false;
                        }
                        const next = stripTypeQualifiers(raw_t);
                        if (next.len == 0 or std.mem.eql(u8, next, cur) or
                            isAnonymousRecordQualType(next) or isAnonymousEnumQualType(next))
                        {
                            return true;
                        }
                        if (!isSimpleIdent(next)) return false;
                        cur = next;
                        continue;
                    }
                }
                return false;
            }
            if (self.ext_sym_by_name.get(cur)) |sym| {
                if (sym.kind == .typedef) {
                    const raw_t = if (sym.qual_type.len > 0) sym.qual_type else sym.desugared_qual_type;
                    var trimmed_t = std.mem.trim(u8, raw_t, " \t");
                    if (std.mem.endsWith(u8, trimmed_t, " const")) {
                        trimmed_t = std.mem.trimEnd(u8, trimmed_t[0 .. trimmed_t.len - " const".len], " \t");
                    }
                    if (std.mem.endsWith(u8, trimmed_t, "*") or std.mem.endsWith(u8, trimmed_t, "&")) {
                        return false;
                    }
                    const next = stripTypeQualifiers(raw_t);
                    if (next.len == 0 or std.mem.eql(u8, next, cur) or
                        isAnonymousRecordQualType(next) or isAnonymousEnumQualType(next))
                    {
                        return false;
                    }
                    if (!isSimpleIdent(next)) return false;
                    cur = next;
                    continue;
                }
            }
            return false;
        }
        return false;
    }

    /// Returns true if a function-local `static` variable's initializer AST node is
    /// safe to evaluate at Zig `comptime` directly inside `struct { var val: T = ...; }`,
    /// vs requiring one-time runtime lazy initialization (`if (!_static_x.initialized)`).
    fn isStaticComptimeSafeInit(self: *const CppTranslator, raw_node: std.json.Value) bool {
        const node = unwrapCastsAndParens(raw_node);
        const kind = ClangAst.getKind(node);
        if (std.mem.eql(u8, kind, "IntegerLiteral") or
            std.mem.eql(u8, kind, "FloatingLiteral") or
            std.mem.eql(u8, kind, "CharacterLiteral") or
            std.mem.eql(u8, kind, "CXXBoolLiteralExpr") or
            std.mem.eql(u8, kind, "CXXNullPtrLiteralExpr") or
            std.mem.eql(u8, kind, "GNUNullExpr") or
            std.mem.eql(u8, kind, "StringLiteral") or
            std.mem.eql(u8, kind, "ConstantExpr"))
        {
            return true;
        }
        if (std.mem.eql(u8, kind, "UnaryOperator")) {
            const inner = ClangAst.getInner(node);
            return inner.len == 1 and self.isStaticComptimeSafeInit(inner[0]);
        }
        if (std.mem.eql(u8, kind, "InitListExpr")) {
            for (ClangAst.getInner(node)) |c| {
                if (!self.isStaticComptimeSafeInit(c)) return false;
            }
            return true;
        }
        if (std.mem.eql(u8, kind, "CXXConstructExpr")) {
            // Only 0-arg construction of lifted containers or trivial structs
            // WITHOUT a user-defined constructor is comptime-safe; classes with
            // explicit ctors must run lazily at runtime.
            const inner = ClangAst.getInner(node);
            if (inner.len != 0) return false;
            const qt = ClangAst.getQualType(node);
            const dqt = ClangAst.getDesugaredQualType(node);
            if (isStlVectorType(qt) or isStlVectorType(dqt) or
                isStlMapType(qt) or isStlMapType(dqt) or
                isAnyStlStringType(qt) or isAnyStlStringType(dqt) or
                isStlOptionalType(qt) or isStlOptionalType(dqt) or
                isSmartPtrType(qt) or isSmartPtrType(dqt) or
                isStdArrayType(qt) or isStdArrayType(dqt))
            {
                return true;
            }
            return !self.typeHasConstructor(qt) and !self.typeHasConstructor(dqt);
        }
        return false;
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

        var ns_decls: std.StringHashMapUnmanaged(void) = .empty;
        try self.collectContainerDeclListNames(children, &ns_decls);
        if (indent == 0) {
            try self.user_ns_decl_names.put(self.arena, name, ns_decls);
        }
        try self.ns_decl_sets_stack.append(self.arena, ns_decls);
        defer _ = self.ns_decl_sets_stack.pop();
        try self.enclosing_container_decls.append(self.arena, ns_decls);
        defer _ = self.enclosing_container_decls.pop();

        const vis = self.declVisibility();
        try self.emitNodeComments(first_node, indent, true);
        try self.writeIndent(indent);
        try self.print("{s}const {s} = struct {{\n", .{ vis, try escapeZigIdent(self.arena, name) });
        try self.emitDeclList(children, indent + 1, null);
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
        const dqt = ClangAst.getDesugaredQualType(node);
        // Skip C `typedef struct Foo Foo;` self-aliases that would shadow a struct.
        const clean_qt = stripTypeQualifiers(qt);
        if (std.mem.eql(u8, clean_qt, name)) return;
        const eff_qt = if (shouldPreferDesugaredType(qt, dqt)) dqt else qt;
        const zig_ty = try self.translateType(eff_qt, false);
        try self.emitNodeComments(node, indent, true);
        try self.writeIndent(indent);
        try self.print("{s}const {s} = {s};\n", .{ self.declVisibility(), try escapeZigIdent(self.arena, name), zig_ty });
    }

    fn emitGlobalVar(self: *CppTranslator, node: std.json.Value, indent: usize) !void {
        const vid = ClangAst.getId(node);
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
        const is_const = std.mem.startsWith(u8, qt, "const ") or ClangAst.getBool(node, "constexpr");
        const eff_qt = if (shouldPreferDesugaredType(qt, dqt)) dqt else qt;
        const zig_ty = try self.translateType(eff_qt, self.indexed_ptr_ids.contains(ClangAst.getId(node)));
        const kw = if (is_const) "const" else "var";

        try self.emitNodeComments(node, indent, true);
        try self.writeIndent(indent);
        try self.print("{s}{s} {s}: {s} = ", .{ self.declVisibility(), kw, try escapeZigIdent(self.arena, name), zig_ty });
        const inner = ClangAst.getInner(node);
        if (inner.len > 0) {
            if (!(try self.tryEmitFixedArrayStringInit(eff_qt, inner[0]))) {
                try self.emitExpr(inner[0]);
            }
        } else if (ClangAst.getStr(node, "TemplateInstantiationPattern")) |pat_id| {
            if (self.decl_nodes_by_id.get(pat_id)) |pat_node| {
                const pat_in = ClangAst.getInner(pat_node);
                if (pat_in.len > 0) {
                    try self.emitExpr(pat_in[0]);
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
    fn inferEnumUnderlyingZigType(self: *CppTranslator, node: std.json.Value) ![]const u8 {
        if (ClangAst.getFixedUnderlyingType(node)) |ft| {
            return try self.translateType(ft, false);
        }
        var has_negative = false;
        var min_signed: i128 = 0;
        var max_unsigned: u128 = 0;
        var next_val: ?i128 = 0;
        for (ClangAst.getInner(node)) |child| {
            if (!std.mem.eql(u8, ClangAst.getKind(child), "EnumConstantDecl")) continue;
            const c_inner = ClangAst.getInner(child);
            if (c_inner.len > 0) {
                if (extractConstantExprValue(c_inner[0])) |val_str| {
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
        const underlying = try self.inferEnumUnderlyingZigType(node);

        if (resolved_name.len == 0) {
            try self.emitNodeComments(node, indent, true);
            var next_int_val: ?i64 = 0;
            var prev_const_name: ?[]const u8 = null;
            for (ClangAst.getInner(node)) |child| {
                if (!std.mem.eql(u8, ClangAst.getKind(child), "EnumConstantDecl")) continue;
                const raw_name = ClangAst.getStr(child, "name") orelse continue;
                const zig_ident = try escapeZigIdent(self.arena, raw_name);

                try self.emitNodeComments(child, indent, true);
                try self.writeIndent(indent);
                try self.print("{s}const {s}: {s} = ", .{ self.declVisibility(), zig_ident, underlying });
                const c_inner = ClangAst.getInner(child);
                if (c_inner.len > 0) {
                    if (extractConstantExprValue(c_inner[0])) |val_str| {
                        try self.write(val_str);
                        if (std.fmt.parseInt(i64, val_str, 10)) |parsed| {
                            next_int_val = std.math.add(i64, parsed, 1) catch null;
                        } else |_| {
                            next_int_val = null;
                        }
                    } else {
                        try self.emitExpr(c_inner[0]);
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

        try self.emitNodeComments(node, indent, true);
        try self.writeIndent(indent);
        try self.print("{s}const {s} = enum({s}) {{\n", .{ self.declVisibility(), try escapeZigIdent(self.arena, resolved_name), underlying });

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
            const tag = try toZigEnumTag(self.arena, raw_name);
            if (seen_tags.contains(tag)) {
                prev_was_skipped = true;
                continue;
            }

            const c_inner = ClangAst.getInner(child);
            var eval_val: ?i128 = null;
            var explicit_val_str: ?[]const u8 = null;
            if (c_inner.len > 0) {
                if (extractConstantExprValue(c_inner[0])) |val_str| {
                    explicit_val_str = val_str;
                    eval_val = std.fmt.parseInt(i128, val_str, 10) catch null;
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

            try self.emitNodeComments(child, indent + 1, true);
            try self.writeIndent(indent + 1);
            try self.print("{s}", .{try escapeZigIdent(self.arena, tag)});
            if (c_inner.len > 0) {
                try self.write(" = ");
                if (explicit_val_str) |val_str| {
                    try self.write(val_str);
                } else {
                    try self.emitExpr(c_inner[0]);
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

        try self.writeIndent(indent + 1);
        try self.write("_,\n");
        if (aliases.items.len > 0) {
            try self.write("\n");
            for (aliases.items) |al| {
                try self.writeIndent(indent + 1);
                try self.print("pub const {s}: @This() = .{s};\n", .{
                    try escapeZigIdent(self.arena, al.alias_tag),
                    try escapeZigIdent(self.arena, al.target_tag),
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
                const zig_vty = if (pqt.len > 0) try self.translateType(pqt, false) else "usize";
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
                        if (try formatNonTypeArgValue(self.arena, sc, tparams.items[aidx].value_zig_type, &self.enum_underlying_types)) |vtxt| {
                            try self.active_spec_nontype_vals.put(self.arena, tparams.items[aidx].name, vtxt);
                        }
                    }
                    aidx += 1;
                }
                try self.emitRecord(child, indent, true);
                const sid = ClangAst.getId(child);
                const sname = self.decl_zig_names.get(sid) orelse try self.mangleSpecializationName(child);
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

        try self.emitNodeComments(node, indent, true);
        try self.writeIndent(indent);
        try self.print("{s}fn {s}(", .{ self.declVisibility(), try escapeZigIdent(self.arena, raw_name) });
        for (tparams.items, 0..) |tp, idx| {
            if (idx > 0) try self.write(", ");
            if (tp.is_type) {
                try self.print("comptime {s}: type", .{try escapeZigIdent(self.arena, tp.name)});
            } else {
                try self.print("comptime {s}: {s}", .{ try escapeZigIdent(self.arena, tp.name), tp.value_zig_type });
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
                    const azig = try self.translateType(aqt, false);
                    try cond_buf.appendSlice(self.arena, try self.arena.print("{s} == {s}", .{
                        try escapeZigIdent(self.arena, tp.name),
                        azig,
                    }));
                } else if (std.mem.eql(u8, tp.value_zig_type, "bool")) {
                    const bval = formatBoolTemplateArg(sc);
                    try cond_buf.appendSlice(self.arena, try self.arena.print("{s} == {s}", .{
                        try escapeZigIdent(self.arena, tp.name),
                        bval,
                    }));
                } else if (self.enum_underlying_types.contains(tp.value_zig_type)) {
                    const aval = (try formatTemplateArgIntegral(self.arena, sc)) orelse "0";
                    try cond_buf.appendSlice(self.arena, try self.arena.print("@intFromEnum({s}) == {s}", .{
                        try escapeZigIdent(self.arena, tp.name),
                        aval,
                    }));
                } else {
                    const aval = (try formatTemplateArgIntegral(self.arena, sc)) orelse "0";
                    try cond_buf.appendSlice(self.arena, try self.arena.print("{s} == {s}", .{
                        try escapeZigIdent(self.arena, tp.name),
                        aval,
                    }));
                }
                arg_idx += 1;
            }
            if (cond_buf.items.len > 0) {
                try self.writeIndent(indent + 1);
                try self.print("if ({s}) return {s};\n", .{
                    cond_buf.items,
                    try escapeZigIdent(self.arena, sp.zig_name),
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
            try self.emitRecordMembers(rec, indent + 2, raw_name);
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
            (if (is_specialization) try self.mangleSpecializationName(node) else ClangAst.getStr(node, "name") orelse "AnonymousStruct");

        // Lift `TEST_F(Fixture, Name)` and `TEST_P(Fixture, Name)` shim subclasses
        // directly into native Zig `test "Fixture.Name"` blocks running via `zest_gmock`!
        if (!is_specialization and
            (std.mem.startsWith(u8, name, "__zest_gtest_fixture_") or
                std.mem.startsWith(u8, name, "__zest_gtest_param_")))
        {
            try self.emitGtestFixtureOrParamTest(node, name, indent);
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
                try self.emitVTableInterface(node, iface, indent);
                return;
            }
        }

        const tag_used = ClangAst.getStr(node, "tagUsed") orelse "struct";
        const is_union = std.mem.eql(u8, tag_used, "union");
        const qual_name = try self.qualifyWithCurrentNs(name);
        const is_extern_c_rec = !is_specialization and
            (self.extern_c_record_ids.contains(id) or self.extern_c_record_names.contains(qual_name));
        const c_abi_ok = self.isRecordNodeCAbiCompatible(node, 0);
        const container_kw: []const u8 = if (is_union and c_abi_ok)
            "extern union"
        else if (is_union)
            "union"
        else if (is_extern_c_rec and c_abi_ok)
            "extern struct"
        else
            "struct";

        try self.emitNodeComments(node, indent, true);
        try self.writeIndent(indent);
        try self.print("{s}const {s} = {s} {{\n", .{ self.declVisibility(), try escapeZigIdent(self.arena, name), container_kw });
        try self.emitRecordMembers(node, indent + 1, name);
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
    fn isRecordNodeCAbiCompatible(self: *const CppTranslator, node: std.json.Value, depth: usize) bool {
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
            if (isReferenceType(qt)) return false;
            if (isPointerType(qt)) continue;

            // Strip any fixed array dimensions `[N]` to inspect the element type
            // (`InnerBad items[2]` has the same C-ABI requirement as `InnerBad`).
            const elem_qt = stripFixedArrayDims(qt);
            const elem_dqt = stripFixedArrayDims(dqt);
            if (isPointerType(elem_qt) or isPointerType(elem_dqt)) continue;
            if (std.mem.find(u8, elem_qt, "(*)") != null or std.mem.find(u8, elem_dqt, "(*)") != null) continue;
            if (isAnyStlStringType(elem_qt) or isAnyStlStringType(elem_dqt) or
                isStlVectorType(elem_qt) or isStlVectorType(elem_dqt) or
                isStlMapType(elem_qt) or isStlMapType(elem_dqt) or
                isStlLiftedType(elem_qt) or isStlLiftedType(elem_dqt) or
                isStlOptionalType(elem_qt) or isStlOptionalType(elem_dqt) or
                isStlTupleType(elem_qt) or isStlTupleType(elem_dqt) or
                isStlPairType(elem_qt) or isStlPairType(elem_dqt) or
                isSmartPtrType(elem_qt) or isSmartPtrType(elem_dqt) or
                isCheckedNumericType(elem_qt) or isCheckedNumericType(elem_dqt) or
                self.isVTableInterfaceRefOrPtr(elem_qt))
            {
                return false;
            }
            const clean_qt = stripTypeQualifiers(elem_qt);
            const clean_dqt = stripTypeQualifiers(elem_dqt);
            if (mapPrimitiveType(clean_qt) != null or mapPrimitiveType(clean_dqt) != null) continue;
            if (self.enum_underlying_types.contains(clean_qt) or
                self.enum_underlying_types.contains(clean_dqt) or
                isAnonymousEnumQualType(clean_qt) or
                isAnonymousEnumQualType(clean_dqt))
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
                if (!self.isRecordNodeCAbiCompatible(fnode, depth + 1)) return false;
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
        const bare = bareNameAfterColons(clean_name);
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
    fn recordTypeHasOwnedFields(self: *const CppTranslator, clean_name: []const u8, depth: usize) bool {
        if (depth > 16) return false;
        if (self.records_with_owned_fields.contains(clean_name)) return true;
        const bare = bareNameAfterColons(clean_name);
        if (self.concrete_bases_by_name.get(clean_name) orelse self.concrete_bases_by_name.get(bare)) |cbases| {
            for (cbases) |cb| {
                if (self.recordHasDefaultCtor(cb.base_clean_name)) return true;
                if (self.recordTypeHasOwnedFields(cb.base_clean_name, depth + 1)) return true;
            }
        }
        const rnode = self.record_nodes_by_name.get(clean_name) orelse
            self.record_nodes_by_name.get(bare) orelse return false;
        for (ClangAst.getInner(rnode)) |child| {
            if (!std.mem.eql(u8, ClangAst.getKind(child), "FieldDecl")) continue;
            const qt = ClangAst.getQualType(child);
            const dqt = ClangAst.getDesugaredQualType(child);
            if (isPointerType(qt) or isReferenceType(qt)) continue;
            const elem_qt = stripFixedArrayDims(qt);
            const elem_dqt = stripFixedArrayDims(dqt);
            if (isStlVectorType(elem_qt) or isStlVectorType(elem_dqt) or
                isAnyStlStringType(elem_qt) or isAnyStlStringType(elem_dqt) or
                isStlMapType(elem_qt) or isStlMapType(elem_dqt))
            {
                return true;
            }
            const fclean = stripTypeQualifiers(elem_qt);
            if (self.recordHasDefaultCtor(fclean)) return true;
            if (self.recordTypeHasOwnedFields(fclean, depth + 1)) return true;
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
                body_stmt = findCompoundStmt(def);
                break;
            }
        }
        const bs = body_stmt orelse return;

        self.uses_gmock = true;
        try self.recordNamespaceWithTests();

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

        try self.emitNodeComments(node, indent, true);
        try self.writeIndent(indent);
        try self.print("test \"{s}.{s}\" {{\n", .{ fixture_name, test_name });

        try self.writeIndent(indent + 1);
        try self.print("const __body = struct {{\n", .{});
        try self.writeIndent(indent + 2);
        try self.print("fn run(self: *{s}) anyerror!void {{\n", .{try escapeZigIdent(self.arena, fixture_name)});
        try self.pushEnclosingFnLocals(bs, &.{}, &.{ "self", "__body", "run" });
        defer _ = self.enclosing_fn_locals.pop();
        if (!subtreeUsesThis(bs)) {
            try self.writeIndent(indent + 3);
            try self.write("_ = self;\n");
        }
        try self.emitCompoundContents(bs, indent + 3);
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
                        try self.emitExpr(vnode);
                    }
                    try self.write(" }) |__param| {\n");
                    try self.writeIndent(indent + 2);
                    try self.print("try zest_gmock.runParamFixture({s}, __param, __body);\n", .{try escapeZigIdent(self.arena, fixture_name)});
                    try self.writeIndent(indent + 1);
                    try self.write("}\n");
                }
            } else {
                try self.writeIndent(indent + 1);
                try self.print("try zest_gmock.runFixture({s}, __body);\n", .{try escapeZigIdent(self.arena, fixture_name)});
            }
        } else {
            try self.writeIndent(indent + 1);
            try self.print("try zest_gmock.runFixture({s}, __body);\n", .{try escapeZigIdent(self.arena, fixture_name)});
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

        try self.emitNodeComments(node, indent, true);
        try self.writeIndent(indent);
        try self.print("{s}const {s} = struct {{\n", .{ self.declVisibility(), try escapeZigIdent(self.arena, iface.name) });
        try self.writeIndent(indent + 1);
        try self.print("ptr: {s},\n", .{ctx_ptr_ty});
        try self.writeIndent(indent + 1);
        try self.write("vtable: *const VTable,\n\n");
        try self.writeIndent(indent + 1);
        try self.print("const {s} = @This();\n\n", .{try escapeZigIdent(self.arena, iface_self_alias)});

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
            const ret_ty = try self.translateType(m.ret_qt, false);
            try self.emitNodeComments(m.decl_node, indent + 1, true);
            try self.writeIndent(indent + 1);
            try self.print("pub fn {s}(self: {s}", .{ try escapeZigIdent(self.arena, m.zig_name), try escapeZigIdent(self.arena, iface_self_alias) });
            var used_p: std.StringHashMapUnmanaged(void) = .empty;
            var safe_pnames: std.ArrayList([]const u8) = .empty;
            for (m.param_ids, m.param_names, m.param_qts) |pid, pname, pqt| {
                const pty = try self.translateType(pqt, self.indexed_ptr_ids.contains(pid));
                const safe_pn = try self.pickSafeWrapperParamName(pname, &iface_decls, &used_p);
                try used_p.put(self.arena, safe_pn, {});
                try safe_pnames.append(self.arena, safe_pn);
                try self.print(", {s}: {s}", .{ try escapeZigIdent(self.arena, safe_pn), pty });
            }
            try self.print(") {s} {{\n", .{ret_ty});

            try self.writeIndent(indent + 2);
            if (!std.mem.eql(u8, ret_ty, "void")) {
                try self.write("return ");
            }
            try self.print("self.vtable.{s}(self.ptr", .{try escapeZigIdent(self.arena, m.zig_name)});
            for (safe_pnames.items) |pname| {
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
        const self_alias = try escapeZigIdent(self.arena, self.currentSelfAlias());
        const self_ptr = try self.arena.print("{s}{s}", .{ if (iface.all_const) "*const " else "*", self_alias });
        const ctx_ptr = if (iface.all_const) "*const anyopaque" else "*anyopaque";

        try self.writeIndent(indent);
        try self.print("pub fn {s}(self: {s}) {s} {{\n", .{
            try escapeZigIdent(self.arena, as_name),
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
            const ret_ty = try self.translateType(m.ret_qt, false);
            try self.writeIndent(indent + 2);
            try self.print("fn {s}(__ctx: {s}", .{ try escapeZigIdent(self.arena, m.zig_name), ctx_ptr });
            var used_p: std.StringHashMapUnmanaged(void) = .empty;
            var safe_pnames: std.ArrayList([]const u8) = .empty;
            for (m.param_ids, m.param_names, m.param_qts) |pid, pname, pqt| {
                const pty = try self.translateType(pqt, self.indexed_ptr_ids.contains(pid));
                const safe_pn = try self.pickSafeWrapperParamName(pname, &gen_forbidden, &used_p);
                try used_p.put(self.arena, safe_pn, {});
                try safe_pnames.append(self.arena, safe_pn);
                try self.print(", {s}: {s}", .{ try escapeZigIdent(self.arena, safe_pn), pty });
            }
            try self.print(") {s} {{\n", .{ret_ty});
            try self.writeIndent(indent + 3);
            const obj_ptr = try self.arena.print("{s}{s}", .{ if (m.is_const) "*const " else "*", self_alias });
            try self.print("const obj: {s} = @ptrCast(@alignCast(__ctx));\n", .{obj_ptr});
            try self.writeIndent(indent + 3);
            if (!std.mem.eql(u8, ret_ty, "void")) {
                try self.write("return ");
            }
            try self.print("obj.{s}(", .{try escapeZigIdent(self.arena, m.zig_name)});
            for (safe_pnames.items, 0..) |pname, idx| {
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

        // Push this struct's container declarations and unique `@This()` alias
        // onto the active stacks so nested structs pick non-colliding aliases
        // (`<Name>Self`) and synthetic parameters never shadow enclosing decls.
        var rec_decls: std.StringHashMapUnmanaged(void) = .empty;
        try self.collectRecordContainerDeclNames(node, &rec_decls);
        var own_fields: std.StringHashMapUnmanaged(void) = .empty;
        try self.collectRecordFieldNames(node, &own_fields);
        const self_alias_raw = self.record_self_alias_by_id.get(rec_id) orelse
            try self.chooseRecordSelfAlias(record_name, &rec_decls, &own_fields);
        try rec_decls.put(self.arena, self_alias_raw, {});
        try self.enclosing_container_decls.append(self.arena, rec_decls);
        defer _ = self.enclosing_container_decls.pop();
        try self.record_self_aliases.append(self.arena, self_alias_raw);
        defer _ = self.record_self_aliases.pop();
        const self_alias = try escapeZigIdent(self.arena, self_alias_raw);

        // Check if this record inherits from `testing::Test` / `testing::TestWithParam<T>`
        // so `TEST_P` fixtures get `__zest_param_: T` and `pub fn GetParam(...) T`,
        // and fixtures owning `std::vector`/`std::string` fields get an auto `deinit()`.
        var test_param_zig_ty: ?[]const u8 = null;
        var is_gtest_fixture = false;
        for (ClangAst.getBases(node)) |base| {
            const bqt = ClangAst.getQualType(base);
            const clean_bqt = stripTypeQualifiers(bqt);
            if (std.mem.eql(u8, clean_bqt, "testing::Test") or
                std.mem.eql(u8, clean_bqt, "::testing::Test") or
                std.mem.eql(u8, clean_bqt, "Test"))
            {
                is_gtest_fixture = true;
            }
            if (extractTemplateArg1(clean_bqt, &.{
                "testing::TestWithParam<",
                "::testing::TestWithParam<",
                "TestWithParam<",
            })) |pt_raw| {
                is_gtest_fixture = true;
                test_param_zig_ty = try self.translateType(pt_raw, false);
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
                    try escapeZigIdent(self.arena, cb.field_name),
                    cb.base_zig_ty,
                });
            }
        }
        for (inner) |child| {
            if (std.mem.eql(u8, ClangAst.getKind(child), "FieldDecl")) {
                has_fields = true;
                total_struct_fields += 1;
                const fname = ClangAst.getStr(child, "name") orelse continue;
                const fid = ClangAst.getId(child);
                const qt = ClangAst.getQualType(child);
                const dqt = ClangAst.getDesugaredQualType(child);
                const eff_qt = if (shouldPreferDesugaredType(qt, dqt)) dqt else qt;
                const zig_ty = try self.translateType(eff_qt, self.indexed_ptr_ids.contains(fid));
                const is_owned_vec = (isStlVectorType(qt) or isStlVectorType(dqt) or isAnyStlStringType(qt) or isAnyStlStringType(dqt) or isStlMapType(qt) or isStlMapType(dqt)) and
                    !isPointerType(qt) and !isReferenceType(qt);
                if (is_owned_vec) {
                    try owned_vec_fields.append(self.arena, fname);
                }
                try self.emitNodeComments(child, indent, true);
                try self.writeIndent(indent);
                if (is_owned_vec) {
                    try self.print("{s}: {s} = .empty,\n", .{ try escapeZigIdent(self.arena, fname), zig_ty });
                } else {
                    try self.print("{s}: {s},\n", .{ try escapeZigIdent(self.arena, fname), zig_ty });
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
                            if (isStlMapType(ClangAst.getQualType(ch)) or isStlMapType(ClangAst.getDesugaredQualType(ch))) {
                                field_is_map = true;
                            }
                            break;
                        }
                    }
                    try self.writeIndent(indent + 1);
                    if (field_is_map) {
                        self.uses_map_helpers = true;
                        try self.print("zest_map.deinit(&self.{s});\n", .{try escapeZigIdent(self.arena, vfname)});
                    } else {
                        try self.print("self.{s}.deinit({s}.heap.c_allocator);\n", .{
                            try escapeZigIdent(self.arena, vfname),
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
                try self.emitStaticMemberConst(child, indent);
            } else if (std.mem.eql(u8, ck, "CXXConstructorDecl")) {
                if (ClangAst.getBool(child, "explicitlyDeleted")) continue;
                const def = self.out_of_line_defs.get(ClangAst.getId(child)) orelse child;
                if (ClangAst.getBool(def, "explicitlyDeleted")) continue;
                try self.emitConstructor(child, def, indent, rec_id, total_struct_fields);
            } else if (std.mem.eql(u8, ck, "CXXDestructorDecl")) {
                if (ClangAst.getBool(child, "explicitlyDeleted")) continue;
                const def = self.out_of_line_defs.get(ClangAst.getId(child)) orelse child;
                try self.emitDestructor(child, def, indent);
            } else if (std.mem.eql(u8, ck, "CXXMethodDecl") or std.mem.eql(u8, ck, "CXXConversionDecl")) {
                if (ClangAst.getBool(child, "explicitlyDeleted")) continue;
                const def = self.out_of_line_defs.get(ClangAst.getId(child)) orelse child;
                if (ClangAst.getBool(def, "explicitlyDeleted")) continue;
                try self.emitMethod(child, def, indent, record_name);
            } else if (std.mem.eql(u8, ck, "FunctionTemplateDecl")) {
                if (self.anon_record_has_call_op.contains(rec_id)) {
                    try self.emitMemberFunctionTemplate(child, indent, record_name);
                }
            } else if (std.mem.eql(u8, ck, "TypeAliasDecl") or std.mem.eql(u8, ck, "TypedefDecl")) {
                try self.emitTypeAlias(child, indent);
            } else if (std.mem.eql(u8, ck, "EnumDecl") or std.mem.eql(u8, ck, "CXXRecordDecl")) {
                try self.emitDecl(child, indent, record_name);
            }
        }

        // Emit thin forwarding methods for non-overridden public methods inherited
        // from visible concrete base classes so callers can invoke `d.baseMethod()`
        // directly on the Zig derived struct in addition to `d.base.baseMethod()`.
        if (self.concrete_bases_by_id.get(rec_id)) |cbases| {
            try self.emitInheritedForwardingMethods(node, cbases, indent);
        }

        // Emit `as<Base>()` adapters for ALL VTable interfaces this class implements.
        if (self.derived_from_interfaces.get(rec_id)) |base_names| {
            for (base_names) |base_name| {
                try self.emitDerivedInterfaceAdapter(base_name, indent);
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
            try self.emitForwardingForBase(cb.base_clean_name, cb.base_bare_name, &prefix_fields, &defined, indent, 0);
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
        const base_zig_ty = try self.translateType(base_clean, false);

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
                (try mapCppOperatorNameEx(self.arena, raw_mname, true, countParmVarDecls(def))) orelse
                raw_mname;
            if (defined.contains(zig_name)) continue;
            try defined.put(self.arena, zig_name, {});

            const qt = ClangAst.getQualType(def);
            const is_const = std.mem.endsWith(u8, std.mem.trimEnd(u8, qt, " "), "const");
            const ret_qt = extractReturnType(qt);
            const ret_dqt = extractReturnType(ClangAst.getDesugaredQualType(def));
            // Prefer desugared return/param types in forwarding methods because
            // base-scoped aliases (`using Val = int;`) are not in scope on `Derived`.
            const eff_ret_qt = if (ret_dqt.len > 0) ret_dqt else ret_qt;
            const raw_ret_ty = try qualifyBaseMemberZigType(self.arena, try self.translateType(eff_ret_qt, false), base_zig_ty, &base_member_types);
            const returns_err = (self.fn_returns_error.contains(decl_id) or self.fn_returns_error.contains(ClangAst.getId(def))) and
                std.mem.eql(u8, raw_ret_ty, "void");
            const ret_ty = if (returns_err) "!void" else raw_ret_ty;

            const self_alias = try escapeZigIdent(self.arena, self.currentSelfAlias());
            try self.writeIndent(indent);
            try self.print("pub fn {s}(self: {s}{s}", .{
                try escapeZigIdent(self.arena, zig_name),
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
                const pname = try self.pickSafeWrapperParamName(base_pn, defined, &used_fwd_params);
                try used_fwd_params.put(self.arena, pname, {});
                const pqt = ClangAst.getQualType(p);
                const pdqt = ClangAst.getDesugaredQualType(p);
                const eff_pqt = if (pdqt.len > 0) pdqt else pqt;
                const pty = try qualifyBaseMemberZigType(self.arena, try self.translateVarType(eff_pqt, pid), base_zig_ty, &base_member_types);
                try self.print(", {s}: {s}", .{ try escapeZigIdent(self.arena, pname), pty });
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
                try self.print(".{s}", .{try escapeZigIdent(self.arena, pf)});
            }
            try self.print(".{s}(", .{try escapeZigIdent(self.arena, zig_name)});
            for (pnames.items, 0..) |pn, idx| {
                if (idx > 0) try self.write(", ");
                try self.write(try escapeZigIdent(self.arena, pn));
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
                try self.emitForwardingForBase(gb.base_clean_name, gb.base_bare_name, prefix_fields, defined, indent, depth + 1);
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
        } else if (ClangAst.getStr(node, "TemplateInstantiationPattern")) |pat_id| {
            if (self.decl_nodes_by_id.get(pat_id)) |pat_node| {
                const pat_in = ClangAst.getInner(pat_node);
                if (pat_in.len > 0) {
                    try self.emitExpr(pat_in[0]);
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

        const zig_name = self.decl_zig_names.get(ClangAst.getId(decl_node)) orelse "init";
        const body_stmt = findCompoundStmt(def_node);
        const body_stmts = if (body_stmt) |bs| ClangAst.getInner(bs) else &.{};

        const CtorInitItem = struct {
            field_name: []const u8,
            expr: std.json.Value,
        };
        const concrete_bases = self.concrete_bases_by_id.get(owner_rec_id) orelse &.{};

        // Collect CXXCtorInitializers for own fields (`anyInit`) and concrete
        // base-class subobjects (`baseInit`), skipping VTable/GTest bases.
        var inits: std.ArrayList(CtorInitItem) = .empty;
        for (ClangAst.getInner(def_node)) |c| {
            if (!std.mem.eql(u8, ClangAst.getKind(c), "CXXCtorInitializer")) continue;
            const ci_inner = ClangAst.getInner(c);
            if (ci_inner.len == 0) continue;
            if (ClangAst.getAnyInitName(c)) |fname| {
                try inits.append(self.arena, .{ .field_name = fname, .expr = ci_inner[0] });
            } else if (ClangAst.getBaseInitQualType(c)) |bqt| {
                const clean_bqt = stripTypeQualifiers(bqt);
                const bare_bqt = bareNameAfterColons(clean_bqt);
                for (concrete_bases) |cb| {
                    if (std.mem.eql(u8, cb.base_clean_name, clean_bqt) or
                        std.mem.eql(u8, cb.base_bare_name, bare_bqt))
                    {
                        try inits.append(self.arena, .{ .field_name = cb.field_name, .expr = ci_inner[0] });
                        break;
                    }
                }
            }
        }

        try self.emitNodeComments(decl_node, indent, true);
        if (!std.mem.eql(u8, ClangAst.getId(def_node), ClangAst.getId(decl_node))) {
            try self.emitNodeComments(def_node, indent, true);
        }

        const self_alias = try escapeZigIdent(self.arena, self.currentSelfAlias());
        try self.writeIndent(indent);
        try self.print("pub fn {s}(", .{try escapeZigIdent(self.arena, zig_name)});
        const params = try self.emitParamList(def_node, false, false);
        try self.print(") {s} {{\n", .{self_alias});
        try self.pushEnclosingFnLocals(body_stmt, params, &.{"self"});
        defer _ = self.enclosing_fn_locals.pop();

        if (body_stmts.len == 0 and inits.items.len == 0) {
            try self.emitUnusedParamDiscards(params, indent + 1);
            try self.writeIndent(indent + 1);
            try self.write("return undefined;\n");
        } else if (body_stmts.len == 0 and inits.items.len > 0 and inits.items.len >= total_struct_fields) {
            // Pure member/base-initializer constructor covering all fields -> clean struct literal `return .{ ... };`
            try self.emitUnusedParamDiscards(params, indent + 1);
            try self.writeIndent(indent + 1);
            try self.write("return .{\n");
            for (inits.items) |ci| {
                try self.writeIndent(indent + 2);
                try self.print(".{s} = ", .{try escapeZigIdent(self.arena, ci.field_name)});
                try self.emitExpr(ci.expr);
                try self.write(",\n");
            }
            try self.writeIndent(indent + 1);
            try self.write("};\n");
        } else {
            // Body-based or partial-initializer constructor -> `var self: <Self> = undefined; ... return self;`
            const prev_ctor = self.in_ctor_body;
            self.in_ctor_body = true;
            defer self.in_ctor_body = prev_ctor;

            try self.emitUnusedParamDiscards(params, indent + 1);
            try self.writeIndent(indent + 1);
            try self.print("var self: {s} = undefined;\n", .{self_alias});
            for (inits.items) |ci| {
                try self.writeIndent(indent + 1);
                try self.print("self.{s} = ", .{try escapeZigIdent(self.arena, ci.field_name)});
                try self.emitExpr(ci.expr);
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
        const self_alias = try escapeZigIdent(self.arena, self.currentSelfAlias());
        try self.writeIndent(indent);
        try self.print("pub fn deinit(self: *{s}) void {{\n", .{self_alias});
        try self.pushEnclosingFnLocals(body, &.{}, &.{"self"});
        defer _ = self.enclosing_fn_locals.pop();
        if (body) |bs| {
            const stmts = ClangAst.getInner(bs);
            if (stmts.len == 0 or !subtreeUsesThis(bs)) {
                try self.writeIndent(indent + 1);
                try self.write("_ = self;\n");
            }
            if (stmts.len > 0) {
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

        const raw_mname = ClangAst.getStr(decl_node, "name") orelse return;
        const zig_name = self.decl_zig_names.get(ClangAst.getId(decl_node)) orelse
            (try mapCppOperatorNameEx(self.arena, raw_mname, true, countParmVarDecls(def_node))) orelse
            raw_mname;
        const qt = ClangAst.getQualType(def_node);
        const is_const = std.mem.endsWith(u8, std.mem.trimEnd(u8, qt, " "), "const");
        const is_static = std.mem.eql(u8, ClangAst.getStr(decl_node, "storageClass") orelse "", "static");
        const is_pure = ClangAst.getBool(decl_node, "pure");
        const is_variadic = ClangAst.getBool(def_node, "variadic");
        const ret_qt = extractReturnType(qt);
        const raw_ret_ty = try self.translateType(ret_qt, false);
        const decl_id = ClangAst.getId(decl_node);
        const def_id = ClangAst.getId(def_node);
        const returns_err = (self.fn_returns_error.contains(decl_id) or self.fn_returns_error.contains(def_id)) and
            std.mem.eql(u8, raw_ret_ty, "void");
        const ret_ty = if (returns_err) "!void" else raw_ret_ty;
        const prev_ret_ref = self.current_fn_returns_ref;
        self.current_fn_returns_ref = isReferenceType(ret_qt) and !self.isVTableInterfaceRefOrPtr(ret_qt);
        defer self.current_fn_returns_ref = prev_ret_ref;
        const prev_can_try = self.current_fn_can_try;
        self.current_fn_can_try = returns_err;
        defer self.current_fn_can_try = prev_can_try;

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
            const self_alias = try escapeZigIdent(self.arena, self.currentSelfAlias());
            try self.print("self: {s}{s}", .{ if (is_const) "*const " else "*", self_alias });
            has_leading = true;
        }
        const params = try self.emitParamList(def_node, has_leading, false);
        if (is_variadic) {
            if (has_leading or params.len > 0) try self.write(", ");
            try self.write("_zest_varargs: anytype");
        }
        try self.print(") {s} {{\n", .{ret_ty});

        if (findCompoundStmt(def_node)) |bs| {
            try self.pushEnclosingFnLocals(bs, params, if (!is_static) &.{"self"} else &.{});
            defer _ = self.enclosing_fn_locals.pop();
            try self.emitUnusedParamDiscards(params, indent + 1);
            if (is_variadic) {
                try self.writeIndent(indent + 1);
                try self.write("_ = _zest_varargs;\n");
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
                else if (isDependentOrAutoType(pqt))
                    "anytype"
                else
                    try self.translateType(pqt, false);
                try self.active_template_params.put(self.arena, pname, {});
                try tparams.append(self.arena, .{ .name = pname, .is_type = false, .value_zig_type = zig_vty });
                try tparam_names.append(self.arena, pname);
            } else if (std.mem.eql(u8, ck, "FunctionDecl")) {
                if (hasTemplateArgs(child)) {
                    try self.emitFunction(child, indent, false);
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
                const raw_name = ClangAst.getStr(pfn, "name") orelse return;
                const zig_name = self.decl_zig_names.get(ClangAst.getId(node)) orelse
                    self.decl_zig_names.get(ClangAst.getId(pfn)) orelse
                    (try mapCppOperatorNameEx(self.arena, raw_name, false, countParmVarDecls(pfn))) orelse
                    raw_name;
                const qt = ClangAst.getQualType(pfn);
                const ret_ty = try self.translateType(extractReturnType(qt), false);

                try self.emitNodeComments(node, indent, true);
                try self.writeIndent(indent);
                try self.print("{s}fn {s}(", .{ self.declVisibility(), try escapeZigIdent(self.arena, zig_name) });
                for (tparams.items, 0..) |tp, idx| {
                    if (idx > 0) try self.write(", ");
                    if (tp.is_type) {
                        try self.print("comptime {s}: type", .{try escapeZigIdent(self.arena, tp.name)});
                    } else {
                        try self.print("comptime {s}: {s}", .{ try escapeZigIdent(self.arena, tp.name), tp.value_zig_type });
                    }
                }
                const params = try self.emitParamList(pfn, tparams.items.len > 0, false);
                try self.print(") {s} {{\n", .{ret_ty});
                if (findCompoundStmt(pfn)) |bs| {
                    try self.pushEnclosingFnLocals(bs, params, tparam_names.items);
                    defer _ = self.enclosing_fn_locals.pop();
                    try self.emitUnusedParamDiscards(params, indent + 1);
                    try self.emitCompoundContents(bs, indent + 1);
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
                else if (isDependentOrAutoType(pqt))
                    "anytype"
                else
                    try self.translateType(pqt, false);
                try self.active_template_params.put(self.arena, pname, {});
                try tparams.append(self.arena, .{ .name = pname, .is_type = false, .value_zig_type = zig_vty });
                try tparam_names.append(self.arena, pname);
            } else if (std.mem.eql(u8, ck, "CXXMethodDecl")) {
                if (hasTemplateArgs(child)) {
                    try self.emitMethod(child, child, indent, record_name);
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
                    (try mapCppOperatorNameEx(self.arena, raw_name, true, countParmVarDecls(pm))) orelse
                    raw_name;
                const qt = ClangAst.getQualType(pm);
                const is_const = std.mem.endsWith(u8, std.mem.trimEnd(u8, qt, " "), "const");
                const is_static = std.mem.eql(u8, ClangAst.getStr(pm, "storageClass") orelse "", "static");
                const ret_ty = try self.translateType(extractReturnType(qt), false);

                try self.emitNodeComments(node, indent, true);
                try self.writeIndent(indent);
                try self.print("pub fn {s}(", .{try escapeZigIdent(self.arena, mapped_name)});
                var has_leading = false;
                if (!is_static) {
                    const self_alias = try escapeZigIdent(self.arena, self.currentSelfAlias());
                    try self.print("self: {s}{s}", .{ if (is_const) "*const " else "*", self_alias });
                    has_leading = true;
                }
                for (tparams.items) |tp| {
                    if (has_leading) try self.write(", ");
                    if (tp.is_type) {
                        try self.print("comptime {s}: type", .{try escapeZigIdent(self.arena, tp.name)});
                    } else {
                        try self.print("comptime {s}: {s}", .{ try escapeZigIdent(self.arena, tp.name), tp.value_zig_type });
                    }
                    has_leading = true;
                }
                const params = try self.emitParamList(pm, has_leading, false);
                try self.print(") {s} {{\n", .{ret_ty});
                if (findCompoundStmt(pm)) |bs| {
                    try self.pushEnclosingFnLocals(bs, params, tparam_names.items);
                    defer _ = self.enclosing_fn_locals.pop();
                    try self.emitUnusedParamDiscards(params, indent + 1);
                    if (!is_static and !subtreeUsesThis(bs)) {
                        try self.writeIndent(indent + 1);
                        try self.write("_ = self;\n");
                    }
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

        // Skip `INSTANTIATE_TEST_SUITE_P` helper functions (already consumed in Pass 1).
        if (std.mem.startsWith(u8, zig_name, "__zest_gtest_inst_")) return;

        // GoogleTest `TEST(Suite, Name)` marker function -> native Zig `test "Suite.Name" { ... }`!
        if (body != null and std.mem.startsWith(u8, zig_name, "__zest_gtest_test_")) {
            try self.recordNamespaceWithTests();
            const prev_can_try = self.current_fn_can_try;
            self.current_fn_can_try = true;
            defer self.current_fn_can_try = prev_can_try;
            const raw_test = zig_name["__zest_gtest_test_".len..];
            const test_label = try std.mem.replaceOwned(u8, self.arena, raw_test, "__", ".");
            try self.writeIndent(indent);
            try self.print("test \"{s}\" {{\n", .{test_label});
            try self.pushEnclosingFnLocals(body.?, &.{}, &.{});
            defer _ = self.enclosing_fn_locals.pop();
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
        const eff_ret_qt = if (shouldPreferDesugaredType(ret_qt, ret_dqt))
            ret_dqt
        else
            ret_qt;
        const raw_ret_ty = try self.translateType(eff_ret_qt, false);
        const returns_err = self.fn_returns_error.contains(id) and std.mem.eql(u8, raw_ret_ty, "void");
        const ret_ty = if (returns_err) "!void" else raw_ret_ty;
        const prev_ret_ref = self.current_fn_returns_ref;
        self.current_fn_returns_ref = isReferenceType(ret_qt) and !self.isVTableInterfaceRefOrPtr(ret_qt);
        defer self.current_fn_returns_ref = prev_ret_ref;
        const prev_can_try = self.current_fn_can_try;
        self.current_fn_can_try = returns_err;
        defer self.current_fn_can_try = prev_can_try;
        const prev_sw_lbl = self.active_switch_break_label;
        self.active_switch_break_label = null;
        defer self.active_switch_break_label = prev_sw_lbl;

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
        // (variadic `args: anytype` or GTest `!void` error unions).
        const emit_export_c = eff_extern_c and !is_variadic and !returns_err;
        if (emit_export_c) {
            try self.print("{s}export fn {s}(", .{ self.declVisibility(), try escapeZigIdent(self.arena, zig_name) });
        } else {
            try self.print("{s}fn {s}(", .{ self.declVisibility(), try escapeZigIdent(self.arena, zig_name) });
        }
        const params = try self.emitParamList(node, false, false);
        if (is_variadic) {
            if (params.len > 0) try self.write(", ");
            try self.write("_zest_varargs: anytype");
        }
        if (emit_export_c) {
            try self.print(") callconv(.c) {s} {{\n", .{ret_ty});
        } else {
            try self.print(") {s} {{\n", .{ret_ty});
        }
        try self.pushEnclosingFnLocals(body.?, params, if (is_variadic) &.{"_zest_varargs"} else &.{});
        defer _ = self.enclosing_fn_locals.pop();
        try self.emitUnusedParamDiscards(params, indent + 1);
        if (is_variadic) {
            try self.writeIndent(indent + 1);
            try self.write("_ = _zest_varargs;\n");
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
        /// True when this parameter is a by-value owned `std::map`/`std::unordered_map`,
        /// requiring `var p = p_arg; defer zest_map.deinit(&p);` at function entry.
        is_owned_map: bool = false,
    };

    fn emitParamList(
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

        const body_stmt = findCompoundStmt(fn_node);
        if (body_stmt) |bs| {
            try self.collectResolvedFnLocalNames(bs, &used_param_names);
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
            const eff_qt = if (shouldPreferDesugaredType(qt, dqt))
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
            const is_owned_map = !is_extern_c_proto and
                !self.ref_var_ids.contains(pid) and
                !isPointerType(qt) and
                (isStlMapType(qt) or isStlMapType(dqt));
            const is_reassigned = (!is_extern_c_proto and
                !self.ref_var_ids.contains(pid) and
                self.mutated_var_ids.contains(pid)) or is_owned_map;

            var chosen_arg_name: []const u8 = "";
            if (is_reassigned) {
                chosen_arg_name = try self.pickUniqueParamShadowName(pname, &used_param_names);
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
                .is_owned_map = is_owned_map,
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
                if (p.is_owned_map) {
                    self.uses_map_helpers = true;
                    try self.writeIndent(indent);
                    try self.print("defer zest_map.deinit(&{s});\n", .{try escapeZigIdent(self.arena, p.name)});
                }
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
                const dk = ClangAst.getKind(d);
                if (std.mem.eql(u8, dk, "VarDecl")) {
                    try self.emitLocalVarDecl(d, indent);
                } else if (std.mem.eql(u8, dk, "DecompositionDecl")) {
                    try self.emitDecompositionDecl(d, indent);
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
            if (self.active_switch_break_label) |lbl| {
                try self.print("break :{s};\n", .{lbl});
            } else {
                try self.write("break;\n");
            }
        } else if (std.mem.eql(u8, kind, "ContinueStmt")) {
            try self.writeIndent(indent);
            try self.write("continue;\n");
        } else if (std.mem.eql(u8, kind, "NullStmt")) {
            // No-op
        } else if (std.mem.eql(u8, kind, "AttributedStmt")) {
            // Unwrap C++ statement attributes (e.g. `[[fallthrough]];`, `[[likely]]`).
            for (ClangAst.getInner(node)) |c| {
                const ck = ClangAst.getKind(c);
                if (!std.mem.endsWith(u8, ck, "Attr")) {
                    try self.emitStmt(c, indent);
                }
            }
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
                // Take `&target` for simple lvalues (`DeclRefExpr`/`MemberExpr`) so
                // Zig never rejects `_ = local_var;` as `pointless discard` while
                // still marking otherwise-unused parameters/locals as referenced.
                const tu = unwrapCastsAndParens(target);
                const tk = ClangAst.getKind(tu);
                if (std.mem.eql(u8, tk, "DeclRefExpr") or std.mem.eql(u8, tk, "MemberExpr")) {
                    try self.write("_ = &");
                    try self.emitExpr(tu);
                    try self.write("; // TODO(memory): free slice with known length\n");
                } else {
                    try self.write("_ = ");
                    try self.emitExpr(target);
                    try self.write("; // TODO(memory): free slice with known length\n");
                }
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
        const eff_qt = if (shouldPreferDesugaredType(qt, dqt))
            dqt
        else
            qt;
        const inner = ClangAst.getInner(node);

        // Function-local `static` variables (`static T x = init;`) MUST live in
        // Zig static container storage (`const _static_x = struct { var val: T = ...; };`)
        // rather than a stack `var`, so returning `&x` never returns an expired
        // stack address, uninitialized statics are zero-initialized per C++ rules,
        // and non-trivial/runtime initializers run lazily once on first entry.
        if (std.mem.eql(u8, ClangAst.getStr(node, "storageClass") orelse "", "static")) {
            var container_name = try self.arena.print("_static_{s}", .{name});
            if (self.shadowsEnclosingDecl(container_name) or self.shadowsEnclosingFnLocal(container_name)) {
                self.static_local_container_seq += 1;
                container_name = try self.arena.print("_static_{s}_{d}", .{ name, self.static_local_container_seq });
            }
            const escaped_cname = try escapeZigIdent(self.arena, container_name);
            const static_path = try self.arena.print("{s}.val", .{escaped_cname});
            if (vid.len > 0) {
                try self.static_local_var_paths.put(self.arena, vid, static_path);
            }
            const eff_indexed = self.indexed_ptr_ids.contains(vid);
            const eff_nullable = self.nullable_ptr_ids.contains(vid);
            const is_ref_st = isReferenceType(qt) and !self.isVTableInterfaceRefOrPtr(qt);
            const is_dep_auto_st = inner.len > 0 and isDependentOrAutoType(eff_qt);
            const zig_ty = if (is_dep_auto_st) "" else try self.translateTypeFull(eff_qt, eff_indexed, eff_nullable, false);
            const is_vec_st = (isStlVectorType(qt) or isStlVectorType(dqt) or isAnyStlStringType(qt) or isAnyStlStringType(dqt)) and !isPointerType(qt) and !isReferenceType(qt);
            const is_map_st = (isStlMapType(qt) or isStlMapType(dqt)) and !isPointerType(qt) and !isReferenceType(qt);
            const is_opt_st = (isStlOptionalType(qt) or isSmartPtrType(qt) or isSmartPtrType(dqt)) and !isPointerType(qt) and !isReferenceType(qt);
            const comptime_init = if (inner.len == 0)
                !self.typeHasConstructor(qt)
            else
                (!is_ref_st and self.isStaticComptimeSafeInit(inner[0]));

            try self.emitNodeComments(node, indent, false);
            try self.writeIndent(indent);
            if (comptime_init) {
                try self.print("const {s} = struct {{\n", .{escaped_cname});
                try self.writeIndent(indent + 1);
                if (is_dep_auto_st) {
                    try self.write("var val = ");
                } else {
                    try self.print("var val: {s} = ", .{zig_ty});
                }
                if (inner.len > 0) {
                    if (!(try self.tryEmitFixedArrayStringInit(eff_qt, inner[0]))) {
                        try self.emitExpr(inner[0]);
                    }
                } else if (is_vec_st or is_map_st) {
                    try self.write(".empty");
                } else if (is_opt_st or isPointerType(eff_qt)) {
                    try self.write("null");
                } else if (std.mem.eql(u8, zig_ty, "bool")) {
                    try self.write("false");
                } else if (zigIntInfo(zig_ty) != null or isFloatZigType(zig_ty)) {
                    try self.write("0");
                } else {
                    self.uses_std = true;
                    try self.print("{s}.mem.zeroes({s})", .{ self.std_alias, zig_ty });
                }
                try self.write(";\n");
                try self.writeIndent(indent);
                try self.write("};\n");
            } else {
                // Runtime-evaluated C++ function-local static (or class with user
                // default ctor / `static const T&`): emit one-time lazy init.
                try self.print("const {s} = struct {{\n", .{escaped_cname});
                try self.writeIndent(indent + 1);
                try self.write("var initialized: bool = false;\n");
                try self.writeIndent(indent + 1);
                if (is_dep_auto_st) {
                    try self.write("var val: @TypeOf(");
                    if (is_ref_st) {
                        try self.emitArgForRef(inner[0]);
                    } else {
                        try self.emitExpr(inner[0]);
                    }
                    try self.write(") = undefined;\n");
                } else {
                    try self.print("var val: {s} = undefined;\n", .{zig_ty});
                }
                try self.writeIndent(indent);
                try self.write("};\n");
                try self.writeIndent(indent);
                try self.print("if (!{s}.initialized) {{\n", .{escaped_cname});
                try self.writeIndent(indent + 1);
                try self.print("{s}.val = ", .{escaped_cname});
                if (inner.len > 0) {
                    if (is_ref_st) {
                        try self.emitArgForRef(inner[0]);
                    } else if (!(try self.tryEmitFixedArrayStringInit(eff_qt, inner[0]))) {
                        try self.emitExpr(inner[0]);
                    }
                } else {
                    // 0-arg user constructor (`static Foo inst;`)
                    try self.print("{s}.init()", .{zig_ty});
                }
                try self.write(";\n");
                try self.writeIndent(indent + 1);
                try self.print("{s}.initialized = true;\n", .{escaped_cname});
                try self.writeIndent(indent);
                try self.write("}\n");
            }
            return;
        }

        const is_new_array = self.new_array_var_ids.contains(vid);
        const is_new_single = self.new_single_var_ids.contains(vid);
        const is_lambda = self.lambda_var_ids.contains(vid);
        const is_vec = (isStlVectorType(qt) or isStlVectorType(dqt) or isAnyStlStringType(qt) or isAnyStlStringType(dqt)) and !isPointerType(qt) and !isReferenceType(qt);
        const is_map = (isStlMapType(qt) or isStlMapType(dqt)) and !isPointerType(qt) and !isReferenceType(qt);
        const is_owned_container = is_vec or is_map;
        const is_dtor_obj = !is_owned_container and !isPointerType(qt) and !isReferenceType(qt) and
            !isStlLiftedType(qt) and !isStlLiftedType(dqt) and
            !isStlOptionalType(qt) and !isCheckedNumericType(dqt) and
            !isSmartPtrType(qt) and !isSmartPtrType(dqt) and
            !isStlTupleType(qt) and !isStlTupleType(dqt) and
            !isStlPairType(qt) and !isStlPairType(dqt) and
            self.typeHasDestructor(qt);
        const is_mut = self.mutated_var_ids.contains(vid) or is_owned_container or is_dtor_obj;
        const is_ref = isReferenceType(qt) and !self.isVTableInterfaceRefOrPtr(qt);
        const kw = if (is_mut) "var" else "const";

        try self.emitNodeComments(node, indent, false);
        try self.writeIndent(indent);
        const is_dep_auto = inner.len > 0 and isDependentOrAutoType(eff_qt);
        if (is_lambda or is_dep_auto) {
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
                } else if (!(try self.tryEmitFixedArrayStringInit(eff_qt, inner[0]))) {
                    try self.emitExpr(inner[0]);
                }
            }
        } else if (is_owned_container) {
            try self.write(".empty");
        } else if ((isStlOptionalType(qt) or isSmartPtrType(qt) or isSmartPtrType(dqt)) and !isPointerType(qt) and !isReferenceType(qt)) {
            try self.write("null");
        } else {
            try self.write("undefined");
        }
        try self.write(";\n");

        // Automatic RAII lowering:
        // - `std::map<K, V>` / `std::unordered_map<K, V>` -> `defer zest_map.deinit(&m);`
        // - `std::vector<T>` / `DataVector<T>` -> `defer v.deinit(c_allocator);`
        // - User class with destructor -> `defer x.deinit();`
        // When a local RAII object is returned on at least one path (directly or
        // via `std::move`), guard `defer` with `var <name>_moved: bool = false;`
        // so early-return paths free cleanly without causing UAF on the return path.
        if (is_owned_container or is_dtor_obj) {
            if (self.returned_var_ids.contains(vid)) {
                const moved_flag = try self.arena.print("{s}_moved", .{name});
                try self.raii_moved_var_names.put(self.arena, vid, moved_flag);
                try self.writeIndent(indent);
                try self.print("var {s}: bool = false;\n", .{try escapeZigIdent(self.arena, moved_flag)});
                try self.writeIndent(indent);
                if (is_map) {
                    self.uses_map_helpers = true;
                    try self.print("defer if (!{s}) zest_map.deinit(&{s});\n", .{
                        try escapeZigIdent(self.arena, moved_flag),
                        try escapeZigIdent(self.arena, name),
                    });
                } else if (is_vec) {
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
            } else if (is_map) {
                self.uses_map_helpers = true;
                try self.writeIndent(indent);
                try self.print("defer zest_map.deinit(&{s});\n", .{try escapeZigIdent(self.arena, name)});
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

    /// Emits a NUL-padded Zig array literal when a C/C++ fixed byte or wide-char
    /// array (`char[N]`, `uint8_t[N]`, `signed char[N]`, `wchar_t[N]`) is
    /// initialized directly from a `StringLiteral`, re-encoding C escapes / wide
    /// codepoints into valid Zig literals and preserving exact C array length.
    fn tryEmitFixedArrayStringInit(
        self: *CppTranslator,
        var_qt: []const u8,
        init_expr: std.json.Value,
    ) anyerror!bool {
        const u = unwrapCastsAndParens(init_expr);
        if (!std.mem.eql(u8, ClangAst.getKind(u), "StringLiteral")) return false;
        const raw_s = ClangAst.getStr(u, "value") orelse "\"\"";

        if (extractFixedWCharArrayLen(var_qt)) |arr_len| {
            const cps = try decodeWideStringLiteral(self.arena, raw_s);
            if (arr_len < cps.len) return false;
            const formatted = try formatWideCodepoints(self.arena, cps, arr_len);
            try self.write(formatted);
            return true;
        }

        const info = extractFixedByteArrayInfo(var_qt) orelse return false;

        const enc = try reencodeCStringLiteralForZig(self.arena, raw_s);
        if (info.len < enc.byte_len) return false;
        const pad = info.len - enc.byte_len;
        if (info.is_signed) {
            try self.print("@as([{d}]i8, @bitCast(@as([{d}]u8, ", .{ info.len, info.len });
        }
        if (pad == 0) {
            try self.print("({s}).*", .{enc.zig_quoted});
        } else if (pad == 1) {
            try self.print("({s} ++ \"\\x00\").*", .{enc.zig_quoted});
        } else {
            try self.print("({s} ++ (\"\\x00\" ** {d})).*", .{ enc.zig_quoted, pad });
        }
        if (info.is_signed) {
            try self.write(")))");
        }
        return true;
    }

    /// Lowers a standalone C++17 structured binding (`auto [a, b] = expr;` /
    /// `const auto& [a, b] = expr;` / `auto& [a, b] = expr;`) over a tuple,
    /// pair, aggregate struct, or fixed array into a synthetic `__decomp_N`
    /// local followed by per-binding `const`/`var` (or mutable pointer-ref)
    /// declarations. Unused bindings are elided cleanly.
    fn emitDecompositionDecl(self: *CppTranslator, node: std.json.Value, indent: usize) anyerror!void {
        const inner = ClangAst.getInner(node);
        var init_expr: ?std.json.Value = null;
        for (inner) |c| {
            if (!std.mem.eql(u8, ClangAst.getKind(c), "BindingDecl")) {
                init_expr = c;
                break;
            }
        }
        const ie = init_expr orelse return;
        const qt = ClangAst.getQualType(node);
        const is_ref = isReferenceType(qt);
        const is_mut_ref = is_ref and !isConstPointee(qt);
        const decomp_name = try self.arena.print("__decomp_{d}", .{self.decomp_counter});
        self.decomp_counter += 1;

        try self.writeIndent(indent);
        if (is_mut_ref) {
            try self.print("const {s} = ", .{decomp_name});
            try self.emitArgForRef(ie);
            try self.write(";\n");
            try self.emitDecompositionBindings(node, decomp_name, true, true, indent);
        } else if (is_ref and std.mem.eql(u8, ClangAst.getStr(ie, "valueCategory") orelse "", "lvalue")) {
            try self.print("const {s} = ", .{decomp_name});
            try self.emitArgForRef(ie);
            try self.write(";\n");
            try self.emitDecompositionBindings(node, decomp_name, true, false, indent);
        } else {
            try self.print("const {s} = ", .{decomp_name});
            try self.emitExpr(ie);
            try self.write(";\n");
            try self.emitDecompositionBindings(node, decomp_name, false, false, indent);
        }
    }

    /// Emits per-binding declarations unpacking `base_name` for each used
    /// `BindingDecl` inside `decomp_node` (shared by standalone structured
    /// bindings and range-for `for (const auto& [a, b] : items)` loops).
    fn emitDecompositionBindings(
        self: *CppTranslator,
        decomp_node: std.json.Value,
        base_name: []const u8,
        base_is_ptr: bool,
        is_mut_ref: bool,
        indent: usize,
    ) anyerror!void {
        const qt = ClangAst.getQualType(decomp_node);
        const dqt = ClangAst.getDesugaredQualType(decomp_node);
        const is_tuple = isStlTupleType(qt) or isStlTupleType(dqt);
        const is_pair = isStlPairType(qt) or isStlPairType(dqt);

        var binding_idx: usize = 0;
        var emitted_any = false;
        for (ClangAst.getInner(decomp_node)) |c| {
            if (!std.mem.eql(u8, ClangAst.getKind(c), "BindingDecl")) continue;
            defer binding_idx += 1;

            const bid = ClangAst.getId(c);
            const raw_bname = ClangAst.getStr(c, "name") orelse continue;
            if (!self.used_binding_ids.contains(bid)) continue;

            emitted_any = true;
            const bname = self.decl_zig_names.get(bid) orelse raw_bname;
            const b_mut = !is_mut_ref and self.mutated_var_ids.contains(bid);
            const kw = if (b_mut) "var" else "const";
            const ref_pfx: []const u8 = if (is_mut_ref) "&" else "";

            try self.writeIndent(indent);
            try self.print("{s} {s} = {s}{s}", .{
                kw,
                try escapeZigIdent(self.arena, bname),
                ref_pfx,
                base_name,
            });
            if (is_pair) {
                try self.write(if (binding_idx == 0) ".first;\n" else ".second;\n");
            } else if (is_tuple) {
                if (base_is_ptr) {
                    try self.print(".*[{d}];\n", .{binding_idx});
                } else {
                    try self.print("[{d}];\n", .{binding_idx});
                }
            } else if (findBindingMemberFieldName(c)) |field_name| {
                try self.print(".{s};\n", .{try escapeZigIdent(self.arena, field_name)});
            } else {
                if (base_is_ptr) {
                    try self.print(".*[{d}];\n", .{binding_idx});
                } else {
                    try self.print("[{d}];\n", .{binding_idx});
                }
            }
        }
        if (!emitted_any) {
            try self.writeIndent(indent);
            try self.print("_ = {s};\n", .{base_name});
        }
    }

    /// Lowers C++11/20 range-based `for (T x : range)` / `for (T& x : range)`
    /// and C++17 structured-binding `for (const auto& [a, b] : range)` loops
    /// into native Zig `for (slice) |x|` / `for (&arr) |*x|`, handling by-value
    /// array references, `const std::span&` derefs, unused captures (`|_|`),
    /// and mutated by-value loop variables (shadowed into `var`).
    fn emitCXXForRangeStmt(self: *CppTranslator, node: std.json.Value, indent: usize) anyerror!void {
        const inner = ClangAst.getInner(node);
        if (inner.len < 2) return;
        const prev_sw_lbl = self.active_switch_break_label;
        self.active_switch_break_label = null;
        defer self.active_switch_break_label = prev_sw_lbl;

        var range_expr: ?std.json.Value = null;
        var loop_var: ?std.json.Value = null;
        var loop_decomp: ?std.json.Value = null;
        const body_stmt = inner[inner.len - 1];

        for (inner[0 .. inner.len - 1]) |child| {
            if (!std.mem.eql(u8, ClangAst.getKind(child), "DeclStmt")) continue;
            const d_inner = ClangAst.getInner(child);
            if (d_inner.len == 0) continue;
            const vd = d_inner[0];
            const vk = ClangAst.getKind(vd);
            if (std.mem.eql(u8, vk, "DecompositionDecl")) {
                loop_decomp = vd;
                continue;
            }
            if (!std.mem.eql(u8, vk, "VarDecl")) continue;
            const vname = ClangAst.getStr(vd, "name") orelse "";
            if (std.mem.startsWith(u8, vname, "__range")) {
                const vd_in = ClangAst.getInner(vd);
                if (vd_in.len > 0) range_expr = vd_in[0];
            } else if (!std.mem.startsWith(u8, vname, "__")) {
                loop_var = vd;
            }
        }

        const re = range_expr orelse return;
        const lv_is_ref: bool = if (loop_decomp) |ld|
            (isReferenceType(ClangAst.getQualType(ld)) and !isConstPointee(ClangAst.getQualType(ld)))
        else if (loop_var) |lv|
            self.ref_var_ids.contains(ClangAst.getId(lv))
        else
            return;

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
        if (loop_decomp) |ld| {
            var any_used = false;
            for (ClangAst.getInner(ld)) |c| {
                if (std.mem.eql(u8, ClangAst.getKind(c), "BindingDecl") and
                    self.used_binding_ids.contains(ClangAst.getId(c)))
                {
                    any_used = true;
                    break;
                }
            }
            if (!any_used) {
                try self.write("_| {\n");
                try self.emitStmtBody(body_stmt, indent + 1);
            } else {
                const decomp_name = try self.arena.print("__decomp_{d}", .{self.decomp_counter});
                self.decomp_counter += 1;
                if (lv_is_ref) try self.write("*");
                try self.print("{s}| {{\n", .{decomp_name});
                try self.emitDecompositionBindings(ld, decomp_name, lv_is_ref, lv_is_ref, indent + 1);
                try self.emitStmtBody(body_stmt, indent + 1);
            }
            try self.writeIndent(indent);
            try self.write("}\n");
            return;
        }
        const lv = loop_var.?;
        const lvid = ClangAst.getId(lv);
        const lv_raw = ClangAst.getStr(lv, "name") orelse "item";
        const lv_name = self.decl_zig_names.get(lvid) orelse lv_raw;
        // Clang leaves `isUsed: false` on range-for loop variables inside
        // uninstantiated `FunctionTemplateDecl` patterns even when the loop body
        // references them; check the body AST so `|elem|` never degrades to `|_|`.
        const lv_is_used = ClangAst.getBool(lv, "isUsed") or
            subtreeUsesDeclId(body_stmt, lvid) or
            subtreeUsesUnresolvedName(body_stmt, lv_raw);
        const lv_val_mutated = !lv_is_ref and self.mutated_var_ids.contains(lvid);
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
        const prev_sw_lbl = self.active_switch_break_label;
        self.active_switch_break_label = null;
        defer self.active_switch_break_label = prev_sw_lbl;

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

        const prev_sw_lbl = self.active_switch_break_label;
        self.active_switch_break_label = null;
        defer self.active_switch_break_label = prev_sw_lbl;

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
        const prev_sw_lbl = self.active_switch_break_label;
        self.active_switch_break_label = null;
        defer self.active_switch_break_label = prev_sw_lbl;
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

    /// Emits a C/C++ `switch` statement as a Zig `switch`, handling:
    /// - Both `CompoundStmt` and single-statement (`switch (x) default: return 1;`)
    ///   switch bodies.
    /// - Stacked case labels (`case 1: [[fallthrough]]; case 2: stmt; break;`)
    ///   encoded as nested `CaseStmt`/`DefaultStmt` chains or consecutive empty
    ///   case arms, coalesced into a single Zig multi-value prong (`1, 2 => { ... }`).
    /// - Non-empty fallthrough (`case 1: x += 1; case 2: x += 2; break;`), lowered
    ///   via Zig labeled switch (`sw_loop_N: switch (...) { 1 => { ... continue :sw_loop_N 2; }, ... }`)
    ///   when falling through into a `case`, or by inlining the `default:` arm body
    ///   when falling through into `default:`.
    /// - Trailing `break;` stripping (including empty `case 0: break;` arms) and
    ///   labeled arm blocks (`sw_N: { ... break :sw_N; }`) for early `break;` so
    ///   switch breaks never escape into an enclosing `while`/`for` loop while
    ///   preserving inner-loop `break;` and outer-loop `continue;`.
    fn emitSwitchStmt(self: *CppTranslator, node: std.json.Value, indent: usize) anyerror!void {
        const inner = ClangAst.getInner(node);
        if (inner.len < 2) return;
        const cond = inner[0];
        const body = inner[1];

        const CaseLabel = struct {
            lhs: std.json.Value,
            rhs: ?std.json.Value = null,
        };
        const SwitchArm = struct {
            labels: []const CaseLabel,
            stmts: []const std.json.Value,
            is_default: bool,
            falls_through: bool,
        };

        const single_body_stmt = [_]std.json.Value{body};
        const stmts: []const std.json.Value = if (std.mem.eql(u8, ClangAst.getKind(body), "CompoundStmt"))
            ClangAst.getInner(body)
        else
            &single_body_stmt;

        // Pass 1: collect all switch arms into a flat slice so we know whether any
        // non-empty arm falls through to a subsequent case (requiring a labeled switch).
        var arms: std.ArrayList(SwitchArm) = .empty;
        var has_else = false;
        var idx: usize = 0;
        while (idx < stmts.len) {
            const st = stmts[idx];
            const sk = ClangAst.getKind(st);
            if (!std.mem.eql(u8, sk, "CaseStmt") and !std.mem.eql(u8, sk, "DefaultStmt")) {
                idx += 1;
                continue;
            }

            var case_vals: std.ArrayList(CaseLabel) = .empty;
            var arm_stmts: std.ArrayList(std.json.Value) = .empty;
            var is_default = false;
            var hit_trailing_break = false;
            var ended_at_next_case = false;

            var collecting_arm = true;
            while (collecting_arm and idx < stmts.len) {
                var cur: ?std.json.Value = stmts[idx];
                while (cur) |cnode| {
                    const ck = ClangAst.getKind(cnode);
                    const ci = ClangAst.getInner(cnode);
                    if (std.mem.eql(u8, ck, "CaseStmt")) {
                        if (ci.len >= 3) {
                            try case_vals.append(self.arena, .{ .lhs = ci[0], .rhs = ci[1] });
                            cur = ci[2];
                        } else if (ci.len >= 2) {
                            try case_vals.append(self.arena, .{ .lhs = ci[0] });
                            cur = ci[1];
                        } else if (ci.len == 1) {
                            try case_vals.append(self.arena, .{ .lhs = ci[0] });
                            cur = null;
                        } else {
                            cur = null;
                        }
                    } else if (std.mem.eql(u8, ck, "DefaultStmt")) {
                        is_default = true;
                        cur = if (ci.len >= 1) ci[0] else null;
                    } else {
                        if (std.mem.eql(u8, ck, "BreakStmt")) {
                            hit_trailing_break = true;
                        } else if (!isEmptyOrFallthroughStmt(cnode)) {
                            try arm_stmts.append(self.arena, cnode);
                        }
                        cur = null;
                    }
                }
                idx += 1;
                if (hit_trailing_break) break;

                collecting_arm = false;
                while (idx < stmts.len) {
                    const nk = ClangAst.getKind(stmts[idx]);
                    if (std.mem.eql(u8, nk, "BreakStmt")) {
                        hit_trailing_break = true;
                        idx += 1;
                        break;
                    }
                    if (std.mem.eql(u8, nk, "CaseStmt") or std.mem.eql(u8, nk, "DefaultStmt")) {
                        // Empty arm (or only `NullStmt`/`[[fallthrough]];`) falling
                        // straight into the next case label: coalesce into one prong.
                        if (arm_stmts.items.len == 0) {
                            collecting_arm = true;
                        } else {
                            ended_at_next_case = true;
                        }
                        break;
                    }
                    if (!isEmptyOrFallthroughStmt(stmts[idx])) {
                        try arm_stmts.append(self.arena, stmts[idx]);
                    }
                    idx += 1;
                }
            }

            if (!is_default and case_vals.items.len == 0) continue;
            if (is_default) has_else = true;

            const last_exits = arm_stmts.items.len > 0 and stmtAlwaysTerminates(arm_stmts.items[arm_stmts.items.len - 1]);
            const falls_through = ended_at_next_case and !hit_trailing_break and !last_exits;

            try arms.append(self.arena, .{
                .labels = try case_vals.toOwnedSlice(self.arena),
                .stmts = try arm_stmts.toOwnedSlice(self.arena),
                .is_default = is_default,
                .falls_through = falls_through,
            });
        }

        // Determine if any arm falls through into a subsequent non-default case arm
        // (which uses Zig's native labeled `continue :sw_loop_N <label>;`).
        var needs_switch_label = false;
        for (arms.items, 0..) |arm, ai| {
            if (arm.falls_through and ai + 1 < arms.items.len and !arms.items[ai + 1].is_default and arms.items[ai + 1].labels.len > 0) {
                needs_switch_label = true;
                break;
            }
        }
        const switch_lbl: ?[]const u8 = if (needs_switch_label) blk: {
            const lbl = try self.arena.print("sw_loop_{d}", .{self.next_switch_lbl_id});
            self.next_switch_lbl_id += 1;
            break :blk lbl;
        } else null;

        // Pass 2: emit the Zig switch and each prong.
        try self.writeIndent(indent);
        if (switch_lbl) |slbl| {
            try self.print("{s}: switch (", .{slbl});
        } else {
            try self.write("switch (");
        }
        try self.emitExpr(cond);
        try self.write(") {\n");

        for (arms.items, 0..) |arm, ai| {
            try self.writeIndent(indent + 1);
            if (arm.is_default) {
                try self.write("else");
            } else {
                for (arm.labels, 0..) |cv, cidx| {
                    if (cidx > 0) try self.write(", ");
                    try self.emitSwitchCaseValue(cv.lhs);
                    if (cv.rhs) |rhs| {
                        try self.write("...");
                        try self.emitSwitchCaseValue(rhs);
                    }
                }
            }

            // Determine fallthrough target if `arm.falls_through` is true:
            // - Into a non-default case arm: `continue :sw_loop_N <target_lhs>;`
            // - Into a `default:` arm (Zig cannot `continue :sw else`): inline the
            //   default arm's statements directly at the end of this arm!
            var inline_next_arm: ?usize = null;
            var continue_target_label: ?std.json.Value = null;
            if (arm.falls_through and ai + 1 < arms.items.len) {
                const next_arm = arms.items[ai + 1];
                if (!next_arm.is_default and next_arm.labels.len > 0) {
                    continue_target_label = next_arm.labels[0].lhs;
                } else if (next_arm.is_default) {
                    inline_next_arm = ai + 1;
                }
            }

            var needs_sw_break_label = false;
            for (arm.stmts) |arm_s| {
                if (stmtContainsSwitchBreak(arm_s)) {
                    needs_sw_break_label = true;
                    break;
                }
            }
            if (!needs_sw_break_label and inline_next_arm != null) {
                for (arms.items[inline_next_arm.?].stmts) |arm_s| {
                    if (stmtContainsSwitchBreak(arm_s)) {
                        needs_sw_break_label = true;
                        break;
                    }
                }
            }

            const prev_sw_lbl = self.active_switch_break_label;
            defer self.active_switch_break_label = prev_sw_lbl;

            if (arm.stmts.len == 0 and continue_target_label == null and inline_next_arm == null) {
                try self.write(" => {},\n");
            } else {
                if (needs_sw_break_label) {
                    const sw_lbl = try self.arena.print("sw_{d}", .{self.next_switch_lbl_id});
                    self.next_switch_lbl_id += 1;
                    self.active_switch_break_label = sw_lbl;
                    try self.print(" => {s}: {{\n", .{sw_lbl});
                } else {
                    self.active_switch_break_label = null;
                    try self.write(" => {\n");
                }
                for (arm.stmts) |arm_s| {
                    try self.emitStmt(arm_s, indent + 2);
                }
                if (continue_target_label) |target_lhs| {
                    try self.writeIndent(indent + 2);
                    try self.print("continue :{s} ", .{switch_lbl.?});
                    try self.emitSwitchCaseValue(target_lhs);
                    try self.write(";\n");
                } else if (inline_next_arm) |next_idx| {
                    const next_arm = arms.items[next_idx];
                    for (next_arm.stmts) |ns| {
                        try self.emitStmt(ns, indent + 2);
                    }
                    if (next_arm.falls_through and next_idx + 1 < arms.items.len and
                        !arms.items[next_idx + 1].is_default and arms.items[next_idx + 1].labels.len > 0)
                    {
                        try self.writeIndent(indent + 2);
                        try self.print("continue :{s} ", .{switch_lbl.?});
                        try self.emitSwitchCaseValue(arms.items[next_idx + 1].labels[0].lhs);
                        try self.write(";\n");
                    }
                }
                try self.writeIndent(indent + 1);
                try self.write("},\n");
            }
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
        // Unwrap ConstantExpr to preserve named enum tag `.ok` while emitting
        // anonymous enum constants (`pub const MODE_A: i32 = 1;`) directly.
        if (std.mem.eql(u8, ClangAst.getKind(val_node), "ConstantExpr") and inner.len > 0) {
            const sub = unwrapCastsAndParens(inner[0]);
            if (std.mem.eql(u8, ClangAst.getKind(sub), "DeclRefExpr")) {
                if (ClangAst.getRefDecl(sub)) |rd| {
                    if (self.enum_consts.get(ClangAst.getId(rd))) |ec| {
                        const eff_enum_name = if (ec.enum_name.len > 0)
                            ec.enum_name
                        else
                            self.decl_zig_names.get(ec.enum_decl_id) orelse "";
                        if (eff_enum_name.len == 0) {
                            try self.emitDeclRef(sub, false);
                        } else {
                            // Map duplicate-value enum alias (`kLast = kLuminosity`) to
                            // its canonical Zig enum tag (`.k_luminosity`) in switch prongs.
                            const tag_name = self.enum_alias_canonical_tag.get(ClangAst.getId(rd)) orelse ec.variant_name;
                            try self.print(".{s}", .{try escapeZigIdent(self.arena, tag_name)});
                        }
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

        // Unwrap `ExprWithCleanups` / `ParenExpr` around assignment statements
        // (`(x = a);`, `(safe_code <<= bits);`) and GTest streaming chains
        // (`EXPECT_EQ(a, b) << msg;`) so Zig never sees parenthesized assignments
        // or bogus `_ = try std.testing.expect*`.
        const stmt_node = unwrapGtestStreamExpr(unwrapStmtExpr(node));
        const kind = ClangAst.getKind(stmt_node);
        if (std.mem.eql(u8, kind, "UnaryOperator")) {
            const op = ClangAst.getStr(stmt_node, "opcode") orelse "";
            const inner = ClangAst.getInner(stmt_node);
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
            std.mem.eql(u8, ClangAst.getStr(stmt_node, "opcode") orelse "", "="))
        {
            const inner = ClangAst.getInner(stmt_node);
            if (inner.len == 2) {
                try self.emitAssignStmt(inner[0], inner[1], indent);
                return;
            }
        }

        const is_assign = self.willEmitZigAssignment(stmt_node);
        const qt = ClangAst.getQualType(stmt_node);
        const is_void = std.mem.eql(u8, qt, "void") or qt.len == 0 or self.isLiftedVoidCall(stmt_node);

        try self.writeIndent(indent);
        if (!is_assign and !is_void) {
            try self.write("_ = ");
        }
        try self.emitExpr(stmt_node);
        try self.write(";\n");
    }

    /// Returns true when `emitExpr(node)` emits a Zig assignment or compound-
    /// assignment statement (`a = b`, `a += b`, `a +%= b`, etc.), which Zig
    /// forbids wrapping in `_ = ...;` (`expected ';' after statement`).
    fn willEmitZigAssignment(self: *const CppTranslator, node: std.json.Value) bool {
        const kind = ClangAst.getKind(node);
        if (std.mem.eql(u8, kind, "CompoundAssignOperator")) return true;
        if (std.mem.eql(u8, kind, "BinaryOperator") and isAssignmentOp(ClangAst.getStr(node, "opcode") orelse "")) {
            return true;
        }
        if (std.mem.eql(u8, kind, "CXXOperatorCallExpr")) {
            const inner = ClangAst.getInner(node);
            if (inner.len < 2) return false;
            const op_name = findCalleeName(inner[0]) orelse return false;
            if (std.mem.eql(u8, op_name, "operator=")) {
                // Lifted STL/CheckedNumeric/smart-ptr `operator=` lowers to a Zig
                // statement or void helper call; a user-defined `Box& operator=(...)`
                // present in `decl_zig_names` lowers to `a.assign(&b)` which returns
                // a non-void `*Box` value and MUST be discarded with `_ = `.
                if (self.isSmartPtrExpr(inner[1]) or self.isStlStringExpr(inner[1]) or
                    self.isStlWStringExpr(inner[1]) or self.isStlVectorExpr(inner[1]) or
                    self.isStlMapExpr(inner[1]) or
                    self.isStlLiftedExpr(inner[1]) or self.isStlOptionalExpr(inner[1]) or
                    self.isCheckedNumericExpr(inner[1]))
                {
                    return true;
                }
                if (findCalleeRefId(inner[0])) |cid| {
                    if (self.decl_zig_names.contains(cid)) return false;
                }
                return true;
            }
            if (isCompoundAssignOpName(op_name)) {
                // If `emitOperatorCallExpr` lowers to a user/skipped-header method
                // call (`x.addAssign(&y)`), it may return a value (`*Self`); only
                // fallback compound-assign (`x += y`) emits a Zig assignment stmt.
                if (self.isStlStringExpr(inner[1]) or self.isStlWStringExpr(inner[1]) or self.isCheckedNumericExpr(inner[1])) {
                    return true;
                }
                if (findCalleeRefId(inner[0])) |cid| {
                    if (self.decl_zig_names.contains(cid)) return false;
                }
                if (findCalleeRefKind(inner[0])) |ckind| {
                    if (std.mem.eql(u8, ckind, "CXXMethodDecl") or std.mem.eql(u8, ckind, "CXXConversionDecl")) {
                        return false;
                    }
                }
                return true;
            }
        }
        return false;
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

    /// Returns true when `qt` names a C/C++ `union` that was lowered to a Zig
    /// bare (non-`extern`) `union` because it holds non-C-ABI fields. Assigning a
    /// field on a bare Zig `union` must rewrite `u.field = val` to `u = .{ .field = val }`
    /// to activate the union tag and avoid Debug/ReleaseSafe `inactiveUnionField` panics.
    fn isBareUnionQualType(self: *const CppTranslator, qt: []const u8, dqt: []const u8) bool {
        const clean_qt = stripTypeQualifiers(qt);
        const clean_dqt = stripTypeQualifiers(dqt);
        const rnode = self.record_nodes_by_name.get(clean_qt) orelse
            self.record_nodes_by_name.get(clean_dqt) orelse return false;
        const tag = ClangAst.getStr(rnode, "tagUsed") orelse "struct";
        return std.mem.eql(u8, tag, "union") and !self.isRecordNodeCAbiCompatible(rnode, 0);
    }

    /// If `lhs` is a direct field access (`u.field` or `p->field`) on a bare Zig
    /// `union`, emits `u = .{ .field = <rhs> }` (activating the union tag) and
    /// returns `true`.
    fn tryEmitBareUnionFieldAssign(
        self: *CppTranslator,
        lhs: std.json.Value,
        rhs: std.json.Value,
    ) anyerror!bool {
        const lu = unwrapCastsAndParens(lhs);
        if (!std.mem.eql(u8, ClangAst.getKind(lu), "MemberExpr")) return false;
        const m_in = ClangAst.getInner(lu);
        if (m_in.len == 0) return false;
        const base = m_in[0];
        const bqt = ClangAst.getQualType(base);
        const bdqt = ClangAst.getDesugaredQualType(base);
        if (!self.isBareUnionQualType(bqt, bdqt)) return false;
        const field = ClangAst.getStr(lu, "name") orelse return false;
        const is_arrow = ClangAst.getBool(lu, "isArrow");
        if (is_arrow) {
            const base_u = unwrapCastsAndParens(base);
            const base_k = ClangAst.getKind(base_u);
            const is_decayed_arr = isFixedArrayDecayExpr(base);
            // Many-item pointers (`[*]T`, `?[*]T`), pointer arithmetic `(p + 1)`,
            // and decayed fixed arrays (`(&arr)`) cannot use single-item `.*` in
            // Zig — index element `[0]` (or `.?[0]` when optional) instead.
            const is_many_ptr = std.mem.eql(u8, base_k, "BinaryOperator") or
                self.isExprIndexedPtr(base) or is_decayed_arr;
            const needs_parens = std.mem.eql(u8, base_k, "UnaryOperator") or
                std.mem.eql(u8, base_k, "BinaryOperator") or
                std.mem.eql(u8, base_k, "ConditionalOperator") or
                is_decayed_arr;
            if (needs_parens) try self.write("(");
            try self.emitExpr(base);
            if (needs_parens) try self.write(")");
            if (is_many_ptr) {
                if (self.exprProducesOptionalPtr(base)) {
                    try self.write(".?[0]");
                } else {
                    try self.write("[0]");
                }
            } else if (self.exprProducesOptionalPtr(base)) {
                try self.write(".?.*");
            } else {
                try self.write(".*");
            }
        } else {
            try self.emitExpr(base);
        }
        try self.print(" = .{{ .{s} = ", .{try escapeZigIdent(self.arena, field)});
        try self.emitExpr(rhs);
        try self.write(" }");
        return true;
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
        // Lift `m[k] = v;` on `std::map` / `std::unordered_map` directly to
        // `zest_map.put(&m, k, v);` (duping string keys on insert and freeing
        // any overwritten owned value cleanly).
        const lhs_u = unwrapCastsAndParens(lhs);
        if (std.mem.eql(u8, ClangAst.getKind(lhs_u), "CXXOperatorCallExpr")) {
            const l_in = ClangAst.getInner(lhs_u);
            if (l_in.len >= 3 and std.mem.eql(u8, findCalleeName(l_in[0]) orelse "", "operator[]") and
                self.isStlMapExpr(l_in[1]))
            {
                self.uses_map_helpers = true;
                try self.write("zest_map.put(");
                try self.emitMapPtrExpr(l_in[1], false);
                try self.write(", ");
                try self.emitMapKeyArg(l_in[2], self.isStlStringMapExpr(l_in[1]));
                try self.write(", ");
                try self.emitExpr(rhs);
                try self.write(");\n");
                return;
            }
        }
        if (try self.tryEmitBareUnionFieldAssign(lhs, rhs)) {
            try self.write(";\n");
            return;
        }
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

    /// Emits a `for (...; ...; inc)` continue expression inside Zig's `while (...) : (inc)`.
    /// Flattens C++ comma-operator continue chains (`i++, j += 2`) into a clean
    /// Zig block `{ i += 1; j += 2; }` so void assignments never wrap `break :blk`.
    fn emitLoopContinueExpr(self: *CppTranslator, node: std.json.Value) anyerror!void {
        const u = unwrapCastsAndParens(node);
        const kind = ClangAst.getKind(u);
        if (std.mem.eql(u8, kind, "BinaryOperator") and
            std.mem.eql(u8, ClangAst.getStr(u, "opcode") orelse "", ","))
        {
            const inner = ClangAst.getInner(u);
            if (inner.len == 2) {
                try self.write("{ ");
                try self.emitLoopContinueItems(u);
                try self.write("}");
                return;
            }
        }
        try self.emitLoopContinueSingle(u);
    }

    fn emitLoopContinueItems(self: *CppTranslator, node: std.json.Value) anyerror!void {
        const u = unwrapCastsAndParens(node);
        if (std.mem.eql(u8, ClangAst.getKind(u), "BinaryOperator") and
            std.mem.eql(u8, ClangAst.getStr(u, "opcode") orelse "", ","))
        {
            const inner = ClangAst.getInner(u);
            if (inner.len == 2) {
                try self.emitLoopContinueItems(inner[0]);
                try self.emitLoopContinueItems(inner[1]);
                return;
            }
        }
        try self.emitLoopContinueSingle(u);
        try self.write("; ");
    }

    fn emitLoopContinueSingle(self: *CppTranslator, node: std.json.Value) anyerror!void {
        const u = unwrapStmtExpr(node);
        const kind = ClangAst.getKind(u);
        if (std.mem.eql(u8, kind, "UnaryOperator")) {
            const op = ClangAst.getStr(u, "opcode") orelse "";
            const inner = ClangAst.getInner(u);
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
        // Simple assignment `a = x` in a `for` continue clause (`while (...) : ({ a = x; b = y; })`)
        // MUST emit a plain Zig assignment statement rather than `emitBinaryOp`'s value-yielding
        // `blk_N: { a = x; break :blk_N a; }` expression!
        if (std.mem.eql(u8, kind, "BinaryOperator") and
            std.mem.eql(u8, ClangAst.getStr(u, "opcode") orelse "", "="))
        {
            const inner = ClangAst.getInner(u);
            if (inner.len == 2) {
                if (try self.tryEmitBareUnionFieldAssign(inner[0], inner[1])) {
                    return;
                }
                try self.emitExpr(inner[0]);
                try self.write(" = ");
                try self.emitExpr(inner[1]);
                return;
            }
        }
        const is_assign = self.willEmitZigAssignment(u);
        const qt = ClangAst.getQualType(u);
        const is_void = std.mem.eql(u8, qt, "void") or qt.len == 0 or self.isLiftedVoidCall(u);
        if (!is_assign and !is_void) {
            try self.write("_ = ");
        }
        try self.emitExpr(u);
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
        if (isPointerType(qt) or isStlOptionalType(qt) or self.isSmartPtrExpr(node)) {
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
            std.mem.eql(u8, kind, "SubstNonTypeTemplateParmExpr") or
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
        } else if (std.mem.eql(u8, kind, "ArrayInitLoopExpr")) {
            // Clang wraps fixed-array copy initialization (`auto [a0, a1] = arr;`)
            // in `ArrayInitLoopExpr -> OpaqueValueExpr -> <src_array>`.
            for (inner) |c| {
                if (std.mem.eql(u8, ClangAst.getKind(c), "OpaqueValueExpr")) {
                    const oin = ClangAst.getInner(c);
                    if (oin.len > 0) {
                        try self.emitExpr(oin[0]);
                        return;
                    }
                }
            }
            if (inner.len > 0) try self.emitExpr(inner[0]);
        } else if (std.mem.eql(u8, kind, "ParenExpr")) {
            if (inner.len > 0) {
                const ik = ClangAst.getKind(inner[0]);
                const is_inner_assign = std.mem.eql(u8, ik, "CompoundAssignOperator") or
                    (std.mem.eql(u8, ik, "BinaryOperator") and isAssignmentOp(ClangAst.getStr(inner[0], "opcode") orelse "")) or
                    (std.mem.eql(u8, ik, "CXXOperatorCallExpr") and innerAssignOp(inner[0]));
                if (is_inner_assign) {
                    try self.emitExpr(inner[0]);
                } else {
                    try self.write("(");
                    try self.emitExpr(inner[0]);
                    try self.write(")");
                }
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
            const raw_s = ClangAst.getStr(node, "value") orelse "\"\"";
            if (isWideStringLiteral(node)) {
                const cps = try decodeWideStringLiteral(self.arena, raw_s);
                const formatted = try formatWideCodepoints(self.arena, cps, null);
                try self.write(formatted);
            } else {
                const enc = try reencodeCStringLiteralForZig(self.arena, raw_s);
                try self.write(enc.zig_quoted);
            }
        } else if (std.mem.eql(u8, kind, "CharacterLiteral")) {
            const val_num = ClangAst.getInt(node, "value") orelse 0;
            try self.print("{d}", .{val_num});
        } else if (std.mem.eql(u8, kind, "CXXDefaultArgExpr")) {
            if (inner.len > 0) {
                try self.emitExpr(inner[0]);
            } else {
                try self.write("undefined");
            }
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
                const sub_k = ClangAst.getKind(sub_base);
                const needs_parens = isWideStringLiteral(sub_base) or
                    std.mem.eql(u8, sub_k, "BinaryOperator") or
                    std.mem.eql(u8, sub_k, "ConditionalOperator");
                if (needs_parens) try self.write("(");
                try self.emitExpr(sub_base);
                if (needs_parens) try self.write(")");
                if (self.exprProducesOptionalPtr(inner[0])) {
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
        } else if (std.mem.eql(u8, kind, "UnresolvedLookupExpr") or
            std.mem.eql(u8, kind, "DependentScopeDeclRefExpr"))
        {
            const uname = ClangAst.getStr(node, "name") orelse "undefined";
            try self.write(try escapeZigIdent(self.arena, uname));
        } else if (std.mem.eql(u8, kind, "CXXDependentScopeMemberExpr")) {
            const mname = ClangAst.getStr(node, "name") orelse "undefined";
            if (inner.len > 0) {
                try self.emitExpr(inner[0]);
                try self.print(".{s}", .{try escapeZigIdent(self.arena, mname)});
            } else {
                try self.write(try escapeZigIdent(self.arena, mname));
            }
        } else if (std.mem.eql(u8, kind, "CXXUnresolvedConstructExpr")) {
            const ty = try self.translateType(ClangAst.getQualType(node), false);
            try self.print("{s}.init(", .{ty});
            for (inner, 0..) |arg, idx| {
                if (idx > 0) try self.write(", ");
                try self.emitExpr(arg);
            }
            try self.write(")");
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
        const prev_sw_lbl = self.active_switch_break_label;
        self.active_switch_break_label = null;
        defer self.active_switch_break_label = prev_sw_lbl;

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
        try self.pushEnclosingFnLocals(body_stmt, params, &.{ "call", "__lam" });
        defer _ = self.enclosing_fn_locals.pop();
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

            // Concrete Derived -> Base conversion (`Derived* -> Base*`, `Derived -> Base&`,
            // `Base b = d;`, `this->base_field`, `d.base_method()`):
            // project through the embedded base field chain (`.base`, `.base.base`, `.base_BaseA`).
            if (try self.findConcreteBaseFieldChain(src_qt, dst_qt)) |chain| {
                try self.emitConcreteDerivedToBase(child, src_qt, dst_qt, chain);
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

        // `std::optional<T>` and smart-pointer (`UnownedPtr`/`RetainPtr`/`unique_ptr`)
        // contextual bool conversion (`if (opt)`, `if (stream_)`).
        if (std.mem.eql(u8, cast_kind, "UserDefinedConversion") and
            std.mem.eql(u8, dst_qt, "bool") and
            (self.isStlOptionalExpr(child) or self.isSmartPtrExpr(child)))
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
            // Anonymous C/C++ enum constants (both file-scope `(unnamed enum ...)`
            // and namespace/struct-scoped `ns::(unnamed enum ...)`) are emitted as
            // direct integer `pub const NAME: T = ...;` decls, so use their inferred
            // underlying Zig integer type rather than an enum or bogus sanitized ident.
            if (isAnonymousEnumQualType(src_qt) or isAnonymousEnumQualType(src_dqt)) {
                const anon_src_ty: []const u8 = blk: {
                    const cu = unwrapCastsAndParens(child);
                    if (std.mem.eql(u8, ClangAst.getKind(cu), "DeclRefExpr")) {
                        if (ClangAst.getRefDecl(cu)) |rd| {
                            if (self.enum_consts.get(ClangAst.getId(rd))) |ec| {
                                break :blk ec.underlying_zig;
                            }
                        }
                    }
                    if (self.enum_underlying_types.get(stripTypeQualifiers(src_qt))) |eu| break :blk eu;
                    if (self.enum_underlying_types.get(stripTypeQualifiers(src_dqt))) |eu| break :blk eu;
                    break :blk "i32";
                };
                if (!std.mem.eql(u8, dst, anon_src_ty)) {
                    try self.emitIntConvert(child, anon_src_ty, dst);
                } else {
                    try self.emitExpr(child);
                }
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

        // Function-local `static` variables live in synthesized `_static_<name>.val`
        // container storage so `&x` and reads/writes target persistent storage.
        // Static references (`static const T& r = g;`) store a pointer in `.val`
        // and therefore auto-dereference when `auto_deref_ref` is true.
        if (self.static_local_var_paths.get(rid)) |static_path| {
            if (auto_deref_ref and self.ref_var_ids.contains(rid)) {
                try self.print("{s}.*", .{static_path});
            } else {
                try self.write(static_path);
            }
            return;
        }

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
            const eff_enum_name = if (ec.enum_name.len > 0)
                ec.enum_name
            else
                self.decl_zig_names.get(ec.enum_decl_id) orelse "";
            if (eff_enum_name.len == 0) {
                // True anonymous enum constant emitted as direct `const NAME: T = ...;`:
                // qualify with relative namespace / owning struct if referenced cross-scope,
                // never emitting a bogus `_.` or `*.` prefix.
                try self.emitRelativeScopePrefix(rid, ec.raw_name);
                try self.write(try escapeZigIdent(self.arena, ec.raw_name));
            } else {
                try self.emitRelativeScopePrefix(rid, eff_enum_name);
                try self.print("{s}.{s}", .{ try escapeZigIdent(self.arena, eff_enum_name), try escapeZigIdent(self.arena, ec.variant_name) });
            }
            return;
        }

        const raw_name = ClangAst.getStr(rd, "name") orelse "unknown";

        // Substitute concrete non-type template parameter value when emitting an
        // uninstantiated `TemplateInstantiationPattern` inside a specialization.
        if (self.active_spec_nontype_vals.get(raw_name)) |concrete_val| {
            try self.write(concrete_val);
            return;
        }

        // `std::nullopt` -> `null`
        if (std.mem.eql(u8, raw_name, "nullopt")) {
            try self.write("null");
            return;
        }

        // Auto-import symbols defined in skipped local project headers (e.g.
        // `math::triple`, `path_cmd_stop`), or in standalone mode (`auto_imports == false`)
        // demand-emit exact enum constants, `extern "c"` decls, or typed C++ stubs.
        var ext_ns_prefix_to_emit: []const u8 = "";
        if (rid.len > 0 and !self.user_decl_ids.contains(rid)) {
            var matched_local_import = false;
            if (self.options.auto_imports) {
                if (try self.lookupExternalSymbol(raw_name)) |ext_sym| {
                    if (!ext_sym.is_system_header) {
                        try self.recordAutoImport(ext_sym, false);
                        matched_local_import = true;
                    }
                }
            }
            if (!matched_local_import) {
                const rkind = ClangAst.getKind(rd);
                const is_cpp_op = std.mem.startsWith(u8, raw_name, "operator");
                if (std.mem.eql(u8, rkind, "EnumConstantDecl")) {
                    if (!self.options.auto_imports) {
                        try self.demandExternalEnumConst(rid, raw_name);
                    }
                } else if (std.mem.eql(u8, rkind, "VarDecl")) {
                    try self.recordAutoExternVar(raw_name, ClangAst.getQualType(rd));
                } else if ((std.mem.eql(u8, rkind, "FunctionDecl") or std.mem.eql(u8, rkind, "CXXMethodDecl")) and !is_cpp_op) {
                    const fqt = ClangAst.getQualType(rd);
                    const ext_sym_opt = self.ext_sym_by_id.get(rid);
                    const has_ext_ns = ext_sym_opt != null and ext_sym_opt.?.ns_prefix.len > 0;
                    const is_pure_c_sig = std.mem.eql(u8, rkind, "FunctionDecl") and
                        !has_ext_ns and
                        std.mem.findScalar(u8, fqt, '&') == null and
                        std.mem.find(u8, fqt, "::") == null and
                        std.mem.findScalar(u8, fqt, '<') == null;
                    if (is_pure_c_sig) {
                        try self.recordAutoExternFn(raw_name, fqt);
                    } else if (!self.options.auto_imports) {
                        ext_ns_prefix_to_emit = try self.demandExternalCppFunc(rid, raw_name, fqt, ext_sym_opt);
                    }
                }
            }
        }

        const name = self.decl_zig_names.get(rid) orelse
            (try mapCppOperatorNameEx(self.arena, raw_name, false, 2)) orelse
            raw_name;

        if (auto_deref_ref and self.ref_var_ids.contains(rid)) {
            try self.print("{s}.*", .{try escapeZigIdent(self.arena, name)});
            return;
        }

        // Emit relative namespace / owning-struct qualifiers when referencing
        // declarations across scopes (including external namespaced functions).
        if (ext_ns_prefix_to_emit.len > 0) {
            try self.print("{s}.", .{ext_ns_prefix_to_emit});
        } else {
            try self.emitRelativeScopePrefix(rid, name);
        }

        try self.write(try escapeZigIdent(self.arena, name));
    }

    /// Emits any relative namespace path and/or owning-record nesting path required
    /// to reference declaration `rid` (`decl_name`) from the current `ns_stack` /
    /// `record_stack`. When referencing an ancestor struct's static member from a
    /// nested struct, or a current struct's static member that also exists in an
    /// outer container, qualifies via the unambiguous `@This()` alias so Zig never
    /// reports `error: ambiguous reference` or silently resolves to the wrong scope.
    fn emitRelativeScopePrefix(self: *CppTranslator, rid: []const u8, decl_name: []const u8) !void {
        var emitted_ns = false;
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
                emitted_ns = true;
            } else if (common < self.ns_stack.items.len and target_ns.len > 0) {
                for (target_ns) |seg| {
                    try self.print("{s}.", .{try escapeZigIdent(self.arena, seg)});
                }
                emitted_ns = true;
            }
        }

        if (self.decl_owner_record_path.get(rid)) |target_rec| {
            if (emitted_ns) {
                for (target_rec) |seg| {
                    try self.print("{s}.", .{try escapeZigIdent(self.arena, seg)});
                }
                return;
            }
            var common_rec: usize = 0;
            while (common_rec < self.record_stack.items.len and
                common_rec < target_rec.len and
                std.mem.eql(u8, self.record_stack.items[common_rec], target_rec[common_rec]))
            {
                common_rec += 1;
            }
            if (common_rec == target_rec.len) {
                if (target_rec.len == self.record_stack.items.len) {
                    // Inside the exact target record itself: bare name is valid
                    // UNLESS an outer enclosing struct/namespace/file also declares
                    // `decl_name`, in which case Zig requires `<Self>.<name>`.
                    if (self.shadowsOuterContainerDecl(decl_name)) {
                        try self.print("{s}.", .{try escapeZigIdent(self.arena, self.currentSelfAlias())});
                    }
                    return;
                }
                // Inside a nested struct inside `target_rec`: qualify via the
                // ancestor's unique `@This()` alias (e.g. `Self.kVal`, `Self.make`)
                // so a nested struct shadowing `kVal` or `make` never silently
                // resolves to the inner member or recurses infinitely!
                if (target_rec.len <= self.record_self_aliases.items.len) {
                    try self.print("{s}.", .{try escapeZigIdent(self.arena, self.record_self_aliases.items[target_rec.len - 1])});
                } else {
                    for (target_rec) |seg| {
                        try self.print("{s}.", .{try escapeZigIdent(self.arena, seg)});
                    }
                }
                return;
            }
            if (common_rec == self.record_stack.items.len) {
                for (target_rec[common_rec..]) |seg| {
                    try self.print("{s}.", .{try escapeZigIdent(self.arena, seg)});
                }
            } else {
                for (target_rec) |seg| {
                    try self.print("{s}.", .{try escapeZigIdent(self.arena, seg)});
                }
            }
        }
    }

    /// Resolves the embedded field chain (e.g. `&.{ "base" }`, `&.{ "base", "base" }`,
    /// `&.{ "base_BaseA" }`) projecting a concrete derived C++ type `src_qt` onto
    /// an ancestor concrete base `dst_qt`, bounded to depth 8 against cycles.
    fn findConcreteBaseFieldChain(
        self: *CppTranslator,
        src_qt: []const u8,
        dst_qt: []const u8,
    ) !?[]const []const u8 {
        const src_clean = stripPtrRefQuals(src_qt);
        const dst_clean = stripPtrRefQuals(dst_qt);
        const dst_bare = bareNameAfterColons(dst_clean);
        if (src_clean.len == 0 or dst_clean.len == 0) return null;
        if (std.mem.eql(u8, src_clean, dst_clean)) return null;

        var path: std.ArrayList([]const u8) = .empty;
        if (try self.findConcreteBaseChainDfs(src_clean, dst_clean, dst_bare, &path, 0)) {
            return try path.toOwnedSlice(self.arena);
        }
        return null;
    }

    fn findConcreteBaseChainDfs(
        self: *CppTranslator,
        cur_clean: []const u8,
        dst_clean: []const u8,
        dst_bare: []const u8,
        path: *std.ArrayList([]const u8),
        depth: usize,
    ) !bool {
        if (depth >= 8) return false;
        const cur_bare = bareNameAfterColons(cur_clean);
        const cbases = self.concrete_bases_by_name.get(cur_clean) orelse
            self.concrete_bases_by_name.get(cur_bare) orelse return false;
        for (cbases) |cb| {
            try path.append(self.arena, cb.field_name);
            if (std.mem.eql(u8, cb.base_clean_name, dst_clean) or
                std.mem.eql(u8, cb.base_bare_name, dst_bare))
            {
                return true;
            }
            if (try self.findConcreteBaseChainDfs(cb.base_clean_name, dst_clean, dst_bare, path, depth + 1)) {
                return true;
            }
            _ = path.pop();
        }
        return false;
    }

    /// Emits a `.f1.f2` field projection chain for embedded concrete bases.
    fn emitFieldChain(self: *CppTranslator, chain: []const []const u8) !void {
        for (chain) |f| {
            try self.print(".{s}", .{try escapeZigIdent(self.arena, f)});
        }
    }

    /// Emits a concrete `DerivedToBase` / `UncheckedDerivedToBase` expression:
    /// - Pointer-to-pointer (`Derived* -> Base*`): `&self.base`, `&d.base`, or
    ///   null-preserving `(if (dp) |_p| &_p.base else null)` for nullable pointers.
    /// - Value/reference (`Derived -> Base`): `d.base` (auto-derefing Zig `*Derived`
    ///   references without spurious `.*`).
    fn emitConcreteDerivedToBase(
        self: *CppTranslator,
        child: std.json.Value,
        src_qt: []const u8,
        dst_qt: []const u8,
        chain: []const []const u8,
    ) anyerror!void {
        const unwrapped = unwrapTransparentForBase(child);
        const uk = ClangAst.getKind(unwrapped);

        if (isPointerType(src_qt) and isPointerType(dst_qt)) {
            if (std.mem.eql(u8, uk, "CXXThisExpr")) {
                try self.write("&");
                try self.emitThisExpr();
                try self.emitFieldChain(chain);
                return;
            }
            if (std.mem.eql(u8, uk, "UnaryOperator") and
                std.mem.eql(u8, ClangAst.getStr(unwrapped, "opcode") orelse "", "&"))
            {
                const u_in = ClangAst.getInner(unwrapped);
                if (u_in.len >= 1) {
                    const inner_u = unwrapTransparentForBase(u_in[0]);
                    try self.write("&");
                    if (std.mem.eql(u8, ClangAst.getKind(inner_u), "DeclRefExpr") and
                        ClangAst.getRefDecl(inner_u) != null and
                        self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(inner_u).?)))
                    {
                        try self.emitDeclRef(inner_u, false);
                    } else {
                        try self.emitExpr(u_in[0]);
                    }
                    try self.emitFieldChain(chain);
                    return;
                }
            }
            if (isFixedArrayDecayExpr(child)) {
                const arr = unwrapArrayToPointerDecay(child);
                try self.write("&(");
                try self.emitExpr(arr);
                try self.write(")[0]");
                try self.emitFieldChain(chain);
                return;
            }
            const is_many_ptr = self.isExprIndexedPtr(child) or self.isNewArrayExpr(child);
            const is_opt = self.exprProducesOptionalPtr(child);
            if (!is_opt) {
                if (is_many_ptr) {
                    try self.write("&(");
                    try self.emitExpr(child);
                    try self.write(")[0]");
                } else {
                    try self.write("&(");
                    try self.emitExpr(child);
                    try self.write(")");
                }
                try self.emitFieldChain(chain);
                return;
            }
            // General nullable `Derived* -> Base*` (single `?*Derived` or many `?[*]Derived`)
            // preserves `null` safely.
            try self.write("(if (");
            try self.emitExpr(child);
            if (is_many_ptr) {
                try self.write(") |_p| &_p[0]");
            } else {
                try self.write(") |_p| &_p");
            }
            try self.emitFieldChain(chain);
            try self.write(" else null)");
            return;
        }

        // Value or lvalue reference projection `Derived -> Base`.
        if (std.mem.eql(u8, uk, "DeclRefExpr") and
            ClangAst.getRefDecl(unwrapped) != null and
            self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(unwrapped).?)))
        {
            try self.emitDeclRef(unwrapped, false);
            try self.emitFieldChain(chain);
            return;
        }
        if (std.mem.eql(u8, uk, "CXXThisExpr")) {
            try self.emitThisExpr();
            try self.emitFieldChain(chain);
            return;
        }
        try self.emitExpr(child);
        try self.emitFieldChain(chain);
    }

    /// If `base_expr` is a concrete `DerivedToBase` / `UncheckedDerivedToBase`
    /// receiver for `MemberExpr` or `CXXMemberCallExpr`, emits the direct
    /// base-subobject receiver (`self.base`, `d.base`, `dp.?.base`) without
    /// redundant `&(...)` or bogus `.?.` on non-null `this`/`&d`, and returns true.
    fn tryEmitConcreteBaseMemberReceiver(
        self: *CppTranslator,
        base_expr: std.json.Value,
        is_arrow: bool,
    ) anyerror!bool {
        const d2b = unwrapToDerivedToBase(base_expr) orelse return false;
        const d2b_in = ClangAst.getInner(d2b);
        if (d2b_in.len == 0) return false;
        const child = d2b_in[0];
        const src_qt = ClangAst.getQualType(child);
        const dst_qt = ClangAst.getQualType(d2b);
        const chain = (try self.findConcreteBaseFieldChain(src_qt, dst_qt)) orelse return false;

        const unwrapped = unwrapTransparentForBase(child);
        const uk = ClangAst.getKind(unwrapped);

        if (is_arrow) {
            if (std.mem.eql(u8, uk, "CXXThisExpr")) {
                try self.emitThisExpr();
                try self.emitFieldChain(chain);
                return true;
            }
            if (std.mem.eql(u8, uk, "UnaryOperator") and
                std.mem.eql(u8, ClangAst.getStr(unwrapped, "opcode") orelse "", "&"))
            {
                const u_in = ClangAst.getInner(unwrapped);
                if (u_in.len >= 1) {
                    const inner_u = unwrapTransparentForBase(u_in[0]);
                    if (std.mem.eql(u8, ClangAst.getKind(inner_u), "DeclRefExpr") and
                        ClangAst.getRefDecl(inner_u) != null and
                        self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(inner_u).?)))
                    {
                        try self.emitDeclRef(inner_u, false);
                    } else {
                        try self.emitExpr(u_in[0]);
                    }
                    try self.emitFieldChain(chain);
                    return true;
                }
            }
            if (isFixedArrayDecayExpr(child)) {
                const arr = unwrapArrayToPointerDecay(child);
                try self.write("(");
                try self.emitExpr(arr);
                try self.write(")[0]");
                try self.emitFieldChain(chain);
                return true;
            }
            const is_many_ptr = self.isExprIndexedPtr(child) or self.isNewArrayExpr(child);
            const is_opt = self.exprProducesOptionalPtr(child);
            try self.emitExpr(child);
            if (is_opt) try self.write(".?");
            if (is_many_ptr) try self.write("[0]");
            try self.emitFieldChain(chain);
            return true;
        }

        // Non-arrow member access on a concrete derived value/ref (`d.get()`, `d.x`).
        try self.emitConcreteDerivedToBase(child, src_qt, dst_qt, chain);
        return true;
    }

    fn emitMemberExpr(self: *CppTranslator, node: std.json.Value) anyerror!void {
        const inner = ClangAst.getInner(node);
        const field = ClangAst.getStr(node, "name") orelse return;
        const is_arrow = ClangAst.getBool(node, "isArrow");

        if (inner.len > 0) {
            // Preserve concrete `DerivedToBase` / `UncheckedDerivedToBase` field
            // routing (`this->x` -> `self.base.x`, `d.x` -> `d.base.x`) before
            // `unwrapCastsAndParens` would strip the cast away.
            if (try self.tryEmitConcreteBaseMemberReceiver(inner[0], is_arrow)) {
                try self.print(".{s}", .{try escapeZigIdent(self.arena, field)});
                return;
            }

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

        // `pdfium::span` / `pdfium::raw_span` / `std::span` / `std::string_view` / `std::wstring_view` -> Zig slice!
        if (isSpanType(qt) or isSpanType(dqt) or isStringViewType(qt) or isStringViewType(dqt) or isStlWStringViewType(qt) or isStlWStringViewType(dqt)) {
            try self.emitSpanConstruct(qt, dqt, args);
            return;
        }

        // `std::tuple<T1, T2, ...>` construction -> Zig tuple literal `@as(TupleT, .{ a, b, ... })`!
        if (isStlTupleType(qt) or isStlTupleType(dqt)) {
            const eff_qt = if (shouldPreferDesugaredType(qt, dqt)) dqt else qt;
            const tup_ty = try self.translateType(eff_qt, false);
            if (args.len == 0) {
                self.uses_default_init = true;
                try self.print("zestDefaultInit({s})", .{tup_ty});
                return;
            }
            if (args.len == 1) {
                // Only treat 1-arg construction as a copy/move pass-through when `args[0]`
                // has the exact same tuple Zig type — NOT for 1-element nested tuples like
                // `std::tuple<std::tuple<int, int>> outer(inner)`.
                const a0_u = unwrapCastsAndParens(args[0]);
                const a0_qt = ClangAst.getQualType(a0_u);
                const a0_dqt = ClangAst.getDesugaredQualType(a0_u);
                const a0_eff = if (shouldPreferDesugaredType(a0_qt, a0_dqt)) a0_dqt else a0_qt;
                const a0_zig = try self.translateType(a0_eff, false);
                const target_desug_zig = try self.translateType(if (dqt.len > 0) dqt else qt, false);
                const a0_desug_zig = try self.translateType(if (a0_dqt.len > 0) a0_dqt else a0_qt, false);
                if (std.mem.eql(u8, tup_ty, a0_zig) or std.mem.eql(u8, target_desug_zig, a0_desug_zig)) {
                    try self.emitExpr(args[0]);
                    return;
                }
            }
            try self.print("@as({s}, .{{ ", .{tup_ty});
            for (args, 0..) |arg, idx| {
                if (idx > 0) try self.write(", ");
                try self.emitExpr(arg);
            }
            try self.write(" })");
            return;
        }

        // `std::pair<T1, T2>` construction -> `@as(PairT, .{ .first = a, .second = b })`!
        if (isStlPairType(qt) or isStlPairType(dqt)) {
            const eff_qt = if (shouldPreferDesugaredType(qt, dqt)) dqt else qt;
            const pair_ty = try self.translateType(eff_qt, false);
            if (args.len == 0) {
                self.uses_default_init = true;
                try self.print("zestDefaultInit({s})", .{pair_ty});
                return;
            }
            if (args.len == 1) {
                const a0_u = unwrapCastsAndParens(args[0]);
                const a0_qt = ClangAst.getQualType(a0_u);
                const a0_dqt = ClangAst.getDesugaredQualType(a0_u);
                const target_desug_zig = try self.translateType(if (dqt.len > 0) dqt else qt, false);
                const a0_desug_zig = try self.translateType(if (a0_dqt.len > 0) a0_dqt else a0_qt, false);
                if (std.mem.eql(u8, target_desug_zig, a0_desug_zig)) {
                    try self.emitExpr(args[0]);
                    return;
                }
            }
            if (args.len == 2) {
                try self.print("@as({s}, .{{ .first = ", .{pair_ty});
                try self.emitExpr(args[0]);
                try self.write(", .second = ");
                try self.emitExpr(args[1]);
                try self.write(" })");
                return;
            }
        }

        // `std::string` / `std::wstring` construction -> `std.ArrayListUnmanaged(u8|i32)`
        // via `zest_str` / `zest_wstr` (maintaining trailing-NUL invariant and safe deep-copy / move ownership).
        if (isAnyStlStringType(qt) or isAnyStlStringType(dqt)) {
            if (args.len == 0) {
                try self.write(".empty");
                return;
            }
            const is_wide = isStlWStringType(qt) or isStlWStringType(dqt);
            const helper = if (is_wide) "zest_wstr" else "zest_str";
            self.uses_std = true;
            if (is_wide) self.uses_wstring_helpers = true else self.uses_string_helpers = true;
            if (args.len == 1) {
                if (extractStdMoveArg(args[0])) |moved_src| {
                    try self.emitMoveResetExpr(moved_src);
                    return;
                }
                const arg_same_str = if (is_wide) self.isStlWStringExpr(args[0]) else self.isStlStringExpr(args[0]);
                if (arg_same_str) {
                    // Prvalue temporary (`makeStr()`, `CXXConstructExpr`) moves directly;
                    // lvalue (`std::string b = a;`) deep-clones to avoid double-free / aliasing!
                    if (isLvalueExpr(args[0])) {
                        try self.print("{s}.fromSlice((", .{helper});
                        try self.emitExpr(args[0]);
                        try self.write(").items)");
                    } else {
                        try self.emitExpr(args[0]);
                    }
                    return;
                }
                const a0 = unwrapCastsAndParens(args[0]);
                if (isStringLiteralExpr(a0)) {
                    // Use `fromCStr` on 1-arg string literals so embedded `\0`
                    // obeys C++ `basic_string(const CharT*)` `traits::length` semantics.
                    try self.print("{s}.fromCStr(", .{helper});
                    try self.emitExpr(a0);
                    try self.write(")");
                } else if (self.isSpanExpr(args[0])) {
                    try self.print("{s}.fromSlice(", .{helper});
                    try self.emitExpr(args[0]);
                    try self.write(")");
                } else if (isFixedArrayDecayExpr(args[0])) {
                    const base_arr = unwrapArrayToPointerDecay(args[0]);
                    try self.print("{s}.fromCStr(&", .{helper});
                    try self.emitExpr(base_arr);
                    try self.write(")");
                } else {
                    try self.print("{s}.fromCStr(", .{helper});
                    try self.emitExpr(args[0]);
                    try self.write(")");
                }
                return;
            }
            if (args.len == 2) {
                const a0_dqt = ClangAst.getDesugaredQualType(args[0]);
                if (isIntegralCppType(a0_dqt)) {
                    // `std::basic_string(count, ch)`
                    try self.print("{s}.fromFill(", .{helper});
                    try self.emitIndexExpr(args[0]);
                    try self.write(", ");
                    try self.emitExpr(args[1]);
                    try self.write(")");
                    return;
                }
                // `std::basic_string(ptr, len)` or `(first, last)`
                try self.print("{s}.fromSlice(", .{helper});
                if (isIntegralCppType(ClangAst.getDesugaredQualType(args[1]))) {
                    try self.write("(");
                    try self.emitSliceTarget(args[0]);
                    try self.write(")[0..");
                    try self.emitIndexExpr(args[1]);
                    try self.write("]");
                } else {
                    try self.emitPointerRangeSlice(args[0], args[1], false);
                }
                try self.write(")");
                return;
            }
        }

        // `std::vector<T>` / `DataVector<T>` construction:
        // - 0 args -> `.empty`
        // - 1 arg `std::initializer_list<T>` -> allocate & `appendSlice`
        // - 1 arg `std::move(src)` -> transfer & reset `src = .empty`
        // - 1 arg lvalue vector -> deep clone via `appendSlice`
        // - 1 arg prvalue vector -> move elision pass-through
        // - 1 integer count arg (`std::vector<T>(n)`) -> resize + `zestDefaultInit`!
        // - 2 args `(count, fill_val)` -> resize + `@memset`
        // - 2 args `(first, last)` iterator/pointer range -> allocate & `appendSlice`!
        if (isStlVectorType(qt) or isStlVectorType(dqt)) {
            if (args.len == 0) {
                try self.write(".empty");
                return;
            }
            if (args.len == 1) {
                const a0_u = unwrapCastsAndParens(args[0]);
                if (std.mem.eql(u8, ClangAst.getKind(a0_u), "CXXStdInitializerListExpr")) {
                    self.uses_std = true;
                    const vec_qt = if (isStlVectorType(dqt)) dqt else qt;
                    const vec_ty = try self.translateType(vec_qt, false);
                    const elem_ty = try self.extractVectorElemZigType(vec_qt);
                    const lbl = try self.allocBlkLabel();
                    try self.print("({s}: {{ var _v: {s} = .empty; _v.appendSlice({s}.heap.c_allocator, &[_]{s}{{ ", .{
                        lbl,
                        vec_ty,
                        self.std_alias,
                        elem_ty,
                    });
                    if (findInitListInStdInitList(a0_u)) |il| {
                        for (ClangAst.getInner(il), 0..) |elem, eidx| {
                            if (eidx > 0) try self.write(", ");
                            try self.emitExpr(elem);
                        }
                    }
                    try self.print(" }}) catch @panic(\"OOM\"); break :{s} _v; }})", .{lbl});
                    return;
                }
                if (extractStdMoveArg(args[0])) |moved_src| {
                    try self.emitMoveResetExpr(moved_src);
                    return;
                }
                if (isCopyOrMoveCtor(ctor_ty, qt) or self.isStlVectorExpr(args[0])) {
                    if (isLvalueExpr(args[0])) {
                        self.uses_std = true;
                        const vec_ty = try self.translateType(if (isStlVectorType(dqt)) dqt else qt, false);
                        const lbl = try self.allocBlkLabel();
                        try self.print("({s}: {{ var _v: {s} = .empty; _v.appendSlice({s}.heap.c_allocator, (", .{
                            lbl,
                            vec_ty,
                            self.std_alias,
                        });
                        try self.emitExpr(args[0]);
                        try self.print(").items) catch @panic(\"OOM\"); break :{s} _v; }})", .{lbl});
                    } else {
                        try self.emitExpr(args[0]);
                    }
                    return;
                }
                self.uses_std = true;
                self.uses_default_init = true;
                const vec_ty = try self.translateType(if (isStlVectorType(dqt)) dqt else qt, false);
                const lbl = try self.allocBlkLabel();
                try self.print("({s}: {{ var _v: {s} = .empty; _v.resize({s}.heap.c_allocator, ", .{
                    lbl,
                    vec_ty,
                    self.std_alias,
                });
                try self.emitIndexExpr(args[0]);
                try self.print(") catch @panic(\"OOM\"); for (_v.items) |*_e| _e.* = zestDefaultInit(@TypeOf(_e.*)); break :{s} _v; }})", .{lbl});
                return;
            }
            if (args.len == 2) {
                self.uses_std = true;
                const vec_ty = try self.translateType(if (isStlVectorType(dqt)) dqt else qt, false);
                const lbl = try self.allocBlkLabel();
                if (isIntegralCppType(ClangAst.getDesugaredQualType(args[0]))) {
                    // `std::vector<T>(count, fill_val)`
                    try self.print("({s}: {{ var _v: {s} = .empty; _v.resize({s}.heap.c_allocator, ", .{
                        lbl,
                        vec_ty,
                        self.std_alias,
                    });
                    try self.emitIndexExpr(args[0]);
                    try self.write(") catch @panic(\"OOM\"); @memset(_v.items, ");
                    try self.emitExpr(args[1]);
                    try self.print("); break :{s} _v; }})", .{lbl});
                } else {
                    // `std::vector<T>(first, last)` range constructor (e.g. `std::begin(a), std::end(a)` or `ptr, ptr + n`)
                    try self.print("({s}: {{ var _v: {s} = .empty; _v.appendSlice({s}.heap.c_allocator, ", .{
                        lbl,
                        vec_ty,
                        self.std_alias,
                    });
                    try self.emitPointerRangeSlice(args[0], args[1], false);
                    try self.print(") catch @panic(\"OOM\"); break :{s} _v; }})", .{lbl});
                }
                return;
            }
        }

        // `std::map<K, V>` / `std::unordered_map<K, V>` construction:
        // - 0 args -> `.empty`
        // - 1 arg `std::move(src)` or rvalue move ctor (`&&`, e.g. `return m;`) -> O(1) transfer & reset `src = .empty`
        // - 1 arg lvalue map copy ctor -> deep clone via `zest_map.clone(&src)`
        // - 1 arg prvalue map -> move elision pass-through
        if (isStlMapType(qt) or isStlMapType(dqt)) {
            if (args.len == 0) {
                try self.write(".empty");
                return;
            }
            if (args.len == 1) {
                if (extractStdMoveArg(args[0])) |moved_src| {
                    try self.emitMoveResetExpr(moved_src);
                    return;
                }
                if (std.mem.find(u8, ctor_ty, "&&") != null) {
                    try self.emitMoveResetExpr(args[0]);
                    return;
                }
                if (isCopyOrMoveCtor(ctor_ty, qt) or isCopyOrMoveCtor(ctor_ty, dqt) or self.isStlMapExpr(args[0])) {
                    if (isLvalueExpr(args[0])) {
                        self.uses_map_helpers = true;
                        try self.write("zest_map.clone(");
                        try self.emitMapPtrExpr(args[0], false);
                        try self.write(")");
                    } else {
                        try self.emitExpr(args[0]);
                    }
                    return;
                }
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

        // `pdfium::UnownedPtr<T>` / `pdfium::RetainPtr<T>` / `std::unique_ptr<T>` -> `null` or pointer!
        if (isSmartPtrType(qt) or isSmartPtrType(dqt)) {
            if (args.len == 0) {
                try self.write("null");
                return;
            }
            try self.emitExpr(args[0]);
            return;
        }

        // Copy/move construction of a lifted STL slice/array or trivial single-arg copy ctor
        // lowers directly to the value expression itself (checking both `qt` and desugared `dqt`
        // so member typedefs like `using SizeType = SizeF;` match `SizeTemplate<float>`).
        if (args.len == 1 and (isStlLiftedType(qt) or isStlLiftedType(dqt) or
            isCopyOrMoveCtor(ctor_ty, qt) or isCopyOrMoveCtor(ctor_ty, dqt)))
        {
            try self.emitExpr(args[0]);
            return;
        }

        // Implicit default construction of an array of owning STL containers
        // (`std::string arr[2];`, `std::vector<int> arr[2];`) MUST default-init
        // each element via `zestDefaultInit` rather than leaving garbage `undefined`.
        if (args.len == 0 and (isFixedArrayType(qt) or isFixedArrayType(dqt))) {
            const arr_ty = try self.translateType(if (dqt.len > 0) dqt else qt, false);
            if (std.mem.find(u8, arr_ty, "ArrayListUnmanaged") != null or
                std.mem.find(u8, arr_ty, "HashMapUnmanaged") != null or
                std.mem.find(u8, arr_ty, "ZestPair") != null)
            {
                self.uses_default_init = true;
                try self.print("zestDefaultInit({s})", .{arr_ty});
                return;
            }
        }

        // Implicit default construction of a struct owning `std::vector`/`std::string`/`std::wstring`
        // fields MUST initialize them via `zestDefaultInit` so `.empty` defaults take effect
        // rather than leaving uninitialized `undefined` slices/capacities.
        if (inner.len == 0 and !self.typeHasConstructor(qt)) {
            const clean_qt = stripTypeQualifiers(qt);
            const clean_dqt = stripTypeQualifiers(dqt);
            if (self.recordTypeHasOwnedFields(clean_qt, 0) or self.recordTypeHasOwnedFields(clean_dqt, 0)) {
                self.uses_default_init = true;
                const rec_zig = try self.translateType(qt, false);
                try self.print("zestDefaultInit({s})", .{rec_zig});
                return;
            }
            try self.write("undefined");
            return;
        }

        // User-defined Zig `init(...)` constructors take all declared parameters,
        // so pass full `inner` arguments (preserving `CXXDefaultArgExpr` defaults!)
        // rather than `args` which only stripped trailing allocator defaults for STL types.
        const user_args = inner;
        const zig_ty = try self.translateType(qt, false);
        const ctor_key = blk: {
            const k1 = try self.arena.print("{s}|{d}", .{ stripTypeQualifiers(qt), user_args.len });
            if (self.record_ctor_by_arity.contains(k1)) break :blk k1;
            const k2 = try self.arena.print("{s}|{d}", .{ stripTypeQualifiers(dqt), user_args.len });
            if (self.record_ctor_by_arity.contains(k2)) break :blk k2;
            if (self.template_type_names.get(stripTypeQualifiers(dqt))) |spec_nm| {
                const k3 = try self.arena.print("{s}|{d}", .{ spec_nm, user_args.len });
                if (self.record_ctor_by_arity.contains(k3)) break :blk k3;
            }
            const k4 = try self.arena.print("{s}|{d}", .{ zig_ty, user_args.len });
            if (self.record_ctor_by_arity.contains(k4)) break :blk k4;
            break :blk @as(?[]const u8, null);
        };
        const ctor_fn_name = if (ctor_key) |ck| self.record_ctor_by_arity.get(ck) orelse "init" else "init";
        const ctor_decl_id = if (ctor_key) |ck| self.record_ctor_id_by_arity.get(ck) else null;

        try self.print("{s}.{s}(", .{ zig_ty, ctor_fn_name });
        for (user_args, 0..) |raw_arg, idx| {
            if (idx > 0) try self.write(", ");
            const arg = self.resolveDefaultArgExpr(raw_arg, ctor_decl_id, idx) orelse raw_arg;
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
            const is_wsv = isStlWStringViewType(qt) or isStlWStringViewType(dqt);
            const is_sv = isStringViewType(qt) or isStringViewType(dqt);
            if (is_wsv or is_sv) {
                const a0_qt = ClangAst.getQualType(args[0]);
                const a0_dqt = ClangAst.getDesugaredQualType(args[0]);
                if (isStringLiteralExpr(a0) or isPointerType(a0_qt) or isPointerType(a0_dqt) or isFixedArrayDecayExpr(args[0])) {
                    if (is_wsv) {
                        self.uses_wstring_helpers = true;
                        try self.write("zest_wstr.asSlice(");
                    } else {
                        self.uses_string_helpers = true;
                        try self.write("zest_str.asBytes(");
                    }
                    try self.emitExpr(if (isStringLiteralExpr(a0)) a0 else args[0]);
                    try self.write(")");
                    return;
                }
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
                // Parenthesize slice target so prefix `&[_:0]i32{...}` wide literals
                // and `p.? + 1` pointer arithmetic bind tighter than `[0..len]`.
                try self.write("(");
                try self.emitSliceTarget(args[0]);
                try self.write(")[0..");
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

            // STL lifting for `std::map<K, V>` / `std::unordered_map<K, V>`
            // -> `std.AutoHashMapUnmanaged(K, V)` / `std.StringHashMapUnmanaged(V)`!
            if (m_inner.len > 0 and self.isStlMapExpr(m_inner[0])) {
                const is_str_map = self.isStlStringMapExpr(m_inner[0]);
                const map_is_arrow = ClangAst.getBool(callee, "isArrow");
                if (std.mem.eql(u8, raw_method, "size") and args.len == 0) {
                    try self.write("@as(usize, ");
                    try self.emitMapBaseExpr(m_inner[0], map_is_arrow);
                    try self.write(".count())");
                    return;
                }
                if (std.mem.eql(u8, raw_method, "empty") and args.len == 0) {
                    try self.write("(");
                    try self.emitMapBaseExpr(m_inner[0], map_is_arrow);
                    try self.write(".count() == 0)");
                    return;
                }
                if (std.mem.eql(u8, raw_method, "clear") and args.len == 0) {
                    self.uses_map_helpers = true;
                    try self.write("zest_map.clear(");
                    try self.emitMapPtrExpr(m_inner[0], map_is_arrow);
                    try self.write(")");
                    return;
                }
                if (std.mem.eql(u8, raw_method, "contains") and args.len == 1) {
                    try self.emitMapBaseExpr(m_inner[0], map_is_arrow);
                    try self.write(".contains(");
                    try self.emitMapKeyArg(args[0], is_str_map);
                    try self.write(")");
                    return;
                }
                if (std.mem.eql(u8, raw_method, "count") and args.len == 1) {
                    try self.write("@as(usize, @intFromBool(");
                    try self.emitMapBaseExpr(m_inner[0], map_is_arrow);
                    try self.write(".contains(");
                    try self.emitMapKeyArg(args[0], is_str_map);
                    try self.write(")))");
                    return;
                }
                if (std.mem.eql(u8, raw_method, "erase") and args.len == 1) {
                    self.uses_map_helpers = true;
                    try self.write("zest_map.erase(");
                    try self.emitMapPtrExpr(m_inner[0], map_is_arrow);
                    try self.write(", ");
                    try self.emitMapKeyArg(args[0], is_str_map);
                    try self.write(")");
                    return;
                }
                if (std.mem.eql(u8, raw_method, "at") and args.len == 1) {
                    // Use `getPtr(k).?.*` so BOTH reads (`m.at(k)`) and writes
                    // (`m.at(k) = v`, `m.at(k) += 1`) work as mutable lvalues!
                    try self.emitMapBaseExpr(m_inner[0], map_is_arrow);
                    try self.write(".getPtr(");
                    try self.emitMapKeyArg(args[0], is_str_map);
                    try self.write(").?.*");
                    return;
                }
                if (std.mem.eql(u8, raw_method, "insert") and args.len == 1) {
                    if (extractMapInsertPairArgs(args[0])) |kv| {
                        self.uses_map_helpers = true;
                        try self.write("zest_map.insert(");
                        try self.emitMapPtrExpr(m_inner[0], map_is_arrow);
                        try self.write(", ");
                        try self.emitMapKeyArg(kv.key, is_str_map);
                        try self.write(", ");
                        try self.emitMapValArg(kv.val);
                        try self.write(")");
                        return;
                    }
                }
                if (std.mem.eql(u8, raw_method, "emplace") and args.len == 2) {
                    self.uses_map_helpers = true;
                    try self.write("zest_map.insert(");
                    try self.emitMapPtrExpr(m_inner[0], map_is_arrow);
                    try self.write(", ");
                    try self.emitMapKeyArg(args[0], is_str_map);
                    try self.write(", ");
                    try self.emitMapValArg(args[1]);
                    try self.write(")");
                    return;
                }
            }

            // STL lifting for `std::vector<T>` -> `std.ArrayListUnmanaged(T)`!
            if (m_inner.len > 0 and self.isStlVectorExpr(m_inner[0])) {
                const base = unwrapCastsAndParens(m_inner[0]);
                const is_ref_base = std.mem.eql(u8, ClangAst.getKind(base), "DeclRefExpr") and
                    ClangAst.getRefDecl(base) != null and
                    self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(base).?));

                const is_str_base = self.isStlStringExpr(m_inner[0]);
                const is_wstr_base = self.isStlWStringExpr(m_inner[0]);
                const is_any_str_base = is_str_base or is_wstr_base;
                const str_helper = if (is_wstr_base) "zest_wstr" else "zest_str";

                if ((std.mem.eql(u8, raw_method, "push_back") or std.mem.eql(u8, raw_method, "emplace_back")) and args.len == 1) {
                    self.uses_std = true;
                    if (is_any_str_base) {
                        if (is_wstr_base) self.uses_wstring_helpers = true else self.uses_string_helpers = true;
                        try self.print("{s}.pushBack(", .{str_helper});
                        if (is_ref_base) try self.emitDeclRef(base, false) else {
                            try self.write("&");
                            try self.emitExpr(m_inner[0]);
                        }
                        try self.write(", ");
                        try self.emitExpr(args[0]);
                        try self.write(")");
                        return;
                    }
                    if (is_ref_base) try self.emitDeclRef(base, false) else try self.emitExpr(m_inner[0]);
                    try self.print(".append({s}.heap.c_allocator, ", .{self.std_alias});
                    try self.emitExpr(args[0]);
                    try self.write(") catch @panic(\"OOM\")");
                    return;
                }
                if (std.mem.eql(u8, raw_method, "append") and is_any_str_base and (args.len == 1 or args.len == 2)) {
                    self.uses_std = true;
                    if (is_wstr_base) self.uses_wstring_helpers = true else self.uses_string_helpers = true;
                    if (args.len == 1) {
                        try self.print("{s}.append(", .{str_helper});
                        if (is_ref_base) try self.emitDeclRef(base, false) else {
                            try self.write("&");
                            try self.emitExpr(m_inner[0]);
                        }
                        try self.write(", ");
                        try self.emitExpr(args[0]);
                        try self.write(")");
                        return;
                    }
                    const a0_dqt = ClangAst.getDesugaredQualType(args[0]);
                    if (isIntegralCppType(a0_dqt)) {
                        // `s.append(count, ch)`
                        try self.print("{s}.appendFill(", .{str_helper});
                        if (is_ref_base) try self.emitDeclRef(base, false) else {
                            try self.write("&");
                            try self.emitExpr(m_inner[0]);
                        }
                        try self.write(", ");
                        try self.emitIndexExpr(args[0]);
                        try self.write(", ");
                        try self.emitExpr(args[1]);
                        try self.write(")");
                        return;
                    }
                    // `s.append(ptr, len)` or `(first, last)`
                    try self.print("{s}.appendSlice(", .{str_helper});
                    if (is_ref_base) try self.emitDeclRef(base, false) else {
                        try self.write("&");
                        try self.emitExpr(m_inner[0]);
                    }
                    try self.write(", ");
                    if (isIntegralCppType(ClangAst.getDesugaredQualType(args[1]))) {
                        try self.write("(");
                        try self.emitSliceTarget(args[0]);
                        try self.write(")[0..");
                        try self.emitIndexExpr(args[1]);
                        try self.write("]");
                    } else {
                        try self.emitPointerRangeSlice(args[0], args[1], false);
                    }
                    try self.write(")");
                    return;
                }
                if (std.mem.eql(u8, raw_method, "pop_back") and args.len == 0) {
                    if (is_any_str_base) {
                        if (is_wstr_base) self.uses_wstring_helpers = true else self.uses_string_helpers = true;
                        try self.print("{s}.popBack(", .{str_helper});
                        if (is_ref_base) try self.emitDeclRef(base, false) else {
                            try self.write("&");
                            try self.emitExpr(m_inner[0]);
                        }
                        try self.write(")");
                        return;
                    }
                    try self.write("_ = ");
                    if (is_ref_base) try self.emitDeclRef(base, false) else try self.emitExpr(m_inner[0]);
                    try self.write(".pop()");
                    return;
                }
                if ((std.mem.eql(u8, raw_method, "size") or std.mem.eql(u8, raw_method, "length")) and args.len == 0) {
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
                    if (is_any_str_base) {
                        if (is_wstr_base) self.uses_wstring_helpers = true else self.uses_string_helpers = true;
                        try self.print("{s}.clear(", .{str_helper});
                        if (is_ref_base) try self.emitDeclRef(base, false) else {
                            try self.write("&");
                            try self.emitExpr(m_inner[0]);
                        }
                        try self.write(")");
                        return;
                    }
                    if (is_ref_base) try self.emitDeclRef(base, false) else try self.emitExpr(m_inner[0]);
                    try self.write(".clearRetainingCapacity()");
                    return;
                }
                if (std.mem.startsWith(u8, raw_method, "operator basic_string_view") and args.len == 0) {
                    if (is_ref_base) try self.emitDeclRef(base, false) else try self.emitExpr(m_inner[0]);
                    try self.write(".items");
                    return;
                }
                if (std.mem.eql(u8, raw_method, "c_str") and args.len == 0) {
                    if (is_wstr_base) self.uses_wstring_helpers = true else self.uses_string_helpers = true;
                    try self.print("{s}.cStr(", .{str_helper});
                    if (is_ref_base) try self.emitDeclRef(base, false) else {
                        try self.write("&");
                        try self.emitExpr(m_inner[0]);
                    }
                    try self.write(")");
                    return;
                }
                if (std.mem.eql(u8, raw_method, "data") and args.len == 0) {
                    if (is_ref_base) try self.emitDeclRef(base, false) else try self.emitExpr(m_inner[0]);
                    try self.write(".items.ptr");
                    return;
                }
                if (std.mem.eql(u8, raw_method, "resize") and (args.len == 1 or args.len == 2)) {
                    self.uses_std = true;
                    if (is_any_str_base) {
                        if (is_wstr_base) self.uses_wstring_helpers = true else self.uses_string_helpers = true;
                        try self.print("{s}.resize(", .{str_helper});
                        if (is_ref_base) try self.emitDeclRef(base, false) else {
                            try self.write("&");
                            try self.emitExpr(m_inner[0]);
                        }
                        try self.write(", ");
                        try self.emitIndexExpr(args[0]);
                        try self.write(", ");
                        if (args.len == 2) try self.emitExpr(args[1]) else try self.write("0");
                        try self.write(")");
                        return;
                    }
                    const lbl = try self.allocBlkLabel();
                    try self.print("({s}: {{ const _vp = ", .{lbl});
                    if (is_ref_base) {
                        try self.emitDeclRef(base, false);
                    } else {
                        try self.write("&");
                        try self.emitExpr(m_inner[0]);
                    }
                    try self.write("; const _old_len = _vp.items.len; const _new_len: usize = ");
                    try self.emitIndexExpr(args[0]);
                    try self.print("; _vp.resize({s}.heap.c_allocator, _new_len) catch @panic(\"OOM\"); if (_new_len > _old_len) ", .{self.std_alias});
                    if (args.len == 2) {
                        try self.write("@memset(_vp.items[_old_len..], ");
                        try self.emitExpr(args[1]);
                        try self.write(");");
                    } else {
                        self.uses_default_init = true;
                        try self.write("{ for (_vp.items[_old_len..]) |*_e| { _e.* = zestDefaultInit(@TypeOf(_e.*)); } }");
                    }
                    try self.print(" break :{s}; }})", .{lbl});
                    return;
                }
                if (std.mem.eql(u8, raw_method, "reserve") and args.len == 1) {
                    self.uses_std = true;
                    if (is_any_str_base) {
                        if (is_wstr_base) self.uses_wstring_helpers = true else self.uses_string_helpers = true;
                        try self.print("{s}.reserve(", .{str_helper});
                        if (is_ref_base) try self.emitDeclRef(base, false) else {
                            try self.write("&");
                            try self.emitExpr(m_inner[0]);
                        }
                        try self.write(", ");
                        try self.emitIndexExpr(args[0]);
                        try self.write(")");
                        return;
                    }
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
                if (std.mem.eql(u8, raw_method, "front") and args.len == 0) {
                    if (is_ref_base) try self.emitDeclRef(base, false) else try self.emitExpr(m_inner[0]);
                    try self.write(".items[0]");
                    return;
                }
                if (std.mem.eql(u8, raw_method, "back") and args.len == 0) {
                    if (isTrivialExpr(m_inner[0])) {
                        if (is_ref_base) try self.emitDeclRef(base, false) else try self.emitExpr(m_inner[0]);
                        try self.write(".items[");
                        if (is_ref_base) try self.emitDeclRef(base, false) else try self.emitExpr(m_inner[0]);
                        try self.write(".items.len - 1]");
                    } else {
                        const lbl = try self.allocBlkLabel();
                        try self.print("({s}: {{ const _v = ", .{lbl});
                        if (is_ref_base) try self.emitDeclRef(base, false) else try self.emitExpr(m_inner[0]);
                        try self.print("; break :{s} _v.items[_v.items.len - 1]; }})", .{lbl});
                    }
                    return;
                }
            }

            // Smart-pointer lifting (`pdfium::UnownedPtr<T>`, `pdfium::RetainPtr<T>`, `std::unique_ptr<T>`) -> `?*T`!
            if (m_inner.len > 0 and self.isSmartPtrExpr(m_inner[0])) {
                if ((std.mem.eql(u8, raw_method, "Get") or std.mem.eql(u8, raw_method, "get") or
                    std.mem.eql(u8, raw_method, "Leak") or std.mem.eql(u8, raw_method, "Release") or
                    std.mem.eql(u8, raw_method, "release")) and args.len == 0)
                {
                    try self.emitExpr(m_inner[0]);
                    return;
                }
                if (std.mem.eql(u8, raw_method, "operator bool") and args.len == 0) {
                    try self.write("(");
                    try self.emitExpr(m_inner[0]);
                    try self.write(" != null)");
                    return;
                }
                if (std.mem.eql(u8, raw_method, "Reset") or std.mem.eql(u8, raw_method, "reset")) {
                    try self.emitExpr(m_inner[0]);
                    if (args.len == 0) {
                        try self.write(" = null");
                    } else {
                        try self.write(" = ");
                        try self.emitExpr(args[0]);
                    }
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
                if (std.mem.eql(u8, raw_method, "front") and args.len == 0) {
                    try self.emitSpanBase(m_inner[0]);
                    try self.write("[0]");
                    return;
                }
                if (std.mem.eql(u8, raw_method, "back") and args.len == 0) {
                    if (isTrivialExpr(m_inner[0])) {
                        try self.emitSpanBase(m_inner[0]);
                        try self.write("[");
                        try self.emitSpanBase(m_inner[0]);
                        try self.write(".len - 1]");
                    } else {
                        const lbl = try self.allocBlkLabel();
                        try self.print("({s}: {{ const _s = ", .{lbl});
                        try self.emitExpr(m_inner[0]);
                        try self.print("; break :{s} _s[_s.len - 1]; }})", .{lbl});
                    }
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
            const zig_method = self.decl_zig_names.get(mdecl_id) orelse
                (try mapCppOperatorNameEx(self.arena, raw_method, true, args.len)) orelse
                raw_method;
            const ref_flags = self.param_is_ref.get(mdecl_id);
            const ptr_flags = self.fn_param_is_ptr.get(mdecl_id);
            const vt_flags = self.fn_param_is_vtable.get(mdecl_id);
            const variadic_fixed = self.variadic_fn_fixed_params.get(mdecl_id);
            const is_arrow = ClangAst.getBool(callee, "isArrow");
            const method_returns_err = mdecl_id.len > 0 and self.fn_returns_error.contains(mdecl_id);

            if (method_returns_err and self.current_fn_can_try) try self.write("try ");
            if (m_inner.len > 0) {
                if (try self.tryEmitConcreteBaseMemberReceiver(m_inner[0], is_arrow)) {
                    try self.print(".{s}(", .{try escapeZigIdent(self.arena, zig_method)});
                } else {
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
                }
            } else {
                try self.emitThisExpr();
                try self.print(".{s}(", .{try escapeZigIdent(self.arena, zig_method)});
            }

            try self.emitCallArgList(args, ref_flags, ptr_flags, vt_flags, variadic_fixed, false, if (mdecl_id.len > 0) mdecl_id else null);
            try self.write(")");
            if (method_returns_err and !self.current_fn_can_try) try self.write(" catch unreachable");
            return;
        }

        try self.emitCallExpr(node);
    }

    fn emitOperatorCallExpr(self: *CppTranslator, node: std.json.Value) anyerror!void {
        const inner = ClangAst.getInner(node);
        if (inner.len < 2) return;
        const op_name = findCalleeName(inner[0]) orelse "";

        // 0. Unwrap GTest diagnostic streaming (`EXPECT_EQ(a, b) << msg << val`).
        if (std.mem.eql(u8, op_name, "operator<<") and inner.len >= 3) {
            const root = unwrapGtestStreamExpr(node);
            if (!std.mem.eql(u8, ClangAst.getId(root), ClangAst.getId(node))) {
                try self.emitExpr(root);
                return;
            }
        }

        // 0b. Smart pointer operators (`UnownedPtr`/`RetainPtr`/`unique_ptr` -> `?*T`).
        if (self.isSmartPtrExpr(inner[1])) {
            if (std.mem.eql(u8, op_name, "operator->") and inner.len == 2) {
                // Outer `MemberExpr` / `CXXMemberCallExpr` already appends `.?.member`.
                try self.emitExpr(inner[1]);
                return;
            }
            if (std.mem.eql(u8, op_name, "operator*") and inner.len == 2) {
                try self.emitExpr(inner[1]);
                try self.write(".?.*");
                return;
            }
            if (std.mem.eql(u8, op_name, "operator=") and inner.len >= 3) {
                try self.emitExpr(inner[1]);
                try self.write(" = ");
                try self.emitExpr(inner[2]);
                return;
            }
            if ((std.mem.eql(u8, op_name, "operator==") or std.mem.eql(u8, op_name, "operator!=")) and inner.len >= 3) {
                const sym = op_name["operator".len..];
                try self.write("(");
                try self.emitExpr(inner[1]);
                try self.print(" {s} ", .{sym});
                try self.emitExpr(inner[2]);
                try self.write(")");
                return;
            }
        }

        // 1. STL `std::map<K, V>::operator[]` and `std::vector<T>::operator[]`
        if (std.mem.eql(u8, op_name, "operator[]") and inner.len >= 3) {
            if (self.isStlMapExpr(inner[1])) {
                // Emit `zest_map.getOrPutPtr(&m, k).*` with NO outer parens so
                // it remains a genuine mutable Zig lvalue (`m[k] += 5`, `m[k]++`,
                // `ms[k] = "hi"`, `mv[k].push_back(7)`).
                self.uses_map_helpers = true;
                try self.write("zest_map.getOrPutPtr(");
                try self.emitMapPtrExpr(inner[1], false);
                try self.write(", ");
                try self.emitMapKeyArg(inner[2], self.isStlStringMapExpr(inner[1]));
                try self.write(").*");
                return;
            }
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

        // 1b. Direct assignment & equality on lifted spans / std::array / std::optional / std::vector / std::string
        // (e.g. `data = data.subspan(fill);` -> `data = data[fill..];` NOT `data.assign(...)`!)
        if ((std.mem.eql(u8, op_name, "operator==") or std.mem.eql(u8, op_name, "operator!=")) and
            inner.len >= 3 and (isStringViewType(ClangAst.getQualType(inner[1])) or isStringViewType(ClangAst.getDesugaredQualType(inner[1])) or
            isStringViewType(ClangAst.getQualType(inner[2])) or isStringViewType(ClangAst.getDesugaredQualType(inner[2])) or
            isStlWStringViewType(ClangAst.getQualType(inner[1])) or isStlWStringViewType(ClangAst.getDesugaredQualType(inner[1])) or
            isStlWStringViewType(ClangAst.getQualType(inner[2])) or isStlWStringViewType(ClangAst.getDesugaredQualType(inner[2]))))
        {
            const is_wide_sv = isStlWStringViewType(ClangAst.getQualType(inner[1])) or isStlWStringViewType(ClangAst.getDesugaredQualType(inner[1])) or
                isStlWStringViewType(ClangAst.getQualType(inner[2])) or isStlWStringViewType(ClangAst.getDesugaredQualType(inner[2]));
            self.uses_std = true;
            if (std.mem.eql(u8, op_name, "operator!=")) try self.write("!");
            try self.print("{s}.mem.eql({s}, ", .{ self.std_alias, if (is_wide_sv) "i32" else "u8" });
            try self.emitStringViewOperand(inner[1], is_wide_sv);
            try self.write(", ");
            try self.emitStringViewOperand(inner[2], is_wide_sv);
            try self.write(")");
            return;
        }
        if ((std.mem.eql(u8, op_name, "operator==") or std.mem.eql(u8, op_name, "operator!=")) and
            inner.len >= 3 and (self.isStlVectorExpr(inner[1]) or self.isStlVectorExpr(inner[2])))
        {
            self.uses_std = true;
            if (std.mem.eql(u8, op_name, "operator!=")) try self.write("!");
            try self.print("{s}.mem.eql(", .{self.std_alias});
            if (self.isStlVectorExpr(inner[1]) and self.isStlVectorExpr(inner[2])) {
                try self.write("@TypeOf((");
                try self.emitExpr(inner[1]);
                try self.write(").items[0]), (");
                try self.emitExpr(inner[1]);
                try self.write(").items, (");
                try self.emitExpr(inner[2]);
                try self.write(").items)");
            } else if (self.isStlVectorExpr(inner[1])) {
                const is_w = self.isStlWStringExpr(inner[1]);
                if (is_w) self.uses_wstring_helpers = true else self.uses_string_helpers = true;
                try self.print("{s}, (", .{if (is_w) "i32" else "u8"});
                try self.emitExpr(inner[1]);
                try self.write(").items, ");
                if (is_w) {
                    try self.write("zest_wstr.asSlice(");
                    try self.emitExpr(inner[2]);
                    try self.write(")");
                } else {
                    try self.emitStringArgAsBytes(inner[2]);
                }
                try self.write(")");
            } else {
                const is_w = self.isStlWStringExpr(inner[2]);
                if (is_w) self.uses_wstring_helpers = true else self.uses_string_helpers = true;
                try self.print("{s}, ", .{if (is_w) "i32" else "u8"});
                if (is_w) {
                    try self.write("zest_wstr.asSlice(");
                    try self.emitExpr(inner[1]);
                    try self.write(")");
                } else {
                    try self.emitStringArgAsBytes(inner[1]);
                }
                try self.write(", (");
                try self.emitExpr(inner[2]);
                try self.write(").items)");
            }
            return;
        }
        // `operator+=` on `std::string` / `std::wstring`:
        // - single character (`text += ch`, `s += 'x'`) -> `zest_wstr.pushBack(text, ch)`
        // - string/slice/ptr/array (`text += L"foo"`, `s += "bar"`) -> `zest_wstr.append(text, ...)`
        if (std.mem.eql(u8, op_name, "operator+=") and inner.len >= 3 and
            (self.isStlStringExpr(inner[1]) or self.isStlWStringExpr(inner[1])))
        {
            const is_wide = self.isStlWStringExpr(inner[1]);
            const helper = if (is_wide) "zest_wstr" else "zest_str";
            self.uses_std = true;
            if (is_wide) self.uses_wstring_helpers = true else self.uses_string_helpers = true;
            const rhs_u = unwrapCastsAndParens(inner[2]);
            const rhs_qt = ClangAst.getQualType(inner[2]);
            const rhs_dqt = ClangAst.getDesugaredQualType(inner[2]);
            const is_single_char = std.mem.eql(u8, ClangAst.getKind(rhs_u), "CharacterLiteral") or
                isIntegralCppType(rhs_dqt) or isIntegralCppType(rhs_qt);
            if (is_single_char) {
                try self.print("{s}.pushBack(", .{helper});
                try self.emitRefPtr(inner[1]);
                try self.write(", ");
                try self.emitExpr(inner[2]);
                try self.write(")");
            } else {
                try self.print("{s}.append(", .{helper});
                try self.emitRefPtr(inner[1]);
                try self.write(", ");
                try self.emitExpr(inner[2]);
                try self.write(")");
            }
            return;
        }
        // `operator+` on `std::string` / `std::wstring` -> `zest_str.concat(a, b)` / `zest_wstr.concat(a, b)`.
        if (std.mem.eql(u8, op_name, "operator+") and inner.len >= 3 and
            (self.isStlStringExpr(inner[1]) or self.isStlStringExpr(inner[2]) or
            self.isStlWStringExpr(inner[1]) or self.isStlWStringExpr(inner[2])))
        {
            const is_wide = self.isStlWStringExpr(inner[1]) or self.isStlWStringExpr(inner[2]);
            const helper = if (is_wide) "zest_wstr" else "zest_str";
            self.uses_std = true;
            if (is_wide) self.uses_wstring_helpers = true else self.uses_string_helpers = true;
            try self.print("{s}.concat(", .{helper});
            try self.emitExpr(inner[1]);
            try self.write(", ");
            try self.emitExpr(inner[2]);
            try self.write(")");
            return;
        }
        if (std.mem.eql(u8, op_name, "operator=") and inner.len >= 3) {
            if (self.isStlStringExpr(inner[1]) or self.isStlWStringExpr(inner[1])) {
                const is_wide = self.isStlWStringExpr(inner[1]);
                const helper = if (is_wide) "zest_wstr" else "zest_str";
                self.uses_std = true;
                if (is_wide) self.uses_wstring_helpers = true else self.uses_string_helpers = true;
                if (extractStdMoveArg(inner[2])) |moved_src| {
                    // Move-assign: guard self-move, free destination, transfer ownership, reset source.
                    const lbl = try self.allocBlkLabel();
                    try self.print("({s}: {{ const _dst = ", .{lbl});
                    try self.emitRefPtr(inner[1]);
                    try self.write("; const _src = ");
                    try self.emitRefPtr(moved_src);
                    try self.print("; if (_dst != _src) {{ _dst.deinit({s}.heap.c_allocator); _dst.* = _src.*; _src.* = .empty; }} break :{s}; }})", .{ self.std_alias, lbl });
                    return;
                }
                const rhs_same_str = if (is_wide) self.isStlWStringExpr(inner[2]) else self.isStlStringExpr(inner[2]);
                if (rhs_same_str) {
                    if (isLvalueExpr(inner[2])) {
                        try self.print("{s}.assignCopy(", .{helper});
                        try self.emitRefPtr(inner[1]);
                        try self.write(", ");
                        try self.emitRefPtr(inner[2]);
                        try self.write(")");
                    } else {
                        // Prvalue string (`s = makeStr()`): evaluate RHS before freeing LHS.
                        const lbl = try self.allocBlkLabel();
                        try self.print("({s}: {{ const _dst = ", .{lbl});
                        try self.emitRefPtr(inner[1]);
                        try self.write("; const _val = ");
                        try self.emitExpr(inner[2]);
                        try self.print("; _dst.deinit({s}.heap.c_allocator); _dst.* = _val; break :{s}; }})", .{ self.std_alias, lbl });
                    }
                    return;
                }
                // Assigning C-string literal, `const char*`/`const wchar_t*`, `string_view`, or fixed array.
                if (is_wide) {
                    try self.write("zest_wstr.assignCStr(");
                    try self.emitRefPtr(inner[1]);
                    try self.write(", ");
                    try self.emitExpr(inner[2]);
                    try self.write(")");
                } else {
                    try self.write("zest_str.assignSlice(");
                    try self.emitRefPtr(inner[1]);
                    try self.write(", ");
                    try self.emitStringArgAsBytes(inner[2]);
                    try self.write(")");
                }
                return;
            }
            if (self.isStlVectorExpr(inner[1])) {
                self.uses_std = true;
                if (extractStdMoveArg(inner[2])) |moved_src| {
                    const lbl = try self.allocBlkLabel();
                    try self.print("({s}: {{ const _dst = ", .{lbl});
                    try self.emitRefPtr(inner[1]);
                    try self.write("; const _src = ");
                    try self.emitRefPtr(moved_src);
                    try self.print("; if (_dst != _src) {{ _dst.deinit({s}.heap.c_allocator); _dst.* = _src.*; _src.* = .empty; }} break :{s}; }})", .{ self.std_alias, lbl });
                    return;
                }
                if (isLvalueExpr(inner[2])) {
                    const lbl = try self.allocBlkLabel();
                    try self.print("({s}: {{ const _dst = ", .{lbl});
                    try self.emitRefPtr(inner[1]);
                    try self.write("; const _src = ");
                    try self.emitRefPtr(inner[2]);
                    try self.print("; if (_dst != _src) {{ _dst.clearRetainingCapacity(); _dst.appendSlice({s}.heap.c_allocator, _src.items) catch @panic(\"OOM\"); }} break :{s}; }})", .{ self.std_alias, lbl });
                    return;
                }
                // Prvalue vector (`self.key_ = HexToBytes(...)`): evaluate RHS first, then free old buffer.
                const lbl = try self.allocBlkLabel();
                try self.print("({s}: {{ const _dst = ", .{lbl});
                try self.emitRefPtr(inner[1]);
                try self.write("; const _val = ");
                try self.emitExpr(inner[2]);
                try self.print("; _dst.deinit({s}.heap.c_allocator); _dst.* = _val; break :{s}; }})", .{ self.std_alias, lbl });
                return;
            }
            if (self.isStlMapExpr(inner[1])) {
                self.uses_map_helpers = true;
                if (extractStdMoveArg(inner[2])) |moved_src| {
                    // Move-assign: guard self-move, free destination keys/values, transfer table, reset source.
                    const lbl = try self.allocBlkLabel();
                    try self.print("({s}: {{ const _dst = ", .{lbl});
                    try self.emitMapPtrExpr(inner[1], false);
                    try self.write("; const _src = ");
                    try self.emitMapPtrExpr(moved_src, false);
                    try self.print("; if (_dst != _src) {{ zest_map.deinit(_dst); _dst.* = _src.*; _src.* = .empty; }} break :{s}; }})", .{lbl});
                    return;
                }
                if (isLvalueExpr(inner[2])) {
                    // Copy-assign: guard self-assign, deep-clone source before freeing destination.
                    const lbl = try self.allocBlkLabel();
                    try self.print("({s}: {{ const _dst = ", .{lbl});
                    try self.emitMapPtrExpr(inner[1], false);
                    try self.write("; const _src = ");
                    try self.emitMapPtrExpr(inner[2], false);
                    try self.print("; if (_dst != _src) {{ const _cloned = zest_map.clone(_src); zest_map.deinit(_dst); _dst.* = _cloned; }} break :{s}; }})", .{lbl});
                    return;
                }
                // Prvalue map (`m = makeMap()`): evaluate RHS before freeing destination.
                const lbl = try self.allocBlkLabel();
                try self.print("({s}: {{ const _dst = ", .{lbl});
                try self.emitMapPtrExpr(inner[1], false);
                try self.write("; const _val = ");
                try self.emitExpr(inner[2]);
                try self.print("; zest_map.deinit(_dst); _dst.* = _val; break :{s}; }})", .{lbl});
                return;
            }
            if (self.isStlLiftedExpr(inner[1]) or self.isStlOptionalExpr(inner[1])) {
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

        // 1c. `CheckedNumeric<T>` compound assignment operators (`+=`, `-=`, `*=`, `/=`, `%=`, `<<=`, `>>=`, `|=`, `&=`, `^=`)!
        if (inner.len >= 3 and self.isCheckedNumericExpr(inner[1])) {
            const cn_method: ?[]const u8 = if (std.mem.eql(u8, op_name, "operator+="))
                "addAssign"
            else if (std.mem.eql(u8, op_name, "operator-="))
                "subAssign"
            else if (std.mem.eql(u8, op_name, "operator*="))
                "mulAssign"
            else if (std.mem.eql(u8, op_name, "operator/="))
                "divAssign"
            else if (std.mem.eql(u8, op_name, "operator%="))
                "remAssign"
            else if (std.mem.eql(u8, op_name, "operator<<="))
                "shlAssign"
            else if (std.mem.eql(u8, op_name, "operator>>="))
                "shrAssign"
            else if (std.mem.eql(u8, op_name, "operator|="))
                "bitOrAssign"
            else if (std.mem.eql(u8, op_name, "operator&="))
                "bitAndAssign"
            else if (std.mem.eql(u8, op_name, "operator^="))
                "bitXorAssign"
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

        // 3. Lambda / functor invocation `operator()` -> `obj.<call_method>(args...)`!
        // Uses the resolved `decl_zig_names` entry so templated functor specializations
        // (`call_i32`, `call_f64`) dispatch to their exact mangled Zig method name.
        if (std.mem.eql(u8, op_name, "operator()")) {
            const cid = findCalleeRefId(inner[0]);
            const call_method = if (cid) |id| self.decl_zig_names.get(id) orelse "call" else "call";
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
            try self.print(".{s}(", .{try escapeZigIdent(self.arena, call_method)});
            try self.emitCallArgList(inner[2..], ref_flags, ptr_flags, vt_flags, null, false, cid);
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
                    try self.emitCallArgList(inner[2..], ref_flags, ptr_flags, vt_flags, null, false, cid);
                    try self.write(")");
                    return;
                } else {
                    // Free overloaded operator function (e.g. `operator-(a, b)` -> `sub(&a, &b)`).
                    const callee_expr = unwrapFunctionDecay(inner[0]);
                    try self.emitExpr(callee_expr);
                    try self.write("(");
                    try self.emitCallArgList(inner[1..], ref_flags, ptr_flags, vt_flags, null, false, cid);
                    try self.write(")");
                    return;
                }
            }
        }

        // Fallback for non-user operators (e.g. skipped-header member operators,
        // implicit copy assignment, or builtin/STL subscript/arithmetic).
        if (std.mem.eql(u8, op_name, "operator=") and inner.len >= 3) {
            if (try self.tryEmitBareUnionFieldAssign(inner[1], inner[2])) {
                return;
            }
            try self.emitExpr(inner[1]);
            try self.write(" = ");
            try self.emitExpr(inner[2]);
            return;
        }
        // Member operator declared in a skipped header (not in `decl_zig_names`):
        // route to the deterministic Zig method name (`.arrow()`, `.add(...)`,
        // `.deref()`, `.index(...)`, etc.) so ZERO raw `@"operator..."` leak!
        if (findCalleeRefKind(inner[0])) |ckind| {
            if (std.mem.eql(u8, ckind, "CXXMethodDecl") or std.mem.eql(u8, ckind, "CXXConversionDecl")) {
                const extra_arity = if (inner.len >= 2) inner.len - 2 else 0;
                if (try mapCppOperatorNameEx(self.arena, op_name, true, extra_arity)) |mapped_m| {
                    const lhs_u = unwrapCastsAndParens(inner[1]);
                    if (std.mem.eql(u8, ClangAst.getKind(lhs_u), "DeclRefExpr") and
                        ClangAst.getRefDecl(lhs_u) != null and
                        self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(lhs_u).?)))
                    {
                        try self.emitDeclRef(lhs_u, false);
                    } else {
                        try self.emitExpr(inner[1]);
                    }
                    try self.print(".{s}(", .{try escapeZigIdent(self.arena, mapped_m)});
                    try self.emitCallArgList(inner[2..], null, null, null, null, false, null);
                    try self.write(")");
                    return;
                }
            }
        }
        if (std.mem.eql(u8, op_name, "operator[]") and inner.len >= 3) {
            try self.emitExpr(inner[1]);
            try self.write("[");
            try self.emitIndexExpr(inner[2]);
            try self.write("]");
            return;
        }
        if (std.mem.startsWith(u8, op_name, "operator") and inner.len >= 3) {
            // Zig forbids `==` / `!=` directly on string literals or byte slices
            // (`error: cannot compare strings with ==`). Lower overloaded string
            // equality against narrow or wide string literals to `std.mem.eql`.
            if ((std.mem.eql(u8, op_name, "operator==") or std.mem.eql(u8, op_name, "operator!=")) and
                (isStringLiteralExpr(inner[1]) or isStringLiteralExpr(inner[2])))
            {
                const is_wide = isWideStringLiteral(unwrapCastsAndParens(inner[1])) or
                    isWideStringLiteral(unwrapCastsAndParens(inner[2])) or
                    self.isStlWStringExpr(inner[1]) or self.isStlWStringExpr(inner[2]);
                self.uses_std = true;
                if (std.mem.eql(u8, op_name, "operator!=")) try self.write("!");
                if (is_wide) {
                    self.uses_wstring_helpers = true;
                    try self.print("{s}.mem.eql(i32, zest_wstr.asSlice(", .{self.std_alias});
                    try self.emitExpr(inner[1]);
                    try self.write("), zest_wstr.asSlice(");
                    try self.emitExpr(inner[2]);
                    try self.write("))");
                } else {
                    self.uses_string_helpers = true;
                    try self.print("{s}.mem.eql(u8, ", .{self.std_alias});
                    try self.emitStringArgAsBytes(inner[1]);
                    try self.write(", ");
                    try self.emitStringArgAsBytes(inner[2]);
                    try self.write(")");
                }
                return;
            }
            const sym = op_name["operator".len..];
            const is_cmp_assign = isCompoundAssignOpName(op_name);
            if (!is_cmp_assign) try self.write("(");
            try self.emitExpr(inner[1]);
            try self.print(" {s} ", .{sym});
            try self.emitExpr(inner[2]);
            if (!is_cmp_assign) try self.write(")");
            return;
        }
        // Unary non-user operator fallback (`operator->`, `operator*`, etc.) —
        // never fall through to `emitCallExpr` which would emit `@"operator..."`.
        if (std.mem.startsWith(u8, op_name, "operator") and inner.len == 2) {
            if (try mapCppOperatorNameEx(self.arena, op_name, true, 0)) |mapped_u| {
                try self.emitExpr(inner[1]);
                try self.print(".{s}()", .{try escapeZigIdent(self.arena, mapped_u)});
                return;
            }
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

        // Pointer-to-member-function call `(obj->*pmf)(args...)` or `(obj.*pmf)(args...)`:
        // Clang represents the callee as `ParenExpr` wrapping `BinaryOperator("->*" | ".*")`.
        // Lower cleanly to `pmf(obj_ptr, args...)` so invalid Zig `->*` syntax is never emitted.
        const callee_u = unwrapCastsAndParens(callee_expr);
        if (std.mem.eql(u8, ClangAst.getKind(callee_u), "BinaryOperator")) {
            const bop = ClangAst.getStr(callee_u, "opcode") orelse "";
            if (std.mem.eql(u8, bop, "->*") or std.mem.eql(u8, bop, ".*")) {
                const bin_in = ClangAst.getInner(callee_u);
                if (bin_in.len == 2) {
                    const pmf_needs_unwrap = self.exprProducesOptionalPtr(bin_in[1]) or
                        findTopLevelMemberFnPtrMarker(ClangAst.getQualType(bin_in[1])) != null or
                        findTopLevelMemberFnPtrMarker(ClangAst.getDesugaredQualType(bin_in[1])) != null;
                    if (pmf_needs_unwrap and !isTrivialExpr(bin_in[1])) try self.write("(");
                    try self.emitExpr(bin_in[1]);
                    if (pmf_needs_unwrap and !isTrivialExpr(bin_in[1])) try self.write(")");
                    if (pmf_needs_unwrap) try self.write(".?");
                    try self.write("(");
                    if (std.mem.eql(u8, bop, ".*")) {
                        try self.emitRefPtr(bin_in[0]);
                    } else {
                        const obj_needs_unwrap = self.exprProducesOptionalPtr(bin_in[0]);
                        if (obj_needs_unwrap and !isTrivialExpr(bin_in[0])) try self.write("(");
                        try self.emitExpr(bin_in[0]);
                        if (obj_needs_unwrap and !isTrivialExpr(bin_in[0])) try self.write(")");
                        if (obj_needs_unwrap) try self.write(".?");
                    }
                    if (args.len > 0) {
                        try self.write(", ");
                        try self.emitCallArgList(args, ref_flags, ptr_flags, vt_flags, variadic_fixed, false, callee_id);
                    }
                    try self.write(")");
                    return;
                }
            }
        }

        const is_extern_call = !is_user_decl or (callee_id != null and !self.decl_zig_names.contains(callee_id.?));
        const callee_returns_err = callee_id != null and self.fn_returns_error.contains(callee_id.?);
        if (callee_returns_err and self.current_fn_can_try) try self.write("try ");
        try self.emitExpr(callee_expr);
        try self.write("(");
        try self.emitCallArgList(args, ref_flags, ptr_flags, vt_flags, variadic_fixed, is_extern_call, callee_id);
        try self.write(")");
        if (callee_returns_err and !self.current_fn_can_try) try self.write(" catch unreachable");
    }

    /// Resolves a `CXXDefaultArgExpr` to its concrete default-argument expression:
    /// prefers the inline `CXXDefaultArgExpr.inner[0]` emitted by Clang 22, falling
    /// back to the indexed `ParmVarDecl` default initializer on `callee_id` at
    /// `arg_idx` (propagated across header forward declarations) when `inner` is absent.
    fn resolveDefaultArgExpr(
        self: *const CppTranslator,
        arg: std.json.Value,
        callee_id: ?[]const u8,
        arg_idx: usize,
    ) ?std.json.Value {
        if (!std.mem.eql(u8, ClangAst.getKind(arg), "CXXDefaultArgExpr")) return arg;
        const inner = ClangAst.getInner(arg);
        if (inner.len > 0) return inner[0];
        if (callee_id) |cid| {
            if (self.fn_param_default_exprs.get(cid)) |defs| {
                if (arg_idx < defs.len) return defs[arg_idx];
            }
        }
        return null;
    }

    /// Emits a comma-separated call argument list, reconciling `CXXDefaultArgExpr`
    /// default values, C++ reference parameters (`*T`/`*const T` via `emitArgForRef`),
    /// VTable interface values (passed by value without `&`), `new[]` slice-to-pointer
    /// decay (`.ptr`), and trailing variadic arguments bundled into a Zig tuple.
    fn emitCallArgList(
        self: *CppTranslator,
        args: []const std.json.Value,
        ref_flags: ?[]const bool,
        ptr_flags: ?[]const bool,
        vt_flags: ?[]const bool,
        variadic_fixed: ?usize,
        is_extern_c_call: bool,
        callee_id: ?[]const u8,
    ) anyerror!void {
        const fixed_limit = variadic_fixed orelse args.len;
        const fixed_count = @min(fixed_limit, args.len);

        for (args[0..fixed_count], 0..) |raw_arg, idx| {
            if (idx > 0) try self.write(", ");
            const arg = self.resolveDefaultArgExpr(raw_arg, callee_id, idx) orelse raw_arg;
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
            if (std.mem.eql(u8, raw_name, "__builtin_inff")) {
                self.uses_std = true;
                try self.print("{s}.math.inf(f32)", .{self.std_alias});
                return true;
            }
            if (std.mem.eql(u8, raw_name, "__builtin_inf")) {
                self.uses_std = true;
                try self.print("{s}.math.inf(f64)", .{self.std_alias});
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

        // GoogleTest & GoogleMock shim assertions (`__zest_expect_*`) -> `try std.testing.expect*` / `try zest_gmock.expectThat`!
        if (std.mem.startsWith(u8, raw_name, "__zest_expect_")) {
            self.uses_std = true;
            if (std.mem.eql(u8, raw_name, "__zest_expect_that") and args.len == 2) {
                self.uses_gmock = true;
                try self.write("try zest_gmock.expectThat(");
                try self.emitExpr(args[0]);
                try self.write(", ");
                try self.emitExpr(args[1]);
                try self.write(")");
                return true;
            }
            if (std.mem.eql(u8, raw_name, "__zest_expect_streq") and args.len == 2) {
                self.uses_gmock = true;
                try self.write("try zest_gmock.expectStrEq(");
                try self.emitExpr(args[0]);
                try self.write(", ");
                try self.emitExpr(args[1]);
                try self.write(")");
                return true;
            }
            if (std.mem.eql(u8, raw_name, "__zest_expect_strne") and args.len == 2) {
                self.uses_gmock = true;
                try self.write("try zest_gmock.expectStrNe(");
                try self.emitExpr(args[0]);
                try self.write(", ");
                try self.emitExpr(args[1]);
                try self.write(")");
                return true;
            }
            if (std.mem.eql(u8, raw_name, "__zest_expect_eq") and args.len == 2) {
                if (self.isStlWStringExpr(args[0]) or self.isStlWStringExpr(args[1]) or
                    isStlWStringViewType(ClangAst.getQualType(args[0])) or isStlWStringViewType(ClangAst.getDesugaredQualType(args[0])) or
                    isStlWStringViewType(ClangAst.getQualType(args[1])) or isStlWStringViewType(ClangAst.getDesugaredQualType(args[1])))
                {
                    self.uses_wstring_helpers = true;
                    try self.print("try {s}.testing.expectEqualSlices(i32, zest_wstr.asSlice(", .{self.std_alias});
                    try self.emitExpr(args[0]);
                    try self.write("), zest_wstr.asSlice(");
                    try self.emitExpr(args[1]);
                    try self.write("))");
                    return true;
                }
                if (self.isStlStringExpr(args[0]) and self.isStlStringExpr(args[1])) {
                    try self.print("try {s}.testing.expectEqualStrings((", .{self.std_alias});
                    try self.emitExpr(args[0]);
                    try self.write(").items, (");
                    try self.emitExpr(args[1]);
                    try self.write(").items)");
                    return true;
                }
                if (self.isStlVectorExpr(args[0]) and self.isStlVectorExpr(args[1])) {
                    try self.print("try {s}.testing.expectEqualSlices(@TypeOf((", .{self.std_alias});
                    try self.emitExpr(args[0]);
                    try self.write(").items[0]), (");
                    try self.emitExpr(args[0]);
                    try self.write(").items, (");
                    try self.emitExpr(args[1]);
                    try self.write(").items)");
                    return true;
                }
                if (self.isStlStringExpr(args[0]) or self.isStlStringExpr(args[1])) {
                    self.uses_gmock = true;
                    try self.write("try zest_gmock.expectStrEq(");
                    try self.emitExpr(args[0]);
                    try self.write(", ");
                    try self.emitExpr(args[1]);
                    try self.write(")");
                    return true;
                }
                try self.print("try {s}.testing.expectEqual(", .{self.std_alias});
                try self.emitExpr(args[0]);
                try self.write(", ");
                try self.emitExpr(args[1]);
                try self.write(")");
                return true;
            }
            if (std.mem.eql(u8, raw_name, "__zest_expect_ne") and args.len == 2) {
                if (self.isStlWStringExpr(args[0]) or self.isStlWStringExpr(args[1]) or
                    isStlWStringViewType(ClangAst.getQualType(args[0])) or isStlWStringViewType(ClangAst.getDesugaredQualType(args[0])) or
                    isStlWStringViewType(ClangAst.getQualType(args[1])) or isStlWStringViewType(ClangAst.getDesugaredQualType(args[1])))
                {
                    self.uses_wstring_helpers = true;
                    try self.print("try {s}.testing.expect(!{s}.mem.eql(i32, zest_wstr.asSlice(", .{ self.std_alias, self.std_alias });
                    try self.emitExpr(args[0]);
                    try self.write("), zest_wstr.asSlice(");
                    try self.emitExpr(args[1]);
                    try self.write(")))");
                    return true;
                }
                if (self.isStlVectorExpr(args[0]) and self.isStlVectorExpr(args[1])) {
                    try self.print("try {s}.testing.expect(!{s}.mem.eql(@TypeOf((", .{ self.std_alias, self.std_alias });
                    try self.emitExpr(args[0]);
                    try self.write(").items[0]), (");
                    try self.emitExpr(args[0]);
                    try self.write(").items, (");
                    try self.emitExpr(args[1]);
                    try self.write(").items))");
                    return true;
                }
                if (self.isStlStringExpr(args[0]) or self.isStlStringExpr(args[1])) {
                    self.uses_gmock = true;
                    try self.write("try zest_gmock.expectStrNe(");
                    try self.emitExpr(args[0]);
                    try self.write(", ");
                    try self.emitExpr(args[1]);
                    try self.write(")");
                    return true;
                }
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

        // GoogleMock matcher calls (identified by `__zest_matcher_tag` return type)
        // -> zero-allocation Zig comptime `zest_gmock.*` constructors!
        if (std.mem.find(u8, ClangAst.getDesugaredQualType(call_node), "__zest_matcher_tag") != null or
            std.mem.find(u8, ClangAst.getQualType(call_node), "__zest_matcher_tag") != null)
        {
            self.uses_gmock = true;
            if (std.mem.eql(u8, raw_name, "ElementsAre") or
                std.mem.eql(u8, raw_name, "AllOf") or
                std.mem.eql(u8, raw_name, "AnyOf"))
            {
                try self.print("zest_gmock.{s}(.{{ ", .{raw_name});
                for (args, 0..) |arg, idx| {
                    if (idx > 0) try self.write(", ");
                    try self.emitExpr(arg);
                }
                try self.write(" })");
                return true;
            }
            if (std.mem.eql(u8, raw_name, "ElementsAreArray")) {
                if (args.len == 1) {
                    try self.write("zest_gmock.ElementsAreArray(");
                    try self.emitExpr(args[0]);
                    try self.write(")");
                    return true;
                } else if (args.len == 2) {
                    try self.write("zest_gmock.ElementsAreArray((");
                    try self.emitSliceTarget(args[0]);
                    try self.write(")[0..");
                    try self.emitIndexExpr(args[1]);
                    try self.write("])");
                    return true;
                }
            }
            if (std.mem.eql(u8, raw_name, "IsEmpty") and args.len == 0) {
                try self.write("zest_gmock.IsEmpty()");
                return true;
            }
            const unary_matchers = [_][]const u8{
                "Not", "Eq", "Ne", "Gt", "Ge", "Lt", "Le", "SizeIs", "HasSubstr", "Optional",
            };
            for (unary_matchers) |mname| {
                if (std.mem.eql(u8, raw_name, mname) and args.len == 1) {
                    try self.print("zest_gmock.{s}(", .{mname});
                    try self.emitExpr(args[0]);
                    try self.write(")");
                    return true;
                }
            }
        }

        // C++11/17 STL tuple & pair factories and element access:
        // `std::make_tuple(a, b, ...)`, `std::make_pair(a, b)`, `std::get<I>(t)`.
        if (std.mem.eql(u8, raw_name, "make_tuple")) {
            const c_qt = ClangAst.getQualType(call_node);
            const c_dqt = ClangAst.getDesugaredQualType(call_node);
            if (isStlTupleType(c_qt) or isStlTupleType(c_dqt)) {
                const eff_qt = if (shouldPreferDesugaredType(c_qt, c_dqt)) c_dqt else c_qt;
                const tup_ty = try self.translateType(eff_qt, false);
                try self.print("@as({s}, .{{ ", .{tup_ty});
                for (args, 0..) |arg, idx| {
                    if (idx > 0) try self.write(", ");
                    try self.emitExpr(arg);
                }
                try self.write(" })");
                return true;
            }
        }
        if (std.mem.eql(u8, raw_name, "make_pair") and args.len == 2) {
            const c_qt = ClangAst.getQualType(call_node);
            const c_dqt = ClangAst.getDesugaredQualType(call_node);
            if (isStlPairType(c_qt) or isStlPairType(c_dqt)) {
                const eff_qt = if (shouldPreferDesugaredType(c_qt, c_dqt)) c_dqt else c_qt;
                const pair_ty = try self.translateType(eff_qt, false);
                try self.print("@as({s}, .{{ .first = ", .{pair_ty});
                try self.emitExpr(args[0]);
                try self.write(", .second = ");
                try self.emitExpr(args[1]);
                try self.write(" })");
                return true;
            }
        }
        if (std.mem.eql(u8, raw_name, "get") and args.len == 1) {
            const a0 = unwrapCastsAndParens(args[0]);
            const a0_qt = ClangAst.getQualType(a0);
            const a0_dqt = ClangAst.getDesugaredQualType(a0);
            const is_pair_arg = isStlPairType(a0_qt) or isStlPairType(a0_dqt);
            const is_tuple_or_arr = isStlTupleType(a0_qt) or isStlTupleType(a0_dqt) or isStdArrayType(a0_qt) or isStdArrayType(a0_dqt);
            if (is_pair_arg or is_tuple_or_arr) {
                var idx_opt = extractTupleGetIndex(ClangAst.getQualType(call_node)) orelse blk: {
                    const c_in = ClangAst.getInner(call_node);
                    if (c_in.len > 0) break :blk extractTupleGetIndex(ClangAst.getQualType(c_in[0]));
                    break :blk null;
                };
                if (idx_opt == null) {
                    // C++14 `std::get<T>(tuple_or_pair)` get-by-type: match the call's
                    // desugared return type against the unique element index.
                    const ret_qt = ClangAst.getDesugaredQualType(call_node);
                    const ret_clean = stripTypeQualifiers(ret_qt);
                    const ret_zig = try self.translateType(ret_clean, false);
                    const tpl_src = if (a0_dqt.len > 0) a0_dqt else a0_qt;
                    const inner_opt = if (is_pair_arg) extractPairTemplateInner(tpl_src) else extractTupleTemplateInner(tpl_src);
                    if (inner_opt) |tpl_inner| {
                        var it = splitTopLevelCommas(tpl_inner);
                        var i: usize = 0;
                        var found: ?usize = null;
                        var matches: usize = 0;
                        while (it.next()) |raw_elem| : (i += 1) {
                            const etrim = std.mem.trim(u8, raw_elem, " \t");
                            if (etrim.len == 0) continue;
                            const ezig = try self.translateType(stripTypeQualifiers(etrim), false);
                            if (std.mem.eql(u8, ezig, ret_zig)) {
                                found = i;
                                matches += 1;
                            }
                        }
                        if (matches == 1) idx_opt = found;
                    }
                }
                if (idx_opt) |idx| {
                    try self.write("(");
                    try self.emitExpr(args[0]);
                    if (is_pair_arg) {
                        try self.write(if (idx == 0) ").first" else ").second");
                    } else {
                        try self.print(")[{d}]", .{idx});
                    }
                    return true;
                }
            }
        }

        // `std::begin(x)` / `std::cbegin(x)` and `std::end(x)` / `std::cend(x)`
        if (args.len == 1 and (std.mem.eql(u8, raw_name, "begin") or std.mem.eql(u8, raw_name, "cbegin") or
            std.mem.eql(u8, raw_name, "end") or std.mem.eql(u8, raw_name, "cend")))
        {
            const a0 = unwrapArrayToPointerDecay(args[0]);
            const a0_qt = ClangAst.getQualType(a0);
            const a0_dqt = ClangAst.getDesugaredQualType(a0);
            const is_known_container = self.isStlVectorExpr(a0) or
                self.isStlLiftedExpr(a0) or
                isFixedArrayType(a0_qt) or isFixedArrayType(a0_dqt) or
                isStdArrayType(a0_qt) or isStdArrayType(a0_dqt) or
                isSpanType(a0_qt) or isSpanType(a0_dqt);
            if (is_known_container) {
                const is_end = std.mem.eql(u8, raw_name, "end") or std.mem.eql(u8, raw_name, "cend");
                try self.emitContainerBeginEndPtr(a0, is_end);
                return true;
            }
        }

        // STL iterator-range algorithms: `std::copy`, `std::fill`, `std::equal`
        if (args.len == 3 and std.mem.eql(u8, raw_name, "copy")) {
            // Use `@memmove` so overlapping left-shifts (`std::copy(a + 2, a + 5, a)`) are sound.
            const lbl = try self.allocBlkLabel();
            try self.print("({s}: {{ const _src = ", .{lbl});
            try self.emitPointerRangeSlice(args[0], args[1], false);
            try self.write("; const _dst = ");
            try self.emitMutableDstPtr(args[2]);
            try self.print("; @memmove(_dst[0.._src.len], _src); break :{s} _dst + _src.len; }})", .{lbl});
            return true;
        }
        if (args.len == 3 and std.mem.eql(u8, raw_name, "fill")) {
            try self.write("@memset(");
            try self.emitPointerRangeSlice(args[0], args[1], true);
            try self.write(", ");
            try self.emitExpr(args[2]);
            try self.write(")");
            return true;
        }
        if ((args.len == 3 or args.len == 4) and std.mem.eql(u8, raw_name, "equal")) {
            self.uses_std = true;
            const lbl = try self.allocBlkLabel();
            try self.print("({s}: {{ const _a = ", .{lbl});
            try self.emitPointerRangeSlice(args[0], args[1], false);
            if (args.len == 4 and isIteratorOrPtrExpr(args[3])) {
                try self.write("; const _b = ");
                try self.emitPointerRangeSlice(args[2], args[3], false);
                try self.print("; break :{s} {s}.mem.eql(@TypeOf(_a[0]), _a, _b); }})", .{ lbl, self.std_alias });
            } else if (args.len == 4) {
                // 4-arg binary predicate overload: `std::equal(first1, last1, first2, pred)`
                try self.write("; const _b = ");
                try self.emitSliceTarget(args[2]);
                try self.write("; const _pred = ");
                try self.emitExpr(args[3]);
                try self.print("; var _ok = true; for (_a, 0..) |_ea, _i| {{ const _m = if (comptime @typeInfo(@TypeOf(_pred)) == .@\"struct\") _pred.call(_ea, _b[_i]) else _pred(_ea, _b[_i]); if (!_m) {{ _ok = false; break; }} }} break :{s} _ok; }})", .{lbl});
            } else {
                try self.write("; const _b = ");
                try self.emitSliceTarget(args[2]);
                try self.print("; break :{s} {s}.mem.eql(@TypeOf(_a[0]), _a, _b[0.._a.len]); }})", .{ lbl, self.std_alias });
            }
            return true;
        }

        // 1-arg math builtins, `std::size`, `strlen`, `FxAlignToBoundary<N>`,
        // `fxcrt::GetUInt*`/`FromLE*`/`FromBE*`, `pdfium::byte_span_from_ref`,
        // `std::to_array`, and transparent `std::move`/`std::forward`.
        if (args.len == 1) {
            if (std.mem.eql(u8, raw_name, "size")) {
                const a0 = unwrapArrayToPointerDecay(args[0]);
                const a0_qt = ClangAst.getQualType(a0);
                const a0_dqt = ClangAst.getDesugaredQualType(a0);
                const is_known_container = self.isStlVectorExpr(a0) or
                    self.isStlLiftedExpr(a0) or
                    isFixedArrayType(a0_qt) or isFixedArrayType(a0_dqt) or
                    isStdArrayType(a0_qt) or isStdArrayType(a0_dqt) or
                    isSpanType(a0_qt) or isSpanType(a0_dqt);
                if (is_known_container) {
                    if (self.isStlVectorExpr(a0)) {
                        try self.write("(");
                        try self.emitExpr(a0);
                        try self.write(").items.len");
                    } else {
                        try self.write("(");
                        try self.emitExpr(a0);
                        try self.write(").len");
                    }
                    return true;
                }
            }
            if (std.mem.eql(u8, raw_name, "byte_span_from_ref")) {
                self.uses_std = true;
                try self.print("{s}.mem.asBytes(&", .{self.std_alias});
                try self.emitExpr(args[0]);
                try self.write(")");
                return true;
            }
            if (std.mem.eql(u8, raw_name, "as_bytes") or std.mem.eql(u8, raw_name, "as_writable_bytes")) {
                self.uses_std = true;
                try self.print("{s}.mem.sliceAsBytes(", .{self.std_alias});
                try self.emitSliceOrArrayArg(args[0]);
                try self.write(")");
                return true;
            }
            if (std.mem.eql(u8, raw_name, "__builtin_bswap16") or
                std.mem.eql(u8, raw_name, "__builtin_bswap32") or
                std.mem.eql(u8, raw_name, "__builtin_bswap64"))
            {
                try self.write("@byteSwap(");
                try self.emitExpr(args[0]);
                try self.write(")");
                return true;
            }
            const endian_convs = .{
                .{ "FromLE16", "littleToNative", "u16" },
                .{ "FromLE32", "littleToNative", "u32" },
                .{ "FromLE64", "littleToNative", "u64" },
                .{ "FromBE16", "bigToNative", "u16" },
                .{ "FromBE32", "bigToNative", "u32" },
                .{ "FromBE64", "bigToNative", "u64" },
            };
            inline for (endian_convs) |entry| {
                if (std.mem.eql(u8, raw_name, entry[0])) {
                    self.uses_std = true;
                    try self.print("{s}.mem.{s}({s}, ", .{ self.std_alias, entry[1], entry[2] });
                    try self.emitExpr(args[0]);
                    try self.write(")");
                    return true;
                }
            }
            if (std.mem.eql(u8, raw_name, "move") or
                std.mem.eql(u8, raw_name, "forward") or
                std.mem.eql(u8, raw_name, "to_array") or
                std.mem.eql(u8, raw_name, "WrapUnique"))
            {
                try self.emitExpr(args[0]);
                return true;
            }
            if (std.mem.eql(u8, raw_name, "__builtin_nanf")) {
                self.uses_std = true;
                try self.print("{s}.math.nan(f32)", .{self.std_alias});
                return true;
            }
            if (std.mem.eql(u8, raw_name, "__builtin_nan")) {
                self.uses_std = true;
                try self.print("{s}.math.nan(f64)", .{self.std_alias});
                return true;
            }
            if (std.mem.eql(u8, raw_name, "isnan") or std.mem.eql(u8, raw_name, "__builtin_isnan")) {
                self.uses_std = true;
                try self.print("{s}.math.isNan(", .{self.std_alias});
                try self.emitExpr(args[0]);
                try self.write(")");
                return true;
            }
            if (std.mem.eql(u8, raw_name, "isinf") or std.mem.eql(u8, raw_name, "__builtin_isinf")) {
                self.uses_std = true;
                try self.print("{s}.math.isInf(", .{self.std_alias});
                try self.emitExpr(args[0]);
                try self.write(")");
                return true;
            }
            if (std.mem.eql(u8, raw_name, "isfinite") or std.mem.eql(u8, raw_name, "__builtin_isfinite")) {
                self.uses_std = true;
                try self.print("{s}.math.isFinite(", .{self.std_alias});
                try self.emitExpr(args[0]);
                try self.write(")");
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

        // 3-arg std::clamp & memory operations: clamp / memcpy / memmove / memset
        if (args.len == 3) {
            if (std.mem.eql(u8, raw_name, "clamp")) {
                self.uses_std = true;
                try self.print("{s}.math.clamp(", .{self.std_alias});
                try self.emitExpr(args[0]);
                try self.write(", ");
                try self.emitExpr(args[1]);
                try self.write(", ");
                try self.emitExpr(args[2]);
                try self.write(")");
                return true;
            }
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
        if (extractBeginEndTarget(expr)) |be| {
            try self.emitContainerBeginEndPtr(be.target, be.is_end);
            return;
        }
        if (isFixedArrayDecayExpr(expr)) {
            try self.emitExpr(unwrapArrayToPointerDecay(expr));
            return;
        }
        if (self.isNewArrayExpr(expr)) {
            try self.emitExpr(expr);
            return;
        }
        const u_expr = unwrapArrayToPointerDecay(expr);
        const u_kind = ClangAst.getKind(u_expr);
        if (isStringLiteralExpr(expr)) {
            // Wide string literals lower to prefix `&[_:0]i32{...}`, which must be
            // parenthesized so postfix `[0..len]` binds to the pointer, not the array.
            // Check both `u_expr` (which unwraps transparent explicit casts like
            // `static_cast<const wchar_t*>(L"hello")`) and `unwrapCastsAndParens(u_expr)`.
            const is_wide_lit = isWideStringLiteral(u_expr) or isWideStringLiteral(unwrapCastsAndParens(u_expr));
            if (is_wide_lit) try self.write("(");
            try self.emitExpr(expr);
            if (is_wide_lit) try self.write(")");
            return;
        }
        // Lifted STL `.c_str()` / `.data()` and pointer arithmetic (`dst + 1`, `cp + 1`)
        // already emit non-optional Zig multi/sentinel pointers (`[*:0]const T` / `[*]T`),
        // so slice them directly without a redundant `@ptrCast` (which can also
        // see libc++'s un-desugared `const value_type *` typedef). Parenthesize
        // `BinaryOperator` so every `[0..len]` caller (`@memcpy`, `@memset`, views)
        // slices `(dst + 1)[0..n]` rather than `dst + 1[0..n]`.
        if (std.mem.eql(u8, u_kind, "BinaryOperator")) {
            try self.write("(");
            try self.emitExpr(u_expr);
            try self.write(")");
            return;
        }
        if (std.mem.eql(u8, u_kind, "CXXMemberCallExpr")) {
            const u_in = ClangAst.getInner(u_expr);
            if (u_in.len >= 1 and std.mem.eql(u8, ClangAst.getKind(u_in[0]), "MemberExpr")) {
                const mname = ClangAst.getStr(u_in[0], "name") orelse "";
                const m_in = ClangAst.getInner(u_in[0]);
                if (m_in.len > 0 and (self.isStlVectorExpr(m_in[0]) or self.isStlLiftedExpr(m_in[0])) and
                    (std.mem.eql(u8, mname, "c_str") or std.mem.eql(u8, mname, "data")))
                {
                    try self.emitExpr(u_expr);
                    return;
                }
            }
        }
        if (self.isExprIndexedPtr(expr)) {
            try self.emitExpr(expr);
            if (self.exprProducesOptionalPtr(expr)) try self.write(".?");
            return;
        }
        const raw_qt = ClangAst.getQualType(expr);
        const raw_dqt = ClangAst.getDesugaredQualType(expr);
        // Prefer `desugaredQualType` so libc++ typedef returns like `const value_type *`
        // (from `std::string::c_str()` / `std::wstring::c_str()`) resolve to `u8` / `i32`.
        const qt = if (raw_dqt.len > 0) raw_dqt else raw_qt;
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
    /// preserves string literals directly, and unwraps optional pointers via `.?`
    /// only when `exprProducesOptionalPtr` confirms the emitted Zig type is optional.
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
        if (self.exprProducesOptionalPtr(expr)) {
            try self.write(".?");
        }
    }

    /// Emits an argument for a C++ `const T&` / `T&` parameter:
    /// - If `arg` is already a C++ reference variable (`*T` / `*const T`), pass it directly.
    /// - Otherwise take its address (`&arg`).
    /// Emits a pointer expression for a C++ reference parameter (`*T`/`*const T`).
    /// When a literal or comptime numeric temporary (e.g. `const int& x = 42` or
    /// `take_dbl_ref(3.5)`) is bound to a `const T&`, pins its concrete Zig type
    /// via `&@as(T, expr)` so Zig doesn't reject `*const comptime_int` / `*const comptime_float`.
    fn emitArgForRef(self: *CppTranslator, raw_arg: std.json.Value) !void {
        const arg = if (std.mem.eql(u8, ClangAst.getKind(raw_arg), "CXXDefaultArgExpr") and ClangAst.getInner(raw_arg).len > 0)
            ClangAst.getInner(raw_arg)[0]
        else
            raw_arg;
        // Concrete Derived -> Base reference argument (`const Base& b = d` -> `&d.base`):
        // handle BEFORE `unwrapCastsAndParens` strips the `DerivedToBase` cast!
        if (unwrapToDerivedToBase(arg)) |d2b| {
            const d2b_in = ClangAst.getInner(d2b);
            if (d2b_in.len > 0) {
                const src_qt = ClangAst.getQualType(d2b_in[0]);
                const dst_qt = ClangAst.getQualType(d2b);
                if (try self.findConcreteBaseFieldChain(src_qt, dst_qt)) |chain| {
                    try self.write("&");
                    try self.emitConcreteDerivedToBase(d2b_in[0], src_qt, dst_qt, chain);
                    return;
                }
            }
        }
        const unwrapped = unwrapCastsAndParens(arg);
        if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr")) {
            if (ClangAst.getRefDecl(unwrapped)) |rd| {
                if (self.ref_var_ids.contains(ClangAst.getId(rd))) {
                    try self.emitDeclRef(unwrapped, false);
                    return;
                }
            }
        }
        if (isComptimeIntExpr(unwrapped) or isComptimeFloatExpr(unwrapped)) {
            const arg_qt = ClangAst.getQualType(arg);
            const arg_dqt = ClangAst.getDesugaredQualType(arg);
            const raw_ty = try self.translateType(arg_qt, false);
            const concrete_ty = if (isNumericZigType(raw_ty)) raw_ty else try self.translateType(arg_dqt, false);
            if (isNumericZigType(concrete_ty)) {
                try self.print("&@as({s}, ", .{concrete_ty});
                try self.emitExpr(unwrapped);
                try self.write(")");
                return;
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

        if (std.mem.eql(u8, op, "->*") or std.mem.eql(u8, op, ".*")) {
            // Standalone pointer-to-member access outside a direct `CallExpr`:
            // emit a valid Zig block discarding `obj` and yielding `pm` rather
            // than emitting invalid Zig `->*` syntax.
            const lbl = try self.allocBlkLabel();
            try self.print("({s}: {{ _ = ", .{lbl});
            try self.emitExpr(inner[0]);
            try self.print("; break :{s} ", .{lbl});
            try self.emitExpr(inner[1]);
            try self.write("; })");
            return;
        }
        if ((std.mem.eql(u8, op, "==") or std.mem.eql(u8, op, "!=")) and
            (isStringLiteralExpr(inner[0]) or isStringLiteralExpr(inner[1])))
        {
            // In C++, built-in `BinaryOperator` `==`/`!=` with a string literal is
            // pointer identity comparison (`nullptr == ""` MUST be `false`, and
            // unindexed `?*const u8` must never hit `zest_str.asBytes` `@compileError`).
            // Only rewrite to `std.mem.eql` when an operand is actually a Zig
            // slice/string type; otherwise compare as nullable opaque pointers so
            // Zig never rejects `p == "foo"` as `cannot compare strings with ==`.
            const is_wide = isWideStringLiteral(unwrapCastsAndParens(inner[0])) or
                isWideStringLiteral(unwrapCastsAndParens(inner[1])) or
                self.isStlWStringExpr(inner[0]) or self.isStlWStringExpr(inner[1]);
            const is_slice_cmp = self.isStlStringExpr(inner[0]) or self.isStlStringExpr(inner[1]) or
                self.isStlWStringExpr(inner[0]) or self.isStlWStringExpr(inner[1]) or
                self.isSpanExpr(inner[0]) or self.isSpanExpr(inner[1]) or
                isStringViewType(ClangAst.getQualType(inner[0])) or isStringViewType(ClangAst.getQualType(inner[1])) or
                isStlWStringViewType(ClangAst.getQualType(inner[0])) or isStlWStringViewType(ClangAst.getQualType(inner[1]));
            if (is_slice_cmp) {
                self.uses_std = true;
                if (std.mem.eql(u8, op, "!=")) try self.write("!");
                if (is_wide) {
                    self.uses_wstring_helpers = true;
                    try self.print("{s}.mem.eql(i32, zest_wstr.asSlice(", .{self.std_alias});
                    try self.emitExpr(inner[0]);
                    try self.write("), zest_wstr.asSlice(");
                    try self.emitExpr(inner[1]);
                    try self.write("))");
                } else {
                    self.uses_string_helpers = true;
                    try self.print("{s}.mem.eql(u8, ", .{self.std_alias});
                    try self.emitStringArgAsBytes(inner[0]);
                    try self.write(", ");
                    try self.emitStringArgAsBytes(inner[1]);
                    try self.write(")");
                }
            } else {
                // Direct `nullptr == ""` / `NULL == ""` cannot pass `null` into
                // `@ptrCast(...)` in Zig (`@TypeOf(null)` is not a pointer type).
                try self.write("(");
                if (isNullLiteralExpr(inner[0])) {
                    try self.write("@as(?*const anyopaque, null)");
                } else {
                    try self.write("@as(?*const anyopaque, @ptrCast(");
                    try self.emitExpr(inner[0]);
                    try self.write("))");
                }
                try self.print(" {s} ", .{op});
                if (isNullLiteralExpr(inner[1])) {
                    try self.write("@as(?*const anyopaque, null)");
                } else {
                    try self.write("@as(?*const anyopaque, @ptrCast(");
                    try self.emitExpr(inner[1]);
                    try self.write("))");
                }
                try self.write(")");
            }
            return;
        }
        if (std.mem.eql(u8, op, ",")) {
            // Expression-level comma operator `(a, b)` -> labeled block expression.
            // If `b` is a compound assignment (Zig statement, not expression) or void,
            // execute it as a statement before `break :blk` so Zig never sees
            // `break :blk a += 1;`!
            const lbl = try self.allocBlkLabel();
            try self.print("({s}: {{ ", .{lbl});
            try self.emitExprStmt(inner[0], 0);
            const rhs_u = unwrapStmtExpr(inner[1]);
            const rhs_k = ClangAst.getKind(rhs_u);
            if (std.mem.eql(u8, rhs_k, "CompoundAssignOperator")) {
                const rhs_in = ClangAst.getInner(rhs_u);
                try self.emitExpr(rhs_u);
                try self.print("; break :{s} ", .{lbl});
                if (rhs_in.len >= 1) try self.emitExpr(rhs_in[0]) else try self.write("{}");
                try self.write("; })");
                return;
            }
            if (std.mem.eql(u8, res_dqt, "void")) {
                try self.emitExprStmt(inner[1], 0);
                try self.print("break :{s}; }})", .{lbl});
                return;
            }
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

        // Pointer arithmetic `p + n` / `p - n` on optional C-string pointers
        // (`?[*:0]const u8` / `?[*:0]const i32`): unwrap `.?` on LHS so Zig
        // produces a non-optional `[*:0]const u8` / `[*:0]const i32`.
        if (std.mem.eql(u8, kind, "BinaryOperator") and
            (std.mem.eql(u8, op, "+") or std.mem.eql(u8, op, "-")) and
            isPointerType(res_dqt) and
            self.exprProducesOptionalPtr(inner[0]))
        {
            try self.emitExpr(inner[0]);
            try self.print(".? {s} ", .{op});
            try self.emitIndexExpr(inner[1]);
            return;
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
            const op_u = unwrapCastsAndParens(operand);
            if (self.isNewSingleExpr(operand) or std.mem.eql(u8, ClangAst.getKind(op_u), "CXXThisExpr")) {
                try self.write(".*");
            } else if (self.isNewArrayExpr(operand)) {
                try self.write("[0]");
            } else if (self.isExprIndexedPtr(operand)) {
                if (self.isExprNullablePtr(operand)) {
                    try self.write(".?[0]");
                } else {
                    try self.write("[0]");
                }
            } else if (isPtrArithExpr(operand)) {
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
        if (std.mem.eql(u8, op, "-")) {
            // Zig rejects integer literal `-0` as ambiguous (`error: integer literal '-0' is ambiguous`).
            // Preserve `-0.0` for floats, but emit plain `0` for integer zero literals.
            const u_arg = unwrapCastsAndParens(inner[0]);
            if (std.mem.eql(u8, ClangAst.getKind(u_arg), "IntegerLiteral")) {
                const v = ClangAst.getStr(u_arg, "value") orelse "";
                if (std.mem.eql(u8, v, "0")) {
                    try self.write("0");
                    return;
                }
            }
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
        return self.translateTypeInternal(raw_qt, is_indexed_ptr, is_nullable_ptr, is_extern_c, false);
    }

    fn translateTypeInternal(
        self: *CppTranslator,
        raw_qt: []const u8,
        is_indexed_ptr: bool,
        is_nullable_ptr: bool,
        is_extern_c: bool,
        behind_ptr: bool,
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

        // Strip Clang's `(anonymous namespace)::` prefix since anonymous
        // namespaces emit directly into their enclosing Zig scope.
        if (std.mem.find(u8, s, "(anonymous namespace)::") != null) {
            s = try std.mem.replaceOwned(u8, self.arena, s, "(anonymous namespace)::", "");
        }

        // Lower C/C++ `va_list` / `__builtin_va_list` / `__va_list_tag *` directly
        // to Zig's standard `std.builtin.VaList` before generic pointer stripping.
        if (isVaListType(s)) {
            self.uses_std = true;
            return try self.arena.print("{s}.builtin.VaList", .{self.std_alias});
        }

        // Strip leading and trailing `const` for value types (re-applied for pointers/refs).
        var stripped = s;
        if (std.mem.startsWith(u8, stripped, "const ")) {
            stripped = std.mem.trimStart(u8, stripped["const ".len..], " ");
        }
        if (std.mem.endsWith(u8, stripped, " const")) {
            stripped = std.mem.trimEnd(u8, stripped[0 .. stripped.len - " const".len], " ");
        }

        // 1. Function pointer (`void (*)(const char *)`) or pointer-to-member-function
        // (`int (Class::*)(int) const`) — ONLY when the `(*)` / `(::*)` token sits
        // at top-level angle-bracket depth 0 AND is followed by `(`.
        if (findTopLevelMemberFnPtrMarker(s)) |_| {
            return try self.translateMemberFnPtrType(s);
        }
        if (findTopLevelFnPtrMarker(s)) |star_pos| {
            return try self.translateFnPtrTypeAt(s, star_pos, is_extern_c);
        }

        // 1a. Pointer to fixed array: e.g. `const int (*)[4]` or `int (*)[6][4]`
        // -> `?*const [4]i32`, `[*]const [4]i32` (when indexed), `?*[6][4]i32`.
        if (findTopLevelPtrToArrayMarker(s)) |ptr_arr_pos| {
            if (std.mem.endsWith(u8, s, "]")) {
                const elem_part = std.mem.trim(u8, s[0..ptr_arr_pos], " ");
                const dims_part = s[ptr_arr_pos + 3 ..];
                const is_c = std.mem.startsWith(u8, elem_part, "const ") or std.mem.endsWith(u8, elem_part, " const");
                var elem_raw = elem_part;
                if (std.mem.startsWith(u8, elem_raw, "const ")) elem_raw = std.mem.trimStart(u8, elem_raw["const ".len..], " ");
                if (std.mem.endsWith(u8, elem_raw, " const")) elem_raw = std.mem.trimEnd(u8, elem_raw[0 .. elem_raw.len - " const".len], " ");
                const elem_ty = try self.translateTypeEx(elem_raw, false, is_extern_c);
                const ptr_pfx: []const u8 = if (is_extern_c)
                    (if (is_c) "[*c]const " else "[*c]")
                else if (is_indexed_ptr)
                    (if (is_nullable_ptr)
                        (if (is_c) "?[*]const " else "?[*]")
                    else
                        (if (is_c) "[*]const " else "[*]"))
                else
                    (if (is_c) "?*const " else "?*");
                return try self.arena.print("{s}{s}{s}", .{ ptr_pfx, dims_part, elem_ty });
            }
        }

        // 1b. Reference to fixed array (including multi-dimensional `const int (&)[6][4]`
        // or Clang `int &[2]`) -> `*const [6][4]i32` / `*[2]i32`
        if (std.mem.find(u8, s, "(&)[")) |ref_arr_pos| {
            if (std.mem.endsWith(u8, s, "]")) {
                const elem_part = std.mem.trim(u8, s[0..ref_arr_pos], " ");
                const dims_part = s[ref_arr_pos + 3 ..];
                const is_c = std.mem.startsWith(u8, elem_part, "const ") or std.mem.endsWith(u8, elem_part, " const");
                var elem_raw = elem_part;
                if (std.mem.startsWith(u8, elem_raw, "const ")) elem_raw = std.mem.trimStart(u8, elem_raw["const ".len..], " ");
                if (std.mem.endsWith(u8, elem_raw, " const")) elem_raw = std.mem.trimEnd(u8, elem_raw[0 .. elem_raw.len - " const".len], " ");
                const elem_ty = try self.translateTypeEx(elem_raw, false, is_extern_c);
                return if (is_c)
                    try self.arena.print("*const {s}{s}", .{ dims_part, elem_ty })
                else
                    try self.arena.print("*{s}{s}", .{ dims_part, elem_ty });
            }
        }
        if (std.mem.find(u8, s, "&[")) |ref_arr_pos| {
            if (std.mem.endsWith(u8, s, "]")) {
                const elem_part = std.mem.trim(u8, s[0..ref_arr_pos], " ");
                const dims_part = s[ref_arr_pos + 1 ..];
                const is_c = std.mem.startsWith(u8, elem_part, "const ") or std.mem.endsWith(u8, elem_part, " const");
                var elem_raw = elem_part;
                if (std.mem.startsWith(u8, elem_raw, "const ")) elem_raw = std.mem.trimStart(u8, elem_raw["const ".len..], " ");
                if (std.mem.endsWith(u8, elem_raw, " const")) elem_raw = std.mem.trimEnd(u8, elem_raw[0 .. elem_raw.len - " const".len], " ");
                const elem_ty = try self.translateTypeEx(elem_raw, false, is_extern_c);
                return if (is_c)
                    try self.arena.print("*const {s}{s}", .{ dims_part, elem_ty })
                else
                    try self.arena.print("*{s}{s}", .{ dims_part, elem_ty });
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

        // 3. C++ Pointer: `T *`, `T *const`, `T * const`
        if (std.mem.endsWith(u8, s, "*")) {
            const base = std.mem.trimEnd(u8, s[0 .. s.len - 1], " ");
            return try self.translatePointerOrRef(base, false, is_indexed_ptr, is_nullable_ptr, is_extern_c);
        }
        if (std.mem.endsWith(u8, s, "*const")) {
            const base = std.mem.trimEnd(u8, s[0 .. s.len - "*const".len], " ");
            return try self.translatePointerOrRef(base, false, is_indexed_ptr, is_nullable_ptr, is_extern_c);
        }
        if (std.mem.endsWith(u8, s, "* const")) {
            const base = std.mem.trimEnd(u8, s[0 .. s.len - "* const".len], " ");
            return try self.translatePointerOrRef(base, false, is_indexed_ptr, is_nullable_ptr, is_extern_c);
        }

        // 4. Fixed array (1D and multi-dimensional): `int[6][4]` -> `[6][4]i32`.
        // Peel ALL contiguous trailing `[dim]` suffixes together so outer C++
        // dimensions remain outermost in Zig (`[outer][inner]Elem`) instead of
        // reversing to `[inner][outer]Elem`.
        if (std.mem.endsWith(u8, stripped, "]")) {
            if (findTrailingArrayDimsStart(stripped)) |dims_start| {
                const elem_s = std.mem.trim(u8, stripped[0..dims_start], " ");
                const dims_s = stripped[dims_start..];
                if (elem_s.len > 0) {
                    const elem_ty = try self.translateTypeEx(elem_s, false, is_extern_c);
                    var arr_buf: std.ArrayList(u8) = .empty;
                    var p: usize = 0;
                    while (p < dims_s.len) {
                        while (p < dims_s.len and dims_s[p] != '[') : (p += 1) {}
                        if (p >= dims_s.len) break;
                        const rb = std.mem.findScalarPos(u8, dims_s, p + 1, ']') orelse break;
                        const len_raw = stripCppIntSuffix(std.mem.trim(u8, dims_s[p + 1 .. rb], " "));
                        try arr_buf.append(self.arena, '[');
                        try arr_buf.appendSlice(self.arena, len_raw);
                        try arr_buf.append(self.arena, ']');
                        p = rb + 1;
                    }
                    try arr_buf.appendSlice(self.arena, elem_ty);
                    return try arr_buf.toOwnedSlice(self.arena);
                }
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
        if (isStlWStringViewType(stripped)) {
            return "[]const i32";
        }
        if (isStlStringType(stripped)) {
            self.uses_std = true;
            return try self.arena.print("{s}.ArrayListUnmanaged(u8)", .{self.std_alias});
        }
        if (isStlWStringType(stripped)) {
            self.uses_std = true;
            return try self.arena.print("{s}.ArrayListUnmanaged(i32)", .{self.std_alias});
        }
        if (extractTupleTemplateInner(stripped)) |tup_inner| {
            var buf: std.ArrayList(u8) = .empty;
            try buf.appendSlice(self.arena, "struct {");
            var it = splitTopLevelCommas(tup_inner);
            var count: usize = 0;
            while (it.next()) |raw_arg| {
                const trimmed = std.mem.trim(u8, raw_arg, " \t");
                if (trimmed.len == 0) continue;
                try buf.appendSlice(self.arena, if (count == 0) " " else ", ");
                const elem_ty = try self.translateTypeEx(trimmed, false, false);
                try buf.appendSlice(self.arena, elem_ty);
                count += 1;
            }
            if (count > 0) try buf.append(self.arena, ' ');
            try buf.append(self.arena, '}');
            return try buf.toOwnedSlice(self.arena);
        }
        if (extractPairTemplateInner(stripped)) |pair_inner| {
            var it = splitTopLevelCommas(pair_inner);
            const first_raw = std.mem.trim(u8, it.next() orelse "", " \t");
            const second_raw = std.mem.trim(u8, it.next() orelse "", " \t");
            if (first_raw.len > 0 and second_raw.len > 0) {
                self.uses_pair = true;
                const t1 = try self.translateTypeEx(first_raw, false, false);
                const t2 = try self.translateTypeEx(second_raw, false, false);
                return try self.arena.print("ZestPair({s}, {s})", .{ t1, t2 });
            }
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
            "std::deque<",
            "std::list<",
            "DataVector<",
            "fxcrt::DataVector<",
            "pdfium::DataVector<",
        }) orelse
            (if (!self.class_templates.contains("vector")) extractTemplateArg1(stripped, &.{"vector<"}) else null) orelse
            (if (!self.class_templates.contains("deque")) extractTemplateArg1(stripped, &.{"deque<"}) else null) orelse
            (if (!self.class_templates.contains("list")) extractTemplateArg1(stripped, &.{"list<"}) else null)) |first_arg|
        {
            self.uses_std = true;
            const elem_ty = try self.translateTypeEx(first_arg, false, false);
            return try self.arena.print("{s}.ArrayListUnmanaged({s})", .{ self.std_alias, elem_ty });
        }
        if (extractTemplateArg1(stripped, &.{
            "std::set<",
            "std::unordered_set<",
            "std::multiset<",
        }) orelse
            (if (!self.class_templates.contains("set")) extractTemplateArg1(stripped, &.{"set<"}) else null) orelse
            (if (!self.class_templates.contains("unordered_set")) extractTemplateArg1(stripped, &.{"unordered_set<"}) else null)) |set_elem|
        {
            self.uses_std = true;
            if (isStlStringType(set_elem)) {
                return try self.arena.print("{s}.StringHashMapUnmanaged(void)", .{self.std_alias});
            }
            const elem_ty = try self.translateTypeEx(set_elem, false, false);
            return try self.arena.print("{s}.AutoHashMapUnmanaged({s}, void)", .{ self.std_alias, elem_ty });
        }
        if (extractStlMapKeyValueTypes(stripped)) |kv| {
            self.uses_std = true;
            const val_ty = try self.translateTypeEx(kv.val, false, false);
            if (isStlStringType(kv.key)) {
                return try self.arena.print("{s}.StringHashMapUnmanaged({s})", .{ self.std_alias, val_ty });
            }
            const key_ty = try self.translateTypeEx(kv.key, false, false);
            return try self.arena.print("{s}.AutoHashMapUnmanaged({s}, {s})", .{ self.std_alias, key_ty, val_ty });
        }
        if ((std.mem.startsWith(u8, stripped, "std::optional<") or
            (!self.class_templates.contains("optional") and std.mem.startsWith(u8, stripped, "optional<"))) and
            std.mem.endsWith(u8, stripped, ">"))
        {
            const pfx_len = if (std.mem.startsWith(u8, stripped, "std::optional<")) "std::optional<".len else "optional<".len;
            const inner = stripped[pfx_len .. stripped.len - 1];
            var it = splitTopLevelCommas(inner);
            const first_arg = std.mem.trim(u8, it.next() orelse inner, " ");
            const elem_ty = try self.translateTypeEx(first_arg, false, false);
            return try self.arena.print("?{s}", .{elem_ty});
        }
        if (extractSmartPtrInner(stripped)) |ptr_inner| {
            var it = splitTopLevelCommas(ptr_inner);
            const first_arg = std.mem.trim(u8, it.next() orelse ptr_inner, " ");
            // Handle `std::unique_ptr<T[]>` / `std::unique_ptr<const T[]>` -> `?[*]T` / `?[*]const T`
            if (std.mem.endsWith(u8, first_arg, "[]")) {
                var arr_elem_raw = std.mem.trim(u8, first_arg[0 .. first_arg.len - 2], " ");
                const is_const_arr = std.mem.startsWith(u8, arr_elem_raw, "const ") or std.mem.endsWith(u8, arr_elem_raw, " const");
                if (std.mem.startsWith(u8, arr_elem_raw, "const ")) arr_elem_raw = std.mem.trimStart(u8, arr_elem_raw["const ".len..], " ");
                if (std.mem.endsWith(u8, arr_elem_raw, " const")) arr_elem_raw = std.mem.trimEnd(u8, arr_elem_raw[0 .. arr_elem_raw.len - " const".len], " ");
                const elem_ty = try self.translateTypeEx(arr_elem_raw, false, false);
                return if (is_const_arr)
                    try self.arena.print("?[*]const {s}", .{elem_ty})
                else
                    try self.arena.print("?[*]{s}", .{elem_ty});
            }
            // Only treat leading `const ` as top-level constness when `first_arg` is
            // NOT a pointer type (`const int *` is pointer-to-const -> `?*?*const i32`,
            // whereas `int *const` / `int * const` has trailing const -> `?*const ?*i32`,
            // and `const int` has top-level `const` -> `?*const i32`).
            const is_trailing_space_const = std.mem.endsWith(u8, first_arg, " const");
            const is_trailing_star_const = std.mem.endsWith(u8, first_arg, "*const");
            const is_trailing_const = is_trailing_space_const or is_trailing_star_const;
            const is_ptr_arg = std.mem.endsWith(u8, first_arg, "*") or std.mem.find(u8, first_arg, "* ") != null or is_trailing_star_const or is_trailing_space_const;
            const is_leading_top_const = std.mem.startsWith(u8, first_arg, "const ") and !is_ptr_arg;
            const is_c = is_trailing_const or is_leading_top_const;
            var elem_raw = first_arg;
            if (is_leading_top_const) {
                elem_raw = std.mem.trimStart(u8, elem_raw["const ".len..], " ");
            }
            if (is_trailing_space_const) {
                elem_raw = std.mem.trimEnd(u8, elem_raw[0 .. elem_raw.len - " const".len], " ");
            } else if (is_trailing_star_const) {
                elem_raw = std.mem.trimEnd(u8, elem_raw[0 .. elem_raw.len - "const".len], " ");
            }
            const elem_ty = try self.translateTypeInternal(elem_raw, false, false, false, true);
            return if (is_c)
                try self.arena.print("?*const {s}", .{elem_ty})
            else
                try self.arena.print("?*{s}", .{elem_ty});
        }

        // 5d. Strip C++ `struct `/`class `/`enum `/`typename ` elaborators early
        // so known ClassTemplateDecl and specialization lookups match uniformly.
        var clean = stripped;
        for ([_][]const u8{ "struct ", "union ", "class ", "enum ", "typename " }) |pfx| {
            if (std.mem.startsWith(u8, clean, pfx)) {
                clean = std.mem.trimStart(u8, clean[pfx.len..], " ");
            }
        }

        // 6. Known `ClassTemplateDecl` instantiation -> idiomatic Zig comptime generic call!
        // e.g. `CFX_STemplate<int32_t>` -> `CFX_STemplate(i32)`,
        //      `pod_deque<point_type>` -> `pod_deque(point_type, 6)`.
        if (std.mem.endsWith(u8, clean, ">")) {
            if (std.mem.findScalar(u8, clean, '<')) |lt_idx| {
                const raw_base = std.mem.trim(u8, clean[0..lt_idx], " ");
                const args_inner = clean[lt_idx + 1 .. clean.len - 1];
                const stripped_base = self.stripCurrentNamespace(raw_base);
                const tpl_info = self.class_templates.get(raw_base) orelse
                    self.class_templates.get(stripped_base);
                if (tpl_info) |info| {
                    // Auto-import external template if it lives in a skipped local header.
                    if (self.options.auto_imports and !self.user_type_names.contains(info.name)) {
                        if (try self.lookupExternalSymbol(raw_base)) |ext_sym| {
                            const use_ns_root = std.mem.find(u8, stripped_base, "::") != null;
                            try self.recordAutoImport(ext_sym, use_ns_root);
                        }
                    }
                    var call_buf: std.ArrayList(u8) = .empty;
                    const emit_tpl_path = if (std.mem.find(u8, stripped_base, "::") != null)
                        try std.mem.replaceOwned(u8, self.arena, stripped_base, "::", ".")
                    else
                        stripped_base;
                    if (std.mem.find(u8, stripped_base, "::") != null) {
                        try call_buf.appendSlice(self.arena, emit_tpl_path);
                    } else {
                        try call_buf.appendSlice(self.arena, try escapeZigIdent(self.arena, stripped_base));
                    }
                    try call_buf.append(self.arena, '(');

                    var arg_count: usize = 0;
                    var it = splitTopLevelCommas(args_inner);
                    while (it.next()) |raw_arg| {
                        const trimmed = std.mem.trim(u8, raw_arg, " \t");
                        if (trimmed.len == 0) continue;
                        if (arg_count > 0) try call_buf.appendSlice(self.arena, ", ");
                        const is_nontype = (arg_count < info.params.len and !info.params[arg_count].is_type) or
                            isNumericOrBoolLiteralText(trimmed);
                        if (is_nontype) {
                            try call_buf.appendSlice(self.arena, try self.formatNonTypeTemplateArgText(trimmed, if (arg_count < info.params.len) info.params[arg_count].value_zig_type else ""));
                        } else {
                            const zig_arg = try self.translateTypeEx(trimmed, false, false);
                            try call_buf.appendSlice(self.arena, zig_arg);
                        }
                        arg_count += 1;
                    }
                    // Append trailing C++ default template arguments (e.g. `S = 6` on `pod_deque`).
                    while (arg_count < info.params.len) : (arg_count += 1) {
                        const def_val = info.params[arg_count].default_arg orelse break;
                        if (arg_count > 0) try call_buf.appendSlice(self.arena, ", ");
                        if (!info.params[arg_count].is_type or isNumericOrBoolLiteralText(def_val)) {
                            try call_buf.appendSlice(self.arena, try self.formatNonTypeTemplateArgText(def_val, info.params[arg_count].value_zig_type));
                        } else {
                            const zig_def = try self.translateTypeEx(def_val, false, false);
                            try call_buf.appendSlice(self.arena, zig_def);
                        }
                    }
                    try call_buf.append(self.arena, ')');
                    // In standalone demand-driven mode (`auto_imports == false`),
                    // emit a clean generic stub `pub fn Name(...) type` when the
                    // template lives in a skipped header.
                    if (!self.options.auto_imports and !self.user_type_names.contains(info.name)) {
                        try self.demandExternalTemplate(emit_tpl_path, raw_base, arg_count);
                    }
                    return try call_buf.toOwnedSlice(self.arena);
                }
            }
        }

        // 6b. Registered concrete class template specialization fallback (`Box<int>` -> `Box_i32`)
        if (self.template_type_names.get(stripped)) |mangled| {
            return mangled;
        }
        if (self.template_type_names.get(clean)) |mangled| {
            return mangled;
        }

        // 7. Primitive, fixed-width & SIMD vector types (including GCC/Clang
        // `__attribute__((__vector_size__(...)))` after pointer/ref/array/fn-ptr stripping)
        if (try translateClangVectorAttrType(self.arena, stripped)) |vec_ty| {
            return vec_ty;
        }
        if (mapPrimitiveType(stripped)) |prim| return prim;
        if (mapPrimitiveType(clean)) |prim| return prim;

        // Strip current namespace prefix if matching (`geom::Vec2` inside `geom` -> `Vec2`),
        // EXCEPT when `Vec2` is declared BOTH inside the active namespace AND at file
        // scope (e.g. `using WideString = fxcrt::WideString;`), where bare `Vec2` would
        // trigger Zig `error: ambiguous reference`.
        const raw_clean_before_ns = clean;
        clean = self.stripCurrentNamespace(clean);

        // Disambiguate self-references (and nested types like `LZWDecompressor::CodeEntry`
        // or `ns::Node::Wrap::Node`) inside a struct when the outermost enclosing struct's
        // name is also declared at file scope (e.g. `fxcodec::BasicModule` + top-level
        // `using BasicModule = fxcodec::BasicModule;`), preventing Zig's
        // `error: ambiguous reference` while always resolving each prefix level to its
        // exact `@This()` alias (never conflating inner and outer same-named structs).
        if (self.ns_stack.items.len > 0 and
            self.record_stack.items.len > 0 and
            self.top_level_global_names.contains(self.record_stack.items[0]))
        {
            const max_d = @min(self.record_stack.items.len, self.record_self_aliases.items.len);
            var d: usize = max_d;
            while (d >= 1) : (d -= 1) {
                const prefix = if (d == 1)
                    self.record_stack.items[0]
                else
                    try std.mem.join(self.arena, "::", self.record_stack.items[0..d]);
                if (std.mem.eql(u8, clean, prefix)) {
                    return self.record_self_aliases.items[d - 1];
                }
                if (clean.len > prefix.len + 2 and
                    std.mem.startsWith(u8, clean, prefix) and
                    std.mem.startsWith(u8, clean[prefix.len..], "::"))
                {
                    const tail = try std.mem.replaceOwned(u8, self.arena, clean[prefix.len + 2 ..], "::", ".");
                    return try self.arena.print("{s}.{s}", .{ self.record_self_aliases.items[d - 1], tail });
                }
            }
        }

        // Sibling/nested-namespace disambiguation: if a bare name `X` is declared
        // in an enclosing namespace AND ALSO at file scope (e.g. `using Shared = outer_ns::Shared;`),
        // qualify using the EXACT owning namespace prefix (`outer_ns.Shared`, never
        // `outer_ns.inner_ns.Shared`) so Zig never hits `error: ambiguous reference`.
        if (!self.in_auto_extern_emit and
            self.ns_stack.items.len > 0 and
            std.mem.find(u8, clean, "::") == null and
            isSimpleIdent(clean) and
            self.top_level_global_names.contains(clean))
        {
            if (try self.findAmbiguousNsPrefix(clean)) |ns_dot| {
                return try self.arena.print("{s}.{s}", .{ ns_dot, try escapeZigIdent(self.arena, clean) });
            }
        }

        // Auto-import unresolved types declared in skipped local project headers.
        if (self.options.auto_imports and
            !is_extern_c and
            !self.active_template_params.contains(clean) and
            !self.user_type_names.contains(clean) and
            !hasInvalidZigTypePathChars(clean))
        {
            if (try self.lookupExternalSymbol(raw_clean_before_ns)) |ext_sym| {
                if (!ext_sym.is_system_header) {
                    const use_ns_root = std.mem.find(u8, clean, "::") != null;
                    try self.recordAutoImport(ext_sym, use_ns_root);
                }
            } else if (!std.mem.eql(u8, clean, raw_clean_before_ns)) {
                if (try self.lookupExternalSymbol(clean)) |ext_sym| {
                    if (!ext_sym.is_system_header) {
                        const use_ns_root = std.mem.find(u8, clean, "::") != null;
                        try self.recordAutoImport(ext_sym, use_ns_root);
                    }
                }
            }
        }

        // Anonymous functor/struct global types (`(unnamed at file.cc:12:18)`)
        // paired in Pass 1 with their `VarDecl` resolve to their clean synthetic
        // Zig struct name (e.g. `HbMaxFunctor`) instead of broken `unnamed_at_...`.
        if (self.anon_record_type_names.get(clean)) |synth| return synth;
        if (self.anon_record_type_names.get(stripped)) |synth| return synth;

        // Anonymous C/C++ enum types (`(unnamed enum at ...)`, `ns::(unnamed enum at ...)`,
        // e.g. from `auto x = MODE_A;`) resolve to their inferred underlying Zig int type
        // rather than falling through to `sanitizeCppTypeToIdent`.
        if (isAnonymousEnumQualType(stripped)) {
            if (self.enum_underlying_types.get(stripped)) |eu| return eu;
            return "i32";
        }

        // Guaranteed-valid fallback sanitization: NEVER emit raw C++ template
        // syntax (`<`, `>`, `,`, spaces, `*`, `&`, `(`, `)`) into Zig code!
        if (hasInvalidZigTypePathChars(clean)) {
            const sanitized = try sanitizeCppTypeToIdent(self.arena, clean);
            if (!self.options.auto_imports) {
                try self.demandExternalType(sanitized, raw_clean_before_ns, behind_ptr);
            }
            return sanitized;
        }

        // Replace `::` with `.` for cross-namespace references
        if (std.mem.find(u8, clean, "::") != null) {
            const dotted = try std.mem.replaceOwned(u8, self.arena, clean, "::", ".");
            if (!self.options.auto_imports) {
                try self.demandExternalType(dotted, raw_clean_before_ns, behind_ptr);
            }
            return dotted;
        }

        // Demand-emit unresolved external bare types (`uchar`, `IplImage`, `CPDF_Object`,
        // `ELIST`, `TFile`, `FILE`, etc.) when running in standalone mode (`!auto_imports`).
        if (!self.options.auto_imports and
            !self.active_template_params.contains(clean) and
            !self.user_type_names.contains(clean) and
            !self.isDeclaredInEnclosingContainer(clean) and
            isSimpleIdent(clean))
        {
            if (is_extern_c and behind_ptr and !self.ext_sym_by_name.contains(clean)) {
                try self.registerOpaqueCType(clean);
            } else {
                try self.demandExternalType(clean, raw_clean_before_ns, behind_ptr);
            }
        } else if (is_extern_c and !self.user_type_names.contains(clean) and
            std.mem.find(u8, clean, "::") == null and isSimpleIdent(clean))
        {
            try self.registerOpaqueCType(clean);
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
            if (std.mem.eql(u8, base, "wchar_t") and is_const) {
                return "?[*:0]const i32";
            }
            if (std.mem.eql(u8, base, "void")) {
                return if (is_const) "?*const anyopaque" else "?*anyopaque";
            }
        }

        const inner_ty = try self.translateTypeInternal(base, false, false, is_extern_c, !is_indexed);
        if (is_ref) {
            return if (is_const)
                try self.arena.print("*const {s}", .{inner_ty})
            else
                try self.arena.print("*{s}", .{inner_ty});
        }
        // In `extern "c"` prototypes (like BLAS `dnrm2_(int *, double *, int *)`),
        // `[*c]T` accepts single pointers (`&n`), multi-pointers (`w`), slice `.ptr`,
        // and `null` seamlessly — except opaque types which must remain `?*T`.
        if (is_extern_c and !self.isOpaqueExternalType(inner_ty)) {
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

    /// Lowers a C++ pointer-to-member-function type (e.g.
    /// `int (tesseract::Dict::*)(void *, const UNICHARSET &, int, bool) const noexcept`)
    /// into a Zig function pointer whose first parameter is `*Class` / `*const Class`.
    fn translateMemberFnPtrType(self: *CppTranslator, s: []const u8) anyerror![]const u8 {
        const marker = findTopLevelMemberFnPtrMarker(s) orelse return "?*const anyopaque";
        const ret_s = std.mem.trim(u8, s[0..marker.open_paren], " \t");
        const class_s = std.mem.trim(u8, s[marker.open_paren + 1 .. marker.colons_star], " \t");
        const after_close = stripNoexcept(std.mem.trim(u8, s[marker.close_paren + 1 ..], " \t"));
        const is_const_method = std.mem.endsWith(u8, after_close, "const");
        const params_outer = if (is_const_method)
            std.mem.trimEnd(u8, after_close[0 .. after_close.len - "const".len], " \t")
        else
            after_close;

        const ret_ty = try self.translateTypeEx(ret_s, false, false);
        const class_ty = try self.translateTypeInternal(class_s, false, false, false, true);

        var buf: std.ArrayList(u8) = .empty;
        try buf.appendSlice(self.arena, "?*const fn (");
        try buf.appendSlice(self.arena, if (is_const_method) "*const " else "*");
        try buf.appendSlice(self.arena, class_ty);
        if (std.mem.startsWith(u8, params_outer, "(")) {
            if (std.mem.findScalarLast(u8, params_outer, ')')) |rp| {
                const params_s = std.mem.trim(u8, params_outer[1..rp], " \t");
                if (params_s.len > 0 and !std.mem.eql(u8, params_s, "void")) {
                    var it = splitTopLevelCommas(params_s);
                    while (it.next()) |p| {
                        try buf.appendSlice(self.arena, ", ");
                        const pty = try self.translateTypeEx(p, false, false);
                        try buf.appendSlice(self.arena, pty);
                    }
                }
            }
        }
        try buf.appendSlice(self.arena, ") ");
        try buf.appendSlice(self.arena, ret_ty);
        return try buf.toOwnedSlice(self.arena);
    }

    fn translateFnPtrTypeAt(self: *CppTranslator, s: []const u8, star_pos: usize, is_extern_c: bool) anyerror![]const u8 {
        const ret_s = std.mem.trim(u8, s[0..star_pos], " ");
        const rest = stripNoexcept(std.mem.trim(u8, s[star_pos + 3 ..], " "));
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
        // Never emit broken `extern "c" var foo: unnamed_at_...;` for external
        // anonymous functor/struct globals from skipped headers.
        if (isAnonymousRecordQualType(qt)) return;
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
        const qt = ClangAst.getQualType(unwrapped);
        const dqt = ClangAst.getDesugaredQualType(unwrapped);
        if (isStlVectorType(qt) or isStlVectorType(dqt) or isAnyStlStringType(qt) or isAnyStlStringType(dqt)) return true;
        if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr")) {
            if (ClangAst.getRefDecl(unwrapped)) |rd| {
                return self.stl_vector_ids.contains(ClangAst.getId(rd));
            }
        }
        return false;
    }

    /// Returns true if `expr` has `std::map<K, V>` or `std::unordered_map<K, V>` type.
    fn isStlMapExpr(self: *const CppTranslator, expr: std.json.Value) bool {
        const unwrapped = unwrapCastsAndParens(expr);
        const qt = ClangAst.getQualType(unwrapped);
        const dqt = ClangAst.getDesugaredQualType(unwrapped);
        if (isStlMapType(qt) or isStlMapType(dqt)) return true;
        if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr")) {
            if (ClangAst.getRefDecl(unwrapped)) |rd| {
                return self.stl_map_ids.contains(ClangAst.getId(rd));
            }
        }
        return false;
    }

    /// Returns true if `expr` is a `std::map` / `std::unordered_map` keyed by
    /// `std::string` (lifted to `std.StringHashMapUnmanaged(V)`).
    fn isStlStringMapExpr(self: *const CppTranslator, expr: std.json.Value) bool {
        const unwrapped = unwrapCastsAndParens(expr);
        const qt = ClangAst.getQualType(unwrapped);
        const dqt = ClangAst.getDesugaredQualType(unwrapped);
        if (isStlStringKeyMapType(qt) or isStlStringKeyMapType(dqt)) return true;
        if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr")) {
            if (ClangAst.getRefDecl(unwrapped)) |rd| {
                return self.stl_string_map_ids.contains(ClangAst.getId(rd));
            }
        }
        return false;
    }

    /// Emits the value/dereferenced receiver for a lifted `std::map`/`std::unordered_map`,
    /// preserving Zig auto-deref on reference variables and unwrapping optional
    /// map pointers (`mp->size()` -> `mp.?.count()`).
    fn emitMapBaseExpr(self: *CppTranslator, expr: std.json.Value, is_arrow: bool) anyerror!void {
        const base = unwrapCastsAndParens(expr);
        if (is_arrow) {
            try self.emitExpr(expr);
            if (self.exprProducesOptionalPtr(expr)) {
                try self.write(".?");
            }
            return;
        }
        if (std.mem.eql(u8, ClangAst.getKind(base), "DeclRefExpr") and
            ClangAst.getRefDecl(base) != null and
            self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(base).?)))
        {
            try self.emitDeclRef(base, false);
        } else {
            try self.emitExpr(expr);
        }
    }

    /// Emits a pointer (`*Map` / `*const Map`) to a lifted `std::map`/`std::unordered_map`
    /// for `zest_map.*` helper calls, avoiding redundant `&` on references and
    /// unwrapping optional pointers (`mp->clear()` -> `zest_map.clear(mp.?)`).
    fn emitMapPtrExpr(self: *CppTranslator, expr: std.json.Value, is_arrow: bool) anyerror!void {
        const base = unwrapCastsAndParens(expr);
        if (is_arrow) {
            try self.emitExpr(expr);
            if (self.exprProducesOptionalPtr(expr)) {
                try self.write(".?");
            }
            return;
        }
        if (std.mem.eql(u8, ClangAst.getKind(base), "DeclRefExpr") and
            ClangAst.getRefDecl(base) != null and
            self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(base).?)))
        {
            try self.emitDeclRef(base, false);
            return;
        }
        try self.write("&");
        try self.emitExpr(expr);
    }

    /// Emits a key argument for a lifted `std::map`/`std::unordered_map`.
    ///
    /// Why temporary `std::string` unwrapping matters for `StringHashMapUnmanaged`:
    /// In `sm["alpha"] = 7`, Clang synthesizes a temporary `CXXConstructExpr`
    /// constructing `std::string("alpha")`. Emitting `zest_str.fromCStr("alpha").items`
    /// would heap-allocate a temporary buffer that is never freed (memory leak!).
    /// Unwrapping the temporary `CXXConstructExpr` to a zero-allocation `[]const u8`
    /// slice avoids both heap traffic and leaks.
    fn emitMapKeyArg(self: *CppTranslator, key_expr: std.json.Value, is_str_map: bool) anyerror!void {
        if (!is_str_map) {
            try self.emitExpr(key_expr);
            return;
        }
        // Peel temporary/conversion wrappers (`MaterializeTemporaryExpr`,
        // `CXXBindTemporaryExpr`, `ExprWithCleanups`, `ImplicitCastExpr`, `ParenExpr`)
        // to detect temporary `std::string("lit")` construction and lower it to
        // zero-allocation `zest_str.asBytes("lit")` instead of leaking a temp buffer.
        var cur = key_expr;
        var depth: usize = 0;
        while (depth < 8) : (depth += 1) {
            const k = ClangAst.getKind(cur);
            const in = ClangAst.getInner(cur);
            if (in.len == 0) break;
            if (std.mem.eql(u8, k, "MaterializeTemporaryExpr") or
                std.mem.eql(u8, k, "CXXBindTemporaryExpr") or
                std.mem.eql(u8, k, "ExprWithCleanups") or
                std.mem.eql(u8, k, "ImplicitCastExpr") or
                std.mem.eql(u8, k, "ParenExpr"))
            {
                cur = in[0];
                continue;
            }
            break;
        }
        const uk = ClangAst.getKind(cur);
        if (std.mem.eql(u8, uk, "CXXConstructExpr") or std.mem.eql(u8, uk, "CXXTemporaryObjectExpr")) {
            const c_in = ClangAst.getInner(cur);
            var explicit_len: usize = c_in.len;
            while (explicit_len > 0 and std.mem.eql(u8, ClangAst.getKind(c_in[explicit_len - 1]), "CXXDefaultArgExpr")) {
                explicit_len -= 1;
            }
            if (explicit_len == 1) {
                const a0 = unwrapCastsAndParens(c_in[0]);
                if (isStringLiteralExpr(a0)) {
                    self.uses_string_helpers = true;
                    try self.write("zest_str.asBytes(");
                    try self.emitExpr(a0);
                    try self.write(")");
                    return;
                }
                if (self.isStlStringExpr(c_in[0])) {
                    try self.write("(");
                    try self.emitExpr(c_in[0]);
                    try self.write(").items");
                    return;
                }
                try self.emitStringArgAsBytes(c_in[0]);
                return;
            }
        }
        if (self.isStlStringExpr(key_expr)) {
            try self.write("(");
            try self.emitExpr(key_expr);
            try self.write(").items");
            return;
        }
        try self.emitStringArgAsBytes(key_expr);
    }

    /// Emits a `[]const u8` (or `[]const i32` when `is_wide`) slice operand for
    /// `std::string_view` / `std::wstring_view` equality comparisons (`==` / `!=`),
    /// normalizing `std::string`/`std::wstring` via `.items` and C-string pointers/literals
    /// via `zest_str.asBytes` / `zest_wstr.asSlice`.
    fn emitStringViewOperand(self: *CppTranslator, expr: std.json.Value, is_wide: bool) anyerror!void {
        const u = unwrapCastsAndParens(expr);
        const qt = ClangAst.getQualType(u);
        const dqt = ClangAst.getDesugaredQualType(u);
        if (is_wide) {
            if (isStlWStringViewType(qt) or isStlWStringViewType(dqt)) {
                try self.emitExpr(expr);
                return;
            }
            if (self.isStlWStringExpr(expr)) {
                try self.write("(");
                try self.emitExpr(expr);
                try self.write(").items");
                return;
            }
            self.uses_wstring_helpers = true;
            try self.write("zest_wstr.asSlice(");
            try self.emitExpr(expr);
            try self.write(")");
            return;
        }
        if (isStringViewType(qt) or isStringViewType(dqt) or self.isSpanExpr(expr)) {
            try self.emitExpr(expr);
            return;
        }
        if (self.isStlStringExpr(expr)) {
            try self.write("(");
            try self.emitExpr(expr);
            try self.write(").items");
            return;
        }
        self.uses_string_helpers = true;
        try self.write("zest_str.asBytes(");
        try self.emitExpr(expr);
        try self.write(")");
    }

    /// Returns true ONLY when the emitted Zig expression for `expr` has an
    /// optional pointer type (`?[*:0]const u8`, `?[*:0]const i32`, `?[*]T`, `?*T`)
    /// requiring `.?` before subscripting, pointer arithmetic, or `@ptrCast` —
    /// excluding non-optional pointer expressions (`this`, `c_str()`, `data()`,
    /// pointer arithmetic `p + 1`, string literals, `&x`, non-nullable indexed `[*]T`,
    /// lifted `std::begin`/`std::end`/`std::data`, and promoted `new`/`new[]` vars).
    fn exprProducesOptionalPtr(self: *const CppTranslator, expr: std.json.Value) bool {
        const u = unwrapArrayToPointerDecay(expr);
        const k = ClangAst.getKind(u);
        if (std.mem.eql(u8, k, "CXXThisExpr")) return false;
        if (std.mem.eql(u8, k, "CXXNewExpr")) return false;
        if (std.mem.eql(u8, k, "StringLiteral")) return false;
        if (std.mem.eql(u8, k, "BinaryOperator")) return false;
        if (isAddressOfExpr(expr)) return false;
        if (std.mem.eql(u8, k, "ImplicitCastExpr") or
            std.mem.eql(u8, k, "CXXStaticCastExpr") or
            std.mem.eql(u8, k, "CStyleCastExpr"))
        {
            const ck = ClangAst.getStr(u, "castKind") orelse "";
            if (std.mem.eql(u8, ck, "DerivedToBase") or std.mem.eql(u8, ck, "UncheckedDerivedToBase")) {
                const c_in = ClangAst.getInner(u);
                if (c_in.len > 0) return self.exprProducesOptionalPtr(c_in[0]);
            }
        }
        if (std.mem.eql(u8, k, "CXXMemberCallExpr")) {
            const inner = ClangAst.getInner(u);
            if (inner.len >= 1 and std.mem.eql(u8, ClangAst.getKind(inner[0]), "MemberExpr")) {
                const mname = ClangAst.getStr(inner[0], "name") orelse "";
                const m_in = ClangAst.getInner(inner[0]);
                if (m_in.len > 0 and (self.isStlVectorExpr(m_in[0]) or self.isStlLiftedExpr(m_in[0]))) {
                    if (std.mem.eql(u8, mname, "c_str") or std.mem.eql(u8, mname, "data")) {
                        return false;
                    }
                }
            }
        }
        if (std.mem.eql(u8, k, "CallExpr")) {
            const inner = ClangAst.getInner(u);
            if (inner.len >= 1) {
                const cid = findCalleeRefId(inner[0]);
                if (cid == null or !self.user_decl_ids.contains(cid.?)) {
                    if (findCalleeName(inner[0])) |cname| {
                        if (std.mem.eql(u8, cname, "begin") or
                            std.mem.eql(u8, cname, "end") or
                            std.mem.eql(u8, cname, "data"))
                        {
                            return false;
                        }
                    }
                }
            }
        }
        if (std.mem.eql(u8, k, "DeclRefExpr")) {
            if (ClangAst.getRefDecl(u)) |rd| {
                const rid = ClangAst.getId(rd);
                if (self.new_array_var_ids.contains(rid) or self.new_single_var_ids.contains(rid)) {
                    return false;
                }
            }
        }
        const u_qt = ClangAst.getQualType(u);
        const u_dqt = ClangAst.getDesugaredQualType(u);
        if (isConstCharPtrType(u_dqt) or isConstCharPtrType(u_qt) or
            isConstWCharPtrType(u_dqt) or isConstWCharPtrType(u_qt))
        {
            return true;
        }
        if (self.isExprIndexedPtr(expr)) {
            return self.isExprNullablePtr(expr);
        }
        return isPointerType(u_qt) or isPointerType(u_dqt);
    }

    fn isStlStringExpr(self: *const CppTranslator, expr: std.json.Value) bool {
        const unwrapped = unwrapCastsAndParens(expr);
        const qt = ClangAst.getQualType(unwrapped);
        const dqt = ClangAst.getDesugaredQualType(unwrapped);
        if (isStlStringType(qt) or isStlStringType(dqt)) return true;
        if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr")) {
            if (ClangAst.getRefDecl(unwrapped)) |rd| {
                return self.stl_string_ids.contains(ClangAst.getId(rd));
            }
        }
        return false;
    }

    /// Returns true when `expr` evaluates to `std::wstring` (`std::basic_string<wchar_t, ...>`).
    fn isStlWStringExpr(self: *const CppTranslator, expr: std.json.Value) bool {
        const unwrapped = unwrapCastsAndParens(expr);
        const qt = ClangAst.getQualType(unwrapped);
        const dqt = ClangAst.getDesugaredQualType(unwrapped);
        if (isStlWStringType(qt) or isStlWStringType(dqt)) return true;
        if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr")) {
            if (ClangAst.getRefDecl(unwrapped)) |rd| {
                return self.stl_wstring_ids.contains(ClangAst.getId(rd));
            }
        }
        return false;
    }

    /// Extracts the Zig element type for `std::vector<T>` / `DataVector<T>`.
    fn extractVectorElemZigType(self: *CppTranslator, raw_qt: []const u8) ![]const u8 {
        var s = std.mem.trim(u8, raw_qt, " \t");
        if (std.mem.find(u8, s, "std::__1::") != null) {
            s = try std.mem.replaceOwned(u8, self.arena, s, "std::__1::", "std::");
        }
        const clean = stripTypeQualifiers(s);
        if (extractTemplateArg1(clean, &.{
            "std::vector<",
            "DataVector<",
            "fxcrt::DataVector<",
            "pdfium::DataVector<",
        })) |first_arg| {
            return try self.translateTypeEx(first_arg, false, false);
        }
        return "u8";
    }

    /// Emits a pointer to an lvalue expression (`v` when `v` is already a C++
    /// reference stored as `*T`/`*const T`, otherwise `&v`).
    fn emitRefPtr(self: *CppTranslator, expr: std.json.Value) anyerror!void {
        if (unwrapToDerivedToBase(expr)) |d2b| {
            const d2b_in = ClangAst.getInner(d2b);
            if (d2b_in.len > 0) {
                const src_qt = ClangAst.getQualType(d2b_in[0]);
                const dst_qt = ClangAst.getQualType(d2b);
                if (try self.findConcreteBaseFieldChain(src_qt, dst_qt)) |chain| {
                    try self.write("&");
                    try self.emitConcreteDerivedToBase(d2b_in[0], src_qt, dst_qt, chain);
                    return;
                }
            }
        }
        const u = unwrapCastsAndParens(expr);
        if (std.mem.eql(u8, ClangAst.getKind(u), "DeclRefExpr")) {
            if (ClangAst.getRefDecl(u)) |rd| {
                if (self.ref_var_ids.contains(ClangAst.getId(rd))) {
                    try self.emitDeclRef(u, false);
                    return;
                }
            }
        }
        try self.write("&");
        try self.emitExpr(u);
    }

    /// Emits a move-transfer expression `(blk: { const _src = &src; const _tmp = _src.*; _src.* = .empty; break :blk _tmp; })`
    /// for `std::move(src)` on owning `std::vector` / `std::string` lvalues so the
    /// moved-from variable's `defer .deinit(...)` is a safe no-op.
    fn emitMoveResetExpr(self: *CppTranslator, moved_src: std.json.Value) anyerror!void {
        if (!isLvalueExpr(moved_src)) {
            try self.emitExpr(moved_src);
            return;
        }
        const lbl = try self.allocBlkLabel();
        try self.print("({s}: {{ const _src = ", .{lbl});
        try self.emitRefPtr(moved_src);
        try self.print("; const _tmp = _src.*; _src.* = .empty; break :{s} _tmp; }})", .{lbl});
    }

    /// Emits a `[]const u8` byte-slice view for any C++ string-like argument
    /// (`std::string_view`, `pdfium::span`, string literal, fixed `char[N]`, or `const char*`).
    /// String literals route through `zest_str.asBytes(...)` (`std.mem.sliceTo(..., 0)`)
    /// so embedded `\0` bytes obey C++ `const char*` `strlen` semantics on `=` and `==`.
    /// Emits a value argument for `std::map::insert` / `emplace`, preventing
    /// shallow-copy double-frees when inserting owned container lvalues
    /// (`std::vector`, `std::string`, `std::wstring`, nested `std::map`):
    /// - `std::move(src)` transfers ownership and resets `src = .empty`.
    /// - Lvalue owned containers deep-clone via `zest_map.cloneValue(&src)`.
    /// - Non-owned values and prvalues emit directly.
    fn emitMapValArg(self: *CppTranslator, val_expr: std.json.Value) anyerror!void {
        if (extractStdMoveArg(val_expr)) |moved_src| {
            if (self.isStlMapExpr(moved_src) or self.isStlVectorExpr(moved_src) or
                self.isStlStringExpr(moved_src) or self.isStlWStringExpr(moved_src))
            {
                try self.emitMoveResetExpr(moved_src);
                return;
            }
        }
        if (isLvalueExpr(val_expr) and
            (self.isStlMapExpr(val_expr) or self.isStlVectorExpr(val_expr) or
            self.isStlStringExpr(val_expr) or self.isStlWStringExpr(val_expr)))
        {
            self.uses_map_helpers = true;
            try self.write("zest_map.cloneValue(");
            try self.emitRefPtr(val_expr);
            try self.write(")");
            return;
        }
        try self.emitExpr(val_expr);
    }

    fn emitStringArgAsBytes(self: *CppTranslator, expr: std.json.Value) anyerror!void {
        const u = unwrapCastsAndParens(expr);
        const qt = ClangAst.getQualType(u);
        const dqt = ClangAst.getDesugaredQualType(u);
        if (self.isSpanExpr(expr) or isStringViewType(qt) or isStringViewType(dqt)) {
            try self.emitExpr(expr);
            return;
        }
        self.uses_string_helpers = true;
        if (isFixedArrayDecayExpr(expr)) {
            const arr = unwrapArrayToPointerDecay(expr);
            try self.write("zest_str.asBytes(&");
            try self.emitExpr(arr);
            try self.write(")");
            return;
        }
        try self.write("zest_str.asBytes(");
        try self.emitExpr(expr);
        try self.write(")");
    }

    /// Emits a Zig many-item pointer (`[*]T` / `[*]const T`) for `std::begin(x)`
    /// (`is_end = false`) or `std::end(x)` (`is_end = true`), binding non-trivial
    /// expressions once in a labeled block so `std::end(getContainer())` never
    /// double-evaluates side effects.
    fn emitContainerBeginEndPtr(self: *CppTranslator, target: std.json.Value, is_end: bool) anyerror!void {
        const u = unwrapCastsAndParens(target);
        if (self.isStlVectorExpr(u)) {
            if (is_end and !isTrivialExpr(u)) {
                const lbl = try self.allocBlkLabel();
                try self.print("({s}: {{ const _c = ", .{lbl});
                try self.emitExpr(u);
                try self.print("; break :{s} _c.items.ptr + _c.items.len; }})", .{lbl});
            } else {
                try self.write("(");
                try self.emitExpr(u);
                if (is_end) {
                    try self.write(").items.ptr + (");
                    try self.emitExpr(u);
                    try self.write(").items.len");
                } else {
                    try self.write(").items.ptr");
                }
            }
            return;
        }
        if (self.isSpanExpr(u)) {
            if (is_end and !isTrivialExpr(u)) {
                const lbl = try self.allocBlkLabel();
                try self.print("({s}: {{ const _c = ", .{lbl});
                try self.emitExpr(u);
                try self.print("; break :{s} _c.ptr + _c.len; }})", .{lbl});
            } else {
                try self.write("(");
                try self.emitExpr(u);
                if (is_end) {
                    try self.write(").ptr + (");
                    try self.emitExpr(u);
                    try self.write(").len");
                } else {
                    try self.write(").ptr");
                }
            }
            return;
        }
        const is_ref_arr = (std.mem.eql(u8, ClangAst.getKind(u), "DeclRefExpr") and
            ClangAst.getRefDecl(u) != null and
            self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(u).?))) or
            isCallReturningRef(u);
        if (is_end and !isTrivialExpr(u)) {
            const lbl = try self.allocBlkLabel();
            try self.print("({s}: {{ const _c = ", .{lbl});
            if (is_ref_arr) {
                if (std.mem.eql(u8, ClangAst.getKind(u), "DeclRefExpr")) {
                    try self.emitDeclRef(u, false);
                } else {
                    try self.emitExpr(u);
                }
            } else {
                try self.write("&");
                try self.emitExpr(u);
            }
            try self.print("; break :{s} _c[0..].ptr + _c.len; }})", .{lbl});
            return;
        }
        if (is_ref_arr) {
            try self.write("(");
            if (std.mem.eql(u8, ClangAst.getKind(u), "DeclRefExpr")) {
                try self.emitDeclRef(u, false);
            } else {
                try self.emitExpr(u);
            }
            if (is_end) {
                try self.write(")[0..].ptr + (");
                if (std.mem.eql(u8, ClangAst.getKind(u), "DeclRefExpr")) {
                    try self.emitDeclRef(u, false);
                } else {
                    try self.emitExpr(u);
                }
                try self.write(").len");
            } else {
                try self.write(")[0..].ptr");
            }
        } else {
            try self.write("(&");
            try self.emitExpr(u);
            if (is_end) {
                try self.write(")[0..].ptr + (");
                try self.emitExpr(u);
                try self.write(").len");
            } else {
                try self.write(")[0..].ptr");
            }
        }
    }

    /// Emits a mutable many-item pointer (`[*]T`) for iterator destination arguments
    /// (e.g. `std::copy(..., dst)`), ensuring fixed C arrays take `&arr` rather than
    /// copying the array by value.
    fn emitMutableDstPtr(self: *CppTranslator, expr: std.json.Value) anyerror!void {
        if (extractBeginEndTarget(expr)) |be| {
            try self.emitContainerBeginEndPtr(be.target, be.is_end);
            return;
        }
        if (isFixedArrayDecayExpr(expr)) {
            const arr = unwrapArrayToPointerDecay(expr);
            try self.write("(&");
            try self.emitExpr(arr);
            try self.write(")[0..].ptr");
            return;
        }
        if (self.isNewArrayExpr(expr) or self.isSpanExpr(expr)) {
            try self.write("(");
            try self.emitExpr(expr);
            try self.write(").ptr");
            return;
        }
        try self.emitSliceTarget(expr);
    }

    /// Emits a Zig slice (or pointer-to-array coercing to a slice) for a C++
    /// iterator/pointer half-open range `(first, last)`:
    /// - `(std::begin(x), std::end(x))` / `(x.begin(), x.end())` -> `&x` / `x.items` / `x`
    /// - `(ptr, ptr + n)` -> `(&arr)[0..n]` (when `mutable_range`) or `(ptr)[0..n]`
    /// - general `(first, last)` -> null-safe pointer-difference slice (empty when `_first == _last`).
    fn emitPointerRangeSlice(
        self: *CppTranslator,
        first: std.json.Value,
        last: std.json.Value,
        mutable_range: bool,
    ) anyerror!void {
        if (extractBeginEndTarget(first)) |be_first| {
            if (!be_first.is_end) {
                if (extractBeginEndTarget(last)) |be_last| {
                    if (be_last.is_end and sameSimpleTarget(be_first.target, be_last.target)) {
                        const t = unwrapCastsAndParens(be_first.target);
                        if (self.isStlVectorExpr(t)) {
                            try self.write("(");
                            try self.emitExpr(t);
                            try self.write(").items");
                        } else if (self.isSpanExpr(t)) {
                            try self.emitExpr(t);
                        } else {
                            const is_ref_arr = (std.mem.eql(u8, ClangAst.getKind(t), "DeclRefExpr") and
                                ClangAst.getRefDecl(t) != null and
                                self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(t).?))) or
                                isCallReturningRef(t);
                            if (is_ref_arr) {
                                if (std.mem.eql(u8, ClangAst.getKind(t), "DeclRefExpr")) {
                                    try self.emitDeclRef(t, false);
                                } else {
                                    try self.emitExpr(t);
                                }
                            } else {
                                try self.write("&");
                                try self.emitExpr(t);
                            }
                        }
                        return;
                    }
                }
            }
        }
        // `(base + start, base + end)` pattern (e.g. `std::copy(ov + 2, ov + 5, ov)`)
        const first_u = unwrapCastsAndParens(first);
        const last_u = unwrapCastsAndParens(last);
        if (std.mem.eql(u8, ClangAst.getKind(first_u), "BinaryOperator") and
            std.mem.eql(u8, ClangAst.getStr(first_u, "opcode") orelse "", "+") and
            std.mem.eql(u8, ClangAst.getKind(last_u), "BinaryOperator") and
            std.mem.eql(u8, ClangAst.getStr(last_u, "opcode") orelse "", "+"))
        {
            const fin = ClangAst.getInner(first_u);
            const lin = ClangAst.getInner(last_u);
            if (fin.len == 2 and lin.len == 2 and sameSimpleTarget(fin[0], lin[0])) {
                if (mutable_range and isFixedArrayDecayExpr(fin[0])) {
                    try self.write("(&");
                    try self.emitExpr(unwrapArrayToPointerDecay(fin[0]));
                    try self.write(")[");
                } else if (isFixedArrayDecayExpr(fin[0])) {
                    try self.write("(&");
                    try self.emitExpr(unwrapArrayToPointerDecay(fin[0]));
                    try self.write(")[");
                } else {
                    try self.write("(");
                    try self.emitSliceTarget(fin[0]);
                    try self.write(")[");
                }
                try self.emitIndexExpr(fin[1]);
                try self.write("..");
                try self.emitIndexExpr(lin[1]);
                try self.write("]");
                return;
            }
        }
        // `(ptr, ptr + n)` pattern
        if (std.mem.eql(u8, ClangAst.getKind(last_u), "BinaryOperator") and
            std.mem.eql(u8, ClangAst.getStr(last_u, "opcode") orelse "", "+"))
        {
            const lin = ClangAst.getInner(last_u);
            if (lin.len == 2 and sameSimpleTarget(first, lin[0])) {
                if (mutable_range and isFixedArrayDecayExpr(first)) {
                    try self.write("(&");
                    try self.emitExpr(unwrapArrayToPointerDecay(first));
                    try self.write(")[0..");
                    try self.emitIndexExpr(lin[1]);
                    try self.write("]");
                } else {
                    try self.write("(");
                    try self.emitSliceTarget(first);
                    try self.write(")[0..");
                    try self.emitIndexExpr(lin[1]);
                    try self.write("]");
                }
                return;
            }
        }
        // General `(first, last)` pointer-difference fallback — handles nullable
        // pointers cleanly so empty `(nullptr, nullptr)` yields an empty slice!
        const first_nullable = self.isExprNullablePtr(first) or isNullLiteralExpr(first);
        const last_nullable = self.isExprNullablePtr(last) or isNullLiteralExpr(last);
        const lbl = try self.allocBlkLabel();
        if (first_nullable or last_nullable) {
            const elem_ty = try self.translateElementOrPointeeType(ClangAst.getDesugaredQualType(first));
            const is_c = isConstPointee(ClangAst.getDesugaredQualType(first));
            const slice_ty = if (is_c or !mutable_range)
                try self.arena.print("[]const {s}", .{elem_ty})
            else
                try self.arena.print("[]{s}", .{elem_ty});
            const ptr_ty = if (is_c or !mutable_range)
                try self.arena.print("[*]const {s}", .{elem_ty})
            else
                try self.arena.print("[*]{s}", .{elem_ty});
            try self.print("({s}: {{ const _f = ", .{lbl});
            try self.emitExpr(first);
            try self.write("; const _l = ");
            try self.emitExpr(last);
            try self.print("; if (_f == _l) break :{s} @as({s}, &.{{}}); const _fp: {s} = @ptrCast(if (comptime @typeInfo(@TypeOf(_f)) == .optional) _f.? else _f); const _lp: {s} = @ptrCast(if (comptime @typeInfo(@TypeOf(_l)) == .optional) _l.? else _l); break :{s} _fp[0..(@intFromPtr(_lp) - @intFromPtr(_fp)) / @sizeOf({s})]; }})", .{
                lbl,
                slice_ty,
                ptr_ty,
                ptr_ty,
                lbl,
                elem_ty,
            });
            return;
        }
        try self.print("({s}: {{ const _first = ", .{lbl});
        if (mutable_range) {
            try self.emitMutableDstPtr(first);
        } else {
            try self.emitSliceTarget(first);
        }
        try self.write("; const _last = ");
        if (mutable_range) {
            try self.emitMutableDstPtr(last);
        } else {
            try self.emitSliceTarget(last);
        }
        try self.print("; break :{s} _first[0..(@intFromPtr(_last) - @intFromPtr(_first)) / @sizeOf(@TypeOf(_first[0]))]; }})", .{lbl});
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

    fn isSmartPtrExpr(self: *const CppTranslator, expr: std.json.Value) bool {
        _ = self;
        if (isSmartPtrType(ClangAst.getQualType(expr)) or isSmartPtrType(ClangAst.getDesugaredQualType(expr))) return true;
        const unwrapped = unwrapCastsAndParens(expr);
        return isSmartPtrType(ClangAst.getQualType(unwrapped)) or isSmartPtrType(ClangAst.getDesugaredQualType(unwrapped));
    }

    /// Resolves `raw_name` (bare or `ns::Sym`) against the zero-DOM local header
    /// symbol index, checking current namespace qualification first, then exact
    /// qualified lookup, then bare symbol lookup.
    fn lookupExternalSymbol(self: *CppTranslator, raw_name: []const u8) !?ClangAst.ExternalSymbol {
        var name = std.mem.trim(u8, raw_name, " \t");
        if (std.mem.startsWith(u8, name, "::")) name = name[2..];
        if (name.len == 0) return null;

        if (std.mem.find(u8, name, "::") != null) {
            if (self.ext_sym_by_qual.get(name)) |sym| return sym;
            const sep = std.mem.find(u8, name, "::").?;
            const head = name[0..sep];
            if (self.ext_sym_by_name.get(head)) |sym| return sym;
            return null;
        }
        if (self.ns_stack.items.len > 0) {
            const qual = try self.qualifyWithCurrentNs(name);
            if (self.ext_sym_by_qual.get(qual)) |sym| return sym;
        }
        return self.ext_sym_by_name.get(name);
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
        // A `Derived* -> Base*` conversion always yields a single-item `*Base`
        // pointer (`&arr[0].base`), never a many-item `[*]Base` pointer.
        if (unwrapToDerivedToBase(expr) != null) return false;
        return self.isExprIndexedPtr(expr) or self.isNewArrayExpr(expr);
    }

    fn isLiftedVoidCall(self: *const CppTranslator, raw_node: std.json.Value) bool {
        const node = unwrapGtestStreamExpr(unwrapStmtExpr(raw_node));
        const kind = ClangAst.getKind(node);
        const inner = ClangAst.getInner(node);
        if (std.mem.eql(u8, kind, "CallExpr") and inner.len >= 1) {
            const cid = findCalleeRefId(inner[0]);
            if (cid != null and self.fn_returns_error.contains(cid.?)) return true;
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
            if (std.mem.eql(u8, op_name, "operator+=") and inner.len >= 3 and
                (self.isStlStringExpr(inner[1]) or self.isStlWStringExpr(inner[1])))
            {
                return true;
            }
        }
        if (std.mem.eql(u8, kind, "CXXMemberCallExpr") and inner.len >= 1 and
            std.mem.eql(u8, ClangAst.getKind(inner[0]), "MemberExpr"))
        {
            if (ClangAst.getReferencedMemberDeclId(inner[0])) |mid| {
                if (self.fn_returns_error.contains(mid)) return true;
            }
            const m_inner = ClangAst.getInner(inner[0]);
            const mname = ClangAst.getStr(inner[0], "name") orelse "";
            if (m_inner.len > 0 and self.isStlVectorExpr(m_inner[0])) {
                return std.mem.eql(u8, mname, "push_back") or
                    std.mem.eql(u8, mname, "emplace_back") or
                    std.mem.eql(u8, mname, "append") or
                    std.mem.eql(u8, mname, "pop_back") or
                    std.mem.eql(u8, mname, "clear") or
                    std.mem.eql(u8, mname, "reserve");
            }
            if (m_inner.len > 0 and self.isStlOptionalExpr(m_inner[0])) {
                return std.mem.eql(u8, mname, "reset");
            }
            if (m_inner.len > 0 and self.isSmartPtrExpr(m_inner[0])) {
                return std.mem.eql(u8, mname, "Reset") or std.mem.eql(u8, mname, "reset");
            }
        }
        return false;
    }

    fn mangleSpecializationName(self: *CppTranslator, node: std.json.Value) ![]const u8 {
        const raw_base = ClangAst.getStr(node, "name") orelse "Spec";
        const kind = ClangAst.getKind(node);
        const is_mem = std.mem.eql(u8, kind, "CXXMethodDecl") or std.mem.eql(u8, kind, "CXXConversionDecl");
        const base = (try mapCppOperatorNameEx(self.arena, raw_base, is_mem, countParmVarDecls(node))) orelse raw_base;
        var buf: std.ArrayList(u8) = .empty;
        try buf.appendSlice(self.arena, base);
        for (ClangAst.getInner(node)) |c| {
            if (std.mem.eql(u8, ClangAst.getKind(c), "TemplateArgument")) {
                const arg_qt = ClangAst.getQualType(c);
                const arg_piece = if (arg_qt.len > 0)
                    try self.translateType(arg_qt, false)
                else
                    (try formatTemplateArgIntegral(self.arena, c)) orelse "0";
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

    /// Formats a non-type template argument token from C++ type text into Zig
    /// (`6U` -> `6`, `-3` -> `-3`, `true`/`false`, or scoped enum `Mode::Safe` -> `Mode.safe`).
    fn formatNonTypeTemplateArgText(self: *CppTranslator, raw: []const u8, param_zig_ty: []const u8) ![]const u8 {
        const t = std.mem.trim(u8, raw, " \t");
        if (std.mem.eql(u8, t, "true") or std.mem.eql(u8, t, "false")) return t;
        if (isNumericOrBoolLiteralText(t)) return stripCppIntSuffix(t);
        if (std.mem.find(u8, t, "::")) |sep| {
            const last_sep = std.mem.findLast(u8, t, "::") orelse sep;
            const enum_part = self.stripCurrentNamespace(t[0..last_sep]);
            const var_part = t[last_sep + 2 ..];
            const tag = try toZigEnumTag(self.arena, var_part);
            if (enum_part.len > 0) {
                const dotted = if (std.mem.find(u8, enum_part, "::") != null)
                    try std.mem.replaceOwned(u8, self.arena, enum_part, "::", ".")
                else
                    try escapeZigIdent(self.arena, enum_part);
                return try self.arena.print("{s}.{s}", .{ dotted, try escapeZigIdent(self.arena, tag) });
            }
            return try self.arena.print(".{s}", .{try escapeZigIdent(self.arena, tag)});
        }
        if (param_zig_ty.len > 0 and self.enum_underlying_types.contains(param_zig_ty)) {
            const tag = try toZigEnumTag(self.arena, t);
            return try self.arena.print("{s}.{s}", .{ try escapeZigIdent(self.arena, param_zig_ty), try escapeZigIdent(self.arena, tag) });
        }
        return stripCppIntSuffix(t);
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

/// Counts explicit `ParmVarDecl` children on a function/method AST node so
/// unary vs binary overloaded operators (`operator*` -> `deref` vs `mul`)
/// disambiguate deterministically.
fn countParmVarDecls(node: std.json.Value) usize {
    var count: usize = 0;
    for (ClangAst.getInner(node)) |c| {
        if (std.mem.eql(u8, ClangAst.getKind(c), "ParmVarDecl")) count += 1;
    }
    return count;
}

/// Returns the Clang `referencedDecl.kind` for a call target expression
/// (unwrapping `ImplicitCastExpr(FunctionToPointerDecay)` and parens).
fn findCalleeRefKind(expr: std.json.Value) ?[]const u8 {
    const u = unwrapCastsAndParens(expr);
    if (std.mem.eql(u8, ClangAst.getKind(u), "DeclRefExpr")) {
        if (ClangAst.getRefDecl(u)) |rd| {
            const k = ClangAst.getKind(rd);
            if (k.len > 0) return k;
        }
    }
    return null;
}

/// Maps any C++ overloaded or conversion operator name (`operator+`, `operator->`,
/// `operator*`, `operator bool`, `operator T*`, etc.) to a clean, deterministic
/// Zig identifier so ZERO raw `@"operator..."` identifiers are ever emitted.
///
/// Distinguishes:
/// - Member vs free/non-member operators (`add` vs `opAdd`, `eql` vs `opEql`),
/// - Unary vs binary arity (`operator*` with 0 member / 1 free param -> `deref` /
///   `opDeref`, binary -> `mul` / `opMul`; unary `operator-` -> `neg`),
/// - Conversion operators (`operator bool` -> `toBool`, `operator T*` -> `to_T_ptr`).
fn mapCppOperatorNameEx(
    arena: Allocator,
    raw: []const u8,
    is_member: bool,
    param_count: usize,
) !?[]const u8 {
    if (!std.mem.startsWith(u8, raw, "operator")) return null;

    // Arity-sensitive operators: unary vs binary `*`, `+`, `-`.
    const is_unary = (is_member and param_count == 0) or (!is_member and param_count == 1);
    if (std.mem.eql(u8, raw, "operator*")) {
        if (is_unary) return if (is_member) "deref" else "opDeref";
        return if (is_member) "mul" else "opMul";
    }
    if (std.mem.eql(u8, raw, "operator+")) {
        if (is_unary) return if (is_member) "pos" else "opPos";
        return if (is_member) "add" else "opAdd";
    }
    if (std.mem.eql(u8, raw, "operator-")) {
        if (is_unary) return if (is_member) "neg" else "opNeg";
        return if (is_member) "sub" else "opSub";
    }

    const table = .{
        .{ "operator/", "div", "opDiv" },
        .{ "operator%", "rem", "opRem" },
        .{ "operator+=", "addAssign", "opAddAssign" },
        .{ "operator-=", "subAssign", "opSubAssign" },
        .{ "operator*=", "mulAssign", "opMulAssign" },
        .{ "operator/=", "divAssign", "opDivAssign" },
        .{ "operator%=", "remAssign", "opRemAssign" },
        .{ "operator==", "eql", "opEql" },
        .{ "operator!=", "notEql", "opNotEql" },
        .{ "operator<", "lt", "opLt" },
        .{ "operator<=", "le", "opLe" },
        .{ "operator>", "gt", "opGt" },
        .{ "operator>=", "ge", "opGe" },
        .{ "operator<=>", "order", "opOrder" },
        .{ "operator&", "bitAnd", "opBitAnd" },
        .{ "operator|", "bitOr", "opBitOr" },
        .{ "operator^", "bitXor", "opBitXor" },
        .{ "operator~", "bitNot", "opBitNot" },
        .{ "operator!", "logicalNot", "opLogicalNot" },
        .{ "operator&&", "logicalAnd", "opLogicalAnd" },
        .{ "operator||", "logicalOr", "opLogicalOr" },
        .{ "operator&=", "bitAndAssign", "opBitAndAssign" },
        .{ "operator|=", "bitOrAssign", "opBitOrAssign" },
        .{ "operator^=", "bitXorAssign", "opBitXorAssign" },
        .{ "operator<<", "shl", "opShl" },
        .{ "operator>>", "shr", "opShr" },
        .{ "operator<<=", "shlAssign", "opShlAssign" },
        .{ "operator>>=", "shrAssign", "opShrAssign" },
        .{ "operator++", "inc", "opInc" },
        .{ "operator--", "dec", "opDec" },
        .{ "operator=", "assign", "opAssign" },
        .{ "operator->", "arrow", "opArrow" },
        .{ "operator->*", "arrowMember", "opArrowMember" },
        .{ "operator,", "comma", "opComma" },
        .{ "operator[]", "index", "opIndex" },
        .{ "operator()", "call", "opCall" },
        .{ "operator bool", "toBool", "opToBool" },
        .{ "operator new", "opNew", "opNew" },
        .{ "operator delete", "opDelete", "opDelete" },
        .{ "operator new[]", "opNewArray", "opNewArray" },
        .{ "operator delete[]", "opDeleteArray", "opDeleteArray" },
    };
    inline for (table) |entry| {
        if (std.mem.eql(u8, raw, entry[0])) return if (is_member) entry[1] else entry[2];
    }
    if (std.mem.startsWith(u8, raw, "operator ")) {
        const target = std.mem.trim(u8, raw["operator ".len..], " \t");
        if (target.len > 0) {
            var buf: std.ArrayList(u8) = .empty;
            try buf.appendSlice(arena, "to_");
            var prev_us = true;
            for (target) |ch| {
                if (std.ascii.isAlphanumeric(ch)) {
                    try buf.append(arena, ch);
                    prev_us = false;
                } else if (ch == '*') {
                    if (!prev_us) try buf.append(arena, '_');
                    try buf.appendSlice(arena, "ptr");
                    prev_us = false;
                } else if (ch == '&') {
                    if (!prev_us) try buf.append(arena, '_');
                    try buf.appendSlice(arena, "ref");
                    prev_us = false;
                } else if (!prev_us) {
                    try buf.append(arena, '_');
                    prev_us = true;
                }
            }
            while (buf.items.len > 3 and buf.items[buf.items.len - 1] == '_') {
                _ = buf.pop();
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
        } else if (std.mem.startsWith(u8, s, "union ")) {
            s = std.mem.trimStart(u8, s["union ".len..], " ");
        } else if (std.mem.startsWith(u8, s, "class ")) {
            s = std.mem.trimStart(u8, s["class ".len..], " ");
        } else if (std.mem.startsWith(u8, s, "enum ")) {
            s = std.mem.trimStart(u8, s["enum ".len..], " ");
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
                const dname = ClangAst.getStr(decl_val, "name") orelse "";
                if (did.len > 0 and dname.len == 0) return did;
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

/// Returns true when `node` unwraps through parentheses, implicit casts,
/// temporaries, and transparent `NoOp`/`ArrayToPointerDecay`/`LValueToRValue`
/// explicit casts (such as `static_cast<const wchar_t*>(L"hello")`) directly to
/// a `StringLiteral`.
fn isStringLiteralExpr(node: std.json.Value) bool {
    var cur = node;
    while (true) {
        const k = ClangAst.getKind(cur);
        const inner = ClangAst.getInner(cur);
        if (inner.len > 0) {
            if (std.mem.eql(u8, k, "ImplicitCastExpr") or
                std.mem.eql(u8, k, "ParenExpr") or
                std.mem.eql(u8, k, "ExprWithCleanups") or
                std.mem.eql(u8, k, "MaterializeTemporaryExpr"))
            {
                cur = inner[0];
                continue;
            }
            if (std.mem.eql(u8, k, "CXXStaticCastExpr") or
                std.mem.eql(u8, k, "CStyleCastExpr") or
                std.mem.eql(u8, k, "CXXFunctionalCastExpr"))
            {
                const ck = ClangAst.getStr(cur, "castKind") orelse "";
                if (std.mem.eql(u8, ck, "ArrayToPointerDecay") or
                    std.mem.eql(u8, ck, "NoOp") or
                    std.mem.eql(u8, ck, "LValueToRValue"))
                {
                    cur = inner[0];
                    continue;
                }
            }
        }
        return std.mem.eql(u8, k, "StringLiteral");
    }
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
    if (std.mem.find(u8, s, "&[")) |pos| {
        const before = std.mem.trimEnd(u8, s[0..pos], " ");
        return std.mem.startsWith(u8, before, "const ") or std.mem.endsWith(u8, before, " const");
    }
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
        // Intel/AMD x86 SIMD vector types -> native Zig `@Vector` types
        .{ "__m128", "@Vector(4, f32)" },
        .{ "__m128d", "@Vector(2, f64)" },
        .{ "__m128i", "@Vector(2, i64)" },
        .{ "__m256", "@Vector(8, f32)" },
        .{ "__m256d", "@Vector(4, f64)" },
        .{ "__m256i", "@Vector(4, i64)" },
        .{ "__m512", "@Vector(16, f32)" },
        .{ "__m512d", "@Vector(8, f64)" },
        .{ "__m512i", "@Vector(8, i64)" },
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
    return std.mem.endsWith(u8, t, "&") or std.mem.find(u8, t, "(&)[") != null or std.mem.find(u8, t, "&[") != null;
}

fn isPointerType(qt: []const u8) bool {
    const t = std.mem.trimEnd(u8, qt, " ");
    return std.mem.endsWith(u8, t, "*") or std.mem.find(u8, t, "(*)") != null;
}

fn isFixedArrayType(qt: []const u8) bool {
    const t = std.mem.trim(u8, qt, " \t");
    return std.mem.endsWith(u8, t, "]") and std.mem.find(u8, t, "(&)[") == null and std.mem.find(u8, t, "&[") == null;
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

fn isStringViewType(qt: []const u8) bool {
    const clean = stripTypeQualifiers(qt);
    return std.mem.eql(u8, clean, "std::string_view") or
        std.mem.startsWith(u8, clean, "std::basic_string_view<char") or
        std.mem.startsWith(u8, clean, "std::__1::basic_string_view<char");
}

/// Returns true when `qt` is `std::wstring_view` (`std::basic_string_view<wchar_t, ...>`).
fn isStlWStringViewType(qt: []const u8) bool {
    const clean = stripTypeQualifiers(qt);
    return std.mem.eql(u8, clean, "std::wstring_view") or
        std.mem.eql(u8, clean, "std::__1::wstring_view") or
        std.mem.startsWith(u8, clean, "std::basic_string_view<wchar_t") or
        std.mem.startsWith(u8, clean, "std::__1::basic_string_view<wchar_t");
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
        std.mem.find(u8, qt, "std::wstring_view") != null or
        std.mem.find(u8, qt, "std::__1::wstring_view") != null or
        std.mem.find(u8, qt, "std::basic_string_view<") != null or
        isStdArrayType(qt);
}

/// Returns true when `clean_base` names a GoogleTest fixture base class
/// (`testing::Test` or `testing::TestWithParam<...>`) handled specially by the
/// GTest fixture lifter rather than embedded as a concrete base struct field.
fn isGtestBaseType(clean_base: []const u8) bool {
    if (std.mem.eql(u8, clean_base, "testing::Test") or
        std.mem.eql(u8, clean_base, "::testing::Test") or
        std.mem.eql(u8, clean_base, "Test"))
    {
        return true;
    }
    return extractTemplateArg1(clean_base, &.{
        "testing::TestWithParam<",
        "::testing::TestWithParam<",
        "TestWithParam<",
    }) != null;
}

/// Qualifies a base-scoped nested type name (`Val`, `*const Val`, `?*Node`) with
/// its owning base Zig type (`DefaultCtorBase.Val`, `*const DefaultCtorBase.Val`)
/// when emitting a forwarding method on a derived struct.
fn qualifyBaseMemberZigType(
    arena: Allocator,
    zig_ty: []const u8,
    base_zig_ty: []const u8,
    base_member_types: *const std.StringHashMapUnmanaged(void),
) ![]const u8 {
    if (base_member_types.count() == 0) return zig_ty;
    // Split leading Zig pointer/slice/optional prefixes (`?`, `*`, `[*]`, `[]`, `const `).
    var idx: usize = 0;
    while (idx < zig_ty.len) {
        if (zig_ty[idx] == '?' or zig_ty[idx] == '*') {
            idx += 1;
        } else if (std.mem.startsWith(u8, zig_ty[idx..], "[*]")) {
            idx += 3;
        } else if (std.mem.startsWith(u8, zig_ty[idx..], "[]")) {
            idx += 2;
        } else if (std.mem.startsWith(u8, zig_ty[idx..], "const ")) {
            idx += "const ".len;
        } else {
            break;
        }
    }
    const tail = zig_ty[idx..];
    if (base_member_types.contains(tail)) {
        return try arena.print("{s}{s}.{s}", .{ zig_ty[0..idx], base_zig_ty, tail });
    }
    return zig_ty;
}

/// Returns the unqualified identifier after the last `::` in a C++ qualified name
/// (e.g. `"ns::inner::Base"` -> `"Base"`).
fn bareNameAfterColons(name: []const u8) []const u8 {
    if (std.mem.findLast(u8, name, "::")) |idx| {
        return name[idx + 2 ..];
    }
    return name;
}

/// Strips leading/trailing `const`, pointer `*`, reference `&`, and elaborators
/// (`class`, `struct`) from a Clang `qualType` to obtain the bare record type name.
fn stripPtrRefQuals(qt: []const u8) []const u8 {
    return stripTypeQualifiers(qt);
}

/// Walks past transparent wrappers (`ParenExpr`, `ExprWithCleanups`,
/// `MaterializeTemporaryExpr`, and `NoOp`/`LValueToRValue` casts) to locate an
/// inner `DerivedToBase` or `UncheckedDerivedToBase` cast node, if present.
fn unwrapToDerivedToBase(node: std.json.Value) ?std.json.Value {
    var cur = node;
    while (true) {
        const k = ClangAst.getKind(cur);
        if (std.mem.eql(u8, k, "ImplicitCastExpr") or
            std.mem.eql(u8, k, "CXXStaticCastExpr") or
            std.mem.eql(u8, k, "CStyleCastExpr"))
        {
            const ck = ClangAst.getStr(cur, "castKind") orelse "";
            if (std.mem.eql(u8, ck, "DerivedToBase") or
                std.mem.eql(u8, ck, "UncheckedDerivedToBase"))
            {
                return cur;
            }
            if (std.mem.eql(u8, ck, "NoOp") or std.mem.eql(u8, ck, "LValueToRValue")) {
                const in = ClangAst.getInner(cur);
                if (in.len > 0) {
                    cur = in[0];
                    continue;
                }
            }
            return null;
        }
        if (std.mem.eql(u8, k, "ParenExpr") or
            std.mem.eql(u8, k, "ExprWithCleanups") or
            std.mem.eql(u8, k, "MaterializeTemporaryExpr"))
        {
            const in = ClangAst.getInner(cur);
            if (in.len > 0) {
                cur = in[0];
                continue;
            }
        }
        return null;
    }
}

/// Unwraps `ParenExpr`, `ExprWithCleanups`, `MaterializeTemporaryExpr`, and
/// `NoOp`/`LValueToRValue` casts while stopping at `DerivedToBase` casts so
/// chained base conversions are preserved intact.
fn unwrapTransparentForBase(node: std.json.Value) std.json.Value {
    var cur = node;
    while (true) {
        const k = ClangAst.getKind(cur);
        const in = ClangAst.getInner(cur);
        if (in.len == 0) return cur;
        if (std.mem.eql(u8, k, "ParenExpr") or
            std.mem.eql(u8, k, "ExprWithCleanups") or
            std.mem.eql(u8, k, "MaterializeTemporaryExpr"))
        {
            cur = in[0];
            continue;
        }
        if (std.mem.eql(u8, k, "ImplicitCastExpr")) {
            const ck = ClangAst.getStr(cur, "castKind") orelse "";
            if (std.mem.eql(u8, ck, "NoOp") or std.mem.eql(u8, ck, "LValueToRValue")) {
                cur = in[0];
                continue;
            }
        }
        return cur;
    }
}

/// Extracts `{ key, val }` C++ template arguments from `std::map<K, V, ...>`
/// or `std::unordered_map<K, V, ...>`, ignoring trailing comparator/hash/allocator args.
fn extractStlMapKeyValueTypes(qt: []const u8) ?struct { key: []const u8, val: []const u8 } {
    var clean = stripTypeQualifiers(qt);
    for ([_][]const u8{ "class ", "struct ", "typename " }) |pfx| {
        if (std.mem.startsWith(u8, clean, pfx)) clean = std.mem.trimStart(u8, clean[pfx.len..], " ");
    }
    if (!std.mem.endsWith(u8, clean, ">")) return null;
    const prefixes = [_][]const u8{
        "std::map<",
        "std::__1::map<",
        "std::unordered_map<",
        "std::__1::unordered_map<",
        "map<",
        "unordered_map<",
    };
    var inner: ?[]const u8 = null;
    for (prefixes) |pfx| {
        if (std.mem.startsWith(u8, clean, pfx)) {
            inner = clean[pfx.len .. clean.len - 1];
            break;
        }
    }
    const args_str = inner orelse return null;
    var it = splitTopLevelCommas(args_str);
    const key = std.mem.trim(u8, it.next() orelse return null, " \t");
    const val = std.mem.trim(u8, it.next() orelse return null, " \t");
    if (key.len == 0 or val.len == 0) return null;
    return .{ .key = key, .val = val };
}

/// Returns true when `qt` is a `std::map` / `std::unordered_map` whose key type
/// is `std::string` (`std::basic_string<char, ...>`).
fn isStlStringKeyMapType(qt: []const u8) bool {
    const kv = extractStlMapKeyValueTypes(qt) orelse return false;
    return isStlStringType(kv.key);
}

/// Extracts `{ key, val }` expression nodes from a `m.insert({k, v})` or
/// `m.insert(std::make_pair(k, v))` argument (`InitListExpr`, `CXXConstructExpr`
/// of `std::pair`, or `CallExpr` to `std::make_pair`), peeling temporary/cast
/// wrappers including `CXXBindTemporaryExpr`.
fn extractMapInsertPairArgs(arg: std.json.Value) ?struct { key: std.json.Value, val: std.json.Value } {
    var cur = arg;
    var depth: usize = 0;
    while (depth < 8) : (depth += 1) {
        const k = ClangAst.getKind(cur);
        const in = ClangAst.getInner(cur);
        if (in.len > 0 and (std.mem.eql(u8, k, "MaterializeTemporaryExpr") or
            std.mem.eql(u8, k, "CXXBindTemporaryExpr") or
            std.mem.eql(u8, k, "ExprWithCleanups") or
            std.mem.eql(u8, k, "ImplicitCastExpr") or
            std.mem.eql(u8, k, "ParenExpr")))
        {
            cur = in[0];
            continue;
        }
        if (std.mem.eql(u8, k, "InitListExpr") and in.len == 2) {
            return .{ .key = in[0], .val = in[1] };
        }
        if ((std.mem.eql(u8, k, "CXXConstructExpr") or std.mem.eql(u8, k, "CXXTemporaryObjectExpr")) and in.len >= 2) {
            return .{ .key = in[0], .val = in[1] };
        }
        if ((std.mem.eql(u8, k, "CXXConstructExpr") or std.mem.eql(u8, k, "CXXTemporaryObjectExpr")) and in.len == 1) {
            cur = in[0];
            continue;
        }
        if (std.mem.eql(u8, k, "CallExpr") and in.len == 3) {
            if (findCalleeName(in[0])) |cn| {
                if (std.mem.eql(u8, cn, "make_pair")) {
                    return .{ .key = in[1], .val = in[2] };
                }
            }
        }
        break;
    }
    return null;
}

/// Returns true when `qt` is Clang's synthetic qualType for an unnamed/anonymous
/// struct or class (e.g. `(unnamed at file.cc:35:18)` or `(anonymous struct at ...)`),
/// excluding anonymous enums (which are handled by `isAnonymousEnumQualType`).
fn isAnonymousRecordQualType(qt: []const u8) bool {
    if (isAnonymousEnumQualType(qt)) return false;
    return std.mem.find(u8, qt, "(unnamed at ") != null or
        std.mem.find(u8, qt, "(unnamed struct at ") != null or
        std.mem.find(u8, qt, "(unnamed class at ") != null or
        std.mem.find(u8, qt, "(anonymous struct at ") != null or
        std.mem.find(u8, qt, "(anonymous class at ") != null or
        std.mem.find(u8, qt, "(anonymous at ") != null;
}

/// Converts a snake_case or camelCase global variable name (`hb_max`, `add_ten`)
/// into a clean PascalCase Zig type name (`HbMaxFunctor`, `AddTenFunctor`, or
/// `FooType` when the anonymous struct has no `operator()`).
fn makeAnonRecordTypeName(arena: Allocator, var_name: []const u8, has_call_op: bool) ![]const u8 {
    var buf: std.ArrayList(u8) = .empty;
    var cap_next = true;
    for (var_name) |ch| {
        if (ch == '_') {
            cap_next = true;
            continue;
        }
        if (std.ascii.isAlphanumeric(ch)) {
            try buf.append(arena, if (cap_next) std.ascii.toUpper(ch) else ch);
            cap_next = false;
        }
    }
    if (buf.items.len == 0) try buf.appendSlice(arena, "Anon");
    try buf.appendSlice(arena, if (has_call_op) "Functor" else "Type");
    return try buf.toOwnedSlice(arena);
}

/// Anchored check that the outer type (after stripping const/ref/ptr/elaborators)
/// is `std::map<K, V, ...>` or `std::unordered_map<K, V, ...>`.
fn isStlMapType(qt: []const u8) bool {
    var clean = stripTypeQualifiers(qt);
    for ([_][]const u8{ "class ", "struct ", "typename " }) |pfx| {
        if (std.mem.startsWith(u8, clean, pfx)) clean = std.mem.trimStart(u8, clean[pfx.len..], " ");
    }
    if (!std.mem.endsWith(u8, clean, ">")) return false;
    const prefixes = [_][]const u8{
        "std::map<",
        "std::__1::map<",
        "std::unordered_map<",
        "std::__1::unordered_map<",
        "std::set<",
        "std::__1::set<",
        "std::unordered_set<",
        "std::__1::unordered_set<",
        "std::multiset<",
        "std::__1::multiset<",
        "map<",
        "unordered_map<",
        "set<",
        "unordered_set<",
    };
    for (prefixes) |pfx| {
        if (std.mem.startsWith(u8, clean, pfx)) return true;
    }
    return false;
}

/// Anchored check that the outer type (after stripping const/volatile/ref/ptr/elaborators)
/// is `std::vector<T>`, `std::deque<T>`, `std::list<T>`, or `DataVector<T>` — never
/// false-matching nested containers like `std::pair<std::vector<int>, ...>`,
/// `std::optional<std::vector<int>>`, or `std::vector<int>[2]`.
fn isStlVectorType(qt: []const u8) bool {
    var clean = stripTypeQualifiers(qt);
    for ([_][]const u8{ "class ", "struct ", "typename " }) |pfx| {
        if (std.mem.startsWith(u8, clean, pfx)) clean = std.mem.trimStart(u8, clean[pfx.len..], " ");
    }
    if (!std.mem.endsWith(u8, clean, ">")) return false;
    const prefixes = [_][]const u8{
        "std::vector<",
        "std::__1::vector<",
        "vector<",
        "std::deque<",
        "std::__1::deque<",
        "deque<",
        "std::list<",
        "std::__1::list<",
        "list<",
        "DataVector<",
        "fxcrt::DataVector<",
        "pdfium::DataVector<",
    };
    for (prefixes) |pfx| {
        if (std.mem.startsWith(u8, clean, pfx)) return true;
    }
    return false;
}

/// Anchored check that the outer type is `std::string` (`std::basic_string<char, ...>`),
/// carefully excluding `std::string_view`, `std::u16string`/`basic_string<char16_t>`,
/// nested containers like `std::pair<..., std::string>`, and arrays `std::string[N]`.
fn isStlStringType(qt: []const u8) bool {
    if (std.mem.find(u8, qt, "string_view") != null) return false;
    var clean = stripTypeQualifiers(qt);
    for ([_][]const u8{ "class ", "struct ", "typename " }) |pfx| {
        if (std.mem.startsWith(u8, clean, pfx)) clean = std.mem.trimStart(u8, clean[pfx.len..], " ");
    }
    if (std.mem.eql(u8, clean, "std::string") or std.mem.eql(u8, clean, "std::__1::string")) {
        return true;
    }
    if (!std.mem.endsWith(u8, clean, ">")) return false;
    const prefixes = [_][]const u8{
        "std::basic_string<char",
        "std::__1::basic_string<char",
        "basic_string<char",
    };
    for (prefixes) |pfx| {
        if (std.mem.startsWith(u8, clean, pfx) and clean.len > pfx.len) {
            const next_ch = clean[pfx.len];
            if (next_ch == ',' or next_ch == '>' or next_ch == ' ') return true;
        }
    }
    return false;
}

/// Anchored check that the outer type is `std::wstring` (`std::basic_string<wchar_t, ...>`),
/// excluding `wstring_view`, nested containers like `std::pair<..., std::wstring>`, and arrays.
fn isStlWStringType(qt: []const u8) bool {
    if (std.mem.find(u8, qt, "string_view") != null) return false;
    var clean = stripTypeQualifiers(qt);
    for ([_][]const u8{ "class ", "struct ", "typename " }) |pfx| {
        if (std.mem.startsWith(u8, clean, pfx)) clean = std.mem.trimStart(u8, clean[pfx.len..], " ");
    }
    if (std.mem.eql(u8, clean, "std::wstring") or std.mem.eql(u8, clean, "std::__1::wstring")) {
        return true;
    }
    if (!std.mem.endsWith(u8, clean, ">")) return false;
    const prefixes = [_][]const u8{
        "std::basic_string<wchar_t",
        "std::__1::basic_string<wchar_t",
        "basic_string<wchar_t",
    };
    for (prefixes) |pfx| {
        if (std.mem.startsWith(u8, clean, pfx) and clean.len > pfx.len) {
            const next_ch = clean[pfx.len];
            if (next_ch == ',' or next_ch == '>' or next_ch == ' ') return true;
        }
    }
    return false;
}

/// Returns true when `qt` is either `std::string` or `std::wstring`.
fn isAnyStlStringType(qt: []const u8) bool {
    return isStlStringType(qt) or isStlWStringType(qt);
}

/// Extracts the inner template argument list of `std::tuple<...>` (or bare
/// libc++ `tuple<...>`) when `qt` is a tuple type.
fn extractTupleTemplateInner(raw_qt: []const u8) ?[]const u8 {
    var clean = stripTypeQualifiers(raw_qt);
    for ([_][]const u8{ "class ", "struct ", "typename " }) |pfx| {
        if (std.mem.startsWith(u8, clean, pfx)) clean = std.mem.trimStart(u8, clean[pfx.len..], " ");
    }
    const prefixes = [_][]const u8{ "std::tuple<", "std::__1::tuple<", "tuple<" };
    for (prefixes) |pfx| {
        if (std.mem.startsWith(u8, clean, pfx) and std.mem.endsWith(u8, clean, ">")) {
            return clean[pfx.len .. clean.len - 1];
        }
    }
    return null;
}

fn isStlTupleType(qt: []const u8) bool {
    return extractTupleTemplateInner(qt) != null;
}

/// Extracts the inner template argument list of `std::pair<T1, T2>` (or bare
/// libc++ `pair<T1, T2>`) when `qt` is a pair type.
fn extractPairTemplateInner(raw_qt: []const u8) ?[]const u8 {
    var clean = stripTypeQualifiers(raw_qt);
    for ([_][]const u8{ "class ", "struct ", "typename " }) |pfx| {
        if (std.mem.startsWith(u8, clean, pfx)) clean = std.mem.trimStart(u8, clean[pfx.len..], " ");
    }
    const prefixes = [_][]const u8{ "std::pair<", "std::__1::pair<", "pair<" };
    for (prefixes) |pfx| {
        if (std.mem.startsWith(u8, clean, pfx) and std.mem.endsWith(u8, clean, ">")) {
            return clean[pfx.len .. clean.len - 1];
        }
    }
    return null;
}

fn isStlPairType(qt: []const u8) bool {
    return extractPairTemplateInner(qt) != null;
}

/// Decides whether `dqt` (desugaredQualType) should be translated instead of
/// `qt` so STL/vocabulary types and internal libc++ wrapper typedefs
/// (`tuple<__unwrap_ref_decay_t<...>>`, `tuple_element<...>::type`) lower cleanly
/// while preserving clean user type aliases like `using AESTestParams = std::tuple<...>;`.
fn shouldPreferDesugaredType(qt: []const u8, dqt: []const u8) bool {
    if (dqt.len == 0) return false;
    // Never desugar C `va_list` or x86 SIMD vector typedefs (`__m128*`/`__m256*`/`__m512*`)
    // away from their clean recognized names.
    const clean_qt = stripTypeQualifiers(qt);
    if (isVaListType(clean_qt) or isSimdVectorTypedef(clean_qt)) return false;
    if (isSpanType(dqt) or isCheckedNumericType(dqt) or isStdArrayType(dqt) or
        isStlVectorType(dqt) or isAnyStlStringType(dqt) or isStlWStringViewType(dqt) or isStrictNumericType(dqt) or isSmartPtrType(dqt))
    {
        return true;
    }
    if (std.mem.find(u8, qt, "__unwrap_ref_decay_t") != null or
        std.mem.find(u8, qt, "tuple_element<") != null)
    {
        return true;
    }
    if (isStlTupleType(dqt) or isStlPairType(dqt)) {
        const clean = stripTypeQualifiers(qt);
        if (std.mem.startsWith(u8, clean, "tuple<") or std.mem.startsWith(u8, clean, "pair<")) {
            return true;
        }
    }
    return false;
}

const FixedByteArrayInfo = struct {
    len: usize,
    is_signed: bool,
};

/// If `qt` is a fixed-size C byte array (`const char[N]`, `uint8_t[N]`,
/// `signed char[N]`, `int8_t[N]`), returns its compile-time length `N` and signedness.
fn extractFixedByteArrayInfo(qt: []const u8) ?FixedByteArrayInfo {
    if (isReferenceType(qt) or isPointerType(qt)) return null;
    const clean = stripTypeQualifiers(qt);
    if (!std.mem.endsWith(u8, clean, "]")) return null;
    const lbrack = std.mem.findScalarLast(u8, clean, '[') orelse return null;
    const elem_s = std.mem.trim(u8, clean[0..lbrack], " ");
    const len_s = std.mem.trim(u8, clean[lbrack + 1 .. clean.len - 1], " ");
    const is_unsigned = std.mem.eql(u8, elem_s, "char") or
        std.mem.eql(u8, elem_s, "unsigned char") or
        std.mem.eql(u8, elem_s, "uint8_t");
    const is_signed = std.mem.eql(u8, elem_s, "signed char") or
        std.mem.eql(u8, elem_s, "int8_t");
    if (!is_unsigned and !is_signed) return null;
    const n = std.fmt.parseInt(usize, len_s, 10) catch return null;
    return .{ .len = n, .is_signed = is_signed };
}

/// If `qt` is a fixed-size C/C++ wide character array (`const wchar_t[N]` / `wchar_t[N]`),
/// returns its compile-time length `N`.
fn extractFixedWCharArrayLen(qt: []const u8) ?usize {
    if (isReferenceType(qt) or isPointerType(qt)) return null;
    const clean = stripTypeQualifiers(qt);
    if (!std.mem.endsWith(u8, clean, "]")) return null;
    const lbrack = std.mem.findScalarLast(u8, clean, '[') orelse return null;
    const elem_s = std.mem.trim(u8, clean[0..lbrack], " ");
    if (!std.mem.eql(u8, elem_s, "wchar_t")) return null;
    const len_s = std.mem.trim(u8, clean[lbrack + 1 .. clean.len - 1], " ");
    return std.fmt.parseInt(usize, len_s, 10) catch null;
}

/// Returns true when `node` is a wide `StringLiteral` (`L"..."` or `wchar_t[N]`).
fn isWideStringLiteral(node: std.json.Value) bool {
    if (!std.mem.eql(u8, ClangAst.getKind(node), "StringLiteral")) return false;
    const raw_s = ClangAst.getStr(node, "value") orelse "";
    if (std.mem.startsWith(u8, raw_s, "L\"")) return true;
    const qt = ClangAst.getQualType(node);
    return std.mem.find(u8, qt, "wchar_t") != null;
}

/// Decodes a Clang JSON wide string literal (`L"..."`) into a flat slice of
/// Unicode codepoints (`u32`).
///
/// Handles all Clang AST dump escape forms:
/// - Adjacent string boundaries `""` emitted by Clang immediately after `\x...`
///   when the next character is a hex digit (e.g. `L"\x3B1""a"` for `L"αa"`).
/// - Variable-length `\xHHHH...` hex escapes (up to 8 hex digits), `\uXXXX`,
///   `\UXXXXXXXX`, 1–3 digit octal `\ooo` (used by Clang for Latin-1 like `\351` = `é`),
///   and standard C escapes (`\n`, `\r`, `\t`, `\a`, `\b`, `\f`, `\v`, `\\`, `\"`, `\'`, `\?`).
/// - Raw UTF-8 multibyte sequences if present in synthetic JSON.
fn decodeWideStringLiteral(arena: Allocator, raw_c_quoted: []const u8) ![]const u32 {
    var raw = raw_c_quoted;
    if (raw.len >= 2 and (raw[0] == 'L' or raw[0] == 'u' or raw[0] == 'U') and raw[1] == '"') {
        raw = raw[1..];
    }
    if (raw.len < 2 or raw[0] != '"' or raw[raw.len - 1] != '"') {
        return &.{};
    }
    const s = raw[1 .. raw.len - 1];
    var cps: std.ArrayList(u32) = .empty;
    var i: usize = 0;
    while (i < s.len) {
        // Clang splits wide literals with `""` after `\x...` before a hex digit.
        if (s[i] == '"' and i + 1 < s.len and s[i + 1] == '"') {
            i += 2;
            continue;
        }
        if (s[i] == '\\' and i + 1 < s.len) {
            i += 1;
            const esc = s[i];
            if (esc == 'x') {
                // C/C++ `\x` escapes consume ALL contiguous hex digits (including
                // leading zeros like `L"\x0000000041"`), wrapping modulo 2^32.
                i += 1;
                var acc: u32 = 0;
                while (i < s.len and std.ascii.isHex(s[i])) : (i += 1) {
                    const ch = s[i];
                    const d: u32 = if (ch >= '0' and ch <= '9')
                        ch - '0'
                    else if (ch >= 'a' and ch <= 'f')
                        ch - 'a' + 10
                    else
                        ch - 'A' + 10;
                    acc = (acc *% 16) | d;
                }
                try cps.append(arena, acc);
            } else if (esc == 'u' or esc == 'U') {
                const max_digits: usize = if (esc == 'u') 4 else 8;
                i += 1;
                var acc: u32 = 0;
                var digits: usize = 0;
                while (i < s.len and digits < max_digits and std.ascii.isHex(s[i])) : ({
                    i += 1;
                    digits += 1;
                }) {
                    const ch = s[i];
                    const d: u32 = if (ch >= '0' and ch <= '9')
                        ch - '0'
                    else if (ch >= 'a' and ch <= 'f')
                        ch - 'a' + 10
                    else
                        ch - 'A' + 10;
                    acc = (acc << 4) | d;
                }
                try cps.append(arena, acc);
            } else if (esc >= '0' and esc <= '7') {
                var acc: u32 = 0;
                var digits: usize = 0;
                while (i < s.len and digits < 3 and s[i] >= '0' and s[i] <= '7') : ({
                    i += 1;
                    digits += 1;
                }) {
                    acc = acc * 8 + (s[i] - '0');
                }
                try cps.append(arena, acc);
            } else {
                i += 1;
                const cp: u32 = switch (esc) {
                    'n' => '\n',
                    'r' => '\r',
                    't' => '\t',
                    '\\' => '\\',
                    '"' => '"',
                    '\'' => '\'',
                    '?' => '?',
                    'a' => 0x07,
                    'b' => 0x08,
                    'f' => 0x0c,
                    'v' => 0x0b,
                    else => esc,
                };
                try cps.append(arena, cp);
            }
        } else if (s[i] >= 0x80) {
            const seq_len = std.unicode.utf8ByteSequenceLength(s[i]) catch 1;
            if (seq_len > 1 and i + seq_len <= s.len) {
                if (std.unicode.utf8Decode(s[i .. i + seq_len])) |cp| {
                    try cps.append(arena, @as(u32, cp));
                    i += seq_len;
                    continue;
                } else |_| {}
            }
            try cps.append(arena, s[i]);
            i += 1;
        } else {
            try cps.append(arena, s[i]);
            i += 1;
        }
    }
    return try cps.toOwnedSlice(arena);
}

/// Formats decoded wide-string codepoints as either:
/// - A NUL-terminated pointer literal `&[_:0]i32{ 'h', 'i', 0xe9 }` (`fixed_len == null`),
///   which coerces cleanly to `?[*:0]const i32`, `[*:0]const i32`, `[*]const i32`, and `[]const i32`.
/// - A fixed-size zero-padded array literal `[_]i32{ 'h', 'i', 0xe9, 0 }` (`fixed_len == N`)
///   for `const wchar_t arr[N] = L"...";` initializers.
fn formatWideCodepoints(arena: Allocator, cps: []const u32, fixed_len: ?usize) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    if (fixed_len == null) {
        if (cps.len == 0) return "&[_:0]i32{}";
        try out.appendSlice(arena, "&[_:0]i32{ ");
    } else {
        if (fixed_len.? == 0) return "[_]i32{}";
        try out.appendSlice(arena, "[_]i32{ ");
    }

    const total = fixed_len orelse cps.len;
    for (0..total) |idx| {
        if (idx > 0) try out.appendSlice(arena, ", ");
        const cp: u32 = if (idx < cps.len) cps[idx] else 0;
        switch (cp) {
            0 => try out.append(arena, '0'),
            '\n' => try out.appendSlice(arena, "'\\n'"),
            '\r' => try out.appendSlice(arena, "'\\r'"),
            '\t' => try out.appendSlice(arena, "'\\t'"),
            '\'' => try out.appendSlice(arena, "'\\''"),
            '\\' => try out.appendSlice(arena, "'\\\\'"),
            else => {
                if (cp >= 0x20 and cp <= 0x7e) {
                    try out.append(arena, '\'');
                    try out.append(arena, @intCast(cp));
                    try out.append(arena, '\'');
                } else if (cp <= 0x7fff_ffff) {
                    const hex = try std.fmt.allocPrint(arena, "0x{x}", .{cp});
                    try out.appendSlice(arena, hex);
                } else {
                    const cast = try std.fmt.allocPrint(arena, "@as(i32, @bitCast(@as(u32, 0x{x})))", .{cp});
                    try out.appendSlice(arena, cast);
                }
            },
        }
    }
    try out.appendSlice(arena, " }");
    return try out.toOwnedSlice(arena);
}

/// Extracts the constant integer text from an `EnumConstantDecl` initializer,
/// unwrapping Clang's `ImplicitCastExpr` -> `ConstantExpr` wrapper chain.
fn extractConstantExprValue(node: std.json.Value) ?[]const u8 {
    var cur = node;
    while (true) {
        const k = ClangAst.getKind(cur);
        if (std.mem.eql(u8, k, "ConstantExpr")) {
            if (ClangAst.getStr(cur, "value")) |v| return v;
        }
        if (std.mem.eql(u8, k, "ImplicitCastExpr") or std.mem.eql(u8, k, "ParenExpr")) {
            const inner = ClangAst.getInner(cur);
            if (inner.len > 0) {
                cur = inner[0];
                continue;
            }
        }
        return ClangAst.getStr(cur, "value");
    }
}

/// Returns true when `qt` denotes an anonymous C/C++ enum type produced by
/// Clang (either file-scope `(unnamed enum at ...)` or namespace/record-scoped
/// `ns::(unnamed enum at ...)` / `(anonymous enum at ...)`).
fn isAnonymousEnumQualType(qt: []const u8) bool {
    return std.mem.find(u8, qt, "(unnamed enum") != null or
        std.mem.find(u8, qt, "(anonymous enum") != null;
}

/// Returns true for empty statements (`NullStmt`) and C++17 `[[fallthrough]];`
/// `AttributedStmt` wrappers around a `NullStmt`, so empty stacked cases like
/// `case 1: [[fallthrough]]; case 2: ...` coalesce into one Zig switch prong.
fn isEmptyOrFallthroughStmt(node: std.json.Value) bool {
    const k = ClangAst.getKind(node);
    if (std.mem.eql(u8, k, "NullStmt")) return true;
    if (std.mem.eql(u8, k, "AttributedStmt")) {
        for (ClangAst.getInner(node)) |c| {
            const ck = ClangAst.getKind(c);
            if (std.mem.endsWith(u8, ck, "Attr")) continue;
            if (!isEmptyOrFallthroughStmt(c)) return false;
        }
        return true;
    }
    return false;
}

/// Strips trailing C/C++ fixed-size array brackets (`T[N]`, `T[M][N]`) so
/// C-ABI and owned-field checks inspect the underlying element type `T`.
fn stripFixedArrayDims(qt: []const u8) []const u8 {
    var s = std.mem.trim(u8, qt, " \t");
    while (std.mem.endsWith(u8, s, "]")) {
        const lbrack = std.mem.findScalarLast(u8, s, '[') orelse break;
        s = std.mem.trimEnd(u8, s[0..lbrack], " \t");
    }
    return s;
}

/// Returns true when a statement unconditionally terminates control flow
/// (`return`, `break`, `continue`, `throw`, exhaustive `if/else` where both
/// branches terminate, or `AttributedStmt` wrapping a terminating statement),
/// so a switch arm ending with it never emits unreachable `continue :sw_loop`.
fn stmtAlwaysTerminates(node: std.json.Value) bool {
    const k = ClangAst.getKind(node);
    if (std.mem.eql(u8, k, "ReturnStmt") or
        std.mem.eql(u8, k, "BreakStmt") or
        std.mem.eql(u8, k, "ContinueStmt") or
        std.mem.eql(u8, k, "CXXThrowExpr"))
    {
        return true;
    }
    if (std.mem.eql(u8, k, "CompoundStmt")) {
        const inner = ClangAst.getInner(node);
        if (inner.len > 0) return stmtAlwaysTerminates(inner[inner.len - 1]);
    }
    if (std.mem.eql(u8, k, "ExprWithCleanups")) {
        const inner = ClangAst.getInner(node);
        if (inner.len > 0) return stmtAlwaysTerminates(inner[0]);
    }
    if (std.mem.eql(u8, k, "AttributedStmt")) {
        for (ClangAst.getInner(node)) |c| {
            const ck = ClangAst.getKind(c);
            if (!std.mem.endsWith(u8, ck, "Attr")) {
                return stmtAlwaysTerminates(c);
            }
        }
    }
    if (std.mem.eql(u8, k, "IfStmt")) {
        const inner = ClangAst.getInner(node);
        // When `hasElse` is set (or synthetic 3-child `IfStmt` without init/var),
        // Clang places `then` and `else` as the last two children regardless of
        // optional C++17 `hasInit` / `hasVar` leading children.
        const has_else = ClangAst.getBool(node, "hasElse") or
            (!ClangAst.getBool(node, "hasInit") and !ClangAst.getBool(node, "hasVar") and inner.len == 3);
        if (has_else and inner.len >= 3) {
            return stmtAlwaysTerminates(inner[inner.len - 2]) and
                stmtAlwaysTerminates(inner[inner.len - 1]);
        }
    }
    return false;
}

/// Returns true if `node` contains a `BreakStmt` targeting the enclosing `switch`
/// (stopping recursion at nested loops, nested switches, lambdas, or inner decls
/// where `break;` targets the inner construct instead).
fn stmtContainsSwitchBreak(node: std.json.Value) bool {
    const kind = ClangAst.getKind(node);
    if (std.mem.eql(u8, kind, "BreakStmt")) return true;
    if (std.mem.eql(u8, kind, "WhileStmt") or
        std.mem.eql(u8, kind, "ForStmt") or
        std.mem.eql(u8, kind, "DoStmt") or
        std.mem.eql(u8, kind, "CXXForRangeStmt") or
        std.mem.eql(u8, kind, "SwitchStmt") or
        std.mem.eql(u8, kind, "LambdaExpr") or
        std.mem.eql(u8, kind, "FunctionDecl") or
        std.mem.eql(u8, kind, "CXXRecordDecl"))
    {
        return false;
    }
    for (ClangAst.getInner(node)) |child| {
        if (stmtContainsSwitchBreak(child)) return true;
    }
    return false;
}

const ReencodedZigString = struct {
    zig_quoted: []const u8,
    byte_len: usize,
};

/// Decodes Clang's C/C++ JSON string literal (converting C octal `\000`–`\377`,
/// `\a`, `\b`, `\f`, `\v`, `\?`, `\'`, and `\xHH` escapes that Zig rejects) into
/// a 100%-valid Zig string literal and returns its exact decoded byte length.
fn reencodeCStringLiteralForZig(arena: Allocator, raw_c_quoted: []const u8) !ReencodedZigString {
    var raw = raw_c_quoted;
    if (std.mem.startsWith(u8, raw, "u8\"")) {
        raw = raw[2..];
    } else if (raw.len >= 2 and (raw[0] == 'L' or raw[0] == 'u' or raw[0] == 'U') and raw[1] == '"') {
        raw = raw[1..];
    }
    if (raw.len < 2 or raw[0] != '"' or raw[raw.len - 1] != '"') {
        return .{ .zig_quoted = "\"\"", .byte_len = 0 };
    }
    const s = raw[1 .. raw.len - 1];
    var out: std.ArrayList(u8) = .empty;
    try out.append(arena, '"');
    var byte_len: usize = 0;
    var i: usize = 0;
    const hex_chars = "0123456789abcdef";
    while (i < s.len) {
        var byte_val: u8 = undefined;
        if (s[i] == '\\' and i + 1 < s.len) {
            i += 1;
            const esc = s[i];
            if (esc == 'x') {
                i += 1;
                var acc: u16 = 0;
                var digits: usize = 0;
                while (i < s.len and digits < 2 and std.ascii.isHex(s[i])) : ({
                    i += 1;
                    digits += 1;
                }) {
                    const ch = s[i];
                    const d: u16 = if (ch >= '0' and ch <= '9')
                        ch - '0'
                    else if (ch >= 'a' and ch <= 'f')
                        ch - 'a' + 10
                    else
                        ch - 'A' + 10;
                    acc = acc * 16 + d;
                }
                byte_val = @truncate(acc);
            } else if (esc >= '0' and esc <= '7') {
                var acc: u16 = 0;
                var digits: usize = 0;
                while (i < s.len and digits < 3 and s[i] >= '0' and s[i] <= '7') : ({
                    i += 1;
                    digits += 1;
                }) {
                    acc = acc * 8 + (s[i] - '0');
                }
                byte_val = @truncate(acc);
            } else {
                i += 1;
                byte_val = switch (esc) {
                    'n' => '\n',
                    'r' => '\r',
                    't' => '\t',
                    '\\' => '\\',
                    '"' => '"',
                    '\'' => '\'',
                    '?' => '?',
                    'a' => 0x07,
                    'b' => 0x08,
                    'f' => 0x0c,
                    'v' => 0x0b,
                    else => esc,
                };
            }
        } else {
            byte_val = s[i];
            i += 1;
        }
        byte_len += 1;
        switch (byte_val) {
            '\n' => try out.appendSlice(arena, "\\n"),
            '\r' => try out.appendSlice(arena, "\\r"),
            '\t' => try out.appendSlice(arena, "\\t"),
            '\\' => try out.appendSlice(arena, "\\\\"),
            '"' => try out.appendSlice(arena, "\\\""),
            else => {
                if (byte_val >= 0x20 and byte_val <= 0x7e) {
                    try out.append(arena, byte_val);
                } else {
                    try out.appendSlice(arena, &.{ '\\', 'x', hex_chars[byte_val >> 4], hex_chars[byte_val & 0x0f] });
                }
            },
        }
    }
    try out.append(arena, '"');
    return .{ .zig_quoted = try out.toOwnedSlice(arena), .byte_len = byte_len };
}

/// If `expr` is a `std::move(arg)` call (possibly wrapped in casts/parens), returns `arg`.
fn extractStdMoveArg(expr: std.json.Value) ?std.json.Value {
    const u = unwrapCastsAndParens(expr);
    if (!std.mem.eql(u8, ClangAst.getKind(u), "CallExpr")) return null;
    const inner = ClangAst.getInner(u);
    if (inner.len != 2) return null;
    const cname = findCalleeName(inner[0]) orelse return null;
    if (std.mem.eql(u8, cname, "move")) return inner[1];
    return null;
}

/// Returns true when `expr` denotes a C++ lvalue (copy source rather than prvalue/xvalue).
fn isLvalueExpr(expr: std.json.Value) bool {
    const vc = ClangAst.getStr(expr, "valueCategory") orelse "";
    if (std.mem.eql(u8, vc, "lvalue")) return true;
    const u = unwrapCastsAndParens(expr);
    const uvc = ClangAst.getStr(u, "valueCategory") orelse "";
    return std.mem.eql(u8, uvc, "lvalue");
}

/// Returns true when a `CallExpr` / `CXXMemberCallExpr` invokes a function whose
/// C++ return type is a reference (`T&` / `T (&)[N]`), so the Zig call already
/// yields a pointer (`*T` / `*[N]T`).
fn isCallReturningRef(expr: std.json.Value) bool {
    const u = unwrapCastsAndParens(expr);
    const k = ClangAst.getKind(u);
    if (!std.mem.eql(u8, k, "CallExpr") and !std.mem.eql(u8, k, "CXXMemberCallExpr")) return false;
    const inner = ClangAst.getInner(u);
    if (inner.len == 0) return false;
    const callee_u = unwrapCastsAndParens(inner[0]);
    const cqt = ClangAst.getQualType(callee_u);
    if (cqt.len > 0 and isReferenceType(extractReturnType(cqt))) return true;
    if (ClangAst.getRefDecl(callee_u)) |rd| {
        const rqt = ClangAst.getQualType(rd);
        if (rqt.len > 0 and isReferenceType(extractReturnType(rqt))) return true;
    }
    return false;
}

/// Distinguishes a 4th iterator/pointer argument (`std::equal(b1, e1, b2, e2)`)
/// from a 4th binary predicate (`std::equal(b1, e1, b2, pred)`).
fn isIteratorOrPtrExpr(expr: std.json.Value) bool {
    if (extractBeginEndTarget(expr) != null) return true;
    const u = unwrapCastsAndParens(expr);
    if (std.mem.eql(u8, ClangAst.getKind(u), "LambdaExpr")) return false;
    const dqt = ClangAst.getDesugaredQualType(expr);
    const qt = ClangAst.getQualType(expr);
    // Function pointers (`bool (*)(int, int)`) are predicates, NOT iterators!
    if (std.mem.find(u8, dqt, "(*)") != null or std.mem.find(u8, qt, "(*)") != null) return false;
    if (isPointerType(dqt) or isPointerType(qt)) return true;
    if (std.mem.find(u8, dqt, "iter") != null or std.mem.find(u8, qt, "iter") != null) return true;
    return false;
}

fn isConstCharPtrType(qt: []const u8) bool {
    const t = std.mem.trim(u8, qt, " \t");
    return std.mem.eql(u8, t, "const char *") or std.mem.eql(u8, t, "const char *const") or std.mem.eql(u8, t, "const char * const");
}

/// Returns true when `qt` is `const wchar_t *` (which lowers to `?[*:0]const i32`).
fn isConstWCharPtrType(qt: []const u8) bool {
    const t = std.mem.trim(u8, qt, " \t");
    return std.mem.eql(u8, t, "const wchar_t *") or std.mem.eql(u8, t, "const wchar_t *const") or std.mem.eql(u8, t, "const wchar_t * const");
}

fn isPtrArithExpr(expr: std.json.Value) bool {
    const u = unwrapCastsAndParens(expr);
    if (!std.mem.eql(u8, ClangAst.getKind(u), "BinaryOperator")) return false;
    const op = ClangAst.getStr(u, "opcode") orelse "";
    return (std.mem.eql(u8, op, "+") or std.mem.eql(u8, op, "-")) and isPointerType(ClangAst.getDesugaredQualType(u));
}

fn getBindingQualType(binding: std.json.Value) []const u8 {
    for (ClangAst.getInner(binding)) |c| {
        const qt = ClangAst.getQualType(c);
        if (qt.len > 0) return qt;
    }
    return "";
}

fn getBindingDesugaredQualType(binding: std.json.Value) []const u8 {
    for (ClangAst.getInner(binding)) |c| {
        const dqt = ClangAst.getDesugaredQualType(c);
        if (dqt.len > 0) return dqt;
    }
    return "";
}

/// Returns the struct field name accessed by a struct `BindingDecl` (whose child
/// expression is a `MemberExpr`), or `null` for tuple/pair/array bindings.
fn findBindingMemberFieldName(binding: std.json.Value) ?[]const u8 {
    for (ClangAst.getInner(binding)) |c| {
        if (std.mem.eql(u8, ClangAst.getKind(c), "MemberExpr")) {
            return ClangAst.getStr(c, "name");
        }
    }
    return null;
}

/// Extracts the compile-time tuple index `I` from Clang's `std::get<I>` type
/// string (e.g. `"typename tuple_element<1UL, tuple<int, int, int>>::type"`).
fn extractTupleGetIndex(qt: []const u8) ?usize {
    const marker = "tuple_element<";
    const pos = std.mem.find(u8, qt, marker) orelse return null;
    const rest = std.mem.trimStart(u8, qt[pos + marker.len ..], " ");
    var end_digits: usize = 0;
    while (end_digits < rest.len and std.ascii.isDigit(rest[end_digits])) : (end_digits += 1) {}
    if (end_digits == 0) return null;
    return std.fmt.parseInt(usize, rest[0..end_digits], 10) catch null;
}

const BeginEndTarget = struct {
    target: std.json.Value,
    is_end: bool,
};

/// Recognizes `std::begin(x)` / `std::cbegin(x)` / `std::end(x)` / `std::cend(x)`
/// and member `x.begin()` / `x.cbegin()` / `x.end()` / `x.cend()`.
fn extractBeginEndTarget(expr: std.json.Value) ?BeginEndTarget {
    const u = unwrapCastsAndParens(expr);
    const kind = ClangAst.getKind(u);
    const inner = ClangAst.getInner(u);
    if (std.mem.eql(u8, kind, "CallExpr") and inner.len == 2) {
        const cname = findCalleeName(inner[0]) orelse return null;
        if (std.mem.eql(u8, cname, "begin") or std.mem.eql(u8, cname, "cbegin")) {
            return .{ .target = inner[1], .is_end = false };
        }
        if (std.mem.eql(u8, cname, "end") or std.mem.eql(u8, cname, "cend")) {
            return .{ .target = inner[1], .is_end = true };
        }
    } else if (std.mem.eql(u8, kind, "CXXMemberCallExpr") and inner.len == 1) {
        if (std.mem.eql(u8, ClangAst.getKind(inner[0]), "MemberExpr")) {
            const mname = ClangAst.getStr(inner[0], "name") orelse return null;
            const min = ClangAst.getInner(inner[0]);
            if (min.len == 1) {
                if (std.mem.eql(u8, mname, "begin") or std.mem.eql(u8, mname, "cbegin")) {
                    return .{ .target = min[0], .is_end = false };
                }
                if (std.mem.eql(u8, mname, "end") or std.mem.eql(u8, mname, "cend")) {
                    return .{ .target = min[0], .is_end = true };
                }
            }
        }
    }
    return null;
}

/// Returns true when two expressions refer to the same simple variable or member
/// (used to pair `std::begin(x), std::end(x)` and `ptr, ptr + n`).
fn sameSimpleTarget(a: std.json.Value, b: std.json.Value) bool {
    const au = unwrapArrayToPointerDecay(unwrapCastsAndParens(a));
    const bu = unwrapArrayToPointerDecay(unwrapCastsAndParens(b));
    const ak = ClangAst.getKind(au);
    const bk = ClangAst.getKind(bu);
    if (!std.mem.eql(u8, ak, bk)) return false;
    if (std.mem.eql(u8, ak, "DeclRefExpr")) {
        const ra = ClangAst.getRefDecl(au) orelse return false;
        const rb = ClangAst.getRefDecl(bu) orelse return false;
        const ia = ClangAst.getId(ra);
        const ib = ClangAst.getId(rb);
        return ia.len > 0 and std.mem.eql(u8, ia, ib);
    }
    if (std.mem.eql(u8, ak, "MemberExpr")) {
        const ma = ClangAst.getReferencedMemberDeclId(au) orelse return false;
        const mb = ClangAst.getReferencedMemberDeclId(bu) orelse return false;
        if (!std.mem.eql(u8, ma, mb)) return false;
        const ain = ClangAst.getInner(au);
        const bin = ClangAst.getInner(bu);
        if (ain.len != 1 or bin.len != 1) return false;
        return sameSimpleTarget(ain[0], bin[0]);
    }
    if (std.mem.eql(u8, ak, "CXXThisExpr")) return true;
    return false;
}

fn findInitListInStdInitList(node: std.json.Value) ?std.json.Value {
    if (std.mem.eql(u8, ClangAst.getKind(node), "InitListExpr")) return node;
    for (ClangAst.getInner(node)) |c| {
        if (findInitListInStdInitList(c)) |found| return found;
    }
    return null;
}

fn isIntegralCppType(qt: []const u8) bool {
    if (isPointerType(qt) or isReferenceType(qt)) return false;
    var clean = std.mem.trim(u8, qt, " \t");
    if (std.mem.startsWith(u8, clean, "const ")) clean = std.mem.trimStart(u8, clean["const ".len..], " ");
    if (std.mem.endsWith(u8, clean, " const")) clean = std.mem.trimEnd(u8, clean[0 .. clean.len - " const".len], " ");
    return std.mem.eql(u8, clean, "int") or
        std.mem.eql(u8, clean, "unsigned int") or
        std.mem.eql(u8, clean, "long") or
        std.mem.eql(u8, clean, "unsigned long") or
        std.mem.eql(u8, clean, "long long") or
        std.mem.eql(u8, clean, "unsigned long long") or
        std.mem.eql(u8, clean, "short") or
        std.mem.eql(u8, clean, "unsigned short") or
        std.mem.eql(u8, clean, "char") or
        std.mem.eql(u8, clean, "signed char") or
        std.mem.eql(u8, clean, "unsigned char") or
        std.mem.eql(u8, clean, "wchar_t") or
        std.mem.eql(u8, clean, "char8_t") or
        std.mem.eql(u8, clean, "char16_t") or
        std.mem.eql(u8, clean, "char32_t") or
        std.mem.eql(u8, clean, "size_t") or
        std.mem.eql(u8, clean, "ptrdiff_t") or
        std.mem.eql(u8, clean, "int8_t") or
        std.mem.eql(u8, clean, "uint8_t") or
        std.mem.eql(u8, clean, "int16_t") or
        std.mem.eql(u8, clean, "uint16_t") or
        std.mem.eql(u8, clean, "int32_t") or
        std.mem.eql(u8, clean, "uint32_t") or
        std.mem.eql(u8, clean, "int64_t") or
        std.mem.eql(u8, clean, "uint64_t");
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

/// Unwraps parentheses, temporaries, and transparent value/decay casts
/// (`ImplicitCastExpr` and explicit `CXXStaticCastExpr`/`CStyleCastExpr`/
/// `CXXFunctionalCastExpr` whose `castKind` is `ArrayToPointerDecay`, `NoOp`,
/// or `LValueToRValue`), matching what `emitExplicitCast`/`emitImplicitCast`
/// pass through without emitting a cast wrapper.
fn unwrapArrayToPointerDecay(node: std.json.Value) std.json.Value {
    var cur = node;
    while (true) {
        const k = ClangAst.getKind(cur);
        const inner = ClangAst.getInner(cur);
        if (inner.len == 0) return cur;
        if (std.mem.eql(u8, k, "ParenExpr") or
            std.mem.eql(u8, k, "ExprWithCleanups") or
            std.mem.eql(u8, k, "MaterializeTemporaryExpr"))
        {
            cur = inner[0];
            continue;
        }
        if (std.mem.eql(u8, k, "ImplicitCastExpr") or
            std.mem.eql(u8, k, "CXXStaticCastExpr") or
            std.mem.eql(u8, k, "CStyleCastExpr") or
            std.mem.eql(u8, k, "CXXFunctionalCastExpr"))
        {
            const ck = ClangAst.getStr(cur, "castKind") orelse "";
            if (std.mem.eql(u8, ck, "ArrayToPointerDecay") or
                std.mem.eql(u8, ck, "NoOp") or
                std.mem.eql(u8, ck, "LValueToRValue"))
            {
                cur = inner[0];
                continue;
            }
        }
        return cur;
    }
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
    // Strip qualifiers (`const`, `struct`, `union`, `class`, `&`) and compare with constructed type.
    const p = stripTypeQualifiers(params);
    const clean_constructed = stripTypeQualifiers(constructed_qt);
    const base_name = if (std.mem.findLast(u8, clean_constructed, "::")) |sep|
        clean_constructed[sep + 2 ..]
    else
        clean_constructed;
    return std.mem.eql(u8, p, clean_constructed) or std.mem.eql(u8, p, base_name);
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
    if (std.mem.eql(u8, ClangAst.getKind(u), "UnresolvedLookupExpr")) {
        return ClangAst.getStr(u, "name");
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
    // Escape Zig built-in primitive type names (`i1`, `i2`, `u8`, `f32`, `bool`,
    // `void`, `usize`, `isize`, etc.) so C++ params like `int* i1, int* i2`
    // never trigger Zig's `error: name shadows primitive 'i1'`.
    if (isZigPrimitiveTypeName(name)) {
        return try arena.print("@\"{s}\"", .{name});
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

/// Extracts the inner template argument text `<...>` from smart pointer types
/// (`std::unique_ptr<T>`, `pdfium::UnownedPtr<T>`, `UnownedPtr<T>`,
/// `pdfium::RetainPtr<T>`, `RetainPtr<T>`).
fn extractSmartPtrInner(stripped: []const u8) ?[]const u8 {
    const prefixes = [_][]const u8{
        "std::unique_ptr<",
        "std::shared_ptr<",
        "std::weak_ptr<",
        "unique_ptr<",
        "shared_ptr<",
        "pdfium::UnownedPtr<",
        "fxcrt::UnownedPtr<",
        "UnownedPtr<",
        "pdfium::RetainPtr<",
        "fxcrt::RetainPtr<",
        "RetainPtr<",
    };
    for (prefixes) |pfx| {
        if (std.mem.startsWith(u8, stripped, pfx) and std.mem.endsWith(u8, stripped, ">")) {
            return stripped[pfx.len .. stripped.len - 1];
        }
    }
    return null;
}

/// Returns true if `qt` is a smart pointer type lifted to Zig `?*T` / `?*const T`.
fn isSmartPtrType(qt: []const u8) bool {
    const clean = stripTypeQualifiers(qt);
    return extractSmartPtrInner(clean) != null;
}

/// Returns true for local project headers whose types/functions are purely
/// lifted into native Zig idioms (spans, safe math, byteorder, DataVector,
/// smart pointers, CHECK macros) and therefore must NEVER be auto-imported.
pub fn isLiftedVocabularyHeader(path: []const u8) bool {
    const base = std.fs.path.basename(path);
    const skip_exact = [_][]const u8{
        "span.h",
        "raw_span.h",
        "span_util.h",
        "fx_safe_types.h",
        "byteorder.h",
        "data_vector.h",
        "stl_util.h",
        "compiler_specific.h",
        "unowned_ptr.h",
        "retain_ptr.h",
        "ptr_util.h",
        "notreached.h",
        "safe_math.h",
        "safe_math_shared_impl.h",
        "safe_math_clang_gcc_impl.h",
        "checked_math.h",
        "checked_math_impl.h",
        "clamped_math.h",
        "clamped_math_impl.h",
        "safe_conversions.h",
        "safe_conversions_impl.h",
    };
    for (skip_exact) |s| {
        if (std.mem.eql(u8, base, s)) return true;
    }
    if (std.mem.startsWith(u8, base, "check") and std.mem.endsWith(u8, base, ".h")) return true;
    return false;
}

/// Normalizes a POSIX path by collapsing duplicate slashes, `.` segments, and
/// `..` segments cleanly (preserving leading `/` for absolute paths).
/// Used by both `computeRelativeZigImportPath` and `main.zig` to prevent path
/// traversal outside `--out-dir` and keep relative-import math in one coordinate space.
pub fn normalizePosixPath(arena: Allocator, raw: []const u8) ![]const u8 {
    const is_abs = raw.len > 0 and raw[0] == '/';
    var segs: std.ArrayList([]const u8) = .empty;
    var it = std.mem.splitScalar(u8, raw, '/');
    while (it.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".")) continue;
        if (std.mem.eql(u8, seg, "..")) {
            if (segs.items.len > 0 and !std.mem.eql(u8, segs.items[segs.items.len - 1], "..")) {
                _ = segs.pop();
            } else if (!is_abs) {
                try segs.append(arena, "..");
            }
            continue;
        }
        try segs.append(arena, seg);
    }
    var buf: std.ArrayList(u8) = .empty;
    if (is_abs) try buf.append(arena, '/');
    for (segs.items, 0..) |seg, idx| {
        if (idx > 0) try buf.append(arena, '/');
        try buf.appendSlice(arena, seg);
    }
    if (buf.items.len == 0) return if (is_abs) "/" else ".";
    return try buf.toOwnedSlice(arena);
}

/// Computes the normalized destination `.zig` path corresponding to `header_file`
/// under `project_root` / `out_dir`, matching `main.zig`'s output layout.
pub fn computeTargetZigPath(
    arena: Allocator,
    header_file: []const u8,
    project_root: ?[]const u8,
    out_dir: ?[]const u8,
) ![]const u8 {
    const norm_hdr = try normalizePosixPath(arena, header_file);
    const ext = std.fs.path.extension(norm_hdr);
    const stem_path = norm_hdr[0 .. norm_hdr.len - ext.len];

    if (project_root) |pr| {
        const norm_root = try normalizePosixPath(arena, pr);
        const under_root = std.mem.startsWith(u8, stem_path, norm_root) and
            ((norm_root.len == 1 and norm_root[0] == '/') or
                (stem_path.len > norm_root.len and stem_path[norm_root.len] == '/'));
        if (under_root) {
            const rel_stem = if (norm_root.len == 1 and norm_root[0] == '/')
                stem_path[1..]
            else
                stem_path[norm_root.len + 1 ..];
            if (out_dir) |od| {
                const norm_od = try normalizePosixPath(arena, od);
                return try normalizePosixPath(arena, try std.fmt.allocPrint(arena, "{s}/{s}.zig", .{ norm_od, rel_stem }));
            }
            return try normalizePosixPath(arena, try std.fmt.allocPrint(arena, "{s}/{s}.zig", .{ norm_root, rel_stem }));
        }
    }

    if (out_dir) |od| {
        const norm_od = try normalizePosixPath(arena, od);
        const base = std.fs.path.basename(stem_path);
        return try normalizePosixPath(arena, try std.fmt.allocPrint(arena, "{s}/{s}.zig", .{ norm_od, base }));
    }

    return try std.fmt.allocPrint(arena, "{s}.zig", .{stem_path});
}

/// Computes the relative POSIX `.zig` import path from `output_file` to the
/// translated module corresponding to `header_file`.
///
/// How it works:
/// Normalizes all paths into a shared coordinate space via `computeTargetZigPath`
/// (handling flat `out_dir` without `project_root`, `project_root` without
/// `out_dir`, and mirrored `project_root` -> `out_dir`), then computes a clean
/// POSIX relative path from `dirname(output_file)` to that target.
pub fn computeRelativeZigImportPath(
    arena: Allocator,
    header_file: []const u8,
    project_root: ?[]const u8,
    out_dir: ?[]const u8,
    output_file: ?[]const u8,
) ![]const u8 {
    const header_zig = try computeTargetZigPath(arena, header_file, project_root, out_dir);
    const out_f = output_file orelse return header_zig;
    const norm_out = try normalizePosixPath(arena, out_f);
    const from_dir = std.fs.path.dirname(norm_out) orelse ".";
    return try std.fs.path.relativePosix(arena, "/", from_dir, header_zig);
}

/// Unwraps transparent statement wrappers (`ExprWithCleanups`, `ParenExpr`, and
/// explicit `(void)(...)` `ToVoid` casts) so statement-position assignments like
/// `(void)(x += 2);` or `(x = 5);` lower directly to Zig assignment statements
/// without `_ = ` prefixes or value-yielding `blk_N:` expressions.
fn unwrapStmtExpr(node: std.json.Value) std.json.Value {
    var cur = node;
    while (true) {
        const k = ClangAst.getKind(cur);
        const inner = ClangAst.getInner(cur);
        if (inner.len == 0) break;
        if (std.mem.eql(u8, k, "ExprWithCleanups") or std.mem.eql(u8, k, "ParenExpr")) {
            cur = inner[0];
            continue;
        }
        if ((std.mem.eql(u8, k, "CStyleCastExpr") or
            std.mem.eql(u8, k, "CXXStaticCastExpr") or
            std.mem.eql(u8, k, "ImplicitCastExpr")) and
            std.mem.eql(u8, ClangAst.getStr(cur, "castKind") orelse "", "ToVoid"))
        {
            cur = inner[0];
            continue;
        }
        break;
    }
    return cur;
}

/// Returns true when `qt` is an unresolved C++ template-dependent or `auto` type
/// (e.g. `"auto"`, `"const auto"`, `"auto &"`, `"<dependent type>"`), where Zig
/// local declarations must omit `: Type` and rely on initializer type inference.
fn isDependentOrAutoType(qt: []const u8) bool {
    const clean = stripTypeQualifiers(qt);
    return std.mem.eql(u8, clean, "auto") or
        std.mem.eql(u8, clean, "decltype(auto)") or
        std.mem.find(u8, qt, "<dependent type>") != null;
}

/// Returns true if `node` contains an `UnresolvedLookupExpr` or `DeclRefExpr`
/// referencing `name` (used alongside `subtreeUsesDeclId` for dependent
/// template range-for loop variables whose `isUsed` flag is unset by Clang).
fn subtreeUsesUnresolvedName(node: std.json.Value, name: []const u8) bool {
    if (name.len == 0) return false;
    const k = ClangAst.getKind(node);
    if (std.mem.eql(u8, k, "UnresolvedLookupExpr")) {
        if (ClangAst.getStr(node, "name")) |nm| {
            if (std.mem.eql(u8, nm, name)) return true;
        }
    } else if (std.mem.eql(u8, k, "DeclRefExpr")) {
        if (ClangAst.getRefDecl(node)) |rd| {
            if (ClangAst.getStr(rd, "name")) |nm| {
                if (std.mem.eql(u8, nm, name)) return true;
            }
        }
    }
    for (ClangAst.getInner(node)) |c| {
        if (subtreeUsesUnresolvedName(c, name)) return true;
    }
    return false;
}

/// If `node` is a chain of `operator<<` calls rooted at a GTest/GMock shim
/// assertion (`__zest_expect_*`), returns the underlying assertion `CallExpr`;
/// otherwise returns `node` unchanged.
fn unwrapGtestStreamExpr(node: std.json.Value) std.json.Value {
    var cur = node;
    while (true) {
        const u = unwrapStmtExpr(cur);
        const k = ClangAst.getKind(u);
        const inner = ClangAst.getInner(u);
        if (std.mem.eql(u8, k, "CXXOperatorCallExpr") and inner.len >= 3) {
            const op_name = findCalleeName(inner[0]) orelse "";
            if (std.mem.eql(u8, op_name, "operator<<")) {
                cur = inner[1];
                continue;
            }
        }
        if (std.mem.eql(u8, k, "CXXMemberCallExpr") and inner.len >= 2 and
            std.mem.eql(u8, ClangAst.getKind(inner[0]), "MemberExpr") and
            std.mem.eql(u8, ClangAst.getStr(inner[0], "name") orelse "", "operator<<"))
        {
            const m_in = ClangAst.getInner(inner[0]);
            if (m_in.len >= 1) {
                cur = m_in[0];
                continue;
            }
        }
        if (std.mem.eql(u8, k, "ImplicitCastExpr") or
            std.mem.eql(u8, k, "MaterializeTemporaryExpr") or
            std.mem.eql(u8, k, "CXXBindTemporaryExpr"))
        {
            if (inner.len > 0) {
                cur = inner[0];
                continue;
            }
        }
        if (std.mem.eql(u8, k, "CallExpr") and inner.len >= 1) {
            if (findCalleeName(inner[0])) |cname| {
                if (std.mem.startsWith(u8, cname, "__zest_expect_")) {
                    return u;
                }
            }
        }
        return node;
    }
}

/// Extracts a literal/enum default value from a `NonTypeTemplateParmDecl`
/// node (handling positive ints, negative `-N` `UnaryOperator`, `bool`, and
/// enum `DeclRefExpr` defaults like `Mode::Fast`).
fn extractNonTypeDefaultLiteral(arena: Allocator, node: std.json.Value) !?[]const u8 {
    for (ClangAst.getInner(node)) |child| {
        const u = unwrapCastsAndParens(child);
        const k = ClangAst.getKind(u);
        if (std.mem.eql(u8, k, "IntegerLiteral")) {
            return ClangAst.getStr(u, "value");
        }
        if (std.mem.eql(u8, k, "CXXBoolLiteralExpr")) {
            return if (ClangAst.getBool(u, "value")) "true" else "false";
        }
        if (std.mem.eql(u8, k, "UnaryOperator")) {
            const op = ClangAst.getStr(u, "opcode") orelse "";
            if (try extractNonTypeDefaultLiteral(arena, u)) |inner_val| {
                if (std.mem.eql(u8, op, "-")) {
                    return try std.fmt.allocPrint(arena, "-{s}", .{inner_val});
                }
                if (std.mem.eql(u8, op, "+")) return inner_val;
            }
        }
        if (std.mem.eql(u8, k, "DeclRefExpr")) {
            if (ClangAst.getRefDecl(u)) |rd| {
                if (std.mem.eql(u8, ClangAst.getKind(rd), "EnumConstantDecl")) {
                    if (ClangAst.getStr(rd, "name")) |ename| return ename;
                }
            }
        }
        if (std.mem.eql(u8, k, "ConstantExpr") or std.mem.eql(u8, k, "TemplateArgument")) {
            if (try extractNonTypeDefaultLiteral(arena, u)) |v| return v;
        }
    }
    return null;
}

/// Walks an `INSTANTIATE_TEST_SUITE_P` shim function AST to locate the
/// `testing::Values(...)` call and append its argument AST nodes to `out`.
fn collectValuesCallArgs(arena: Allocator, node: std.json.Value, out: *std.ArrayList(std.json.Value)) !void {
    const kind = ClangAst.getKind(node);
    const inner = ClangAst.getInner(node);
    if (std.mem.eql(u8, kind, "CallExpr") and inner.len >= 1) {
        if (findCalleeName(inner[0])) |cname| {
            if (std.mem.eql(u8, cname, "Values")) {
                for (inner[1..]) |arg| {
                    try out.append(arena, arg);
                }
                return;
            }
        }
    }
    for (inner) |c| {
        try collectValuesCallArgs(arena, c, out);
    }
}

/// Returns true if `name` is a Zig primitive type identifier (`bool`, `void`,
/// `noreturn`, `anyopaque`, `usize`, `isize`, `f16`..`f128`, `c_*`, or any
/// arbitrary-width integer `i<digits>` / `u<digits>` such as `i1`, `i2`, `u32`).
fn isZigPrimitiveTypeName(name: []const u8) bool {
    const fixed = .{
        "bool",         "void",           "noreturn",    "anyopaque",    "anyerror",
        "comptime_int", "comptime_float", "usize",       "isize",        "f16",
        "f32",          "f64",            "f80",         "f128",         "c_char",
        "c_short",      "c_ushort",       "c_int",       "c_uint",       "c_long",
        "c_ulong",      "c_longlong",     "c_ulonglong", "c_longdouble",
    };
    inline for (fixed) |p| {
        if (std.mem.eql(u8, name, p)) return true;
    }
    if (name.len >= 2 and (name[0] == 'i' or name[0] == 'u')) {
        // Reject leading zeros on multi-digit widths (`i01`, `u00`), while
        // preserving valid Zig zero-bit primitive integer types `i0` and `u0`.
        if (name.len > 2 and name[1] == '0') return false;
        for (name[1..]) |ch| {
            if (!std.ascii.isDigit(ch)) return false;
        }
        return true;
    }
    return false;
}

/// Formats a boolean `TemplateArgument` value (`0`/`"false"` -> `"false"`,
/// non-zero/`-1`/`"true"` -> `"true"`).
fn formatBoolTemplateArg(arg_node: std.json.Value) []const u8 {
    if (ClangAst.getBool(arg_node, "value")) return "true";
    if (ClangAst.getInt(arg_node, "value")) |n| return if (n == 0) "false" else "true";
    if (ClangAst.getStr(arg_node, "value")) |s| {
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return "false";
        return "true";
    }
    return "false";
}

/// Formats a `TemplateArgument` value for `active_spec_nontype_vals` according
/// to the parameter's Zig type (`bool`, enum `@enumFromInt(v)`, or integer).
fn formatNonTypeArgValue(
    arena: Allocator,
    arg_node: std.json.Value,
    param_zig_ty: []const u8,
    enum_types: *const std.StringHashMapUnmanaged([]const u8),
) !?[]const u8 {
    if (std.mem.eql(u8, param_zig_ty, "bool")) {
        return formatBoolTemplateArg(arg_node);
    }
    const raw = (try formatTemplateArgIntegral(arena, arg_node)) orelse return null;
    if (enum_types.contains(param_zig_ty)) {
        return try std.fmt.allocPrint(arena, "@as({s}, @enumFromInt({s}))", .{ param_zig_ty, raw });
    }
    return raw;
}

/// Formats a non-type `TemplateArgument`'s `"value"` field whether Clang
/// emitted it as a JSON integer (`"value": 6`) or string (`"value": "6"`).
fn formatTemplateArgIntegral(arena: Allocator, arg_node: std.json.Value) !?[]const u8 {
    if (ClangAst.getStr(arg_node, "value")) |s| return s;
    if (ClangAst.getInt(arg_node, "value")) |n| return try std.fmt.allocPrint(arena, "{d}", .{n});
    return null;
}

/// Returns true if `s` looks like a C++ numeric or boolean literal token
/// (e.g. `"6"`, `"6U"`, `"-1"`, `"true"`, `"false"`, `"0x10"`).
fn isNumericOrBoolLiteralText(s: []const u8) bool {
    const t = std.mem.trim(u8, s, " \t");
    if (t.len == 0) return false;
    if (std.mem.eql(u8, t, "true") or std.mem.eql(u8, t, "false")) return true;
    const first = t[0];
    if (std.ascii.isDigit(first)) return true;
    if (first == '-' and t.len > 1 and std.ascii.isDigit(t[1])) return true;
    return false;
}

/// Returns true for C/C++ `va_list` spellings (`va_list`, `__builtin_va_list`,
/// `__va_list_tag`, `struct __va_list_tag *`, `struct __va_list_tag[1]`) so they
/// map directly to Zig's `std.builtin.VaList`.
fn isVaListType(raw_s: []const u8) bool {
    const s = std.mem.trim(u8, raw_s, " \t");
    if (std.mem.eql(u8, s, "va_list") or
        std.mem.eql(u8, s, "__builtin_va_list") or
        std.mem.eql(u8, s, "__va_list_tag") or
        std.mem.eql(u8, s, "struct __va_list_tag") or
        std.mem.eql(u8, s, "std::va_list"))
    {
        return true;
    }
    // Parameter-decayed x86_64 SysV `va_list`: `struct __va_list_tag *` / `__va_list_tag *`
    // or array form `struct __va_list_tag[1]`.
    if (std.mem.find(u8, s, "__va_list_tag") != null) {
        if (std.mem.endsWith(u8, s, "*") or std.mem.endsWith(u8, s, "]") or std.mem.endsWith(u8, s, "__va_list_tag")) {
            // Do not hijack pointer-to-va_list (`__va_list_tag **`).
            if (std.mem.find(u8, s, "**") == null and std.mem.find(u8, s, "* *") == null) {
                return true;
            }
        }
    }
    return false;
}

/// Returns true for Intel/AMD x86 SIMD typedef names (`__m128*`, `__m256*`, `__m512*`).
fn isSimdVectorTypedef(clean: []const u8) bool {
    return std.mem.eql(u8, clean, "__m128") or
        std.mem.eql(u8, clean, "__m128d") or
        std.mem.eql(u8, clean, "__m128i") or
        std.mem.eql(u8, clean, "__m256") or
        std.mem.eql(u8, clean, "__m256d") or
        std.mem.eql(u8, clean, "__m256i") or
        std.mem.eql(u8, clean, "__m512") or
        std.mem.eql(u8, clean, "__m512d") or
        std.mem.eql(u8, clean, "__m512i");
}

/// Lowers GCC/Clang SIMD vector attribute types (e.g.
/// `double __attribute__((__vector_size__(4 * sizeof(double))))` or
/// `float __attribute__((ext_vector_type(4)))`) into `@Vector(N, Elem)`.
fn translateClangVectorAttrType(arena: Allocator, s: []const u8) !?[]const u8 {
    const attr_pos = std.mem.find(u8, s, "__attribute__((") orelse return null;
    if (std.mem.find(u8, s[attr_pos..], "vector_size") == null and
        std.mem.find(u8, s[attr_pos..], "ext_vector_type") == null)
    {
        return null;
    }
    // Extract element type prefix before `__attribute__` (or after balanced `((...))`).
    var elem_part = std.mem.trim(u8, s[0..attr_pos], " \t");
    if (elem_part.len == 0) {
        // Walk balanced parentheses starting at the first '(' of `__attribute__((...))`
        // so inner parens like `sizeof(double)` don't terminate early.
        var p = attr_pos + "__attribute__".len;
        var pdepth: usize = 0;
        while (p < s.len) : (p += 1) {
            if (s[p] == '(') {
                pdepth += 1;
            } else if (s[p] == ')') {
                if (pdepth > 0) pdepth -= 1;
                if (pdepth == 0) {
                    elem_part = std.mem.trim(u8, s[p + 1 ..], " \t");
                    break;
                }
            }
        }
    }
    const elem_zig = mapPrimitiveType(stripTypeQualifiers(elem_part)) orelse return null;
    const elem_bytes: usize = if (std.mem.eql(u8, elem_zig, "f64") or
        std.mem.eql(u8, elem_zig, "i64") or
        std.mem.eql(u8, elem_zig, "u64") or
        std.mem.eql(u8, elem_zig, "isize") or
        std.mem.eql(u8, elem_zig, "usize"))
        8
    else if (std.mem.eql(u8, elem_zig, "f32") or std.mem.eql(u8, elem_zig, "i32") or std.mem.eql(u8, elem_zig, "u32"))
        4
    else if (std.mem.eql(u8, elem_zig, "i16") or std.mem.eql(u8, elem_zig, "u16"))
        2
    else if (std.mem.eql(u8, elem_zig, "i8") or std.mem.eql(u8, elem_zig, "u8"))
        1
    else
        return null;

    // Parse lane count from `ext_vector_type(N)` or `[__]vector_size[__](...)`.
    if (std.mem.find(u8, s[attr_pos..], "ext_vector_type(")) |ev| {
        const start = attr_pos + ev + "ext_vector_type(".len;
        const end = std.mem.findScalarPos(u8, s, start, ')') orelse return null;
        const n_str = std.mem.trim(u8, s[start..end], " \t");
        if (n_str.len > 0) return try std.fmt.allocPrint(arena, "@Vector({s}, {s})", .{ n_str, elem_zig });
    }
    const vs_start_opt: ?usize = if (std.mem.find(u8, s[attr_pos..], "__vector_size__(")) |vs|
        attr_pos + vs + "__vector_size__(".len
    else if (std.mem.find(u8, s[attr_pos..], "vector_size(")) |vs|
        attr_pos + vs + "vector_size(".len
    else
        null;
    if (vs_start_opt) |start| {
        // Find matching ')' for vector_size(...) skipping inner parens like `sizeof(double)`.
        var p = start;
        var pdepth: usize = 1;
        while (p < s.len and pdepth > 0) : (p += 1) {
            if (s[p] == '(') pdepth += 1 else if (s[p] == ')') pdepth -= 1;
        }
        if (pdepth != 0) return null;
        const inner = std.mem.trim(u8, s[start .. p - 1], " \t");
        if (std.mem.findScalar(u8, inner, '*')) |star| {
            const lhs = std.mem.trim(u8, inner[0..star], " \t");
            const rhs = std.mem.trim(u8, inner[star + 1 ..], " \t");
            // Case 1: `N * sizeof(...)` -> lane count is N.
            if (std.mem.startsWith(u8, rhs, "sizeof(")) {
                if (std.fmt.parseInt(usize, lhs, 10)) |lanes| {
                    if (lanes > 0) return try std.fmt.allocPrint(arena, "@Vector({d}, {s})", .{ lanes, elem_zig });
                } else |_| {}
            }
            // Case 2: `sizeof(...) * N` -> lane count is N.
            if (std.mem.startsWith(u8, lhs, "sizeof(")) {
                if (std.fmt.parseInt(usize, rhs, 10)) |lanes| {
                    if (lanes > 0) return try std.fmt.allocPrint(arena, "@Vector({d}, {s})", .{ lanes, elem_zig });
                } else |_| {}
            }
            // Case 3: `A * B` (two integer byte factors, e.g. `2 * 8 = 16`).
            if (std.fmt.parseInt(usize, lhs, 10)) |a| {
                if (std.fmt.parseInt(usize, rhs, 10)) |b| {
                    const total_bytes = std.math.mul(usize, a, b) catch return null;
                    if (total_bytes >= elem_bytes and total_bytes % elem_bytes == 0) {
                        return try std.fmt.allocPrint(arena, "@Vector({d}, {s})", .{ total_bytes / elem_bytes, elem_zig });
                    }
                } else |_| {}
            } else |_| {}
            return null;
        }
        if (std.fmt.parseInt(usize, inner, 10)) |total_bytes| {
            if (total_bytes >= elem_bytes and total_bytes % elem_bytes == 0) {
                return try std.fmt.allocPrint(arena, "@Vector({d}, {s})", .{ total_bytes / elem_bytes, elem_zig });
            }
        } else |_| {}
    }
    return null;
}

/// Finds `(*)` at angle-bracket depth 0 followed immediately (modulo whitespace)
/// by `'('`, so template arguments (`std::unique_ptr<T, void (*)(void *)>`) and
/// pointers to arrays (`int (*)[4]`) are never misclassified as raw fn pointers.
fn findTopLevelFnPtrMarker(s: []const u8) ?usize {
    var angle_depth: usize = 0;
    var i: usize = 0;
    while (i + 2 < s.len) : (i += 1) {
        switch (s[i]) {
            '<' => angle_depth += 1,
            '>' => {
                if (angle_depth > 0) angle_depth -= 1;
            },
            '(' => {
                if (angle_depth == 0 and s[i + 1] == '*' and s[i + 2] == ')') {
                    var after = i + 3;
                    while (after < s.len and (s[after] == ' ' or s[after] == '\t')) : (after += 1) {}
                    if (after < s.len and s[after] == '(') {
                        return i;
                    }
                }
            },
            else => {},
        }
    }
    return null;
}

/// Finds `(*)[` at angle-bracket depth 0 for C/C++ pointers to fixed arrays
/// (`const int (*)[4]`, `int (*)[6][4]`).
fn findTopLevelPtrToArrayMarker(s: []const u8) ?usize {
    var angle_depth: usize = 0;
    var i: usize = 0;
    while (i + 3 < s.len) : (i += 1) {
        switch (s[i]) {
            '<' => angle_depth += 1,
            '>' => {
                if (angle_depth > 0) angle_depth -= 1;
            },
            '(' => {
                if (angle_depth == 0 and s[i + 1] == '*' and s[i + 2] == ')') {
                    var after = i + 3;
                    while (after < s.len and (s[after] == ' ' or s[after] == '\t')) : (after += 1) {}
                    if (after < s.len and s[after] == '[') {
                        return i;
                    }
                }
            },
            else => {},
        }
    }
    return null;
}

const MemberFnPtrMarker = struct {
    open_paren: usize,
    colons_star: usize,
    close_paren: usize,
};

/// Finds `(Class::*)` at angle-bracket depth 0 followed immediately (modulo
/// whitespace) by `'('` with no spaces/commas inside `Class::*`, so function
/// pointers taking a data-member-pointer param (`void (*cb)(int Foo::*)`) are
/// never misclassified as pointer-to-member-function types.
fn findTopLevelMemberFnPtrMarker(s: []const u8) ?MemberFnPtrMarker {
    var angle_depth: usize = 0;
    var i: usize = 0;
    while (i < s.len) : (i += 1) {
        switch (s[i]) {
            '<' => angle_depth += 1,
            '>' => {
                if (angle_depth > 0) angle_depth -= 1;
            },
            '(' => {
                if (angle_depth == 0) {
                    if (std.mem.findScalarPos(u8, s, i + 1, ')')) |rp| {
                        const inside = s[i + 1 .. rp];
                        if (std.mem.endsWith(u8, inside, "::*") and inside.len > 3 and
                            std.mem.findAny(u8, inside, " \t,") == null)
                        {
                            var after = rp + 1;
                            while (after < s.len and (s[after] == ' ' or s[after] == '\t')) : (after += 1) {}
                            if (after < s.len and s[after] == '(') {
                                return .{
                                    .open_paren = i,
                                    .colons_star = i + 1 + inside.len - 3,
                                    .close_paren = rp,
                                };
                            }
                        }
                    }
                }
            },
            else => {},
        }
    }
    return null;
}

/// Returns the byte offset where contiguous trailing `[dim1][dim2]...` array
/// dimensions begin in a C++ type string (`int[6][4]` -> index of `[6]`,
/// `Foo<int[2]>[6][4]` -> index of `[6]`), or `null` if no valid trailing dim.
fn findTrailingArrayDimsStart(s: []const u8) ?usize {
    var pos = s.len;
    var found_any = false;
    while (pos > 0) {
        while (pos > 0 and (s[pos - 1] == ' ' or s[pos - 1] == '\t')) : (pos -= 1) {}
        if (pos == 0 or s[pos - 1] != ']') break;
        // Scan backward to matching '[' (respecting nested brackets if any).
        var depth: usize = 1;
        var j = pos - 1;
        while (j > 0 and depth > 0) {
            j -= 1;
            if (s[j] == ']') {
                depth += 1;
            } else if (s[j] == '[') {
                depth -= 1;
            }
        }
        if (depth != 0) return null;
        pos = j;
        found_any = true;
    }
    return if (found_any) pos else null;
}

/// Picks the smallest standard Zig integer type (`i32`, `u32`, `i64`, `u64`)
/// that holds the evaluated decimal integer string `val_str` for a demand-emitted
/// external enum constant.
fn inferIntTypeForConstStr(val_str: []const u8) []const u8 {
    if (std.fmt.parseInt(i128, val_str, 10)) |sv| {
        if (sv >= std.math.minInt(i32) and sv <= std.math.maxInt(i32)) return "i32";
        if (sv >= 0 and sv <= std.math.maxInt(u32)) return "u32";
        if (sv >= std.math.minInt(i64) and sv <= std.math.maxInt(i64)) return "i64";
        return "u64";
    } else |_| {}
    return "i32";
}

/// Returns true for Zig primitive / keyword type names that must never be
/// emitted as demand-driven external stubs.
fn isZigReservedOrBuiltinTypeName(name: []const u8) bool {
    const builtins = [_][]const u8{
        "void", "bool", "anyopaque", "type", "noreturn", "comptime_int", "comptime_float",
        "u8",   "i8",   "u16",       "i16",  "u32",      "i32",          "u64",
        "i64",  "u128", "i128",      "usize", "isize",   "f16",          "f32",
        "f64",  "f80",  "f128",      "c_int", "c_uint",  "c_long",       "c_ulong",
    };
    for (builtins) |b| {
        if (std.mem.eql(u8, name, b)) return true;
    }
    return false;
}
