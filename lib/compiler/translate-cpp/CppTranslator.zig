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
const RuntimeHelpers = @import("runtime_helpers.zig");
const Indexing = @import("indexing.zig");
const ExternalDecls = @import("external_decls.zig");
const Decls = @import("decls.zig");
const Types = @import("types.zig");
const AstUtils = @import("ast_utils.zig");

pub const isLiftedVocabularyHeader = Types.isLiftedVocabularyHeader;
pub const normalizePosixPath = Types.normalizePosixPath;
pub const computeTargetZigPath = Types.computeTargetZigPath;
pub const computeRelativeZigImportPath = Types.computeRelativeZigImportPath;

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

    try Indexing.indexTopLevel(&translator, decls, options.decl_files);
    try Decls.emitTopLevelDecls(&translator, decls, options.decl_files);

    // Run demand-driven external emission into a scratch buffer BEFORE checking
    // lazy import/helper flags so `uses_std` / `uses_pair` / `uses_string_helpers` /
    // `uses_map_helpers` / `uses_checked_numeric` triggered while resolving
    // demanded external typedefs or function signatures emit their headers!
    var auto_externs_buf: std.ArrayList(u8) = .empty;
    try ExternalDecls.emitAutoExterns(&translator, &auto_externs_buf);

    // Assemble final source with lazy `const std = @import("std");` (aliased to
    // `__zig_std` if user code declares a top-level `std`), optional user imports,
    // auto-wired cross-module imports, lazy CheckedNumeric / zest_gmock helpers,
    // and only the exact external C declarations actually referenced by user code.
    if (translator.uses_checked_numeric or translator.uses_gmock or translator.uses_string_helpers or translator.uses_wstring_helpers or translator.uses_map_helpers or translator.uses_vec_iter_helpers or translator.uses_mt19937 or translator.uses_pair) {
        translator.uses_std = true;
    }
    if (translator.uses_map_helpers) {
        translator.uses_default_init = true;
        translator.uses_pair = true;
    }
    var final_out: std.ArrayList(u8) = .empty;
    try final_out.appendSlice(scratch, "// Translated from C++20 to idiomatic Zig by zest translate-cpp.\n");
    if (translator.uses_std) {
        const import_line = try scratch.print("const {s} = @import(\"std\");\n", .{translator.std_alias});
        try final_out.appendSlice(scratch, import_line);
    }
    if (translator.uses_root_alias) {
        try final_out.appendSlice(scratch, "const _zest_root = @This();\n");
    }
    for (options.extra_imports) |imp| {
        const escaped_mod = try AstUtils.formatZigStringLiteral(scratch, imp.module_path);
        const imp_line = try scratch.print("const {s} = @import({s}).{s};\n", .{
            try Types.escapeZigIdent(scratch, imp.symbol),
            escaped_mod,
            try Types.escapeZigIdent(scratch, imp.symbol),
        });
        try final_out.appendSlice(scratch, imp_line);
    }
    const had_auto_imports = try ExternalDecls.emitAutoImports(&translator, &final_out);
    if (translator.uses_std or options.extra_imports.len > 0 or had_auto_imports) {
        try final_out.append(scratch, '\n');
    }
    if (translator.uses_checked_numeric) {
        try RuntimeHelpers.emitCheckedNumericHelper(&translator, &final_out);
    }
    if (translator.uses_pair) {
        try RuntimeHelpers.emitPairHelper(&translator, &final_out);
    }
    if (translator.uses_default_init or translator.uses_gmock) {
        try RuntimeHelpers.emitDefaultInitHelper(&translator, &final_out);
    }
    if (translator.uses_string_helpers or translator.uses_wstring_helpers) {
        try RuntimeHelpers.emitStringHelper(&translator, &final_out);
    }
    if (translator.uses_map_helpers) {
        try RuntimeHelpers.emitMapHelper(&translator, &final_out);
    }
    if (translator.uses_vec_iter_helpers) {
        try RuntimeHelpers.emitVecHelper(&translator, &final_out);
    }
    if (translator.uses_gmock) {
        try RuntimeHelpers.emitGmockHelper(&translator, &final_out);
    }
    if (translator.uses_mt19937) {
        try RuntimeHelpers.emitMt19937Helper(&translator, &final_out);
    }
    try final_out.appendSlice(scratch, auto_externs_buf.items);
    try ExternalDecls.appendBodyWithNsInjections(&translator, &final_out);

    // Reference any top-level namespaces that contain lifted `test "..."` blocks
    // so `zig test` discovers and executes them automatically.
    if (translator.namespaces_with_tests_list.items.len > 0) {
        try final_out.appendSlice(scratch, "\ntest {\n");
        for (translator.namespaces_with_tests_list.items) |ns_name| {
            const line = try scratch.print("    _ = {s};\n", .{try Types.escapeZigIdent(scratch, ns_name)});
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
pub const EnumConstInfo = struct {
    enum_decl_id: []const u8,
    enum_name: []const u8,
    variant_name: []const u8,
    raw_name: []const u8,
    underlying_zig: []const u8,
};

/// Metadata for a single pure-virtual method lowered into a Zig VTable slot
/// and matching interface wrapper / derived thunk.
pub const VTableMethodInfo = struct {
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
pub const VTableInterfaceInfo = struct {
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
pub const ConcreteBaseInfo = struct {
    /// Stripped C++ base type name (e.g. `"Base"`, `"ns::Base"`).
    base_clean_name: []const u8,
    /// Unqualified base name after last `::` (for matching unqualified `baseInit`).
    base_bare_name: []const u8,
    /// Stripped desugared C++ base name when base specifier is a `using` typedef
    /// (e.g. `using MyFixture = ExtTestBase;` -> `"ExtTestBase"`), else `""`.
    base_desugared_clean_name: []const u8 = "",
    /// Zig type emitted for the embedded field.
    base_zig_ty: []const u8,
    /// Embedded Zig field name on the derived struct (`"base"` or `"base_<Name>"`).
    field_name: []const u8,
};

/// Active binding for a variable captured by an enclosing C++ `LambdaExpr`,
/// redirecting inner `DeclRefExpr`s to `__lam.<field_name>` (with `.*` for ref captures).
pub const LambdaCapture = struct {
    outer_var_id: []const u8,
    field_name: []const u8,
    is_ref: bool,
    is_new_array: bool = false,
};

/// Minimal signature captured from a Clang `referencedDecl` for an external C
/// function (e.g. `fputs`, `fflush`) called by user code without dumping headers.
pub const AutoExternFn = struct {
    name: []const u8,
    qual_type: []const u8,
};

/// Minimal type captured from a Clang `referencedDecl` for an external C global
/// variable (e.g. `stdout`, `stderr`) or external compile-time integral constant
/// (`static const int kMax = 9;`) referenced by user code.
pub const AutoExternVar = struct {
    name: []const u8,
    qual_type: []const u8,
    /// Non-null when the external `VarDecl` is a `const`/`constexpr` integral
    /// constant with a known compile-time integer value, so Zig emits
    /// `pub const NAME: T = VAL;` (usable in comptime container initializers).
    const_value: ?[]const u8 = null,
};

/// Demand category for an external header symbol lazily pulled into standalone
/// Zig output via demand-driven tree-shaking (`auto_imports == false`).
pub const ExternalDemandKind = enum {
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
pub const DemandedExternal = struct {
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
    /// Clang function `desugaredQualType` for `.cpp_func`.
    fn_dqt: []const u8 = "",
    /// Concrete `CallExpr` return `qualType` when known (critical for external
    /// function templates like `MakeRetain<T>` or `std::get<T>`).
    call_ret_qt: []const u8 = "",
    /// Concrete `CallExpr` return `desugaredQualType` when known (e.g. `double`
    /// for `__promote_t<float, int>` or `const Item *` for `borrowed_iterator_t`).
    call_ret_dqt: []const u8 = "",
    /// Concrete argument count observed at the call site (disambiguates overloaded
    /// and variadic external C++ functions).
    call_param_count: ?usize = null,
    /// True when the external function returns a C++ lvalue reference (`T&`).
    fn_returns_ref: bool = false,
    /// Evaluated integer literal string for `.enum_const` (when known).
    enum_val: ?[]const u8 = null,
    /// When true on `.cpp_func`, synthesizes `comptime _T0: type` returning `_T0`
    /// for external function templates called with explicit `<T>` (e.g. `saturate_cast<T>(v)`).
    is_generic_ret_param: bool = false,
};

/// Active `CallExpr` metadata threaded into `emitDeclRef` -> `demandExternalCppFunc`
/// so external C++ function templates and overloaded header functions receive their
/// exact instantiated return type and argument arity instead of an uninstantiated
/// template signature or colliding with another overload.
pub const ActiveCallCtx = struct {
    ret_qt: []const u8,
    ret_dqt: []const u8,
    arg_count: usize,
    returns_ref: bool,
};

/// Resolved target namespace prefix and disambiguated Zig identifier for a
/// demand-synthesized external C++ function (`MakeRetain_2`, `get_2`, etc.).
pub const ExtCppFuncTarget = struct {
    prefix: []const u8,
    name: []const u8,
};

pub const DemandedExtMemberKind = enum {
    field,
    method,
    ctor,
};

/// A field, method, or constructor accessed by user C++ code on a demand-emitted
/// external struct or generic class template (e.g. `img->width`, `d->compute(...)`,
/// `ByteString.unsigned_span()`, `ExtGrid(i32).dim1()`, `StrideMap.init(...)`).
pub const DemandedExtMember = struct {
    name: []const u8,
    /// Original C++ member name before arity-based overload suffixing (`set` for `set_2`),
    /// so subsequent calls with the same arity reuse the exact same Zig method/ctor name.
    base_name: []const u8 = "",
    kind: DemandedExtMemberKind,
    /// Clang `FieldDecl` ID (for `.field` members) so indexing/nullability tracking
    /// is scoped per-struct field instead of colliding across unrelated structs.
    decl_id: []const u8 = "",
    qual_type: []const u8 = "",
    desugared_qual_type: []const u8 = "",
    param_count: usize = 0,
    returns_ref: bool = false,
    /// When this method is synthesized on an external class template (`ExtGrid(T)`),
    /// records the matched template parameter index `_P{idx}` when the concrete return type
    /// (or its pointee/ref/unsigned-counterpart inner type) derives from that template argument
    /// (`float*` -> `?*_P0`, `unsigned int` on `Span<wchar_t>` -> `@Int(.unsigned, @bitSizeOf(_P0))`).
    /// If instantiations disagree (e.g. `ExtGrid<int>.size()` vs `ExtGrid<float>.size()`),
    /// `template_ret_param_conflicted` locks the method back to its concrete non-parameterized type.
    template_ret_param_idx: ?usize = null,
    template_ret_is_ptr: bool = false,
    template_ret_is_const: bool = false,
    template_ret_is_cstr: bool = false,
    template_ret_is_unsigned_of_param: bool = false,
    template_ret_param_conflicted: bool = false,
    template_ret_seen_non_match: bool = false,
};

/// Recorded splice position in `CppTranslator.out` immediately before the
/// closing `};` of a top-level user namespace, allowing demand-driven external
/// members belonging to that namespace to be injected without duplicate structs.
pub const NsInjectPoint = struct {
    ns_name: []const u8,
    offset: usize,
};

/// Directed pointer assignment/initialization edge (`dst <- src`) used to
/// propagate `indexed_ptr_ids` and `nullable_ptr_ids` across field initializers
/// (`PtrHolder(double* p_) : p(p_) {}`) and pointer copies (`int* saved = p;`).
pub const PtrFlowEdge = struct {
    dst: []const u8,
    src: []const u8,
};

/// Single template parameter descriptor for a `ClassTemplateDecl` (either a type
/// parameter `class T` or a non-type parameter `unsigned S = 6`).
pub const TemplateParamInfo = struct {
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
pub const ClassTemplateInfo = struct {
    name: []const u8,
    params: []const TemplateParamInfo,
};

/// Deduplicated auto-imported local header module entry.
pub const AutoImportModule = struct {
    header_file: []const u8,
    alias: []const u8,
    zig_import_path: []const u8,
};

/// Single symbol binding re-exported from an auto-imported module.
pub const AutoImportBinding = struct {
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
pub const ParamTestInstantiation = struct {
    prefix: []const u8,
    value_nodes: []const std.json.Value,
};

pub const CppTranslator = struct {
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
    uses_vec_iter_helpers: bool = false,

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

    /// True while emitting a C++ constructor body where `self` is a value local
    /// (`var self: Self = undefined;`) rather than a pointer (`self: *Self`),
    /// so `*this` lowers to `self` instead of `self.*`.
    in_constructor: bool = false,

    /// True while emitting a C++ `const` member function (`self: *const Self`)
    /// so writes/reads to C++ `mutable` fields emit `@constCast(self).field`.
    in_const_method: bool = false,

    /// `FieldDecl` IDs declared with the C++ `mutable` storage qualifier.
    mutable_field_ids: std.StringHashMapUnmanaged(void) = .empty,

    /// `VarDecl` IDs bound to a lifted `std::map` / `std::unordered_map` range-for
    /// entry (`const kv = __map_it.next()` -> `kv.first` lowers to `kv.key_ptr.*`,
    /// `kv.second` lowers to `kv.value_ptr.*`).
    map_entry_var_ids: std.StringHashMapUnmanaged(void) = .empty,

    /// `VarDecl` IDs bound to a lifted `std::map::find(k)` optional entry
    /// (`const it = map.getEntry(k)` -> `it != map.end()` lowers to `it != null`,
    /// `it->first` lowers to `it.?.key_ptr.*`, `it->second` lowers to `it.?.value_ptr.*`).
    map_opt_entry_var_ids: std.StringHashMapUnmanaged(void) = .empty,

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

    /// Scoped AST-node substitution used when splitting `return (lhs op= rhs)`
    /// into `<assign>; return <outer_casts(lhs)>;` so side-effecting LHS
    /// expressions (`*p++ = 42`, `a[i++] += 10`) evaluate once while preserving
    /// every outer implicit/explicit cast around the assignment.
    expr_subst_target: ?*const anyopaque = null,
    expr_subst_text: []const u8 = "",
    expr_subst_node: ?std.json.Value = null,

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
    /// Maps `"<RecordName>|<ctor_qual_type>"` -> exact disambiguated Zig ctor name
    /// (`init_4` vs `init_5`) so overloaded same-arity constructors (like
    /// `CPDF_Stream(File*, Dict*)` vs `CPDF_Stream(DataVector<u8>, Dict*)`) resolve
    /// to their exact overload instead of colliding on arity alone!
    record_ctor_by_sig: std.StringHashMapUnmanaged([]const u8) = .empty,
    record_ctor_id_by_sig: std.StringHashMapUnmanaged([]const u8) = .empty,

    /// Maps Clang record ID or canonical name -> true if it defines a destructor.
    records_with_dtor: std.StringHashMapUnmanaged(void) = .empty,

    /// Maps record name / qualified name -> ordered field names for named
    /// Zig struct literals when lowering `InitListExpr`.
    record_field_names: std.StringHashMapUnmanaged([]const []const u8) = .empty,
    /// Maps record name / qualified name -> ordered `FieldDecl` Clang IDs
    /// (parallel to `record_field_names`) so `analyzeUsage` can propagate
    /// `null` literals inside aggregate `InitListExpr`s to `nullable_ptr_ids`.
    record_field_ids: std.StringHashMapUnmanaged([]const []const u8) = .empty,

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
    /// Clang IDs of user `extern "C"` functions so callback typedefs assigned one
    /// (e.g. `funcs.move_to = &Outline_MoveTo`) emit `callconv(.c)` without breaking
    /// C++ `static` callbacks assigned to other C typedefs (`TIFFErrorHandler`, `qsort`).
    extern_c_func_ids: std.StringHashMapUnmanaged(void) = .empty,
    extern_c_cb_typedefs: std.StringHashMapUnmanaged(void) = .empty,
    /// True only while indexing `ClassTemplateSpecializationDecl` children owned by a
    /// complete user `ClassTemplateDecl` (never standalone sibling/explicit instantiations).
    indexing_owned_tpl_spec: bool = false,

    /// User free functions whose address is assigned to an external C struct
    /// function-pointer field (e.g. `jerr.error_exit = &my_jpeg_error_exit;`)
    /// so they emit `callconv(.c)` and match the C callback field type.
    c_callback_fn_ids: std.StringHashMapUnmanaged(void) = .empty,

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
    /// Maps `VarDecl`/`ParmVarDecl` ID -> void for pointers to `std::map` / `std::vector`
    /// (including typedef pointers like `SizeGlyphCache*`, `NodeChildVector*`) so
    /// `pSizeCache->find(k)` and `vec->push_back(x)` lift cleanly even when Clang
    /// omits `desugaredQualType` on subsequent `DeclRefExpr` uses.
    stl_map_ptr_ids: std.StringHashMapUnmanaged(void) = .empty,
    stl_vector_ptr_ids: std.StringHashMapUnmanaged(void) = .empty,
    /// Maps `TypeAliasDecl`/`TypedefDecl` bare names -> void when the alias resolves
    /// to `std::map`/`std::vector`/`std::set` (e.g. `using SizeGlyphCache = std::map<...>;`,
    /// `using NodeChildVector = std::vector<...>;`), because Clang 22 omits
    /// `desugaredQualType` on pointer types like `SizeGlyphCache *`!
    stl_map_alias_names: std.StringHashMapUnmanaged(void) = .empty,
    stl_vector_alias_names: std.StringHashMapUnmanaged(void) = .empty,
    stl_set_alias_names: std.StringHashMapUnmanaged(void) = .empty,
    /// Maps function/method Clang ID -> per-parameter `is_cstr` flags (`const char*` / `const wchar_t*`).
    fn_param_is_cstr: std.StringHashMapUnmanaged([]const bool) = .empty,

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

    /// Maps local `VarDecl` / `ParmVarDecl` ID -> void when referenced by at least
    /// one `DeclRefExpr` in Pass 1, allowing `emitLocalVarDecl` to emit `_ = x;`
    /// for genuinely unused C++ local constants/RAII bindings (`ast-check` clean).
    used_local_var_ids: std.StringHashMapUnmanaged(void) = .empty,

    /// True when any method/nested scope emits `_zest_root.<sym>` to disambiguate
    /// a root-scope free function or C extern that collides with a sibling member.
    uses_root_alias: bool = false,

    /// Maps in-class static `VarDecl` ID -> out-of-line definition `VarDecl` node
    /// (`const int Foo::kTable[4] = { ... };`) so the initializer merges directly
    /// into the owning struct and avoids duplicate namespace-scope emissions.
    out_of_line_static_member_defs: std.StringHashMapUnmanaged(std.json.Value) = .empty,
    /// Clang IDs of out-of-line static class member `VarDecl` definitions already
    /// merged into their owning struct (skipped at namespace/TU scope).
    out_of_line_static_member_def_ids: std.StringHashMapUnmanaged(void) = .empty,

    /// All template parameter names (`TemplateTypeParmDecl`/`NonTypeTemplateParmDecl`)
    /// seen in Pass 1 across the TU so template parameters like `_Tp` never leak
    /// into root-scope auto-externs when types are inspected outside template bodies.
    known_template_param_names: std.StringHashMapUnmanaged(void) = .empty,

    /// Top-level namespaces imported via `using namespace NS;` in the TU, and a
    /// map from bare type name -> owning top-level user namespace (when unique)
    /// so bare references outside `NS` (e.g. `SumSqrFunc` -> `cv.SumSqrFunc`) resolve.
    using_namespaces: std.StringHashMapUnmanaged(void) = .empty,
    user_ns_type_owner: std.StringHashMapUnmanaged([]const u8) = .empty,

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

    /// True while emitting a `SwitchStmt` that is the final statement of a non-void
    /// function/method body, permitting `else => unreachable,` when all arms return.
    switch_is_nonvoid_fn_tail: bool = false,

    /// Whether the currently emitted function/method returns a C++ reference (`T&`).
    current_fn_returns_ref: bool = false,

    /// Whether the currently emitted function/method returns a single-item Zig pointer
    /// (`?*T` / `*T`, excluding `[*]T` / `[*:0]T` / `[]T`), so returning an indexed
    /// many-pointer (`[*]T` / `?[*]T`) wraps cleanly in `@ptrCast(...)`.
    current_fn_ret_is_single_ptr: bool = false,

    /// Auto-captured external C symbols referenced by user code (emitted minimally).
    auto_extern_fns_seen: std.StringHashMapUnmanaged(void) = .empty,
    /// Maps auto-extern C function name -> first Clang `qualType` so C++ overloads
    /// or function-template instantiations sharing a bare name with different
    /// signatures route cleanly to disambiguated `.cpp_func` stubs instead of colliding.
    auto_extern_fns_sigs: std.StringHashMapUnmanaged([]const u8) = .empty,
    auto_extern_fns_list: std.ArrayList(AutoExternFn) = .empty,
    /// Active call-site context set by `emitCallExpr` while emitting its direct callee.
    active_call_ctx: ?ActiveCallCtx = null,
    /// Maps external C++ function Clang decl ID -> resolved `{prefix, name}` so
    /// repeated calls to the same overload/instantiation share one Zig stub name.
    ext_cpp_func_by_id: std.StringHashMapUnmanaged(ExtCppFuncTarget) = .empty,
    auto_extern_vars_seen: std.StringHashMapUnmanaged(void) = .empty,
    auto_extern_vars_list: std.ArrayList(AutoExternVar) = .empty,
    opaque_c_types_seen: std.StringHashMapUnmanaged(void) = .empty,
    opaque_c_types_list: std.ArrayList([]const u8) = .empty,

    /// Maps `TypedefDecl` ID -> void when its underlying anonymous struct/enum
    /// already adopted the typedef's name (so we skip emitting `pub const T = T;`).
    anonymous_typedef_targets: std.StringHashMapUnmanaged(void) = .empty,
    /// Maps unnamed `FieldDecl` IDs of anonymous nested unions/structs (`union { ... };`)
    /// to their deterministic Zig field names (`anon_0`, `anon_1`, ...) so `MemberExpr`
    /// with empty `name` emits `obj.anon_0` matching the emitted struct layout.
    anon_field_names_by_id: std.StringHashMapUnmanaged([]const u8) = .empty,
    /// Maps `owner_record|method_name|arity` -> `[]const bool` (whether each
    /// parameter is a C++ reference) so calls to class-template methods via
    /// specializations (`pt.dot(pt)`) or dependent scopes (`r.contains(*this)`)
    /// still pass `&arg` / `self` cleanly.
    method_param_is_ref_by_key: std.StringHashMapUnmanaged([]const bool) = .empty,
    /// Maps external generic function template `name|arity` -> disambiguated Zig
    /// function name (e.g. `saturate_cast(comptime _T0: type, _a0: anytype) _T0`).
    ext_generic_fn_names: std.StringHashMapUnmanaged([]const u8) = .empty,
    /// Maps user-defined `TypeAliasDecl` / `TypedefDecl` names (bare and qualified)
    /// to their underlying C++ `desugaredQualType` / `qualType` so external member
    /// resolution can follow aliases like `using NodeHeap = ExtHeap<NodePair>;`
    /// even when Clang omits `desugaredQualType` on array/member expressions.
    user_type_alias_targets: std.StringHashMapUnmanaged([]const u8) = .empty,
    /// Set of `FieldDecl` IDs whose C++ type is a reference (`T&` / `const T&`,
    /// excluding VTable interfaces), so constructor member initializers bind
    /// their address (`&expr` / `ref`) matching the `*T` / `*const T` field type.
    ref_field_ids: std.StringHashMapUnmanaged(void) = .empty,
    /// Set of anonymous record `qualType` strings (`union (unnamed at ...)`) owned by
    /// user-defined structs so `resolveExternalRecordKey` only synthesizes fields on
    /// genuinely external anonymous records (like header-defined `flags_` unions).
    user_anon_record_qts: std.StringHashMapUnmanaged(void) = .empty,
    /// Counter for unique nested anonymous struct/union type names (`AnonymousStruct_0`, ...).
    next_anon_record_id: usize = 0,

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

    /// Tracks class templates whose complete definition is emitted in the user TU
    /// (as opposed to bodyless forward declarations in headers, which still need external stubs).
    user_emitted_templates: std.StringHashMapUnmanaged(void) = .empty,
    /// Tracks class templates whose complete `ClassTemplateDecl` body was indexed in the user TU
    /// (so standalone explicit instantiations of skipped-header templates are NOT indexed as user decls).
    user_class_template_defs: std.StringHashMapUnmanaged(void) = .empty,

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

    /// True when the TU uses `std::mt19937` / `std::mersenne_twister_engine`
    /// and needs the lazy `ZestMt19937` PRNG helper struct.
    uses_mt19937: bool = false,

    /// Indexed external header symbols from `options.external_symbols`
    /// (excluding pure lifted vocabulary headers). Keyed by Clang decl ID,
    /// bare name, and `"ns::Name"`, preferring full definitions (`is_definition == true`).
    ext_sym_by_id: std.StringHashMapUnmanaged(ClangAst.ExternalSymbol) = .empty,
    ext_sym_by_name: std.StringHashMapUnmanaged(ClangAst.ExternalSymbol) = .empty,
    ext_sym_by_qual: std.StringHashMapUnmanaged(ClangAst.ExternalSymbol) = .empty,
    /// External method signatures keyed by Clang `CXXMethodDecl` ID, enabling
    /// accurate non-const reference parameter passing (`int& out` -> `&out`) at
    /// external method call sites without parsing full header DOMs.
    ext_method_by_id: std.StringHashMapUnmanaged(ClangAst.ExternalMethod) = .empty,

    /// Demand-driven external record/template members (fields, methods, ctors)
    /// keyed by canonical external `emit_path` (e.g. `"_ExtImage"`, `"ExtDerived"`,
    /// `"ExtGrid"`, `"ExtStride"`, `"ExtStride.Index"`).
    demanded_ext_members: std.StringHashMapUnmanaged(std.ArrayList(DemandedExtMember)) = .empty,
    /// External `FieldDecl` Clang IDs observed directly under `ArraySubscriptExpr`
    /// or pointer arithmetic (e.g. `model->label[i]`), scoped by unique decl ID
    /// so `StructA.data[i]` never pollutes `StructB.data`.
    ext_indexed_field_ids: std.StringHashMapUnmanaged(void) = .empty,
    /// External `FieldDecl` Clang IDs compared with / assigned `null`, scoped by
    /// unique decl ID so indexed external fields emit as `?[*]T`.
    ext_nullable_field_ids: std.StringHashMapUnmanaged(void) = .empty,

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
    /// Maps bare symbol name -> owning top-level user namespace name (from both
    /// `user_ns_decl_names` and spliced `<user_ns>.<child>` external entries) so
    /// `emitAutoExterns` never emits a colliding root-scope declaration and
    /// root-scope external types qualify references as `<owner_ns>.<name>`.
    user_ns_symbol_owner: std.StringHashMapUnmanaged([]const u8) = .empty,
    /// Monotonic counter providing distinct fallback integer values for external
    /// unscoped enum constants whose values are not present in the AST, preventing
    /// `duplicate switch value '0'` in Zig `switch` statements.
    ext_enum_const_seq: usize = 0,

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

    /// Returns the active `@This()` alias identifier for the innermost struct
    /// currently being analyzed or emitted (`"Self"` for top-level records at
    /// depth 0; `<RecordName>Self` — or `<RecordName>Self_2`, ... — at depth >= 1).
    pub fn currentSelfAlias(self: *const CppTranslator) []const u8 {
        if (self.record_self_aliases.items.len > 0) {
            return self.record_self_aliases.items[self.record_self_aliases.items.len - 1];
        }
        return "Self";
    }

    pub fn declVisibility(self: *const CppTranslator) []const u8 {
        return if (self.in_anonymous_ns > 0) "" else "pub ";
    }

    pub fn allocBlkLabel(self: *CppTranslator) ![]const u8 {
        const id = self.next_blk_id;
        self.next_blk_id += 1;
        return try self.arena.print("blk_{d}", .{id});
    }

    /// Returns the exact cached source text covering `node`'s byte range when
    /// both range endpoints live in the same file, or `null` otherwise.
    pub fn getNodeSourceText(self: *CppTranslator, node: std.json.Value) ?[]const u8 {
        const byte_range = ClangAst.getNodeByteRange(node) orelse return null;
        const file_path = byte_range.file orelse self.current_source_file orelse return null;
        return self.comments.getSourceSlice(file_path, byte_range.begin, byte_range.end);
    }

    pub fn getOrCreateNsScopeCounts(self: *CppTranslator) !*std.StringHashMapUnmanaged(usize) {
        const key = try self.qualifyWithCurrentNs("");
        const gop = try self.ns_scope_counts.getOrPut(self.arena, key);
        if (!gop.found_existing) {
            gop.value_ptr.* = .empty;
        }
        return gop.value_ptr;
    }

    pub fn qualifyWithCurrentNs(self: *CppTranslator, name: []const u8) ![]const u8 {
        var buf: std.ArrayList(u8) = .empty;
        for (self.ns_stack.items) |ns| {
            try buf.appendSlice(self.arena, ns);
            try buf.appendSlice(self.arena, "::");
        }
        try buf.appendSlice(self.arena, name);
        return try buf.toOwnedSlice(self.arena);
    }

    pub fn stripCurrentNamespace(self: *const CppTranslator, name: []const u8) []const u8 {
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

    pub fn recordDeclNs(self: *CppTranslator, id: []const u8) !void {
        if (id.len == 0 or self.ns_stack.items.len == 0) return;
        const copy = try self.arena.dupe([]const u8, self.ns_stack.items);
        try self.decl_ns_paths.put(self.arena, id, copy);
    }

    pub fn write(self: *CppTranslator, bytes: []const u8) !void {
        try self.out.appendSlice(self.arena, bytes);
    }

    pub fn print(self: *CppTranslator, comptime fmt: []const u8, args: anytype) !void {
        const s = try self.arena.print(fmt, args);
        try self.out.appendSlice(self.arena, s);
    }

    pub fn writeIndent(self: *CppTranslator, indent: usize) !void {
        for (0..indent) |_| {
            try self.out.appendSlice(self.arena, "    ");
        }
    }
};
