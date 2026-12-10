const std = @import("std");
const mem = std.mem;
const assert = std.debug.assert;
const CallingConvention = std.builtin.CallingConvention;

const aro = @import("aro");
const CToken = aro.Tokenizer.Token;
const Tree = aro.Tree;
const Node = Tree.Node;
const TokenIndex = Tree.TokenIndex;
const QualType = aro.QualType;
const Type = aro.TypeStore.Type;

const Analysis = @import("Analysis.zig");
const Comments = @import("Comments.zig");
const ast = @import("ast.zig");
const ZigNode = ast.Node;
const ZigTag = ZigNode.Tag;
const builtins = @import("builtins.zig");
const helpers = @import("helpers.zig");
const MacroTranslator = @import("MacroTranslator.zig");
const PatternList = @import("PatternList.zig");
const Scope = @import("Scope.zig");

const AnonymousRecordFieldNames = struct {
    pub const Key = struct {
        parent: QualType,
        field: QualType,
    };

    pub const Context = struct {
        pub fn hash(ctx: Context, key: Key) u64 {
            const auto_hash = std.hash_map.getAutoHashFn(Key, Context);
            return auto_hash(ctx, .{
                .parent = key.parent.unqualified(),
                .field = key.field.unqualified(),
            });
        }

        pub fn eql(ctx: Context, a: Key, b: Key) bool {
            const auto_eql = std.hash_map.getAutoEqlFn(Key, Context);
            return auto_eql(ctx, .{
                .parent = a.parent.unqualified(),
                .field = a.field.unqualified(),
            }, .{
                .parent = b.parent.unqualified(),
                .field = b.field.unqualified(),
            });
        }
    };
};

pub const QualTypeHashContext = struct {
    pub fn hash(ctx: QualTypeHashContext, key: QualType) u64 {
        const auto_hash = std.hash_map.getAutoHashFn(QualType, QualTypeHashContext);
        return auto_hash(ctx, key.unqualified());
    }

    pub fn eql(ctx: QualTypeHashContext, a: QualType, b: QualType) bool {
        const auto_eql = std.hash_map.getAutoEqlFn(QualType, QualTypeHashContext);
        return auto_eql(ctx, a.unqualified(), b.unqualified());
    }
};

pub const Error = std.mem.Allocator.Error;
pub const MacroProcessingError = Error || error{UnexpectedMacroToken};
pub const TypeError = Error || error{UnsupportedType};
pub const TransError = TypeError || error{ UnsupportedTranslation, SelfReferential };

/// Control when to treat a trailing array as a flexible array member.
/// Mirrors the -fstrict-flex-arrays=<n> compiler flag.
pub const StrictFlexArraysLevel = enum {
    /// Any trailing array member is a flexible array.
    @"0",
    /// Trailing arrays of size 0, 1, or undefined are flexible.
    @"1",
    /// Trailing arrays of size 0 or undefined are flexible (default).
    @"2",
    /// Only trailing arrays of undefined size are flexible.
    @"3",
};

const Translator = @This();

/// The C AST to be translated.
tree: *const Tree,
/// The compilation corresponding to the AST.
comp: *aro.Compilation,
/// The Preprocessor that produced the source for `tree`.
pp: *const aro.Preprocessor,

/// Should static functions be translated as `pub`.
pub_static: bool,
/// Should function bodies be translated.
func_bodies: bool,
/// Should macro names of literals be preserved.
keep_macro_literals: bool,
/// Should struct fields be default initialized.
default_init: bool,
/// Control when to treat a trailing array as a flexible array member.
strict_flex_arrays: StrictFlexArraysLevel,
/// Emit cleaner, more idiomatic Zig code (lazy preamble, filtered builtin
/// macros, preserved hex/bin radices, simplified shifts/rem/do-while(0)/null
/// comparisons, and reduced redundant `@as`/`@bitCast` noise).
idiomatic: bool,
/// When true (`-fexport-abi`), preserve C ABI (`export fn` / `export var` /
/// `export const` with C-compatible parameter types) for external-linkage
/// definitions even when `-fidiomatic` is enabled, so translated C libraries
/// can be linked cleanly as C ABI static/shared libraries.
export_abi: bool,

gpa: mem.Allocator,
arena: mem.Allocator,

alias_list: Scope.AliasList,
global_scope: *Scope.Root,
/// Running number used for creating new unique identifiers.
mangle_count: u32 = 0,

/// Typedef decl to translated decl identifier.
typedef_decls: std.AutoArrayHashMapUnmanaged(Node.Index, []const u8) = .empty,
/// Enum, struct and union type to translated decl identifier.
container_types: std.AutoArrayHashMapUnmanaged(QualType, []const u8) = .empty,
/// Table of record decls that have been demoted to opaques.
opaque_demotes: std.HashMapUnmanaged(QualType, void, QualTypeHashContext, std.hash_map.default_max_load_percentage) = .empty,
/// Table of unnamed enums and records that are child types of typedefs.
unnamed_typedefs: std.HashMapUnmanaged(QualType, []const u8, QualTypeHashContext, std.hash_map.default_max_load_percentage) = .empty,
/// Table of anonymous record to generated field names.
anonymous_record_field_names: std.HashMapUnmanaged(
    AnonymousRecordFieldNames.Key,
    []const u8,
    AnonymousRecordFieldNames.Context,
    std.hash_map.default_max_load_percentage,
) = .empty,

/// This one is different than the root scope's name table. This contains
/// a list of names that we found by visiting all the top level decls without
/// translating them. The other maps are updated as we translate; this one is updated
/// up front in a pre-processing step.
global_names: std.StringArrayHashMapUnmanaged(void) = .empty,

/// This is similar to `global_names`, but contains names which we would
/// *like* to use, but do not strictly *have* to if they are unavailable.
/// These are relevant to types, which ideally we would name like
/// 'struct_foo' with an alias 'foo', but if either of those names is taken,
/// may be mangled.
/// This is distinct from `global_names` so we can detect at a type
/// declaration whether or not the name is available.
weak_global_names: std.StringArrayHashMapUnmanaged(void) = .empty,

/// Set of identifiers known to refer to typedef declarations.
/// Used when parsing macros.
typedefs: std.StringArrayHashMapUnmanaged(void) = .empty,

/// Maps C tag-prefixed names (`"struct_Foo"`, `"union_Bar"`, `"enum_Baz"`) to
/// the actual Zig top-level declaration name emitted by `transRecordDecl` /
/// `transEnumDecl`. Used by `MacroTranslator` so macros referencing `struct Foo`
/// resolve to `Foo` when `-fidiomatic` same-name typedef deduplication omits
/// `struct_Foo` (or to mangled names like `struct_Foo_1`).
tag_type_names: std.StringHashMapUnmanaged([]const u8) = .empty,

/// The lhs lval of a compound assignment expression.
compound_assign_dummy: ?ZigNode = null,

/// Set of variables whose initializers are currently being translated.
/// Used to detect self-referential initializers.
wip_var_inits: std.AutoHashMapUnmanaged(Node.Index, void) = .empty,

/// Set of local `static` / `extern` variables whose initializers are currently
/// being translated inside their wrapper struct `const static_local_x = struct { var x = ...; };`.
/// Maps each variable's Aro `Node.Index` to its bare struct-field name so
/// self-referential C initializers such as `static void (*f)(void) = (void (*)(void))&f;`
/// reference `&f` directly at static initialization time instead of emitting a
/// broken runtime assignment to the wrapper struct type.
wip_static_local_inits: std.AutoHashMapUnmanaged(Node.Index, []const u8) = .empty,

/// Set of Aro `<builtin>` macro names transitively referenced by non-builtin
/// macros (e.g. `#define CHAR_BIT __CHAR_BIT__` in `<limits.h>`). Only
/// populated in idiomatic mode so referenced predefined macros are retained.
retained_builtin_macros: std.StringHashMapUnmanaged(void) = .empty,

/// Per-function Aro AST usage and structured-`goto` analysis for the function
/// currently being translated (saved/restored around nested `transFnDecl` calls).
fn_analysis: ?*const Analysis = null,

/// Whole-TU pointer, slice, struct-field, and ABI refinement analysis
/// (populated once in `translate` when `idiomatic == true`).
tu_info: ?Analysis.TuInfo = null,

/// Maps each parameter's Aro `Node.Index` in the current function to its
/// mangled Zig identifier name (saved/restored around `transFnDecl`).
/// Lets omitted slice-length parameters resolve to `<slice>.len` even when an
/// inner C block shadows the slice parameter's C name.
fn_param_zig_names: std.AutoHashMapUnmanaged(Node.Index, []const u8) = .empty,

/// Active optional-capture unwraps (`if (p) |val|` / `while (cur) |node|`)
/// mapping an optional pointer declaration's Aro `Node.Index` to its capture
/// identifier and unwrapped non-optional pointer kind.
active_unwraps: std.AutoHashMapUnmanaged(Node.Index, ActiveUnwrap) = .empty,

/// Set of local C89 induction variable `Node.Index`es in the current function
/// whose declaration (`size_t i;`) is elided because every use of the variable
/// is as the induction variable of one or more non-nested convertible
/// `for (i = start; i < end; i++)` loops (saved/restored around `transFnDecl`).
elided_for_vars: std.AutoHashMapUnmanaged(Node.Index, void) = .empty,

/// Active labeled-`switch` `goto` state-machine context for the current
/// function (populated only when structured forward-`goto` lowering failed and
/// `Analysis.GotoStateMachinePlan.valid == true`; saved/restored around `transFnDecl`).
goto_sm_state_label: ?[]const u8 = null,
goto_sm_label_tags: std.StringHashMapUnmanaged([]const u8) = .empty,
goto_sm_hoisted_vars: std.AutoHashMapUnmanaged(Node.Index, HoistedSmVar) = .empty,

/// Lazily-indexed per-file C source comments for `-fidiomatic` mode.
comments: Comments = .{},

const HoistedSmVar = union(enum) {
    /// Automatic local hoisted via `reserveMangledName` (never hijacking `block_scope` aliases).
    auto: []const u8,
    /// `static` / `extern` local wrapped in `const static_local_x = struct { var x ... };`
    /// with its alias moved out of `block_scope` into this exact `Node.Index` map.
    wrapped: struct { wrapper: []const u8, field: []const u8 },
};

const ActiveUnwrap = struct {
    capture_name: []const u8,
    kind: Analysis.PtrKind,
    used: *bool,
};

pub fn getMangle(t: *Translator) u32 {
    t.mangle_count += 1;
    return t.mangle_count;
}

/// Convert an `aro.Source.Location` to a 'file:line:column' string.
pub fn locStr(t: *Translator, loc: aro.Source.Location) ![]const u8 {
    const expanded = loc.expand(t.comp);
    const filename = expanded.path;

    const line = expanded.line_no;
    const col = expanded.col;

    return std.fmt.allocPrint(t.arena, "{s}:{d}:{d}", .{ filename, line, col });
}

fn maybeSuppressResult(t: *Translator, used: ResultUsed, result: ZigNode) TransError!ZigNode {
    if (used == .used) return result;
    return ZigTag.discard.create(t.arena, .{ .should_skip = false, .value = result });
}

pub fn addTopLevelDecl(t: *Translator, name: []const u8, decl_node: ZigNode) !void {
    const gop = try t.global_scope.sym_table.getOrPut(t.gpa, name);
    if (gop.found_existing) return; // Any duplicate decls are equivalent
    gop.value_ptr.* = decl_node;
    try t.global_scope.nodes.append(t.gpa, decl_node);
}

/// Emits any contiguous leading C source comments for `source_tok` (in
/// idiomatic mode) immediately before adding `decl_node` to `global_scope`.
/// Regular `//` comments are emitted ahead of `///` doc comments, and comments
/// are skipped when `name` is already registered so no comment is orphaned or
/// duplicated.
fn addTopLevelDeclWithComments(
    t: *Translator,
    source_tok: ?TokenIndex,
    name: []const u8,
    decl_node: ZigNode,
) !void {
    if (t.global_scope.sym_table.contains(name)) return;
    if (t.idiomatic) {
        if (source_tok) |tok| {
            const cm = try t.comments.extractLeading(t.arena, t.gpa, t.comp, t.tree, tok, true);
            if (cm.regular) |reg| {
                try t.global_scope.nodes.append(t.gpa, try ZigTag.comment.create(t.arena, reg));
            }
            if (cm.doc) |doc| {
                try t.global_scope.nodes.append(t.gpa, try ZigTag.doc_comment.create(t.arena, doc));
            }
        }
    }
    try t.addTopLevelDecl(name, decl_node);
}

/// Emits contiguous leading C source comments for a statement inside a
/// function body (always as regular `//` comments, never `///`, since Zig
/// forbids doc comments on statements).
fn appendStmtComments(t: *Translator, block: *Scope.Block, stmt_tok: TokenIndex) !void {
    if (!t.idiomatic) return;
    const cm = try t.comments.extractLeading(t.arena, t.gpa, t.comp, t.tree, stmt_tok, false);
    if (cm.regular) |reg| {
        try block.statements.append(t.gpa, try ZigTag.comment.create(t.arena, reg));
    }
}

fn fail(
    t: *Translator,
    err: anytype,
    source_loc: TokenIndex,
    comptime format: []const u8,
    args: anytype,
) (@TypeOf(err) || error{OutOfMemory}) {
    try t.warn(&t.global_scope.base, source_loc, format, args);
    return err;
}

pub fn failDecl(
    t: *Translator,
    scope: *Scope,
    tok_idx: TokenIndex,
    name: []const u8,
    comptime format: []const u8,
    args: anytype,
) Error!void {
    const loc = t.tree.tokens.items(.loc)[tok_idx];
    return t.failDeclExtra(scope, loc, name, format, args);
}

pub fn failDeclExtra(
    t: *Translator,
    scope: *Scope,
    loc: aro.Source.Location,
    name: []const u8,
    comptime format: []const u8,
    args: anytype,
) Error!void {
    // location
    // pub const name = @compileError(msg);
    const fail_msg = try std.fmt.allocPrint(t.arena, format, args);
    const fail_decl = try ZigTag.fail_decl.create(t.arena, .{
        .actual = name,
        .mangled = fail_msg,
        .local = scope.id != .root,
    });

    const str = try t.locStr(loc);
    const location_comment = try std.fmt.allocPrint(t.arena, "// {s}", .{str});
    const loc_node = try ZigTag.warning.create(t.arena, location_comment);

    if (scope.id == .root) {
        try t.addTopLevelDecl(name, fail_decl);
        try scope.appendNode(loc_node);
    } else {
        try scope.appendNode(fail_decl);
        try scope.appendNode(loc_node);

        const bs = try scope.findBlockScope(t);
        try bs.discardVariable(name);
    }
}

fn warn(t: *Translator, scope: *Scope, tok_idx: TokenIndex, comptime format: []const u8, args: anytype) !void {
    const loc = t.tree.tokens.items(.loc)[tok_idx];
    const str = try t.locStr(loc);
    const value = try std.fmt.allocPrint(t.arena, "// {s}: warning: " ++ format, .{str} ++ args);
    try scope.appendNode(try ZigTag.warning.create(t.arena, value));
}

pub const Options = struct {
    gpa: mem.Allocator,
    comp: *aro.Compilation,
    pp: *const aro.Preprocessor,
    tree: *const aro.Tree,
    module_libs: bool,
    pub_static: bool,
    func_bodies: bool,
    keep_macro_literals: bool,
    default_init: bool,
    strict_flex_arrays: StrictFlexArraysLevel,
    idiomatic: bool = false,
    export_abi: bool = false,
};

pub fn translate(options: Options) mem.Allocator.Error![]u8 {
    const gpa = options.gpa;
    var arena_allocator = std.heap.ArenaAllocator.init(gpa);
    defer arena_allocator.deinit();
    const arena = arena_allocator.allocator();

    var translator: Translator = .{
        .gpa = gpa,
        .arena = arena,
        .alias_list = .empty,
        .global_scope = try arena.create(Scope.Root),
        .comp = options.comp,
        .pp = options.pp,
        .tree = options.tree,
        .pub_static = options.pub_static,
        .func_bodies = options.func_bodies,
        .keep_macro_literals = options.keep_macro_literals,
        .default_init = options.default_init,
        .strict_flex_arrays = options.strict_flex_arrays,
        .idiomatic = options.idiomatic,
        .export_abi = options.export_abi,
    };
    translator.global_scope.* = Scope.Root.init(&translator);
    defer {
        translator.typedef_decls.deinit(gpa);
        translator.container_types.deinit(gpa);
        translator.alias_list.deinit(gpa);
        translator.global_names.deinit(gpa);
        translator.weak_global_names.deinit(gpa);
        translator.opaque_demotes.deinit(gpa);
        translator.unnamed_typedefs.deinit(gpa);
        translator.anonymous_record_field_names.deinit(gpa);
        translator.typedefs.deinit(gpa);
        translator.tag_type_names.deinit(gpa);
        translator.global_scope.deinit();
        translator.wip_var_inits.deinit(gpa);
        translator.wip_static_local_inits.deinit(gpa);
        translator.retained_builtin_macros.deinit(gpa);
        if (translator.tu_info) |*info| info.deinit(gpa);
        translator.fn_param_zig_names.deinit(gpa);
        translator.active_unwraps.deinit(gpa);
        translator.comments.deinit(gpa);
    }

    if (translator.idiomatic) {
        try translator.collectRetainedBuiltinMacros();
        translator.tu_info = try Analysis.TuInfo.analyze(
            gpa,
            options.tree,
            options.comp,
            options.pp,
            options.func_bodies,
            options.export_abi,
        );
    }

    try translator.prepopulateGlobalNameTable();
    try translator.transTopLevelDecls();

    // Insert empty line before macros.
    try translator.global_scope.nodes.append(gpa, try ZigTag.warning.create(arena, "\n"));

    try translator.transMacros();

    for (translator.alias_list.items) |alias| {
        if (!translator.global_scope.sym_table.contains(alias.alias)) {
            const node = try ZigTag.alias.create(arena, .{ .actual = alias.alias, .mangled = alias.name });
            try translator.addTopLevelDecl(alias.alias, node);
        }
    }

    try translator.global_scope.processContainerMemberFns();

    var allocating: std.Io.Writer.Allocating = .init(gpa);
    defer allocating.deinit();

    if (translator.idiomatic) {
        // In idiomatic mode, only emit preamble declarations that are actually
        // referenced by the translated AST so simple C files have zero boilerplate.
        const usage = ast.scanPreambleUsage(translator.global_scope.nodes.items);
        if (usage.std) {
            allocating.writer.writeAll("const std = @import(\"std\");\n") catch return error.OutOfMemory;
        }
        if (usage.root) {
            allocating.writer.writeAll("const __root = @This();\n") catch return error.OutOfMemory;
        }
        if (usage.builtin) {
            allocating.writer.writeAll("pub const __builtin = @import(\"std\").zig.c_translation.builtins;\n") catch return error.OutOfMemory;
        }
        if (usage.helpers) {
            allocating.writer.writeAll("pub const __helpers = @import(\"std\").zig.c_translation.helpers;\n") catch return error.OutOfMemory;
        }
    } else {
        allocating.writer.writeAll(
            \\const __root = @This();
            \\pub const __builtin = @import("std").zig.c_translation.builtins;
            \\pub const __helpers = @import("std").zig.c_translation.helpers;
            \\
        ) catch return error.OutOfMemory;
    }

    var zig_ast = try ast.render(gpa, translator.global_scope.nodes.items);
    defer {
        gpa.free(zig_ast.source);
        zig_ast.deinit(gpa);
    }
    zig_ast.render(gpa, &allocating.writer, .{}) catch return error.OutOfMemory;
    return allocating.toOwnedSlice();
}

fn prepopulateGlobalNameTable(t: *Translator) !void {
    // In idiomatic mode, collect all non-typedef value-namespace global names
    // (functions, global variables, enum constants, and active C macros) so
    // same-name `typedef struct/union/enum Foo { ... } Foo;` deduplication
    // never collides with a value/macro declaration of the same name.
    var non_typedef_value_names: std.StringHashMapUnmanaged(void) = .empty;
    defer non_typedef_value_names.deinit(t.gpa);
    if (t.idiomatic) {
        for (t.tree.root_decls.items) |decl| {
            switch (decl.get(t.tree)) {
                .function, .variable => {
                    try non_typedef_value_names.put(t.gpa, t.tree.tokSlice(decl.tok(t.tree)), {});
                },
                .enum_decl => |ed| {
                    const enum_ty = ed.container_qt.base(t.comp).type.@"enum";
                    for (enum_ty.fields) |field| {
                        try non_typedef_value_names.put(t.gpa, field.name.lookup(t.comp), {});
                    }
                },
                else => {},
            }
        }
        for (t.pp.defines.keys(), t.pp.defines.values()) |name, macro| {
            if (macro.isBuiltin()) continue;
            if (t.shouldSkipBuiltinMacro(name, macro)) continue;
            if (!t.isSelfDefinedMacro(name, macro)) {
                try non_typedef_value_names.put(t.gpa, name, {});
            }
        }
    }

    for (t.tree.root_decls.items) |decl| {
        switch (decl.get(t.tree)) {
            .typedef => |typedef_decl| {
                const decl_name = t.tree.tokSlice(typedef_decl.name_tok);
                try t.global_names.put(t.gpa, decl_name, {});

                // Check for typedefs with unnamed enum/record child types, or
                // (in idiomatic mode) same-name `typedef struct/union/enum Foo Foo;`.
                const base = typedef_decl.qt.base(t.comp);
                const is_unnamed_child = switch (base.type) {
                    .@"enum" => |enum_ty| enum_ty.name.lookup(t.comp)[0] == '(',
                    .@"struct", .@"union" => |record_ty| record_ty.name.lookup(t.comp)[0] == '(',
                    else => false,
                };
                const is_same_name_dedup = blk: {
                    if (!t.idiomatic or is_unnamed_child) break :blk false;
                    if (typedef_decl.qt.@"const" or typedef_decl.qt.@"volatile" or typedef_decl.qt.restrict) break :blk false;
                    if (builtin_typedef_map.has(decl_name)) break :blk false;
                    if (non_typedef_value_names.contains(decl_name)) break :blk false;
                    const tag_name: []const u8 = switch (typedef_decl.qt.type(t.comp)) {
                        .@"enum" => |enum_ty| enum_ty.name.lookup(t.comp),
                        .@"struct", .@"union" => |record_ty| record_ty.name.lookup(t.comp),
                        else => break :blk false,
                    };
                    break :blk mem.eql(u8, decl_name, tag_name);
                };
                if (!is_unnamed_child and !is_same_name_dedup) continue;

                const gop = try t.unnamed_typedefs.getOrPut(t.gpa, base.qt.unqualified());
                if (gop.found_existing) {
                    // C11 permits duplicate identical `typedef struct Foo Foo;`:
                    // suppress the redundant redeclaration, while still letting
                    // distinct aliases (`typedef struct Foo Foo, Bar;`) emit `Bar`.
                    if (t.idiomatic and mem.eql(u8, gop.value_ptr.*, decl_name)) {
                        try t.typedef_decls.put(t.gpa, decl, decl_name);
                        try t.typedefs.put(t.gpa, decl_name, {});
                    }
                    continue;
                }
                gop.value_ptr.* = decl_name;
                try t.typedef_decls.put(t.gpa, decl, decl_name);
                try t.typedefs.put(t.gpa, decl_name, {});
            },

            .struct_decl,
            .union_decl,
            .struct_forward_decl,
            .union_forward_decl,
            .enum_decl,
            .enum_forward_decl,
            => {
                const decl_qt = decl.qt(t.tree);
                const prefix, const name = switch (decl_qt.base(t.comp).type) {
                    .@"struct" => |struct_ty| .{ "struct", struct_ty.name.lookup(t.comp) },
                    .@"union" => |union_ty| .{ "union", union_ty.name.lookup(t.comp) },
                    .@"enum" => |enum_ty| .{ "enum", enum_ty.name.lookup(t.comp) },
                    else => unreachable,
                };
                const prefixed_name = try std.fmt.allocPrint(t.arena, "{s}_{s}", .{ prefix, name });
                // `name` and `prefixed_name` are the preferred names for this type.
                // However, we can name it anything else if necessary, so these are "weak names".
                try t.weak_global_names.ensureUnusedCapacity(t.gpa, 2);
                t.weak_global_names.putAssumeCapacity(name, {});
                t.weak_global_names.putAssumeCapacity(prefixed_name, {});
            },

            .function, .variable => {
                const decl_name = t.tree.tokSlice(decl.tok(t.tree));
                try t.global_names.put(t.gpa, decl_name, {});
            },
            .static_assert => {},
            .empty_decl => {},
            .global_asm => {},
            else => unreachable,
        }
    }

    for (t.pp.defines.keys(), t.pp.defines.values()) |name, macro| {
        if (macro.isBuiltin()) continue;
        if (t.shouldSkipBuiltinMacro(name, macro)) continue;
        if (!t.isSelfDefinedMacro(name, macro)) {
            try t.global_names.put(t.gpa, name, {});
        }
    }
}

/// Returns true if `macro` originates from Aro's predefined `<builtin>` macro
/// buffer rather than user source files or `<command line>` `-D` definitions.
fn isBuiltinSourceMacro(t: *const Translator, macro: aro.Preprocessor.Macro) bool {
    if (macro.loc.id == aro.Source.Id.generated or macro.loc.id == aro.Source.Id.unused) return true;
    const source = t.comp.getSource(macro.loc.id);
    return mem.eql(u8, source.path, "<builtin>");
}

/// Returns true when `macro` should be omitted in idiomatic mode: it originates
/// from Aro's `<builtin>` buffer and is NOT transitively referenced by any
/// non-builtin macro (such as `<limits.h>`'s `#define CHAR_BIT __CHAR_BIT__`).
fn shouldSkipBuiltinMacro(t: *const Translator, name: []const u8, macro: aro.Preprocessor.Macro) bool {
    if (!t.idiomatic) return false;
    if (!t.isBuiltinSourceMacro(macro)) return false;
    return !t.retained_builtin_macros.contains(name);
}

/// Walks all non-builtin macros and collects the transitive closure of
/// `<builtin>` macro names referenced in their token lists so idiomatic mode
/// keeps only the predefined macros actually required by user or header macros.
fn collectRetainedBuiltinMacros(t: *Translator) Error!void {
    var worklist: std.ArrayList([]const u8) = .empty;
    defer worklist.deinit(t.gpa);

    for (t.pp.defines.keys(), t.pp.defines.values()) |name, macro| {
        if (macro.isBuiltin()) continue;
        if (t.isBuiltinSourceMacro(macro)) continue;
        if (t.isSelfDefinedMacro(name, macro)) continue;
        try t.scanMacroTokensForBuiltins(macro.tokens, &worklist);
    }

    while (worklist.pop()) |builtin_name| {
        const macro = t.pp.defines.get(builtin_name) orelse continue;
        try t.scanMacroTokensForBuiltins(macro.tokens, &worklist);
    }
}

fn scanMacroTokensForBuiltins(
    t: *Translator,
    tokens: []const CToken,
    worklist: *std.ArrayList([]const u8),
) Error!void {
    var skip_next_ident = false;
    for (tokens) |tok| {
        switch (tok.id) {
            .invalid, .whitespace, .comment, .macro_ws => continue,
            .period, .arrow => {
                skip_next_ident = true;
                continue;
            },
            .identifier, .extended_identifier => {
                if (skip_next_ident) {
                    skip_next_ident = false;
                    continue;
                }
                const ident = t.pp.tokSlice(tok);
                if (t.pp.defines.get(ident)) |ref_macro| {
                    if (!ref_macro.isBuiltin() and t.isBuiltinSourceMacro(ref_macro)) {
                        const gop = try t.retained_builtin_macros.getOrPut(t.gpa, ident);
                        if (!gop.found_existing) {
                            try worklist.append(t.gpa, ident);
                        }
                    }
                }
            },
            else => skip_next_ident = false,
        }
    }
}

/// Determines whether macro is of the form: `#define FOO FOO` (Possibly with trailing tokens)
/// Macros of this form will not be translated.
fn isSelfDefinedMacro(t: *Translator, name: []const u8, macro: aro.Preprocessor.Macro) bool {
    if (macro.is_func) return false;

    if (macro.tokens.len < 1) return false;
    const first_tok = macro.tokens[0];

    const source = t.comp.getSource(macro.loc.id);
    const slice = source.buf[first_tok.start..first_tok.end];

    return std.mem.eql(u8, name, slice);
}

// =======================
// Declaration translation
// =======================

fn transTopLevelDecls(t: *Translator) !void {
    for (t.tree.root_decls.items) |decl| {
        try t.transDecl(&t.global_scope.base, decl);
    }
}

fn transDecl(t: *Translator, scope: *Scope, decl: Node.Index) !void {
    switch (decl.get(t.tree)) {
        .typedef => |typedef_decl| {
            // Implicit typedefs are translated only if referenced.
            if (typedef_decl.implicit) return;
            try t.transTypeDef(scope, decl);
        },

        .struct_decl, .union_decl => |record_decl| {
            try t.transRecordDecl(scope, record_decl.container_qt);
        },

        .struct_forward_decl, .union_forward_decl => |record_decl| {
            if (record_decl.definition) |some| {
                return t.transDecl(scope, some);
            }
            try t.transRecordDecl(scope, record_decl.container_qt);
        },

        .enum_decl => |enum_decl| {
            try t.transEnumDecl(scope, enum_decl.container_qt);
        },

        .enum_forward_decl => |enum_decl| {
            if (enum_decl.definition) |some| {
                return t.transDecl(scope, some);
            }
            try t.transEnumDecl(scope, enum_decl.container_qt);
        },

        .enum_field,
        .record_field,
        => return,

        .function => |function| {
            // If there is going to be a definition later, wait until we reach it before
            // generating it. This works because Zig has order independent analysis and
            // is fine with the definition appearing later. However, since C has order
            // dependent analysis, we cannot safely emit the definition yet, since we
            // first need to translate any declarations that appear before the definition.
            if (function.definition == null) {
                try t.transFnDecl(scope, function, decl);
            }
        },

        .variable => |variable| {
            if (variable.definition != null) return;
            try t.transVarDecl(scope, variable, decl);
        },
        .static_assert => |static_assert| {
            try t.transStaticAssert(&t.global_scope.base, static_assert);
        },
        .global_asm => |global_asm| {
            try t.transGlobalAsm(&t.global_scope.base, global_asm);
        },
        .empty_decl => {},
        else => unreachable,
    }
}

pub const builtin_typedef_map = std.StaticStringMap([]const u8).initComptime(.{
    .{ "uint8_t", "u8" },
    .{ "int8_t", "i8" },
    .{ "uint16_t", "u16" },
    .{ "int16_t", "i16" },
    .{ "uint24_t", "u24" },
    .{ "int24_t", "i24" },
    .{ "uint32_t", "u32" },
    .{ "int32_t", "i32" },
    .{ "uint48_t", "u48" },
    .{ "int48_t", "i48" },
    .{ "uint64_t", "u64" },
    .{ "int64_t", "i64" },
    .{ "intptr_t", "isize" },
    .{ "uintptr_t", "usize" },
    .{ "ssize_t", "isize" },
    .{ "size_t", "usize" },
});

fn transTypeDef(t: *Translator, scope: *Scope, typedef_node: Node.Index) Error!void {
    const typedef_decl = typedef_node.get(t.tree).typedef;
    if (t.typedef_decls.get(typedef_node)) |_| {
        // When a same-name typedef (`typedef struct Foo Foo;`) was deduplicated
        // in `prepopulateGlobalNameTable`, ensure the underlying container/enum
        // declaration is emitted even if no separate tag decl exists in `root_decls`.
        if (t.idiomatic and scope.id == .root) {
            const base = typedef_decl.qt.base(t.comp);
            switch (base.type) {
                .@"struct", .@"union" => try t.transRecordDecl(scope, base.qt),
                .@"enum" => try t.transEnumDecl(scope, base.qt),
                else => {},
            }
        }
        return; // Avoid processing this decl twice
    }

    const toplevel = scope.id == .root;
    const bs: *Scope.Block = if (!toplevel) try scope.findBlockScope(t) else undefined;

    var name: []const u8 = t.tree.tokSlice(typedef_decl.name_tok);
    try t.typedefs.put(t.gpa, name, {});

    if (builtin_typedef_map.get(name)) |builtin| {
        return t.typedef_decls.putNoClobber(t.gpa, typedef_node, builtin);
    }
    if (!toplevel) name = try bs.makeMangledName(name);
    try t.typedef_decls.putNoClobber(t.gpa, typedef_node, name);

    const typedef_loc = typedef_decl.name_tok;
    const init_node = t.transType(scope, typedef_decl.qt, typedef_loc) catch |err| switch (err) {
        error.UnsupportedType => {
            return t.failDecl(scope, typedef_loc, name, "unable to resolve typedef child type", .{});
        },
        error.OutOfMemory => |e| return e,
    };

    const payload = try t.arena.create(ast.Payload.SimpleVarDecl);
    payload.* = .{
        .base = .{ .tag = if (toplevel) .pub_var_simple else .var_simple },
        .data = .{
            .name = name,
            .init = init_node,
        },
    };
    const node = ZigNode.initPayload(&payload.base);

    if (toplevel) {
        try t.addTopLevelDeclWithComments(typedef_decl.name_tok, name, node);
    } else {
        try scope.appendNode(node);
        try bs.discardVariable(name);
    }
}

fn mangleWeakGlobalName(t: *Translator, want_name: []const u8) Error![]const u8 {
    var cur_name = want_name;

    if (!t.weak_global_names.contains(want_name)) {
        // This type wasn't noticed by the name detection pass, so nothing has been treating this as
        // a weak global name. We must mangle it to avoid conflicts with locals.
        cur_name = try std.fmt.allocPrint(t.arena, "{s}_{d}", .{ want_name, t.getMangle() });
    }

    while (t.global_names.contains(cur_name)) {
        cur_name = try std.fmt.allocPrint(t.arena, "{s}_{d}", .{ want_name, t.getMangle() });
    }
    return cur_name;
}

fn transRecordDecl(t: *Translator, scope: *Scope, record_qt: QualType) Error!void {
    const base = record_qt.base(t.comp);
    const record_ty: Type.Record = switch (base.type) {
        .@"struct", .@"union" => |record_ty| record_ty,
        else => unreachable,
    };

    if (t.container_types.get(base.qt.unqualified())) |_|
        return; // Avoid processing this decl twice

    const toplevel = scope.id == .root;
    const bs: *Scope.Block = if (!toplevel) try scope.findBlockScope(t) else undefined;

    const container_kind: ZigTag = if (base.type == .@"union") .@"union" else .@"struct";
    const container_kind_name = @tagName(container_kind);

    const orig_tag_name = record_ty.name.lookup(t.comp);
    const orig_is_anon = record_ty.isAnonymous(t.comp);
    var bare_name = orig_tag_name;
    var is_unnamed = false;
    var name = bare_name;

    if (t.unnamed_typedefs.get(base.qt.unqualified())) |typedef_name| {
        bare_name = typedef_name;
        name = typedef_name;
    } else {
        if (orig_is_anon) {
            bare_name = try std.fmt.allocPrint(t.arena, "unnamed_{d}", .{t.getMangle()});
            is_unnamed = true;
        }
        name = try std.fmt.allocPrint(t.arena, "{s}_{s}", .{ container_kind_name, bare_name });
        if (toplevel and !is_unnamed) {
            name = try t.mangleWeakGlobalName(name);
        }
    }
    if (!toplevel) name = try bs.makeMangledName(name);
    try t.container_types.putNoClobber(t.gpa, base.qt.unqualified(), name);
    if (toplevel and !orig_is_anon) {
        const tag_key = try std.fmt.allocPrint(t.arena, "{s}_{s}", .{ container_kind_name, orig_tag_name });
        try t.tag_type_names.put(t.gpa, tag_key, name);
    }

    const is_pub = toplevel and !is_unnamed;
    const init_node = init: {
        if (record_ty.layout == null) {
            try t.opaque_demotes.put(t.gpa, base.qt, {});
            break :init ZigTag.opaque_literal.init();
        }

        // In idiomatic mode, lower layout-verified C bitfield structs to native
        // Zig `packed struct(uN)` or `extern struct` containing byte-aligned
        // `packed struct(uW)` storage units instead of demoting to `opaque {}`.
        if (t.idiomatic and container_kind == .@"struct") {
            if (t.tu_info) |*tu| {
                if (tu.getBitfieldLayout(t.comp, base.qt)) |bf_layout| {
                    if (try t.buildBitfieldContainer(scope, base.qt, record_ty, bf_layout)) |bf_node| {
                        break :init bf_node;
                    }
                }
            }
        }

        var fields: std.ArrayList(ast.Payload.Container.Field) = .empty;
        defer fields.deinit(t.gpa);
        try fields.ensureUnusedCapacity(t.gpa, record_ty.fields.len);

        var functions: std.ArrayList(ZigNode) = .empty;
        defer functions.deinit(t.gpa);

        const head_field_alignment = t.headFieldAlignment(record_ty);
        var unnamed_field_count: u32 = 0;
        for (record_ty.fields, 0..) |field, field_index| {
            const field_loc = field.name_tok;

            // Demote record to opaque if it contains a bitfield
            if (field.bit_width != .null) {
                try t.opaque_demotes.put(t.gpa, base.qt, {});
                try t.warn(scope, field_loc, "{s} demoted to opaque type - has bitfield", .{container_kind_name});
                break :init ZigTag.opaque_literal.init();
            }

            var field_name = field.name.lookup(t.comp);
            if (field.name_tok == 0) {
                field_name = try std.fmt.allocPrint(t.arena, "unnamed_{d}", .{unnamed_field_count});
                unnamed_field_count += 1;
                try t.anonymous_record_field_names.put(t.gpa, .{
                    .parent = base.qt,
                    .field = field.qt,
                }, field_name);
            }

            const field_type = field_type: {
                // Check if this is a flexible array member.
                flexible: {
                    if (field_index != record_ty.fields.len - 1 and container_kind != .@"union") break :flexible;
                    const array_ty = field.qt.get(t.comp, .array) orelse break :flexible;
                    if (!t.isFlexibleArrayLen(array_ty.len)) break :flexible;

                    const elem_type = t.transType(scope, array_ty.elem, field_loc) catch |err| switch (err) {
                        error.UnsupportedType => break :flexible,
                        else => |e| return e,
                    };
                    const backing_array_len: usize = switch (array_ty.len) {
                        .fixed => |n| @intCast(n),
                        else => 0,
                    };
                    const backing_array = try ZigTag.array_type.create(t.arena, .{ .len = backing_array_len, .elem_type = elem_type });

                    const member_name = field_name;
                    field_name = try std.fmt.allocPrint(t.arena, "_{s}", .{field_name});

                    const member = try t.createFlexibleMemberFn(member_name, field_name);
                    try functions.append(t.gpa, member);

                    break :field_type backing_array;
                }

                const refined_field_kind: Analysis.PtrKind = if (t.idiomatic and container_kind == .@"struct") blk_rf: {
                    if (t.tu_info) |*tu| {
                        break :blk_rf tu.getFieldKind(base.qt.unqualified(), @intCast(field_index));
                    }
                    break :blk_rf .c_ptr;
                } else .c_ptr;

                break :field_type (if (refined_field_kind != .c_ptr)
                    t.transPointerTypeWithKind(scope, field.qt, refined_field_kind, field_loc)
                else
                    t.transType(scope, field.qt, field_loc)) catch |err| switch (err) {
                    error.UnsupportedType => {
                        try t.opaque_demotes.put(t.gpa, base.qt, {});
                        try t.warn(scope, field.name_tok, "{s} demoted to opaque type - unable to translate type of field {s}", .{
                            container_kind_name,
                            field_name,
                        });
                        break :init ZigTag.opaque_literal.init();
                    },
                    else => |e| return e,
                };
            };

            // Demote record to opaque if it contains an opaque field
            if (t.typeWasDemotedToOpaque(field.qt)) {
                try t.opaque_demotes.put(t.gpa, base.qt, {});
                try t.warn(scope, field_loc, "{s} demoted to opaque type - has opaque field", .{container_kind_name});
                break :init ZigTag.opaque_literal.init();
            }

            // C99 introduced designated initializers for structs. Omitted fields are implicitly
            // initialized to zero. Some C APIs are designed with this in mind. Defaulting to zero
            // values for translated struct fields permits Zig code to comfortably use such an API.
            const default_value = if (t.default_init and container_kind == .@"struct")
                try t.createZeroValueNode(field.qt, field_type, .no_as)
            else
                null;

            const field_cm: Comments.ExtractedComment = if (t.idiomatic and field.name_tok != 0)
                try t.comments.extractLeading(t.arena, t.gpa, t.comp, t.tree, field.name_tok, true)
            else
                .{};

            fields.appendAssumeCapacity(.{
                .name = field_name,
                .type = field_type,
                .alignment = t.alignmentForField(record_ty, head_field_alignment, field_index),
                .default_value = default_value,
                .comment = field_cm.regular,
                .doc_comment = field_cm.doc,
            });
        }

        // A record is empty if it has no fields or only flexible array fields.
        if (record_ty.fields.len == functions.items.len and
            t.comp.target.os.tag == .windows and t.comp.target.abi == .msvc)
        {
            // In MSVC empty records have the same size as their alignment.
            const padding_bits = record_ty.layout.?.size_bits;
            const alignment_bits = record_ty.layout.?.field_alignment_bits;

            try fields.append(t.gpa, .{
                .name = "_padding",
                .type = try ZigTag.type.create(t.arena, try std.fmt.allocPrint(t.arena, "u{d}", .{padding_bits})),
                .alignment = @divExact(alignment_bits, 8),
                .default_value = if (t.default_init and container_kind == .@"struct")
                    ZigTag.zero_literal.init()
                else
                    null,
            });
        }

        const container_payload = try t.arena.create(ast.Payload.Container);
        container_payload.* = .{
            .base = .{ .tag = container_kind },
            .data = .{
                .layout = .@"extern",
                .fields = try t.arena.dupe(ast.Payload.Container.Field, fields.items),
                .decls = try t.arena.dupe(ZigNode, functions.items),
            },
        };
        break :init ZigNode.initPayload(&container_payload.base);
    };

    const payload = try t.arena.create(ast.Payload.SimpleVarDecl);
    payload.* = .{
        .base = .{ .tag = if (is_pub) .pub_var_simple else .var_simple },
        .data = .{
            .name = name,
            .init = init_node,
        },
    };
    const node = ZigNode.initPayload(&payload.base);
    if (toplevel) {
        const rec_tok: ?TokenIndex = if (record_ty.decl_node.unpack()) |dn| dn.tok(t.tree) else null;
        try t.addTopLevelDeclWithComments(rec_tok, name, node);
        // Only add the alias if the name is available *and* it was caught by
        // name detection. Don't bother performing a weak mangle, since a
        // mangled name is of no real use here.
        if (!is_unnamed and !t.global_names.contains(bare_name) and t.weak_global_names.contains(bare_name))
            try t.alias_list.append(t.gpa, .{ .alias = bare_name, .name = name });
        try t.global_scope.container_member_fns_map.put(t.gpa, base.qt.unqualified(), .{
            .container_decl_ptr = &payload.data.init,
        });
    } else {
        try scope.appendNode(node);
        try bs.discardVariable(name);
    }
}

fn transFnDecl(t: *Translator, scope: *Scope, function: Node.Function, decl_node: Node.Index) Error!void {
    const func_ty = function.qt.get(t.comp, .func).?;

    const fn_name = t.tree.tokSlice(function.name_tok);
    if (scope.getAlias(fn_name) != null or t.global_scope.containsNow(fn_name))
        return; // Avoid processing this decl twice

    const fn_decl_loc = function.name_tok;
    const has_body = function.body != null and func_ty.kind != .variadic and t.func_bodies;
    if (function.body != null and func_ty.kind == .variadic) {
        try t.warn(scope, function.name_tok, "TODO unable to translate variadic function, demoted to extern", .{});
    }

    // TODO actually set with @export/@extern
    const linkage = t.tree.linkage(decl_node);
    if (linkage != .strong) {
        try t.warn(scope, fn_decl_loc, "TODO {s} linkage ignored", .{@tagName(linkage)});
    }

    const is_always_inline = has_body and t.tree.attr_map.getAttribute(decl_node, .always_inline) != null;
    const tu_fn_info: ?Analysis.FnInfo = if (t.idiomatic) blk_fi: {
        if (t.tu_info) |*tu| break :blk_fi tu.getFnInfo(decl_node);
        break :blk_fi null;
    } else null;
    const use_native_zig_fn = t.idiomatic and has_body and tu_fn_info != null and !tu_fn_info.?.keep_c_abi;
    const is_export = if (use_native_zig_fn)
        false
    else if (t.idiomatic and has_body and tu_fn_info != null and !tu_fn_info.?.keep_export)
        false
    else
        !function.static and has_body and !is_always_inline and !function.@"inline" and linkage == .strong;
    const param_kinds: []const Analysis.PtrKind = if (use_native_zig_fn) tu_fn_info.?.param_kinds else &.{};

    const proto_ctx: FnProtoContext = .{
        .fn_name = fn_name,
        .is_always_inline = is_always_inline,
        .is_extern = !has_body,
        .is_export = is_export,
        .is_pub = scope.id == .root and (!function.static or t.pub_static),
        .has_body = has_body,
        .native_callconv = use_native_zig_fn,
        .param_kinds = param_kinds,
        .cc = if (is_always_inline) .c else t.transCallingConvention(func_ty.cc) catch
            return t.failDecl(scope, fn_decl_loc, fn_name, "TODO {s}", .{@tagName(func_ty.cc)}),
        .linksection_string = if (t.tree.attr_map.getAttribute(decl_node, .section)) |attr| attr.args.section else null,
        .alignment = t.tree.attr_map.requestedAlignment(decl_node, t.comp) orelse null,
        .noreturn = t.tree.attr_map.hasAttribute(decl_node, .noreturn),
    };

    const proto_node = t.transFnType(&t.global_scope.base, func_ty, fn_decl_loc, proto_ctx) catch |err| switch (err) {
        error.UnsupportedType => {
            return t.failDecl(scope, fn_decl_loc, fn_name, "unable to resolve prototype of function", .{});
        },
        error.OutOfMemory => |e| return e,
    };

    if (is_always_inline and func_ty.cc != .default) {
        try t.warn(&t.global_scope.base, fn_decl_loc, "{s} calling convention ignored on inline function", .{@tagName(func_ty.cc)});
    }

    const proto_payload = proto_node.castTag(.func).?;
    if (!has_body) {
        if (scope.id != .root) {
            const bs: *Scope.Block = try scope.findBlockScope(t);
            const mangled_name = try bs.createMangledName(fn_name, false, Scope.Block.extern_local_prefix);
            const wrapped = try ZigTag.wrapped_local.create(t.arena, .{ .name = mangled_name, .init = proto_node });
            try scope.appendNode(wrapped);
            try bs.discardVariable(mangled_name);
            return;
        }
        try t.global_scope.addMemberFunction(func_ty, proto_payload);
        return t.addTopLevelDeclWithComments(fn_decl_loc, fn_name, proto_node);
    }

    // actual function definition with body
    const body_node = function.body.?;
    const body_stmt = body_node.get(t.tree).compound_stmt;

    var analysis = try Analysis.analyze(t.gpa, t.tree, t.comp, body_node);
    defer analysis.deinit(t.gpa);
    const prev_analysis = t.fn_analysis;
    t.fn_analysis = &analysis;
    defer t.fn_analysis = prev_analysis;

    const prev_param_names = t.fn_param_zig_names;
    t.fn_param_zig_names = .empty;
    defer {
        t.fn_param_zig_names.deinit(t.gpa);
        t.fn_param_zig_names = prev_param_names;
    }

    const prev_unwraps = t.active_unwraps;
    t.active_unwraps = .empty;
    defer {
        t.active_unwraps.deinit(t.gpa);
        t.active_unwraps = prev_unwraps;
    }

    const prev_elided_for_vars = t.elided_for_vars;
    t.elided_for_vars = .empty;
    defer {
        t.elided_for_vars.deinit(t.gpa);
        t.elided_for_vars = prev_elided_for_vars;
    }
    if (t.idiomatic) {
        try t.collectElidableC89ForVars(body_node);
    }

    var block_scope = try Scope.Block.init(t, &t.global_scope.base, false);
    block_scope.return_type = func_ty.return_type;
    defer block_scope.deinit();

    var zig_param_idx: usize = 0;
    for (func_ty.params, 0..) |param_info, c_param_idx| {
        if (c_param_idx < param_kinds.len and param_kinds[c_param_idx] == .slice_len_omitted) {
            // Absorbed into the preceding slice parameter (`slice.len`).
            continue;
        }
        const param = &proto_payload.data.params[zig_param_idx];
        zig_param_idx += 1;

        const param_name = param.name orelse {
            if (use_native_zig_fn) {
                var fallback_ctx = proto_ctx;
                fallback_ctx.is_extern = true;
                fallback_ctx.is_export = false;
                fallback_ctx.is_always_inline = false;
                fallback_ctx.has_body = false;
                fallback_ctx.native_callconv = false;
                fallback_ctx.param_kinds = &.{};
                if (t.transFnType(&t.global_scope.base, func_ty, fn_decl_loc, fallback_ctx)) |fb_proto| {
                    try t.warn(&t.global_scope.base, fn_decl_loc, "function {s} parameter has no name, demoted to extern", .{fn_name});
                    return t.addTopLevelDecl(fn_name, fb_proto);
                } else |_| {}
            }
            proto_payload.data.is_extern = true;
            proto_payload.data.is_export = false;
            proto_payload.data.is_inline = false;
            try t.warn(&t.global_scope.base, fn_decl_loc, "function {s} parameter has no name, demoted to extern", .{fn_name});
            return t.addTopLevelDecl(fn_name, proto_node);
        };

        // K&R definition with a compatible ANSI prototype (C99 §6.7.5.3p15) may
        // carry a promoted signature type (`param_info.qt`, e.g. `int`/`double`)
        // while the body's declared parameter node (`decl_param_qt`, e.g.
        // `short`/`char`/`float`) is narrower. Reconcile by accepting `arg_x` at
        // the prototype ABI type and converting to the declared local type on entry.
        const decl_param_qt: QualType = if (param_info.node.unpack()) |pn|
            pn.get(t.tree).param.qt
        else
            param_info.qt;
        const kr_narrowed = !decl_param_qt.eql(param_info.qt, t.comp);

        // In idiomatic mode, omit the `arg_x` mutable shadow copy whenever the
        // parameter is never mutated, never address-taken, and not `volatile`.
        const is_const = blk: {
            if (decl_param_qt.@"const" or param_info.qt.@"const") break :blk true;
            if (!t.idiomatic) break :blk false;
            if (decl_param_qt.@"volatile" or param_info.qt.@"volatile") break :blk false;
            const param_node = param_info.node.unpack() orelse break :blk false;
            const info = analysis.getVarInfo(param_node);
            break :blk !info.isMutated() and !info.addr_taken;
        };

        const mangled_param_name = try block_scope.makeMangledName(param_name);
        param.name = mangled_param_name;
        if (param_info.node.unpack()) |p_node| {
            try t.fn_param_zig_names.put(t.gpa, p_node, mangled_param_name);
        }

        if (kr_narrowed) {
            const bare_arg_name = try std.fmt.allocPrint(t.arena, "arg_{s}", .{mangled_param_name});
            const arg_name = try block_scope.makeMangledName(bare_arg_name);
            param.name = arg_name;

            const decl_type_node = t.transType(&block_scope.base, decl_param_qt, param_info.name_tok) catch |err| switch (err) {
                error.UnsupportedType => {
                    proto_payload.data.is_extern = true;
                    proto_payload.data.is_export = false;
                    proto_payload.data.is_inline = false;
                    try t.warn(&t.global_scope.base, fn_decl_loc, "unable to translate K&R parameter type, demoted to extern", .{});
                    return t.addTopLevelDeclWithComments(fn_decl_loc, fn_name, proto_node);
                },
                error.OutOfMemory => |e| return e,
            };
            const arg_ident = try ZigTag.identifier.create(t.arena, arg_name);
            const init_val = t.narrowPromotedKrArg(arg_ident, param_info.qt, decl_param_qt) catch |err| switch (err) {
                error.UnsupportedType => {
                    proto_payload.data.is_extern = true;
                    proto_payload.data.is_export = false;
                    proto_payload.data.is_inline = false;
                    try t.warn(&t.global_scope.base, fn_decl_loc, "unable to translate K&R parameter narrowing, demoted to extern", .{});
                    return t.addTopLevelDeclWithComments(fn_decl_loc, fn_name, proto_node);
                },
                error.OutOfMemory => |e| return e,
            };
            const var_node = try ZigTag.var_decl.create(t.arena, .{
                .is_pub = false,
                .is_const = is_const,
                .is_extern = false,
                .is_export = false,
                .is_threadlocal = false,
                .linksection_string = null,
                .alignment = null,
                .name = mangled_param_name,
                .type = decl_type_node,
                .init = init_val,
            });
            try block_scope.statements.append(t.gpa, var_node);
        } else if (!is_const) {
            const bare_arg_name = try std.fmt.allocPrint(t.arena, "arg_{s}", .{mangled_param_name});
            const arg_name = try block_scope.makeMangledName(bare_arg_name);
            param.name = arg_name;

            const redecl_node = try ZigTag.arg_redecl.create(t.arena, .{ .actual = mangled_param_name, .mangled = arg_name });
            try block_scope.statements.append(t.gpa, redecl_node);
        }
        if (t.idiomatic) {
            try block_scope.discardVariableOpts(mangled_param_name, .{
                .take_addr = !is_const,
                .needs_mutation = !is_const,
            });
        } else {
            try block_scope.discardVariable(mangled_param_name);
        }
    }

    const prev_sm_label = t.goto_sm_state_label;
    const prev_sm_tags = t.goto_sm_label_tags;
    const prev_sm_hoisted = t.goto_sm_hoisted_vars;
    t.goto_sm_state_label = null;
    t.goto_sm_label_tags = .empty;
    t.goto_sm_hoisted_vars = .empty;
    defer {
        t.goto_sm_label_tags.deinit(t.gpa);
        t.goto_sm_hoisted_vars.deinit(t.gpa);
        t.goto_sm_state_label = prev_sm_label;
        t.goto_sm_label_tags = prev_sm_tags;
        t.goto_sm_hoisted_vars = prev_sm_hoisted;
    }

    (if (!analysis.goto_plan.valid and analysis.goto_state_machine.valid)
        t.transFnBodyWithGotoStateMachine(body_stmt, &block_scope, &analysis.goto_state_machine)
    else
        t.transCompoundStmtInline(body_node, body_stmt, &block_scope)) catch |err| switch (err) {
        error.OutOfMemory => |e| return e,
        error.SelfReferential => unreachable,
        error.UnsupportedTranslation,
        error.UnsupportedType,
        => {
            if (use_native_zig_fn) {
                var fallback_ctx = proto_ctx;
                fallback_ctx.is_extern = true;
                fallback_ctx.is_export = false;
                fallback_ctx.is_always_inline = false;
                fallback_ctx.has_body = false;
                fallback_ctx.native_callconv = false;
                fallback_ctx.param_kinds = &.{};
                if (t.transFnType(&t.global_scope.base, func_ty, fn_decl_loc, fallback_ctx)) |fb_proto| {
                    try t.warn(&t.global_scope.base, fn_decl_loc, "unable to translate function, demoted to extern", .{});
                    return t.addTopLevelDeclWithComments(fn_decl_loc, fn_name, fb_proto);
                } else |_| {}
            }
            proto_payload.data.is_extern = true;
            proto_payload.data.is_export = false;
            proto_payload.data.is_inline = false;
            try t.warn(&t.global_scope.base, fn_decl_loc, "unable to translate function, demoted to extern", .{});
            return t.addTopLevelDeclWithComments(fn_decl_loc, fn_name, proto_node);
        },
    };

    try t.global_scope.addMemberFunction(func_ty, proto_payload);
    proto_payload.data.body = try block_scope.complete();
    return t.addTopLevelDeclWithComments(fn_decl_loc, fn_name, proto_node);
}

/// Converts a default-argument-promoted K&R parameter (`arg_ident` of type
/// `proto_qt`, e.g. `c_int`/`c_uint`/`f64`) to its narrower declared K&R type
/// (`decl_qt`, e.g. `c_short`/`u8`/`i8`/`bool`/`f32`) matching C99 §6.7.5.3p15.
fn narrowPromotedKrArg(
    t: *Translator,
    arg_ident: ZigNode,
    proto_qt: QualType,
    decl_qt: QualType,
) TypeError!ZigNode {
    if (decl_qt.is(t.comp, .bool)) {
        return t.createBinOpNode(.not_equal, arg_ident, ZigTag.zero_literal.init());
    }
    if (decl_qt.isFloat(t.comp)) {
        return ZigTag.float_cast.create(t.arena, arg_ident);
    }
    if (t.idiomatic) {
        if (t.tu_info) |*tu| {
            if (tu.getNativeEnum(t.comp, decl_qt) != null) {
                return ZigTag.enum_from_int.create(t.arena, arg_ident);
            }
        }
    }
    const proto_signed = t.signedness(proto_qt);
    const decl_signed = t.signedness(decl_qt);
    const proto_bits = proto_qt.bitSizeof(t.comp);
    const decl_bits = decl_qt.bitSizeof(t.comp);
    var cur = arg_ident;
    if (proto_signed != decl_signed) {
        const same_width_ty = try t.transTypeIntWidthOf(proto_qt, decl_signed == .signed);
        cur = try t.createAsNode(same_width_ty, try ZigTag.bit_cast.create(t.arena, cur));
    }
    if (decl_bits < proto_bits) {
        return ZigTag.truncate.create(t.arena, cur);
    }
    return cur;
}

fn transVarDecl(t: *Translator, scope: *Scope, variable: Node.Variable, decl_node: Node.Index) Error!void {
    const base_name = t.tree.tokSlice(variable.name_tok);
    const toplevel = scope.id == .root;
    // In idiomatic mode, elide local C89 induction variables whose every use
    // has been verified to lower into `for (start..end) |i|` range loops.
    if (!toplevel and t.idiomatic and t.elided_for_vars.contains(decl_node)) {
        return;
    }
    const bs: *Scope.Block = if (!toplevel) try scope.findBlockScope(t) else undefined;
    const name, const use_base_name = blk: {
        if (toplevel) break :blk .{ base_name, false };

        // Local extern and static variables are wrapped in a struct.
        const prefix: ?[]const u8 = switch (variable.storage_class) {
            .@"extern" => Scope.Block.extern_local_prefix,
            .static => Scope.Block.static_local_prefix,
            else => null,
        };
        break :blk .{ try bs.createMangledName(base_name, false, prefix), prefix != null };
    };

    if (t.typeWasDemotedToOpaque(variable.qt)) {
        switch (scope.id) {
            .root => if (variable.storage_class != .@"extern")
                return t.failDecl(scope, variable.name_tok, name, "non-extern variable has opaque type", .{}),
            else => return t.failDecl(scope, variable.name_tok, name, "local variable has opaque type", .{}),
        }
    }

    const refined_local_kind: Analysis.PtrKind = if (!toplevel and t.idiomatic) blk_lk: {
        if (t.tu_info) |*tu| break :blk_lk tu.getLocalKind(decl_node);
        break :blk_lk .c_ptr;
    } else .c_ptr;

    const type_node = (if (refined_local_kind != .c_ptr)
        t.transPointerTypeWithKind(scope, variable.qt, refined_local_kind, variable.name_tok)
    else if (variable.initializer) |init|
        t.transTypeInit(scope, variable.qt, init, variable.name_tok)
    else
        t.transType(scope, variable.qt, variable.name_tok)) catch |err| switch (err) {
        error.UnsupportedType => {
            return t.failDecl(scope, variable.name_tok, name, "unable to translate variable declaration type", .{});
        },
        else => |e| return e,
    };

    const array_ty = variable.qt.get(t.comp, .array);
    var is_const = isArrayOrElemConst(t.comp, variable.qt);
    // In C (C99 §6.9.2p1), a file-scope `extern` declaration with an initializer
    // is an external definition rather than an external import; Zig forbids
    // initializers on `extern` bindings and exports definitions via `export`.
    var is_extern = variable.storage_class == .@"extern" and variable.initializer == null;

    var self_referential = false;
    const init_node = init: {
        if (variable.initializer) |init| {
            const maybe_literal = init.get(t.tree);
            if (!toplevel) {
                if (use_base_name) {
                    try t.wip_static_local_inits.putNoClobber(t.gpa, decl_node, base_name);
                } else {
                    try t.wip_var_inits.putNoClobber(t.gpa, decl_node, {});
                }
            }
            defer if (!toplevel) {
                if (use_base_name) {
                    _ = t.wip_static_local_inits.remove(decl_node);
                } else {
                    _ = t.wip_var_inits.remove(decl_node);
                }
            };

            const init_node = (if (maybe_literal == .string_literal_expr)
                t.transStringLiteralInitializer(init, maybe_literal.string_literal_expr, type_node)
            else
                t.transExprCoercing(scope, init, .used)) catch |err| switch (err) {
                error.SelfReferential => {
                    self_referential = true;
                    break :init ZigTag.undefined_literal.init();
                },
                error.UnsupportedTranslation, error.UnsupportedType => {
                    return t.failDecl(scope, variable.name_tok, name, "unable to resolve var init expr", .{});
                },
                else => |e| return e,
            };

            break :init try t.toNonBool(init_node, variable.qt);
        }
        if (variable.storage_class == .@"extern") {
            if (array_ty != null and array_ty.?.len == .incomplete) {
                // Oh no, an extern array of unknown size! These are really fun because there's no
                // direct equivalent in Zig. To translate correctly, we'll have to create a C-pointer
                // to the data initialized via @extern.

                // Since this is really a pointer to the underlying data, we tweak a few properties.
                is_extern = false;
                is_const = true;

                const name_str = try std.fmt.allocPrint(t.arena, "\"{s}\"", .{base_name});
                break :init try ZigTag.builtin_extern.create(t.arena, .{
                    .type = type_node,
                    .name = try ZigTag.string_literal.create(t.arena, name_str),
                });
            }
            break :init null;
        }
        if (toplevel or variable.storage_class == .static or variable.thread_local) {
            // The C language specification states that variables with static or threadlocal
            // storage without an initializer are initialized to a zero value.
            break :init try t.createZeroValueNode(variable.qt, type_node, .no_as);
        }
        break :init ZigTag.undefined_literal.init();
    };

    const linksection_string = if (t.tree.attr_map.getAttribute(decl_node, .section)) |attr| attr.args.section else null;

    // TODO actually set with @export/@extern
    const linkage = t.tree.linkage(decl_node);
    if (linkage != .strong) {
        try t.warn(scope, variable.name_tok, "TODO {s} linkage ignored", .{@tagName(linkage)});
    }

    // In idiomatic mode, infer `const` for initialized automatic/register locals
    // that are never mutated, never address-taken, and not `volatile` or
    // self-referential. Local `static`/`extern` variables stay wrapped `var`s.
    if (!toplevel and t.idiomatic and !is_const and !self_referential and variable.initializer != null and
        (variable.storage_class == .auto or variable.storage_class == .register) and
        !variable.thread_local and !variable.qt.@"volatile")
    {
        if (t.fn_analysis) |analysis| {
            const info = analysis.getVarInfo(decl_node);
            if (!info.isMutated() and !info.addr_taken) {
                is_const = true;
            }
        }
    }

    const final_is_const = is_const and !self_referential;
    const is_external_def = variable.storage_class == .auto or
        (variable.storage_class == .@"extern" and variable.initializer != null);
    var node = try ZigTag.var_decl.create(t.arena, .{
        .is_pub = toplevel,
        .is_const = final_is_const,
        .is_extern = is_extern,
        .is_export = toplevel and is_external_def and linkage == .strong,
        .is_threadlocal = variable.thread_local,
        .linksection_string = linksection_string,
        .alignment = t.tree.attr_map.requestedAlignment(decl_node, t.comp) orelse null,
        .name = if (use_base_name) base_name else name,
        .type = type_node,
        .init = init_node,
    });

    if (toplevel) {
        try t.addTopLevelDeclWithComments(variable.name_tok, name, node);
    } else {
        if (use_base_name) {
            node = try ZigTag.wrapped_local.create(t.arena, .{ .name = name, .init = node });
        }
        try scope.appendNode(node);
        if (self_referential) {
            const deferred_init = t.transExprCoercing(scope, variable.initializer.?, .used) catch |err| switch (err) {
                error.SelfReferential => unreachable,
                error.UnsupportedTranslation, error.UnsupportedType => {
                    return t.failDecl(scope, variable.name_tok, name, "unable to resolve var init expr", .{});
                },
                else => |e| return e,
            };

            const assign = try ZigTag.assign.create(t.arena, .{
                .lhs = try ZigTag.identifier.create(t.arena, name),
                .rhs = try t.toNonBool(deferred_init, variable.qt),
            });
            try scope.appendNode(assign);
        }
        if (t.idiomatic) {
            // `wrapped_local` (`static`/`extern` local) is itself a `const` struct
            // binding, so any reference to `static_local_x.x` satisfies Zig's usage check.
            const needs_mut = !use_base_name and !final_is_const;
            try bs.discardVariableOpts(name, .{
                .take_addr = needs_mut,
                .needs_mutation = needs_mut,
            });
            if (self_referential) {
                bs.base.skipVariableDiscard(name, true);
            }
        } else {
            try bs.discardVariable(name);
        }

        if (t.tree.attr_map.getAttribute(decl_node, .cleanup)) |attr| {
            const cleanup_func = attr.args.cleanup.function;
            const cleanup_fn_name = t.tree.tokSlice(cleanup_func.tok(t.tree));
            const mangled_fn_name = scope.getAlias(cleanup_fn_name) orelse cleanup_fn_name;
            const fn_id = try ZigTag.identifier.create(t.arena, mangled_fn_name);

            const varname = try ZigTag.identifier.create(t.arena, name);
            const args = try t.arena.alloc(ZigNode, 1);
            args[0] = try ZigTag.address_of.create(t.arena, varname);

            const cleanup_call = try ZigTag.call.create(t.arena, .{ .lhs = fn_id, .args = args });
            const discard = try ZigTag.discard.create(t.arena, .{ .should_skip = false, .value = cleanup_call });
            const deferred_cleanup = try ZigTag.@"defer".create(t.arena, discard);

            try bs.statements.append(t.gpa, deferred_cleanup);
            bs.base.skipVariableDiscard(name, true);
        }
    }
}

/// Translates a merged split local declaration + immediately-following plain
/// assignment (`T x; x = rhs;`) directly into `const/var x: T = rhs;`.
///
/// The caller has already verified that `decl_node` is an uninitialized plain
/// non-array, non-volatile, non-static local without `cleanup`, and that
/// `rhs_expr` does not reference `decl_node`. Mutability excludes `assign_node`
/// itself so single-assignment locals cleanly become `const`.
fn transLocalVarDeclMerged(
    t: *Translator,
    scope: *Scope,
    decl_node: Node.Index,
    assign_node: Node.Index,
    rhs_expr: Node.Index,
) TransError!void {
    const variable = decl_node.get(t.tree).variable;
    const base_name = t.tree.tokSlice(variable.name_tok);
    const bs: *Scope.Block = try scope.findBlockScope(t);

    const refined_local_kind: Analysis.PtrKind = if (t.idiomatic) blk_lk: {
        if (t.tu_info) |*tu| break :blk_lk tu.getLocalKind(decl_node);
        break :blk_lk .c_ptr;
    } else .c_ptr;
    const type_node = if (refined_local_kind != .c_ptr)
        try t.transPointerTypeWithKind(scope, variable.qt, refined_local_kind, variable.name_tok)
    else
        try t.transType(scope, variable.qt, variable.name_tok);
    const raw_init = try t.transExprCoercing(scope, rhs_expr, .used);
    const init_node = try t.toNonBool(raw_init, variable.qt);

    const name = try bs.makeMangledName(base_name);

    const linkage = t.tree.linkage(decl_node);
    if (linkage != .strong) {
        try t.warn(scope, variable.name_tok, "TODO {s} linkage ignored", .{@tagName(linkage)});
    }

    const is_const = if (t.fn_analysis) |analysis| blk: {
        const info = analysis.getVarInfo(decl_node);
        break :blk !info.isMutatedOtherThan(assign_node) and !info.addr_taken;
    } else false;

    const node = try ZigTag.var_decl.create(t.arena, .{
        .is_pub = false,
        .is_const = is_const,
        .is_extern = false,
        .is_export = false,
        .is_threadlocal = false,
        .linksection_string = if (t.tree.attr_map.getAttribute(decl_node, .section)) |attr| attr.args.section else null,
        .alignment = t.tree.attr_map.requestedAlignment(decl_node, t.comp) orelse null,
        .name = name,
        .type = type_node,
        .init = init_node,
    });
    try scope.appendNode(node);
    try bs.discardVariableOpts(name, .{
        .take_addr = !is_const,
        .needs_mutation = !is_const,
    });
}

fn transEnumDecl(t: *Translator, scope: *Scope, enum_qt: QualType) Error!void {
    const base = enum_qt.base(t.comp);
    const enum_ty = base.type.@"enum";

    if (t.container_types.get(base.qt.unqualified())) |_|
        return; // Avoid processing this decl twice

    const toplevel = scope.id == .root;
    const bs: *Scope.Block = if (!toplevel) try scope.findBlockScope(t) else undefined;

    const orig_tag_name = enum_ty.name.lookup(t.comp);
    const orig_is_anon = enum_ty.isAnonymous(t.comp);
    var bare_name = orig_tag_name;
    var is_unnamed = false;
    var name = bare_name;
    if (t.unnamed_typedefs.get(base.qt.unqualified())) |typedef_name| {
        bare_name = typedef_name;
        name = typedef_name;
    } else {
        if (orig_is_anon) {
            bare_name = try std.fmt.allocPrint(t.arena, "unnamed_{d}", .{t.getMangle()});
            is_unnamed = true;
        }
        name = try std.fmt.allocPrint(t.arena, "enum_{s}", .{bare_name});
    }
    if (!toplevel) name = try bs.makeMangledName(name);
    try t.container_types.putNoClobber(t.gpa, base.qt.unqualified(), name);
    if (toplevel and !orig_is_anon) {
        const tag_key = try std.fmt.allocPrint(t.arena, "enum_{s}", .{orig_tag_name});
        try t.tag_type_names.put(t.gpa, tag_key, name);
    }

    const enum_type_node = if (!base.qt.hasIncompleteSize(t.comp)) blk: {
        const enum_decl = enum_ty.decl_node.get(t.tree).enum_decl;

        // In idiomatic mode, emit a sound native Zig `enum(BackingInt) { ..., _ }`
        // whenever whole-TU analysis proved this enum has no integer/bitflag abuse.
        if (t.idiomatic and toplevel) {
            if (t.tu_info) |*tu| {
                if (tu.getNativeEnum(t.comp, base.qt)) |ne| {
                    const backing_type = t.transType(scope, enum_ty.tag.?, enum_decl.name_or_kind_tok) catch |err| switch (err) {
                        error.UnsupportedType => {
                            return t.failDecl(scope, enum_decl.name_or_kind_tok, name, "unable to translate enum integer type", .{});
                        },
                        else => |e| return e,
                    };
                    const zig_fields = try t.arena.alloc(ast.Payload.ZigEnum.Field, enum_decl.fields.len);
                    for (enum_decl.fields, ne.variant_names, zig_fields) |field_node, vname, *zf| {
                        const val = t.tree.value_map.get(field_node).?;
                        const vf_cm = try t.comments.extractLeading(t.arena, t.gpa, t.comp, t.tree, field_node.tok(t.tree), true);
                        zf.* = .{
                            .name = try t.arena.dupe(u8, vname),
                            .value = try t.createIntNode(val),
                            .comment = vf_cm.regular,
                            .doc_comment = vf_cm.doc,
                        };
                    }
                    break :blk try ZigTag.zig_enum.create(t.arena, .{
                        .backing_type = backing_type,
                        .fields = zig_fields,
                        .is_exhaustive = false,
                    });
                }
            }
        }

        for (enum_ty.fields, enum_decl.fields) |field, field_node| {
            var enum_val_name = field.name.lookup(t.comp);
            if (!toplevel) {
                enum_val_name = try bs.makeMangledName(enum_val_name);
            }

            const enum_const_type_node: ?ZigNode = t.transType(scope, field.qt, field.name_tok) catch |err| switch (err) {
                error.UnsupportedType => null,
                else => |e| return e,
            };

            const val = t.tree.value_map.get(field_node).?;
            const enum_const_def = try ZigTag.enum_constant.create(t.arena, .{
                .name = enum_val_name,
                .is_public = toplevel,
                .type = enum_const_type_node,
                .value = try t.createIntNode(val),
            });
            if (toplevel)
                try t.addTopLevelDeclWithComments(field.name_tok, enum_val_name, enum_const_def)
            else {
                try scope.appendNode(enum_const_def);
                try bs.discardVariable(enum_val_name);
            }
        }

        break :blk t.transType(scope, enum_ty.tag.?, enum_decl.name_or_kind_tok) catch |err| switch (err) {
            error.UnsupportedType => {
                return t.failDecl(scope, enum_decl.name_or_kind_tok, name, "unable to translate enum integer type", .{});
            },
            else => |e| return e,
        };
    } else blk: {
        try t.opaque_demotes.put(t.gpa, base.qt, {});
        break :blk ZigTag.opaque_literal.init();
    };

    const is_pub = toplevel and !is_unnamed;
    const payload = try t.arena.create(ast.Payload.SimpleVarDecl);
    payload.* = .{
        .base = .{ .tag = if (is_pub) .pub_var_simple else .var_simple },
        .data = .{
            .init = enum_type_node,
            .name = name,
        },
    };
    const node = ZigNode.initPayload(&payload.base);
    if (toplevel) {
        const enum_tok: ?TokenIndex = if (!base.qt.hasIncompleteSize(t.comp)) enum_ty.decl_node.tok(t.tree) else null;
        try t.addTopLevelDeclWithComments(enum_tok, name, node);
        if (!is_unnamed and !mem.eql(u8, bare_name, name))
            try t.alias_list.append(t.gpa, .{ .alias = bare_name, .name = name });
    } else {
        try scope.appendNode(node);
        try bs.discardVariable(name);
    }
}

fn transStaticAssert(t: *Translator, scope: *Scope, static_assert: Node.StaticAssert) Error!void {
    const saved_discards = try scope.snapshotDiscards(t.gpa);
    defer t.gpa.free(saved_discards);

    const condition = t.transExpr(scope, static_assert.cond, .used) catch |err| switch (err) {
        error.SelfReferential => unreachable,
        error.UnsupportedTranslation, error.UnsupportedType => {
            Scope.restoreDiscards(saved_discards);
            return try t.warn(&t.global_scope.base, static_assert.cond.tok(t.tree), "unable to translate _Static_assert condition", .{});
        },
        error.OutOfMemory => |e| return e,
    };

    // generate @compileError message that matches C compiler output
    const diagnostic = if (static_assert.message) |message| str: {
        // Aro guarantees this to be a string literal.
        const str_val = t.tree.value_map.get(message).?;
        const str_qt = message.qt(t.tree);

        const bytes = t.comp.interner.get(str_val.ref()).bytes;
        var allocating: std.Io.Writer.Allocating = .init(t.gpa);
        defer allocating.deinit();

        allocating.writer.writeAll("\"static assertion failed \\\"") catch return error.OutOfMemory;

        aro.Value.printString(bytes, str_qt, t.comp, &allocating.writer, .bare) catch return error.OutOfMemory;
        allocating.writer.writeAll("\\\"\"") catch return error.OutOfMemory;

        break :str try ZigTag.string_literal.create(t.arena, try t.arena.dupe(u8, allocating.written()));
    } else try ZigTag.string_literal.create(t.arena, "\"static assertion failed\"");

    const assert_node = try ZigTag.static_assert.create(t.arena, .{ .lhs = condition, .rhs = diagnostic });
    try scope.appendNode(assert_node);
}

fn transGlobalAsm(t: *Translator, scope: *Scope, global_asm: Node.GlobalAsm) Error!void {
    const asm_string = t.tree.value_map.get(global_asm.asm_str).?;
    const bytes = t.comp.interner.get(asm_string.ref()).bytes;

    var allocating: std.Io.Writer.Allocating = try .initCapacity(t.gpa, bytes.len);
    defer allocating.deinit();
    aro.Value.printString(bytes, global_asm.asm_str.qt(t.tree), t.comp, &allocating.writer, .quoted) catch return error.OutOfMemory;

    const str_node = try ZigTag.string_literal.create(t.arena, try t.arena.dupe(u8, allocating.written()));

    const asm_node = try ZigTag.asm_simple.create(t.arena, str_node);
    const block = try ZigTag.block_single.create(t.arena, asm_node);
    const comptime_node = try ZigTag.@"comptime".create(t.arena, block);

    try scope.appendNode(comptime_node);
}

// ================
// Type translation
// ================

fn getTypeStr(t: *Translator, qt: QualType) ![]const u8 {
    var allocating: std.Io.Writer.Allocating = .init(t.gpa);
    defer allocating.deinit();
    qt.print(t.comp, &allocating.writer) catch return error.OutOfMemory;
    return t.arena.dupe(u8, allocating.written());
}

fn transType(t: *Translator, scope: *Scope, qt: QualType, source_loc: TokenIndex) TypeError!ZigNode {
    switch (qt.type(t.comp)) {
        .atomic => {
            const type_name = try t.getTypeStr(qt);
            return t.fail(error.UnsupportedType, source_loc, "TODO support atomic type: '{s}'", .{type_name});
        },
        .void => return ZigTag.type.create(t.arena, "anyopaque"),
        .bool => return ZigTag.type.create(t.arena, "bool"),
        .int => |int_ty| switch (int_ty) {
            //.char => return ZigTag.type.create(t.arena, "c_char"), // TODO: this is the preferred translation
            .char => return ZigTag.type.create(t.arena, "u8"),
            .schar => return ZigTag.type.create(t.arena, "i8"),
            .uchar => return ZigTag.type.create(t.arena, "u8"),
            .short => return ZigTag.type.create(t.arena, "c_short"),
            .ushort => return ZigTag.type.create(t.arena, "c_ushort"),
            .int => return ZigTag.type.create(t.arena, "c_int"),
            .uint => return ZigTag.type.create(t.arena, "c_uint"),
            .long => return ZigTag.type.create(t.arena, "c_long"),
            .ulong => return ZigTag.type.create(t.arena, "c_ulong"),
            .long_long => return ZigTag.type.create(t.arena, "c_longlong"),
            .ulong_long => return ZigTag.type.create(t.arena, "c_ulonglong"),
            .int128 => return ZigTag.type.create(t.arena, "i128"),
            .uint128 => return ZigTag.type.create(t.arena, "u128"),
            .int24 => return ZigTag.type.create(t.arena, "i24"),
            .uint24 => return ZigTag.type.create(t.arena, "u24"),
        },
        .float => |float_ty| switch (float_ty) {
            .fp16, .float16 => return ZigTag.type.create(t.arena, "f16"),
            .float, .float32 => return ZigTag.type.create(t.arena, "f32"),
            .double, .float64, .float32x => return ZigTag.type.create(t.arena, "f64"),
            .long_double, .float64x => return ZigTag.type.create(t.arena, "c_longdouble"),
            .float128 => return ZigTag.type.create(t.arena, "f128"),
            .bf16 => return t.fail(error.UnsupportedType, source_loc, "TODO support bfloat16", .{}),
            .dfloat32,
            .dfloat64,
            .dfloat128,
            .dfloat64x,
            => return t.fail(error.UnsupportedType, source_loc, "TODO support decimal float type: '{s}'", .{try t.getTypeStr(qt)}),
            .float128x => unreachable, // Unsupported on all targets
        },
        .pointer => |pointer_ty| {
            const child_qt = pointer_ty.child;

            // Per C99 §6.7.3p8, qualifiers on a pointer-to-array (`const char (*)[20]`)
            // attach to the nested array element type; propagate them onto the Zig
            // pointer (`[*c]const [20]u8`) because Zig arrays carry no element `const`.
            const is_fn_proto = child_qt.is(t.comp, .func);
            const is_const = is_fn_proto or isArrayOrElemConst(t.comp, child_qt);
            const is_volatile = isArrayOrElemVolatile(t.comp, child_qt);
            const elem_type = try t.transType(scope, child_qt, source_loc);
            const ptr_info: @FieldType(ast.Payload.Pointer, "data") = .{
                .is_const = is_const,
                .is_volatile = is_volatile,
                .elem_type = elem_type,
                .is_allowzero = false,
            };
            if (is_fn_proto or
                t.typeIsOpaque(child_qt) or
                t.typeWasDemotedToOpaque(child_qt))
            {
                const ptr = try ZigTag.single_pointer.create(t.arena, ptr_info);
                return ZigTag.optional_type.create(t.arena, ptr);
            }

            return ZigTag.c_pointer.create(t.arena, ptr_info);
        },
        .array => |array_ty| {
            const elem_qt = array_ty.elem;
            switch (array_ty.len) {
                .incomplete, .unspecified_variable => {
                    const elem_type = try t.transType(scope, elem_qt, source_loc);
                    // Propagate `const`/`volatile` from outer array or any nested element
                    // (e.g. `extern const char rows[][16]` -> `[*c]const [16]u8`).
                    return ZigTag.c_pointer.create(t.arena, .{
                        .is_const = isArrayOrElemConst(t.comp, qt),
                        .is_volatile = isArrayOrElemVolatile(t.comp, qt),
                        .is_allowzero = false,
                        .elem_type = elem_type,
                    });
                },
                .fixed, .static => |len| {
                    const elem_type = try t.transType(scope, elem_qt, source_loc);
                    return ZigTag.array_type.create(t.arena, .{ .len = len, .elem_type = elem_type });
                },
                .variable => return t.fail(error.UnsupportedType, source_loc, "VLA unsupported '{s}'", .{try t.getTypeStr(qt)}),
            }
        },
        .func => |func_ty| {
            return t.transFnType(scope, func_ty, source_loc, .{
                .cc = t.transCallingConvention(func_ty.cc) catch return t.fail(error.UnsupportedType, source_loc, "TODO {s}", .{@tagName(func_ty.cc)}),
            });
        },
        .@"struct", .@"union" => |record_ty| {
            var trans_scope = scope;
            if (!record_ty.isAnonymous(t.comp)) {
                if (t.weak_global_names.contains(record_ty.name.lookup(t.comp))) trans_scope = &t.global_scope.base;
            }
            try t.transRecordDecl(trans_scope, qt);
            const name = t.container_types.get(qt.unqualified()).?;
            return ZigTag.identifier.create(t.arena, name);
        },
        .@"enum" => |enum_ty| {
            var trans_scope = scope;
            const is_anonymous = enum_ty.isAnonymous(t.comp);
            if (!is_anonymous) {
                if (t.weak_global_names.contains(enum_ty.name.lookup(t.comp))) trans_scope = &t.global_scope.base;
            }
            try t.transEnumDecl(trans_scope, qt);
            const name = t.container_types.get(qt.unqualified()).?;
            return ZigTag.identifier.create(t.arena, name);
        },
        .typedef => |typedef_ty| {
            var trans_scope = scope;
            const typedef_name = typedef_ty.name.lookup(t.comp);
            if (builtin_typedef_map.get(typedef_name)) |builtin| return ZigTag.type.create(t.arena, builtin);
            if (t.global_names.contains(typedef_name)) trans_scope = &t.global_scope.base;

            try t.transTypeDef(trans_scope, typedef_ty.decl_node);
            const name = t.typedef_decls.get(typedef_ty.decl_node).?;
            return ZigTag.identifier.create(t.arena, name);
        },
        .typeof => |typeof_ty| {
            if (typeof_ty.expr) |expr| {
                // In idiomatic mode, C `typeof(r->bf)` yields the declared C integer
                // type (e.g. `u32`), not the packed Zig bitfield width (`u5`).
                if (!(t.idiomatic and t.isBitfieldReadExpr(expr))) {
                    const saved_discards = try scope.snapshotDiscards(t.gpa);
                    defer t.gpa.free(saved_discards);

                    if (t.transExpr(scope, expr, .used)) |node| {
                        return ZigTag.typeof.create(t.arena, node);
                    } else |err| switch (err) {
                        error.SelfReferential,
                        error.UnsupportedTranslation,
                        error.UnsupportedType,
                        => {
                            // Roll back any variable discards skipped while speculatively
                            // translating `expr` since we are falling back to `typeof_ty.base`.
                            Scope.restoreDiscards(saved_discards);
                        },
                        error.OutOfMemory => return error.OutOfMemory,
                    }
                }
            }
            return t.transType(scope, typeof_ty.base, source_loc);
        },
        .vector => |vector_ty| {
            const len = try t.createNumberNode(vector_ty.len);
            const elem_type = try t.transType(scope, vector_ty.elem, source_loc);
            return ZigTag.vector.create(t.arena, .{ .lhs = len, .rhs = elem_type });
        },
        else => return t.fail(error.UnsupportedType, source_loc, "unsupported type: '{s}'", .{try t.getTypeStr(qt)}),
    }
}

/// Look ahead through the fields of the record to determine what the alignment of the record
/// would be without any align/packed/etc. attributes. This helps us determine whether or not
/// the fields with 0 offset need an `align` qualifier. Strictly speaking, we could just
/// pedantically assign those fields the same alignment as the parent's pointer alignment,
/// but this helps the generated code to be a little less verbose.
fn headFieldAlignment(t: *Translator, record_decl: aro.Type.Record) ?u32 {
    const bits_per_byte = 8;
    const parent_ptr_alignment_bits = record_decl.layout.?.pointer_alignment_bits;
    const parent_ptr_alignment = parent_ptr_alignment_bits / bits_per_byte;
    var max_field_alignment_bits: u64 = 0;
    for (record_decl.fields) |field|
        max_field_alignment_bits = @max(max_field_alignment_bits, bits_per_byte * field.qt.alignof(t.comp));
    if (max_field_alignment_bits != parent_ptr_alignment_bits) {
        return parent_ptr_alignment;
    } else {
        return null;
    }
}

/// This function inspects the generated layout of a record to determine the alignment for a
/// particular field. This approach is necessary because unlike Zig, a C compiler is not
/// required to fulfill the requested alignment, which means we'd risk generating different code
/// if we only look at the user-requested alignment.
///
/// A null value indicates that a field is 'naturally aligned'.
fn alignmentForField(t: *Translator, record_decl: aro.Type.Record, head_field_alignment: ?u32, field_index: usize) ?u32 {
    const fields = record_decl.fields;
    assert(fields.len != 0);
    const field = fields[field_index];
    const bits_per_byte = 8;
    const parent_ptr_alignment_bits = record_decl.layout.?.pointer_alignment_bits;
    const parent_ptr_alignment = parent_ptr_alignment_bits / bits_per_byte;

    // bitfields aren't supported yet. Until support is added, records with bitfields
    // should be demoted to opaque, and this function shouldn't be called for them.
    if (field.bit_width != .null) {
        @panic("TODO: add bitfield support for records");
    }

    const field_offset_bits: u64 = field.layout.offset_bits;

    // Union and struct fields with zero width always have an alignment of 1
    if (field.layout.size_bits == 0 and field.qt.getRecord(t.comp) != null) {
        return 1;
    }

    // Fields with 0 offset inherit the parent's pointer alignment.
    if (field_offset_bits == 0) {
        return head_field_alignment;
    }

    // Records have a natural alignment when used as a field, and their size is
    // a multiple of this alignment value. For all other types, the natural alignment
    // is their size.
    const field_natural_alignment_bits: u64 = bits_per_byte * field.qt.alignof(t.comp);
    const rem_bits = field_offset_bits % field_natural_alignment_bits;

    // If there's a remainder, then the alignment is smaller than the field's
    // natural alignment
    if (rem_bits > 0) {
        const rem_alignment = rem_bits / bits_per_byte;
        if (rem_alignment > 0 and std.math.isPowerOfTwo(rem_alignment)) {
            const actual_alignment = @min(rem_alignment, parent_ptr_alignment);
            return @truncate(actual_alignment);
        } else {
            return 1;
        }
    }

    // A field may have an offset which positions it to be naturally aligned, but the
    // parent's pointer alignment determines if this is actually true, so we take the minimum
    // value.
    // For example, a float field (4 bytes wide) with a 4 byte offset is positioned to have natural
    // alignment, but if the parent pointer alignment is 2, then the actual alignment of the
    // float is 2.
    const field_natural_alignment: u64 = field_natural_alignment_bits / bits_per_byte;
    const offset_alignment = field_offset_bits / bits_per_byte;
    const possible_alignment = @min(parent_ptr_alignment, offset_alignment);
    if (possible_alignment == field_natural_alignment) {
        return null;
    } else if (possible_alignment < field_natural_alignment) {
        if (std.math.isPowerOfTwo(possible_alignment)) {
            return possible_alignment;
        } else {
            return 1;
        }
    } else { // possible_alignment > field_natural_alignment
        // Here, the field is positioned be at a higher alignment than it's natural alignment. This means we
        // need to determine whether it's a specified alignment. We can determine that from the padding preceding
        // the field.
        const padding_from_prev_field: u64 = blk: {
            if (field_offset_bits != 0) {
                const previous_field = fields[field_index - 1];
                break :blk (field_offset_bits - previous_field.layout.offset_bits) - previous_field.layout.size_bits;
            } else {
                break :blk 0;
            }
        };
        if (padding_from_prev_field < field_natural_alignment_bits) {
            return null;
        } else {
            return possible_alignment;
        }
    }
}

fn transCallingConvention(t: *Translator, cc: aro.Type.Func.CallingConvention) !ast.Payload.Func.CallingConvention {
    return switch (cc) {
        .default, .cdecl => .c,
        .stdcall => .x86_stdcall,
        .thiscall => .x86_thiscall,
        .fastcall => .x86_fastcall,
        .regcall => .x86_regcall,
        .riscv_vector_cc => switch (t.comp.target.cpu.arch) {
            .riscv32, .riscv32be => .riscv32_ilp32_v,
            .riscv64, .riscv64be => .riscv64_lp64_v,
            else => unreachable,
        },
        .riscv_vls_cc => return error.UnsupportedCallingConvention,
        .aarch64_sve_pcs => .aarch64_sve_pcs,
        .aarch64_vector_pcs => .aarch64_vfabi,
        .arm_aapcs => .arm_aapcs,
        .arm_aapcs_vfp => .arm_aapcs_vfp,
        .vectorcall => switch (t.comp.target.cpu.arch) {
            .x86 => .x86_vectorcall,
            .x86_64 => .x86_64_vectorcall,
            .aarch64, .aarch64_be => .aarch64_vfabi,
            else => .c,
        },
        .ms_abi => switch (t.comp.target.cpu.arch) {
            .x86_64 => .x86_64_win,
            .aarch64, .aarch64_be => .aarch64_aapcs_win,
            else => .c,
        },
        .sysv_abi => .x86_64_sysv,
    };
}

const FnProtoContext = struct {
    is_pub: bool = false,
    is_export: bool = false,
    is_extern: bool = false,
    is_always_inline: bool = false,
    fn_name: ?[]const u8 = null,
    has_body: bool = false,
    native_callconv: bool = false,
    param_kinds: []const Analysis.PtrKind = &.{},
    cc: ast.Payload.Func.CallingConvention = .c,
    alignment: ?u32 = null,
    noreturn: bool = false,
    linksection_string: ?[]const u8 = null,
};

fn transFnType(
    t: *Translator,
    scope: *Scope,
    func_ty: aro.Type.Func,
    source_loc: TokenIndex,
    ctx: FnProtoContext,
) !ZigNode {
    var emitted_count: usize = 0;
    for (func_ty.params, 0..) |_, i| {
        if (i < ctx.param_kinds.len and ctx.param_kinds[i] == .slice_len_omitted) continue;
        emitted_count += 1;
    }
    const fn_params = try t.arena.alloc(ast.Payload.Param, emitted_count);

    var out_idx: usize = 0;
    for (func_ty.params, 0..) |param_info, i| {
        const p_kind: Analysis.PtrKind = if (i < ctx.param_kinds.len) ctx.param_kinds[i] else .c_ptr;
        if (p_kind == .slice_len_omitted) continue;

        const param_qt = param_info.qt;
        const is_noalias = param_qt.restrict;

        const param_name: ?[]const u8 = if (param_info.name == .empty)
            null
        else
            param_info.name.lookup(t.comp);

        const type_node = if (p_kind != .c_ptr)
            try t.transPointerTypeWithKind(scope, param_qt, p_kind, param_info.name_tok)
        else
            try t.transType(scope, param_qt, param_info.name_tok);
        fn_params[out_idx] = .{
            .is_noalias = is_noalias,
            .name = param_name,
            .type = type_node,
        };
        out_idx += 1;
    }

    const explicit_callconv = if (ctx.native_callconv or ((ctx.is_always_inline or ctx.is_export or ctx.is_extern) and ctx.cc == .c)) null else ctx.cc;

    const return_type_node = blk: {
        if (ctx.noreturn) {
            break :blk ZigTag.noreturn_type.init();
        } else {
            const return_qt = func_ty.return_type;
            if (return_qt.is(t.comp, .void)) {
                // convert primitive anyopaque to actual void (only for return type)
                break :blk ZigTag.void_type.init();
            } else {
                break :blk t.transType(scope, return_qt, source_loc) catch |err| switch (err) {
                    error.UnsupportedType => {
                        try t.warn(scope, source_loc, "unsupported function proto return type", .{});
                        return err;
                    },
                    error.OutOfMemory => |e| return e,
                };
            }
        }
    };

    const payload = try t.arena.create(ast.Payload.Func);
    payload.* = .{
        .base = .{ .tag = .func },
        .data = .{
            .is_pub = ctx.is_pub,
            .is_extern = ctx.is_extern,
            .is_export = ctx.is_export,
            .is_inline = ctx.is_always_inline,
            .is_var_args = switch (func_ty.kind) {
                .normal => false,
                .variadic => true,
                .old_style => if (t.comp.target.cpu.arch.isWasm())
                    false
                else
                    !ctx.is_export and !ctx.is_always_inline and !ctx.has_body,
            },
            .name = ctx.fn_name,
            .linksection_string = ctx.linksection_string,
            .explicit_callconv = explicit_callconv,
            .params = fn_params,
            .return_type = return_type_node,
            .body = null,
            .alignment = ctx.alignment,
        },
    };
    return ZigNode.initPayload(&payload.base);
}

/// Translates a C pointer type `qt` into its refined native Zig pointer or
/// slice representation (`*T`, `?*T`, `[*]T`, `?[*]T`, `[]T`) in idiomatic mode.
fn transPointerTypeWithKind(
    t: *Translator,
    scope: *Scope,
    qt: QualType,
    kind: Analysis.PtrKind,
    source_loc: TokenIndex,
) TypeError!ZigNode {
    if (kind == .c_ptr or kind == .slice_len_omitted) {
        return t.transType(scope, qt, source_loc);
    }
    const ptr_ty = switch (qt.type(t.comp)) {
        .pointer => |p| p,
        else => return t.transType(scope, qt, source_loc),
    };
    const child_qt = ptr_ty.child;
    const elem_type = try t.transType(scope, child_qt, source_loc);
    // Defensively match `transType` if translating `child_qt` demoted the record
    // to `opaque {}` (where Zig only permits optional single pointers `?*T`), and
    // propagate nested array-element `const`/`volatile` onto the Zig pointer.
    const is_const = isArrayOrElemConst(t.comp, child_qt);
    const is_volatile = isArrayOrElemVolatile(t.comp, child_qt);
    if (t.typeIsOpaque(child_qt) or t.typeWasDemotedToOpaque(child_qt)) {
        const ptr = try ZigTag.single_pointer.create(t.arena, .{
            .is_const = is_const,
            .is_volatile = is_volatile,
            .is_allowzero = false,
            .elem_type = elem_type,
        });
        return ZigTag.optional_type.create(t.arena, ptr);
    }
    const ptr_info: @FieldType(ast.Payload.Pointer, "data") = .{
        .is_const = is_const,
        .is_volatile = is_volatile,
        .is_allowzero = false,
        .elem_type = elem_type,
    };
    return switch (kind) {
        .single_ptr => ZigTag.single_pointer.create(t.arena, ptr_info),
        .opt_single_ptr => ZigTag.optional_type.create(t.arena, try ZigTag.single_pointer.create(t.arena, ptr_info)),
        .many_ptr => ZigTag.many_pointer.create(t.arena, ptr_info),
        .opt_many_ptr => ZigTag.optional_type.create(t.arena, try ZigTag.many_pointer.create(t.arena, ptr_info)),
        .slice_ptr => ZigTag.slice_type.create(t.arena, ptr_info),
        .opt_slice_ptr => ZigTag.optional_type.create(t.arena, try ZigTag.slice_type.create(t.arena, ptr_info)),
        .c_ptr, .slice_len_omitted => unreachable,
    };
}

/// Returns the refined Zig pointer kind produced by translating `expr` in
/// idiomatic mode, accounting for active optional-capture unwraps (`if (p) |val|`
/// / `while (cur) |node|`), refined parameters, local pointers, and struct fields.
fn getExprPtrKind(t: *const Translator, expr: Node.Index) Analysis.PtrKind {
    if (!t.idiomatic) return .c_ptr;
    const tu = if (t.tu_info) |*info| info else return .c_ptr;
    var cur = expr;
    while (true) {
        switch (cur.get(t.tree)) {
            .paren_expr => |p| cur = p.operand,
            .cast => |c| switch (c.kind) {
                .lval_to_rval, .no_op => cur = c.operand,
                .array_to_pointer => return if (t.isStringLiteralExpr(c.operand)) .many_ptr else .c_ptr,
                else => return .c_ptr,
            },
            .generic_expr => |g| cur = g.chosen,
            .generic_association_expr => |g| cur = g.expr,
            .generic_default_expr => |g| cur = g.expr,
            .decl_ref_expr => |dr| {
                if (t.active_unwraps.get(dr.decl)) |unwrap| return unwrap.kind;
                return switch (dr.decl.get(t.tree)) {
                    .param => tu.getParamKindByNode(dr.decl),
                    .variable => tu.getLocalKind(dr.decl),
                    else => .c_ptr,
                };
            },
            .member_access_expr => |ma| {
                const rec_qt = ma.base.qt(t.tree).base(t.comp).qt.unqualified();
                return tu.getFieldKind(rec_qt, ma.member_index);
            },
            .member_access_ptr_expr => |ma| {
                const rec_qt = ma.base.qt(t.tree).childType(t.comp).base(t.comp).qt.unqualified();
                return tu.getFieldKind(rec_qt, ma.member_index);
            },
            .addr_of_expr => |u| {
                const op_qt = u.operand.qt(t.tree);
                if (!op_qt.is(t.comp, .array) and !op_qt.is(t.comp, .func)) return .single_ptr;
                return .c_ptr;
            },
            .add_expr => |b| {
                // Pointer addition (`ptr + idx` / `idx + ptr`) preserves the
                // Zig pointer kind of the pointer operand (e.g. `[*]u8 + idx`
                // stays `[*]u8`, never silently becoming `[*c]u8`).
                if (b.lhs.qt(t.tree).isPointer(t.comp)) {
                    cur = b.lhs;
                } else if (b.rhs.qt(t.tree).isPointer(t.comp)) {
                    cur = b.rhs;
                } else return .c_ptr;
            },
            .sub_expr => |b| {
                // Pointer-minus-integer (`ptr - idx`) preserves the pointer's
                // Zig representation (`[*]T` stays `[*]T`).
                if (b.lhs.qt(t.tree).isPointer(t.comp) and !b.rhs.qt(t.tree).isPointer(t.comp)) {
                    cur = b.lhs;
                } else return .c_ptr;
            },
            else => return .c_ptr,
        }
    }
}

/// Produces a Zig AST node by translating a Type, respecting the width, but modifying the signed-ness.
/// Asserts the type is an integer.
fn transTypeIntWidthOf(t: *Translator, qt: QualType, is_signed: bool) TypeError!ZigNode {
    return ZigTag.type.create(t.arena, loop: switch (qt.base(t.comp).type) {
        .int => |int_ty| switch (int_ty) {
            .char, .schar, .uchar => if (is_signed) "i8" else "u8",
            .short, .ushort => if (is_signed) "c_short" else "c_ushort",
            .int, .uint => if (is_signed) "c_int" else "c_uint",
            .long, .ulong => if (is_signed) "c_long" else "c_ulong",
            .long_long, .ulong_long => if (is_signed) "c_longlong" else "c_ulonglong",
            .int128, .uint128 => if (is_signed) "i128" else "u128",
            .int24, .uint24 => if (is_signed) "i24" else "u24",
        },
        .bit_int => |bit_int_ty| try std.fmt.allocPrint(t.arena, "{s}{d}", .{
            if (is_signed) "i" else "u",
            bit_int_ty.bits,
        }),
        .@"enum" => |enum_ty| blk: {
            const tag_ty = enum_ty.tag orelse
                break :blk if (is_signed) "c_int" else "c_uint";

            continue :loop tag_ty.base(t.comp).type;
        },
        else => unreachable, // only call this function when it has already been determined the type is int
    });
}

fn transTypeInit(
    t: *Translator,
    scope: *Scope,
    qt: QualType,
    init: Node.Index,
    source_loc: TokenIndex,
) TypeError!ZigNode {
    switch (init.get(t.tree)) {
        .string_literal_expr => |literal| {
            const elem_ty = try t.transType(scope, qt.childType(t.comp), source_loc);

            const string_lit_size = literal.qt.arrayLen(t.comp).?;
            const array_size = qt.arrayLen(t.comp).?;

            if (array_size == string_lit_size) {
                return ZigTag.null_sentinel_array_type.create(t.arena, .{ .len = array_size - 1, .elem_type = elem_ty });
            } else {
                return ZigTag.array_type.create(t.arena, .{ .len = array_size, .elem_type = elem_ty });
            }
        },
        else => {},
    }
    return t.transType(scope, qt, source_loc);
}

// ============
// Type helpers
// ============

fn typeIsOpaque(t: *Translator, qt: QualType) bool {
    return switch (qt.base(t.comp).type) {
        .void => true,
        .@"struct" => |record_ty| {
            if (record_ty.layout == null) return true;
            if (t.idiomatic) {
                if (t.tu_info) |*tu| {
                    if (tu.getBitfieldLayout(t.comp, qt) != null) return false;
                }
            }
            for (record_ty.fields) |field| {
                if (field.bit_width != .null) return true;
            }
            return false;
        },
        .@"union" => |record_ty| {
            if (record_ty.layout == null) return true;
            for (record_ty.fields) |field| {
                if (field.bit_width != .null) return true;
            }
            return false;
        },
        else => false,
    };
}

fn typeWasDemotedToOpaque(t: *Translator, qt: QualType) bool {
    return t.opaque_demotes.contains(qt.base(t.comp).qt);
}

/// Returns true when C arithmetic on `qt` wraps modulo 2^N: unsigned scalar
/// integers and SIMD vectors of unsigned integers (`__attribute__((vector_size))`).
/// Signed integers, floats, and pointers do not wrap in C (signed overflow is UB),
/// while Zig traps on non-wrapping `+`/`-`/`*` over unsigned `@Vector` in
/// ReleaseSafe unless `+%`/`-%`/`*%` are emitted.
fn typeHasWrappingOverflow(t: *Translator, qt: QualType) bool {
    return switch (qt.base(t.comp).type) {
        .vector => |vec_ty| t.signedness(vec_ty.elem) == .unsigned,
        else => t.signedness(qt) == .unsigned,
    };
}

/// Signedness of type when translated to Zig.
/// Different from `QualType.signedness()` for `char` and enums.
/// Returns null for non-int types.
fn signedness(t: *Translator, qt: QualType) ?std.builtin.Signedness {
    return loop: switch (qt.base(t.comp).type) {
        .bool => .unsigned,
        .bit_int => |bit_int| bit_int.signedness,
        .int => |int_ty| switch (int_ty) {
            .char => .unsigned, // Always translated as u8
            .schar, .short, .int, .long, .long_long, .int128, .int24 => .signed,
            .uchar, .ushort, .uint, .ulong, .ulong_long, .uint128, .uint24 => .unsigned,
        },
        .@"enum" => |enum_ty| {
            const tag_qt = enum_ty.tag orelse return .signed;
            continue :loop tag_qt.base(t.comp).type;
        },
        else => return null,
    };
}

// =====================
// Statement translation
// =====================

fn transStmt(t: *Translator, scope: *Scope, stmt: Node.Index) TransError!ZigNode {
    switch (stmt.get(t.tree)) {
        .compound_stmt => |compound| {
            return t.transCompoundStmt(scope, stmt, compound);
        },
        .static_assert => |static_assert| {
            try t.transStaticAssert(scope, static_assert);
            return ZigTag.declaration.init();
        },
        .return_stmt => |return_stmt| return t.transReturnStmt(scope, return_stmt),
        .null_stmt => return ZigTag.empty_block.init(),
        .if_stmt => |if_stmt| return t.transIfStmt(scope, if_stmt),
        .while_stmt => |while_stmt| return t.transWhileStmt(scope, while_stmt),
        .do_while_stmt => |do_while_stmt| return t.transDoWhileStmt(scope, do_while_stmt),
        .for_stmt => |for_stmt| return t.transForStmt(scope, for_stmt),
        .continue_stmt => return t.transContinueStmt(scope),
        .break_stmt => return t.transBreakStmt(scope),
        .typedef => |typedef_decl| {
            assert(!typedef_decl.implicit);
            try t.transTypeDef(scope, stmt);
            return ZigTag.declaration.init();
        },
        .struct_decl, .union_decl => |record_decl| {
            try t.transRecordDecl(scope, record_decl.container_qt);
            return ZigTag.declaration.init();
        },
        .struct_forward_decl, .union_forward_decl => |record_decl| {
            if (record_decl.definition) |some| {
                return t.transStmt(scope, some);
            }
            try t.transRecordDecl(scope, record_decl.container_qt);
            return ZigTag.declaration.init();
        },
        .enum_decl => |enum_decl| {
            try t.transEnumDecl(scope, enum_decl.container_qt);
            return ZigTag.declaration.init();
        },
        .enum_forward_decl => |enum_decl| {
            if (enum_decl.definition) |some| {
                return t.transStmt(scope, some);
            }
            try t.transEnumDecl(scope, enum_decl.container_qt);
            return ZigTag.declaration.init();
        },
        .function => |function| {
            try t.transFnDecl(scope, function, stmt);
            return ZigTag.declaration.init();
        },
        .variable => |variable| {
            if (t.goto_sm_hoisted_vars.get(stmt)) |hv| {
                try t.transHoistedSmVarInit(scope, variable, stmt, hv);
                return ZigTag.declaration.init();
            }
            try t.transVarDecl(scope, variable, stmt);
            return ZigTag.declaration.init();
        },
        .switch_stmt => |switch_stmt| return t.transSwitch(scope, switch_stmt),
        .case_stmt, .default_stmt => {
            return t.fail(error.UnsupportedTranslation, stmt.tok(t.tree), "TODO complex switch", .{});
        },
        .goto_stmt => |goto_stmt| {
            const c_label = t.tree.tokSlice(goto_stmt.label_tok);
            if (scope.resolveGotoLabel(c_label)) |zig_label| {
                return ZigTag.break_label.create(t.arena, .{ .label = zig_label });
            }
            if (t.goto_sm_state_label) |state_label| {
                if (t.goto_sm_label_tags.get(c_label)) |target_tag| {
                    const tag_node = try ZigTag.enum_literal.create(t.arena, target_tag);
                    return ZigTag.continue_val.create(t.arena, .{
                        .label = state_label,
                        .val = tag_node,
                    });
                }
            }
            return t.fail(error.UnsupportedTranslation, goto_stmt.label_tok, "TODO goto", .{});
        },
        .labeled_stmt => |labeled_stmt| {
            // Labels that appear outside direct compound-statement positions
            // (e.g. inside `if`/`switch`/`while`) can only be safely unwrapped
            // when the function's goto plan (or state machine) is valid and no
            // `goto` targets them.
            if (t.fn_analysis) |analysis| {
                const c_label = t.tree.tokSlice(labeled_stmt.label_tok);
                if (analysis.goto_plan.valid and !analysis.goto_plan.isTargetedLabel(c_label)) {
                    return t.transStmt(scope, labeled_stmt.body);
                }
                if (t.goto_sm_state_label != null and !analysis.goto_state_machine.isTargetedLabel(c_label)) {
                    return t.transStmt(scope, labeled_stmt.body);
                }
            }
            return t.fail(error.UnsupportedTranslation, stmt.tok(t.tree), "TODO goto", .{});
        },
        .computed_goto_stmt => {
            return t.fail(error.UnsupportedTranslation, stmt.tok(t.tree), "TODO goto", .{});
        },
        .asm_stmt => {
            return t.fail(error.UnsupportedTranslation, stmt.tok(t.tree), "TODO asm stmt", .{});
        },
        .codegen_diagnostic => {
            // Could be translated as `if (true) @compileError(...)`, ignore for now.
            return t.fail(error.UnsupportedTranslation, stmt.tok(t.tree), "TODO codegen diagnostic", .{});
        },
        .decl_stmt => |decl_stmt| {
            for (decl_stmt.decls) |decl| {
                _ = try t.transStmt(scope, decl);
            }
            return ZigTag.declaration.init();
        },
        else => return t.transExprCoercing(scope, stmt, .unused),
    }
}

fn transCompoundStmtInline(
    t: *Translator,
    compound_node: Node.Index,
    compound: Node.CompoundStmt,
    block: *Scope.Block,
) TransError!void {
    if (t.idiomatic and compound.body.len == 0) {
        // Preserve comments inside empty C blocks (`void f(void) { /* nothing */ }`)
        // by extracting comments leading the immediately following `}` token.
        const next_tok = compound.l_brace_tok + 1;
        if (next_tok < t.tree.tokens.len and t.tree.tokens.items(.id)[next_tok] == .r_brace) {
            try t.appendStmtComments(block, next_tok);
        }
        return;
    }
    const spans = if (t.fn_analysis) |analysis|
        analysis.goto_plan.spansFor(compound_node)
    else
        &[_]Analysis.GotoSpan{};
    var next_span_idx: usize = 0;
    try t.transCompoundRange(block, compound.body, spans, 0, compound.body.len, &next_span_idx);
}

/// Recursively emits `body[range_start..range_end)` into `block`, wrapping any
/// verified forward-`goto` spans in nested Zig labeled blocks `label: { ... }`
/// and (in idiomatic mode) merging split `T x; x = expr;` pairs within the same
/// span.
fn transCompoundRange(
    t: *Translator,
    block: *Scope.Block,
    body: []const Node.Index,
    spans: []const Analysis.GotoSpan,
    range_start: usize,
    range_end: usize,
    next_span_idx: *usize,
) TransError!void {
    const has_valid_goto_plan = if (t.fn_analysis) |a| a.goto_plan.valid else false;
    var idx = range_start;
    while (idx < range_end) {
        if (next_span_idx.* < spans.len and
            spans[next_span_idx.*].start == idx and
            spans[next_span_idx.*].end <= range_end)
        {
            const span = spans[next_span_idx.*];
            next_span_idx.* += 1;

            var goto_block = try Scope.Block.init(t, &block.base, false);
            defer goto_block.deinit();
            goto_block.label = try goto_block.makeLabelName(span.c_labels[0]);
            goto_block.goto_c_labels = span.c_labels;

            try t.transCompoundRange(&goto_block, body, spans, span.start, span.end, next_span_idx);

            // Strip the label if every `goto` targeting it was pruned as
            // unreachable (e.g. after a `return`), avoiding Zig's
            // `unused block label` compile error.
            if (!goto_block.goto_label_used) {
                goto_block.label = null;
            }
            const blk_node = try goto_block.complete();
            if (blk_node.tag() != .empty_block) {
                try block.statements.append(t.gpa, blk_node);
                if (blk_node.isNoreturn()) {
                    while (next_span_idx.* < spans.len and spans[next_span_idx.*].end <= range_end) {
                        next_span_idx.* += 1;
                    }
                    return;
                }
            }
            idx = span.end;
            continue;
        }

        // Unwrap any leading stacked `labeled_stmt` headers at `body[idx]`
        // once all spans ending at `idx` have closed.
        var cur_stmt = body[idx];
        if (has_valid_goto_plan) {
            while (cur_stmt.get(t.tree) == .labeled_stmt) {
                cur_stmt = cur_stmt.get(t.tree).labeled_stmt.body;
            }
        }

        // Preserve leading C comments above statements inside function bodies
        // (always as regular `//`, never `///`, skipping elided C89 loop vars).
        if (t.idiomatic and cur_stmt.get(t.tree) != .null_stmt and
            !(cur_stmt.get(t.tree) == .variable and t.elided_for_vars.contains(cur_stmt)))
        {
            try t.appendStmtComments(block, cur_stmt.tok(t.tree));
        }

        // In idiomatic mode, merge an uninitialized local declaration followed
        // immediately by a plain assignment (`T x; x = expr;`) when both stay
        // inside the same goto block and `expr` does not reference `x`.
        if (t.idiomatic and idx + 1 < range_end and
            (next_span_idx.* >= spans.len or spans[next_span_idx.*].start != idx + 1))
        {
            if (t.matchSplitDeclAssign(cur_stmt, body[idx + 1])) |matched| {
                try t.transLocalVarDeclMerged(&block.base, matched.var_node, body[idx + 1], matched.rhs);
                idx += 2;
                continue;
            }
        }

        const result = try t.transStmt(&block.base, cur_stmt);
        switch (result.tag()) {
            .declaration, .empty_block => {},
            else => {
                try block.statements.append(t.gpa, result);
                if (result.isNoreturn()) {
                    // Advance past any dead nested spans contained in this range
                    // so the enclosing caller's span cursor stays synchronized.
                    while (next_span_idx.* < spans.len and spans[next_span_idx.*].end <= range_end) {
                        next_span_idx.* += 1;
                    }
                    return;
                }
            },
        }
        idx += 1;
    }
}

const SplitDeclAssign = struct {
    var_node: Node.Index,
    rhs: Node.Index,
};

/// Matches an uninitialized plain local declaration (`T x;`) immediately
/// followed by a direct assignment (`x = expr;`) where `x` is not referenced in
/// `expr`, not volatile/const/static/extern/thread_local/array/opaque, and has
/// no `cleanup` attribute.
fn matchSplitDeclAssign(t: *Translator, decl_stmt: Node.Index, next_stmt: Node.Index) ?SplitDeclAssign {
    const var_node = switch (decl_stmt.get(t.tree)) {
        .variable => decl_stmt,
        .decl_stmt => |ds| if (ds.decls.len == 1 and ds.decls[0].get(t.tree) == .variable)
            ds.decls[0]
        else
            return null,
        else => return null,
    };
    const variable = var_node.get(t.tree).variable;
    if (t.elided_for_vars.contains(var_node)) return null;
    if (variable.initializer != null) return null;
    if (variable.storage_class != .auto and variable.storage_class != .register) return null;
    if (variable.thread_local) return null;
    if (variable.qt.@"volatile" or variable.qt.@"const") return null;
    if (variable.qt.is(t.comp, .array)) return null;
    if (t.typeWasDemotedToOpaque(variable.qt)) return null;
    if (t.tree.attr_map.getAttribute(var_node, .cleanup) != null) return null;

    // `next_stmt` must be a bare `assign_expr` (never a `labeled_stmt`, so a
    // `goto` target between decl and assignment is never merged across).
    const assign = switch (next_stmt.get(t.tree)) {
        .assign_expr => |b| b,
        else => return null,
    };
    var lhs = assign.lhs;
    while (lhs.get(t.tree) == .paren_expr) {
        lhs = lhs.get(t.tree).paren_expr.operand;
    }
    const lhs_dr = switch (lhs.get(t.tree)) {
        .decl_ref_expr => |dr| dr,
        else => return null,
    };
    if (lhs_dr.decl != var_node) return null;
    if (Analysis.exprReferencesDecl(t.tree, t.comp, assign.rhs, var_node)) return null;

    return .{
        .var_node = var_node,
        .rhs = assign.rhs,
    };
}

fn transCompoundStmt(t: *Translator, scope: *Scope, compound_node: Node.Index, compound: Node.CompoundStmt) TransError!ZigNode {
    var block_scope = try Scope.Block.init(t, scope, false);
    defer block_scope.deinit();
    try t.transCompoundStmtInline(compound_node, compound, &block_scope);
    return try block_scope.complete();
}

const SmSwitchCase = struct {
    case_node: Node.Index,
    target_tag: []const u8,
};

const SmSwitchDispatch = struct {
    cond: Node.Index,
    cases: []const SmSwitchCase,
    else_tag: []const u8,
};

const SmArmItem = union(enum) {
    stmt: Node.Index,
    switch_dispatch: SmSwitchDispatch,
};

const SmArm = struct {
    tag: []const u8,
    items: std.ArrayList(SmArmItem) = .empty,
    sm_switch_end_tag: ?[]const u8 = null,
};

fn makeUniqueSmTag(
    t: *Translator,
    used_tags: *std.StringHashMapUnmanaged(void),
    preferred: []const u8,
) Error![]const u8 {
    if (!used_tags.contains(preferred)) {
        const dup = try t.arena.dupe(u8, preferred);
        try used_tags.put(t.gpa, dup, {});
        return dup;
    }
    var suffix: usize = 1;
    while (true) : (suffix += 1) {
        const cand = try std.fmt.allocPrint(t.arena, "{s}_{d}", .{ preferred, suffix });
        if (!used_tags.contains(cand)) {
            try used_tags.put(t.gpa, cand, {});
            return cand;
        }
    }
}

/// Emits the runtime initializer assignment for a local variable hoisted ahead
/// of a labeled-`switch` `goto` state machine.
///
/// Unlike `transVarDecl`, does NOT insert `decl_node` into `wip_var_inits`
/// (because the hoisted `var x: T = undefined;` is already declared before the
/// switch, so self-referential C initializers like `int x = x + 1;` translate
/// cleanly to `x = x + 1;`) and propagates `error.UnsupportedTranslation` on
/// init failure so the function demotes cleanly instead of shadowing `x` with
/// `@compileError`.
fn transHoistedSmVarInit(
    t: *Translator,
    scope: *Scope,
    variable: Node.Variable,
    decl_node: Node.Index,
    hv: HoistedSmVar,
) TransError!void {
    const hoisted_name = switch (hv) {
        .auto => |name| name,
        .wrapped => return, // static/extern already initialized before `state: switch`
    };
    const init_expr = variable.initializer orelse return;
    const maybe_literal = init_expr.get(t.tree);

    const refined_local_kind: Analysis.PtrKind = if (t.idiomatic) blk_lk: {
        if (t.tu_info) |*tu| break :blk_lk tu.getLocalKind(decl_node);
        break :blk_lk .c_ptr;
    } else .c_ptr;

    const init_node = if (maybe_literal == .string_literal_expr) blk_str: {
        const ty_node = if (refined_local_kind != .c_ptr)
            try t.transPointerTypeWithKind(scope, variable.qt, refined_local_kind, variable.name_tok)
        else
            try t.transTypeInit(scope, variable.qt, init_expr, variable.name_tok);
        break :blk_str try t.transStringLiteralInitializer(init_expr, maybe_literal.string_literal_expr, ty_node);
    } else try t.transExprCoercing(scope, init_expr, .used);

    const val_node = try t.toNonBool(init_node, variable.qt);
    const lhs_ident = try ZigTag.identifier.create(t.arena, hoisted_name);
    scope.skipVariableDiscard(hoisted_name, true);
    const assign_node = try t.createBinOpNode(.assign, lhs_ident, val_node);
    try scope.appendNode(assign_node);
}

/// Hoists a single top-level (or flattened-switch / flattened-block) local
/// variable declaration ahead of `state: switch` so every state-machine arm
/// can read/write it in scope, while its C initializer runs at the original
/// statement position.
///
/// Uses `reserveMangledName` (never hijacking `block_scope.variable_aliases`)
/// and records the exact `Node.Index -> HoistedSmVar` mapping so outer
/// parameters and globals sharing the same C name are never shadowed before
/// the inner declaration's scope.
fn hoistStateMachineVar(
    t: *Translator,
    block_scope: *Scope.Block,
    var_node: Node.Index,
) TransError!void {
    if (t.idiomatic and t.elided_for_vars.contains(var_node)) return;
    const variable = var_node.get(t.tree).variable;
    if (variable.thread_local) return error.UnsupportedTranslation;

    const base_name = t.tree.tokSlice(variable.name_tok);
    if (variable.storage_class == .static or variable.storage_class == .@"extern") {
        // Emit the wrapped_local via `transVarDecl`, then clear `.name` on the
        // newly appended alias entry so `.alias` (`wrapper_name`) stays reserved
        // in `block_scope.contains(...)` without hijacking `getAlias(base_name)`.
        const prev_len = block_scope.variables.items.len;
        try t.transVarDecl(&block_scope.base, variable, var_node);
        if (block_scope.variables.items.len <= prev_len) return error.UnsupportedTranslation;
        const last_entry = &block_scope.variables.items[block_scope.variables.items.len - 1];
        const wrapper_name = last_entry.alias;
        last_entry.name = "";
        try t.goto_sm_hoisted_vars.put(t.gpa, var_node, .{
            .wrapped = .{ .wrapper = wrapper_name, .field = base_name },
        });
        return;
    }

    const refined_local_kind: Analysis.PtrKind = if (t.idiomatic) blk_lk: {
        if (t.tu_info) |*tu| break :blk_lk tu.getLocalKind(var_node);
        break :blk_lk .c_ptr;
    } else .c_ptr;

    const type_node = (if (refined_local_kind != .c_ptr)
        t.transPointerTypeWithKind(&block_scope.base, variable.qt, refined_local_kind, variable.name_tok)
    else if (variable.initializer) |init|
        t.transTypeInit(&block_scope.base, variable.qt, init, variable.name_tok)
    else
        t.transType(&block_scope.base, variable.qt, variable.name_tok)) catch |err| switch (err) {
        error.UnsupportedType => return error.UnsupportedTranslation,
        else => |e| return e,
    };

    // Allocate a collision-free Zig identifier (respecting outer params and globals)
    // WITHOUT inserting a `base_name -> name` entry into `block_scope`'s alias table
    // (`makeLabelName` records `.name = "", .alias = name`).
    const name = try block_scope.makeLabelName(base_name);
    const var_decl = try ZigTag.var_decl.create(t.arena, .{
        .is_pub = false,
        .is_const = false,
        .is_extern = false,
        .is_export = false,
        .is_threadlocal = false,
        .linksection_string = null,
        .alignment = t.tree.attr_map.requestedAlignment(var_node, t.comp) orelse null,
        .name = name,
        .type = type_node,
        .init = ZigTag.undefined_literal.init(),
    });
    try block_scope.statements.append(t.gpa, var_decl);
    if (t.idiomatic) {
        try block_scope.discardVariableOpts(name, .{
            .take_addr = true,
            .needs_mutation = true,
        });
    } else {
        try block_scope.discardVariable(name);
    }
    try t.goto_sm_hoisted_vars.put(t.gpa, var_node, .{ .auto = name });
}

/// Lowers a function body with unstructured `goto`s (backward loops, cross-case
/// `goto` inside a top-level `switch`, crossing spans, or jumps over top-level
/// declarations) into a zero-overhead Zig 0.17 labeled `switch` state machine:
///
/// ```zig
/// const State = enum { entry, retry, backtrack, ... };
/// state: switch (State.entry) {
///     .entry => { ... continue :state .retry; },
///     ...
/// }
/// ```
///
/// Soundness is guaranteed by `Analysis.GotoStateMachinePlan`: every targeted
/// label is at top level or directly inside a flattened top-level `switch`,
/// top-level locals are hoisted before the switch, and `break;` directly inside
/// a flattened switch redirects to `continue :state .sw_end` via `Scope.SmSwitch`.
fn transFnBodyWithGotoStateMachine(
    t: *Translator,
    body_stmt: Node.CompoundStmt,
    block_scope: *Scope.Block,
    sm: *const Analysis.GotoStateMachinePlan,
) TransError!void {
    // Flatten top-level bare `{ ... }` blocks hosting targeted labels (matching `Analysis`).
    var top_items: std.ArrayList(Analysis.FlatSmItem) = .empty;
    defer top_items.deinit(t.gpa);
    try Analysis.flattenTopLevelCompoundStmts(t.gpa, t.tree, body_stmt.body, &sm.targeted_labels, &top_items);

    // 1. Hoist all top-level (and flattened-switch) local variables before `state: switch`.
    for (top_items.items) |top_item| {
        const raw_stmt = switch (top_item) {
            .label_only => continue,
            .stmt => |s| s,
        };
        var cur = raw_stmt;
        while (cur.get(t.tree) == .labeled_stmt) cur = cur.get(t.tree).labeled_stmt.body;
        switch (cur.get(t.tree)) {
            .variable => try t.hoistStateMachineVar(block_scope, cur),
            .decl_stmt => |ds| {
                for (ds.decls) |d| {
                    if (d.get(t.tree) == .variable) try t.hoistStateMachineVar(block_scope, d);
                }
            },
            .switch_stmt => |sw| {
                if (!sm.isFlattenedSwitch(cur)) continue;
                const sw_body = sw.body.get(t.tree).compound_stmt;
                for (sw_body.body) |sw_raw| {
                    var s_cur = sw_raw;
                    while (true) {
                        switch (s_cur.get(t.tree)) {
                            .case_stmt => |cs| s_cur = cs.body,
                            .default_stmt => |ds| s_cur = ds.body,
                            .labeled_stmt => |ls| s_cur = ls.body,
                            else => break,
                        }
                    }
                    switch (s_cur.get(t.tree)) {
                        .variable => try t.hoistStateMachineVar(block_scope, s_cur),
                        .decl_stmt => |ds| {
                            for (ds.decls) |d| {
                                if (d.get(t.tree) == .variable) try t.hoistStateMachineVar(block_scope, d);
                            }
                        },
                        else => {},
                    }
                }
            },
            else => {},
        }
    }

    // 2. Partition `body_stmt.body` (and any flattened switches) into sequential arms.
    var used_tags: std.StringHashMapUnmanaged(void) = .empty;
    defer used_tags.deinit(t.gpa);

    var arms: std.ArrayList(SmArm) = .empty;
    defer {
        for (arms.items) |*arm| arm.items.deinit(t.gpa);
        arms.deinit(t.gpa);
    }

    var labels_buf: std.ArrayList([]const u8) = .empty;
    defer labels_buf.deinit(t.gpa);

    var cases_buf: std.ArrayList(Node.Index) = .empty;
    defer cases_buf.deinit(t.gpa);

    var pending_labels: std.ArrayList([]const u8) = .empty;
    defer pending_labels.deinit(t.gpa);

    for (top_items.items) |top_item| {
        const raw_stmt = switch (top_item) {
            .label_only => |c_lbl| {
                if (sm.isTargetedLabel(c_lbl)) {
                    try pending_labels.append(t.gpa, c_lbl);
                }
                continue;
            },
            .stmt => |s| s,
        };

        labels_buf.clearRetainingCapacity();
        if (pending_labels.items.len > 0) {
            try labels_buf.appendSlice(t.gpa, pending_labels.items);
            pending_labels.clearRetainingCapacity();
        }
        var cur = raw_stmt;
        while (cur.get(t.tree) == .labeled_stmt) {
            const l = cur.get(t.tree).labeled_stmt;
            const c_lbl = t.tree.tokSlice(l.label_tok);
            if (sm.isTargetedLabel(c_lbl)) {
                try labels_buf.append(t.gpa, c_lbl);
            }
            cur = l.body;
        }

        if (labels_buf.items.len > 0) {
            const tag = try t.makeUniqueSmTag(&used_tags, labels_buf.items[0]);
            for (labels_buf.items) |c_lbl| {
                try t.goto_sm_label_tags.put(t.gpa, c_lbl, tag);
            }
            try arms.append(t.gpa, .{ .tag = tag });
        } else if (arms.items.len == 0) {
            const entry_tag = try t.makeUniqueSmTag(&used_tags, "entry");
            try arms.append(t.gpa, .{ .tag = entry_tag });
        }

        if (cur.get(t.tree) == .switch_stmt and sm.isFlattenedSwitch(cur)) {
            const sw = cur.get(t.tree).switch_stmt;
            const sw_body = sw.body.get(t.tree).compound_stmt;
            const sw_end_tag = try t.makeUniqueSmTag(&used_tags, "sw_end");
            const dispatch_arm_idx = arms.items.len - 1;

            var dispatch_cases: std.ArrayList(SmSwitchCase) = .empty;
            defer dispatch_cases.deinit(t.gpa);
            var default_tag: ?[]const u8 = null;
            var cur_sw_arm_idx: ?usize = null;

            for (sw_body.body) |sw_raw| {
                cases_buf.clearRetainingCapacity();
                labels_buf.clearRetainingCapacity();
                var has_default_here = false;
                var s_cur = sw_raw;
                while (true) {
                    switch (s_cur.get(t.tree)) {
                        .case_stmt => |cs| {
                            try cases_buf.append(t.gpa, s_cur);
                            s_cur = cs.body;
                        },
                        .default_stmt => |ds| {
                            has_default_here = true;
                            s_cur = ds.body;
                        },
                        .labeled_stmt => |ls| {
                            const c_lbl = t.tree.tokSlice(ls.label_tok);
                            if (sm.isTargetedLabel(c_lbl)) {
                                try labels_buf.append(t.gpa, c_lbl);
                            }
                            s_cur = ls.body;
                        },
                        else => break,
                    }
                }

                if (cases_buf.items.len > 0 or has_default_here or labels_buf.items.len > 0) {
                    const preferred = if (labels_buf.items.len > 0)
                        labels_buf.items[0]
                    else if (has_default_here)
                        "sw_default"
                    else
                        "sw_case";
                    const tag = try t.makeUniqueSmTag(&used_tags, preferred);
                    for (labels_buf.items) |c_lbl| {
                        try t.goto_sm_label_tags.put(t.gpa, c_lbl, tag);
                    }
                    for (cases_buf.items) |cn| {
                        try dispatch_cases.append(t.gpa, .{ .case_node = cn, .target_tag = tag });
                    }
                    if (has_default_here) default_tag = tag;
                    try arms.append(t.gpa, .{
                        .tag = tag,
                        .sm_switch_end_tag = sw_end_tag,
                    });
                    cur_sw_arm_idx = arms.items.len - 1;
                }

                if (cur_sw_arm_idx) |sw_arm_i| {
                    if (s_cur.get(t.tree) != .null_stmt) {
                        try arms.items[sw_arm_i].items.append(t.gpa, .{ .stmt = s_cur });
                    }
                }
            }

            const owned_cases = try t.arena.dupe(SmSwitchCase, dispatch_cases.items);
            try arms.items[dispatch_arm_idx].items.append(t.gpa, .{
                .switch_dispatch = .{
                    .cond = sw.cond,
                    .cases = owned_cases,
                    .else_tag = default_tag orelse sw_end_tag,
                },
            });

            // Start the post-switch continuation arm.
            try arms.append(t.gpa, .{ .tag = sw_end_tag });
        } else if (cur.get(t.tree) != .null_stmt) {
            try arms.items[arms.items.len - 1].items.append(t.gpa, .{ .stmt = cur });
        }
    }

    if (arms.items.len == 0) return;

    // 3. Emit `const State = enum { ... };` and set active state-machine label.
    const state_enum_name = try block_scope.makeLabelName("State");
    const state_label = try block_scope.makeLabelName("state");
    t.goto_sm_state_label = state_label;

    const enum_fields = try t.arena.alloc(ast.Payload.ZigEnum.Field, arms.items.len);
    for (arms.items, 0..) |arm, i| {
        enum_fields[i] = .{ .name = arm.tag, .value = null };
    }
    const state_enum_node = try ZigTag.zig_enum.create(t.arena, .{
        .backing_type = null,
        .fields = enum_fields,
        .is_exhaustive = true,
    });
    const state_decl = try ZigTag.var_simple.create(t.arena, .{
        .name = state_enum_name,
        .init = state_enum_node,
    });
    try block_scope.statements.append(t.gpa, state_decl);

    // 4. Translate each arm into a `switch_prong` (`.tag => { ... }`).
    const prongs = try t.arena.alloc(ZigNode, arms.items.len);
    for (arms.items, 0..) |arm, arm_idx| {
        var sm_sw_scope: Scope.SmSwitch = .{
            .base = .{
                .parent = &block_scope.base,
                .id = .sm_switch,
            },
            .state_label = state_label,
            .end_tag = arm.sm_switch_end_tag orelse "",
        };
        const arm_parent: *Scope = if (arm.sm_switch_end_tag != null)
            &sm_sw_scope.base
        else
            &block_scope.base;

        var arm_block = try Scope.Block.init(t, arm_parent, false);
        defer arm_block.deinit();

        var ended_noreturn = false;
        for (arm.items.items) |item| {
            switch (item) {
                .stmt => |s| {
                    const skip_cm = s.get(t.tree) == .null_stmt or
                        (s.get(t.tree) == .variable and (t.elided_for_vars.contains(s) or
                            (t.goto_sm_hoisted_vars.contains(s) and s.get(t.tree).variable.initializer == null)));
                    if (t.idiomatic and !skip_cm) {
                        try t.appendStmtComments(&arm_block, s.tok(t.tree));
                    }
                    const res = try t.transStmt(&arm_block.base, s);
                    switch (res.tag()) {
                        .declaration, .empty_block => {},
                        else => {
                            try arm_block.statements.append(t.gpa, res);
                            if (res.isNoreturn()) {
                                ended_noreturn = true;
                                break;
                            }
                        },
                    }
                },
                .switch_dispatch => |disp| {
                    var cond_scope: Scope.Condition = .{
                        .base = .{
                            .parent = &arm_block.base,
                            .id = .condition,
                        },
                    };
                    defer cond_scope.deinit();
                    const switch_enum_idx: ?u32 = if (t.idiomatic) t.extractNativeEnumIdx(disp.cond) else null;
                    var switch_expr = if (switch_enum_idx) |e_idx|
                        try t.transNativeEnumExpr(&cond_scope.base, disp.cond, e_idx, .no_as)
                    else
                        try t.transExpr(&cond_scope.base, disp.cond, .used);
                    if (switch_expr.isBoolRes()) {
                        switch_expr = try ZigTag.int_from_bool.create(t.arena, switch_expr);
                    }

                    // Group consecutive cases sharing the same target tag.
                    var disp_prongs: std.ArrayList(ZigNode) = .empty;
                    defer disp_prongs.deinit(t.gpa);

                    var ci: usize = 0;
                    while (ci < disp.cases.len) {
                        const target_tag = disp.cases[ci].target_tag;
                        var vals: std.ArrayList(ZigNode) = .empty;
                        defer vals.deinit(t.gpa);

                        while (ci < disp.cases.len and mem.eql(u8, disp.cases[ci].target_tag, target_tag)) : (ci += 1) {
                            const cs = disp.cases[ci].case_node.get(t.tree).case_stmt;
                            const val_expr = if (cs.end) |end| blk_r: {
                                const s_n = try t.transExpr(&arm_block.base, cs.start, .used);
                                const e_n = try t.transExpr(&arm_block.base, end, .used);
                                break :blk_r try ZigTag.ellipsis3.create(t.arena, .{ .lhs = s_n, .rhs = e_n });
                            } else if (switch_enum_idx) |e_idx|
                                try t.transNativeEnumExpr(&arm_block.base, cs.start, e_idx, .no_as)
                            else
                                try t.transExpr(&arm_block.base, cs.start, .used);
                            try vals.append(t.gpa, val_expr);
                        }

                        const jump = try ZigTag.continue_val.create(t.arena, .{
                            .label = state_label,
                            .val = try ZigTag.enum_literal.create(t.arena, target_tag),
                        });
                        try disp_prongs.append(t.gpa, try ZigTag.switch_prong.create(t.arena, .{
                            .cases = try t.arena.dupe(ZigNode, vals.items),
                            .cond = jump,
                        }));
                    }

                    const else_jump = try ZigTag.continue_val.create(t.arena, .{
                        .label = state_label,
                        .val = try ZigTag.enum_literal.create(t.arena, disp.else_tag),
                    });
                    try disp_prongs.append(t.gpa, try ZigTag.switch_else.create(t.arena, else_jump));

                    const disp_switch = try ZigTag.@"switch".create(t.arena, .{
                        .cond = switch_expr,
                        .cases = try t.arena.dupe(ZigNode, disp_prongs.items),
                    });
                    try arm_block.statements.append(t.gpa, disp_switch);
                    ended_noreturn = true;
                    break;
                },
            }
        }

        if (!ended_noreturn and arm_idx + 1 < arms.items.len) {
            const next_tag = arms.items[arm_idx + 1].tag;
            const fallthrough = try ZigTag.continue_val.create(t.arena, .{
                .label = state_label,
                .val = try ZigTag.enum_literal.create(t.arena, next_tag),
            });
            try arm_block.statements.append(t.gpa, fallthrough);
        } else if (!ended_noreturn and arm_idx + 1 == arms.items.len and arm_block.statements.items.len == 0) {
            if (block_scope.return_type) |ret_qt| {
                if (!ret_qt.is(t.comp, .void)) {
                    try arm_block.statements.append(t.gpa, ZigTag.@"unreachable".init());
                }
            }
        }

        const arm_body = try arm_block.complete();
        const tag_items = try t.arena.alloc(ZigNode, 1);
        tag_items[0] = try ZigTag.enum_literal.create(t.arena, arm.tag);
        prongs[arm_idx] = try ZigTag.switch_prong.create(t.arena, .{
            .cases = tag_items,
            .cond = arm_body,
        });
    }

    // 5. Emit `state: switch (State.<entry>) { ... }`.
    const init_state = try ZigTag.field_access.create(t.arena, .{
        .lhs = try ZigTag.identifier.create(t.arena, state_enum_name),
        .field_name = arms.items[0].tag,
    });
    const sm_switch = try ZigTag.@"switch".create(t.arena, .{
        .cond = init_state,
        .cases = prongs,
        .label = state_label,
    });
    try block_scope.statements.append(t.gpa, sm_switch);
}

fn transReturnStmt(t: *Translator, scope: *Scope, return_stmt: Node.ReturnStmt) TransError!ZigNode {
    switch (return_stmt.operand) {
        .none => return ZigTag.return_void.init(),
        .expr => |operand| {
            const rhs = try t.transExprCoercing(scope, operand, .used);
            const return_qt = scope.findBlockReturnType();
            return ZigTag.@"return".create(t.arena, try t.toNonBool(rhs, return_qt));
        },
        .implicit => |zero| {
            if (zero) return ZigTag.@"return".create(t.arena, ZigTag.zero_literal.init());

            const return_qt = scope.findBlockReturnType();
            if (return_qt.is(t.comp, .void)) return ZigTag.empty_block.init();

            return ZigTag.@"return".create(t.arena, ZigTag.undefined_literal.init());
        },
    }
}

/// If a statement can possibly translate to a Zig assignment (either directly because it's
/// an assignment in C or indirectly via result assignment to `_`) AND it's the sole statement
/// in the body of an if statement or loop, then we need to put the statement into its own block.
/// The `else` case here corresponds to statements that could result in an assignment. If a statement
/// class never needs a block, add its enum to the top prong.
fn maybeBlockify(t: *Translator, scope: *Scope, stmt: Node.Index) TransError!ZigNode {
    switch (stmt.get(t.tree)) {
        .break_stmt,
        .continue_stmt,
        .goto_stmt,
        .compound_stmt,
        .decl_ref_expr,
        .enumeration_ref,
        .do_while_stmt,
        .for_stmt,
        .if_stmt,
        .return_stmt,
        .null_stmt,
        .while_stmt,
        => return t.transStmt(scope, stmt),
        else => return t.blockify(scope, stmt),
    }
}

/// Translate statement and place it in its own block.
fn blockify(t: *Translator, scope: *Scope, stmt: Node.Index) TransError!ZigNode {
    var block_scope = try Scope.Block.init(t, scope, false);
    defer block_scope.deinit();
    const result = try t.transStmt(&block_scope.base, stmt);
    try block_scope.statements.append(t.gpa, result);
    return block_scope.complete();
}

fn transIfStmt(t: *Translator, scope: *Scope, if_stmt: Node.IfStmt) TransError!ZigNode {
    if (t.idiomatic) {
        if (try t.tryTransIfCapture(scope, if_stmt)) |cap_node| {
            return cap_node;
        }
    }

    var cond_scope: Scope.Condition = .{
        .base = .{
            .parent = scope,
            .id = .condition,
        },
    };
    defer cond_scope.deinit();
    const cond = try t.transBoolExpr(&cond_scope.base, if_stmt.cond);

    // block needed to keep else statement from attaching to inner while
    const must_blockify = (if_stmt.else_body != null) and switch (if_stmt.then_body.get(t.tree)) {
        .while_stmt, .do_while_stmt, .for_stmt => true,
        else => false,
    };

    const then_node = if (must_blockify)
        try t.blockify(scope, if_stmt.then_body)
    else
        try t.maybeBlockify(scope, if_stmt.then_body);

    const else_node = if (if_stmt.else_body) |stmt|
        try t.maybeBlockify(scope, stmt)
    else
        null;
    return ZigTag.@"if".create(t.arena, .{ .cond = cond, .then = then_node, .@"else" = else_node });
}

fn transWhileStmt(t: *Translator, scope: *Scope, while_stmt: Node.WhileStmt) TransError!ZigNode {
    if (t.idiomatic) {
        if (try t.tryTransWhileCapture(scope, while_stmt)) |cap_node| {
            return cap_node;
        }
    }

    var cond_scope: Scope.Condition = .{
        .base = .{
            .parent = scope,
            .id = .condition,
        },
    };
    defer cond_scope.deinit();
    const cond = try t.transBoolExpr(&cond_scope.base, while_stmt.cond);

    var loop_scope: Scope = .{
        .parent = scope,
        .id = .loop,
    };
    const body = try t.maybeBlockify(&loop_scope, while_stmt.body);
    return ZigTag.@"while".create(t.arena, .{ .cond = cond, .body = body, .cont_expr = null });
}

const OptPtrCondMatch = struct {
    decl_ref: Node.DeclRef,
    unwrapped_kind: Analysis.PtrKind,
};

/// Matches `p != NULL`, `NULL != p`, or truthy `p` where `p` is a local or
/// parameter declaration refined to `?*T` or `?[*]T` (and not already unwrapped
/// by an enclosing capture).
fn matchOptionalPtrCond(t: *const Translator, cond_expr: Node.Index) ?OptPtrCondMatch {
    var cur = cond_expr;
    while (true) {
        switch (cur.get(t.tree)) {
            .paren_expr => |p| cur = p.operand,
            .cast => |c| if (c.implicit and (c.kind == .pointer_to_bool or c.kind == .no_op)) {
                cur = c.operand;
            } else break,
            else => break,
        }
    }

    const ptr_expr: Node.Index = switch (cur.get(t.tree)) {
        .not_equal_expr => |b| blk: {
            const lhs_null = Analysis.isNullPointerExpr(t.tree, t.comp, b.lhs);
            const rhs_null = Analysis.isNullPointerExpr(t.tree, t.comp, b.rhs);
            if (lhs_null == rhs_null) return null;
            break :blk if (rhs_null) b.lhs else b.rhs;
        },
        else => cur,
    };

    var p_cur = ptr_expr;
    while (true) {
        switch (p_cur.get(t.tree)) {
            .paren_expr => |p| p_cur = p.operand,
            .cast => |c| switch (c.kind) {
                .lval_to_rval => p_cur = c.operand,
                .no_op, .bitcast => if (c.implicit and c.operand.qt(t.tree).isPointer(t.comp)) {
                    p_cur = c.operand;
                } else return null,
                else => return null,
            },
            .decl_ref_expr => |dr| {
                // Only local automatic variables and parameters can be safely
                // unwrapped (globals/static locals may alias across calls).
                switch (dr.decl.get(t.tree)) {
                    .param => {},
                    .variable => |v| {
                        if (v.storage_class != .auto and v.storage_class != .register) return null;
                        if (v.thread_local) return null;
                    },
                    else => return null,
                }
                if (t.active_unwraps.contains(dr.decl)) return null;
                const pk = t.getExprPtrKind(p_cur);
                const unwrapped: Analysis.PtrKind = switch (pk) {
                    .opt_single_ptr => .single_ptr,
                    .opt_many_ptr => .many_ptr,
                    .opt_slice_ptr => .slice_ptr,
                    else => return null,
                };
                return .{
                    .decl_ref = dr,
                    .unwrapped_kind = unwrapped,
                };
            },
            else => return null,
        }
    }
}

/// Picks a clean, collision-free capture name for `if (p) |val|` or
/// `while (cur) |node|` without shadowing outer variables or polluting C
/// variable alias lookup (`Scope.Block.makeLabelName`).
fn chooseOptCaptureName(t: *Translator, capture_scope: *Scope.Block, ptr_qt: QualType, is_while: bool) Error![]const u8 {
    if (is_while and ptr_qt.isPointer(t.comp)) {
        const child = ptr_qt.childType(t.comp);
        const rec_name_opt: ?[]const u8 = switch (child.type(t.comp)) {
            .typedef => |td| td.name.lookup(t.comp),
            .@"struct" => |r| if (!r.isAnonymous(t.comp)) r.name.lookup(t.comp) else null,
            else => null,
        };
        if (rec_name_opt) |rn| {
            if (std.ascii.eqlIgnoreCase(rn, "node") or std.ascii.endsWithIgnoreCase(rn, "_node") or std.ascii.endsWithIgnoreCase(rn, "Node")) {
                return capture_scope.makeLabelName("node");
            }
        }
        return capture_scope.makeLabelName("item");
    }
    return capture_scope.makeLabelName("val");
}

/// Lowers `if (p != NULL) { ... }` / `if (p) { ... }` on a refined optional
/// pointer into `if (p) |val| { ... }` when `p` is referenced in `then_body`
/// and never mutated, address-taken, `typeof`-inspected, or null-checked again
/// inside `then_body`.
fn tryTransIfCapture(t: *Translator, scope: *Scope, if_stmt: Node.IfStmt) TransError!?ZigNode {
    const matched = t.matchOptionalPtrCond(if_stmt.cond) orelse return null;
    const decl_node = matched.decl_ref.decl;

    const usage = Analysis.scanDeclForCapture(t.tree, t.comp, if_stmt.then_body, decl_node);
    // For `.opt_slice_ptr` unwraps, `then_body` may reference only the paired
    // omitted length parameter (which resolves to `<cap>.len`) without naming
    // `decl_node` directly, so check `usage.referenced` or paired length use.
    const referenced_in_then = usage.referenced or blk_len_ref: {
        if (matched.unwrapped_kind != .slice_ptr) break :blk_len_ref false;
        const tu = if (t.tu_info) |*info| info else break :blk_len_ref false;
        var it = tu.slice_len_to_ptr_param.iterator();
        while (it.next()) |entry| {
            if (entry.value_ptr.* == decl_node and Analysis.exprReferencesDecl(t.tree, t.comp, if_stmt.then_body, entry.key_ptr.*)) {
                break :blk_len_ref true;
            }
        }
        break :blk_len_ref false;
    };
    if (!referenced_in_then or usage.mutated or usage.addr_taken or usage.in_typeof or usage.null_checked) {
        return null;
    }

    var cond_scope: Scope.Condition = .{
        .base = .{
            .parent = scope,
            .id = .condition,
        },
    };
    defer cond_scope.deinit();
    const cond = try t.transDeclRefExpr(&cond_scope.base, matched.decl_ref);

    var capture_scope = try Scope.Block.init(t, scope, false);
    defer capture_scope.deinit();
    const cap_name = try t.chooseOptCaptureName(&capture_scope, matched.decl_ref.qt, false);

    var cap_used = false;
    try t.active_unwraps.put(t.gpa, decl_node, .{
        .capture_name = cap_name,
        .kind = matched.unwrapped_kind,
        .used = &cap_used,
    });
    const must_blockify = (if_stmt.else_body != null) and switch (if_stmt.then_body.get(t.tree)) {
        .while_stmt, .do_while_stmt, .for_stmt => true,
        else => false,
    };
    const raw_then_node = blk: {
        defer _ = t.active_unwraps.remove(decl_node);
        break :blk if (must_blockify)
            try t.blockify(&capture_scope.base, if_stmt.then_body)
        else
            try t.maybeBlockify(&capture_scope.base, if_stmt.then_body);
    };
    // Preserve any helper declarations hoisted into `capture_scope` (e.g. wide
    // string literal temporaries emitted inside a non-compound `then_body`).
    const then_node = if (capture_scope.statements.items.len > 0) blk_cap: {
        try capture_scope.statements.append(t.gpa, raw_then_node);
        break :blk_cap try capture_scope.complete();
    } else raw_then_node;

    const else_node = if (if_stmt.else_body) |stmt|
        try t.maybeBlockify(scope, stmt)
    else
        null;

    return try ZigTag.if_capture.create(t.arena, .{
        .cond = cond,
        .capture = if (cap_used) cap_name else null,
        .then = then_node,
        .@"else" = else_node,
    });
}

/// Checks whether `expr` references any local `.variable` declared directly
/// inside `stmts`. Used to prevent hoisting a tail step `cur = expr;` into
/// `while (cur) |node| : (cur = ...)` when `expr` depends on a loop-body local.
fn exprRefsDirectDeclInStmts(t: *const Translator, expr: Node.Index, stmts: []const Node.Index) bool {
    for (stmts) |s| {
        var cur = s;
        while (cur.get(t.tree) == .labeled_stmt) cur = cur.get(t.tree).labeled_stmt.body;
        switch (cur.get(t.tree)) {
            .variable => if (Analysis.exprReferencesDecl(t.tree, t.comp, expr, cur)) return true,
            .decl_stmt => |ds| {
                for (ds.decls) |d| {
                    if (d.get(t.tree) == .variable and Analysis.exprReferencesDecl(t.tree, t.comp, expr, d)) {
                        return true;
                    }
                }
            },
            else => {},
        }
    }
    return false;
}

/// Lowers `while (cur != NULL)` / `while (cur)` on a refined optional pointer
/// into `while (cur) |node| : (cur = step) { ... }` (when the compound body's
/// final statement is a plain `cur = step;` with no unnested `continue`, no
/// goto spans, and no mutations/null-checks of `cur` in preceding statements) or
/// `while (cur) |item| { ... }` when `cur` is read-only inside the loop body.
fn tryTransWhileCapture(t: *Translator, scope: *Scope, while_stmt: Node.WhileStmt) TransError!?ZigNode {
    const matched = t.matchOptionalPtrCond(while_stmt.cond) orelse return null;
    const decl_node = matched.decl_ref.decl;

    // Pattern 1: linked-list traversal `while (cur != NULL) { ...; cur = step; }`.
    pattern1: {
        if (while_stmt.body.get(t.tree) != .compound_stmt) break :pattern1;
        const compound = while_stmt.body.get(t.tree).compound_stmt;
        if (compound.body.len == 0) break :pattern1;
        if (t.fn_analysis) |analysis| {
            if (analysis.goto_plan.spansFor(while_stmt.body).len > 0) break :pattern1;
        }

        const last_stmt = compound.body[compound.body.len - 1];
        // Never hoist a labeled tail statement (`done: cur = cur->next;`).
        const assign = switch (last_stmt.get(t.tree)) {
            .assign_expr => |b| b,
            else => break :pattern1,
        };
        var lhs_cur = assign.lhs;
        while (lhs_cur.get(t.tree) == .paren_expr) lhs_cur = lhs_cur.get(t.tree).paren_expr.operand;
        const lhs_dr = switch (lhs_cur.get(t.tree)) {
            .decl_ref_expr => |dr| dr,
            else => break :pattern1,
        };
        if (lhs_dr.decl != decl_node) break :pattern1;

        const prefix_stmts = compound.body[0 .. compound.body.len - 1];
        // C `continue;` skips the tail statement whereas Zig `: (cont)` runs it.
        for (prefix_stmts) |s| {
            if (Analysis.stmtHasUnnestedContinue(t.tree, s)) break :pattern1;
        }
        if (t.exprRefsDirectDeclInStmts(assign.rhs, prefix_stmts)) break :pattern1;

        var referenced = false;
        for (prefix_stmts) |s| {
            const u = Analysis.scanDeclForCapture(t.tree, t.comp, s, decl_node);
            if (u.mutated or u.addr_taken or u.in_typeof or u.null_checked) break :pattern1;
            if (u.referenced) referenced = true;
        }
        const rhs_u = Analysis.scanDeclForCapture(t.tree, t.comp, assign.rhs, decl_node);
        if (rhs_u.mutated or rhs_u.addr_taken or rhs_u.in_typeof or rhs_u.null_checked) break :pattern1;
        if (rhs_u.referenced) referenced = true;
        if (!referenced) break :pattern1;

        var cond_scope: Scope.Condition = .{
            .base = .{
                .parent = scope,
                .id = .condition,
            },
        };
        defer cond_scope.deinit();
        const cond = try t.transDeclRefExpr(&cond_scope.base, matched.decl_ref);

        // Build `cur` LHS identifier BEFORE activating the unwrap so `cur = ...`
        // assigns to the loop variable itself rather than the immutable capture.
        const cur_c_name = t.tree.tokSlice(lhs_dr.name_tok);
        const cur_mangled = scope.getAlias(cur_c_name) orelse cur_c_name;
        const cont_lhs = try ZigTag.identifier.create(t.arena, cur_mangled);

        var capture_scope = try Scope.Block.init(t, scope, false);
        defer capture_scope.deinit();
        const cap_name = try t.chooseOptCaptureName(&capture_scope, matched.decl_ref.qt, true);

        var cap_used = false;
        try t.active_unwraps.put(t.gpa, decl_node, .{
            .capture_name = cap_name,
            .kind = matched.unwrapped_kind,
            .used = &cap_used,
        });
        defer _ = t.active_unwraps.remove(decl_node);

        // Translate the body BEFORE `cont_expr`: if the body ends in a noreturn
        // statement, hoisting `: (cur = ...)` would trigger Zig's `unreachable
        // code` error and falsely mark `cur` as mutated.
        var loop_scope: Scope = .{
            .parent = &capture_scope.base,
            .id = .loop,
        };
        var body_block = try Scope.Block.init(t, &loop_scope, false);
        defer body_block.deinit();
        var zero_span_idx: usize = 0;
        try t.transCompoundRange(&body_block, prefix_stmts, &.{}, 0, prefix_stmts.len, &zero_span_idx);
        const raw_body = try body_block.complete();
        const body = if (capture_scope.statements.items.len > 0) blk_cap: {
            try capture_scope.statements.append(t.gpa, raw_body);
            break :blk_cap try capture_scope.complete();
        } else raw_body;

        const cont_expr: ?ZigNode = if (body.isNoreturn()) null else blk_cont: {
            scope.skipVariableDiscard(cur_mangled, true);
            var incr_scope = try Scope.Block.init(t, &capture_scope.base, false);
            defer incr_scope.deinit();
            const rhs_node = try t.toNonBool(try t.transExprCoercing(&incr_scope.base, assign.rhs, .used), assign.lhs.qt(t.tree));
            const assign_node = try ZigTag.assign.create(t.arena, .{ .lhs = cont_lhs, .rhs = rhs_node });
            break :blk_cont if (incr_scope.statements.items.len == 0) assign_node else blk_c: {
                try incr_scope.statements.append(t.gpa, assign_node);
                break :blk_c try incr_scope.complete();
            };
        };

        return try ZigTag.while_capture.create(t.arena, .{
            .cond = cond,
            .capture = if (cap_used) cap_name else null,
            .cont_expr = cont_expr,
            .body = body,
        });
    }

    // Pattern 2: read-only optional `while (cur) |item| { ... }`.
    const body_u = Analysis.scanDeclForCapture(t.tree, t.comp, while_stmt.body, decl_node);
    if (!body_u.referenced or body_u.mutated or body_u.addr_taken or body_u.in_typeof or body_u.null_checked) {
        return null;
    }

    var cond_scope: Scope.Condition = .{
        .base = .{
            .parent = scope,
            .id = .condition,
        },
    };
    defer cond_scope.deinit();
    const cond = try t.transDeclRefExpr(&cond_scope.base, matched.decl_ref);

    var capture_scope = try Scope.Block.init(t, scope, false);
    defer capture_scope.deinit();
    const cap_name = try t.chooseOptCaptureName(&capture_scope, matched.decl_ref.qt, true);

    var cap_used = false;
    try t.active_unwraps.put(t.gpa, decl_node, .{
        .capture_name = cap_name,
        .kind = matched.unwrapped_kind,
        .used = &cap_used,
    });
    defer _ = t.active_unwraps.remove(decl_node);

    var loop_scope: Scope = .{
        .parent = &capture_scope.base,
        .id = .loop,
    };
    const raw_body = try t.maybeBlockify(&loop_scope, while_stmt.body);
    const body = if (capture_scope.statements.items.len > 0) blk_cap: {
        try capture_scope.statements.append(t.gpa, raw_body);
        break :blk_cap try capture_scope.complete();
    } else raw_body;
    return try ZigTag.while_capture.create(t.arena, .{
        .cond = cond,
        .capture = if (cap_used) cap_name else null,
        .cont_expr = null,
        .body = body,
    });
}

/// Lowers a C `continue;` statement.
///
/// Inside a `for`/`while` loop (`.loop`), emits a plain Zig `continue;`.
/// Inside a `do { ... } while (cond)` loop (`.do_loop`) whose body is wrapped
/// in a labeled block so `continue` jumps to `cond` rather than bypassing it,
/// emits `break :<continue_label>;` and marks the label as used. Enclosing
/// `switch` / `block` / `condition` scopes are transparently skipped because C
/// `continue` inside a `switch` targets the nearest enclosing loop.
fn transContinueStmt(t: *Translator, scope: *Scope) TransError!ZigNode {
    var cur: ?*Scope = scope;
    while (cur) |s| : (cur = s.parent) {
        switch (s.id) {
            .loop => return ZigTag.@"continue".init(),
            .do_loop => {
                const do_loop: *Scope.DoLoop = @fieldParentPtr("base", s);
                if (do_loop.continue_label) |label| {
                    do_loop.continue_label_used = true;
                    return ZigTag.break_label.create(t.arena, .{ .label = label });
                }
                return ZigTag.@"continue".init();
            },
            .root => break,
            .block, .condition, .@"switch", .sm_switch => {},
        }
    }
    return ZigTag.@"continue".init();
}

/// Lowers a C `do { ... } while (cond)` statement.
///
/// When no unnested `continue` targets this loop, emits the tidy flat form
/// `while (true) { <body>; if (!cond) break; }`. When at least one unnested
/// `continue` (including inside a `switch`, but excluding inner loops) targets
/// this loop, wraps the body in a uniquely labeled block (`blk: { ... }`) so
/// each targeting `continue;` becomes `break :blk;` and falls through to
/// `if (!cond) break;` instead of skipping the termination test.
fn transDoWhileStmt(t: *Translator, scope: *Scope, do_stmt: Node.DoWhileStmt) TransError!ZigNode {
    if (t.idiomatic and try t.isConstZeroInt(do_stmt.cond)) {
        // C macro wrappers commonly use `do { ... } while (0)` solely for statement
        // grouping. Check this BEFORE translating `do_stmt.cond` so dropped
        // compile-time zero conditions (e.g. `sizeof(__typeof__(x)) - sizeof(...)`)
        // never prematurely skip variable discards.
        if (!t.stmtHasUnnestedLoopControl(do_stmt.body, false, .break_or_continue)) {
            return switch (do_stmt.body.get(t.tree)) {
                .compound_stmt => t.transStmt(scope, do_stmt.body),
                else => t.blockify(scope, do_stmt.body),
            };
        }
    }

    const has_continue = t.stmtHasUnnestedLoopControl(do_stmt.body, false, .continue_only);
    const continue_label: ?[]const u8 = if (has_continue) blk_lbl: {
        const bs = try scope.findBlockScope(t);
        break :blk_lbl try bs.makeLabelName("blk");
    } else null;

    var loop_scope: Scope.DoLoop = .{
        .base = .{
            .parent = scope,
            .id = .do_loop,
        },
        .continue_label = continue_label,
    };

    // Translate the body before `do_stmt.cond`: if the body ends in a noreturn
    // statement AND no `continue` targeted this loop, `if (!cond) break;` is
    // unreachable so `do_stmt.cond` must not be translated (avoiding premature
    // discard skipping for variables that only appear in the unreachable
    // condition). When `continue_label_used` is true, `break :<label>;` can
    // exit the body block normally even if its final statement is noreturn
    // (e.g. `do { if (x) continue; return 1; } while (cond);`), so `cond` IS
    // reachable and must be emitted.
    var body_node = try t.transStmt(&loop_scope.base, do_stmt.body);
    if (!loop_scope.continue_label_used and body_node.isNoreturn()) {
        return ZigTag.while_true.create(t.arena, body_node);
    }

    // if (!cond) break;
    var cond_scope: Scope.Condition = .{
        .base = .{
            .parent = scope,
            .id = .condition,
        },
    };
    defer cond_scope.deinit();
    const cond = try t.transBoolExpr(&cond_scope.base, do_stmt.cond);
    if (loop_scope.continue_label_used) {
        const label = loop_scope.continue_label.?;
        const labeled_body = if (body_node.castTag(.block)) |blk| blk_wrap: {
            if (blk.data.label == null) {
                blk.data.label = label;
                break :blk_wrap body_node;
            }
            const inner = try t.arena.alloc(ZigNode, 1);
            inner[0] = body_node;
            break :blk_wrap try ZigTag.block.create(t.arena, .{ .label = label, .stmts = inner });
        } else blk_wrap: {
            const inner = try t.arena.alloc(ZigNode, 1);
            inner[0] = body_node;
            break :blk_wrap try ZigTag.block.create(t.arena, .{ .label = label, .stmts = inner });
        };

        if (cond.tag() == .true_literal) {
            const outer_stmts = try t.arena.alloc(ZigNode, 1);
            outer_stmts[0] = labeled_body;
            const outer_block = try ZigTag.block.create(t.arena, .{ .label = null, .stmts = outer_stmts });
            return ZigTag.while_true.create(t.arena, outer_block);
        }
        const if_not_break = try ZigTag.if_not_break.create(t.arena, cond);
        const outer_stmts = try t.arena.alloc(ZigNode, 2);
        outer_stmts[0] = labeled_body;
        outer_stmts[1] = if_not_break;
        const outer_block = try ZigTag.block.create(t.arena, .{ .label = null, .stmts = outer_stmts });
        return ZigTag.while_true.create(t.arena, outer_block);
    }

    if (cond.tag() == .true_literal) {
        const wrapped_body = switch (body_node.tag()) {
            .block, .empty_block, .block_single, .@"if", .if_capture, .@"while", .while_capture, .while_true, .for_range, .@"switch" => body_node,
            else => try ZigTag.block_single.create(t.arena, body_node),
        };
        return ZigTag.while_true.create(t.arena, wrapped_body);
    }
    const if_not_break = try ZigTag.if_not_break.create(t.arena, cond);

    if (do_stmt.body.get(t.tree) == .compound_stmt) {
        // there's already a block in C, so we'll append our condition to it.
        // c: do {
        // c:   a;
        // c:   b;
        // c: } while(c);
        // zig: while (true) {
        // zig:   a;
        // zig:   b;
        // zig:   if (!cond) break;
        // zig: }
        const block = body_node.castTag(.block).?;
        block.data.stmts.len += 1; // This is safe since we reserve one extra space in Scope.Block.complete.
        block.data.stmts[block.data.stmts.len - 1] = if_not_break;
    } else {
        // the C statement is without a block, so we need to create a block to contain it.
        // c: do
        // c:   a;
        // c: while(c);
        // zig: while (true) {
        // zig:   a;
        // zig:   if (!cond) break;
        // zig: }
        const statements = try t.arena.alloc(ZigNode, 2);
        statements[0] = body_node;
        statements[1] = if_not_break;
        body_node = try ZigTag.block.create(t.arena, .{ .label = null, .stmts = statements });
    }
    return ZigTag.while_true.create(t.arena, body_node);
}

fn transForStmt(t: *Translator, scope: *Scope, for_stmt: Node.ForStmt) TransError!ZigNode {
    if (t.idiomatic) {
        if (try t.tryTransForRange(scope, for_stmt)) |for_range_node| {
            return for_range_node;
        }
    }

    var loop_scope: Scope = .{
        .parent = scope,
        .id = .loop,
    };

    var block_scope: ?Scope.Block = null;
    defer if (block_scope) |*bs| bs.deinit();

    if (for_stmt.init) |init| {
        block_scope = try Scope.Block.init(t, scope, false);
        loop_scope.parent = &block_scope.?.base;
        const init_node = try t.transStmt(&block_scope.?.base, init);
        if (init_node.tag() != .declaration) try loop_scope.appendNode(init_node);
    }

    var cond_scope: Scope.Condition = .{
        .base = .{
            .parent = &loop_scope,
            .id = .condition,
        },
    };
    defer cond_scope.deinit();

    const cond = if (for_stmt.cond) |cond|
        try t.transBoolExpr(&cond_scope.base, cond)
    else
        ZigTag.true_literal.init();

    var incr_scope = try Scope.Block.init(t, &cond_scope.base, false);
    defer incr_scope.deinit();
    const cont_expr = if (for_stmt.incr) |incr| blk: {
        const last = try t.transExpr(&incr_scope.base, incr, .unused);
        if (incr_scope.statements.items.len == 0) break :blk last;
        try incr_scope.statements.append(t.gpa, last);
        break :blk try incr_scope.complete();
    } else null;

    const body = try t.maybeBlockify(&loop_scope, for_stmt.body);
    const while_node = try ZigTag.@"while".create(t.arena, .{ .cond = cond, .body = body, .cont_expr = cont_expr });
    if (block_scope) |*bs| {
        try bs.statements.append(t.gpa, while_node);
        return try bs.complete();
    } else {
        return while_node;
    }
}

const ForRangeEndBound = union(enum) {
    constant: struct { expr: Node.Index, val: aro.Value },
    decl_ref: Node.DeclRef,
};

const ForRangeMatch = struct {
    var_node: Node.Index,
    variable: Node.Variable,
    start_expr: Node.Index,
    start_val: aro.Value,
    end_bound: ForRangeEndBound,
    body_usage: Analysis.SubtreeUsage,
};

/// Unwraps a C89 outer-declared `for` initializer (`i = start`) peeling
/// parens and implicit `.to_void` casts, returning the target variable node
/// and RHS start expression if the LHS is a direct `decl_ref_expr` to a local
/// `.variable`.
fn matchC89ForInit(t: *const Translator, init_stmt: Node.Index) ?struct { var_node: Node.Index, start_expr: Node.Index } {
    var cur = init_stmt;
    while (true) {
        switch (cur.get(t.tree)) {
            .paren_expr => |p| cur = p.operand,
            .cast => |c| if (c.implicit and (c.kind == .to_void or c.kind == .no_op)) {
                cur = c.operand;
            } else break,
            else => break,
        }
    }
    const assign = switch (cur.get(t.tree)) {
        .assign_expr => |b| b,
        else => return null,
    };
    var lhs = assign.lhs;
    while (lhs.get(t.tree) == .paren_expr) {
        lhs = lhs.get(t.tree).paren_expr.operand;
    }
    const dr = switch (lhs.get(t.tree)) {
        .decl_ref_expr => |d| d,
        else => return null,
    };
    if (dr.decl.get(t.tree) != .variable) return null;
    return .{ .var_node = dr.decl, .start_expr = assign.rhs };
}

/// Validates all soundness invariants for lowering `for_stmt` with induction
/// variable `var_node` initialized to `start_expr` into a Zig range loop
/// `for (start..end) |i|`. Shared between `collectElidableC89ForVars` and
/// `tryTransForRange` so C89 elision and loop lowering can never disagree.
fn matchForRange(
    t: *Translator,
    for_stmt: Node.ForStmt,
    var_node: Node.Index,
    start_expr: Node.Index,
) Error!?ForRangeMatch {
    const analysis = t.fn_analysis orelse return null;
    const cond_expr = for_stmt.cond orelse return null;
    const incr_expr = for_stmt.incr orelse return null;

    const variable = switch (var_node.get(t.tree)) {
        .variable => |v| v,
        else => return null,
    };
    if (variable.storage_class != .auto and variable.storage_class != .register) return null;
    if (variable.thread_local or variable.qt.@"volatile" or variable.qt.@"const") return null;
    if (variable.qt.base(t.comp).type == .atomic) return null;
    if (!variable.qt.isInt(t.comp) or variable.qt.is(t.comp, .bool)) return null;
    if (t.tree.attr_map.getAttribute(var_node, .cleanup) != null) return null;

    const i_qt = variable.qt;
    const ptr_bits = t.comp.target.ptrBitWidth();
    const max_usize_u64: u64 = if (ptr_bits >= 64)
        std.math.maxInt(u64)
    else
        (@as(u64, 1) << @intCast(ptr_bits)) - 1;

    // Non-negative compile-time `start` fitting in `usize`.
    const start_val = (try t.constIntValue(start_expr)) orelse return null;
    const start_u64 = t.nonNegativeConstU64(start_val) orelse return null;
    if (start_u64 > max_usize_u64) return null;

    // Condition must be `i < end` or `end > i`.
    var cond_cur = cond_expr;
    while (true) {
        switch (cond_cur.get(t.tree)) {
            .paren_expr => |p| cond_cur = p.operand,
            .cast => |c| if (c.implicit and (c.kind == .int_to_bool or c.kind == .no_op)) {
                cond_cur = c.operand;
            } else break,
            else => break,
        }
    }
    const end_expr: Node.Index = switch (cond_cur.get(t.tree)) {
        .less_than_expr => |b| if (t.isForLoopVarExpr(b.lhs, var_node)) b.rhs else return null,
        .greater_than_expr => |b| if (t.isForLoopVarExpr(b.rhs, var_node)) b.lhs else return null,
        else => return null,
    };

    // Increment must be `i++`, `++i`, or `i += 1`.
    if (!try t.isForUnitIncrement(incr_expr, var_node)) return null;

    // Induction variable must be untouched in `body`; if read, must match `usize`.
    // If referenced inside `typeof(i)`, its Zig type must literally be `usize`
    // (e.g. `size_t`/`uintptr_t`), not a distinct same-width type like `c_ulong`.
    const body_usage = Analysis.scanDeclInSubtree(t.tree, t.comp, for_stmt.body, var_node);
    if (body_usage.mutated or body_usage.addr_taken) return null;
    if (body_usage.referenced) {
        if (t.signedness(i_qt) != .unsigned or i_qt.bitSizeof(t.comp) != ptr_bits) return null;
        if (body_usage.in_typeof and !t.isLiterallyUsizeType(i_qt)) return null;
    }

    // Verify `end` is loop-invariant, non-negative, >= `start`, and <= maxInt(i_qt).
    const i_max_val = try aro.Value.maxInt(i_qt, t.comp);
    const end_bound: ForRangeEndBound = if (try t.constIntValue(end_expr)) |end_val| blk: {
        const end_u64 = t.nonNegativeConstU64(end_val) orelse return null;
        if (end_u64 > max_usize_u64) return null;
        if (start_u64 > end_u64) return null;
        if (!end_val.compare(.lte, i_max_val, t.comp)) return null;
        break :blk .{ .constant = .{ .expr = end_expr, .val = end_val } };
    } else blk: {
        if (start_u64 != 0) return null;
        const end_dr = t.unwrapUnsignedLoopBoundDeclRef(end_expr) orelse return null;
        if (end_dr.decl == var_node) return null;
        const end_info = analysis.getVarInfo(end_dr.decl);
        switch (end_dr.decl.get(t.tree)) {
            .param => {},
            .variable => |ev| {
                if (!end_info.declared_in_fn) return null;
                if (ev.storage_class != .auto and ev.storage_class != .register) return null;
                if (ev.thread_local) return null;
            },
            else => return null,
        }
        if (end_dr.qt.@"volatile") return null;
        if (end_dr.qt.base(t.comp).type == .atomic) return null;
        if (!end_dr.qt.isInt(t.comp) or end_dr.qt.is(t.comp, .bool)) return null;
        if (t.signedness(end_dr.qt) != .unsigned) return null;
        const end_bits = end_dr.qt.bitSizeof(t.comp);
        if (end_bits > ptr_bits) return null;

        // Guarantee `end <= maxInt(i_qt)` so the C induction variable cannot wrap.
        const i_bits = i_qt.bitSizeof(t.comp);
        if (t.signedness(i_qt) == .unsigned) {
            if (end_bits > i_bits) return null;
        } else {
            if (end_bits >= i_bits) return null;
        }

        if (end_info.isMutated() or end_info.addr_taken) return null;
        break :blk .{ .decl_ref = end_dr };
    };

    return .{
        .var_node = var_node,
        .variable = variable,
        .start_expr = start_expr,
        .start_val = start_val,
        .end_bound = end_bound,
        .body_usage = body_usage,
    };
}

/// Identifies local C89 outer-declared induction variables (`size_t i; ... for (i = 0; i < n; i++)`)
/// whose declarations can be safely elided and whose `for` loops can lower to
/// Zig `for (start..end) |i|` range loops.
///
/// Soundness invariants enforced before populating `t.elided_for_vars`:
/// - `i` is declared in this function as a plain local integer (non-static,
///   non-volatile, non-const, non-atomic, no `cleanup` attr, never addr-taken).
/// - `i` has either no initializer or a pure compile-time integer constant
///   initializer (never eliding side effects).
/// - Every `for (i = ...)` loop using `i` passes `matchForRange`.
/// - `Analysis.scanDeclInSubtreeSkipping` proves `i` has ZERO references,
///   mutations, or `typeof(i)` uses anywhere in the function outside those
///   verified `for_stmt`s (ruling out post-loop reads, pre-loop reads,
///   non-convertible second loops, and nested same-var loops).
fn collectElidableC89ForVars(t: *Translator, body_node: Node.Index) Error!void {
    const analysis = t.fn_analysis orelse return;
    var loops_by_var: std.AutoArrayHashMapUnmanaged(Node.Index, std.ArrayList(Node.Index)) = .empty;
    defer {
        for (loops_by_var.values()) |*list| list.deinit(t.gpa);
        loops_by_var.deinit(t.gpa);
    }

    try t.collectC89ForLoopCandidates(body_node, analysis, &loops_by_var);
    for (loops_by_var.keys(), loops_by_var.values()) |var_node, loop_list| {
        if (loop_list.items.len == 0) continue;
        const outside = Analysis.scanDeclInSubtreeSkipping(t.tree, t.comp, body_node, var_node, loop_list.items);
        if (!outside.referenced and !outside.mutated and !outside.addr_taken and !outside.in_typeof) {
            try t.elided_for_vars.put(t.gpa, var_node, {});
        }
    }
}

fn collectC89ForLoopCandidates(
    t: *Translator,
    stmt_node: Node.Index,
    analysis: *const Analysis,
    loops_by_var: *std.AutoArrayHashMapUnmanaged(Node.Index, std.ArrayList(Node.Index)),
) Error!void {
    switch (stmt_node.get(t.tree)) {
        .compound_stmt => |c| {
            for (c.body) |s| try t.collectC89ForLoopCandidates(s, analysis, loops_by_var);
        },
        .labeled_stmt => |l| try t.collectC89ForLoopCandidates(l.body, analysis, loops_by_var),
        .if_stmt => |if_s| {
            try t.collectC89ForLoopCandidates(if_s.then_body, analysis, loops_by_var);
            if (if_s.else_body) |eb| try t.collectC89ForLoopCandidates(eb, analysis, loops_by_var);
        },
        .switch_stmt => |s| try t.collectC89ForLoopCandidates(s.body, analysis, loops_by_var),
        .case_stmt => |c| try t.collectC89ForLoopCandidates(c.body, analysis, loops_by_var),
        .default_stmt => |d| try t.collectC89ForLoopCandidates(d.body, analysis, loops_by_var),
        .while_stmt => |wh| try t.collectC89ForLoopCandidates(wh.body, analysis, loops_by_var),
        .do_while_stmt => |d| try t.collectC89ForLoopCandidates(d.body, analysis, loops_by_var),
        .for_stmt => |f| {
            if (f.init) |init_stmt| {
                if (t.matchC89ForInit(init_stmt)) |c89_init| {
                    const v_info = analysis.getVarInfo(c89_init.var_node);
                    const v_node = c89_init.var_node.get(t.tree).variable;
                    const pure_init = if (v_node.initializer) |vi| (try t.constIntValue(vi)) != null else true;
                    if (v_info.declared_in_fn and !v_info.addr_taken and pure_init) {
                        if ((try t.matchForRange(f, c89_init.var_node, c89_init.start_expr)) != null) {
                            const gop = try loops_by_var.getOrPut(t.gpa, c89_init.var_node);
                            if (!gop.found_existing) gop.value_ptr.* = .empty;
                            try gop.value_ptr.append(t.gpa, stmt_node);
                        }
                    }
                }
            }
            try t.collectC89ForLoopCandidates(f.body, analysis, loops_by_var);
        },
        else => {},
    }
}

/// Attempts to lower a canonical C counting loop — either C99
/// `for (T i = start; i < end; step) body` or C89 outer-declared
/// `T i; ... for (i = start; i < end; step) body` (when `i` is in
/// `t.elided_for_vars`) — into a Zig range loop `for (start..end) |i| body`
/// (or `|_|` when `i` is unused in `body`) without an outer `{ ... }` block.
fn tryTransForRange(t: *Translator, scope: *Scope, for_stmt: Node.ForStmt) TransError!?ZigNode {
    const init_stmt = for_stmt.init orelse return null;

    // 1. Match either C99 inline declaration `T i = start;` or verified C89
    //    outer-declared assignment `i = start` (whose outer decl was elided).
    const var_node, const start_expr = switch (init_stmt.get(t.tree)) {
        .variable => |v| .{ init_stmt, v.initializer orelse return null },
        .decl_stmt => |ds| if (ds.decls.len == 1 and ds.decls[0].get(t.tree) == .variable)
            .{ ds.decls[0], ds.decls[0].get(t.tree).variable.initializer orelse return null }
        else
            return null,
        else => blk_c89: {
            const c89_init = t.matchC89ForInit(init_stmt) orelse return null;
            if (!t.elided_for_vars.contains(c89_init.var_node)) return null;
            break :blk_c89 .{ c89_init.var_node, c89_init.start_expr };
        },
    };

    const m = (try t.matchForRange(for_stmt, var_node, start_expr)) orelse return null;

    // 2. Translate bounds and body without an outer `{ ... }` block wrapper.
    const start_node = try t.transForRangeConstBound(scope, m.start_expr, m.start_val);
    const end_node = switch (m.end_bound) {
        .constant => |c| try t.transForRangeConstBound(scope, c.expr, c.val),
        .decl_ref => |dr| try t.transDeclRefExpr(scope, dr),
    };

    var capture_scope = try Scope.Block.init(t, scope, false);
    defer capture_scope.deinit();

    var capture_name: ?[]const u8 = null;
    var dummy_discard: ast.Payload.Discard = .{
        .base = .{ .tag = .discard },
        .data = .{ .should_skip = false, .take_addr = false, .value = ZigTag.zero_literal.init() },
    };
    if (m.body_usage.referenced) {
        const i_name = t.tree.tokSlice(m.variable.name_tok);
        const mangled_i = try capture_scope.makeMangledName(i_name);
        capture_name = mangled_i;
        try capture_scope.variable_discards.putNoClobber(t.gpa, mangled_i, .{
            .node = &dummy_discard,
            .needs_mutation = false,
        });
    }

    var loop_scope: Scope = .{
        .parent = &capture_scope.base,
        .id = .loop,
    };
    const body = try t.maybeBlockify(&loop_scope, for_stmt.body);
    // If every reference to `i` in `body` was dead code pruned after `return`,
    // emit `|_|` so Zig never rejects an unused loop capture.
    if (capture_name != null and !dummy_discard.data.should_skip) {
        capture_name = null;
    }
    return try ZigTag.for_range.create(t.arena, .{
        .start = start_node,
        .end = end_node,
        .capture = capture_name,
        .body = body,
        .label = null,
    });
}

fn nonNegativeConstU64(t: *const Translator, val: aro.Value) ?u64 {
    if (val.opt_ref == .none) return null;
    const interned = t.comp.interner.get(val.ref());
    if (interned != .int) return null;
    var space: aro.Interner.Tag.Int.BigIntSpace = undefined;
    const big = interned.toBigInt(&space);
    if (!big.positive) return null;
    return big.toInt(u64) catch null;
}

/// Returns true if `expr` is a direct read of loop induction variable `var_node`,
/// allowing only parens, implicit `lval_to_rval`/`no_op`, and non-narrowing
/// implicit integer promotions/conversions.
fn isForLoopVarExpr(t: *const Translator, expr: Node.Index, var_node: Node.Index) bool {
    var cur = expr;
    while (true) {
        switch (cur.get(t.tree)) {
            .paren_expr => |p| cur = p.operand,
            .cast => |c| switch (c.kind) {
                .lval_to_rval, .no_op => cur = c.operand,
                .int_cast => {
                    if (!c.implicit) return false;
                    const src_qt = c.operand.qt(t.tree);
                    if (!src_qt.isInt(t.comp) or src_qt.is(t.comp, .bool)) return false;
                    if (src_qt.bitSizeof(t.comp) > c.qt.bitSizeof(t.comp)) return false;
                    cur = c.operand;
                },
                else => return false,
            },
            .decl_ref_expr => |dr| return dr.decl == var_node,
            else => return false,
        }
    }
}

/// Peels parens, implicit `lval_to_rval`/`no_op`, and value-preserving unsigned
/// widening casts to extract a direct `decl_ref_expr` for a runtime `for` bound.
/// Never peels signed-to-unsigned or narrowing casts.
fn unwrapUnsignedLoopBoundDeclRef(t: *Translator, expr: Node.Index) ?Node.DeclRef {
    var cur = expr;
    while (true) {
        switch (cur.get(t.tree)) {
            .paren_expr => |p| cur = p.operand,
            .cast => |c| switch (c.kind) {
                .lval_to_rval, .no_op => cur = c.operand,
                .int_cast => {
                    if (!c.implicit) return null;
                    const src_qt = c.operand.qt(t.tree);
                    if (!src_qt.isInt(t.comp) or src_qt.is(t.comp, .bool)) return null;
                    if (t.signedness(src_qt) != .unsigned) return null;
                    if (src_qt.bitSizeof(t.comp) > c.qt.bitSizeof(t.comp)) return null;
                    cur = c.operand;
                },
                else => return null,
            },
            .decl_ref_expr => |dr| return dr,
            else => return null,
        }
    }
}

/// Returns true if `incr_expr` is `i++`, `++i`, or `i += 1` targeting `var_node`.
fn isForUnitIncrement(t: *const Translator, incr_expr: Node.Index, var_node: Node.Index) Error!bool {
    var cur = incr_expr;
    while (true) {
        switch (cur.get(t.tree)) {
            .paren_expr => |p| cur = p.operand,
            .cast => |c| if (c.implicit and c.kind == .to_void) {
                cur = c.operand;
            } else break,
            else => break,
        }
    }
    switch (cur.get(t.tree)) {
        .pre_inc_expr, .post_inc_expr => |u| {
            var op = u.operand;
            while (op.get(t.tree) == .paren_expr) op = op.get(t.tree).paren_expr.operand;
            return op.get(t.tree) == .decl_ref_expr and op.get(t.tree).decl_ref_expr.decl == var_node;
        },
        .add_assign_expr => |b| {
            var lhs = b.lhs;
            while (lhs.get(t.tree) == .paren_expr) lhs = lhs.get(t.tree).paren_expr.operand;
            if (lhs.get(t.tree) != .decl_ref_expr or lhs.get(t.tree).decl_ref_expr.decl != var_node) return false;

            var rhs = b.rhs;
            while (true) {
                switch (rhs.get(t.tree)) {
                    .paren_expr => |p| rhs = p.operand,
                    .cast => |c| if (c.implicit and (c.kind == .int_cast or c.kind == .no_op)) {
                        rhs = c.operand;
                    } else break,
                    else => break,
                }
            }
            const add_b = switch (rhs.get(t.tree)) {
                .add_expr => |ab| ab,
                else => return false,
            };
            var dummy = add_b.lhs;
            while (true) {
                switch (dummy.get(t.tree)) {
                    .paren_expr => |p| dummy = p.operand,
                    .cast => |c| if (c.implicit and (c.kind == .lval_to_rval or c.kind == .no_op or c.kind == .int_cast)) {
                        dummy = c.operand;
                    } else break,
                    else => break,
                }
            }
            if (dummy.get(t.tree) != .compound_assign_dummy_expr) return false;

            const step_val = (try t.constIntValue(add_b.rhs)) orelse return false;
            return (t.nonNegativeConstU64(step_val) orelse return false) == 1;
        },
        else => return false,
    }
}

/// Returns true iff `qt` translates directly to Zig's `usize` type (via
/// `builtin_typedef_map`, e.g. `size_t` / `uintptr_t` or a typedef alias to
/// one), as opposed to a distinct same-width C integer type like `c_ulong`.
fn isLiterallyUsizeType(t: *const Translator, qt: QualType) bool {
    var cur = qt;
    while (true) {
        switch (cur._index) {
            .invalid, .auto_type, .c23_auto, .declarator_combine => return false,
            else => {},
        }
        switch (cur.type(t.comp)) {
            .typedef => |td| {
                const td_name = td.name.lookup(t.comp);
                if (builtin_typedef_map.get(td_name)) |builtin| {
                    return mem.eql(u8, builtin, "usize");
                }
                cur = td.base;
            },
            .typeof => |ty| cur = ty.base,
            else => return false,
        }
    }
}

fn transForRangeConstBound(t: *Translator, scope: *Scope, expr: Node.Index, val: aro.Value) TransError!ZigNode {
    var cur = expr;
    while (true) {
        switch (cur.get(t.tree)) {
            .paren_expr => |p| cur = p.operand,
            .cast => |c| if (c.implicit and (c.kind == .no_op or c.kind == .lval_to_rval or c.kind == .int_cast)) {
                cur = c.operand;
            } else break,
            .int_literal => {
                // Only preserve the raw literal token if its value equals the
                // evaluated `val`: an implicit narrowing `int_cast` (such as
                // `unsigned char i = 256` -> `0`) changes the numeric value.
                if (t.tree.value_map.get(cur)) |lit_val| {
                    if (lit_val.opt_ref != .none and
                        t.comp.interner.get(lit_val.ref()) == .int and
                        lit_val.compare(.eq, val, t.comp))
                    {
                        return t.transIntLiteral(scope, cur, .used, .no_as);
                    }
                }
                break;
            },
            else => break,
        }
    }
    return t.createIntNode(val);
}

fn transSwitch(t: *Translator, scope: *Scope, switch_stmt: Node.SwitchStmt) TransError!ZigNode {
    var block_scope = try Scope.Block.init(t, scope, true);
    defer block_scope.deinit();

    var switch_scope: Scope.Switch = .{
        .base = .{
            .parent = &block_scope.base,
            .id = .@"switch",
        },
        .label = block_scope.label.?,
    };

    const base_scope = &switch_scope.base;

    var cond_scope: Scope.Condition = .{
        .base = .{
            // The switch condition is not in the switch scope yet, so any `break`s
            // should apply to the outer scope e.g. `switch ({ if (x == 1) break; 0; })`.
            .parent = &block_scope.base,
            .id = .condition,
        },
    };
    defer cond_scope.deinit();
    const switch_enum_idx: ?u32 = if (t.idiomatic) t.extractNativeEnumIdx(switch_stmt.cond) else null;
    const switch_expr = if (switch_enum_idx) |e_idx|
        try t.transNativeEnumExpr(&cond_scope.base, switch_stmt.cond, e_idx, .no_as)
    else
        try t.transExpr(&cond_scope.base, switch_stmt.cond, .used);

    var cases: std.ArrayList(ZigNode) = .empty;
    defer cases.deinit(t.gpa);
    var has_default = false;

    const body_node = switch_stmt.body.get(t.tree);
    if (body_node != .compound_stmt) {
        return t.fail(error.UnsupportedTranslation, switch_stmt.switch_tok, "TODO complex switch", .{});
    }
    const body = body_node.compound_stmt.body;
    // Iterate over switch body and collect all cases.
    // Fallthrough is handled by duplicating statements.
    for (body, 0..) |stmt, i| {
        switch (stmt.get(t.tree)) {
            .case_stmt => {
                var items: std.ArrayList(ZigNode) = .empty;
                defer items.deinit(t.gpa);
                const sub = try t.transCaseStmt(base_scope, stmt, &items, switch_enum_idx);
                const res = try t.transSwitchProngStmt(base_scope, sub, body[i..]);

                if (items.items.len == 0) {
                    has_default = true;
                    const switch_else = try ZigTag.switch_else.create(t.arena, res);
                    try cases.append(t.gpa, switch_else);
                } else {
                    const switch_prong = try ZigTag.switch_prong.create(t.arena, .{
                        .cases = try t.arena.dupe(ZigNode, items.items),
                        .cond = res,
                    });
                    try cases.append(t.gpa, switch_prong);
                }
            },
            .default_stmt => |default_stmt| {
                has_default = true;

                var sub = default_stmt.body;
                while (true) switch (sub.get(t.tree)) {
                    .case_stmt => |sub_case| sub = sub_case.body,
                    .default_stmt => |sub_default| sub = sub_default.body,
                    else => break,
                };

                const res = try t.transSwitchProngStmt(base_scope, sub, body[i..]);

                const switch_else = try ZigTag.switch_else.create(t.arena, res);
                try cases.append(t.gpa, switch_else);
            },
            else => {}, // collected in transSwitchProngStmt
        }
    }

    if (!has_default) {
        const else_prong = try ZigTag.switch_else.create(t.arena, ZigTag.empty_block.init());
        try cases.append(t.gpa, else_prong);
    }

    const switch_node = try ZigTag.@"switch".create(t.arena, .{
        .cond = switch_expr,
        .cases = try t.arena.dupe(ZigNode, cases.items),
    });
    if (!switch_scope.label_used) {
        block_scope.label = null;
    }
    try block_scope.statements.append(t.gpa, switch_node);
    return try block_scope.complete();
}

/// Collects all items for this case, returns the first statement after the labels.
/// If items ends up empty, the prong should be translated as an else.
fn transCaseStmt(
    t: *Translator,
    scope: *Scope,
    stmt: Node.Index,
    items: *std.ArrayList(ZigNode),
    switch_enum_idx: ?u32,
) TransError!Node.Index {
    var sub = stmt;
    var seen_default = false;
    while (true) {
        switch (sub.get(t.tree)) {
            .default_stmt => |default_stmt| {
                seen_default = true;
                items.items.len = 0;
                sub = default_stmt.body;
            },
            .case_stmt => |case_stmt| {
                if (seen_default) {
                    items.items.len = 0;
                    sub = case_stmt.body;
                    continue;
                }

                const expr = if (case_stmt.end) |end| blk: {
                    const start_node = try t.transExpr(scope, case_stmt.start, .used);
                    const end_node = try t.transExpr(scope, end, .used);

                    break :blk try ZigTag.ellipsis3.create(t.arena, .{ .lhs = start_node, .rhs = end_node });
                } else if (switch_enum_idx) |e_idx|
                    try t.transNativeEnumExpr(scope, case_stmt.start, e_idx, .no_as)
                else
                    try t.transExpr(scope, case_stmt.start, .used);

                try items.append(t.gpa, expr);
                sub = case_stmt.body;
            },
            else => return sub,
        }
    }
}

/// Collects all statements seen by this case into a block.
/// Avoids creating a block if the first statement is a break or return.
fn transSwitchProngStmt(
    t: *Translator,
    scope: *Scope,
    stmt: Node.Index,
    body: []const Node.Index,
) TransError!ZigNode {
    switch (stmt.get(t.tree)) {
        .case_stmt, .default_stmt => unreachable,
        else => {
            var block_scope = try Scope.Block.init(t, scope, false);
            defer block_scope.deinit();

            // we do not need to translate `stmt` since it is the first stmt of `body`
            try t.transSwitchProngStmtInline(&block_scope, body);
            return try block_scope.complete();
        },
    }
}

/// Collects all statements seen by this case into a block.
fn transSwitchProngStmtInline(
    t: *Translator,
    block: *Scope.Block,
    body: []const Node.Index,
) TransError!void {
    for (body) |stmt| {
        switch (stmt.get(t.tree)) {
            .case_stmt => |case_stmt| {
                var sub = case_stmt.body;
                while (true) switch (sub.get(t.tree)) {
                    .case_stmt => |sub_case| sub = sub_case.body,
                    .default_stmt => |sub_default| sub = sub_default.body,
                    else => break,
                };
                const result = try t.transStmt(&block.base, sub);
                switch (result.tag()) {
                    .declaration, .empty_block => {},
                    else => {
                        try block.statements.append(t.gpa, result);
                        if (result.isNoreturn()) return;
                    },
                }
            },
            .default_stmt => |default_stmt| {
                var sub = default_stmt.body;
                while (true) switch (sub.get(t.tree)) {
                    .case_stmt => |sub_case| sub = sub_case.body,
                    .default_stmt => |sub_default| sub = sub_default.body,
                    else => break,
                };
                const result = try t.transStmt(&block.base, sub);
                switch (result.tag()) {
                    .declaration, .empty_block => {},
                    else => {
                        try block.statements.append(t.gpa, result);
                        if (result.isNoreturn()) return;
                    },
                }
            },
            else => {
                const result = try t.transStmt(&block.base, stmt);
                switch (result.tag()) {
                    .declaration, .empty_block => {},
                    else => {
                        try block.statements.append(t.gpa, result);
                        if (result.isNoreturn()) return;
                    },
                }
            },
        }
    }
}

fn transBreakStmt(t: *Translator, inner: *Scope) TransError!ZigNode {
    var scope = inner;

    while (true) {
        switch (scope.id) {
            .root, .loop, .do_loop => {
                return ZigTag.@"break".init();
            },
            .@"switch" => {
                const switch_scope: *Scope.Switch =
                    @fieldParentPtr("base", scope);

                switch_scope.label_used = true;
                return ZigTag.break_label.create(t.arena, .{
                    .label = switch_scope.label,
                });
            },
            .sm_switch => {
                const sm_sw: *Scope.SmSwitch =
                    @fieldParentPtr("base", scope);
                const end_lit = try ZigTag.enum_literal.create(t.arena, sm_sw.end_tag);
                return ZigTag.continue_val.create(t.arena, .{
                    .label = sm_sw.state_label,
                    .val = end_lit,
                });
            },
            .block, .condition => {
                scope = scope.parent.?;
            },
        }
    }
}

// ======================
// Expression translation
// ======================

const ResultUsed = enum { used, unused };

fn transExpr(t: *Translator, scope: *Scope, expr: Node.Index, used: ResultUsed) TransError!ZigNode {
    const qt = expr.qt(t.tree);
    return t.maybeSuppressResult(used, switch (expr.get(t.tree)) {
        .paren_expr => |paren_expr| {
            return t.transExpr(scope, paren_expr.operand, used);
        },
        .cast => |cast| return t.maybeTransCastExpr(scope, cast, cast.qt, used, .with_as),
        .decl_ref_expr => |decl_ref| try t.transDeclRefExpr(scope, decl_ref),
        .enumeration_ref => |enum_ref| enum_res: {
            if (t.idiomatic) {
                if (t.tu_info) |*tu| {
                    if (tu.getNativeEnumForField(enum_ref.decl)) |efv| {
                        break :enum_res try ZigTag.enum_literal.create(t.arena, try t.arena.dupe(u8, efv.variant_name));
                    }
                }
            }
            break :enum_res try t.transDeclRefExpr(scope, enum_ref);
        },
        .addr_of_expr => |addr_of_expr| addr_res: {
            const inner = try t.transExpr(scope, addr_of_expr.operand, .used);
            t.markLvalueMutated(scope, addr_of_expr.operand);
            break :addr_res try ZigTag.address_of.create(t.arena, inner);
        },
        .deref_expr => |deref_expr| res: {
            if (t.typeWasDemotedToOpaque(qt))
                return t.fail(error.UnsupportedTranslation, deref_expr.op_tok, "cannot dereference opaque type", .{});

            // Dereferencing a function pointer is a no-op.
            if (qt.is(t.comp, .func)) return t.transExpr(scope, deref_expr.operand, used);

            const raw_operand = try t.transExpr(scope, deref_expr.operand, .used);
            const deref_target = if (t.idiomatic and t.getExprPtrKind(deref_expr.operand) == .opt_single_ptr)
                try ZigTag.unwrap.create(t.arena, raw_operand)
            else
                raw_operand;
            break :res try ZigTag.deref.create(t.arena, deref_target);
        },
        .bool_not_expr => |bool_not_expr| bool_not_res: {
            if (t.idiomatic) {
                if (Analysis.matchNotMemcmp(t.tree, t.comp, bool_not_expr.operand)) |mc| {
                    if (try t.maybeTransMemcmpZero(scope, mc)) |node| break :bool_not_res node;
                }
            }
            const bool_operand = try t.transBoolExpr(scope, bool_not_expr.operand);
            if (t.idiomatic) {
                // Fold `!(p != null)` -> `p == null`, `!(p == null)` -> `p != null`,
                // and `!(@backingInt(e) != 0)` -> `@backingInt(e) == 0` (and vice versa)
                // so C idioms like `if (!p)` and `if (!get_status())` emit clean Zig checks.
                if (bool_operand.castTag(.not_equal)) |bin| {
                    if (bin.data.lhs.tag() == .null_literal or bin.data.rhs.tag() == .null_literal or
                        (bin.data.lhs.tag() == .int_from_enum and bin.data.rhs.tag() == .zero_literal))
                    {
                        break :bool_not_res try ZigTag.equal.create(t.arena, bin.data);
                    }
                } else if (bool_operand.castTag(.equal)) |bin| {
                    if (bin.data.lhs.tag() == .null_literal or bin.data.rhs.tag() == .null_literal or
                        (bin.data.lhs.tag() == .int_from_enum and bin.data.rhs.tag() == .zero_literal))
                    {
                        break :bool_not_res try ZigTag.not_equal.create(t.arena, bin.data);
                    }
                }
            }
            break :bool_not_res try ZigTag.not.create(t.arena, bool_operand);
        },
        .bit_not_expr => |bit_not_expr| try ZigTag.bit_not.create(t.arena, op: {
            const operand = try t.transExpr(scope, bit_not_expr.operand, .used);
            if (!operand.isBoolRes()) break :op operand;

            const casted = try ZigTag.int_from_bool.create(t.arena, operand);
            const ty = try t.transType(scope, bit_not_expr.qt, bit_not_expr.op_tok);
            break :op try ZigTag.as.create(t.arena, .{ .lhs = ty, .rhs = casted });
        }),
        .plus_expr => |plus_expr| return t.transExpr(scope, plus_expr.operand, used),
        .negate_expr => |negate_expr| res: {
            const operand_qt = negate_expr.operand.qt(t.tree);
            if (!t.typeHasWrappingOverflow(operand_qt)) {
                const sub_expr_node = try t.transExpr(scope, negate_expr.operand, .used);
                const to_negate = if (sub_expr_node.isBoolRes()) blk: {
                    const ty_node = try ZigTag.type.create(t.arena, "c_int");
                    const int_node = try ZigTag.int_from_bool.create(t.arena, sub_expr_node);
                    break :blk try ZigTag.as.create(t.arena, .{ .lhs = ty_node, .rhs = int_node });
                } else sub_expr_node;

                break :res try ZigTag.negate.create(t.arena, to_negate);
            } else {
                // Use wrapping negation (`-% x`) for unsigned scalar integers and
                // unsigned integer vectors so C modulo 2^N negation never traps.
                break :res try ZigTag.negate_wrap.create(t.arena, try t.transExpr(scope, negate_expr.operand, .used));
            }
        },
        .div_expr => |div_expr| res: {
            if (qt.isInt(t.comp) and t.signedness(qt) == .signed) {
                // signed integer division uses @divTrunc
                var lhs = try t.transExpr(scope, div_expr.lhs, .used);
                var rhs = try t.transExpr(scope, div_expr.rhs, .used);
                if (lhs.isBoolRes()) {
                    const ty = try t.transType(scope, qt, div_expr.op_tok);
                    lhs = try t.createAsNode(ty, try ZigTag.int_from_bool.create(t.arena, lhs));
                }
                if (rhs.isBoolRes()) {
                    const ty = try t.transType(scope, qt, div_expr.op_tok);
                    rhs = try t.createAsNode(ty, try ZigTag.int_from_bool.create(t.arena, rhs));
                }
                break :res try ZigTag.div_trunc.create(t.arena, .{ .lhs = lhs, .rhs = rhs });
            }
            // unsigned/float division uses the operator
            break :res try t.transBinExpr(scope, div_expr, .div);
        },
        .mod_expr => |mod_expr| res: {
            if (qt.isInt(t.comp) and t.signedness(qt) == .signed) {
                var lhs = try t.transExpr(scope, mod_expr.lhs, .used);
                if (t.idiomatic and try t.isStrictlyPositiveConstInt(mod_expr.rhs)) {
                    // Zig's `@rem` has identical semantics to C's signed `%` whenever
                    // the denominator is strictly positive (`> 0`), avoiding both the
                    // `MIN_INT % -1` hazard and the `__helpers.signedRemainder` call.
                    // Widen any `bool`, `u1`, or comptime/RLS-dependent LHS to `qt`
                    // so `@rem(lhs, rhs)` always evaluates at the full C integer width.
                    if (lhs.isBoolRes()) {
                        const ty = try t.transType(scope, qt, mod_expr.op_tok);
                        lhs = try t.createAsNode(ty, try ZigTag.int_from_bool.create(t.arena, lhs));
                    } else if (ast.mayBeNarrowOrComptimeInt(lhs)) {
                        const ty = try t.transType(scope, qt, mod_expr.op_tok);
                        lhs = try t.createAsNode(ty, lhs);
                    }
                    const rhs = if (try t.isStrippableIntLiteral(mod_expr.rhs, qt))
                        try t.transExprCoercing(scope, mod_expr.rhs, .used)
                    else
                        try t.transExpr(scope, mod_expr.rhs, .used);
                    break :res try ZigTag.rem.create(t.arena, .{ .lhs = lhs, .rhs = rhs });
                }
                // signed integer remainder uses __helpers.signedRemainder
                var rhs = try t.transExpr(scope, mod_expr.rhs, .used);
                if (lhs.isBoolRes()) {
                    const ty = try t.transType(scope, qt, mod_expr.op_tok);
                    lhs = try t.createAsNode(ty, try ZigTag.int_from_bool.create(t.arena, lhs));
                }
                if (rhs.isBoolRes()) {
                    const ty = try t.transType(scope, qt, mod_expr.op_tok);
                    rhs = try t.createAsNode(ty, try ZigTag.int_from_bool.create(t.arena, rhs));
                }
                break :res try t.createHelperCallNode(.signedRemainder, &.{ lhs, rhs });
            }
            // unsigned/float division uses the operator
            break :res try t.transBinExpr(scope, mod_expr, .mod);
        },
        .add_expr => |add_expr| res: {
            // C pointer addition is commutative (`ptr + idx` and `idx + ptr`)
            // and permits signed or arbitrarily wide integer offsets, whereas
            // Zig only supports `ptr + usize`. Route all pointer additions with
            // a signed offset, a non-pointer LHS, or an over-wide/bool offset
            // through `transPointerArithmeticOp`.
            const lhs_qt = add_expr.lhs.qt(t.tree);
            const rhs_qt = add_expr.rhs.qt(t.tree);
            if (qt.isPointer(t.comp) and (!lhs_qt.isPointer(t.comp) or
                t.signedness(lhs_qt) == .signed or
                t.signedness(rhs_qt) == .signed or
                rhs_qt.is(t.comp, .bool) or
                rhs_qt.bitSizeof(t.comp) > t.comp.target.ptrBitWidth()))
            {
                break :res try t.transPointerArithmeticOp(scope, add_expr, .add);
            }

            if (t.typeHasWrappingOverflow(qt)) {
                break :res try t.transBinExpr(scope, add_expr, .add_wrap);
            } else {
                break :res try t.transBinExpr(scope, add_expr, .add);
            }
        },
        .sub_expr => |sub_expr| res: {
            // `ptr - idx` -> ptr - usize_offset
            const lhs_qt = sub_expr.lhs.qt(t.tree);
            const rhs_qt = sub_expr.rhs.qt(t.tree);
            if (qt.isPointer(t.comp) and !rhs_qt.isPointer(t.comp) and
                (t.signedness(lhs_qt) == .signed or
                    t.signedness(rhs_qt) == .signed or
                    rhs_qt.is(t.comp, .bool) or
                    rhs_qt.bitSizeof(t.comp) > t.comp.target.ptrBitWidth()))
            {
                break :res try t.transPointerArithmeticOp(scope, sub_expr, .sub);
            }

            if (sub_expr.lhs.qt(t.tree).isPointer(t.comp) and sub_expr.rhs.qt(t.tree).isPointer(t.comp)) {
                break :res try t.transPtrDiffExpr(scope, sub_expr);
            } else if (t.typeHasWrappingOverflow(qt)) {
                break :res try t.transBinExpr(scope, sub_expr, .sub_wrap);
            } else {
                break :res try t.transBinExpr(scope, sub_expr, .sub);
            }
        },
        .mul_expr => |mul_expr| if (t.typeHasWrappingOverflow(qt))
            try t.transBinExpr(scope, mul_expr, .mul_wrap)
        else
            try t.transBinExpr(scope, mul_expr, .mul),

        .less_than_expr => |lt| try t.transCmpExpr(scope, lt, .less_than),
        .greater_than_expr => |gt| try t.transCmpExpr(scope, gt, .greater_than),
        .less_than_equal_expr => |lte| try t.transCmpExpr(scope, lte, .less_than_equal),
        .greater_than_equal_expr => |gte| try t.transCmpExpr(scope, gte, .greater_than_equal),
        .equal_expr => |equal_expr| try t.transCmpExpr(scope, equal_expr, .equal),
        .not_equal_expr => |not_equal_expr| try t.transCmpExpr(scope, not_equal_expr, .not_equal),

        .bool_and_expr => |bool_and_expr| try t.transBoolBinExpr(scope, bool_and_expr, .@"and"),
        .bool_or_expr => |bool_or_expr| try t.transBoolBinExpr(scope, bool_or_expr, .@"or"),

        .bit_and_expr => |bit_and_expr| try t.transBinExpr(scope, bit_and_expr, .bit_and),
        .bit_or_expr => |bit_or_expr| try t.transBinExpr(scope, bit_or_expr, .bit_or),
        .bit_xor_expr => |bit_xor_expr| try t.transBinExpr(scope, bit_xor_expr, .bit_xor),

        .shl_expr => |shl_expr| try t.transShiftExpr(scope, shl_expr, .shl),
        .shr_expr => |shr_expr| try t.transShiftExpr(scope, shr_expr, .shr),

        .member_access_expr => |member_access| try t.transMemberAccess(scope, .normal, member_access, null, .accessor),
        .member_access_ptr_expr => |member_access| try t.transMemberAccess(scope, .ptr, member_access, null, .accessor),
        .array_access_expr => |array_access| try t.transArrayAccess(scope, array_access, null),

        .builtin_ref => unreachable,
        .builtin_call_expr => |call| return t.transBuiltinCall(scope, call, used),
        .call_expr => |call| return t.transCall(scope, call, used),

        .builtin_types_compatible_p => |compatible| blk: {
            const lhs = try t.transType(scope, compatible.lhs, compatible.builtin_tok);
            const rhs = try t.transType(scope, compatible.rhs, compatible.builtin_tok);

            break :blk try ZigTag.equal.create(t.arena, .{
                .lhs = lhs,
                .rhs = rhs,
            });
        },
        .builtin_choose_expr => |choose| return t.transCondExpr(scope, choose, used),
        .cond_expr => |cond_expr| return t.transCondExpr(scope, cond_expr, used),
        .binary_cond_expr => |conditional| return t.transBinaryCondExpr(scope, conditional, used),
        .cond_dummy_expr => unreachable,

        .assign_expr => |assign| return t.transAssignExpr(scope, assign, used),
        .add_assign_expr => |assign| return t.transCompoundAssign(scope, assign, used),
        .sub_assign_expr => |assign| return t.transCompoundAssign(scope, assign, used),
        .mul_assign_expr => |assign| return t.transCompoundAssign(scope, assign, used),
        .div_assign_expr => |assign| return t.transCompoundAssign(scope, assign, used),
        .mod_assign_expr => |assign| return t.transCompoundAssign(scope, assign, used),
        .shl_assign_expr => |assign| return t.transCompoundAssign(scope, assign, used),
        .shr_assign_expr => |assign| return t.transCompoundAssign(scope, assign, used),
        .bit_and_assign_expr => |assign| return t.transCompoundAssign(scope, assign, used),
        .bit_xor_assign_expr => |assign| return t.transCompoundAssign(scope, assign, used),
        .bit_or_assign_expr => |assign| return t.transCompoundAssign(scope, assign, used),
        .compound_assign_dummy_expr => {
            assert(used == .used);
            return t.compound_assign_dummy.?;
        },

        .comma_expr => |comma_expr| return t.transCommaExpr(scope, comma_expr, used),
        .pre_inc_expr => |un| return t.transIncDecExpr(scope, un, .pre, .inc, used),
        .pre_dec_expr => |un| return t.transIncDecExpr(scope, un, .pre, .dec, used),
        .post_inc_expr => |un| return t.transIncDecExpr(scope, un, .post, .inc, used),
        .post_dec_expr => |un| return t.transIncDecExpr(scope, un, .post, .dec, used),

        .int_literal => return t.transIntLiteral(scope, expr, used, .with_as),
        .char_literal => return t.transCharLiteral(scope, expr, used, .with_as),
        .float_literal => return t.transFloatLiteral(scope, expr, used, .with_as),
        .string_literal_expr => |literal| try t.transStringLiteral(scope, expr, literal),
        .bool_literal => res: {
            const val = t.tree.value_map.get(expr).?;
            break :res if (val.toBool(t.comp))
                ZigTag.true_literal.init()
            else
                ZigTag.false_literal.init();
        },
        .nullptr_literal => ZigTag.null_literal.init(),
        .imaginary_literal => |literal| {
            return t.fail(error.UnsupportedTranslation, literal.op_tok, "TODO complex numbers", .{});
        },
        .compound_literal_expr => |literal| return t.transCompoundLiteral(scope, literal, used),

        .default_init_expr => |default_init| return t.transDefaultInit(scope, default_init, used, .with_as),
        .array_init_expr => |array_init| return t.transArrayInit(scope, array_init, used),
        .union_init_expr => |union_init| return t.transUnionInit(scope, union_init, used),
        .struct_init_expr => |struct_init| return t.transStructInit(scope, struct_init, used),
        .array_filler_expr => unreachable,

        .sizeof_expr => |sizeof| try t.transTypeInfo(scope, .sizeof, sizeof),
        .alignof_expr => |alignof| try t.transTypeInfo(scope, .alignof, alignof),

        .imag_expr, .real_expr => |un| {
            return t.fail(error.UnsupportedTranslation, un.op_tok, "TODO complex numbers", .{});
        },
        .addr_of_label => |addr_of_label| {
            return t.fail(error.UnsupportedTranslation, addr_of_label.label_tok, "TODO computed goto", .{});
        },

        .generic_expr => |generic| return t.transExpr(scope, generic.chosen, used),
        .generic_association_expr => |generic| return t.transExpr(scope, generic.expr, used),
        .generic_default_expr => |generic| return t.transExpr(scope, generic.expr, used),

        .stmt_expr => |stmt_expr| return t.transStmtExpr(scope, stmt_expr, used),

        .builtin_convertvector => |convertvector| try t.transConvertvectorExpr(scope, convertvector),
        .builtin_shufflevector => |shufflevector| try t.transShufflevectorExpr(scope, shufflevector),

        .builtin_va_arg_pack, .builtin_va_arg_pack_len => |va_arg_pack| {
            return t.fail(error.UnsupportedTranslation, va_arg_pack.builtin_tok, "TODO va arg pack", .{});
        },

        .compound_stmt,
        .static_assert,
        .return_stmt,
        .null_stmt,
        .if_stmt,
        .while_stmt,
        .do_while_stmt,
        .for_stmt,
        .continue_stmt,
        .break_stmt,
        .labeled_stmt,
        .switch_stmt,
        .case_stmt,
        .default_stmt,
        .goto_stmt,
        .computed_goto_stmt,
        .asm_stmt,
        .decl_stmt,
        .global_asm,
        .typedef,
        .struct_decl,
        .union_decl,
        .enum_decl,
        .function,
        .param,
        .variable,
        .enum_field,
        .record_field,
        .struct_forward_decl,
        .union_forward_decl,
        .enum_forward_decl,
        .empty_decl,
        .codegen_diagnostic,
        .alignas_type,
        .identifier_arg,
        => unreachable, // not an expression
    });
}

/// Same as `transExpr` but with the knowledge that the operand will be type coerced, and therefore
/// an `@as` would be redundant. This is used to prevent redundant `@as` in integer literals.
fn transExprCoercing(t: *Translator, scope: *Scope, expr: Node.Index, used: ResultUsed) TransError!ZigNode {
    switch (expr.get(t.tree)) {
        .paren_expr => |paren_expr| if (t.idiomatic and t.isParenthesizedLiteral(paren_expr.operand)) {
            return t.transExprCoercing(scope, paren_expr.operand, used);
        },
        .int_literal => return t.transIntLiteral(scope, expr, used, .no_as),
        .char_literal => return t.transCharLiteral(scope, expr, used, .no_as),
        .float_literal => return t.transFloatLiteral(scope, expr, used, .no_as),
        .cast => |cast| switch (cast.kind) {
            .no_op => {
                const operand = cast.operand.get(t.tree);
                if (operand == .cast) {
                    return t.transCastExpr(scope, operand.cast, cast.qt, used, .no_as);
                }
                return t.transExprCoercing(scope, cast.operand, used);
            },
            .lval_to_rval => {
                if (t.idiomatic) {
                    if (t.getMemberBitfieldInfo(cast.operand)) |bf| {
                        if (bf.info.is_bool) {
                            const raw = try t.transExpr(scope, cast.operand, .used);
                            return t.maybeSuppressResult(used, try ZigTag.not_equal.create(t.arena, .{
                                .lhs = raw,
                                .rhs = ZigTag.zero_literal.init(),
                            }));
                        }
                    }
                }
                return t.transExprCoercing(scope, cast.operand, used);
            },
            else => return t.maybeTransCastExpr(scope, cast, cast.qt, used, .no_as),
        },
        .default_init_expr => |default_init| return try t.transDefaultInit(scope, default_init, used, .no_as),
        .compound_literal_expr => |literal| {
            if (!literal.thread_local and literal.storage_class != .static) {
                return t.transExprCoercing(scope, literal.initializer, used);
            }
        },
        else => {},
    }

    return t.transExpr(scope, expr, used);
}

fn transBoolExpr(t: *Translator, scope: *Scope, expr: Node.Index) TransError!ZigNode {
    if (t.idiomatic) {
        if (t.tryFoldIntToBoolLiteral(expr)) |lit| return lit;
    }
    switch (expr.get(t.tree)) {
        .int_literal => {
            const int_val = t.tree.value_map.get(expr).?;
            return if (int_val.isZero(t.comp))
                ZigTag.false_literal.init()
            else
                ZigTag.true_literal.init();
        },
        .cast => |cast| switch (cast.kind) {
            .bool_to_int => return t.transExpr(scope, cast.operand, .used),
            .array_to_pointer => {
                const operand = cast.operand.get(t.tree);
                if (operand == .string_literal_expr) {
                    const lit = operand.string_literal_expr;
                    // @intFromPtr("foo") != 0, always true; wide/UTF string literals
                    // translate to named arrays and require `&` before `@intFromPtr`.
                    const str = try t.transStringLiteral(scope, cast.operand, lit);
                    const str_ptr = if (lit.kind == .utf8 or lit.kind == .ascii)
                        str
                    else
                        try ZigTag.address_of.create(t.arena, str);
                    const int_from_ptr = try ZigTag.int_from_ptr.create(t.arena, str_ptr);
                    return ZigTag.not_equal.create(t.arena, .{ .lhs = int_from_ptr, .rhs = ZigTag.zero_literal.init() });
                }
            },
            else => {},
        },
        else => {},
    }

    const maybe_bool_res = try t.transExpr(scope, expr, .used);
    if (maybe_bool_res.isBoolRes()) {
        return maybe_bool_res;
    }

    return t.finishBoolExpr(scope, expr.qt(t.tree), maybe_bool_res);
}

fn toNonBool(t: *Translator, node: ZigNode, qt: QualType) Error!ZigNode {
    if (!node.isBoolRes()) return node;
    if (qt.is(t.comp, .bool)) return node;
    return ZigTag.int_from_bool.create(t.arena, node);
}

/// Returns true when `-fidiomatic` promoted C type `qt` to a native Zig `enum(...)`
/// rather than emitting it as a plain integer typedef.
fn isNativeEnumType(t: *const Translator, qt: QualType) bool {
    if (!t.idiomatic) return false;
    const tu = if (t.tu_info) |*info| info else return false;
    return tu.getNativeEnum(t.comp, qt) != null;
}

/// Returns true if `node` may have untyped `@TypeOf(.enum_literal)` in Zig
/// (a bare `.variant`, or an `if`/block whose result branches are all untyped
/// enum literals) so `@backingInt(...)` cannot infer a concrete enum type.
fn mayBeUntypedEnumLiteral(node: ZigNode) bool {
    return switch (node.tag()) {
        .enum_literal => true,
        .@"if" => blk: {
            const payload = node.castTag(.@"if").?.data;
            const then_untyped = mayBeUntypedEnumLiteral(payload.then);
            const else_untyped = if (payload.@"else") |e| mayBeUntypedEnumLiteral(e) else true;
            break :blk then_untyped and else_untyped;
        },
        .block => blk: {
            const payload = node.castTag(.block).?.data;
            if (payload.stmts.len == 0) break :blk false;
            const last = payload.stmts[payload.stmts.len - 1];
            if (last.castTag(.break_val)) |bv| {
                break :blk mayBeUntypedEnumLiteral(bv.data.val);
            }
            break :blk false;
        },
        else => false,
    };
}

/// Converts a translated expression of promoted native Zig enum type `qt` to its
/// backing integer via `@backingInt(...)` so integer comparisons against `0`
/// (from C truthiness checks like `if (get_status())`) typecheck in Zig.
///
/// If `node` may resolve to `@TypeOf(.enum_literal)` (e.g. bare `.variant` or
/// `if (cond) .a else .b`), annotates it with `@as(EnumT, node)` first because
/// `@backingInt(...)` requires a concrete enum type.
fn wrapNativeEnumAsInt(t: *Translator, scope: *Scope, qt: QualType, node: ZigNode) TransError!ZigNode {
    if (!t.isNativeEnumType(qt)) return node;
    const enum_node = if (mayBeUntypedEnumLiteral(node)) blk: {
        const ne = t.tu_info.?.getNativeEnum(t.comp, qt).?;
        const ty_node = try t.transType(scope, ne.enum_qt, 0);
        break :blk try t.createAsNode(ty_node, node);
    } else node;
    return ZigTag.int_from_enum.create(t.arena, enum_node);
}

/// Finishes lowering a C scalar expression `node` (with C type `qt`) into a Zig
/// `bool` condition (`!= null` for pointers, `@backingInt(node) != 0` for
/// promoted native Zig enums, and `!= 0` for arithmetic scalars).
fn finishBoolExpr(t: *Translator, scope: *Scope, qt: QualType, node: ZigNode) TransError!ZigNode {
    const sk = qt.scalarKind(t.comp);
    if (sk == .bool) return node;
    if (sk == .nullptr_t) {
        // node == null, always true
        return ZigTag.equal.create(t.arena, .{ .lhs = node, .rhs = ZigTag.null_literal.init() });
    }
    if (sk.isPointer()) {
        // node != null
        return ZigTag.not_equal.create(t.arena, .{ .lhs = node, .rhs = ZigTag.null_literal.init() });
    }
    if (sk != .none) {
        // Native Zig enums cannot be compared directly with integer `0`.
        const lhs = try t.wrapNativeEnumAsInt(scope, qt, node);
        return ZigTag.not_equal.create(t.arena, .{ .lhs = lhs, .rhs = ZigTag.zero_literal.init() });
    }
    unreachable; // Unexpected bool expression type
}

fn maybeTransCastExpr(
    t: *Translator,
    scope: *Scope,
    cast: Node.Cast,
    dest_qt: QualType,
    used: ResultUsed,
    suppress_as: SuppressCast,
) TransError!ZigNode {
    return if (used == .used)
        t.transCastExpr(scope, cast, dest_qt, used, suppress_as)
    else
        t.transExpr(scope, cast.operand, used);
}

fn transCastExpr(
    t: *Translator,
    scope: *Scope,
    cast: Node.Cast,
    dest_qt: QualType,
    used: ResultUsed,
    suppress_as: SuppressCast,
) TransError!ZigNode {
    const operand = switch (cast.kind) {
        .no_op => {
            const operand = cast.operand.get(t.tree);
            if (operand == .cast and operand.cast.kind != .lval_to_rval) {
                return t.transCastExpr(scope, operand.cast, dest_qt, used, suppress_as);
            }
            // For signed native enums (`enum(c_int)`), Aro lowers C's implicit
            // `int -> SignedStatus` conversion (e.g. `ERR_OK`) as `.no_op` rather
            // than `.int_cast`. Delegate to `transNativeEnumExpr` so `suppress_as`
            // controls whether `.ok` gets `@as(SignedStatus, .ok)` consistently
            // with unsigned enums (`enum(c_uint)`).
            if (t.idiomatic and cast.implicit and t.isNativeEnumType(dest_qt)) {
                const dest_idx = @backingInt(dest_qt.base(t.comp).qt.unqualified()._index);
                return t.maybeSuppressResult(used, try t.transNativeEnumExpr(scope, cast.operand, dest_idx, suppress_as));
            }
            var res = try t.transExpr(scope, cast.operand, used);
            if (used == .used and dest_qt.isPointer(t.comp) and cast.operand.qt(t.tree).isPointer(t.comp)) {
                const src_elem = cast.operand.qt(t.tree).childType(t.comp);
                const dest_elem = dest_qt.childType(t.comp);
                if ((isArrayOrElemConst(t.comp, src_elem) or src_elem.is(t.comp, .func)) and !isArrayOrElemConst(t.comp, dest_elem)) {
                    res = try ZigTag.const_cast.create(t.arena, res);
                }
                if (isArrayOrElemVolatile(t.comp, src_elem) and !isArrayOrElemVolatile(t.comp, dest_elem)) {
                    res = try ZigTag.volatile_cast.create(t.arena, res);
                }
            }
            return res;
        },
        .lval_to_rval => {
            if (t.idiomatic and used == .used) {
                if (t.getMemberBitfieldInfo(cast.operand)) |bf| {
                    const raw = try t.transExpr(scope, cast.operand, .used);
                    if (bf.info.is_bool) {
                        return ZigTag.not_equal.create(t.arena, .{
                            .lhs = raw,
                            .rhs = ZigTag.zero_literal.init(),
                        });
                    }
                    if (bf.info.bit_width < bf.field_qt.bitSizeof(t.comp)) {
                        const field_ty = try t.transType(scope, bf.field_qt, cast.l_paren);
                        return t.createAsNode(field_ty, raw);
                    }
                    return raw;
                }
            }
            return t.transExpr(scope, cast.operand, used);
        },
        .function_to_pointer => {
            return t.transExpr(scope, cast.operand, used);
        },
        .int_cast => int_cast: {
            const src_qt = cast.operand.qt(t.tree);

            if (t.idiomatic) {
                if (t.tu_info) |*tu| {
                    // Implicit C `int -> NativeEnum` conversion (e.g. `return STATUS_OK;`
                    // or `cond ? STATUS_OK : st`). Emit clean enum literal / native enum
                    // value without running integer cast logic.
                    if (cast.implicit and tu.getNativeEnum(t.comp, dest_qt) != null) {
                        const dest_idx = @backingInt(dest_qt.base(t.comp).qt.unqualified()._index);
                        return t.maybeSuppressResult(used, try t.transNativeEnumExpr(scope, cast.operand, dest_idx, suppress_as));
                    }
                }
            }

            if (cast.implicit) {
                if (t.tree.value_map.get(cast.operand)) |val| {
                    const max_int = try aro.Value.maxInt(dest_qt, t.comp);
                    const min_int = try aro.Value.minInt(dest_qt, t.comp);

                    // `translate-c` maps C `char` to Zig `u8` (unsigned) even when
                    // target C `char` is signed (`minInt(.char) == -128`). Never
                    // bypass `transIntCast` for negative constants targeting an
                    // unsigned Zig type (e.g. `'\xF0'` = -16 in `const char s[]`).
                    const fits_zig_signedness = t.signedness(dest_qt) != .unsigned or val.compare(.gte, .zero, t.comp);
                    if (fits_zig_signedness and val.compare(.lte, max_int, t.comp) and val.compare(.gte, min_int, t.comp)) {
                        break :int_cast try t.transExprCoercing(scope, cast.operand, .used);
                    }
                }
            }
            if (t.idiomatic) {
                // Unsigned bitfields (`uint32_t kind : 4`) promote to `c_int` in C
                // before converting back to `uint32_t` / `c_uint` (or staying `c_int`).
                // Because `0 <= v < 2^W`, widen the raw `u<W>` packed field directly
                // to `dest_qt` without a signed `@bitCast` / `@truncate` round-trip.
                if (t.unwrapSafeUnsignedBitfieldWiden(cast.operand, src_qt, dest_qt)) |raw_bf_member| {
                    break :int_cast try t.transExpr(scope, raw_bf_member, .used);
                }
                // C integer promotions widen narrow unsigned types (e.g. `u8`/`u16`) to
                // signed `c_int` before usual arithmetic conversions cast them back to a
                // wider unsigned type (`u32`/`u64`/`usize`). Because every value of a
                // strictly narrower unsigned type is non-negative in the signed intermediate
                // type, unwrapping the promotion to a direct unsigned widening (`u8 -> u32`)
                // is strictly value-preserving and eliminates `@bitCast(@as(c_int, ...))`.
                // This MUST NOT run when the original type is signed (sign extension changes
                // upper bits) or when the destination is narrower than the original type.
                if (t.unwrapSafeUnsignedPromotion(cast.operand, src_qt, dest_qt)) |orig_expr| {
                    const orig_qt = orig_expr.qt(t.tree);
                    const orig_operand = try t.transExpr(scope, orig_expr, .used);
                    break :int_cast try t.transIntCast(orig_operand, orig_qt, dest_qt);
                }
            }
            const operand = try t.transExpr(scope, cast.operand, .used);
            break :int_cast try t.transIntCast(operand, src_qt, dest_qt);
        },
        .to_void => {
            return try t.transExpr(scope, cast.operand, used);
        },
        .null_to_pointer => null_to_pointer: {
            // Aro can fold `(side_effect(), 0)` to `.null_to_pointer` because its
            // value is 0; evaluate impure operands before yielding `null` so
            // side effects are never silently dropped.
            if (!t.isSideEffectFreeConstExpr(cast.operand)) {
                if (used == .unused) {
                    return try t.transExpr(scope, cast.operand, .unused);
                }
                var block_scope = try Scope.Block.init(t, scope, true);
                defer block_scope.deinit();
                const side_effects = try t.transExpr(&block_scope.base, cast.operand, .unused);
                try block_scope.statements.append(t.gpa, side_effects);
                try block_scope.statements.append(t.gpa, try ZigTag.break_val.create(t.arena, .{
                    .label = block_scope.label,
                    .val = ZigTag.null_literal.init(),
                }));
                break :null_to_pointer try block_scope.complete();
            }
            break :null_to_pointer ZigTag.null_literal.init();
        },
        .array_to_pointer => array_to_pointer: {
            const child_qt = dest_qt.childType(t.comp);

            loop: switch (cast.operand.get(t.tree)) {
                .string_literal_expr => |literal| {
                    const sub_expr_node = try t.transExpr(scope, cast.operand, .used);

                    const ref = if (literal.kind == .utf8 or literal.kind == .ascii)
                        sub_expr_node
                    else
                        try ZigTag.address_of.create(t.arena, sub_expr_node);

                    const casted = if (child_qt.@"const")
                        ref
                    else
                        try ZigTag.const_cast.create(t.arena, ref);

                    return t.maybeSuppressResult(used, casted);
                },
                .paren_expr => |paren_expr| {
                    continue :loop paren_expr.operand.get(t.tree);
                },
                .generic_expr => |generic| {
                    continue :loop generic.chosen.get(t.tree);
                },
                .generic_association_expr => |generic| {
                    continue :loop generic.expr.get(t.tree);
                },
                .generic_default_expr => |generic| {
                    continue :loop generic.expr.get(t.tree);
                },
                else => {},
            }

            // Flexible array members and true extern incomplete arrays are
            // already translated as pointers (`[*c]T`) or member accessors, so
            // no address-of + @ptrCast wrapping is needed. Forward-declared
            // static/extern arrays that are later defined in this TU (`definition
            // != null`) emit as fixed `[N]T` arrays in Zig, so check
            // `effectiveArrayLen` rather than only the forward decl's `qt`.
            flexible: {
                if (t.effectiveArrayLen(cast.operand) == null) {
                    return try t.transExpr(scope, cast.operand, used);
                }

                const member_index, const base_qt = switch (cast.operand.get(t.tree)) {
                    .member_access_expr => |ma| .{ ma.member_index, ma.base.qt(t.tree) },
                    .member_access_ptr_expr => |ma| .{ ma.member_index, ma.base.qt(t.tree).childType(t.comp) },
                    else => break :flexible,
                };
                const record = base_qt.getRecord(t.comp) orelse break :flexible;
                if (member_index != record.fields.len - 1 and base_qt.base(t.comp).type != .@"union") break :flexible;
                const array_ty = record.fields[member_index].qt.get(t.comp, .array) orelse break :flexible;
                if (t.isFlexibleArrayLen(array_ty.len)) return try t.transExpr(scope, cast.operand, used);
            }

            const sub_expr_node = try t.transExpr(scope, cast.operand, .used);
            t.markLvalueMutated(scope, cast.operand);
            const ref = try ZigTag.address_of.create(t.arena, sub_expr_node);
            const align_cast = try ZigTag.align_cast.create(t.arena, ref);
            var decayed = try ZigTag.ptr_cast.create(t.arena, align_cast);
            const src_arr_qt = cast.operand.qt(t.tree);
            if (isArrayOrElemConst(t.comp, src_arr_qt) and !isArrayOrElemConst(t.comp, child_qt)) {
                decayed = try ZigTag.const_cast.create(t.arena, decayed);
            }
            if (isArrayOrElemVolatile(t.comp, src_arr_qt) and !isArrayOrElemVolatile(t.comp, child_qt)) {
                decayed = try ZigTag.volatile_cast.create(t.arena, decayed);
            }
            break :array_to_pointer decayed;
        },
        .int_to_pointer => int_to_pointer: {
            // A side-effect-free compile-time zero integer cast to a pointer
            // (e.g. `(void*)(uintptr_t)0`, `(unsigned char*)Z_NULL`) represents
            // a null pointer; emitting `null` avoids `@ptrFromInt(0)` which traps
            // in Zig ReleaseSafe on non-allowzero optional pointers.
            if (try t.isConstZeroInt(cast.operand)) {
                break :int_to_pointer ZigTag.null_literal.init();
            }
            var sub_expr_node = try t.transExpr(scope, cast.operand, .used);
            const operand_qt = cast.operand.qt(t.tree);
            const ptr_bits = t.comp.target.ptrBitWidth();
            if (sub_expr_node.isBoolRes() or operand_qt.is(t.comp, .bool)) {
                sub_expr_node = try ZigTag.int_from_bool.create(t.arena, sub_expr_node);
            } else if (operand_qt.bitSizeof(t.comp) > ptr_bits) {
                if (t.signedness(operand_qt) == .signed) {
                    // Truncate wider signed integer to `isize`, then bitcast to
                    // `usize` so negative values like `(void*)-1` keep C two's
                    // complement semantics without comptime/runtime `@intCast` errors.
                    const isize_node = try ZigTag.as.create(t.arena, .{
                        .lhs = try ZigTag.type.create(t.arena, "isize"),
                        .rhs = try ZigTag.truncate.create(t.arena, sub_expr_node),
                    });
                    sub_expr_node = try ZigTag.as.create(t.arena, .{
                        .lhs = try ZigTag.type.create(t.arena, "usize"),
                        .rhs = try ZigTag.bit_cast.create(t.arena, isize_node),
                    });
                } else {
                    sub_expr_node = try ZigTag.as.create(t.arena, .{
                        .lhs = try ZigTag.type.create(t.arena, "usize"),
                        .rhs = try ZigTag.truncate.create(t.arena, sub_expr_node),
                    });
                }
            } else if (t.signedness(operand_qt) == .signed) {
                // Sign-extend signed integers to `isize` and `@bitCast` to
                // `usize` so negative pointer sentinels like `(void *)-1`
                // (`MAP_FAILED`) and `(void *)~(ptrdiff_t)1` compile cleanly.
                sub_expr_node = try t.usizeCastForWrappingPtrArithmetic(sub_expr_node);
            }
            break :int_to_pointer try ZigTag.ptr_from_int.create(t.arena, sub_expr_node);
        },
        .int_to_bool => {
            if (t.idiomatic) {
                if (t.tryFoldIntToBoolLiteral(cast.operand)) |lit| {
                    return t.maybeSuppressResult(used, lit);
                }
            }
            const sub_expr_node = try t.transExpr(scope, cast.operand, .used);
            if (sub_expr_node.isBoolRes()) return sub_expr_node;
            const operand_qt = cast.operand.qt(t.tree);
            if (operand_qt.is(t.comp, .bool)) return sub_expr_node;
            const lhs = try t.wrapNativeEnumAsInt(scope, operand_qt, sub_expr_node);
            const cmp_node = try ZigTag.not_equal.create(t.arena, .{ .lhs = lhs, .rhs = ZigTag.zero_literal.init() });
            return t.maybeSuppressResult(used, cmp_node);
        },
        .float_to_bool => {
            const sub_expr_node = try t.transExpr(scope, cast.operand, .used);
            const cmp_node = try ZigTag.not_equal.create(t.arena, .{ .lhs = sub_expr_node, .rhs = ZigTag.zero_literal.init() });
            return t.maybeSuppressResult(used, cmp_node);
        },
        .pointer_to_bool => {
            const sub_expr_node = try t.transExpr(scope, cast.operand, .used);

            // Special case function pointers as @intFromPtr(expr) != 0
            if (cast.operand.qt(t.tree).get(t.comp, .pointer)) |ptr_ty| if (ptr_ty.child.is(t.comp, .func)) {
                const ptr_node = if (sub_expr_node.tag() == .identifier)
                    try ZigTag.address_of.create(t.arena, sub_expr_node)
                else
                    sub_expr_node;
                const int_from_ptr = try ZigTag.int_from_ptr.create(t.arena, ptr_node);
                const cmp_node = try ZigTag.not_equal.create(t.arena, .{ .lhs = int_from_ptr, .rhs = ZigTag.zero_literal.init() });
                return t.maybeSuppressResult(used, cmp_node);
            };

            const cmp_node = try ZigTag.not_equal.create(t.arena, .{ .lhs = sub_expr_node, .rhs = ZigTag.null_literal.init() });
            return t.maybeSuppressResult(used, cmp_node);
        },
        .bool_to_int => bool_to_int: {
            const sub_expr_node = try t.transExpr(scope, cast.operand, .used);
            break :bool_to_int try ZigTag.int_from_bool.create(t.arena, sub_expr_node);
        },
        .bool_to_float => bool_to_float: {
            const sub_expr_node = try t.transExpr(scope, cast.operand, .used);
            const int_from_bool = try ZigTag.int_from_bool.create(t.arena, sub_expr_node);
            break :bool_to_float try ZigTag.float_from_int.create(t.arena, int_from_bool);
        },
        .bool_to_pointer => bool_to_pointer: {
            if (t.isSideEffectFreeConstExpr(cast.operand)) {
                if (t.tree.value_map.get(cast.operand)) |val| {
                    if (val.isZero(t.comp)) break :bool_to_pointer ZigTag.null_literal.init();
                }
            }
            const sub_expr_node = try t.transExpr(scope, cast.operand, .used);
            const int_from_bool = try ZigTag.int_from_bool.create(t.arena, sub_expr_node);
            break :bool_to_pointer try ZigTag.ptr_from_int.create(t.arena, int_from_bool);
        },
        .float_cast => float_cast: {
            const sub_expr_node = try t.transExpr(scope, cast.operand, .used);
            break :float_cast try ZigTag.float_cast.create(t.arena, sub_expr_node);
        },
        .int_to_float => int_to_float: {
            const sub_expr_node = try t.transExpr(scope, cast.operand, used);
            const int_node = if (sub_expr_node.isBoolRes())
                try ZigTag.int_from_bool.create(t.arena, sub_expr_node)
            else
                sub_expr_node;
            break :int_to_float try ZigTag.float_from_int.create(t.arena, int_node);
        },
        .float_to_int => float_to_int: {
            const sub_expr_node = try t.transExpr(scope, cast.operand, .used);
            break :float_to_int try ZigTag.int_from_float.create(t.arena, sub_expr_node);
        },
        .pointer_to_int => pointer_to_int: {
            const sub_expr_node = try t.transPointerCastExpr(scope, cast.operand);
            const ptr_node = try ZigTag.int_from_ptr.create(t.arena, sub_expr_node);
            break :pointer_to_int try ZigTag.int_cast.create(t.arena, ptr_node);
        },
        .bitcast => bitcast: {
            if (t.idiomatic and dest_qt.isPointer(t.comp) and Analysis.isNullPointerExpr(t.tree, t.comp, cast.operand)) {
                break :bitcast ZigTag.null_literal.init();
            }
            if (t.idiomatic and dest_qt.isPointer(t.comp)) {
                // Avoid `@ptrCast(@alignCast(@constCast("lit")))` when widening
                // a narrow string literal from C's non-const `char *` to
                // `const char *` / `const unsigned char *`: Zig string literals
                // are already `*const [N:0]u8` and coerce directly to `[*c]const u8`.
                const dest_elem = dest_qt.childType(t.comp);
                const is_u8_elem = switch (dest_elem.base(t.comp).type) {
                    .int => |int_ty| int_ty == .char or int_ty == .uchar,
                    else => false,
                };
                if (dest_elem.@"const" and !dest_elem.@"volatile" and is_u8_elem) {
                    if (cast.operand.get(t.tree) == .cast and cast.operand.get(t.tree).cast.kind == .array_to_pointer) {
                        const inner = cast.operand.get(t.tree).cast.operand;
                        if (inner.get(t.tree) == .string_literal_expr) {
                            const lit = inner.get(t.tree).string_literal_expr;
                            if (lit.kind == .ascii or lit.kind == .utf8) {
                                break :bitcast try t.transExpr(scope, inner, .used);
                            }
                        }
                    }
                }
            }
            const sub_expr_node = try t.transPointerCastExpr(scope, cast.operand);
            const operand_qt = cast.operand.qt(t.tree);
            if (dest_qt.isPointer(t.comp) and operand_qt.isPointer(t.comp)) {
                var casted = try ZigTag.align_cast.create(t.arena, sub_expr_node);
                casted = try ZigTag.ptr_cast.create(t.arena, casted);

                const src_elem = operand_qt.childType(t.comp);
                const dest_elem = dest_qt.childType(t.comp);
                if ((isArrayOrElemConst(t.comp, src_elem) or src_elem.is(t.comp, .func)) and !isArrayOrElemConst(t.comp, dest_elem)) {
                    casted = try ZigTag.const_cast.create(t.arena, casted);
                }
                if (isArrayOrElemVolatile(t.comp, src_elem) and !isArrayOrElemVolatile(t.comp, dest_elem)) {
                    casted = try ZigTag.volatile_cast.create(t.arena, casted);
                }
                break :bitcast casted;
            }

            break :bitcast try ZigTag.bit_cast.create(t.arena, sub_expr_node);
        },
        .union_cast => union_cast: {
            const union_type = try t.transType(scope, dest_qt, cast.l_paren);

            const operand_qt = cast.operand.qt(t.tree);
            const union_base = dest_qt.base(t.comp);
            const field = for (union_base.type.@"union".fields) |field| {
                if (field.qt.eql(operand_qt, t.comp)) break field;
            } else unreachable;
            const field_name = if (field.name_tok == 0) t.anonymous_record_field_names.get(.{
                .parent = union_base.qt,
                .field = field.qt,
            }).? else field.name.lookup(t.comp);

            const field_init = try t.arena.create(ast.Payload.ContainerInit.Initializer);
            field_init.* = .{
                .name = field_name,
                .value = try t.transExpr(scope, cast.operand, .used),
            };
            break :union_cast try ZigTag.container_init.create(t.arena, .{
                .lhs = union_type,
                .inits = field_init[0..1],
            });
        },
        .vector_splat => vector_splat: {
            // C scalar comparisons (`x == y`) have integer type `int` in C but
            // lower to Zig `bool`; convert via `toNonBool` (`@intFromBool`) so
            // `@splat` receives a scalar compatible with the vector element type.
            const sub_expr_node = try t.toNonBool(
                try t.transExpr(scope, cast.operand, .used),
                cast.operand.qt(t.tree),
            );
            break :vector_splat try ZigTag.splat.create(t.arena, sub_expr_node);
        },
        else => return t.fail(error.UnsupportedTranslation, cast.l_paren, "TODO translate {s} cast", .{@tagName(cast.kind)}),
    };
    if (suppress_as == .no_as) return t.maybeSuppressResult(used, operand);
    if (used == .unused) return t.maybeSuppressResult(used, operand);
    const ty_node = try t.transType(scope, dest_qt, cast.l_paren);
    return t.createAsNode(ty_node, operand);
}

fn transIntCast(t: *Translator, operand: ZigNode, src_qt: QualType, dest_qt: QualType) !ZigNode {
    if (operand.isBoolRes()) {
        // `@intFromBool` yields `u1` (value 0 or 1), which widens directly to
        // any C integer type (signed or unsigned) via `@as(DestT, ...)`. Never
        // `@bitCast` a 1-bit `u1` to a wider type such as 32-bit `c_uint`.
        return ZigTag.int_from_bool.create(t.arena, operand);
    }
    const src_dest_order = src_qt.intRankOrder(dest_qt, t.comp);
    const different_sign = t.signedness(src_qt) != t.signedness(dest_qt);
    const needs_bitcast = different_sign and !(t.signedness(src_qt) == .unsigned and src_dest_order == .lt);

    var casted = operand;
    if (src_dest_order == .gt) {
        casted = try ZigTag.truncate.create(t.arena, casted);
    }
    if (needs_bitcast) {
        if (src_dest_order != .eq) {
            const width_ty = try t.transTypeIntWidthOf(dest_qt, t.signedness(src_qt) == .signed);
            casted = try t.createAsNode(width_ty, casted);
        }
        return ZigTag.bit_cast.create(t.arena, casted);
    }
    return casted;
}

/// Same as `transExpr` but adds a `&` if the expression is an identifier referencing a function type.
fn transPointerCastExpr(t: *Translator, scope: *Scope, expr: Node.Index) TransError!ZigNode {
    const sub_expr_node = try t.transExpr(scope, expr, .used);
    switch (expr.get(t.tree)) {
        .cast => |cast| if (cast.kind == .function_to_pointer and sub_expr_node.tag() == .identifier) {
            return ZigTag.address_of.create(t.arena, sub_expr_node);
        },
        else => {},
    }
    return sub_expr_node;
}

fn transDeclRefExpr(t: *Translator, scope: *Scope, decl_ref: Node.DeclRef) TransError!ZigNode {
    if (t.wip_static_local_inits.get(decl_ref.decl)) |field_name| {
        return ZigTag.identifier.create(t.arena, field_name);
    }
    if (t.wip_var_inits.contains(decl_ref.decl)) return error.SelfReferential;

    if (t.idiomatic) {
        if (t.active_unwraps.get(decl_ref.decl)) |unwrap| {
            unwrap.used.* = true;
            return try ZigTag.identifier.create(t.arena, unwrap.capture_name);
        }
        if (t.tu_info) |*tu| {
            if (tu.getSlicePtrParamForLen(decl_ref.decl)) |ptr_param_node| {
                // Inside `if (data) |val|`, resolve omitted `len` directly to `val.len`.
                if (t.active_unwraps.get(ptr_param_node)) |unwrap| {
                    unwrap.used.* = true;
                    const cap_ident = try ZigTag.identifier.create(t.arena, unwrap.capture_name);
                    return try ZigTag.field_access.create(t.arena, .{
                        .lhs = cap_ident,
                        .field_name = "len",
                    });
                }
                if (t.fn_param_zig_names.get(ptr_param_node)) |slice_zig_name| {
                    scope.skipVariableDiscard(slice_zig_name, false);
                    const slice_ident = try ZigTag.identifier.create(t.arena, slice_zig_name);
                    const slice_base = if (tu.getParamKindByNode(ptr_param_node) == .opt_slice_ptr)
                        try ZigTag.unwrap.create(t.arena, slice_ident)
                    else
                        slice_ident;
                    return try ZigTag.field_access.create(t.arena, .{
                        .lhs = slice_base,
                        .field_name = "len",
                    });
                }
            }
        }
    }

    if (t.goto_sm_hoisted_vars.get(decl_ref.decl)) |hv| {
        switch (hv) {
            .auto => |hoisted_name| {
                scope.skipVariableDiscard(hoisted_name, false);
                return try ZigTag.identifier.create(t.arena, hoisted_name);
            },
            .wrapped => |w| {
                scope.skipVariableDiscard(w.wrapper, false);
                const wrapper_ident = try ZigTag.identifier.create(t.arena, w.wrapper);
                return try ZigTag.field_access.create(t.arena, .{
                    .lhs = wrapper_ident,
                    .field_name = w.field,
                });
            },
        }
    }

    const name = t.tree.tokSlice(decl_ref.name_tok);
    const maybe_alias = scope.getAlias(name);
    const mangled_name = maybe_alias orelse name;

    switch (decl_ref.decl.get(t.tree)) {
        .function => |function| if (function.definition == null and function.body == null) {
            // Try translating the decl again in case of out of scope declaration.
            try t.transFnDecl(scope, function, decl_ref.decl);
        },
        else => {},
    }

    const decl = decl_ref.decl.get(t.tree);
    const ref_expr = blk: {
        const identifier = try ZigTag.identifier.create(t.arena, mangled_name);
        if (decl_ref.qt.is(t.comp, .func) and maybe_alias != null) {
            break :blk try ZigTag.field_access.create(t.arena, .{
                .lhs = identifier,
                .field_name = name,
            });
        }
        if (decl == .variable and maybe_alias != null) {
            switch (decl.variable.storage_class) {
                .@"extern", .static => {
                    break :blk try ZigTag.field_access.create(t.arena, .{
                        .lhs = identifier,
                        .field_name = name,
                    });
                },
                else => {},
            }
        }
        break :blk identifier;
    };

    scope.skipVariableDiscard(mangled_name, false);
    return ref_expr;
}

/// Notifies `scope` that the local variable or parameter rooted at `expr` has
/// been mutated or had its address taken in emitted Zig code, allowing its
/// deferred `_ = &x;` discard to be elided in idiomatic mode.
fn markLvalueMutated(t: *const Translator, scope: *Scope, expr: Node.Index) void {
    if (!t.idiomatic) return;
    const dr = Analysis.findLvalueRootDecl(t.tree, t.comp, expr) orelse return;
    if (t.goto_sm_hoisted_vars.get(dr.decl)) |hv| {
        switch (hv) {
            .auto => |hoisted_name| scope.skipVariableDiscard(hoisted_name, true),
            .wrapped => {},
        }
        return;
    }
    const name = t.tree.tokSlice(dr.name_tok);
    if (scope.getAlias(name)) |mangled_name| {
        scope.skipVariableDiscard(mangled_name, true);
    }
}

/// Delegates to `Analysis.isArrayOrElemConst` (C99 §6.7.3p8 array/element `const`).
const isArrayOrElemConst = Analysis.isArrayOrElemConst;

/// Delegates to `Analysis.isArrayOrElemVolatile` (C99 §6.7.3p8 array/element `volatile`).
const isArrayOrElemVolatile = Analysis.isArrayOrElemVolatile;

/// Returns the fixed array length of `expr` if its emitted Zig declaration has
/// a fixed `[N]T` array type.
///
/// For forward-declared incomplete arrays (`extern const T a[];` or
/// `static const T a[];`) that are later defined in the same translation unit
/// (`const T a[] = { ... };`), Aro's `decl_ref_expr` carries the forward
/// declaration's incomplete `QualType` (`arrayLen == null`), while `transDecl`
/// skips the forward declaration and emits only the complete `[N]T` definition.
/// Following `variable.definition` ensures `.array_to_pointer` still emits `&a`
/// for these arrays while keeping true `extern T a[];` (emitted as `@extern([*c]T, ...)`)
/// as a pointer without `&`.
fn effectiveArrayLen(t: *const Translator, expr: Node.Index) ?u64 {
    if (expr.qt(t.tree).arrayLen(t.comp)) |len| return len;
    var cur = expr;
    while (cur.get(t.tree) == .paren_expr) {
        cur = cur.get(t.tree).paren_expr.operand;
    }
    if (cur.get(t.tree) == .decl_ref_expr) {
        var decl = cur.get(t.tree).decl_ref_expr.decl;
        while (decl.get(t.tree) == .variable) {
            const v = decl.get(t.tree).variable;
            const def = v.definition orelse break;
            if (def == decl) break;
            decl = def;
            if (decl.qt(t.tree).arrayLen(t.comp)) |len| return len;
        }
    }
    return null;
}

/// Returns true when a C pointer expression `expr` translates to a Zig pointer
/// representation that does NOT support relational ordering operators (`<`, `<=`,
/// `>`, `>=`) directly — specifically `void*` / opaque / function pointers
/// (`?*T`), single-item pointers (`*T`, `&x`), decayed string literals
/// (`*const [N:0]u8` / `&wide_lit`), optional pointers (`?[*]T`, `?*T`),
/// slices, or `null` literals.
fn needsIntFromPtrForRelCmp(t: *Translator, expr: Node.Index) bool {
    const expr_qt = expr.qt(t.tree);
    if (!expr_qt.isPointer(t.comp)) return false;
    const child_qt = expr_qt.childType(t.comp);
    if (child_qt.is(t.comp, .func) or t.typeIsOpaque(child_qt) or t.typeWasDemotedToOpaque(child_qt)) {
        return true;
    }
    if (Analysis.isNullPointerExpr(t.tree, t.comp, expr)) return true;
    if (t.mayYieldSingleItemPtr(expr)) return true;
    if (t.isDecayedStringLiteral(expr)) return true;
    if (t.idiomatic) {
        switch (t.getExprPtrKind(expr)) {
            .single_ptr, .opt_single_ptr, .opt_many_ptr, .slice_ptr, .opt_slice_ptr => return true,
            .many_ptr, .c_ptr, .slice_len_omitted => {},
        }
    }
    return false;
}

/// Converts a translated pointer expression into an integer address (`usize` or
/// `0` for `null_literal` / side-effect-free null pointer expressions) for
/// relational pointer comparisons (`<`, `<=`, `>`, `>=`).
///
/// For idiomatic slices (`[]T`) extracts `.ptr` before `@intFromPtr`; for
/// optional slices (`?[]T`) lowers to `if (node) |s| @intFromPtr(s.ptr) else 0`
/// so `node` is evaluated once and Zig never rejects `@intFromPtr(?[]T)`.
fn ptrNodeToIntForRelCmp(t: *Translator, scope: *Scope, expr: Node.Index, node: ZigNode) TransError!ZigNode {
    if (node.tag() == .null_literal or
        (Analysis.isNullPointerExpr(t.tree, t.comp, expr) and t.isSideEffectFreeConstExpr(expr)))
    {
        return ZigTag.zero_literal.init();
    }
    if (t.idiomatic) {
        switch (t.getExprPtrKind(expr)) {
            .slice_ptr => {
                const ptr_field = try ZigTag.field_access.create(t.arena, .{
                    .lhs = node,
                    .field_name = "ptr",
                });
                return ZigTag.int_from_ptr.create(t.arena, ptr_field);
            },
            .opt_slice_ptr => {
                const cap_name = if (scope.id != .root)
                    try (try scope.findBlockScope(t)).makeLabelName("s")
                else
                    "s";
                const cap_ident = try ZigTag.identifier.create(t.arena, cap_name);
                const ptr_field = try ZigTag.field_access.create(t.arena, .{
                    .lhs = cap_ident,
                    .field_name = "ptr",
                });
                const then_int = try ZigTag.int_from_ptr.create(t.arena, ptr_field);
                return ZigTag.if_capture.create(t.arena, .{
                    .cond = node,
                    .capture = cap_name,
                    .then = then_int,
                    .@"else" = ZigTag.zero_literal.init(),
                });
            },
            else => {},
        }
    }
    return ZigTag.int_from_ptr.create(t.arena, node);
}

/// Translates a C comparison expression (`==`, `!=`, `<`, `<=`, `>`, `>=`).
///
/// For relational pointer comparisons (`<`, `<=`, `>`, `>=`) where either side
/// is `void*` (`?*anyopaque`), an opaque/function pointer, a single-item pointer
/// (`&x`, `*T`, string literal), an optional pointer/slice, or `null`, lowers
/// both operands to `@intFromPtr(...)` (or `0` for `null`) because Zig only
/// permits relational ordering directly on non-optional many/C pointers.
///
/// For GCC/Clang SIMD vector comparisons, C returns an integer vector with
/// all-1s (`-1` for signed lanes, `~@as(ElemT, 0)` / `maxInt` for unsigned
/// lanes) in true lanes and `0` in false lanes — NOT Zig's `@Vector(N, bool)`.
/// Lowers vector comparisons to `@select(ElemT, lhs op rhs, @as(ResVecT,
/// @splat(all_ones)), @as(ResVecT, @splat(0)))` matching the C AST's result
/// vector type `bin.qt`.
fn transCmpExpr(t: *Translator, scope: *Scope, bin: Node.Binary, op_id: ZigTag) TransError!ZigNode {
    if (op_id == .less_than or op_id == .less_than_equal or op_id == .greater_than or op_id == .greater_than_equal) {
        if (bin.lhs.qt(t.tree).isPointer(t.comp) and bin.rhs.qt(t.tree).isPointer(t.comp)) {
            if (t.needsIntFromPtrForRelCmp(bin.lhs) or t.needsIntFromPtrForRelCmp(bin.rhs)) {
                const lhs_raw = try t.transExpr(scope, bin.lhs, .used);
                const rhs_raw = try t.transExpr(scope, bin.rhs, .used);
                const lhs_int = try t.ptrNodeToIntForRelCmp(scope, bin.lhs, lhs_raw);
                const rhs_int = try t.ptrNodeToIntForRelCmp(scope, bin.rhs, rhs_raw);
                return t.createBinOpNode(op_id, lhs_int, rhs_int);
            }
        }
    }

    const vec_ty = bin.qt.get(t.comp, .vector) orelse return t.transBinExpr(scope, bin, op_id);

    const pred = try t.transBinExpr(scope, bin, op_id);
    const elem_type = try t.transType(scope, vec_ty.elem, bin.op_tok);
    const res_vec_type = try t.transType(scope, bin.qt, bin.op_tok);

    const all_ones = if (t.signedness(vec_ty.elem) == .signed)
        try ZigTag.negate.create(t.arena, ZigTag.one_literal.init())
    else
        try ZigTag.bit_not.create(t.arena, try t.createAsNode(elem_type, ZigTag.zero_literal.init()));

    const true_vec = try t.createAsNode(res_vec_type, try ZigTag.splat.create(t.arena, all_ones));
    const false_vec = try t.createAsNode(res_vec_type, try ZigTag.splat.create(t.arena, ZigTag.zero_literal.init()));

    return ZigTag.select.create(t.arena, .{
        .element_type = elem_type,
        .pred = pred,
        .a = true_vec,
        .b = false_vec,
    });
}

fn transBinExpr(t: *Translator, scope: *Scope, bin: Node.Binary, op_id: ZigTag) TransError!ZigNode {
    if (t.idiomatic and (op_id == .equal or op_id == .not_equal)) {
        if (Analysis.matchMemcmpZeroCmp(t.tree, t.comp, bin.lhs, bin.rhs, op_id == .equal)) |mc| {
            if (try t.maybeTransMemcmpZero(scope, mc)) |node| return node;
        }
        if (t.extractNativeEnumIdx(bin.lhs)) |lhs_e| {
            if (t.extractNativeEnumIdx(bin.rhs)) |rhs_e| {
                if (lhs_e == rhs_e) {
                    const lhs_node = try t.transNativeEnumExpr(scope, bin.lhs, lhs_e, .no_as);
                    const rhs_node = try t.transNativeEnumExpr(scope, bin.rhs, rhs_e, .no_as);
                    return t.createBinOpNode(op_id, lhs_node, rhs_node);
                }
            }
        }
        if (try t.maybeTransNullPtrCmp(scope, bin, op_id)) |node| return node;
    }

    var lhs_uncasted: ZigNode = undefined;
    var rhs_uncasted: ZigNode = undefined;
    if (t.idiomatic and canStripBinOpLiteralAs(op_id)) {
        const lhs_qt = bin.lhs.qt(t.tree);
        const rhs_qt = bin.rhs.qt(t.tree);
        if (t.sameConcreteIntType(lhs_qt, rhs_qt)) {
            if (!t.isLiteralOrComptimeExpr(bin.lhs) and try t.isStrippableIntLiteral(bin.rhs, lhs_qt)) {
                lhs_uncasted = try t.transExpr(scope, bin.lhs, .used);
                // Only omit `@as` on RHS when LHS is proven to have a full-width
                // concrete runtime integer type (never `bool`/`u1`/`comptime_int`
                // or RLS-dependent expressions such as blocks or `if` of `u1`).
                rhs_uncasted = if (!ast.mayBeNarrowOrComptimeInt(lhs_uncasted))
                    try t.transExprCoercing(scope, bin.rhs, .used)
                else
                    try t.transExpr(scope, bin.rhs, .used);
            } else if (!t.isLiteralOrComptimeExpr(bin.rhs) and try t.isStrippableIntLiteral(bin.lhs, rhs_qt)) {
                rhs_uncasted = try t.transExpr(scope, bin.rhs, .used);
                lhs_uncasted = if (!ast.mayBeNarrowOrComptimeInt(rhs_uncasted))
                    try t.transExprCoercing(scope, bin.lhs, .used)
                else
                    try t.transExpr(scope, bin.lhs, .used);
            } else {
                lhs_uncasted = try t.transExpr(scope, bin.lhs, .used);
                rhs_uncasted = try t.transExpr(scope, bin.rhs, .used);
            }
        } else {
            lhs_uncasted = try t.transExpr(scope, bin.lhs, .used);
            rhs_uncasted = try t.transExpr(scope, bin.rhs, .used);
        }
    } else {
        lhs_uncasted = try t.transExpr(scope, bin.lhs, .used);
        rhs_uncasted = try t.transExpr(scope, bin.rhs, .used);
    }

    const lhs = if (lhs_uncasted.isBoolRes())
        try ZigTag.int_from_bool.create(t.arena, lhs_uncasted)
    else
        lhs_uncasted;

    const rhs = if (rhs_uncasted.isBoolRes())
        try ZigTag.int_from_bool.create(t.arena, rhs_uncasted)
    else
        rhs_uncasted;

    return t.createBinOpNode(op_id, lhs, rhs);
}

fn transBoolBinExpr(t: *Translator, scope: *Scope, bin: Node.Binary, op: ZigTag) !ZigNode {
    std.debug.assert(op == .@"and" or op == .@"or");

    const lhs = try t.transBoolExpr(scope, bin.lhs);
    const rhs = try t.transBoolExpr(scope, bin.rhs);

    return t.createBinOpNode(op, lhs, rhs);
}

fn transShiftExpr(t: *Translator, scope: *Scope, bin: Node.Binary, op_id: ZigTag) !ZigNode {
    std.debug.assert(op_id == .shl or op_id == .shr);

    var lhs = try t.transExpr(scope, bin.lhs, .used);
    if (lhs.isBoolRes()) {
        // C comparisons evaluate to `int`; widen `@intFromBool` to the C LHS
        // integer type so `u1 << k` does not fail Zig's `Log2Int(u1) == u0` check.
        const lhs_ty = try t.transType(scope, bin.lhs.qt(t.tree), bin.op_tok);
        lhs = try t.createAsNode(lhs_ty, try ZigTag.int_from_bool.create(t.arena, lhs));
    }
    const rhs = try t.transShiftRhs(scope, bin.lhs.qt(t.tree), bin.rhs);

    return t.createBinOpNode(op_id, lhs, rhs);
}

/// Translates the shift amount operand for `<<`, `>>`, `<<=`, and `>>=`.
/// In idiomatic mode, when the shift amount is a comptime-known integer in
/// `[0, bit_width(lhs))`, emits a plain `comptime_int` literal which Zig coerces
/// directly to `std.math.Log2Int(T)` without `@intCast`. Runtime or out-of-range
/// shift counts retain `@intCast` (or `@intFromBool` for Zig `bool` operands).
fn transShiftRhs(t: *Translator, scope: *Scope, lhs_qt: QualType, rhs_expr: Node.Index) TransError!ZigNode {
    if (t.idiomatic and lhs_qt.isInt(t.comp)) {
        const lhs_bits = lhs_qt.bitSizeof(t.comp);
        if (lhs_bits > 0) {
            if (try t.constIntValue(rhs_expr)) |val| {
                if (val.toInt(u64, t.comp)) |shift_amt| {
                    if (shift_amt < lhs_bits) {
                        return switch (rhs_expr.get(t.tree)) {
                            .int_literal => t.createIntNodePreserveRadix(rhs_expr.tok(t.tree), val),
                            else => t.createIntNode(val),
                        };
                    }
                }
            }
        }
    }
    const rhs = try t.transExpr(scope, rhs_expr, .used);
    if (rhs.isBoolRes()) {
        return ZigTag.int_from_bool.create(t.arena, rhs);
    }
    return ZigTag.int_cast.create(t.arena, rhs);
}

/// Returns true when `expr` is a C string literal decayed to a pointer via
/// `.array_to_pointer` (through parens, `_Generic`, or implicit `.no_op` casts).
/// Such expressions translate to `*const [N:0]u8` / `*[N:0]u8` (via `@constCast`)
/// without an `@as([*c]..., ...)` wrapper, which causes Zig peer-type resolution
/// in ternary expressions (`cond ? "a" : "bb"`, `ptr ? ptr : "lit"`) to either
/// fail (`incompatible types: '[*c]u8' and '*[N:0]u8'`) or resolve to a slice
/// `[:0]u8` (rejected by C variadic functions like `printf`).
fn isDecayedStringLiteral(t: *const Translator, expr: Node.Index) bool {
    var cur = expr;
    while (true) {
        switch (cur.get(t.tree)) {
            .paren_expr => |p| cur = p.operand,
            .generic_expr => |g| cur = g.chosen,
            .generic_association_expr => |g| cur = g.expr,
            .generic_default_expr => |g| cur = g.expr,
            .cast => |c| switch (c.kind) {
                .no_op => cur = c.operand,
                .array_to_pointer => return t.isStringLiteralExpr(c.operand),
                else => return false,
            },
            else => return false,
        }
    }
}

fn transCondExpr(
    t: *Translator,
    scope: *Scope,
    conditional: Node.Conditional,
    used: ResultUsed,
) TransError!ZigNode {
    var cond_scope: Scope.Condition = .{
        .base = .{
            .parent = scope,
            .id = .condition,
        },
    };
    defer cond_scope.deinit();

    const res_is_bool = conditional.qt.is(t.comp, .bool);
    const cond = try t.transBoolExpr(&cond_scope.base, conditional.cond);

    const res_ptr_ty: ?ZigNode = if (used == .used and conditional.qt.isPointer(t.comp) and
        (t.isDecayedStringLiteral(conditional.then_expr) or t.isDecayedStringLiteral(conditional.else_expr)))
        try t.transType(scope, conditional.qt, conditional.cond_tok)
    else
        null;

    var then_body = try t.transExpr(scope, conditional.then_expr, used);
    if (used == .unused) {
        then_body = try ZigTag.block_single.create(t.arena, then_body);
    } else if (!res_is_bool and then_body.isBoolRes()) {
        then_body = try ZigTag.int_from_bool.create(t.arena, then_body);
    } else if (res_ptr_ty) |ptr_ty| {
        if (t.isDecayedStringLiteral(conditional.then_expr)) {
            then_body = try t.createAsNode(ptr_ty, then_body);
        }
    }

    var else_body = try t.transExpr(scope, conditional.else_expr, used);
    if (!res_is_bool and else_body.isBoolRes()) {
        else_body = try ZigTag.int_from_bool.create(t.arena, else_body);
    } else if (res_ptr_ty) |ptr_ty| {
        if (t.isDecayedStringLiteral(conditional.else_expr)) {
            else_body = try t.createAsNode(ptr_ty, else_body);
        }
    }

    // The `ResultUsed` is forwarded to both branches so no need to suppress the result here.
    return ZigTag.@"if".create(t.arena, .{ .cond = cond, .then = then_body, .@"else" = else_body });
}

fn transBinaryCondExpr(
    t: *Translator,
    scope: *Scope,
    conditional: Node.Conditional,
    used: ResultUsed,
) TransError!ZigNode {
    // GNU extension of the ternary operator where the middle expression is
    // omitted (<foo> ?: <bar>), <foo> is returned if it evaluates to true, otherwise <bar> is returned.
    // see https://gcc.gnu.org/onlinedocs/gcc/Conditionals.html

    if (used == .unused) {
        // Result unused so this can be translated as
        // if (!condition) else_expr;
        // This is because if the first operand is nonzero, the expression short-circuits.
        // That means the else-case is evaluated if the first operand _is_ zero.
        var cond_scope: Scope.Condition = .{
            .base = .{
                .parent = scope,
                .id = .condition,
            },
        };
        defer cond_scope.deinit();
        const cond = try t.transBoolExpr(&cond_scope.base, conditional.cond);
        const negated_cond = try ZigTag.not.create(t.arena, cond);

        return ZigTag.@"if".create(t.arena, .{
            .cond = negated_cond,
            .then = try t.transExpr(scope, conditional.else_expr, .unused),
            .@"else" = null,
        });
    }

    const res_is_bool = conditional.qt.is(t.comp, .bool);
    // c:   (condition)?:(else_expr)
    // zig: (blk: {
    //          const _cond_temp = (condition);
    //          break :blk if (_cond_temp) _cond_temp else (else_expr);
    //      })
    var block_scope = try Scope.Block.init(t, scope, true);
    defer block_scope.deinit();

    const res_ptr_ty: ?ZigNode = if (conditional.qt.isPointer(t.comp) and
        (t.isDecayedStringLiteral(conditional.cond) or t.isDecayedStringLiteral(conditional.else_expr)))
        try t.transType(&block_scope.base, conditional.qt, conditional.cond_tok)
    else
        null;

    const cond_temp = try block_scope.reserveMangledName("cond_temp");
    var init_node = try t.transExpr(&block_scope.base, conditional.cond, .used);
    if (res_ptr_ty) |ptr_ty| {
        if (t.isDecayedStringLiteral(conditional.cond)) {
            init_node = try t.createAsNode(ptr_ty, init_node);
        }
    }
    const temp_decl = try ZigTag.var_simple.create(t.arena, .{ .name = cond_temp, .init = init_node });
    try block_scope.statements.append(t.gpa, temp_decl);

    var cond_scope: Scope.Condition = .{
        .base = .{
            .parent = &block_scope.base,
            .id = .condition,
        },
    };
    defer cond_scope.deinit();

    const cond_ident = try ZigTag.identifier.create(t.arena, cond_temp);
    const cond_node = try t.finishBoolExpr(&cond_scope.base, conditional.cond.qt(t.tree), cond_ident);
    var then_body = cond_ident;
    if (!res_is_bool and init_node.isBoolRes()) {
        then_body = try ZigTag.int_from_bool.create(t.arena, then_body);
    }

    var else_body = try t.transExpr(&block_scope.base, conditional.else_expr, .used);
    if (!res_is_bool and else_body.isBoolRes()) {
        else_body = try ZigTag.int_from_bool.create(t.arena, else_body);
    } else if (res_ptr_ty) |ptr_ty| {
        if (t.isDecayedStringLiteral(conditional.else_expr)) {
            else_body = try t.createAsNode(ptr_ty, else_body);
        }
    }
    const if_node = try ZigTag.@"if".create(t.arena, .{
        .cond = cond_node,
        .then = then_body,
        .@"else" = else_body,
    });
    const break_node = try ZigTag.break_val.create(t.arena, .{
        .label = block_scope.label,
        .val = if_node,
    });
    try block_scope.statements.append(t.gpa, break_node);
    return block_scope.complete();
}

fn transCommaExpr(t: *Translator, scope: *Scope, bin: Node.Binary, used: ResultUsed) TransError!ZigNode {
    if (used == .unused) {
        const lhs = try t.transExprCoercing(scope, bin.lhs, .unused);
        try scope.appendNode(lhs);
        const rhs = try t.transExprCoercing(scope, bin.rhs, .unused);
        return rhs;
    }

    var block_scope = try Scope.Block.init(t, scope, true);
    defer block_scope.deinit();

    const lhs = try t.transExprCoercing(&block_scope.base, bin.lhs, .unused);
    try block_scope.statements.append(t.gpa, lhs);

    const rhs = if (t.idiomatic and t.isBitfieldReadExpr(bin.rhs))
        try t.transExpr(&block_scope.base, bin.rhs, .used)
    else
        try t.transExprCoercing(&block_scope.base, bin.rhs, .used);
    const break_node = try ZigTag.break_val.create(t.arena, .{
        .label = block_scope.label,
        .val = try t.toNonBool(rhs, bin.qt),
    });
    try block_scope.statements.append(t.gpa, break_node);

    return try block_scope.complete();
}

fn transAssignExpr(t: *Translator, scope: *Scope, bin: Node.Binary, used: ResultUsed) !ZigNode {
    if (t.idiomatic) {
        if (t.getMemberBitfieldInfo(bin.lhs)) |bf| {
            return t.transBitfieldAssignExpr(scope, bin, bf, used);
        }
    }
    if (used == .unused) {
        const lhs = try t.transExpr(scope, bin.lhs, .used);
        const rhs = try t.transExprCoercing(scope, bin.rhs, .used);

        const lhs_qt = bin.lhs.qt(t.tree);
        t.markLvalueMutated(scope, bin.lhs);
        return t.createBinOpNode(.assign, lhs, try t.toNonBool(rhs, lhs_qt));
    }

    var block_scope = try Scope.Block.init(t, scope, true);
    defer block_scope.deinit();

    const tmp = try block_scope.reserveMangledName("tmp");

    const lhs_qt = bin.lhs.qt(t.tree);
    // When assigning to a promoted native Zig enum in a value-producing expression
    // (e.g. `if ((st = ERR_OK))`), translate the RHS with `.with_as` so `tmp`
    // gets concrete type `SignedStatus` rather than `@TypeOf(.enum_literal)`
    // (which Zig rejects in `@backingInt(blk)`).
    const rhs = if (t.isNativeEnumType(lhs_qt)) blk_enum: {
        const lhs_enum_idx = @backingInt(lhs_qt.base(t.comp).qt.unqualified()._index);
        break :blk_enum try t.transNativeEnumExpr(&block_scope.base, bin.rhs, lhs_enum_idx, .with_as);
    } else try t.transExpr(&block_scope.base, bin.rhs, .used);
    const tmp_decl = try ZigTag.var_simple.create(t.arena, .{
        .name = tmp,
        .init = try t.toNonBool(rhs, lhs_qt),
    });
    try block_scope.statements.append(t.gpa, tmp_decl);

    const lhs = try t.transExprCoercing(&block_scope.base, bin.lhs, .used);
    const tmp_ident = try ZigTag.identifier.create(t.arena, tmp);

    const assign = try t.createBinOpNode(.assign, lhs, tmp_ident);
    try block_scope.statements.append(t.gpa, assign);

    const break_node = try ZigTag.break_val.create(t.arena, .{
        .label = block_scope.label,
        .val = tmp_ident,
    });
    try block_scope.statements.append(t.gpa, break_node);

    t.markLvalueMutated(scope, bin.lhs);
    return try block_scope.complete();
}

fn transCompoundAssign(
    t: *Translator,
    scope: *Scope,
    assign: Node.Binary,
    used: ResultUsed,
) !ZigNode {
    // If the result is unused we can try using the equivalent Zig operator
    // without a block
    const lhs_bf = if (t.idiomatic) t.getMemberBitfieldInfo(assign.lhs) else null;
    if (used == .unused and lhs_bf == null) {
        if (try t.transCompoundAssignSimple(scope, null, assign)) |some| {
            t.markLvalueMutated(scope, assign.lhs);
            return some;
        }
    }

    // Otherwise we need to wrap the the compound assignment in a block.
    var block_scope = try Scope.Block.init(t, scope, used == .used);
    defer block_scope.deinit();
    const ref = try block_scope.reserveMangledName("ref");

    const lhs_expr = try t.transExpr(&block_scope.base, assign.lhs, .used);
    const addr_of = try ZigTag.address_of.create(t.arena, lhs_expr);
    const ref_decl = try ZigTag.var_simple.create(t.arena, .{ .name = ref, .init = addr_of });
    try block_scope.statements.append(t.gpa, ref_decl);

    const lhs_node = try ZigTag.identifier.create(t.arena, ref);
    const ref_node = try ZigTag.deref.create(t.arena, lhs_node);

    // Use the equivalent Zig operator if possible.
    if (lhs_bf == null) {
        if (try t.transCompoundAssignSimple(&block_scope.base, ref_node, assign)) |some| {
            try block_scope.statements.append(t.gpa, some);
        } else {
            const old_dummy = t.compound_assign_dummy;
            defer t.compound_assign_dummy = old_dummy;
            t.compound_assign_dummy = ref_node;

            // Otherwise do the operation and assignment separately.
            const raw_rhs = try t.transExprCoercing(&block_scope.base, assign.rhs, .used);
            const rhs_node = try t.toNonBool(raw_rhs, assign.lhs.qt(t.tree));
            const assign_node = try t.createBinOpNode(.assign, ref_node, rhs_node);
            try block_scope.statements.append(t.gpa, assign_node);
        }
    } else {
        const bf = lhs_bf.?;
        const old_dummy = t.compound_assign_dummy;
        defer t.compound_assign_dummy = old_dummy;
        t.compound_assign_dummy = if (bf.info.is_bool)
            try ZigTag.not_equal.create(t.arena, .{ .lhs = ref_node, .rhs = ZigTag.zero_literal.init() })
        else if (bf.info.bit_width < bf.field_qt.bitSizeof(t.comp))
            try t.createAsNode(try t.transType(&block_scope.base, bf.field_qt, assign.op_tok), ref_node)
        else
            ref_node;

        const rhs_node = try t.transBitfieldRhs(&block_scope.base, assign.rhs, bf, false);
        const assign_node = try t.createBinOpNode(.assign, ref_node, rhs_node);
        try block_scope.statements.append(t.gpa, assign_node);
    }

    if (used == .used) {
        const val_node = if (lhs_bf) |bf| blk_bfv: {
            if (bf.info.is_bool) {
                break :blk_bfv try ZigTag.not_equal.create(t.arena, .{ .lhs = ref_node, .rhs = ZigTag.zero_literal.init() });
            }
            if (bf.info.bit_width < bf.field_qt.bitSizeof(t.comp)) {
                break :blk_bfv try t.createAsNode(try t.transType(&block_scope.base, bf.field_qt, assign.op_tok), ref_node);
            }
            break :blk_bfv ref_node;
        } else ref_node;
        const break_node = try ZigTag.break_val.create(t.arena, .{
            .label = block_scope.label,
            .val = val_node,
        });
        try block_scope.statements.append(t.gpa, break_node);
    }
    t.markLvalueMutated(scope, assign.lhs);
    return block_scope.complete();
}

/// Translates compound assignment using the equivalent Zig operator if possible.
fn transCompoundAssignSimple(t: *Translator, scope: *Scope, lhs_dummy_opt: ?ZigNode, assign: Node.Binary) TransError!?ZigNode {
    const assign_rhs = assign.rhs.get(t.tree);
    if (assign_rhs == .cast) return null;

    const is_signed = t.signedness(assign.qt) == .signed;
    switch (assign_rhs) {
        .div_expr, .mod_expr => if (is_signed) return null,
        else => {},
    }
    const lhs_ptr = assign.qt.isPointer(t.comp);

    const bin, const op: ZigTag, const cast: enum { none, shift, usize } = switch (assign_rhs) {
        .add_expr => |bin| .{
            bin,
            if (t.typeHasWrappingOverflow(bin.qt)) .add_wrap_assign else .add_assign,
            if (lhs_ptr and t.signedness(bin.rhs.qt(t.tree)) == .signed) .usize else .none,
        },
        .sub_expr => |bin| .{
            bin,
            if (t.typeHasWrappingOverflow(bin.qt)) .sub_wrap_assign else .sub_assign,
            if (lhs_ptr and t.signedness(bin.rhs.qt(t.tree)) == .signed) .usize else .none,
        },
        .mul_expr => |bin| .{
            bin,
            if (t.typeHasWrappingOverflow(bin.qt)) .mul_wrap_assign else .mul_assign,
            .none,
        },
        .mod_expr => |bin| .{ bin, .mod_assign, .none },
        .div_expr => |bin| .{ bin, .div_assign, .none },
        .shl_expr => |bin| .{ bin, .shl_assign, .shift },
        .shr_expr => |bin| .{ bin, .shr_assign, .shift },
        .bit_and_expr => |bin| .{ bin, .bit_and_assign, .none },
        .bit_xor_expr => |bin| .{ bin, .bit_xor_assign, .none },
        .bit_or_expr => |bin| .{ bin, .bit_or_assign, .none },
        else => unreachable,
    };

    const lhs_node = blk: {
        const old_dummy = t.compound_assign_dummy;
        defer t.compound_assign_dummy = old_dummy;
        t.compound_assign_dummy = lhs_dummy_opt orelse try t.transExpr(scope, assign.lhs, .used);

        break :blk try t.transExpr(scope, bin.lhs, .used);
    };

    const casted_rhs = switch (cast) {
        .none => try t.toNonBool(try t.transExprCoercing(scope, bin.rhs, .used), bin.qt),
        .shift => try t.transShiftRhs(scope, bin.lhs.qt(t.tree), bin.rhs),
        .usize => blk_u: {
            const raw_rhs = try t.transExpr(scope, bin.rhs, .used);
            if (raw_rhs.isBoolRes()) {
                break :blk_u try ZigTag.int_from_bool.create(t.arena, raw_rhs);
            }
            break :blk_u try t.usizeCastForWrappingPtrArithmetic(raw_rhs);
        },
    };
    return try t.createBinOpNode(op, lhs_node, casted_rhs);
}

fn transIncDecExpr(
    t: *Translator,
    scope: *Scope,
    un: Node.Unary,
    position: enum { pre, post },
    kind: enum { inc, dec },
    used: ResultUsed,
) !ZigNode {
    const bf_opt = if (t.idiomatic) t.getMemberBitfieldInfo(un.operand) else null;

    // `_Bool` bitfields are stored as `u1` in packed structs: C `b++` sets `1`
    // (saturating boolean increment), while C `b--` toggles `^= 1`, and value
    // results must return Zig `bool` (`!= 0`), never `@as(bool, u1)`.
    if (bf_opt) |bf| {
        if (bf.info.is_bool) {
            const one_lit = ZigTag.one_literal.init();
            if (used == .unused) {
                const operand = try t.transExpr(scope, un.operand, .used);
                t.markLvalueMutated(scope, un.operand);
                return switch (kind) {
                    .inc => try t.createBinOpNode(.assign, operand, one_lit),
                    .dec => try t.createBinOpNode(.bit_xor_assign, operand, one_lit),
                };
            }
            var block_scope = try Scope.Block.init(t, scope, true);
            defer block_scope.deinit();
            const ref = try block_scope.reserveMangledName("ref");
            const operand = try t.transExprCoercing(&block_scope.base, un.operand, .used);
            const ref_decl = try ZigTag.var_simple.create(t.arena, .{
                .name = ref,
                .init = try ZigTag.address_of.create(t.arena, operand),
            });
            try block_scope.statements.append(t.gpa, ref_decl);
            const ref_deref = try ZigTag.deref.create(t.arena, try ZigTag.identifier.create(t.arena, ref));
            const effect = switch (kind) {
                .inc => try t.createBinOpNode(.assign, ref_deref, one_lit),
                .dec => try t.createBinOpNode(.bit_xor_assign, ref_deref, one_lit),
            };
            switch (position) {
                .pre => {
                    try block_scope.statements.append(t.gpa, effect);
                    const res_val = switch (kind) {
                        .inc => ZigTag.true_literal.init(),
                        .dec => try ZigTag.not_equal.create(t.arena, .{ .lhs = ref_deref, .rhs = ZigTag.zero_literal.init() }),
                    };
                    try block_scope.statements.append(t.gpa, try ZigTag.break_val.create(t.arena, .{
                        .label = block_scope.label,
                        .val = res_val,
                    }));
                },
                .post => {
                    const tmp = try block_scope.reserveMangledName("tmp");
                    try block_scope.statements.append(t.gpa, try ZigTag.var_simple.create(t.arena, .{
                        .name = tmp,
                        .init = ref_deref,
                    }));
                    try block_scope.statements.append(t.gpa, effect);
                    const res_val = try ZigTag.not_equal.create(t.arena, .{
                        .lhs = try ZigTag.identifier.create(t.arena, tmp),
                        .rhs = ZigTag.zero_literal.init(),
                    });
                    try block_scope.statements.append(t.gpa, try ZigTag.break_val.create(t.arena, .{
                        .label = block_scope.label,
                        .val = res_val,
                    }));
                },
            }
            t.markLvalueMutated(scope, un.operand);
            return try block_scope.complete();
        }
    }

    // Narrow integer bitfields (even signed `i5`) promote to `c_int` in C before
    // adding/subtracting 1 and then truncate modulo 2^W back into the bitfield,
    // which matches Zig's wrapping `+%=` / `-%=` without safety-check panics.
    const is_narrow_bf = bf_opt != null and bf_opt.?.info.bit_width < bf_opt.?.field_qt.bitSizeof(t.comp);
    const is_wrapping = is_narrow_bf or t.typeHasWrappingOverflow(un.qt);
    const op: ZigTag = switch (kind) {
        .inc => if (is_wrapping) .add_wrap_assign else .add_assign,
        .dec => if (is_wrapping) .sub_wrap_assign else .sub_assign,
    };

    const one_literal = ZigTag.one_literal.init();
    if (used == .unused) {
        const operand = try t.transExpr(scope, un.operand, .used);
        t.markLvalueMutated(scope, un.operand);
        return try t.createBinOpNode(op, operand, one_literal);
    }

    var block_scope = try Scope.Block.init(t, scope, true);
    defer block_scope.deinit();

    const ref = try block_scope.reserveMangledName("ref");
    const operand = try t.transExprCoercing(&block_scope.base, un.operand, .used);
    const operand_ref = try ZigTag.address_of.create(t.arena, operand);
    const ref_decl = try ZigTag.var_simple.create(t.arena, .{ .name = ref, .init = operand_ref });
    try block_scope.statements.append(t.gpa, ref_decl);

    const ref_ident = try ZigTag.identifier.create(t.arena, ref);
    const ref_deref = try ZigTag.deref.create(t.arena, ref_ident);
    const effect = try t.createBinOpNode(op, ref_deref, one_literal);

    switch (position) {
        .pre => {
            try block_scope.statements.append(t.gpa, effect);

            const break_val = if (t.idiomatic) blk_bf: {
                if (t.getMemberBitfieldInfo(un.operand)) |bf| {
                    if (bf.info.bit_width < bf.field_qt.bitSizeof(t.comp)) {
                        break :blk_bf try t.createAsNode(try t.transType(&block_scope.base, bf.field_qt, un.op_tok), ref_deref);
                    }
                }
                break :blk_bf ref_deref;
            } else ref_deref;
            const break_node = try ZigTag.break_val.create(t.arena, .{
                .label = block_scope.label,
                .val = break_val,
            });
            try block_scope.statements.append(t.gpa, break_node);
        },
        .post => {
            const tmp = try block_scope.reserveMangledName("tmp");
            const tmp_decl = try ZigTag.var_simple.create(t.arena, .{ .name = tmp, .init = ref_deref });
            try block_scope.statements.append(t.gpa, tmp_decl);

            try block_scope.statements.append(t.gpa, effect);

            const tmp_ident = try ZigTag.identifier.create(t.arena, tmp);
            const break_val = if (t.idiomatic) blk_bf: {
                if (t.getMemberBitfieldInfo(un.operand)) |bf| {
                    if (bf.info.bit_width < bf.field_qt.bitSizeof(t.comp)) {
                        break :blk_bf try t.createAsNode(try t.transType(&block_scope.base, bf.field_qt, un.op_tok), tmp_ident);
                    }
                }
                break :blk_bf tmp_ident;
            } else tmp_ident;
            const break_node = try ZigTag.break_val.create(t.arena, .{
                .label = block_scope.label,
                .val = break_val,
            });
            try block_scope.statements.append(t.gpa, break_node);
        },
    }

    t.markLvalueMutated(scope, un.operand);
    return try block_scope.complete();
}

fn transPtrDiffExpr(t: *Translator, scope: *Scope, bin: Node.Binary) TransError!ZigNode {
    const lhs_uncasted = try t.transExpr(scope, bin.lhs, .used);
    const rhs_uncasted = try t.transExpr(scope, bin.rhs, .used);

    const lhs = try ZigTag.int_from_ptr.create(t.arena, lhs_uncasted);
    const rhs = try ZigTag.int_from_ptr.create(t.arena, rhs_uncasted);

    const sub_res = try t.createBinOpNode(.sub_wrap, lhs, rhs);

    // @divExact(@as(<platform-ptrdiff_t>, @bitCast(@intFromPtr(lhs)) -% @intFromPtr(rhs)), @sizeOf(<lhs target type>))
    const ptrdiff_type = try t.transTypeIntWidthOf(bin.qt, true);

    const bitcast = try ZigTag.as.create(t.arena, .{
        .lhs = ptrdiff_type,
        .rhs = try ZigTag.bit_cast.create(t.arena, sub_res),
    });

    // C standard requires that pointer subtraction operands are of the same type,
    // otherwise it is undefined behavior. So we can assume the left and right
    // sides are the same Type and arbitrarily choose left.
    const lhs_ty = try t.transType(scope, bin.lhs.qt(t.tree), bin.lhs.tok(t.tree));
    const c_pointer = t.getContainer(lhs_ty).?;

    if (c_pointer.castTag(.c_pointer)) |c_pointer_payload| {
        const sizeof = try ZigTag.sizeof.create(t.arena, c_pointer_payload.data.elem_type);
        return ZigTag.div_exact.create(t.arena, .{
            .lhs = bitcast,
            .rhs = sizeof,
        });
    } else {
        // This is an opaque/incomplete type. This subtraction exhibits Undefined Behavior by the C99 spec.
        // However, allowing subtraction on `void *` and function pointers is a commonly used extension.
        // So, just return the value in byte units, mirroring the behavior of this language extension as implemented by GCC and Clang.
        return bitcast;
    }
}

/// Translate an arithmetic expression with a pointer operand and a signed-integer operand.
/// Returns true if `expr` is trivially pure (no calls, mutations, or volatile
/// reads) so swapping `int + ptr` to `ptr + int` cannot change observable
/// evaluation order.
fn isTriviallyPureOffsetExpr(t: *const Translator, expr: Node.Index) bool {
    var cur = expr;
    while (true) {
        switch (cur.get(t.tree)) {
            .paren_expr => |p| cur = p.operand,
            .cast => |c| cur = c.operand,
            .int_literal, .char_literal, .enumeration_ref, .sizeof_expr, .alignof_expr => return true,
            .decl_ref_expr => |dr| return !dr.qt.@"volatile",
            .negate_expr, .plus_expr, .bit_not_expr => |u| cur = u.operand,
            else => return false,
        }
    }
}

/// Converts an integer offset expression `raw_offset` (of C type `int_qt`) into
/// a Zig `usize` offset suitable for pointer `+` / `-`. Signed values sign-extend
/// (or truncate if wider than `isize`) to `isize` then `@bitCast` to `usize` so
/// pointer wraparound preserves C negative offsets; over-wide unsigned values
/// truncate to `usize`.
fn convertPtrArithOffset(t: *Translator, int_qt: QualType, raw_offset: ZigNode) TransError!ZigNode {
    if (raw_offset.isBoolRes() or int_qt.is(t.comp, .bool)) {
        return ZigTag.int_from_bool.create(t.arena, raw_offset);
    }
    const ptr_bits = t.comp.target.ptrBitWidth();
    if (t.signedness(int_qt) == .signed) {
        if (int_qt.bitSizeof(t.comp) > ptr_bits) {
            const isize_node = try ZigTag.as.create(t.arena, .{
                .lhs = try ZigTag.type.create(t.arena, "isize"),
                .rhs = try ZigTag.truncate.create(t.arena, raw_offset),
            });
            return ZigTag.as.create(t.arena, .{
                .lhs = try ZigTag.type.create(t.arena, "usize"),
                .rhs = try ZigTag.bit_cast.create(t.arena, isize_node),
            });
        }
        return t.usizeCastForWrappingPtrArithmetic(raw_offset);
    }
    if (int_qt.bitSizeof(t.comp) > ptr_bits) {
        return ZigTag.as.create(t.arena, .{
            .lhs = try ZigTag.type.create(t.arena, "usize"),
            .rhs = try ZigTag.truncate.create(t.arena, raw_offset),
        });
    }
    return raw_offset;
}

/// Translates C pointer-plus-integer (`ptr + idx` or commutative `idx + ptr`)
/// and pointer-minus-integer (`ptr - idx`).
///
/// Zig requires the pointer on the LHS and a `usize` offset on the RHS. When C
/// puts the integer on the LHS (`idx + ptr`), swaps operands into `ptr + offset`;
/// if the integer LHS may have side effects (such as a function call
/// `FT_Stream_Pos(stream) + p`), evaluates it into a temporary binding inside a
/// labeled block first to preserve LHS-before-RHS evaluation order.
fn transPointerArithmeticOp(t: *Translator, scope: *Scope, bin: Node.Binary, op_id: ZigTag) TransError!ZigNode {
    std.debug.assert(op_id == .add or op_id == .sub);

    const lhs_qt = bin.lhs.qt(t.tree);
    const swap_operands = op_id == .add and !lhs_qt.isPointer(t.comp);

    if (swap_operands and !t.isTriviallyPureOffsetExpr(bin.lhs)) {
        var block_scope = try Scope.Block.init(t, scope, true);
        defer block_scope.deinit();

        const off_name = try block_scope.reserveMangledName("offset");
        const off_init = try t.transExpr(&block_scope.base, bin.lhs, .used);
        const off_decl = try ZigTag.var_simple.create(t.arena, .{
            .name = off_name,
            .init = off_init,
        });
        try block_scope.statements.append(t.gpa, off_decl);

        const ptr_node = try t.transExpr(&block_scope.base, bin.rhs, .used);
        const off_ident = try ZigTag.identifier.create(t.arena, off_name);
        const off_node = if (off_init.isBoolRes() or lhs_qt.is(t.comp, .bool))
            try ZigTag.int_from_bool.create(t.arena, off_ident)
        else
            try t.convertPtrArithOffset(lhs_qt, off_ident);
        const add_node = try t.createBinOpNode(.add, ptr_node, off_node);
        try block_scope.statements.append(t.gpa, try ZigTag.break_val.create(t.arena, .{
            .label = block_scope.label,
            .val = add_node,
        }));
        return block_scope.complete();
    }

    const ptr_expr = if (swap_operands) bin.rhs else bin.lhs;
    const int_expr = if (swap_operands) bin.lhs else bin.rhs;

    const lhs_node = try t.transExpr(scope, ptr_expr, .used);
    const rhs_node = try t.transExpr(scope, int_expr, .used);
    const offset_node = try t.convertPtrArithOffset(int_expr.qt(t.tree), rhs_node);

    return t.createBinOpNode(op_id, lhs_node, offset_node);
}

fn transMemberAccess(
    t: *Translator,
    scope: *Scope,
    kind: enum { normal, ptr },
    member_access: Node.MemberAccess,
    opt_base: ?ZigNode,
    flex_array_mode: enum { accessor, backing },
) TransError!ZigNode {
    const base_info = switch (kind) {
        .normal => member_access.base.qt(t.tree),
        .ptr => member_access.base.qt(t.tree).childType(t.comp),
    };
    if (t.typeWasDemotedToOpaque(base_info)) {
        return t.fail(error.UnsupportedTranslation, member_access.access_tok, "member access of demoted record", .{});
    }

    const record = base_info.getRecord(t.comp).?;
    const field = record.fields[member_access.member_index];
    const field_name = if (field.name_tok == 0) t.anonymous_record_field_names.get(.{
        .parent = base_info.base(t.comp).qt,
        .field = field.qt,
    }).? else field.name.lookup(t.comp);
    const base_node = opt_base orelse try t.transExpr(scope, member_access.base, .used);
    const lhs = switch (kind) {
        .normal => base_node,
        .ptr => if (t.idiomatic and opt_base == null) switch (t.getExprPtrKind(member_access.base)) {
            .single_ptr => base_node,
            .opt_single_ptr => try ZigTag.unwrap.create(t.arena, base_node),
            else => try ZigTag.deref.create(t.arena, base_node),
        } else try ZigTag.deref.create(t.arena, base_node),
    };
    const field_owner = if (t.idiomatic) blk_bf: {
        if (t.tu_info) |*tu| {
            if (tu.getBitfieldLayout(t.comp, base_info)) |bf_layout| {
                if (bf_layout.field_info[member_access.member_index].group_idx) |gidx| {
                    const group_name = try std.fmt.allocPrint(t.arena, "_bf{d}", .{gidx});
                    break :blk_bf try ZigTag.field_access.create(t.arena, .{
                        .lhs = lhs,
                        .field_name = group_name,
                    });
                }
            }
        }
        break :blk_bf lhs;
    } else lhs;
    const field_access = try ZigTag.field_access.create(t.arena, .{
        .lhs = field_owner,
        .field_name = field_name,
    });

    // Flexible array members are translated as member functions.
    if (member_access.member_index == record.fields.len - 1 or base_info.base(t.comp).type == .@"union") {
        if (field.qt.get(t.comp, .array)) |array_ty| {
            if (t.isFlexibleArrayLen(array_ty.len)) {
                switch (flex_array_mode) {
                    .accessor => return ZigTag.call.create(t.arena, .{ .lhs = field_access, .args = &.{} }),
                    .backing => {
                        const backing_name = try std.fmt.allocPrint(t.arena, "_{s}", .{field_name});
                        return ZigTag.field_access.create(t.arena, .{ .lhs = lhs, .field_name = backing_name });
                    },
                }
            }
        }
    }

    return field_access;
}

fn transArrayAccess(t: *Translator, scope: *Scope, array_access: Node.ArrayAccess, opt_base: ?ZigNode) TransError!ZigNode {
    // Unwrap the base statement if it's an array decayed to a bare pointer type
    // (through parens / implicit no-op casts) so that we index the array itself.
    // Explicit casts such as `((const int *)arr)[i]` intentionally stay pointer
    // expressions so the explicit C cast is preserved.
    const base = base: {
        var cur = array_access.base;
        while (true) {
            switch (cur.get(t.tree)) {
                .paren_expr => |p| cur = p.operand,
                .cast => |c| if (c.kind == .no_op and c.implicit) {
                    cur = c.operand;
                } else break,
                else => break,
            }
        }
        const cur_node = cur.get(t.tree);
        if (cur_node == .cast and cur_node.cast.kind == .array_to_pointer) {
            break :base cur_node.cast.operand;
        }
        break :base array_access.base;
    };

    const base_ptr_kind: Analysis.PtrKind = if (t.idiomatic and opt_base == null)
        t.getExprPtrKind(base)
    else
        .c_ptr;
    const raw_base_node = opt_base orelse try t.transExpr(scope, base, .used);
    var base_node = if (t.idiomatic and (base_ptr_kind == .opt_many_ptr or base_ptr_kind == .opt_slice_ptr or base_ptr_kind == .opt_single_ptr))
        try ZigTag.unwrap.create(t.arena, raw_base_node)
    else
        raw_base_node;

    // In C, indexing a pointer-to-array `(&array)[1]`, `(c ? &a : &b)[1]`,
    // `(0, &a)[1]`, or a single-item pointer `(&x)[i]` steps by whole pointees
    // (`sizeof(array)` / `sizeof(x)`). In Zig, indexing a single-item
    // pointer-to-array `(*[N]T)[1]` silently auto-derefs into `[N]T` and
    // indexes element `1` instead of stepping by `N` elements, and indexing
    // `*T` fails to compile. Cast single-item pointer bases to a many-item
    // pointer (`[*][N]T` / `[*]T`, or `[*c][N]T` when nullable) before `[idx]`.
    const base_qt = base.qt(t.tree);
    const cast_single_ptr_to_many = opt_base == null and base_qt.isPointer(t.comp) and
        (t.mayYieldSingleItemPtr(base) or base_ptr_kind == .single_ptr or base_ptr_kind == .opt_single_ptr);
    if (cast_single_ptr_to_many) {
        const child_qt = base_qt.childType(t.comp);
        const elem_type = try t.transType(scope, child_qt, base.tok(t.tree));
        const ptr_info: @FieldType(ast.Payload.Pointer, "data") = .{
            .elem_type = elem_type,
            .is_const = isArrayOrElemConst(t.comp, child_qt),
            .is_volatile = isArrayOrElemVolatile(t.comp, child_qt),
            .is_allowzero = false,
        };
        const target_ptr_ty = if (base_ptr_kind != .opt_single_ptr and Analysis.canExprYieldNull(t.tree, t.comp, base))
            try ZigTag.c_pointer.create(t.arena, ptr_info)
        else
            try ZigTag.many_pointer.create(t.arena, ptr_info);
        base_node = try t.createAsNode(target_ptr_ty, try ZigTag.ptr_cast.create(t.arena, base_node));
    }

    const is_clean_indexable = t.idiomatic and !cast_single_ptr_to_many and (base_ptr_kind == .slice_ptr or
        base_ptr_kind == .opt_slice_ptr or
        base_ptr_kind == .many_ptr or
        base_ptr_kind == .opt_many_ptr or
        base_qt.is(t.comp, .array) or
        t.isStringLiteralExpr(base));

    const index = index: {
        const index_qt = array_access.index.qt(t.tree);
        if (is_clean_indexable) {
            break :index try t.transUsizeIndexOrLen(scope, array_access.index, false);
        }

        const index = try t.transExpr(scope, array_access.index, .used);
        if (index.isBoolRes()) {
            break :index try ZigTag.int_from_bool.create(t.arena, index);
        }
        const maybe_bigger_than_usize = type: switch (index_qt.base(t.comp).type) {
            .bool => {
                break :index try ZigTag.int_from_bool.create(t.arena, index);
            },
            .int => |int| switch (int) {
                .long_long, .ulong_long, .int128, .uint128 => true,
                else => false,
            },
            .bit_int => |bit_int| bit_int.bits > t.comp.target.ptrBitWidth(),
            .@"enum" => |e| if (e.tag) |tag| continue :type tag.base(t.comp).type else false,
            else => unreachable,
        };

        const is_nonnegative_int_literal = if (t.tree.value_map.get(array_access.index)) |val|
            val.compare(.gte, .zero, t.comp)
        else
            false;
        const is_signed = t.signedness(index_qt) == .signed;

        if (is_signed and !is_nonnegative_int_literal) {
            // First cast to `isize` to get proper sign extension and
            // then @bitCast to `usize` to satisfy the compiler.
            const index_isize = try ZigTag.as.create(t.arena, .{
                .lhs = try ZigTag.type.create(t.arena, "isize"),
                .rhs = try ZigTag.int_cast.create(t.arena, index),
            });
            break :index try ZigTag.bit_cast.create(t.arena, index_isize);
        }

        if (maybe_bigger_than_usize) {
            break :index try ZigTag.int_cast.create(t.arena, index);
        }
        break :index index;
    };

    return ZigTag.array_access.create(t.arena, .{
        .lhs = base_node,
        .rhs = index,
    });
}

fn transOffsetof(t: *Translator, scope: *Scope, arg: Node.Index) TransError!ZigNode {
    // Translate __builtin_offsetof(T, designator) as
    // @intFromPtr(&(@as(*allowzero T, @ptrFromInt(0)).designator))
    const member = try t.transMemberDesignator(scope, arg);
    const address = try ZigTag.address_of.create(t.arena, member);
    return ZigTag.int_from_ptr.create(t.arena, address);
}

fn transMemberDesignator(t: *Translator, scope: *Scope, arg: Node.Index) TransError!ZigNode {
    switch (arg.get(t.tree)) {
        .default_init_expr => |default| {
            const elem_node = try t.transType(scope, default.qt, default.last_tok);
            const ptr_ty = try ZigTag.single_pointer.create(t.arena, .{
                .elem_type = elem_node,
                .is_allowzero = true,
                .is_const = false,
                .is_volatile = false,
            });
            const zero = try ZigTag.ptr_from_int.create(t.arena, ZigTag.zero_literal.init());
            return ZigTag.as.create(t.arena, .{ .lhs = ptr_ty, .rhs = zero });
        },
        .array_access_expr => |access| {
            const base = try t.transMemberDesignator(scope, access.base);
            return t.transArrayAccess(scope, access, base);
        },
        .member_access_expr => |access| {
            const base = try t.transMemberDesignator(scope, access.base);
            // In offsetof context, flexible array members must be accessed via
            // the backing field (`_name`) rather than the accessor function,
            // because you can't take the address of a function call result.
            return t.transMemberAccess(scope, .normal, access, base, .backing);
        },
        .cast => |cast| {
            assert(cast.kind == .array_to_pointer);
            return t.transMemberDesignator(scope, cast.operand);
        },
        else => unreachable,
    }
}

/// Translates `__builtin_va_arg(ap, T)` into Zig's `@cVaArg(@as(*std.lang.VaList,
/// @ptrCast(@alignCast(ap_ptr))), T)`.
///
/// On targets where C `va_list` is a 1-element struct array (`[1]struct __va_list_tag`,
/// e.g. x86_64 SysV, powerpc, s390x, hexagon musl), Aro's `lvalConversion` produces
/// a pointer-to-record `struct __va_list_tag *` for both local arrays
/// (`.array_to_pointer`) and decayed parameters (`.lval_to_rval`), so `ap_arg`
/// is already a pointer to the `VaList` struct and must NOT have `&` taken again.
/// On targets where C `va_list` is a non-array value (struct on aarch64 Linux /
/// arm / xtensa, or `char *`/`void *` on Windows / x86 / riscv / wasm), unwraps
/// `.lval_to_rval`, marks the lvalue mutated, and takes `&ap` before casting to
/// `*std.lang.VaList`.
fn transVaArg(t: *Translator, scope: *Scope, call: Node.BuiltinCall) TransError!ZigNode {
    assert(call.args.len == 1);
    const ap_arg = call.args[0];
    const ap_qt = ap_arg.qt(t.tree);
    const is_decayed_va_list_struct_ptr = ap_qt.isPointer(t.comp) and ap_qt.childType(t.comp).getRecord(t.comp) != null;

    const ap_ptr: ZigNode = if (is_decayed_va_list_struct_ptr) blk_arr: {
        var raw = try t.transExpr(scope, ap_arg, .used);
        if (t.idiomatic) {
            switch (t.getExprPtrKind(ap_arg)) {
                .opt_single_ptr, .opt_many_ptr => raw = try ZigTag.unwrap.create(t.arena, raw),
                else => {},
            }
        }
        break :blk_arr raw;
    } else blk_val: {
        const ap_lval = switch (ap_arg.get(t.tree)) {
            .cast => |c| if (c.kind == .lval_to_rval) c.operand else ap_arg,
            else => ap_arg,
        };
        t.markLvalueMutated(scope, ap_lval);
        const lval_node = try t.transExpr(scope, ap_lval, .used);
        break :blk_val try ZigTag.address_of.create(t.arena, lval_node);
    };

    const use_inline_import = !t.idiomatic or t.isStdNameShadowed(scope);
    const va_list_ty = try ZigTag.std_lang_va_list.create(t.arena, use_inline_import);
    const va_list_ptr_ty = try ZigTag.single_pointer.create(t.arena, .{
        .elem_type = va_list_ty,
        .is_const = false,
        .is_volatile = false,
        .is_allowzero = false,
    });
    const align_cast = try ZigTag.align_cast.create(t.arena, ap_ptr);
    const ptr_cast = try ZigTag.ptr_cast.create(t.arena, align_cast);
    const typed_ap = try t.createAsNode(va_list_ptr_ty, ptr_cast);

    const dest_type = try t.transType(scope, call.qt, call.builtin_tok);
    return ZigTag.c_va_arg.create(t.arena, .{
        .lhs = typed_ap,
        .rhs = dest_type,
    });
}

fn transBuiltinCall(
    t: *Translator,
    scope: *Scope,
    call: Node.BuiltinCall,
    used: ResultUsed,
) TransError!ZigNode {
    const builtin_name = t.tree.tokSlice(call.builtin_tok);
    if (std.mem.eql(u8, builtin_name, "__builtin_offsetof")) {
        const res = try t.transOffsetof(scope, call.args[0]);
        return t.maybeSuppressResult(used, res);
    }
    if (std.mem.eql(u8, builtin_name, "__builtin_va_arg")) {
        const res = try t.transVaArg(scope, call);
        return t.maybeSuppressResult(used, res);
    }

    const builtin = builtins.map.get(builtin_name) orelse
        return t.fail(error.UnsupportedTranslation, call.builtin_tok, "TODO implement function '{s}' in std.zig.c_builtins", .{builtin_name});

    if (builtin.tag) |tag| switch (tag) {
        .byte_swap, .ceil, .cos, .sin, .exp, .exp2, .exp10, .abs, .log, .log2, .log10, .round, .sqrt, .trunc, .floor => {
            assert(call.args.len == 1);
            const arg = try t.transExprCoercing(scope, call.args[0], .used);
            const arg_ty = try t.transType(scope, call.args[0].qt(t.tree), call.args[0].tok(t.tree));
            const coerced = try ZigTag.as.create(t.arena, .{ .lhs = arg_ty, .rhs = arg });

            const ptr = try t.arena.create(ast.Payload.UnOp);
            ptr.* = .{ .base = .{ .tag = tag }, .data = coerced };
            return t.maybeSuppressResult(used, ZigNode.initPayload(&ptr.base));
        },
        .clz, .ctz => if (call.args.len == 1) { // elementwise ctz/clz with second argument requires special handling
            const arg = try t.transExprCoercing(scope, call.args[0], .used);
            const arg_ty = try t.transType(scope, call.args[0].qt(t.tree), call.args[0].tok(t.tree));
            const coerced = try ZigTag.as.create(t.arena, .{ .lhs = arg_ty, .rhs = arg });

            const ptr = try t.arena.create(ast.Payload.UnOp);
            ptr.* = .{ .base = .{ .tag = tag }, .data = coerced };
            return t.maybeSuppressResult(used, ZigNode.initPayload(&ptr.base));
        },
        .@"unreachable" => return ZigTag.@"unreachable".init(),
        else => unreachable,
    };

    const arg_nodes = try t.arena.alloc(ZigNode, call.args.len);
    for (call.args, arg_nodes) |c_arg, *zig_arg| {
        zig_arg.* = try t.transExpr(scope, c_arg, .used);
    }

    const builtin_identifier = try ZigTag.identifier.create(t.arena, "__builtin");
    const field_access = try ZigTag.field_access.create(t.arena, .{
        .lhs = builtin_identifier,
        .field_name = builtin.name,
    });

    const res = try ZigTag.call.create(t.arena, .{
        .lhs = field_access,
        .args = arg_nodes,
    });
    if (call.qt.is(t.comp, .void)) return res;
    return t.maybeSuppressResult(used, res);
}

fn transCall(
    t: *Translator,
    scope: *Scope,
    call: Node.Call,
    used: ResultUsed,
) TransError!ZigNode {
    if (t.idiomatic) {
        if (try t.maybeTransStdlibCall(scope, call, used)) |lifted| {
            return lifted;
        }
    }
    const raw_fn_expr = try t.transExpr(scope, call.callee, .used);
    const fn_expr = blk: {
        loop: switch (call.callee.get(t.tree)) {
            .paren_expr => |paren_expr| {
                continue :loop paren_expr.operand.get(t.tree);
            },
            .decl_ref_expr => |decl_ref| {
                if (decl_ref.qt.is(t.comp, .func)) break :blk raw_fn_expr;
            },
            .cast => |cast| {
                if (cast.kind == .function_to_pointer) {
                    continue :loop cast.operand.get(t.tree);
                }
            },
            .deref_expr, .addr_of_expr => |un| {
                continue :loop un.operand.get(t.tree);
            },
            .generic_expr => |generic| {
                continue :loop generic.chosen.get(t.tree);
            },
            .generic_association_expr => |generic| {
                continue :loop generic.expr.get(t.tree);
            },
            .generic_default_expr => |generic| {
                continue :loop generic.expr.get(t.tree);
            },
            else => {},
        }
        break :blk try ZigTag.unwrap.create(t.arena, raw_fn_expr);
    };

    const callee_qt = call.callee.qt(t.tree);
    const maybe_ptr_ty = callee_qt.get(t.comp, .pointer);
    const func_qt = if (maybe_ptr_ty) |ptr| ptr.child else callee_qt;
    const func_ty = func_qt.get(t.comp, .func).?;

    // Check if this is a direct call to a TU function with slice-refined params.
    // Fetch canonical parameter types from `direct_fn` (not `call.callee`'s
    // prototype, which may be an unprototyped K&R declaration with 0 params).
    const direct_callee_info: ?struct {
        param_kinds: []const Analysis.PtrKind,
        canon_func_ty: aro.Type.Func,
    } = if (t.idiomatic) blk_pk: {
        const tu = if (t.tu_info) |*info| info else break :blk_pk null;
        const direct_fn = t.resolveDirectCallFn(scope, call.callee) orelse break :blk_pk null;
        const fn_info = tu.getFnInfo(direct_fn) orelse break :blk_pk null;
        if (fn_info.keep_c_abi) break :blk_pk null;
        const canon_ty = direct_fn.get(t.tree).function.qt.get(t.comp, .func) orelse break :blk_pk null;
        break :blk_pk .{
            .param_kinds = fn_info.param_kinds,
            .canon_func_ty = canon_ty,
        };
    } else null;
    const callee_param_kinds: []const Analysis.PtrKind = if (direct_callee_info) |info| info.param_kinds else &.{};

    var arg_list: std.ArrayList(ZigNode) = .empty;
    defer arg_list.deinit(t.gpa);
    try arg_list.ensureTotalCapacity(t.gpa, call.args.len);

    var i: usize = 0;
    while (i < call.args.len) {
        if (direct_callee_info) |dci| {
            if (i < callee_param_kinds.len and callee_param_kinds[i].isSlice() and
                i + 1 < call.args.len and i < dci.canon_func_ty.params.len)
            {
                const is_opt_slice = callee_param_kinds[i] == .opt_slice_ptr;
                const slice_arg = try t.transSliceCallArg(scope, call.args[i], call.args[i + 1], dci.canon_func_ty.params[i].qt, is_opt_slice);
                arg_list.appendAssumeCapacity(slice_arg);
                i += 2;
                continue;
            }
        }

        const c_arg = call.args[i];
        var zig_arg: ZigNode = undefined;
        if (i < func_ty.params.len) {
            zig_arg = try t.transExprCoercing(scope, c_arg, .used);

            if (zig_arg.isBoolRes() and !func_ty.params[i].qt.is(t.comp, .bool)) {
                // In C the result type of a boolean expression is int. If this result is passed as
                // an argument to a function whose parameter is also int, there is no cast. Therefore
                // in Zig we'll need to cast it from bool to u1 (which will safely coerce to c_int).
                zig_arg = try ZigTag.int_from_bool.create(t.arena, zig_arg);
            }
        } else {
            zig_arg = try t.transExpr(scope, c_arg, .used);

            if (zig_arg.isBoolRes()) {
                // Same as above but now we don't have a result type.
                const u1_node = try ZigTag.int_from_bool.create(t.arena, zig_arg);
                const c_int_node = try ZigTag.type.create(t.arena, "c_int");
                zig_arg = try ZigTag.as.create(t.arena, .{ .lhs = c_int_node, .rhs = u1_node });
            }
        }
        arg_list.appendAssumeCapacity(zig_arg);
        i += 1;
    }

    const arg_nodes = try t.arena.dupe(ZigNode, arg_list.items);
    const res = try ZigTag.call.create(t.arena, .{
        .lhs = fn_expr,
        .args = arg_nodes,
    });
    if (call.qt.is(t.comp, .void)) return res;
    return t.maybeSuppressResult(used, res);
}

fn resolveDirectCallFn(t: *const Translator, scope: *Scope, callee: Node.Index) ?Node.Index {
    var cur = callee;
    while (true) {
        switch (cur.get(t.tree)) {
            .paren_expr => |p| cur = p.operand,
            .cast => |c| if (c.kind == .function_to_pointer or (c.kind == .no_op and c.implicit)) {
                cur = c.operand;
            } else return null,
            .deref_expr, .addr_of_expr => |u| cur = u.operand,
            .generic_expr => |g| cur = g.chosen,
            .generic_association_expr => |g| cur = g.expr,
            .generic_default_expr => |g| cur = g.expr,
            .decl_ref_expr => |dr| if (dr.decl.get(t.tree) == .function) {
                // Block-scope `extern` prototypes are wrapped in a local struct
                // (`extern_local_<name>`) with C ABI, never a native-Zig TU call.
                const fn_name = t.tree.tokSlice(dr.name_tok);
                if (scope.getAlias(fn_name) != null) return null;
                return Analysis.canonicalFnDecl(t.tree, dr.decl);
            } else return null,
            else => return null,
        }
    }
}

/// Peels parens and implicit lval/no-op casts to extract a direct `.decl_ref_expr`.
fn unwrapDirectDeclRef(t: *const Translator, expr: Node.Index) ?Node.DeclRef {
    var cur = expr;
    while (true) {
        switch (cur.get(t.tree)) {
            .paren_expr => |p| cur = p.operand,
            .cast => |c| if (c.kind == .lval_to_rval or (c.kind == .no_op and c.implicit)) {
                cur = c.operand;
            } else return null,
            .decl_ref_expr => |dr| return dr,
            else => return null,
        }
    }
}

/// Rewrites a `(arg_p, arg_len)` argument pair at a call site targeting a
/// slice-refined parameter (`[]T` / `[]const T` or `?[]T` / `?[]const T`) into
/// `null` (for `(NULL, 0)`), a directly forwarded slice (`buf`), a conditional
/// null-preserving slice (`if (p != null) p[0..len] else null` /
/// `if (p) |s| s[0..len] else null` for nullable sources targeting `?[]T`),
/// or `base[0..len]`.
fn transSliceCallArg(
    t: *Translator,
    scope: *Scope,
    arg_p: Node.Index,
    arg_len: Node.Index,
    callee_param_qt: QualType,
    is_opt_slice: bool,
) TransError!ZigNode {
    // 0. Literal `NULL` targeting `?[]T` -> `null`.
    if (is_opt_slice and Analysis.isNullPointerExpr(t.tree, t.comp, arg_p)) {
        return ZigTag.null_literal.init();
    }

    // 1. Direct slice-pair forwarding: `sum_bytes(buf, n)` -> `sum_bytes(buf)`.
    if (t.tu_info) |*tu| {
        if (t.unwrapDirectDeclRef(arg_p)) |p_dr| {
            const p_kind = tu.getParamKindByNode(p_dr.decl);
            if (p_kind == .slice_ptr or (is_opt_slice and p_kind == .opt_slice_ptr)) {
                if (t.unwrapDirectDeclRef(arg_len)) |len_dr| {
                    if (tu.getSlicePtrParamForLen(len_dr.decl) == p_dr.decl) {
                        return try t.transDeclRefExpr(scope, p_dr);
                    }
                }
            }
        }
    }

    // 2. Translate slice base (unwrapping fixed-size array decay `arr` -> `arr[0..len]`).
    var p_cur = arg_p;
    while (true) {
        switch (p_cur.get(t.tree)) {
            .paren_expr => |p| p_cur = p.operand,
            .cast => |c| if (c.kind == .no_op and c.implicit) {
                p_cur = c.operand;
            } else break,
            else => break,
        }
    }
    const is_fixed_array = p_cur.get(t.tree) == .cast and p_cur.get(t.tree).cast.kind == .array_to_pointer and
        !t.isStringLiteralExpr(p_cur.get(t.tree).cast.operand) and
        t.effectiveArrayLen(p_cur.get(t.tree).cast.operand) != null;
    const base_node = if (is_fixed_array) blk: {
        const arr_expr = p_cur.get(t.tree).cast.operand;
        const arr_node = try t.transExpr(scope, arr_expr, .used);
        // Only mark the local array as mutated when passing a mutable slice (`[]T`);
        // for `[]const T`, keep `_ = &arr;` if `arr` remained `var` so Zig does not
        // diagnose "local variable is never mutated".
        if (!isArrayOrElemConst(t.comp, callee_param_qt.childType(t.comp))) {
            t.markLvalueMutated(scope, arr_expr);
        }
        break :blk arr_node;
    } else try t.transExpr(scope, arg_p, .used);

    // 3. Translate slice length as clean `usize`.
    const len_node = try t.transUsizeIndexOrLen(scope, arg_len, false);

    // 4. When targeting `?[]T` from a potentially-null source (`[*c]T`, `?[*]T`,
    //    or `?[]T`), preserve `null` instead of slicing a null pointer into an
    //    empty non-null slice `p[0..0]`. If either `arg_p` or `arg_len` is not
    //    pure-simple, hoist both upfront into a labeled block so each is
    //    evaluated exactly once in C order even when `arg_p == null`.
    if (is_opt_slice and !is_fixed_array and !t.isStringLiteralExpr(p_cur)) {
        const arg_pk = t.getExprPtrKind(arg_p);
        if (arg_pk == .opt_many_ptr or arg_pk == .opt_slice_ptr or arg_pk == .c_ptr) {
            const hoist_args = !t.isPureSimplePtrExpr(arg_p) or !t.isPureSimpleLenExpr(arg_len);
            if (hoist_args) {
                var blk_scope = try Scope.Block.init(t, scope, true);
                defer blk_scope.deinit();

                const p_name = try blk_scope.reserveMangledName("ptr");
                try blk_scope.statements.append(t.gpa, try ZigTag.var_simple.create(t.arena, .{
                    .name = p_name,
                    .init = base_node,
                }));
                const p_ident = try ZigTag.identifier.create(t.arena, p_name);

                const n_name = try blk_scope.reserveMangledName("len");
                try blk_scope.statements.append(t.gpa, try t.createTypedConstDecl(n_name, "usize", len_node));
                const n_ident = try ZigTag.identifier.create(t.arena, n_name);

                const cond_expr: ZigNode = if (arg_pk == .c_ptr) blk_c: {
                    const non_null = try t.createBinOpNode(.not_equal, p_ident, ZigTag.null_literal.init());
                    const sliced = try ZigTag.slice_expr.create(t.arena, .{
                        .lhs = p_ident,
                        .start = null,
                        .end = n_ident,
                    });
                    break :blk_c try ZigTag.@"if".create(t.arena, .{
                        .cond = non_null,
                        .then = sliced,
                        .@"else" = ZigTag.null_literal.init(),
                    });
                } else blk_o: {
                    const cap_name = try blk_scope.makeLabelName("s");
                    const cap_ident = try ZigTag.identifier.create(t.arena, cap_name);
                    const sliced = try ZigTag.slice_expr.create(t.arena, .{
                        .lhs = cap_ident,
                        .start = null,
                        .end = n_ident,
                    });
                    break :blk_o try ZigTag.if_capture.create(t.arena, .{
                        .cond = p_ident,
                        .capture = cap_name,
                        .then = sliced,
                        .@"else" = ZigTag.null_literal.init(),
                    });
                };

                try blk_scope.statements.append(t.gpa, try ZigTag.break_val.create(t.arena, .{
                    .label = blk_scope.label,
                    .val = cond_expr,
                }));
                return try blk_scope.complete();
            }

            if (arg_pk == .opt_many_ptr or arg_pk == .opt_slice_ptr) {
                var cap_scope = try Scope.Block.init(t, scope, false);
                defer cap_scope.deinit();
                const cap_name = try cap_scope.makeLabelName("s");
                const cap_ident = try ZigTag.identifier.create(t.arena, cap_name);
                const sliced = try ZigTag.slice_expr.create(t.arena, .{
                    .lhs = cap_ident,
                    .start = null,
                    .end = len_node,
                });
                return try ZigTag.if_capture.create(t.arena, .{
                    .cond = base_node,
                    .capture = cap_name,
                    .then = sliced,
                    .@"else" = ZigTag.null_literal.init(),
                });
            }
            const non_null = try t.createBinOpNode(.not_equal, base_node, ZigTag.null_literal.init());
            const sliced = try ZigTag.slice_expr.create(t.arena, .{
                .lhs = base_node,
                .start = null,
                .end = len_node,
            });
            return try ZigTag.@"if".create(t.arena, .{
                .cond = non_null,
                .then = sliced,
                .@"else" = ZigTag.null_literal.init(),
            });
        }
    }

    return try ZigTag.slice_expr.create(t.arena, .{
        .lhs = base_node,
        .start = null,
        .end = len_node,
    });
}

const SuppressCast = enum { with_as, no_as };

/// If `tok` was expanded from a simple single-token translatable object macro,
/// returns that macro's identifier name; otherwise returns `null`.
/// Shared by `checkLiteralMacro` and `isStrippableIntLiteral` so literal `@as`
/// elision always knows when a literal will be substituted with a typed macro
/// constant.
fn resolveLiteralMacroName(t: *const Translator, tok: TokenIndex) ?[]const u8 {
    if (!t.keep_macro_literals) return null;
    const expansion_locs = t.pp.expansionSlice(tok);
    if (expansion_locs.len == 0) return null;

    const last_expand = expansion_locs[0];
    const source = t.comp.getSource(last_expand.id);
    var tokenizer: aro.Tokenizer = .{
        .buf = source.buf,
        .langopts = t.comp.langopts,
        .source = last_expand.id,
        .index = last_expand.byte_offset,
        .splice_locs = &.{},
    };
    const name_tok = tokenizer.next();
    if (!name_tok.id.isMacroIdentifier()) return null;

    const name = t.pp.tokSlice(name_tok);
    if (t.global_scope.containsNow(name)) return null;
    const macro = t.pp.defines.get(name) orelse return null;
    if (macro.is_func) return null;
    if (macro.isBuiltin()) return null;
    if (t.shouldSkipBuiltinMacro(name, macro)) return null;

    var tok_count: u8 = 0;
    for (macro.tokens) |macro_tok| {
        switch (macro_tok.id) {
            .invalid => continue,
            .whitespace => continue,
            .comment => continue,
            .macro_ws => continue,
            else => {
                if (tok_count != 0) return null;
                tok_count += 1;
            },
        }
    }

    if (t.checkTranslatableMacro(macro.tokens, macro.params) != null) return null;
    return name;
}

/// Attempt to translate literal as the name of the simple macro
/// it was expanded from.
fn checkLiteralMacro(t: *Translator, tok: TokenIndex, used: ResultUsed) !?ZigNode {
    const name = t.resolveLiteralMacroName(tok) orelse return null;
    const ident = try ZigTag.identifier.create(t.arena, name);
    return try t.maybeSuppressResult(used, ident);
}

fn transIntLiteral(
    t: *Translator,
    scope: *Scope,
    literal_index: Node.Index,
    used: ResultUsed,
    suppress_as: SuppressCast,
) TransError!ZigNode {
    if (try t.checkLiteralMacro(literal_index.tok(t.tree), used)) |node| return node;
    const val = t.tree.value_map.get(literal_index).?;
    const int_lit_node = if (t.idiomatic)
        try t.createIntNodePreserveRadix(literal_index.tok(t.tree), val)
    else
        try t.createIntNode(val);
    if (suppress_as == .no_as) {
        return t.maybeSuppressResult(used, int_lit_node);
    }

    // Integer literals in C have types, and this can matter for several reasons.
    // For example, this is valid C:
    //     unsigned char y = 256;
    // How this gets evaluated is the 256 is an integer, which gets truncated to signed char, then bit-casted
    // to unsigned char, resulting in 0. In order for this to work, we have to emit this zig code:
    //     var y = @as(u8, @bitCast(@as(i8, @truncate(@as(c_int, 256)))));

    // @as(T, x)
    const ty_node = try t.transType(scope, literal_index.qt(t.tree), literal_index.tok(t.tree));
    const as = try t.createAsNode(ty_node, int_lit_node);
    return t.maybeSuppressResult(used, as);
}

fn transCharLiteral(
    t: *Translator,
    scope: *Scope,
    literal_index: Node.Index,
    used: ResultUsed,
    suppress_as: SuppressCast,
) TransError!ZigNode {
    if (try t.checkLiteralMacro(literal_index.tok(t.tree), used)) |node| return node;
    const val = t.tree.value_map.get(literal_index).?;
    const char_literal = literal_index.get(t.tree).char_literal;
    const narrow = char_literal.kind == .ascii or char_literal.kind == .utf8;

    // C has a somewhat obscure feature called multi-character character constant
    // e.g. 'abcd'. On targets where `char` is signed, a single high-bit literal
    // like `'\xF0'` evaluates to a negative `int` (e.g. `-16`, per C99 6.4.4.4p10),
    // for which `val.toInt(u32, ...)` returns `null`; render negative values via
    // `createIntNode` instead of unwrapping `null`.
    const int_lit_node = if (val.toInt(u32, t.comp)) |int_value|
        if (char_literal.kind == .ascii and int_value > 255)
            try t.createNumberNode(int_value)
        else
            try t.createCharLiteralNode(narrow, int_value)
    else
        try t.createIntNode(val);

    if (suppress_as == .no_as) {
        return t.maybeSuppressResult(used, int_lit_node);
    }

    // See comment in `transIntLiteral` for why this code is here.
    // @as(T, x)
    const as_node = try ZigTag.as.create(t.arena, .{
        .lhs = try t.transType(scope, char_literal.qt, char_literal.literal_tok),
        .rhs = int_lit_node,
    });
    return t.maybeSuppressResult(used, as_node);
}

/// Renders an IEEE-754 floating-point constant with full shortest-roundtrip
/// precision for its exact C width (`f16`, `f32`, `f64`, `f80`, `f128`).
///
/// Aro's `Value.print` rounds `f16` to 3 decimals, `f32` to 6 decimals, and
/// casts `f80`/`f128` down to `f64` for diagnostic readability, which silently
/// corrupts single-precision DSP/wavelet constants. Rendering directly via
/// `std.fmt.float.render` guarantees exact bit-for-bit IEEE-754 round-tripping
/// while preferring compact decimal notation for ordinary magnitudes and
/// falling back to scientific notation for extreme exponents.
fn formatExactFloatLiteral(t: *Translator, val: aro.Value, qt: QualType) TransError![]const u8 {
    switch (t.comp.interner.get(val.ref())) {
        .float => |repr| switch (repr) {
            inline else => |x| {
                if (std.math.isFinite(x)) {
                    var dec_buf: [std.fmt.float.min_buffer_size]u8 = undefined;
                    var sci_buf: [std.fmt.float.min_buffer_size]u8 = undefined;
                    const rendered = blk_r: {
                        if (std.fmt.float.render(&dec_buf, x, .{ .mode = .decimal })) |dec| {
                            // Prefer compact decimal for ordinary magnitudes, but switch
                            // to scientific notation for long leading-zero / trailing-zero strings.
                            if (dec.len <= 32) break :blk_r dec;
                        } else |_| {}
                        break :blk_r std.fmt.float.render(&sci_buf, x, .{ .mode = .scientific }) catch unreachable;
                    };
                    if (mem.findAny(u8, rendered, ".eE") == null) {
                        const with_dot = try t.arena.alloc(u8, rendered.len + 2);
                        @memcpy(with_dot[0..rendered.len], rendered);
                        @memcpy(with_dot[rendered.len..], ".0");
                        return with_dot;
                    }
                    return try t.arena.dupe(u8, rendered);
                }
            },
        },
        else => {},
    }
    var allocating: std.Io.Writer.Allocating = .init(t.gpa);
    defer allocating.deinit();
    _ = val.print(qt, t.comp, &allocating.writer) catch return error.OutOfMemory;
    if (mem.findAny(u8, allocating.written(), ".eE") == null) {
        allocating.writer.writeAll(".0") catch return error.OutOfMemory;
    }
    return try t.arena.dupe(u8, allocating.written());
}

fn transFloatLiteral(
    t: *Translator,
    scope: *Scope,
    literal_index: Node.Index,
    used: ResultUsed,
    suppress_as: SuppressCast,
) TransError!ZigNode {
    if (try t.checkLiteralMacro(literal_index.tok(t.tree), used)) |node| return node;
    const val = t.tree.value_map.get(literal_index).?;
    const float_literal = literal_index.get(t.tree).float_literal;

    const lit_str = try t.formatExactFloatLiteral(val, float_literal.qt);
    const float_lit_node = try ZigTag.float_literal.create(t.arena, lit_str);
    if (suppress_as == .no_as) {
        return t.maybeSuppressResult(used, float_lit_node);
    }

    const as_node = try ZigTag.as.create(t.arena, .{
        .lhs = try t.transType(scope, float_literal.qt, float_literal.literal_tok),
        .rhs = float_lit_node,
    });
    return t.maybeSuppressResult(used, as_node);
}

fn transStringLiteral(
    t: *Translator,
    scope: *Scope,
    expr: Node.Index,
    literal: Node.CharLiteral,
) TransError!ZigNode {
    switch (literal.kind) {
        .ascii, .utf8 => return t.transNarrowStringLiteral(expr, literal),
        .utf16, .utf32, .wide => {
            const name = try std.fmt.allocPrint(t.arena, "{s}_string_{d}", .{ @tagName(literal.kind), t.getMangle() });

            const array_type = try t.transTypeInit(scope, literal.qt, expr, literal.literal_tok);
            const lit_array = try t.transStringLiteralInitializer(expr, literal, array_type);
            const decl = try ZigTag.var_simple.create(t.arena, .{ .name = name, .init = lit_array });
            try scope.appendNode(decl);
            return ZigTag.identifier.create(t.arena, name);
        },
    }
}

fn transNarrowStringLiteral(
    t: *Translator,
    expr: Node.Index,
    literal: Node.CharLiteral,
) TransError!ZigNode {
    const val = t.tree.value_map.get(expr).?;

    const bytes = t.comp.interner.get(val.ref()).bytes;
    var allocating: std.Io.Writer.Allocating = try .initCapacity(t.gpa, bytes.len);
    defer allocating.deinit();

    aro.Value.printString(bytes, literal.qt, t.comp, &allocating.writer, .quoted) catch return error.OutOfMemory;

    return ZigTag.string_literal.create(t.arena, try t.arena.dupe(u8, allocating.written()));
}

/// Translate a string literal that is initializing an array. In general narrow string
/// literals become `"<string>".*` or `"<string>"[0..<size>].*` if they need truncation.
/// Wide string literals become an array of integers. zero-fillers pad out the array to
/// the appropriate length, if necessary.
fn transStringLiteralInitializer(
    t: *Translator,
    expr: Node.Index,
    literal: Node.CharLiteral,
    array_type: ZigNode,
) TransError!ZigNode {
    assert(array_type.tag() == .array_type or array_type.tag() == .null_sentinel_array_type);

    const is_narrow = literal.kind == .ascii or literal.kind == .utf8;

    // The length of the string literal excluding the sentinel.
    const str_length = literal.qt.arrayLen(t.comp).? - 1;

    const payload = (array_type.castTag(.array_type) orelse array_type.castTag(.null_sentinel_array_type).?).data;
    const array_size = payload.len;
    const elem_type = payload.elem_type;

    if (array_size == 0) return ZigTag.empty_array.create(t.arena, array_type);

    const num_inits = @min(str_length, array_size);
    if (num_inits == 0) {
        return ZigTag.array_filler.create(t.arena, .{
            .type = elem_type,
            .filler = ZigTag.zero_literal.init(),
            .count = array_size,
        });
    }

    const init_node = if (is_narrow) blk: {
        // "string literal".* or string literal"[0..num_inits].*
        var str = try t.transNarrowStringLiteral(expr, literal);
        if (str_length != array_size) str = try ZigTag.string_slice.create(t.arena, .{ .string = str, .end = num_inits });
        break :blk try ZigTag.deref.create(t.arena, str);
    } else blk: {
        const size = literal.qt.childType(t.comp).sizeof(t.comp);

        const val = t.tree.value_map.get(expr).?;
        const bytes = t.comp.interner.get(val.ref()).bytes;

        const init_list = try t.arena.alloc(ZigNode, @intCast(num_inits));
        for (init_list, 0..) |*item, i| {
            const codepoint = switch (size) {
                2 => @as(*const u16, @ptrCast(@alignCast(bytes.ptr + i * 2))).*,
                4 => @as(*const u32, @ptrCast(@alignCast(bytes.ptr + i * 4))).*,
                else => unreachable,
            };
            item.* = try t.createCharLiteralNode(false, codepoint);
        }
        const init_args: ast.Payload.Array.ArrayTypeInfo = .{ .len = num_inits, .elem_type = elem_type };
        const init_array_type = if (array_type.tag() == .array_type)
            try ZigTag.array_type.create(t.arena, init_args)
        else
            try ZigTag.null_sentinel_array_type.create(t.arena, init_args);
        break :blk try ZigTag.array_init.create(t.arena, .{
            .cond = init_array_type,
            .cases = init_list,
        });
    };

    if (num_inits == array_size) return init_node;
    assert(array_size > str_length); // If array_size <= str_length, `num_inits == array_size` and we've already returned.

    const filler_node = try ZigTag.array_filler.create(t.arena, .{
        .type = elem_type,
        .filler = ZigTag.zero_literal.init(),
        .count = array_size - str_length,
    });
    return ZigTag.array_cat.create(t.arena, .{ .lhs = init_node, .rhs = filler_node });
}

fn transCompoundLiteral(
    t: *Translator,
    scope: *Scope,
    literal: Node.CompoundLiteral,
    used: ResultUsed,
) TransError!ZigNode {
    if (used == .unused) {
        return t.transExpr(scope, literal.initializer, .unused);
    }

    // TODO taking a reference to a compound literal should result in a mutable
    // pointer (unless the literal is const).

    const initializer = try t.transExprCoercing(scope, literal.initializer, .used);
    const ty = try t.transType(scope, literal.qt, literal.l_paren_tok);
    if (!literal.thread_local and literal.storage_class != .static) {
        // In the simple case a compound literal can be translated
        // simply as `@as(type, initializer)`.
        return ZigTag.as.create(t.arena, .{ .lhs = ty, .rhs = initializer });
    }

    // Otherwise static or thread local compound literals are translated as
    // a reference to a variable wrapped in a struct.

    var block_scope = try Scope.Block.init(t, scope, true);
    defer block_scope.deinit();

    const tmp = try block_scope.reserveMangledName("tmp");
    const wrapped_name = "compound_literal";

    // const tmp = struct { var compound_literal = initializer };
    const temp_decl = try ZigTag.var_decl.create(t.arena, .{
        .is_pub = false,
        .is_const = literal.qt.@"const",
        .is_extern = false,
        .is_export = false,
        .is_threadlocal = literal.thread_local,
        .linksection_string = null,
        .alignment = null,
        .name = wrapped_name,
        .type = ty,
        .init = initializer,
    });
    const wrapped = try ZigTag.wrapped_local.create(t.arena, .{ .name = tmp, .init = temp_decl });
    try block_scope.statements.append(t.gpa, wrapped);

    // break :blk tmp.compound_literal
    const static_tmp_ident = try ZigTag.identifier.create(t.arena, tmp);
    const field_access = try ZigTag.field_access.create(t.arena, .{
        .lhs = static_tmp_ident,
        .field_name = wrapped_name,
    });
    const break_node = try ZigTag.break_val.create(t.arena, .{
        .label = block_scope.label,
        .val = field_access,
    });
    try block_scope.statements.append(t.gpa, break_node);

    return block_scope.complete();
}

fn transDefaultInit(
    t: *Translator,
    scope: *Scope,
    default_init: Node.DefaultInit,
    used: ResultUsed,
    suppress_as: SuppressCast,
) TransError!ZigNode {
    assert(used == .used);
    const type_node = try t.transType(scope, default_init.qt, default_init.last_tok);
    return try t.createZeroValueNode(default_init.qt, type_node, suppress_as);
}

fn transArrayInit(
    t: *Translator,
    scope: *Scope,
    array_init: Node.ContainerInit,
    used: ResultUsed,
) TransError!ZigNode {
    assert(used == .used);
    const array_item_qt = array_init.container_qt.childType(t.comp);
    const array_item_type = try t.transType(scope, array_item_qt, array_init.l_brace_tok);
    var maybe_lhs: ?ZigNode = null;
    var val_list: std.ArrayList(ZigNode) = .empty;
    defer val_list.deinit(t.gpa);
    var i: usize = 0;
    while (i < array_init.items.len) {
        const rhs = switch (array_init.items[i].get(t.tree)) {
            .array_filler_expr => |array_filler| blk: {
                const node = try ZigTag.array_filler.create(t.arena, .{
                    .type = array_item_type,
                    .filler = try t.createZeroValueNode(array_item_qt, array_item_type, .no_as),
                    .count = @intCast(array_filler.count),
                });
                i += 1;
                break :blk node;
            },
            else => blk: {
                defer val_list.clearRetainingCapacity();
                while (i < array_init.items.len) : (i += 1) {
                    if (array_init.items[i].get(t.tree) == .array_filler_expr) break;
                    const init_node = try t.transInitializerExpr(scope, array_init.items[i], array_item_qt);
                    try val_list.append(t.gpa, init_node);
                }
                const array_type = try ZigTag.array_type.create(t.arena, .{
                    .elem_type = array_item_type,
                    .len = val_list.items.len,
                });
                const array_init_node = try ZigTag.array_init.create(t.arena, .{
                    .cond = array_type,
                    .cases = try t.arena.dupe(ZigNode, val_list.items),
                });
                break :blk array_init_node;
            },
        };
        maybe_lhs = if (maybe_lhs) |lhs| blk: {
            const cat = try ZigTag.array_cat.create(t.arena, .{
                .lhs = lhs,
                .rhs = rhs,
            });
            break :blk cat;
        } else rhs;
    }
    return maybe_lhs orelse try ZigTag.container_init_dot.create(t.arena, &.{});
}

fn transUnionInit(
    t: *Translator,
    scope: *Scope,
    union_init: Node.UnionInit,
    used: ResultUsed,
) TransError!ZigNode {
    assert(used == .used);
    const init_expr = union_init.initializer orelse
        return ZigTag.undefined_literal.init();

    if (init_expr.get(t.tree) == .default_init_expr) {
        return try t.transExpr(scope, init_expr, used);
    }

    const union_type = try t.transType(scope, union_init.union_qt, union_init.l_brace_tok);

    const union_base = union_init.union_qt.base(t.comp);
    const field = union_base.type.@"union".fields[union_init.field_index];
    const field_name = if (field.name_tok == 0) t.anonymous_record_field_names.get(.{
        .parent = union_base.qt,
        .field = field.qt,
    }).? else field.name.lookup(t.comp);

    const field_init = try t.arena.create(ast.Payload.ContainerInit.Initializer);
    field_init.* = .{ .name = field_name, .value = try t.transInitializerExpr(scope, init_expr, field.qt) };
    const container_init = try ZigTag.container_init.create(t.arena, .{
        .lhs = union_type,
        .inits = field_init[0..1],
    });
    return container_init;
}

fn transStructInit(
    t: *Translator,
    scope: *Scope,
    struct_init: Node.ContainerInit,
    used: ResultUsed,
) TransError!ZigNode {
    assert(used == .used);
    const struct_type = try t.transType(scope, struct_init.container_qt, struct_init.l_brace_tok);
    const struct_base = struct_init.container_qt.base(t.comp);

    if (t.idiomatic) {
        if (t.tu_info) |*tu| {
            if (tu.getBitfieldLayout(t.comp, struct_base.qt)) |bf_layout| {
                return t.transBitfieldStructInit(scope, struct_type, struct_base.qt, struct_base.type.@"struct", struct_init.items, bf_layout);
            }
        }
    }

    const field_inits = try t.arena.alloc(ast.Payload.ContainerInit.Initializer, struct_init.items.len);

    for (
        field_inits,
        struct_init.items,
        struct_base.type.@"struct".fields,
    ) |*init, field_expr, field| {
        const field_name = if (field.name_tok == 0) t.anonymous_record_field_names.get(.{
            .parent = struct_base.qt,
            .field = field.qt,
        }).? else field.name.lookup(t.comp);
        init.* = .{ .name = field_name, .value = try t.transInitializerExpr(scope, field_expr, field.qt) };
    }

    const container_init = try ZigTag.container_init.create(t.arena, .{
        .lhs = struct_type,
        .inits = field_inits,
    });
    return container_init;
}

/// Translates an element/field initializer expression inside an aggregate
/// (`array_init_expr`, `struct_init_expr`, `union_init_expr`).
///
/// For string literal initializers, constructs an explicit non-sentinel
/// `array_type` (`[N]T`) directly from `init_qt`'s element type and array
/// length rather than `transTypeInit` (which produces `[N-1:0]T` that Zig will
/// not coerce to `[N]T`) or `transType` (which returns `.identifier`/`.typeof`
/// for `typedef`/`typeof` array aliases and violates `transStringLiteralInitializer`'s
/// `.array_type` invariant). This ensures `"Jan"` initializing `char[4]` (or a
/// `typedef char Name4[4]`) pads with a trailing NUL byte to exact `[4]u8`,
/// while `"Jan"` initializing `char[3]` stays exact `[3]u8`.
fn transInitializerExpr(
    t: *Translator,
    scope: *Scope,
    item: Node.Index,
    init_qt: QualType,
) TransError!ZigNode {
    switch (item.get(t.tree)) {
        .string_literal_expr => |literal| {
            const elem_ty = try t.transType(scope, init_qt.childType(t.comp), literal.literal_tok);
            const array_type = try ZigTag.array_type.create(t.arena, .{
                .len = init_qt.arrayLen(t.comp).?,
                .elem_type = elem_ty,
            });
            return t.transStringLiteralInitializer(item, literal, array_type);
        },
        else => return t.toNonBool(try t.transExprCoercing(scope, item, .used), init_qt),
    }
}

fn transTypeInfo(
    t: *Translator,
    scope: *Scope,
    op: ZigTag,
    typeinfo: Node.TypeInfo,
) TransError!ZigNode {
    const operand = operand: {
        if (typeinfo.expr) |expr| {
            const operand = try t.transExpr(scope, expr, .used);
            if (operand.tag() == .string_literal) {
                const deref = try ZigTag.deref.create(t.arena, operand);
                break :operand try ZigTag.typeof.create(t.arena, deref);
            }
            break :operand try ZigTag.typeof.create(t.arena, operand);
        }

        if (op == .sizeof and t.typeWasDemotedToOpaque(typeinfo.operand_qt)) {
            return error.UnsupportedType; // Can't get sizeof on opaque type
        }

        break :operand try t.transType(scope, typeinfo.operand_qt, typeinfo.op_tok);
    };

    const payload = try t.arena.create(ast.Payload.UnOp);
    payload.* = .{
        .base = .{ .tag = op },
        .data = operand,
    };
    return ZigNode.initPayload(&payload.base);
}

fn transStmtExpr(
    t: *Translator,
    scope: *Scope,
    stmt_expr: Node.Unary,
    used: ResultUsed,
) TransError!ZigNode {
    const compound_stmt = stmt_expr.operand.get(t.tree).compound_stmt;
    if (used == .unused) {
        return t.transCompoundStmt(scope, stmt_expr.operand, compound_stmt);
    }
    var block_scope = try Scope.Block.init(t, scope, true);
    defer block_scope.deinit();

    for (compound_stmt.body[0 .. compound_stmt.body.len - 1]) |stmt| {
        const result = try t.transStmt(&block_scope.base, stmt);
        switch (result.tag()) {
            .declaration, .empty_block => {},
            else => {
                try block_scope.statements.append(t.gpa, result);
                if (result.isNoreturn()) {
                    // Prefix unconditionally transfers control (e.g. `return` or
                    // `break :cleanup`); strip the unused value-block label and
                    // skip the unreachable trailing value expression.
                    block_scope.label = null;
                    return block_scope.complete();
                }
            },
        }
    }

    const last_result = try t.transExpr(&block_scope.base, compound_stmt.body[compound_stmt.body.len - 1], .used);
    switch (last_result.tag()) {
        .declaration, .empty_block => {},
        else => if (last_result.isNoreturn()) {
            try block_scope.statements.append(t.gpa, last_result);
            block_scope.label = null;
        } else {
            const break_node = try ZigTag.break_val.create(t.arena, .{
                .label = block_scope.label,
                .val = last_result,
            });
            try block_scope.statements.append(t.gpa, break_node);
        },
    }
    return block_scope.complete();
}

fn transConvertvectorExpr(
    t: *Translator,
    scope: *Scope,
    convertvector: Node.Convertvector,
) TransError!ZigNode {
    var block_scope = try Scope.Block.init(t, scope, true);
    defer block_scope.deinit();

    const src_expr_node = try t.transExpr(&block_scope.base, convertvector.operand, .used);
    const tmp = try block_scope.reserveMangledName("tmp");
    const tmp_decl = try ZigTag.var_simple.create(t.arena, .{ .name = tmp, .init = src_expr_node });
    try block_scope.statements.append(t.gpa, tmp_decl);
    const tmp_ident = try ZigTag.identifier.create(t.arena, tmp);

    const dest_type_node = try t.transType(&block_scope.base, convertvector.dest_qt, convertvector.builtin_tok);
    const dest_vec_ty = convertvector.dest_qt.get(t.comp, .vector).?;
    const src_vec_ty = convertvector.operand.qt(t.tree).get(t.comp, .vector).?;

    const src_elem_sk = src_vec_ty.elem.scalarKind(t.comp);
    const dest_elem_sk = convertvector.dest_qt.childType(t.comp).scalarKind(t.comp);

    const items = try t.arena.alloc(ZigNode, dest_vec_ty.len);
    for (items, 0..dest_vec_ty.len) |*item, i| {
        const value = try ZigTag.array_access.create(t.arena, .{
            .lhs = tmp_ident,
            .rhs = try t.createNumberNode(i),
        });

        if (src_elem_sk == .float and dest_elem_sk == .float) {
            item.* = try ZigTag.float_cast.create(t.arena, value);
        } else if (src_elem_sk == .float) {
            item.* = try ZigTag.int_from_float.create(t.arena, value);
        } else if (dest_elem_sk == .float) {
            item.* = try ZigTag.float_from_int.create(t.arena, value);
        } else {
            item.* = try t.transIntCast(value, src_vec_ty.elem, dest_vec_ty.elem);
        }
    }

    const vec_init = try ZigTag.array_init.create(t.arena, .{
        .cond = dest_type_node,
        .cases = items,
    });
    const break_node = try ZigTag.break_val.create(t.arena, .{
        .label = block_scope.label,
        .val = vec_init,
    });
    try block_scope.statements.append(t.gpa, break_node);

    return block_scope.complete();
}

fn transShufflevectorExpr(
    t: *Translator,
    scope: *Scope,
    shufflevector: Node.Shufflevector,
) TransError!ZigNode {
    if (shufflevector.indexes.len == 0) {
        return t.fail(error.UnsupportedTranslation, shufflevector.builtin_tok, "@shuffle needs at least 1 index", .{});
    }

    const a = try t.transExpr(scope, shufflevector.lhs, .used);
    const b = try t.transExpr(scope, shufflevector.rhs, .used);

    // First two arguments to __builtin_shufflevector must be the same type
    const vector_child_type = try t.vectorTypeInfo(a, "child");
    const vector_len = try t.vectorTypeInfo(a, "len");
    const shuffle_mask = blk: {
        const mask_len = shufflevector.indexes.len;

        const mask_type = try ZigTag.vector.create(t.arena, .{
            .lhs = try t.createNumberNode(mask_len),
            .rhs = try ZigTag.type.create(t.arena, "i32"),
        });

        const init_list = try t.arena.alloc(ZigNode, mask_len);
        for (init_list, shufflevector.indexes) |*init, index| {
            const index_expr = try t.transExprCoercing(scope, index, .used);
            const converted_index = try t.createHelperCallNode(.shuffleVectorIndex, &.{ index_expr, vector_len });
            init.* = converted_index;
        }

        break :blk try ZigTag.array_init.create(t.arena, .{
            .cond = mask_type,
            .cases = init_list,
        });
    };

    return ZigTag.shuffle.create(t.arena, .{
        .element_type = vector_child_type,
        .a = a,
        .b = b,
        .mask_vector = shuffle_mask,
    });
}

// =====================
// Node creation helpers
// =====================

fn createZeroValueNode(
    t: *Translator,
    qt: QualType,
    type_node: ZigNode,
    suppress_as: SuppressCast,
) !ZigNode {
    switch (qt.base(t.comp).type) {
        .bool => return ZigTag.false_literal.init(),
        .int, .bit_int, .float => {
            const zero_literal = ZigTag.zero_literal.init();
            return switch (suppress_as) {
                .with_as => try t.createBinOpNode(.as, type_node, zero_literal),
                .no_as => zero_literal,
            };
        },
        .pointer => {
            const null_literal = ZigTag.null_literal.init();
            return switch (suppress_as) {
                .with_as => try t.createBinOpNode(.as, type_node, null_literal),
                .no_as => null_literal,
            };
        },
        .@"enum" => {
            if (t.idiomatic) {
                if (t.tu_info) |*tu| {
                    if (tu.getNativeEnum(t.comp, qt)) |ne| {
                        const val_node = if (ne.zero_variant_name) |zname|
                            try ZigTag.enum_literal.create(t.arena, try t.arena.dupe(u8, zname))
                        else
                            try ZigTag.enum_from_int.create(t.arena, ZigTag.zero_literal.init());
                        return switch (suppress_as) {
                            .with_as => try t.createAsNode(type_node, val_node),
                            .no_as => val_node,
                        };
                    }
                }
            }
        },
        else => {},
    }
    return try ZigTag.std_mem_zeroes.create(t.arena, type_node);
}

fn createIntNode(t: *Translator, int: aro.Value) !ZigNode {
    var space: aro.Interner.Tag.Int.BigIntSpace = undefined;
    var big = t.comp.interner.get(int.ref()).toBigInt(&space);
    const is_negative = !big.positive;
    big.positive = true;

    const str = big.toStringAlloc(t.arena, 10, .lower) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
    };
    const res = try ZigTag.integer_literal.create(t.arena, str);
    if (is_negative) return ZigTag.negate.create(t.arena, res);
    return res;
}

/// Creates an `@as(ty_node, expr)` node, collapsing redundant `@as(T, @as(T, x))`
/// into `@as(T, x)` when `t.idiomatic` is enabled and both type nodes are
/// structurally identical.
fn createAsNode(t: *Translator, ty_node: ZigNode, expr: ZigNode) !ZigNode {
    if (t.idiomatic) {
        if (expr.castTag(.as)) |inner_as| {
            if (ast.typeNodesEqual(ty_node, inner_as.data.lhs)) {
                return expr;
            }
        }
    }
    return ZigTag.as.create(t.arena, .{ .lhs = ty_node, .rhs = expr });
}

/// Creates an integer literal node while preserving hexadecimal (`0x`/`0X`) and
/// binary (`0b`/`0B`) radices from the original C token when safe.
///
/// Strips C integer suffixes (`u`/`l`/`ll`/`z`/`wb`) and C23 `'` digit
/// separators, normalizes the prefix to Zig's lowercase `0x`/`0b`, and verifies
/// that the token's numeric value matches Aro's evaluated `BigInt` value so
/// macro-folded or rewritten expressions never produce a mismatched literal.
fn createIntNodePreserveRadix(t: *Translator, tok: TokenIndex, int: aro.Value) !ZigNode {
    const raw = t.tree.tokSlice(tok);
    if (raw.len < 3 or raw[0] != '0') return t.createIntNode(int);

    const base: u8, const prefix: []const u8 = switch (raw[1]) {
        'x', 'X' => .{ 16, "0x" },
        'b', 'B' => .{ 2, "0b" },
        else => return t.createIntNode(int),
    };

    var space: aro.Interner.Tag.Int.BigIntSpace = undefined;
    const big = t.comp.interner.get(int.ref()).toBigInt(&space);
    if (!big.positive) return t.createIntNode(int);

    // Extract valid digits (stripping C23 `'` separators) and validate the suffix.
    var out = try std.ArrayList(u8).initCapacity(t.arena, raw.len);
    out.appendSliceAssumeCapacity(prefix);

    var idx: usize = 2;
    while (idx < raw.len) : (idx += 1) {
        const ch = raw[idx];
        if (ch == '\'') continue;
        const is_digit = switch (base) {
            16 => std.ascii.isHex(ch),
            2 => ch == '0' or ch == '1',
            else => unreachable,
        };
        if (!is_digit) break;
        out.appendAssumeCapacity(ch);
    }

    const digits = out.items[2..];
    if (digits.len == 0) return t.createIntNode(int);
    if (!isValidCIntSuffix(raw[idx..])) return t.createIntNode(int);

    // Strip leading zeros (keeping a single '0') and verify exact numeric
    // equality against Aro's evaluated BigInt across arbitrary bit widths.
    var trimmed = mem.trimStart(u8, digits, "0");
    if (trimmed.len == 0) trimmed = "0";

    const canonical = big.toStringAlloc(t.arena, base, .lower) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
    };
    if (!std.ascii.eqlIgnoreCase(trimmed, canonical)) {
        return t.createIntNode(int);
    }

    return ZigTag.integer_literal.create(t.arena, out.items);
}

/// Returns true if `suffix` is a valid C/C23 integer literal suffix (`u`, `l`,
/// `ll`, `ul`, `ull`, `lu`, `llu`, `z`, `uz`, `zu`, `wb`, `uwb`, `wbu`, or empty).
fn isValidCIntSuffix(suffix: []const u8) bool {
    if (suffix.len == 0) return true;
    if (suffix.len > 3) return false;
    var lower: [3]u8 = undefined;
    for (suffix, 0..) |ch, i| lower[i] = std.ascii.toLower(ch);
    const s = lower[0..suffix.len];
    return mem.eql(u8, s, "u") or
        mem.eql(u8, s, "l") or
        mem.eql(u8, s, "ll") or
        mem.eql(u8, s, "ul") or
        mem.eql(u8, s, "ull") or
        mem.eql(u8, s, "lu") or
        mem.eql(u8, s, "llu") or
        mem.eql(u8, s, "z") or
        mem.eql(u8, s, "uz") or
        mem.eql(u8, s, "zu") or
        mem.eql(u8, s, "wb") or
        mem.eql(u8, s, "uwb") or
        mem.eql(u8, s, "wbu");
}

/// Delegates to `Analysis.isSideEffectFreeConstExpr` so constant folding and
/// null-pointer recognition share a single exhaustive purity check.
fn isSideEffectFreeConstExpr(t: *const Translator, expr: Node.Index) bool {
    return Analysis.isSideEffectFreeConstExpr(t.tree, expr);
}

/// Returns Aro's compile-time integer value for `expr` if and only if `expr` is
/// provably side-effect-free. Peels `paren_expr`, `no_op`, `lval_to_rval`, and
/// value-preserving implicit `int_cast` nodes (where the inner constant fits
/// within `c.qt`, e.g. `int -> unsigned int` on the RHS of `x >>= 2`). Never
/// peels a narrowing or sign-changing cast that alters the numeric value.
fn constIntValue(t: *const Translator, expr: Node.Index) Error!?aro.Value {
    if (!t.isSideEffectFreeConstExpr(expr)) return null;
    var cur = expr;
    while (true) {
        if (t.tree.value_map.get(cur)) |val| {
            if (val.opt_ref != .none and t.comp.interner.get(val.ref()) == .int) {
                return val;
            }
            return null;
        }
        switch (cur.get(t.tree)) {
            .paren_expr => |p| cur = p.operand,
            .cast => |c| switch (c.kind) {
                .no_op, .lval_to_rval => cur = c.operand,
                .int_cast => {
                    if (!c.implicit) return null;
                    const inner_val = (try t.constIntValue(c.operand)) orelse return null;
                    const max_int = try aro.Value.maxInt(c.qt, t.comp);
                    const min_int = try aro.Value.minInt(c.qt, t.comp);
                    if (inner_val.compare(.lte, max_int, t.comp) and inner_val.compare(.gte, min_int, t.comp)) {
                        return inner_val;
                    }
                    return null;
                },
                else => return null,
            },
            else => return null,
        }
    }
}

/// Returns true if `expr` is a compile-time constant integer equal to zero.
fn isConstZeroInt(t: *const Translator, expr: Node.Index) Error!bool {
    const val = (try t.constIntValue(expr)) orelse return false;
    return val.isZero(t.comp);
}

/// Returns true if `expr` is a compile-time constant integer strictly greater than zero.
fn isStrictlyPositiveConstInt(t: *const Translator, expr: Node.Index) Error!bool {
    const val = (try t.constIntValue(expr)) orelse return false;
    var space: aro.Interner.Tag.Int.BigIntSpace = undefined;
    const big = t.comp.interner.get(val.ref()).toBigInt(&space);
    return big.positive and !big.eqlZero();
}

/// Selects which unnested loop-control statements `stmtHasUnnestedLoopControl`
/// searches for: `.break_or_continue` (for unwrapping `do { ... } while (0)`)
/// or `.continue_only` (for determining whether a `do { ... } while (cond)`
/// loop needs a labeled body block so `continue;` evaluates `cond`).
const LoopControlFilter = enum {
    break_or_continue,
    continue_only,
};

/// Exhaustively scans a C statement/expression subtree to determine whether it
/// contains any unnested `break` and/or `continue` (selected by `filter`) that
/// targets an enclosing `do-while` loop.
///
/// Inner loops (`while`, `do`, `for`) capture both `break` and `continue` within
/// their bodies. A `switch` captures `break` (`in_switch = true`) but NOT
/// `continue`, because C `continue` inside a `switch` jumps to the enclosing loop.
/// All expression forms (including `__builtin_*` calls, compound literals,
/// container initializers, and `_Generic`) are walked exhaustively so GNU
/// statement expressions (`({ ... })`) can never hide loop control flow.
fn stmtHasUnnestedLoopControl(
    t: *const Translator,
    node: Node.Index,
    in_switch: bool,
    filter: LoopControlFilter,
) bool {
    switch (node.get(t.tree)) {
        .break_stmt => return filter == .break_or_continue and !in_switch,
        .continue_stmt => return true,

        // Inner loop bodies capture both `break` and `continue`; only their
        // pre-body/condition expressions could contain a GNU stmt_expr targeting
        // the outer loop.
        .while_stmt => |w| return t.stmtHasUnnestedLoopControl(w.cond, in_switch, filter),
        .do_while_stmt => |d| return t.stmtHasUnnestedLoopControl(d.cond, in_switch, filter),
        .for_stmt => |f| {
            if (f.init) |init_node| if (t.stmtHasUnnestedLoopControl(init_node, in_switch, filter)) return true;
            if (f.cond) |c| if (t.stmtHasUnnestedLoopControl(c, in_switch, filter)) return true;
            if (f.incr) |inc| if (t.stmtHasUnnestedLoopControl(inc, in_switch, filter)) return true;
            return false;
        },

        // A switch captures `break`, but `continue` still targets the enclosing loop.
        .switch_stmt => |s| {
            if (t.stmtHasUnnestedLoopControl(s.cond, in_switch, filter)) return true;
            return t.stmtHasUnnestedLoopControl(s.body, true, filter);
        },

        .compound_stmt => |c| {
            for (c.body) |stmt| {
                if (t.stmtHasUnnestedLoopControl(stmt, in_switch, filter)) return true;
            }
            return false;
        },
        .if_stmt => |if_s| {
            if (t.stmtHasUnnestedLoopControl(if_s.cond, in_switch, filter)) return true;
            if (t.stmtHasUnnestedLoopControl(if_s.then_body, in_switch, filter)) return true;
            if (if_s.else_body) |eb| {
                if (t.stmtHasUnnestedLoopControl(eb, in_switch, filter)) return true;
            }
            return false;
        },
        .labeled_stmt => |l| return t.stmtHasUnnestedLoopControl(l.body, in_switch, filter),
        .case_stmt => |c| return t.stmtHasUnnestedLoopControl(c.body, in_switch, filter),
        .default_stmt => |d| return t.stmtHasUnnestedLoopControl(d.body, in_switch, filter),
        .decl_stmt => |ds| {
            for (ds.decls) |d| {
                if (t.stmtHasUnnestedLoopControl(d, in_switch, filter)) return true;
            }
            return false;
        },
        .variable => |v| {
            if (v.initializer) |init_expr| {
                return t.stmtHasUnnestedLoopControl(init_expr, in_switch, filter);
            }
            return false;
        },
        .return_stmt => |r| switch (r.operand) {
            .expr => |e| return t.stmtHasUnnestedLoopControl(e, in_switch, filter),
            .implicit, .none => return false,
        },
        .computed_goto_stmt => |g| return t.stmtHasUnnestedLoopControl(g.expr, in_switch, filter),
        .stmt_expr => |se| return t.stmtHasUnnestedLoopControl(se.operand, in_switch, filter),

        // Unary expressions that can wrap a GNU `stmt_expr`.
        .paren_expr,
        .addr_of_expr,
        .deref_expr,
        .bool_not_expr,
        .bit_not_expr,
        .plus_expr,
        .negate_expr,
        .pre_inc_expr,
        .pre_dec_expr,
        .post_inc_expr,
        .post_dec_expr,
        .imag_expr,
        .real_expr,
        .imaginary_literal,
        .compound_assign_dummy_expr,
        .cond_dummy_expr,
        => |u| return t.stmtHasUnnestedLoopControl(u.operand, in_switch, filter),
        .cast => |c| return t.stmtHasUnnestedLoopControl(c.operand, in_switch, filter),
        .builtin_convertvector => |cv| return t.stmtHasUnnestedLoopControl(cv.operand, in_switch, filter),
        .compound_literal_expr => |cl| return t.stmtHasUnnestedLoopControl(cl.initializer, in_switch, filter),

        // Binary expressions.
        .assign_expr,
        .mul_assign_expr,
        .div_assign_expr,
        .mod_assign_expr,
        .add_assign_expr,
        .sub_assign_expr,
        .shl_assign_expr,
        .shr_assign_expr,
        .bit_and_assign_expr,
        .bit_xor_assign_expr,
        .bit_or_assign_expr,
        .comma_expr,
        .bool_or_expr,
        .bool_and_expr,
        .bit_or_expr,
        .bit_xor_expr,
        .bit_and_expr,
        .equal_expr,
        .not_equal_expr,
        .less_than_expr,
        .less_than_equal_expr,
        .greater_than_expr,
        .greater_than_equal_expr,
        .shl_expr,
        .shr_expr,
        .add_expr,
        .sub_expr,
        .mul_expr,
        .div_expr,
        .mod_expr,
        => |b| return t.stmtHasUnnestedLoopControl(b.lhs, in_switch, filter) or
            t.stmtHasUnnestedLoopControl(b.rhs, in_switch, filter),

        .cond_expr, .binary_cond_expr, .builtin_choose_expr => |c| return t.stmtHasUnnestedLoopControl(c.cond, in_switch, filter) or
            t.stmtHasUnnestedLoopControl(c.then_expr, in_switch, filter) or
            t.stmtHasUnnestedLoopControl(c.else_expr, in_switch, filter),

        .call_expr => |call| {
            if (t.stmtHasUnnestedLoopControl(call.callee, in_switch, filter)) return true;
            for (call.args) |arg| {
                if (t.stmtHasUnnestedLoopControl(arg, in_switch, filter)) return true;
            }
            return false;
        },
        .builtin_call_expr => |call| {
            for (call.args) |arg| {
                if (t.stmtHasUnnestedLoopControl(arg, in_switch, filter)) return true;
            }
            return false;
        },
        .builtin_shufflevector => |sv| {
            if (t.stmtHasUnnestedLoopControl(sv.lhs, in_switch, filter)) return true;
            if (t.stmtHasUnnestedLoopControl(sv.rhs, in_switch, filter)) return true;
            for (sv.indexes) |idx| {
                if (t.stmtHasUnnestedLoopControl(idx, in_switch, filter)) return true;
            }
            return false;
        },
        .array_access_expr => |aa| return t.stmtHasUnnestedLoopControl(aa.base, in_switch, filter) or
            t.stmtHasUnnestedLoopControl(aa.index, in_switch, filter),
        .member_access_expr, .member_access_ptr_expr => |ma| return t.stmtHasUnnestedLoopControl(ma.base, in_switch, filter),
        .array_init_expr, .struct_init_expr => |ci| {
            for (ci.items) |item| {
                if (t.stmtHasUnnestedLoopControl(item, in_switch, filter)) return true;
            }
            return false;
        },
        .union_init_expr => |ui| {
            if (ui.initializer) |init_expr| {
                return t.stmtHasUnnestedLoopControl(init_expr, in_switch, filter);
            }
            return false;
        },
        .generic_expr => |g| return t.stmtHasUnnestedLoopControl(g.chosen, in_switch, filter),
        .generic_association_expr => |g| return t.stmtHasUnnestedLoopControl(g.expr, in_switch, filter),
        .generic_default_expr => |g| return t.stmtHasUnnestedLoopControl(g.expr, in_switch, filter),
        .sizeof_expr, .alignof_expr => |ti| {
            if (ti.expr) |inner| return t.stmtHasUnnestedLoopControl(inner, in_switch, filter);
            return false;
        },

        // Leaves, declarations, and statements that cannot contain unnested loop control.
        .empty_decl,
        .static_assert,
        .function,
        .param,
        .typedef,
        .global_asm,
        .struct_decl,
        .union_decl,
        .enum_decl,
        .struct_forward_decl,
        .union_forward_decl,
        .enum_forward_decl,
        .enum_field,
        .record_field,
        .goto_stmt,
        .null_stmt,
        .asm_stmt,
        .addr_of_label,
        .decl_ref_expr,
        .enumeration_ref,
        .builtin_ref,
        .builtin_types_compatible_p,
        .builtin_va_arg_pack,
        .builtin_va_arg_pack_len,
        .bool_literal,
        .nullptr_literal,
        .int_literal,
        .char_literal,
        .float_literal,
        .string_literal_expr,
        .array_filler_expr,
        .default_init_expr,
        .codegen_diagnostic,
        .alignas_type,
        .identifier_arg,
        => return false,
    }
}

/// In idiomatic mode, folds a side-effect-free integer literal (optionally
/// wrapped in parentheses or implicit `no_op`/`int_cast`) converted to `bool`
/// into a native Zig `true`/`false` literal. Preserves non-boolean user macros
/// (e.g. `FEATURE_X != 0`) while cleaning up `<stdbool.h>`'s `#define true 1`
/// and `#define false 0` (which otherwise expand to `@"true" != 0` /
/// `@"false" != 0`).
fn tryFoldIntToBoolLiteral(t: *const Translator, expr: Node.Index) ?ZigNode {
    if (!t.isSideEffectFreeConstExpr(expr)) return null;
    var cur = expr;
    while (true) {
        switch (cur.get(t.tree)) {
            .paren_expr => |p| cur = p.operand,
            .cast => |c| if (c.implicit and (c.kind == .no_op or c.kind == .int_cast)) {
                cur = c.operand;
            } else return null,
            .int_literal => {
                const val = t.tree.value_map.get(cur) orelse return null;
                if (t.resolveLiteralMacroName(cur.tok(t.tree))) |macro_name| {
                    const is_bool_macro = (mem.eql(u8, macro_name, "true") and !val.isZero(t.comp)) or
                        (mem.eql(u8, macro_name, "false") and val.isZero(t.comp));
                    if (!is_bool_macro) return null;
                }
                return if (val.isZero(t.comp)) ZigTag.false_literal.init() else ZigTag.true_literal.init();
            },
            else => return null,
        }
    }
}

/// Checks whether `expr` (either a direct `lval_to_rval` of a layout-verified
/// unsigned bitfield `u<W>` or an implicit C integer promotion `u<W> -> mid_qt`
/// of one) can widen directly to `dest_qt` without a signed `@bitCast` or
/// `@truncate` round-trip.
///
/// Signed bitfields (`i<W>`) are strictly rejected so C's sign extension into
/// `int` before conversion to unsigned `dest_qt` is always preserved.
fn unwrapSafeUnsignedBitfieldWiden(
    t: *Translator,
    expr: Node.Index,
    src_qt: QualType,
    dest_qt: QualType,
) ?Node.Index {
    if (!dest_qt.isInt(t.comp) or dest_qt.is(t.comp, .bool)) return null;
    if (t.tu_info) |*tu| {
        if (tu.getNativeEnum(t.comp, dest_qt) != null) return null;
    }
    const dest_bits = dest_qt.bitSizeof(t.comp);
    const dest_unsigned = t.signedness(dest_qt) == .unsigned;

    var cur = expr;
    var saw_promotion = false;
    var mid_qt = src_qt;
    while (true) {
        switch (cur.get(t.tree)) {
            .paren_expr => |p| cur = p.operand,
            .cast => |c| switch (c.kind) {
                .no_op => if (c.implicit) {
                    cur = c.operand;
                } else return null,
                .int_cast => {
                    if (!c.implicit or saw_promotion) return null;
                    if (!c.qt.isInt(t.comp) or c.qt.is(t.comp, .bool)) return null;
                    mid_qt = c.qt;
                    saw_promotion = true;
                    cur = c.operand;
                },
                .lval_to_rval => {
                    const bf = t.getMemberBitfieldInfo(c.operand) orelse return null;
                    if (bf.info.is_bool or bf.info.is_signed) return null;
                    const w = bf.info.bit_width;
                    if (saw_promotion) {
                        const mid_bits = mid_qt.bitSizeof(t.comp);
                        if (t.signedness(mid_qt) == .signed) {
                            if (w >= mid_bits) return null;
                        } else {
                            if (w > mid_bits) return null;
                        }
                    }
                    if (dest_unsigned) {
                        if (dest_bits < w) return null;
                    } else {
                        if (dest_bits <= w) return null;
                    }
                    return c.operand;
                },
                else => return null,
            },
            else => return null,
        }
    }
}

/// Checks whether `expr` is an implicit C integer promotion from a strictly
/// narrower unsigned integer type (`orig_qt`, e.g. `u8`/`u16`) to a wider
/// signed integer type (`mid_qt`, e.g. `c_int`), being converted to an unsigned
/// destination (`dest_qt`, e.g. `u32`/`u64`) at least as wide as `orig_qt`.
///
/// Because `0 <= v <= 2^orig_bits - 1 < 2^(mid_bits - 1)`, the intermediate
/// signed value is always non-negative and the direct unsigned widening
/// `orig_qt -> dest_qt` is bit-for-bit identical. Signed original types are
/// rejected because C sign-extends them into `mid_qt` before converting to
/// unsigned `dest_qt`.
fn unwrapSafeUnsignedPromotion(
    t: *Translator,
    expr: Node.Index,
    mid_qt: QualType,
    dest_qt: QualType,
) ?Node.Index {
    if (!dest_qt.isInt(t.comp) or dest_qt.is(t.comp, .bool)) return null;
    if (!mid_qt.isInt(t.comp) or mid_qt.is(t.comp, .bool)) return null;
    if (t.signedness(dest_qt) != .unsigned) return null;
    if (t.signedness(mid_qt) != .signed) return null;

    var cur = expr;
    while (true) {
        switch (cur.get(t.tree)) {
            .paren_expr => |p| cur = p.operand,
            .cast => |c| switch (c.kind) {
                .no_op => if (c.implicit) {
                    cur = c.operand;
                } else return null,
                .int_cast => {
                    if (!c.implicit) return null;
                    const orig_qt = c.operand.qt(t.tree);
                    if (!orig_qt.isInt(t.comp) or orig_qt.is(t.comp, .bool)) return null;
                    if (t.signedness(orig_qt) != .unsigned) return null;

                    const orig_bits = orig_qt.bitSizeof(t.comp);
                    const mid_bits = mid_qt.bitSizeof(t.comp);
                    const dest_bits = dest_qt.bitSizeof(t.comp);
                    if (orig_bits < mid_bits and dest_bits >= orig_bits) {
                        return c.operand;
                    }
                    return null;
                },
                else => return null,
            },
            else => return null,
        }
    }
}

/// Delegates to `Analysis.isNullPointerExpr` so analysis and lowering never
/// diverge on which expressions are pure C null pointer constants.
fn isNullPointerExpr(t: *const Translator, expr: Node.Index) bool {
    return Analysis.isNullPointerExpr(t.tree, t.comp, expr);
}

/// Unwraps implicit pointer-to-pointer casts (such as `const struct Node *` ->
/// `const void *` introduced when comparing against `(void*)0`) so null
/// comparisons can compare the original pointer directly against `null`.
/// Never unwraps non-pointer operands (integers, arrays, or functions).
fn unwrapImplicitPtrCastForNullCmp(t: *const Translator, expr: Node.Index) Node.Index {
    var cur = expr;
    while (true) {
        switch (cur.get(t.tree)) {
            .paren_expr => |p| cur = p.operand,
            .cast => |c| {
                if (!c.implicit) return cur;
                switch (c.kind) {
                    .no_op, .bitcast => {
                        if (c.operand.qt(t.tree).isPointer(t.comp) and t.isNullableZigPtrExpr(c.operand)) {
                            cur = c.operand;
                        } else {
                            return cur;
                        }
                    },
                    else => return cur,
                }
            },
            else => return cur,
        }
    }
}

/// Returns true if translating `expr` produces a Zig optional or C pointer
/// (`?*T` or `[*c]T`) that can be compared directly with `null`.
/// Returns false for Zig non-optional pointers (`&x`, string literals) and raw
/// function references (`function_to_pointer`), which Zig forbids comparing
/// directly against `null`.
fn isNullableZigPtrExpr(t: *const Translator, expr: Node.Index) bool {
    if (t.idiomatic) {
        switch (t.getExprPtrKind(expr)) {
            .single_ptr, .many_ptr, .slice_ptr => return false,
            .opt_single_ptr, .opt_many_ptr, .opt_slice_ptr => return true,
            .c_ptr, .slice_len_omitted => {},
        }
    }
    var cur = expr;
    while (true) {
        if (!cur.qt(t.tree).isPointer(t.comp)) return false;
        switch (cur.get(t.tree)) {
            .paren_expr => |p| cur = p.operand,
            .cast => |c| switch (c.kind) {
                .lval_to_rval, .no_op => cur = c.operand,
                .function_to_pointer => return false,
                .array_to_pointer => return !t.isStringLiteralExpr(c.operand),
                else => return true,
            },
            .decl_ref_expr => |dr| return dr.decl.get(t.tree) != .function,
            .member_access_expr,
            .member_access_ptr_expr,
            .array_access_expr,
            .deref_expr,
            .call_expr,
            .add_expr,
            .sub_expr,
            => return true,
            .cond_expr, .binary_cond_expr, .builtin_choose_expr => |c| {
                return t.isNullableZigPtrExpr(c.then_expr) and t.isNullableZigPtrExpr(c.else_expr);
            },
            .assign_expr => |a| cur = a.lhs,
            .comma_expr => |c| cur = c.rhs,
            else => return false,
        }
    }
}

/// Returns true if `expr` (peeling parens and `_Generic` wrappers) is a C string
/// literal, which `array_to_pointer` translates as a non-optional Zig string pointer.
fn isStringLiteralExpr(t: *const Translator, expr: Node.Index) bool {
    var cur = expr;
    while (true) {
        switch (cur.get(t.tree)) {
            .string_literal_expr => return true,
            .paren_expr => |p| cur = p.operand,
            .generic_expr => |g| cur = g.chosen,
            .generic_association_expr => |g| cur = g.expr,
            .generic_default_expr => |g| cur = g.expr,
            else => return false,
        }
    }
}

/// Simplifies pointer-to-null equality/inequality (`p != (void*)0`, `(void*)0 == p`)
/// into `p != null` / `null == p` when exactly one operand is a null pointer
/// constant and the other unwraps to a Zig-nullable pointer (`[*c]T` or `?*T`).
fn maybeTransNullPtrCmp(
    t: *Translator,
    scope: *Scope,
    bin: Node.Binary,
    op_id: ZigTag,
) TransError!?ZigNode {
    const lhs_is_null = t.isNullPointerExpr(bin.lhs);
    const rhs_is_null = t.isNullPointerExpr(bin.rhs);
    if (lhs_is_null == rhs_is_null) return null; // Neither null, or both null (`null == null` is invalid Zig).

    if (rhs_is_null) {
        const unwrapped = t.unwrapImplicitPtrCastForNullCmp(bin.lhs);
        if (!t.isNullableZigPtrExpr(unwrapped)) return null;
        const lhs = try t.transExpr(scope, unwrapped, .used);
        return try t.createBinOpNode(op_id, lhs, ZigTag.null_literal.init());
    } else {
        const unwrapped = t.unwrapImplicitPtrCastForNullCmp(bin.rhs);
        if (!t.isNullableZigPtrExpr(unwrapped)) return null;
        const rhs = try t.transExpr(scope, unwrapped, .used);
        return try t.createBinOpNode(op_id, ZigTag.null_literal.init(), rhs);
    }
}

fn canStripBinOpLiteralAs(op_id: ZigTag) bool {
    return switch (op_id) {
        .less_than,
        .less_than_equal,
        .greater_than,
        .greater_than_equal,
        .equal,
        .not_equal,
        .bit_and,
        .bit_or,
        .bit_xor,
        .add,
        .add_wrap,
        .sub,
        .sub_wrap,
        .mul,
        .mul_wrap,
        => true,
        else => false,
    };
}

/// Returns true if `a_qt` and `b_qt` are the exact same concrete non-bool C
/// integer type (ignoring top-level `const`/`volatile` qualifiers).
fn sameConcreteIntType(t: *const Translator, a_qt: QualType, b_qt: QualType) bool {
    if (!a_qt.isInt(t.comp) or !b_qt.isInt(t.comp)) return false;
    if (a_qt.is(t.comp, .bool) or b_qt.is(t.comp, .bool)) return false;
    return a_qt.unqualified().eql(b_qt.unqualified(), t.comp);
}

/// Returns true if `expr` is a literal or `sizeof`/`alignof` expression (which
/// should not serve as the typed anchor for stripping `@as` on its binary peer).
fn isLiteralOrComptimeExpr(t: *const Translator, expr: Node.Index) bool {
    var cur = expr;
    while (true) {
        switch (cur.get(t.tree)) {
            .int_literal, .char_literal, .sizeof_expr, .alignof_expr => return true,
            .paren_expr => |p| cur = p.operand,
            .cast => |c| if (c.implicit and (c.kind == .no_op or c.kind == .int_cast)) {
                cur = c.operand;
            } else return false,
            else => return false,
        }
    }
}

/// Returns true if `expr` is a literal (possibly wrapped in additional parens
/// or implicit `no_op`/`int_cast` of a literal) so `transExprCoercing` can safely
/// peel outer parentheses without dropping `@as` around an explicit cast or
/// runtime `@truncate`/`@bitCast` that relies on Result Location Semantics.
fn isParenthesizedLiteral(t: *const Translator, expr: Node.Index) bool {
    var cur = expr;
    while (true) {
        switch (cur.get(t.tree)) {
            .int_literal, .char_literal, .float_literal => return true,
            .paren_expr => |p| cur = p.operand,
            .cast => |c| {
                if (!c.implicit) return false;
                switch (c.kind) {
                    .no_op, .lval_to_rval, .int_cast => cur = c.operand,
                    else => return false,
                }
            },
            else => return false,
        }
    }
}

/// Returns true if `expr` is an integer literal (possibly wrapped in parens or
/// implicit `no_op`/`int_cast` conversions) whose value fits in `target_qt` and
/// every intermediate cast type, so emitting it without `@as(T, ...)` preserves
/// exact semantics when paired with a typed peer of `target_qt`.
///
/// Rejects macro-backed literals whose original C integer type differs from
/// `target_qt` (e.g. `#define ONE 1` (`c_int`) implicitly converted to `c_uint`
/// in `ONE + x`), because `checkLiteralMacro` substitutes the typed macro
/// identifier `ONE` whose Zig type (`c_int`) would fail peer type resolution.
fn isStrippableIntLiteral(t: *const Translator, expr: Node.Index, target_qt: QualType) Error!bool {
    var cur = expr;
    while (true) {
        switch (cur.get(t.tree)) {
            .int_literal => {
                if (!cur.qt(t.tree).unqualified().eql(target_qt.unqualified(), t.comp)) {
                    if (t.resolveLiteralMacroName(cur.tok(t.tree)) != null) return false;
                }
                const val = t.tree.value_map.get(cur) orelse return false;
                const max_int = try aro.Value.maxInt(target_qt, t.comp);
                const min_int = try aro.Value.minInt(target_qt, t.comp);
                return val.compare(.lte, max_int, t.comp) and val.compare(.gte, min_int, t.comp);
            },
            .paren_expr => |p| cur = p.operand,
            .cast => |c| {
                if (!c.implicit) return false;
                switch (c.kind) {
                    .no_op => cur = c.operand,
                    .int_cast => {
                        const val = t.tree.value_map.get(c.operand) orelse return false;
                        const max_int = try aro.Value.maxInt(c.qt, t.comp);
                        const min_int = try aro.Value.minInt(c.qt, t.comp);
                        if (!val.compare(.lte, max_int, t.comp) or !val.compare(.gte, min_int, t.comp)) {
                            return false;
                        }
                        cur = c.operand;
                    },
                    else => return false,
                }
            },
            else => return false,
        }
    }
}

fn createNumberNode(t: *Translator, num: anytype) !ZigNode {
    const str = try std.fmt.allocPrint(t.arena, "{d}", .{num});
    return ZigTag.integer_literal.create(t.arena, str);
}

fn createCharLiteralNode(t: *Translator, narrow: bool, val: u32) TransError!ZigNode {
    return ZigTag.char_literal.create(t.arena, if (narrow)
        try std.fmt.allocPrint(t.arena, "'{f}'", .{std.zig.fmtChar(@as(u8, @intCast(val)))})
    else
        try std.fmt.allocPrint(t.arena, "'\\u{{{x}}}'", .{val}));
}

fn createBinOpNode(
    t: *Translator,
    op: ZigTag,
    lhs: ZigNode,
    rhs: ZigNode,
) !ZigNode {
    const payload = try t.arena.create(ast.Payload.BinOp);
    payload.* = .{
        .base = .{ .tag = op },
        .data = .{
            .lhs = lhs,
            .rhs = rhs,
        },
    };
    return ZigNode.initPayload(&payload.base);
}

pub fn createHelperCallNode(t: *Translator, name: std.meta.DeclEnum(std.zig.c_translation.helpers), args_opt: ?[]const ZigNode) !ZigNode {
    if (args_opt) |args| {
        return ZigTag.helper_call.create(t.arena, .{
            .name = @tagName(name),
            .args = try t.arena.dupe(ZigNode, args),
        });
    } else {
        return ZigTag.helper_ref.create(t.arena, @tagName(name));
    }
}

/// Cast a signed integer node to a usize, for use in pointer arithmetic. Negative numbers
/// will become very large positive numbers but that is ok since we only use this in
/// pointer arithmetic expressions, where wraparound will ensure we get the correct value.
/// node -> @as(usize, @bitCast(@as(isize, @intCast(node))))
fn usizeCastForWrappingPtrArithmetic(t: *Translator, node: ZigNode) TransError!ZigNode {
    const intcast_node = try ZigTag.as.create(t.arena, .{
        .lhs = try ZigTag.type.create(t.arena, "isize"),
        .rhs = try ZigTag.int_cast.create(t.arena, node),
    });

    return ZigTag.as.create(t.arena, .{
        .lhs = try ZigTag.type.create(t.arena, "usize"),
        .rhs = try ZigTag.bit_cast.create(t.arena, intcast_node),
    });
}

/// @typeInfo(@TypeOf(vec_node)).vector.<field>
fn vectorTypeInfo(t: *Translator, vec_node: ZigNode, field: []const u8) TransError!ZigNode {
    const typeof_call = try ZigTag.typeof.create(t.arena, vec_node);
    const typeinfo_call = try ZigTag.typeinfo.create(t.arena, typeof_call);
    const vector_type_info = try ZigTag.field_access.create(t.arena, .{ .lhs = typeinfo_call, .field_name = "vector" });
    return ZigTag.field_access.create(t.arena, .{ .lhs = vector_type_info, .field_name = field });
}

/// Returns true if the given array length qualifies as a flexible array member
/// under the current -fstrict-flex-arrays level.
fn isFlexibleArrayLen(t: *const Translator, len: anytype) bool {
    return switch (t.strict_flex_arrays) {
        .@"0" => true,
        .@"1" => switch (len) {
            .incomplete => true,
            .fixed => |n| n <= 1,
            else => false,
        },
        .@"2" => switch (len) {
            .incomplete => true,
            .fixed => |n| n == 0,
            else => false,
        },
        .@"3" => len == .incomplete,
    };
}

/// Build a getter function for a flexible array field in a C record
/// e.g. `T items[]` or `T items[0]`. The generated function returns a [*c] pointer
/// to the flexible array with the correct const and volatile qualifiers
fn createFlexibleMemberFn(
    t: *Translator,
    member_name: []const u8,
    field_name: []const u8,
) Error!ZigNode {
    // Use `_self` instead of the conventional `self` to avoid the Zig error
    // "function parameter shadows declaration of 'self'".
    // `processContainerMemberFns` merges C functions matching a struct's name
    // prefix into the struct as `pub const` aliases (e.g. `foo_self()` becomes
    // `pub const self = __root.foo_self`). A parameter also named `self` would
    // then shadow that declaration, which Zig rejects.
    const self_param_name = "_self";
    const self_param = try ZigTag.identifier.create(t.arena, self_param_name);
    const self_type = try ZigTag.typeof.create(t.arena, self_param);

    const fn_params = try t.arena.alloc(ast.Payload.Param, 1);
    fn_params[0] = .{
        .name = self_param_name,
        .type = ZigTag.@"anytype".init(),
        .is_noalias = false,
    };

    // @typeInfo(@TypeOf(self.*.<field_name>)).pointer.child
    const dereffed = try ZigTag.deref.create(t.arena, self_param);
    const field_access = try ZigTag.field_access.create(t.arena, .{ .lhs = dereffed, .field_name = field_name });
    const type_of = try ZigTag.typeof.create(t.arena, field_access);
    const type_info = try ZigTag.typeinfo.create(t.arena, type_of);
    const array_info = try ZigTag.field_access.create(t.arena, .{ .lhs = type_info, .field_name = "array" });
    const child_info = try ZigTag.field_access.create(t.arena, .{ .lhs = array_info, .field_name = "child" });

    const return_type = try t.createHelperCallNode(.FlexibleArrayType, &.{ self_type, child_info });

    // return @ptrCast(&self.*.<field_name>);
    const address_of = try ZigTag.address_of.create(t.arena, field_access);
    const aligned = try ZigTag.align_cast.create(t.arena, address_of);
    const casted = try ZigTag.ptr_cast.create(t.arena, aligned);
    const return_stmt = try ZigTag.@"return".create(t.arena, casted);
    const body = try ZigTag.block_single.create(t.arena, return_stmt);

    return ZigTag.func.create(t.arena, .{
        .is_pub = true,
        .is_extern = false,
        .is_export = false,
        .is_inline = false,
        .is_var_args = false,
        .name = member_name,
        .linksection_string = null,
        .explicit_callconv = null,
        .params = fn_params,
        .return_type = return_type,
        .body = body,
        .alignment = null,
    });
}

// =================
// Macro translation
// =================

fn transMacros(t: *Translator) !void {
    var tok_list: std.ArrayList(CToken) = .empty;
    defer tok_list.deinit(t.gpa);

    var pattern_list = try PatternList.init(t.gpa);
    defer pattern_list.deinit(t.gpa);

    for (t.pp.defines.keys(), t.pp.defines.values()) |name, macro| {
        if (macro.isBuiltin()) continue;
        if (t.shouldSkipBuiltinMacro(name, macro)) continue;
        if (t.global_scope.containsNow(name)) {
            continue;
        }

        tok_list.items.len = 0;
        try tok_list.ensureUnusedCapacity(t.gpa, macro.tokens.len);
        for (macro.tokens) |tok| {
            switch (tok.id) {
                .invalid => continue,
                .whitespace => continue,
                .comment => continue,
                .macro_ws => continue,
                else => {},
            }
            tok_list.appendAssumeCapacity(tok);
        }

        if (macro.is_func) {
            const ms: PatternList.MacroSlicer = .{
                .tokens = tok_list.items,
                .source = t.comp.getSource(macro.loc.id).buf,
                .params = @intCast(macro.params.len),
            };
            if (try pattern_list.match(ms)) |impl| {
                const decl = try ZigTag.pub_var_simple.create(t.arena, .{
                    .name = name,
                    .init = try t.createHelperCallNode(impl, null),
                });
                try t.addTopLevelDecl(name, decl);
                continue;
            }
        }

        if (t.checkTranslatableMacro(tok_list.items, macro.params)) |err| {
            switch (err) {
                .undefined_identifier => |ident| try t.failDeclExtra(&t.global_scope.base, macro.loc, name, "unable to translate macro: undefined identifier `{s}`", .{ident}),
                .invalid_arg_usage => |ident| try t.failDeclExtra(&t.global_scope.base, macro.loc, name, "unable to translate macro: untranslatable usage of arg `{s}`", .{ident}),
            }
            continue;
        }

        var macro_translator: MacroTranslator = .{
            .t = t,
            .tokens = tok_list.items,
            .source = t.comp.getSource(macro.loc.id).buf,
            .name = name,
            .macro = macro,
        };

        const res = if (macro.is_func)
            macro_translator.transFnMacro()
        else
            macro_translator.transMacro();
        res catch |err| switch (err) {
            error.ParseError => continue,
            error.OutOfMemory => |e| return e,
        };
    }
}

const MacroTranslateError = union(enum) {
    undefined_identifier: []const u8,
    invalid_arg_usage: []const u8,
};

fn checkTranslatableMacro(t: *const Translator, tokens: []const CToken, params: []const []const u8) ?MacroTranslateError {
    var last_is_type_kw = false;
    var i: usize = 0;
    while (i < tokens.len) : (i += 1) {
        const token = tokens[i];
        switch (token.id) {
            .period, .arrow => i += 1, // skip next token since field identifiers can be unknown
            .keyword_struct, .keyword_union, .keyword_enum => if (!last_is_type_kw) {
                last_is_type_kw = true;
                continue;
            },
            .macro_param, .macro_param_no_expand => {
                if (last_is_type_kw) {
                    return .{ .invalid_arg_usage = params[token.end] };
                }
            },
            .identifier, .extended_identifier => {
                const identifier = t.pp.tokSlice(token);
                if (!t.global_scope.contains(identifier) and !builtins.map.has(identifier)) {
                    return .{ .undefined_identifier = identifier };
                }
            },
            else => {},
        }
        last_is_type_kw = false;
    }
    return null;
}

fn getContainer(t: *Translator, node: ZigNode) ?ZigNode {
    switch (node.tag()) {
        .@"union",
        .@"struct",
        .address_of,
        .bit_not,
        .not,
        .optional_type,
        .negate,
        .negate_wrap,
        .array_type,
        .c_pointer,
        .single_pointer,
        => return node,

        .identifier => {
            const ident = node.castTag(.identifier).?;
            if (t.global_scope.sym_table.get(ident.data)) |value| {
                if (value.castTag(.var_decl)) |var_decl|
                    return t.getContainer(var_decl.data.init.?);
                if (value.castTag(.var_simple) orelse value.castTag(.pub_var_simple)) |var_decl|
                    return t.getContainer(var_decl.data.init);
            }
        },

        .field_access => {
            const field_access = node.castTag(.field_access).?;

            if (t.getContainerTypeOf(field_access.data.lhs)) |ty_node| {
                if (ty_node.castTag(.@"struct") orelse ty_node.castTag(.@"union")) |container| {
                    for (container.data.fields) |field| {
                        if (mem.eql(u8, field.name, field_access.data.field_name)) {
                            return t.getContainer(field.type);
                        }
                    }
                }
            }
        },

        else => {},
    }
    return null;
}

fn getContainerTypeOf(t: *Translator, ref: ZigNode) ?ZigNode {
    if (ref.castTag(.identifier)) |ident| {
        if (t.global_scope.sym_table.get(ident.data)) |value| {
            if (value.castTag(.var_decl)) |var_decl| {
                return t.getContainer(var_decl.data.type);
            }
        }
    } else if (ref.castTag(.field_access)) |field_access| {
        if (t.getContainerTypeOf(field_access.data.lhs)) |ty_node| {
            if (ty_node.castTag(.@"struct") orelse ty_node.castTag(.@"union")) |container| {
                for (container.data.fields) |field| {
                    if (mem.eql(u8, field.name, field_access.data.field_name)) {
                        return t.getContainer(field.type);
                    }
                }
            } else return ty_node;
        }
    }
    return null;
}

pub fn getFnProto(t: *Translator, ref: ZigNode) ?*ast.Payload.Func {
    const init = if (ref.castTag(.var_decl)) |v|
        v.data.init orelse return null
    else if (ref.castTag(.var_simple) orelse ref.castTag(.pub_var_simple)) |v|
        v.data.init
    else if (ref.castTag(.identifier)) |v| ident: {
        // Idents may reference functions directly, if this is the case just
        // return that here (no need to check containers).
        if (t.global_scope.sym_table.get(v.data)) |w| {
            if (w.castTag(.func)) |fn_proto| {
                return fn_proto;
            }
        }
        break :ident ref;
    } else return null;
    if (t.getContainerTypeOf(init)) |ty_node| {
        if (ty_node.castTag(.optional_type)) |prefix| {
            if (prefix.data.castTag(.single_pointer)) |sp| {
                if (sp.data.elem_type.castTag(.func)) |fn_proto| {
                    return fn_proto;
                }
            }
        }
    }
    return null;
}

// ============================================================================
// Phase 4 Idiomatic Helpers: Native Enums, Bitfield Structs, C Stdlib Lifting
// ============================================================================

/// Builds a layout-verified Zig `packed struct(uN)` or mixed `extern struct`
/// (with byte-aligned `_bfN: packed struct(uW)` bitfield storage units) from an
/// `Analysis.BitfieldLayout`. Returns `null` if a regular field's type cannot
/// be translated (causing `transRecordDecl` to fall back to `opaque {}`).
fn buildBitfieldContainer(
    t: *Translator,
    scope: *Scope,
    record_qt: QualType,
    record_ty: Type.Record,
    bf_layout: *const Analysis.BitfieldLayout,
) Error!?ZigNode {
    switch (bf_layout.kind) {
        .pure_packed => {
            const backing_str = try std.fmt.allocPrint(t.arena, "u{d}", .{bf_layout.backing_bits});
            const backing_node = try ZigTag.type.create(t.arena, backing_str);
            const fields = try t.buildPackedFieldList(record_ty, bf_layout.packed_members);
            const container = try t.arena.create(ast.Payload.Container);
            container.* = .{
                .base = .{ .tag = .@"struct" },
                .data = .{
                    .layout = .@"packed",
                    .backing_type = backing_node,
                    .fields = fields,
                    .decls = &.{},
                },
            };
            return ZigNode.initPayload(&container.base);
        },
        .mixed_extern => {
            var fields: std.ArrayList(ast.Payload.Container.Field) = .empty;
            defer fields.deinit(t.gpa);
            try fields.ensureUnusedCapacity(t.gpa, bf_layout.extern_items.len);

            var unnamed_field_count: u32 = 0;
            for (bf_layout.extern_items) |item| {
                switch (item) {
                    .regular_field => |rf| {
                        const field = record_ty.fields[rf.field_index];
                        var field_name = field.name.lookup(t.comp);
                        if (field.name_tok == 0) {
                            field_name = try std.fmt.allocPrint(t.arena, "unnamed_{d}", .{unnamed_field_count});
                            unnamed_field_count += 1;
                            try t.anonymous_record_field_names.put(t.gpa, .{
                                .parent = record_qt,
                                .field = field.qt,
                            }, field_name);
                        }

                        const refined_kind: Analysis.PtrKind = if (t.tu_info) |*tu|
                            tu.getFieldKind(record_qt.unqualified(), rf.field_index)
                        else
                            .c_ptr;
                        const field_type = (if (refined_kind != .c_ptr)
                            t.transPointerTypeWithKind(scope, field.qt, refined_kind, field.name_tok)
                        else
                            t.transType(scope, field.qt, field.name_tok)) catch |err| switch (err) {
                            error.UnsupportedType => return null,
                            error.OutOfMemory => |e| return e,
                        };
                        if (t.typeWasDemotedToOpaque(field.qt)) return null;

                        const default_value = if (t.default_init)
                            try t.createZeroValueNode(field.qt, field_type, .no_as)
                        else
                            null;
                        const rf_cm: Comments.ExtractedComment = if (t.idiomatic and field.name_tok != 0)
                            try t.comments.extractLeading(t.arena, t.gpa, t.comp, t.tree, field.name_tok, true)
                        else
                            .{};
                        fields.appendAssumeCapacity(.{
                            .name = field_name,
                            .type = field_type,
                            .alignment = rf.align_override,
                            .default_value = default_value,
                            .comment = rf_cm.regular,
                            .doc_comment = rf_cm.doc,
                        });
                    },
                    .bitfield_group => |bg| {
                        const backing_str = try std.fmt.allocPrint(t.arena, "u{d}", .{bg.backing_bits});
                        const backing_node = try ZigTag.type.create(t.arena, backing_str);
                        const members = bf_layout.packed_members[bg.members_start .. bg.members_start + bg.members_len];
                        const packed_fields = try t.buildPackedFieldList(record_ty, members);
                        const sub_container = try t.arena.create(ast.Payload.Container);
                        sub_container.* = .{
                            .base = .{ .tag = .@"struct" },
                            .data = .{
                                .layout = .@"packed",
                                .backing_type = backing_node,
                                .fields = packed_fields,
                                .decls = &.{},
                            },
                        };
                        const group_name = try std.fmt.allocPrint(t.arena, "_bf{d}", .{bg.group_idx});
                        const default_val: ?ZigNode = if (t.default_init)
                            try ZigTag.container_init_dot.create(t.arena, &.{})
                        else
                            null;
                        fields.appendAssumeCapacity(.{
                            .name = group_name,
                            .type = ZigNode.initPayload(&sub_container.base),
                            .alignment = bg.align_override,
                            .default_value = default_val,
                        });
                    },
                    .pad_bytes => |pb| {
                        const pad_name = try std.fmt.allocPrint(t.arena, "_pad_bytes{d}", .{pb.pad_idx});
                        const u8_ty = try ZigTag.type.create(t.arena, "u8");
                        const pad_ty = try ZigTag.array_type.create(t.arena, .{
                            .len = pb.byte_len,
                            .elem_type = u8_ty,
                        });
                        const pad_default = try ZigTag.array_filler.create(t.arena, .{
                            .type = u8_ty,
                            .filler = ZigTag.zero_literal.init(),
                            .count = pb.byte_len,
                        });
                        fields.appendAssumeCapacity(.{
                            .name = pad_name,
                            .type = pad_ty,
                            .alignment = null,
                            .default_value = pad_default,
                        });
                    },
                }
            }

            const container = try t.arena.create(ast.Payload.Container);
            container.* = .{
                .base = .{ .tag = .@"struct" },
                .data = .{
                    .layout = .@"extern",
                    .fields = try t.arena.dupe(ast.Payload.Container.Field, fields.items),
                    .decls = &.{},
                },
            };
            return ZigNode.initPayload(&container.base);
        },
    }
}

fn buildPackedFieldList(
    t: *Translator,
    record_ty: Type.Record,
    members: []const Analysis.BitfieldLayout.PackedMember,
) Error![]ast.Payload.Container.Field {
    const out = try t.arena.alloc(ast.Payload.Container.Field, members.len);
    var pad_idx: u32 = 0;
    for (members, out) |m, *dst| {
        const ty_str = try std.fmt.allocPrint(t.arena, "{c}{d}", .{
            @as(u8, if (m.is_signed) 'i' else 'u'),
            m.bit_width,
        });
        const ty_node = try ZigTag.type.create(t.arena, ty_str);
        if (m.field_index) |fi| {
            const rf = record_ty.fields[fi];
            const pf_cm: Comments.ExtractedComment = if (t.idiomatic and rf.name_tok != 0)
                try t.comments.extractLeading(t.arena, t.gpa, t.comp, t.tree, rf.name_tok, true)
            else
                .{};
            dst.* = .{
                .name = rf.name.lookup(t.comp),
                .type = ty_node,
                .alignment = null,
                .default_value = if (t.default_init) ZigTag.zero_literal.init() else null,
                .comment = pf_cm.regular,
                .doc_comment = pf_cm.doc,
            };
        } else {
            // Skip any `_padN` index that collides with an existing C field name.
            var pad_buf: [32]u8 = undefined;
            const free_idx = blk_pad: while (true) {
                const cand = pad_idx;
                pad_idx += 1;
                const cand_name = std.fmt.bufPrint(&pad_buf, "_pad{d}", .{cand}) catch continue;
                var collides = false;
                for (record_ty.fields) |rf| {
                    if (rf.name_tok != 0 and mem.eql(u8, rf.name.lookup(t.comp), cand_name)) {
                        collides = true;
                        break;
                    }
                }
                if (!collides) break :blk_pad cand;
            };
            const pad_name = try std.fmt.allocPrint(t.arena, "_pad{d}", .{free_idx});
            // Always zero-default explicit padding fields so struct literals omit them safely.
            dst.* = .{
                .name = pad_name,
                .type = ty_node,
                .alignment = null,
                .default_value = ZigTag.zero_literal.init(),
            };
        }
    }
    return out;
}

const MemberBitfieldInfo = struct {
    info: Analysis.BitfieldLayout.FieldAccessInfo,
    field_qt: QualType,
};

fn getMemberBitfieldInfo(t: *const Translator, expr: Node.Index) ?MemberBitfieldInfo {
    const tu = if (t.tu_info) |*info| info else return null;
    var cur = expr;
    while (cur.get(t.tree) == .paren_expr) cur = cur.get(t.tree).paren_expr.operand;
    const base_qt, const member_index = switch (cur.get(t.tree)) {
        .member_access_expr => |ma| .{ ma.base.qt(t.tree), ma.member_index },
        .member_access_ptr_expr => |ma| .{ ma.base.qt(t.tree).childType(t.comp), ma.member_index },
        else => return null,
    };
    const bf_layout = tu.getBitfieldLayout(t.comp, base_qt) orelse return null;
    const fi = bf_layout.field_info[member_index];
    if (!fi.is_bitfield) return null;
    const rec = base_qt.getRecord(t.comp) orelse return null;
    return .{
        .info = fi,
        .field_qt = rec.fields[member_index].qt,
    };
}

/// Returns true if `expr` (peeling parens, implicit `no_op`, and `lval_to_rval`)
/// directly reads a layout-verified bitfield member. Used by `typeof(r->bf)` and
/// comma expressions `(a, r->bf)` so Zig sees the C declared type rather than
/// the narrow packed integer type (`u5`).
fn isBitfieldReadExpr(t: *const Translator, expr: Node.Index) bool {
    var cur = expr;
    while (true) {
        switch (cur.get(t.tree)) {
            .paren_expr => |p| cur = p.operand,
            .cast => |c| if (c.kind == .lval_to_rval or c.kind == .int_cast or (c.implicit and c.kind == .no_op)) {
                cur = c.operand;
            } else return false,
            else => return t.getMemberBitfieldInfo(cur) != null,
        }
    }
}

/// Translates `r->bf = rhs` (both unused statement and value-used expression)
/// with exact C bitfield truncation semantics into a Zig `u<W>` / `i<W>` field.
fn transBitfieldAssignExpr(
    t: *Translator,
    scope: *Scope,
    bin: Node.Binary,
    bf: MemberBitfieldInfo,
    used: ResultUsed,
) TransError!ZigNode {
    if (used == .unused) {
        const lhs = try t.transExpr(scope, bin.lhs, .used);
        const rhs = try t.transBitfieldRhs(scope, bin.rhs, bf, false);
        t.markLvalueMutated(scope, bin.lhs);
        return t.createBinOpNode(.assign, lhs, rhs);
    }

    var block_scope = try Scope.Block.init(t, scope, true);
    defer block_scope.deinit();

    const tmp = try block_scope.reserveMangledName("tmp");
    const rhs_typed = try t.transBitfieldRhs(&block_scope.base, bin.rhs, bf, true);
    const tmp_decl = try ZigTag.var_simple.create(t.arena, .{
        .name = tmp,
        .init = rhs_typed,
    });
    try block_scope.statements.append(t.gpa, tmp_decl);

    const lhs = try t.transExpr(&block_scope.base, bin.lhs, .used);
    const tmp_ident = try ZigTag.identifier.create(t.arena, tmp);
    const assign = try t.createBinOpNode(.assign, lhs, tmp_ident);
    try block_scope.statements.append(t.gpa, assign);

    const result_val = if (bf.info.is_bool)
        try ZigTag.not_equal.create(t.arena, .{ .lhs = tmp_ident, .rhs = ZigTag.zero_literal.init() })
    else if (bf.info.bit_width < bf.field_qt.bitSizeof(t.comp))
        try t.createAsNode(try t.transType(&block_scope.base, bf.field_qt, bin.op_tok), tmp_ident)
    else
        tmp_ident;
    const break_node = try ZigTag.break_val.create(t.arena, .{
        .label = block_scope.label,
        .val = result_val,
    });
    try block_scope.statements.append(t.gpa, break_node);

    t.markLvalueMutated(scope, bin.lhs);
    return block_scope.complete();
}

/// Extracts the low 64 two's-complement bits of a compile-time constant
/// integer expression (including unary `-literal` outside C constant contexts).
fn constIntLow64(t: *const Translator, expr: Node.Index) Error!?u64 {
    if (try t.constIntValue(expr)) |val| {
        var space: aro.Interner.Tag.Int.BigIntSpace = undefined;
        const big = t.comp.interner.get(val.ref()).toBigInt(&space);
        var mag: u64 = 0;
        if (big.limbs.len > 0) mag = @truncate(big.limbs[0]);
        return if (big.positive) mag else (0 -% mag);
    }
    var cur = expr;
    while (true) {
        switch (cur.get(t.tree)) {
            .paren_expr => |p| cur = p.operand,
            .cast => |c| if (c.implicit and (c.kind == .no_op or c.kind == .lval_to_rval or c.kind == .int_cast)) {
                cur = c.operand;
            } else return null,
            .negate_expr => |un| {
                const inner = (try t.constIntLow64(un.operand)) orelse return null;
                return 0 -% inner;
            },
            .plus_expr => |un| cur = un.operand,
            else => return null,
        }
    }
}

/// Converts a C RHS expression to the exact Zig bitfield type (`u<W>` / `i<W>`),
/// emitting clean comptime literals when in-range, comptime-truncated literals
/// when out-of-range, and `@truncate` (with `@bitCast` if signedness differs)
/// for runtime values.
fn transBitfieldRhs(
    t: *Translator,
    scope: *Scope,
    rhs_expr: Node.Index,
    bf: MemberBitfieldInfo,
    force_typed: bool,
) TransError!ZigNode {
    const bf_ty_str = try std.fmt.allocPrint(t.arena, "{c}{d}", .{
        @as(u8, if (bf.info.is_signed) 'i' else 'u'),
        bf.info.bit_width,
    });
    const bf_ty_node = try ZigTag.type.create(t.arena, bf_ty_str);

    if (rhs_expr.get(t.tree) == .default_init_expr) {
        const zero = ZigTag.zero_literal.init();
        return if (force_typed) try t.createAsNode(bf_ty_node, zero) else zero;
    }

    if (bf.info.is_bool) {
        const b_node = try t.transBoolExpr(scope, rhs_expr);
        const u1_node = try ZigTag.int_from_bool.create(t.arena, b_node);
        return if (force_typed) try t.createAsNode(bf_ty_node, u1_node) else u1_node;
    }

    // Handle comptime-known integer constants (including `-3`) cleanly without `@truncate`.
    if (try t.constIntLow64(rhs_expr)) |signed_bits| {
        const w: u7 = @intCast(bf.info.bit_width);
        const mask: u64 = if (w == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(w)) - 1;
        const low_bits: u64 = signed_bits & mask;
        const lit_node = if (bf.info.is_signed) blk_s: {
            const sign_bit: u64 = @as(u64, 1) << @intCast(w - 1);
            if ((low_bits & sign_bit) != 0) {
                const neg_mag: u64 = if (w == 64)
                    (0 -% low_bits)
                else
                    ((@as(u64, 1) << @intCast(w)) - low_bits);
                const pos_lit = try t.createNumberNode(neg_mag);
                break :blk_s try ZigTag.negate.create(t.arena, pos_lit);
            }
            break :blk_s try t.createNumberNode(low_bits);
        } else try t.createNumberNode(low_bits);
        return if (force_typed) try t.createAsNode(bf_ty_node, lit_node) else lit_node;
    }

    // Runtime expression: translate operand, handle signedness + width truncation.
    const rhs_qt = rhs_expr.qt(t.tree);
    var rhs_node = try t.transExpr(scope, rhs_expr, .used);
    if (rhs_node.isBoolRes()) {
        const u1_node = try ZigTag.int_from_bool.create(t.arena, rhs_node);
        if (!bf.info.is_signed) {
            return if (force_typed) try t.createAsNode(bf_ty_node, u1_node) else u1_node;
        }
        if (bf.info.bit_width == 1) {
            return try t.createAsNode(bf_ty_node, try ZigTag.bit_cast.create(t.arena, u1_node));
        }
        return try t.createAsNode(bf_ty_node, u1_node);
    }

    const rhs_bits = rhs_qt.bitSizeof(t.comp);
    const rhs_signed = t.signedness(rhs_qt) == .signed;
    if (rhs_signed != bf.info.is_signed) {
        const matched_ty = try t.transTypeIntWidthOf(rhs_qt, bf.info.is_signed);
        rhs_node = try t.createAsNode(matched_ty, try ZigTag.bit_cast.create(t.arena, rhs_node));
    }

    if (rhs_bits > bf.info.bit_width) {
        const trunc = try ZigTag.truncate.create(t.arena, rhs_node);
        return if (force_typed) try t.createAsNode(bf_ty_node, trunc) else trunc;
    }
    if (force_typed) {
        return try t.createAsNode(bf_ty_node, rhs_node);
    }
    return rhs_node;
}

/// Translates a C struct initializer (`{ ... }` or designated `{ .f = ... }`)
/// for a layout-verified bitfield struct into either a flat `packed struct`
/// literal (Case A) or a nested `extern struct` literal grouping bitfield runs
/// under their synthesized `._bfN = .{ ... }` sub-literals (Case B).
fn transBitfieldStructInit(
    t: *Translator,
    scope: *Scope,
    struct_type: ZigNode,
    record_qt: QualType,
    record_ty: Type.Record,
    items: []const Node.Index,
    bf_layout: *const Analysis.BitfieldLayout,
) TransError!ZigNode {
    switch (bf_layout.kind) {
        .pure_packed => {
            var inits: std.ArrayList(ast.Payload.ContainerInit.Initializer) = .empty;
            defer inits.deinit(t.gpa);
            for (bf_layout.packed_members) |m| {
                const fi = m.field_index orelse continue;
                const rf = record_ty.fields[fi];
                const bf_info: MemberBitfieldInfo = .{
                    .info = bf_layout.field_info[fi],
                    .field_qt = rf.qt,
                };
                const val = if (bf_info.info.is_bitfield)
                    try t.transBitfieldRhs(scope, items[fi], bf_info, false)
                else
                    try t.transInitializerExpr(scope, items[fi], rf.qt);
                try inits.append(t.gpa, .{
                    .name = rf.name.lookup(t.comp),
                    .value = val,
                });
            }
            return ZigTag.container_init.create(t.arena, .{
                .lhs = struct_type,
                .inits = try t.arena.dupe(ast.Payload.ContainerInit.Initializer, inits.items),
            });
        },
        .mixed_extern => {
            var inits: std.ArrayList(ast.Payload.ContainerInit.Initializer) = .empty;
            defer inits.deinit(t.gpa);
            for (bf_layout.extern_items) |item| {
                switch (item) {
                    .regular_field => |rf| {
                        const field = record_ty.fields[rf.field_index];
                        const field_name = if (field.name_tok == 0) t.anonymous_record_field_names.get(.{
                            .parent = record_qt,
                            .field = field.qt,
                        }) orelse field.name.lookup(t.comp) else field.name.lookup(t.comp);
                        try inits.append(t.gpa, .{
                            .name = field_name,
                            .value = try t.transInitializerExpr(scope, items[rf.field_index], field.qt),
                        });
                    },
                    .bitfield_group => |bg| {
                        const members = bf_layout.packed_members[bg.members_start .. bg.members_start + bg.members_len];
                        var sub_inits: std.ArrayList(ast.Payload.ContainerInitDot.Initializer) = .empty;
                        defer sub_inits.deinit(t.gpa);
                        for (members) |m| {
                            const fi = m.field_index orelse continue;
                            const rf = record_ty.fields[fi];
                            const bf_info: MemberBitfieldInfo = .{
                                .info = bf_layout.field_info[fi],
                                .field_qt = rf.qt,
                            };
                            const val = try t.transBitfieldRhs(scope, items[fi], bf_info, false);
                            try sub_inits.append(t.gpa, .{
                                .name = rf.name.lookup(t.comp),
                                .value = val,
                            });
                        }
                        const group_name = try std.fmt.allocPrint(t.arena, "_bf{d}", .{bg.group_idx});
                        const dot_init = try ZigTag.container_init_dot.create(
                            t.arena,
                            try t.arena.dupe(ast.Payload.ContainerInitDot.Initializer, sub_inits.items),
                        );
                        try inits.append(t.gpa, .{
                            .name = group_name,
                            .value = dot_init,
                        });
                    },
                    .pad_bytes => {},
                }
            }
            return ZigTag.container_init.create(t.arena, .{
                .lhs = struct_type,
                .inits = try t.arena.dupe(ast.Payload.ContainerInit.Initializer, inits.items),
            });
        },
    }
}

/// Extracts the normalized `enum_qt` index of a promoted native Zig enum from
/// `expr`, unwrapping parens, implicit `lval_to_rval` / `no_op`, and C's
/// implicit `Enum <-> int` promotion casts.
fn extractNativeEnumIdx(t: *const Translator, expr: Node.Index) ?u32 {
    const tu = if (t.tu_info) |*info| info else return null;
    var cur = expr;
    while (true) {
        switch (cur.get(t.tree)) {
            .paren_expr => |p| cur = p.operand,
            .generic_expr => |g| cur = g.chosen,
            .generic_association_expr => |g| cur = g.expr,
            .generic_default_expr => |g| cur = g.expr,
            .cast => |c| switch (c.kind) {
                .lval_to_rval => cur = c.operand,
                .no_op => if (c.implicit) {
                    cur = c.operand;
                } else return null,
                .int_cast => if (c.implicit) {
                    if (tu.getNativeEnum(t.comp, c.operand.qt(t.tree)) != null) {
                        return @backingInt(c.operand.qt(t.tree).base(t.comp).qt.unqualified()._index);
                    }
                    if (tu.getNativeEnum(t.comp, c.qt) != null) {
                        cur = c.operand;
                        continue;
                    }
                    return null;
                } else return null,
                else => return null,
            },
            .enumeration_ref => |er| {
                const efv = tu.getNativeEnumForField(er.decl) orelse return null;
                return efv.enum_qt_idx;
            },
            else => {
                const qt = cur.qt(t.tree);
                if (tu.getNativeEnum(t.comp, qt) != null) {
                    return @backingInt(qt.base(t.comp).qt.unqualified()._index);
                }
                return null;
            },
        }
    }
}

/// Translates an expression yielding promoted native Zig enum `enum_idx`,
/// peeling C's implicit `Enum <-> int` promotion casts inside conditionals,
/// commas, and comparisons so Zig receives clean `.variant` literals and
/// typed `Status` values without invalid `@as(c_int, st)` casts.
fn transNativeEnumExpr(
    t: *Translator,
    scope: *Scope,
    expr: Node.Index,
    enum_idx: u32,
    suppress_as: SuppressCast,
) TransError!ZigNode {
    const tu = &t.tu_info.?;
    const ne = tu.getNativeEnumByIdx(enum_idx).?;
    const inner: ZigNode = switch (expr.get(t.tree)) {
        .paren_expr => |p| return t.transNativeEnumExpr(scope, p.operand, enum_idx, suppress_as),
        .generic_expr => |g| return t.transNativeEnumExpr(scope, g.chosen, enum_idx, suppress_as),
        .generic_association_expr => |g| return t.transNativeEnumExpr(scope, g.expr, enum_idx, suppress_as),
        .generic_default_expr => |g| return t.transNativeEnumExpr(scope, g.expr, enum_idx, suppress_as),
        .cast => |c| switch (c.kind) {
            .lval_to_rval => return t.transNativeEnumExpr(scope, c.operand, enum_idx, suppress_as),
            .no_op => if (c.implicit) return t.transNativeEnumExpr(scope, c.operand, enum_idx, suppress_as) else try t.transExpr(scope, expr, .used),
            .int_cast => if (c.implicit) return t.transNativeEnumExpr(scope, c.operand, enum_idx, suppress_as) else try t.transExpr(scope, expr, .used),
            else => try t.transExpr(scope, expr, .used),
        },
        .enumeration_ref => |er| blk_er: {
            const efv = tu.getNativeEnumForField(er.decl).?;
            break :blk_er try ZigTag.enum_literal.create(t.arena, try t.arena.dupe(u8, efv.variant_name));
        },
        .cond_expr => |ce| blk_ce: {
            const cond_node = try t.transBoolExpr(scope, ce.cond);
            const then_node = try t.transNativeEnumExpr(scope, ce.then_expr, enum_idx, .no_as);
            const else_node = try t.transNativeEnumExpr(scope, ce.else_expr, enum_idx, .no_as);
            break :blk_ce try ZigTag.@"if".create(t.arena, .{
                .cond = cond_node,
                .then = then_node,
                .@"else" = else_node,
            });
        },
        .builtin_choose_expr => |ce| blk_bce: {
            if (try t.constIntValue(ce.cond)) |val| {
                const chosen = if (val.isZero(t.comp)) ce.else_expr else ce.then_expr;
                return t.transNativeEnumExpr(scope, chosen, enum_idx, suppress_as);
            }
            const cond_node = try t.transBoolExpr(scope, ce.cond);
            const then_node = try t.transNativeEnumExpr(scope, ce.then_expr, enum_idx, .no_as);
            const else_node = try t.transNativeEnumExpr(scope, ce.else_expr, enum_idx, .no_as);
            break :blk_bce try ZigTag.@"if".create(t.arena, .{
                .cond = cond_node,
                .then = then_node,
                .@"else" = else_node,
            });
        },
        .comma_expr => |b| {
            var block_scope = try Scope.Block.init(t, scope, true);
            defer block_scope.deinit();
            const lhs_stmt = try t.transExpr(&block_scope.base, b.lhs, .unused);
            try block_scope.statements.append(t.gpa, lhs_stmt);
            const rhs_val = try t.transNativeEnumExpr(&block_scope.base, b.rhs, enum_idx, suppress_as);
            const brk = try ZigTag.break_val.create(t.arena, .{
                .label = block_scope.label,
                .val = rhs_val,
            });
            try block_scope.statements.append(t.gpa, brk);
            return block_scope.complete();
        },
        else => try t.transExpr(scope, expr, .used),
    };

    if (suppress_as == .with_as and (inner.tag() == .enum_literal or inner.tag() == .@"if")) {
        const enum_ty_node = try t.transType(scope, ne.enum_qt, expr.tok(t.tree));
        return t.createAsNode(enum_ty_node, inner);
    }
    return inner;
}

/// Returns true if emitting top-level `const std = @import("std");` would
/// collide with or be shadowed by a C declaration/macro/local named `std`.
fn isStdNameShadowed(t: *const Translator, scope: *Scope) bool {
    if (t.tu_info) |*tu| {
        if (tu.has_std_identifier) return true;
    }
    return scope.contains("std");
}

/// Returns true iff `expr` is a side-effect-free, non-volatile simple integer
/// expression (literal or plain non-volatile variable/param/enumerator) that
/// can safely be referenced more than once without changing evaluation semantics.
fn isPureSimpleLenExpr(t: *const Translator, expr: Node.Index) bool {
    var cur = expr;
    while (true) {
        if (cur.qt(t.tree).@"volatile") return false;
        switch (cur.get(t.tree)) {
            .paren_expr => |p| cur = p.operand,
            .cast => |c| if (c.kind == .lval_to_rval or (c.implicit and (c.kind == .no_op or c.kind == .int_cast))) {
                cur = c.operand;
            } else return false,
            .int_literal, .enumeration_ref => return true,
            .decl_ref_expr => |dr| {
                return switch (dr.decl.get(t.tree)) {
                    .variable => |v| !v.qt.@"volatile",
                    .param => |p| !p.qt.@"volatile",
                    else => false,
                };
            },
            else => return false,
        }
    }
}

/// Returns true iff `expr` is a side-effect-free, non-volatile pointer/array/string
/// expression that can safely be evaluated inside a conditional `if (n != 0)` guard.
fn isPureSimplePtrExpr(t: *const Translator, expr: Node.Index) bool {
    var cur = expr;
    while (true) {
        if (cur.qt(t.tree).@"volatile") return false;
        switch (cur.get(t.tree)) {
            .paren_expr => |p| cur = p.operand,
            .cast => |c| if (c.kind == .lval_to_rval or c.kind == .array_to_pointer or
                (c.implicit and (c.kind == .no_op or c.kind == .bitcast)))
            {
                cur = c.operand;
            } else return false,
            .string_literal_expr => return true,
            .decl_ref_expr => |dr| {
                return switch (dr.decl.get(t.tree)) {
                    .variable => |v| !v.qt.@"volatile",
                    .param => |p| !p.qt.@"volatile",
                    else => false,
                };
            },
            else => return false,
        }
    }
}

/// Returns true if `(ptr_expr, len_expr)` is a direct paired-slice parameter
/// `(slice_ptr, slice_len_omitted)` where slicing collapses to `ptr` itself.
fn isPairedSliceShortcut(t: *const Translator, ptr_expr: Node.Index, len_expr: Node.Index) bool {
    const tu = if (t.tu_info) |*info| info else return false;
    const p_dr = t.unwrapDirectDeclRef(ptr_expr) orelse return false;
    if (tu.getParamKindByNode(p_dr.decl) != .slice_ptr) return false;
    const len_dr = t.unwrapDirectDeclRef(len_expr) orelse return false;
    return tu.getSlicePtrParamForLen(len_dr.decl) == p_dr.decl;
}

fn makeStdlibSlice(t: *Translator, base_node: ZigNode, is_opt: bool, len_node: ZigNode) Error!ZigNode {
    const slice_base = if (is_opt)
        try ZigTag.unwrap.create(t.arena, base_node)
    else
        base_node;
    return ZigTag.slice_expr.create(t.arena, .{
        .lhs = slice_base,
        .start = null,
        .end = len_node,
    });
}

/// Creates an explicitly typed local `const <name>: <ty_name> = <init_node>;`
/// declaration. Used for hoisted `usize` lengths so result-location-sensitive
/// initializers (`@intCast`, `@bitCast`, literals) always have a known result type.
fn createTypedConstDecl(
    t: *Translator,
    name: []const u8,
    ty_name: []const u8,
    init_node: ZigNode,
) TransError!ZigNode {
    return ZigTag.var_decl.create(t.arena, .{
        .is_pub = false,
        .is_const = true,
        .is_extern = false,
        .is_export = false,
        .is_threadlocal = false,
        .linksection_string = null,
        .alignment = null,
        .name = name,
        .type = try ZigTag.type.create(t.arena, ty_name),
        .init = init_node,
    });
}

/// Translates a C integer expression into a Zig `usize`-compatible expression
/// for clean array indexing (`arr[idx]`) and slice lengths (`ptr[0..len]`).
///
/// Why this avoids `transExprCoercing` on arbitrary casts: `transExprCoercing`
/// strips `@as(DestT, ...)` assuming the enclosing result location has type
/// `DestT`. When `DestT` is 32-bit `c_uint` (e.g. `(unsigned int)(CONST + 1)`)
/// and the enclosing slot expects 64-bit `usize`, stripping `@as(c_uint, ...)`
/// exposes naked `@bitCast(@as(c_int, ...))` and causes a 32->64 bit mismatch
/// (or an untyped `@bitCast` inside hoisted `const len = ...`). Instead, only
/// value-preserving literals / enum refs are translated with `.no_as`, and
/// constant-verified `.int_cast` wrappers are peeled before emitting `@intCast`.
fn transUsizeIndexOrLen(
    t: *Translator,
    scope: *Scope,
    expr: Node.Index,
    force_usize_as: bool,
) TransError!ZigNode {
    const expr_qt = expr.qt(t.tree);
    if (expr_qt.base(t.comp).type == .bool) {
        const b_node = try t.transExpr(scope, expr, .used);
        const u1_node = try ZigTag.int_from_bool.create(t.arena, b_node);
        return if (force_usize_as)
            t.createAsNode(try ZigTag.type.create(t.arena, "usize"), u1_node)
        else
            u1_node;
    }

    const ptr_bits = t.comp.target.ptrBitWidth();
    const max_usize_u64: u64 = if (ptr_bits >= 64)
        std.math.maxInt(u64)
    else
        (@as(u64, 1) << @intCast(ptr_bits)) - 1;

    // Peel parens, no-op/lval casts, and value-preserving `.int_cast` wrappers
    // around compile-time non-negative constants that fit in `usize`.
    if (try t.constIntValue(expr)) |val| {
        if (t.nonNegativeConstU64(val)) |u_val| {
            if (u_val <= max_usize_u64) {
                var unwrapped = expr;
                while (true) {
                    switch (unwrapped.get(t.tree)) {
                        .paren_expr => |p| unwrapped = p.operand,
                        .cast => |c| switch (c.kind) {
                            .no_op, .lval_to_rval => unwrapped = c.operand,
                            .int_cast => {
                                const inner_val = (try t.constIntValue(c.operand)) orelse break;
                                const inner_u = t.nonNegativeConstU64(inner_val) orelse break;
                                if (inner_u == u_val) {
                                    unwrapped = c.operand;
                                } else break;
                            },
                            else => break,
                        },
                        else => break,
                    }
                }
                switch (unwrapped.get(t.tree)) {
                    .int_literal, .char_literal, .enumeration_ref => {
                        const lit_node = try t.transExprCoercing(scope, unwrapped, .used);
                        if (lit_node.isBoolRes()) {
                            return ZigTag.int_from_bool.create(t.arena, lit_node);
                        }
                        return lit_node;
                    },
                    else => {
                        const inner_node = try t.transExpr(scope, unwrapped, .used);
                        if (inner_node.isBoolRes()) {
                            return ZigTag.int_from_bool.create(t.arena, inner_node);
                        }
                        const unwrapped_qt = unwrapped.qt(t.tree);
                        if (force_usize_as) {
                            if (Analysis.isLiterallyUsizeQt(t.comp, unwrapped_qt)) return inner_node;
                            const ic = try ZigTag.int_cast.create(t.arena, inner_node);
                            return t.createAsNode(try ZigTag.type.create(t.arena, "usize"), ic);
                        }
                        if (t.signedness(unwrapped_qt) == .unsigned and unwrapped_qt.bitSizeof(t.comp) <= ptr_bits) {
                            return inner_node;
                        }
                        return ZigTag.int_cast.create(t.arena, inner_node);
                    },
                }
            }
        }
    }

    const raw = try t.transExpr(scope, expr, .used);
    if (raw.isBoolRes()) {
        return ZigTag.int_from_bool.create(t.arena, raw);
    }
    if (force_usize_as) {
        if (Analysis.isLiterallyUsizeQt(t.comp, expr_qt)) {
            return raw;
        }
        const int_cast = try ZigTag.int_cast.create(t.arena, raw);
        return t.createAsNode(try ZigTag.type.create(t.arena, "usize"), int_cast);
    }
    if (t.signedness(expr_qt) == .unsigned and expr_qt.bitSizeof(t.comp) <= ptr_bits) {
        return raw;
    }
    return ZigTag.int_cast.create(t.arena, raw);
}

/// Translates a C length expression into a clean Zig `usize` node for slicing
/// (`ptr[0..len]`), omitting `@intCast` for `size_t` / `usize` and in-range
/// non-negative integer literals.
fn transStdlibLenNode(t: *Translator, scope: *Scope, len_expr: Node.Index) TransError!ZigNode {
    return t.transUsizeIndexOrLen(scope, len_expr, true);
}

/// Translates a liftable C stdlib byte-pointer argument into a Zig slice
/// (`dst[0..n]`, `src`, or `dst.?[0..n]`). Returns `null` if the pointer is a
/// single-item pointer (`*u8` / `?*u8`) which cannot be sliced in Zig.
fn transStdlibSliceArg(
    t: *Translator,
    scope: *Scope,
    ptr_expr: Node.Index,
    len_expr: Node.Index,
    len_node: ZigNode,
    is_dst: bool,
) TransError!?struct { slice: ZigNode, is_opt: bool } {
    const pk = t.getExprPtrKind(ptr_expr);
    if (pk == .single_ptr or pk == .opt_single_ptr) return null;

    // 1. Direct slice-pair shortcut: when `ptr_expr` is a `.slice_ptr` param
    //    and `len_expr` is its absorbed length param, emit `src` directly.
    if (t.tu_info) |*tu| {
        if (t.unwrapDirectDeclRef(ptr_expr)) |p_dr| {
            if (tu.getParamKindByNode(p_dr.decl) == .slice_ptr) {
                if (t.unwrapDirectDeclRef(len_expr)) |len_dr| {
                    if (tu.getSlicePtrParamForLen(len_dr.decl) == p_dr.decl) {
                        return .{
                            .slice = try t.transDeclRefExpr(scope, p_dr),
                            .is_opt = false,
                        };
                    }
                }
            }
        }
    }

    // 2. Unwrap fixed-size array decay (`arr` -> `arr[0..n]`).
    var p_cur = ptr_expr;
    while (true) {
        switch (p_cur.get(t.tree)) {
            .paren_expr => |p| p_cur = p.operand,
            .cast => |c| if (c.kind == .no_op and c.implicit) {
                p_cur = c.operand;
            } else break,
            else => break,
        }
    }
    const base_node = if (p_cur.get(t.tree) == .cast and p_cur.get(t.tree).cast.kind == .array_to_pointer and
        !t.isStringLiteralExpr(p_cur.get(t.tree).cast.operand) and
        t.effectiveArrayLen(p_cur.get(t.tree).cast.operand) != null)
    blk: {
        const arr_expr = p_cur.get(t.tree).cast.operand;
        const arr_node = try t.transExpr(scope, arr_expr, .used);
        if (is_dst) t.markLvalueMutated(scope, arr_expr);
        break :blk arr_node;
    } else try t.transExpr(scope, ptr_expr, .used);

    const is_opt = pk == .opt_many_ptr or pk == .opt_slice_ptr;
    const slice_base = if (is_opt)
        try ZigTag.unwrap.create(t.arena, base_node)
    else
        base_node;
    const slice_node = try ZigTag.slice_expr.create(t.arena, .{
        .lhs = slice_base,
        .start = null,
        .end = len_node,
    });
    return .{ .slice = slice_node, .is_opt = is_opt };
}

/// Unwraps an implicit widening `.int_cast` (plus parens / implicit `.no_op`)
/// from an unsigned 8-bit integer (`u8`, excluding `bool` and native enums) to
/// `memset`'s `int` parameter, returning the inner `u8` expression so `@memset`
/// emits plain `byte` without `@truncate(@as(c_uint, @bitCast(@as(c_int, byte))))`.
fn unwrapImplicitU8Widen(t: *Translator, expr: Node.Index) ?Node.Index {
    var cur = expr;
    while (true) {
        switch (cur.get(t.tree)) {
            .paren_expr => |p| cur = p.operand,
            .cast => |c| switch (c.kind) {
                .no_op => if (c.implicit) {
                    cur = c.operand;
                } else return null,
                .int_cast => {
                    if (!c.implicit) return null;
                    if (c.qt.bitSizeof(t.comp) < 8) return null;
                    const orig_qt = c.operand.qt(t.tree);
                    if (!orig_qt.isInt(t.comp) or orig_qt.is(t.comp, .bool)) return null;
                    if (t.tu_info) |*tu| {
                        if (tu.getNativeEnum(t.comp, orig_qt) != null) return null;
                    }
                    if (t.signedness(orig_qt) == .unsigned and orig_qt.bitSizeof(t.comp) == 8) {
                        return c.operand;
                    }
                    return null;
                },
                else => return null,
            },
            else => return null,
        }
    }
}

/// Converts the `int c` fill byte of `memset(dst, c, n)` to a Zig `u8` value
/// matching C's `(unsigned char)c` modular truncation (including negative values
/// such as `-1` -> `0xff` without `@intCast` runtime panics).
fn transMemsetByteValue(t: *Translator, scope: *Scope, c_expr: Node.Index) TransError!ZigNode {
    if (try t.constIntLow64(c_expr)) |signed_bits| {
        const byte_val: u8 = @truncate(signed_bits);
        return t.createNumberNode(byte_val);
    }

    if (t.unwrapImplicitU8Widen(c_expr)) |u8_expr| {
        const u8_node = try t.transExpr(scope, u8_expr, .used);
        if (!u8_node.isBoolRes()) return u8_node;
    }

    const c_node = try t.transExpr(scope, c_expr, .used);
    const u8_ty = try ZigTag.type.create(t.arena, "u8");
    if (c_node.isBoolRes()) {
        return t.createAsNode(u8_ty, try ZigTag.int_from_bool.create(t.arena, c_node));
    }
    const c_qt = c_expr.qt(t.tree);
    const c_bits = c_qt.bitSizeof(t.comp);
    if (t.signedness(c_qt) == .signed) {
        const unsigned_same = try t.transTypeIntWidthOf(c_qt, false);
        const bitcasted = try t.createAsNode(unsigned_same, try ZigTag.bit_cast.create(t.arena, c_node));
        if (c_bits == 8) return bitcasted;
        return t.createAsNode(u8_ty, try ZigTag.truncate.create(t.arena, bitcasted));
    }
    if (c_bits == 8) return c_node;
    return t.createAsNode(u8_ty, try ZigTag.truncate.create(t.arena, c_node));
}

/// Returns true when a stdlib pointer argument (`memcpy`/`memmove`/`memset`)
/// translates to a Zig pointer that can be `null` at runtime: either an optional
/// pointer (`?[*]T`, `?[]T`) or a C pointer (`[*c]T`) that is NOT a guaranteed
/// non-null fixed-size array decay, string literal, or address-of expression.
///
/// Slicing a null `[*c]T` (`p[0..0]`) or unwrapping a null optional (`p.?[0..0]`)
/// traps in Zig ReleaseSafe even when the length is `0`, so lifted builtins
/// must be guarded with `if (len != 0)` unless `len` is statically known `> 0`.
fn isNullableStdlibPtrArg(t: *const Translator, ptr_expr: Node.Index, pk: Analysis.PtrKind) bool {
    switch (pk) {
        .opt_many_ptr, .opt_slice_ptr => return true,
        .many_ptr, .slice_ptr, .single_ptr, .opt_single_ptr, .slice_len_omitted => return false,
        .c_ptr => {},
    }
    var cur = ptr_expr;
    while (true) {
        switch (cur.get(t.tree)) {
            .paren_expr => |p| cur = p.operand,
            .cast => |c| switch (c.kind) {
                .no_op => if (c.implicit) {
                    cur = c.operand;
                } else return true,
                .array_to_pointer => {
                    if (t.isStringLiteralExpr(c.operand)) return false;
                    if (t.effectiveArrayLen(c.operand) != null) return false;
                    return true;
                },
                else => return true,
            },
            .addr_of_expr => return false,
            else => return true,
        }
    }
}

/// Lifts extern C `memcpy`, `memmove`, `memset` (when result is unused) and
/// `strlen` calls into Zig builtins (`@memcpy`, `@memmove`, `@memset`) and
/// `std.mem.len` in idiomatic mode.
fn maybeTransStdlibCall(
    t: *Translator,
    scope: *Scope,
    call: Node.Call,
    used: ResultUsed,
) TransError!?ZigNode {
    const direct_fn = t.resolveDirectCallFn(scope, call.callee) orelse return null;
    const std_fn = Analysis.matchExternStdlibFn(t.tree, t.comp, direct_fn) orelse return null;

    switch (std_fn) {
        .memcpy, .memmove => {
            if (used != .unused or call.args.len != 3) return null;
            const dst_bp = Analysis.unwrapStdlibBytePtr(t.tree, t.comp, call.args[0]);
            const src_bp = Analysis.unwrapStdlibBytePtr(t.tree, t.comp, call.args[1]);
            if (dst_bp == null or src_bp == null or dst_bp.?.is_signed_char != src_bp.?.is_signed_char) {
                return t.maybeTransTypedMemCopy(scope, call, std_fn == .memmove);
            }

            const dst_pk = t.getExprPtrKind(dst_bp.?.expr);
            const src_pk = t.getExprPtrKind(src_bp.?.expr);
            if (dst_pk == .single_ptr or dst_pk == .opt_single_ptr or
                src_pk == .single_ptr or src_pk == .opt_single_ptr)
            {
                return t.maybeTransTypedMemCopy(scope, call, std_fn == .memmove);
            }

            const dst_opt = dst_pk == .opt_many_ptr or dst_pk == .opt_slice_ptr;
            const src_opt = src_pk == .opt_many_ptr or src_pk == .opt_slice_ptr;
            const dst_nullable = t.isNullableStdlibPtrArg(dst_bp.?.expr, dst_pk);
            const src_nullable = t.isNullableStdlibPtrArg(src_bp.?.expr, src_pk);
            const len_known_nonzero = if (Analysis.evalConstU64(t.tree, t.comp, call.args[2])) |k| k > 0 else false;
            const needs_zero_guard = (dst_nullable or src_nullable) and !len_known_nonzero;
            const dst_shortcut = t.isPairedSliceShortcut(dst_bp.?.expr, call.args[2]);
            const src_shortcut = t.isPairedSliceShortcut(src_bp.?.expr, call.args[2]);
            const len_uses: u32 = @as(u32, @intFromBool(!dst_shortcut)) + @as(u32, @intFromBool(!src_shortcut)) + @as(u32, @intFromBool(needs_zero_guard));
            const hoist_len = len_uses > 1 and !t.isPureSimpleLenExpr(call.args[2]);
            const hoist_dst = needs_zero_guard and !t.isPureSimplePtrExpr(dst_bp.?.expr);
            const hoist_src = needs_zero_guard and !t.isPureSimplePtrExpr(src_bp.?.expr);
            const builtin_tag: ZigTag = if (std_fn == .memcpy) .memcpy_builtin else .memmove_builtin;

            if (hoist_len or hoist_dst or hoist_src) {
                var block_scope = try Scope.Block.init(t, scope, false);
                defer block_scope.deinit();

                const dst_hoisted: ?ZigNode = if (hoist_dst) blk_hd: {
                    const name = try block_scope.reserveMangledName("dst");
                    const init_node = try t.transExpr(&block_scope.base, dst_bp.?.expr, .used);
                    try block_scope.statements.append(t.gpa, try ZigTag.var_simple.create(t.arena, .{ .name = name, .init = init_node }));
                    break :blk_hd try ZigTag.identifier.create(t.arena, name);
                } else null;

                const src_hoisted: ?ZigNode = if (hoist_src) blk_hs: {
                    const name = try block_scope.reserveMangledName("src");
                    const init_node = try t.transExpr(&block_scope.base, src_bp.?.expr, .used);
                    try block_scope.statements.append(t.gpa, try ZigTag.var_simple.create(t.arena, .{ .name = name, .init = init_node }));
                    break :blk_hs try ZigTag.identifier.create(t.arena, name);
                } else null;

                const len_node: ZigNode = if (hoist_len) blk_hl: {
                    const name = try block_scope.reserveMangledName("len");
                    const init_node = try t.transStdlibLenNode(&block_scope.base, call.args[2]);
                    try block_scope.statements.append(t.gpa, try t.createTypedConstDecl(name, "usize", init_node));
                    break :blk_hl try ZigTag.identifier.create(t.arena, name);
                } else try t.transStdlibLenNode(&block_scope.base, call.args[2]);

                const dst_slice = if (dst_hoisted) |dh|
                    try t.makeStdlibSlice(dh, dst_opt, len_node)
                else
                    ((try t.transStdlibSliceArg(&block_scope.base, dst_bp.?.expr, call.args[2], len_node, true)) orelse return null).slice;
                const src_slice = if (src_hoisted) |sh|
                    try t.makeStdlibSlice(sh, src_opt, len_node)
                else
                    ((try t.transStdlibSliceArg(&block_scope.base, src_bp.?.expr, call.args[2], len_node, false)) orelse return null).slice;

                const op_node = try t.createBinOpNode(builtin_tag, dst_slice, src_slice);
                if (needs_zero_guard) {
                    const cond = try t.createBinOpNode(.not_equal, len_node, ZigTag.zero_literal.init());
                    try block_scope.statements.append(t.gpa, try ZigTag.@"if".create(t.arena, .{ .cond = cond, .then = op_node, .@"else" = null }));
                } else {
                    try block_scope.statements.append(t.gpa, op_node);
                }
                return try block_scope.complete();
            }

            const len_node = try t.transStdlibLenNode(scope, call.args[2]);
            const dst_res = (try t.transStdlibSliceArg(scope, dst_bp.?.expr, call.args[2], len_node, true)) orelse return null;
            const src_res = (try t.transStdlibSliceArg(scope, src_bp.?.expr, call.args[2], len_node, false)) orelse return null;
            const op_node = try t.createBinOpNode(builtin_tag, dst_res.slice, src_res.slice);
            if (needs_zero_guard) {
                const cond = try t.createBinOpNode(.not_equal, len_node, ZigTag.zero_literal.init());
                return try ZigTag.@"if".create(t.arena, .{ .cond = cond, .then = op_node, .@"else" = null });
            }
            return op_node;
        },
        .memset => {
            if (used != .unused or call.args.len != 3) return null;
            const dst_bp = Analysis.unwrapStdlibBytePtr(t.tree, t.comp, call.args[0]) orelse
                return t.maybeTransTypedZeroMemset(scope, call);
            if (dst_bp.is_signed_char) return t.maybeTransTypedZeroMemset(scope, call);
            const dst_pk = t.getExprPtrKind(dst_bp.expr);
            if (dst_pk == .single_ptr or dst_pk == .opt_single_ptr) {
                return t.maybeTransTypedZeroMemset(scope, call);
            }

            const dst_opt = dst_pk == .opt_many_ptr or dst_pk == .opt_slice_ptr;
            const dst_nullable = t.isNullableStdlibPtrArg(dst_bp.expr, dst_pk);
            const len_known_nonzero = if (Analysis.evalConstU64(t.tree, t.comp, call.args[2])) |k| k > 0 else false;
            const needs_zero_guard = dst_nullable and !len_known_nonzero;
            const dst_shortcut = t.isPairedSliceShortcut(dst_bp.expr, call.args[2]);
            const len_uses: u32 = @as(u32, @intFromBool(!dst_shortcut)) + @as(u32, @intFromBool(needs_zero_guard));
            const hoist_len = len_uses > 1 and !t.isPureSimpleLenExpr(call.args[2]);
            const hoist_dst = needs_zero_guard and !t.isPureSimplePtrExpr(dst_bp.expr);
            const hoist_fill = needs_zero_guard and !t.isPureSimpleLenExpr(call.args[1]);

            if (hoist_len or hoist_dst or hoist_fill) {
                var block_scope = try Scope.Block.init(t, scope, false);
                defer block_scope.deinit();

                const dst_hoisted: ?ZigNode = if (hoist_dst) blk_hd: {
                    const name = try block_scope.reserveMangledName("dst");
                    const init_node = try t.transExpr(&block_scope.base, dst_bp.expr, .used);
                    try block_scope.statements.append(t.gpa, try ZigTag.var_simple.create(t.arena, .{ .name = name, .init = init_node }));
                    break :blk_hd try ZigTag.identifier.create(t.arena, name);
                } else null;

                const fill_node: ZigNode = if (hoist_fill) blk_hf: {
                    const name = try block_scope.reserveMangledName("fill");
                    const init_node = try t.transMemsetByteValue(&block_scope.base, call.args[1]);
                    try block_scope.statements.append(t.gpa, try ZigTag.var_simple.create(t.arena, .{ .name = name, .init = init_node }));
                    break :blk_hf try ZigTag.identifier.create(t.arena, name);
                } else try t.transMemsetByteValue(&block_scope.base, call.args[1]);

                const len_node: ZigNode = if (hoist_len) blk_hl: {
                    const name = try block_scope.reserveMangledName("len");
                    const init_node = try t.transStdlibLenNode(&block_scope.base, call.args[2]);
                    try block_scope.statements.append(t.gpa, try t.createTypedConstDecl(name, "usize", init_node));
                    break :blk_hl try ZigTag.identifier.create(t.arena, name);
                } else try t.transStdlibLenNode(&block_scope.base, call.args[2]);

                const dst_slice = if (dst_hoisted) |dh|
                    try t.makeStdlibSlice(dh, dst_opt, len_node)
                else
                    ((try t.transStdlibSliceArg(&block_scope.base, dst_bp.expr, call.args[2], len_node, true)) orelse return null).slice;

                const op_node = try t.createBinOpNode(.memset_builtin, dst_slice, fill_node);
                if (needs_zero_guard) {
                    const cond = try t.createBinOpNode(.not_equal, len_node, ZigTag.zero_literal.init());
                    try block_scope.statements.append(t.gpa, try ZigTag.@"if".create(t.arena, .{ .cond = cond, .then = op_node, .@"else" = null }));
                } else {
                    try block_scope.statements.append(t.gpa, op_node);
                }
                return try block_scope.complete();
            }

            const fill_node = try t.transMemsetByteValue(scope, call.args[1]);
            const len_node = try t.transStdlibLenNode(scope, call.args[2]);
            const dst_res = (try t.transStdlibSliceArg(scope, dst_bp.expr, call.args[2], len_node, true)) orelse return null;
            const op_node = try t.createBinOpNode(.memset_builtin, dst_res.slice, fill_node);
            if (needs_zero_guard) {
                const cond = try t.createBinOpNode(.not_equal, len_node, ZigTag.zero_literal.init());
                return try ZigTag.@"if".create(t.arena, .{ .cond = cond, .then = op_node, .@"else" = null });
            }
            return op_node;
        },
        .strlen => {
            if (call.args.len != 1) return null;
            if (Analysis.isNullPointerExpr(t.tree, t.comp, call.args[0])) return null;
            const pk = t.getExprPtrKind(call.args[0]);
            // Unwrap string literals so we never emit invalid `std.mem.len("lit")`
            // (Zig's `std.mem.len` rejects `*const [N:0]u8` array pointers).
            const str_lit_node: ?Node.Index = blk_sl: {
                var c = call.args[0];
                while (true) {
                    switch (c.get(t.tree)) {
                        .paren_expr => |p| c = p.operand,
                        .cast => |cast| if (cast.kind == .array_to_pointer or (cast.kind == .no_op and cast.implicit)) {
                            c = cast.operand;
                        } else break,
                        else => break,
                    }
                }
                break :blk_sl if (t.isStringLiteralExpr(c)) c else null;
            };
            if (pk != .c_ptr and pk != .many_ptr and str_lit_node == null) return null;
            if (call.args[0].qt(t.tree).isPointer(t.comp) and call.args[0].qt(t.tree).childType(t.comp).@"volatile") return null;

            if (str_lit_node) |lit_idx| {
                const lit = lit_idx.get(t.tree).string_literal_expr;
                if (lit.kind == .ascii or lit.kind == .utf8) {
                    const lit_zig = try t.transNarrowStringLiteral(lit_idx, lit);
                    const has_embedded_nul = blk_nul: {
                        const val = t.tree.value_map.get(lit_idx) orelse break :blk_nul true;
                        const interned = t.comp.interner.get(val.ref());
                        if (interned != .bytes or interned.bytes.len == 0) break :blk_nul true;
                        const content = interned.bytes[0 .. interned.bytes.len - 1];
                        break :blk_nul mem.indexOfScalar(u8, content, 0) != null;
                    };
                    if (!has_embedded_nul) {
                        // Safe to emit `@as(usize, "literal".len)` — zero `std`
                        // dependency, comptime-known length, and concrete `usize`
                        // type (safe even when passed to C varargs).
                        const dot_len = try ZigTag.field_access.create(t.arena, .{
                            .lhs = lit_zig,
                            .field_name = "len",
                        });
                        const ret_ty = if (Analysis.isLiterallyUsizeQt(t.comp, call.qt))
                            try ZigTag.type.create(t.arena, "usize")
                        else
                            try t.transType(scope, call.qt, call.callee.tok(t.tree));
                        const typed_len = try t.createAsNode(ret_ty, dot_len);
                        return try t.maybeSuppressResult(used, typed_len);
                    }
                    // Embedded NUL (`strlen("a\0b") == 1`): coerce `*const [N:0]u8`
                    // to `[*c]const u8` so `std.mem.len` scans up to the first `\0`.
                    const c_ptr_const_u8 = try ZigTag.c_pointer.create(t.arena, .{
                        .elem_type = try ZigTag.type.create(t.arena, "u8"),
                        .is_const = true,
                        .is_volatile = false,
                        .is_allowzero = false,
                    });
                    const args = try t.arena.alloc(ZigNode, 1);
                    args[0] = try t.createAsNode(c_ptr_const_u8, lit_zig);
                    var len_call = try ZigTag.std_mem_call.create(t.arena, .{
                        .fn_name = "len",
                        .args = args,
                        .use_inline_import = t.isStdNameShadowed(scope),
                    });
                    if (!Analysis.isLiterallyUsizeQt(t.comp, call.qt)) {
                        const ret_ty = try t.transType(scope, call.qt, call.callee.tok(t.tree));
                        len_call = try t.createAsNode(ret_ty, try ZigTag.int_cast.create(t.arena, len_call));
                    }
                    return try t.maybeSuppressResult(used, len_call);
                }
            }

            var s_node = try t.transExpr(scope, call.args[0], .used);
            if (pk == .many_ptr) {
                // `std.mem.len` requires a sentinel-terminated pointer and rejects
                // non-sentinel `[*]u8` / `[*]const u8` (e.g. `name + idx` when
                // `-fidiomatic` promoted `name` to `[*]u8`). Cast explicitly to
                // `[*:0]const u8`.
                const sentinel_ptr_const_u8 = try ZigTag.sentinel_pointer.create(t.arena, .{
                    .elem_type = try ZigTag.type.create(t.arena, "u8"),
                    .is_const = true,
                    .is_volatile = false,
                    .is_allowzero = false,
                });
                s_node = try t.createAsNode(sentinel_ptr_const_u8, try ZigTag.ptr_cast.create(t.arena, s_node));
            } else if (s_node.tag() == .address_of or t.mayYieldSingleItemPtr(call.args[0])) {
                // `&s[i]` or `&c` translates to a Zig single-item pointer (`*const u8` / `*u8`),
                // which `std.mem.len` rejects; coerce explicitly to `[*c]const u8`.
                const c_ptr_const_u8 = try ZigTag.c_pointer.create(t.arena, .{
                    .elem_type = try ZigTag.type.create(t.arena, "u8"),
                    .is_const = true,
                    .is_volatile = false,
                    .is_allowzero = false,
                });
                s_node = try t.createAsNode(c_ptr_const_u8, s_node);
            }
            const args = try t.arena.alloc(ZigNode, 1);
            args[0] = s_node;
            var len_call = try ZigTag.std_mem_call.create(t.arena, .{
                .fn_name = "len",
                .args = args,
                .use_inline_import = t.isStdNameShadowed(scope),
            });
            if (!Analysis.isLiterallyUsizeQt(t.comp, call.qt)) {
                const ret_ty = try t.transType(scope, call.qt, call.callee.tok(t.tree));
                len_call = try t.createAsNode(ret_ty, try ZigTag.int_cast.create(t.arena, len_call));
            }
            return try t.maybeSuppressResult(used, len_call);
        },
        .memcmp => return null,
    }
}

fn isAssignableLvalueExpr(tree: *const Tree, expr: Node.Index) bool {
    var cur = expr;
    while (cur.get(tree) == .paren_expr) {
        cur = cur.get(tree).paren_expr.operand;
    }
    return switch (cur.get(tree)) {
        .decl_ref_expr, .member_access_expr, .member_access_ptr_expr, .array_access_expr, .deref_expr => true,
        else => false,
    };
}

/// Peels parens and implicit `.no_op` casts around `&lval` to simplify
/// `(&q).* = (&p).*` -> `q = p` and `(&p).* = std.mem.zeroes(T)` -> `p = std.mem.zeroes(T)`.
fn unwrapAddrOfLvalue(t: *const Translator, expr: Node.Index) ?Node.Index {
    var cur = expr;
    while (true) {
        switch (cur.get(t.tree)) {
            .paren_expr => |p| cur = p.operand,
            .cast => |c| if (c.implicit and c.kind == .no_op) {
                cur = c.operand;
            } else return null,
            .addr_of_expr => |u| return if (isAssignableLvalueExpr(t.tree, u.operand)) u.operand else null,
            else => return null,
        }
    }
}

/// Lifts typed zero-`memset(p, 0, sizeof(*p))` -> `p.* = std.mem.zeroes(T);`
/// and `memset(arr, 0, sizeof(arr))` -> `arr = std.mem.zeroes([N]T);` in
/// idiomatic mode when fill byte is compile-time `0` and `T` is zero-init safe.
fn maybeTransTypedZeroMemset(
    t: *Translator,
    scope: *Scope,
    call: Node.Call,
) TransError!?ZigNode {
    if (!Analysis.isZeroIntConst(t.tree, t.comp, call.args[1])) return null;
    const dst_tp = Analysis.unwrapStdlibTypedPtr(t.tree, t.comp, call.args[0], false) orelse return null;
    const len_bytes = Analysis.evalConstU64(t.tree, t.comp, call.args[2]) orelse return null;

    // Case 1: Fixed-size local/global array `memset(arr, 0, sizeof(arr))`.
    if (dst_tp.fixed_array_expr) |arr_expr| {
        const arr_qt = dst_tp.fixed_array_qt.?;
        if (len_bytes == arr_qt.sizeof(t.comp) and
            Analysis.isZeroInitSafeQt(t.comp, arr_qt) and
            !arr_qt.@"const" and
            isAssignableLvalueExpr(t.tree, arr_expr))
        {
            const arr_ty = t.transType(scope, arr_qt, call.args[0].tok(t.tree)) catch |err| switch (err) {
                error.UnsupportedType => return null,
                error.OutOfMemory => |e| return e,
            };
            const arr_node = try t.transExpr(scope, arr_expr, .used);
            t.markLvalueMutated(scope, arr_expr);
            const args = try t.arena.alloc(ZigNode, 1);
            args[0] = arr_ty;
            const zeroes = try ZigTag.std_mem_call.create(t.arena, .{
                .fn_name = "zeroes",
                .args = args,
                .use_inline_import = t.isStdNameShadowed(scope),
            });
            return try t.createBinOpNode(.assign, arr_node, zeroes);
        }
    }

    // Case 2: Typed single-object pointer `memset(p, 0, sizeof(*p))`.
    const elem_sz = dst_tp.elem_qt.sizeof(t.comp);
    if (len_bytes != elem_sz or !Analysis.isZeroInitSafeQt(t.comp, dst_tp.elem_qt)) return null;

    const elem_ty = t.transType(scope, dst_tp.elem_qt, call.args[0].tok(t.tree)) catch |err| switch (err) {
        error.UnsupportedType => return null,
        error.OutOfMemory => |e| return e,
    };
    const dst_pk = t.getExprPtrKind(dst_tp.expr);
    const lhs: ZigNode = if (t.unwrapAddrOfLvalue(dst_tp.expr)) |lval_expr| blk_lv: {
        const lv_node = try t.transExpr(scope, lval_expr, .used);
        t.markLvalueMutated(scope, lval_expr);
        break :blk_lv lv_node;
    } else blk_ptr: {
        const p_raw = try t.transExpr(scope, dst_tp.expr, .used);
        break :blk_ptr switch (dst_pk) {
            .single_ptr, .c_ptr => try ZigTag.deref.create(t.arena, p_raw),
            .opt_single_ptr => try ZigTag.deref.create(t.arena, try ZigTag.unwrap.create(t.arena, p_raw)),
            .many_ptr, .slice_ptr => try ZigTag.array_access.create(t.arena, .{ .lhs = p_raw, .rhs = ZigTag.zero_literal.init() }),
            .opt_many_ptr, .opt_slice_ptr => try ZigTag.array_access.create(t.arena, .{
                .lhs = try ZigTag.unwrap.create(t.arena, p_raw),
                .rhs = ZigTag.zero_literal.init(),
            }),
            .slice_len_omitted => return null,
        };
    };
    const args = try t.arena.alloc(ZigNode, 1);
    args[0] = elem_ty;
    const zeroes = try ZigTag.std_mem_call.create(t.arena, .{
        .fn_name = "zeroes",
        .args = args,
        .use_inline_import = t.isStdNameShadowed(scope),
    });
    return try t.createBinOpNode(.assign, lhs, zeroes);
}

/// Lifts typed `memcpy`/`memmove(dst, src, sizeof(T))` -> `dst.* = src.*;`
/// and `memcpy`/`memmove(dst, src, n * sizeof(T))` -> `@memcpy`/`@memmove(dst[0..n], src[0..n])`
/// when `dst` and `src` have the exact same concrete sized element type `T`.
fn maybeTransTypedMemCopy(
    t: *Translator,
    scope: *Scope,
    call: Node.Call,
    is_memmove: bool,
) TransError!?ZigNode {
    const dst_tp = Analysis.unwrapStdlibTypedPtr(t.tree, t.comp, call.args[0], false) orelse return null;
    const src_tp = Analysis.unwrapStdlibTypedPtr(t.tree, t.comp, call.args[1], true) orelse return null;
    if (!dst_tp.elem_qt.unqualified().eql(src_tp.elem_qt.unqualified(), t.comp)) return null;

    const elem_sz = dst_tp.elem_qt.sizeof(t.comp);
    const elem_count = Analysis.matchTypedByteCount(t.tree, t.comp, call.args[2], elem_sz) orelse return null;

    const dst_pk = t.getExprPtrKind(dst_tp.expr);
    const src_pk = t.getExprPtrKind(src_tp.expr);

    // Pattern 1: Single-object copy `memcpy(dst, src, sizeof(T))` -> `dst.* = src.*;` (or `q = p;` for `&q, &p`).
    if (elem_count == .single and dst_tp.fixed_array_expr == null and src_tp.fixed_array_expr == null and
        (dst_pk == .single_ptr or dst_pk == .opt_single_ptr or dst_pk == .c_ptr) and
        (src_pk == .single_ptr or src_pk == .opt_single_ptr or src_pk == .c_ptr))
    {
        const dst_lhs: ZigNode = if (t.unwrapAddrOfLvalue(dst_tp.expr)) |lval_e| blk_dl: {
            const lv = try t.transExpr(scope, lval_e, .used);
            t.markLvalueMutated(scope, lval_e);
            break :blk_dl lv;
        } else blk_dp: {
            const dst_raw = try t.transExpr(scope, dst_tp.expr, .used);
            break :blk_dp if (dst_pk == .opt_single_ptr)
                try ZigTag.deref.create(t.arena, try ZigTag.unwrap.create(t.arena, dst_raw))
            else
                try ZigTag.deref.create(t.arena, dst_raw);
        };
        const src_rhs: ZigNode = if (t.unwrapAddrOfLvalue(src_tp.expr)) |lval_e|
            try t.transExpr(scope, lval_e, .used)
        else blk_sp: {
            const src_raw = try t.transExpr(scope, src_tp.expr, .used);
            break :blk_sp if (src_pk == .opt_single_ptr)
                try ZigTag.deref.create(t.arena, try ZigTag.unwrap.create(t.arena, src_raw))
            else
                try ZigTag.deref.create(t.arena, src_raw);
        };
        return try t.createBinOpNode(.assign, dst_lhs, src_rhs);
    }

    // Pattern 2: Slice copy `memcpy`/`memmove(dst, src, n * sizeof(T))` or fixed count `K * sizeof(T)`.
    if (dst_pk == .single_ptr or dst_pk == .opt_single_ptr or
        src_pk == .single_ptr or src_pk == .opt_single_ptr) return null;

    const dst_opt = dst_pk == .opt_many_ptr or dst_pk == .opt_slice_ptr;
    const src_opt = src_pk == .opt_many_ptr or src_pk == .opt_slice_ptr;
    const dst_nullable = t.isNullableStdlibPtrArg(dst_tp.expr, dst_pk);
    const src_nullable = t.isNullableStdlibPtrArg(src_tp.expr, src_pk);
    const needs_zero_guard = dst_nullable or src_nullable;
    const builtin_tag: ZigTag = if (is_memmove) .memmove_builtin else .memcpy_builtin;

    switch (elem_count) {
        .single, .const_count => {
            const count: u64 = switch (elem_count) {
                .single => 1,
                .const_count => |c_val| c_val,
                .expr => unreachable,
            };
            const len_node = try t.createNumberNode(count);
            // `matchTypedByteCount` guarantees `count >= 1`, so no zero-length
            // guard is needed here; only hoist non-pure optional pointers if needed.
            const hoist_dst = (dst_opt or src_opt) and !t.isPureSimplePtrExpr(dst_tp.expr);
            const hoist_src = (dst_opt or src_opt) and !t.isPureSimplePtrExpr(src_tp.expr);
            if (hoist_dst or hoist_src) {
                var block_scope = try Scope.Block.init(t, scope, false);
                defer block_scope.deinit();
                const dst_slice = if (hoist_dst) blk_hd: {
                    const name = try block_scope.reserveMangledName("dst");
                    const init_n = try t.transExpr(&block_scope.base, dst_tp.expr, .used);
                    try block_scope.statements.append(t.gpa, try ZigTag.var_simple.create(t.arena, .{ .name = name, .init = init_n }));
                    break :blk_hd try t.makeStdlibSlice(try ZigTag.identifier.create(t.arena, name), dst_opt, len_node);
                } else ((try t.transStdlibSliceArg(&block_scope.base, dst_tp.expr, call.args[2], len_node, true)) orelse return null).slice;
                const src_slice = if (hoist_src) blk_hs: {
                    const name = try block_scope.reserveMangledName("src");
                    const init_n = try t.transExpr(&block_scope.base, src_tp.expr, .used);
                    try block_scope.statements.append(t.gpa, try ZigTag.var_simple.create(t.arena, .{ .name = name, .init = init_n }));
                    break :blk_hs try t.makeStdlibSlice(try ZigTag.identifier.create(t.arena, name), src_opt, len_node);
                } else ((try t.transStdlibSliceArg(&block_scope.base, src_tp.expr, call.args[2], len_node, false)) orelse return null).slice;
                try block_scope.statements.append(t.gpa, try t.createBinOpNode(builtin_tag, dst_slice, src_slice));
                return try block_scope.complete();
            }
            const dst_res = (try t.transStdlibSliceArg(scope, dst_tp.expr, call.args[2], len_node, true)) orelse return null;
            const src_res = (try t.transStdlibSliceArg(scope, src_tp.expr, call.args[2], len_node, false)) orelse return null;
            return try t.createBinOpNode(builtin_tag, dst_res.slice, src_res.slice);
        },
        .expr => |count_expr| {
            const count_known_nonzero = if (Analysis.evalConstU64(t.tree, t.comp, count_expr)) |k| k > 0 else false;
            const guard_zero = needs_zero_guard and !count_known_nonzero;
            const dst_shortcut = t.isPairedSliceShortcut(dst_tp.expr, count_expr);
            const src_shortcut = t.isPairedSliceShortcut(src_tp.expr, count_expr);
            const len_uses: u32 = @as(u32, @intFromBool(!dst_shortcut)) + @as(u32, @intFromBool(!src_shortcut)) + @as(u32, @intFromBool(guard_zero));
            const hoist_len = len_uses > 1 and !t.isPureSimpleLenExpr(count_expr);
            const hoist_dst = guard_zero and !t.isPureSimplePtrExpr(dst_tp.expr);
            const hoist_src = guard_zero and !t.isPureSimplePtrExpr(src_tp.expr);

            if (hoist_len or hoist_dst or hoist_src) {
                var block_scope = try Scope.Block.init(t, scope, false);
                defer block_scope.deinit();

                const dst_hoisted: ?ZigNode = if (hoist_dst) blk_hd: {
                    const name = try block_scope.reserveMangledName("dst");
                    const init_node = try t.transExpr(&block_scope.base, dst_tp.expr, .used);
                    try block_scope.statements.append(t.gpa, try ZigTag.var_simple.create(t.arena, .{ .name = name, .init = init_node }));
                    break :blk_hd try ZigTag.identifier.create(t.arena, name);
                } else null;

                const src_hoisted: ?ZigNode = if (hoist_src) blk_hs: {
                    const name = try block_scope.reserveMangledName("src");
                    const init_node = try t.transExpr(&block_scope.base, src_tp.expr, .used);
                    try block_scope.statements.append(t.gpa, try ZigTag.var_simple.create(t.arena, .{ .name = name, .init = init_node }));
                    break :blk_hs try ZigTag.identifier.create(t.arena, name);
                } else null;

                const len_node: ZigNode = if (hoist_len) blk_hl: {
                    const name = try block_scope.reserveMangledName("len");
                    const init_node = try t.transStdlibLenNode(&block_scope.base, count_expr);
                    try block_scope.statements.append(t.gpa, try t.createTypedConstDecl(name, "usize", init_node));
                    break :blk_hl try ZigTag.identifier.create(t.arena, name);
                } else try t.transStdlibLenNode(&block_scope.base, count_expr);

                const dst_slice = if (dst_hoisted) |dh|
                    try t.makeStdlibSlice(dh, dst_opt, len_node)
                else
                    ((try t.transStdlibSliceArg(&block_scope.base, dst_tp.expr, count_expr, len_node, true)) orelse return null).slice;
                const src_slice = if (src_hoisted) |sh|
                    try t.makeStdlibSlice(sh, src_opt, len_node)
                else
                    ((try t.transStdlibSliceArg(&block_scope.base, src_tp.expr, count_expr, len_node, false)) orelse return null).slice;

                const op_node = try t.createBinOpNode(builtin_tag, dst_slice, src_slice);
                if (guard_zero) {
                    const cond = try t.createBinOpNode(.not_equal, len_node, ZigTag.zero_literal.init());
                    try block_scope.statements.append(t.gpa, try ZigTag.@"if".create(t.arena, .{ .cond = cond, .then = op_node, .@"else" = null }));
                } else {
                    try block_scope.statements.append(t.gpa, op_node);
                }
                return try block_scope.complete();
            }

            const len_node = try t.transStdlibLenNode(scope, count_expr);
            const dst_res = (try t.transStdlibSliceArg(scope, dst_tp.expr, count_expr, len_node, true)) orelse return null;
            const src_res = (try t.transStdlibSliceArg(scope, src_tp.expr, count_expr, len_node, false)) orelse return null;
            const op_node = try t.createBinOpNode(builtin_tag, dst_res.slice, src_res.slice);
            if (guard_zero) {
                const cond = try t.createBinOpNode(.not_equal, len_node, ZigTag.zero_literal.init());
                return try ZigTag.@"if".create(t.arena, .{ .cond = cond, .then = op_node, .@"else" = null });
            }
            return op_node;
        },
    }
}

/// Returns true if `expr` may translate to a Zig single-item pointer (`*T` / `*const T`)
/// such as `&s[i]`, `&c`, or a conditional/comma expression returning one.
fn mayYieldSingleItemPtr(t: *const Translator, expr: Node.Index) bool {
    var cur = expr;
    while (true) {
        switch (cur.get(t.tree)) {
            .paren_expr => |p| cur = p.operand,
            .cast => |c| if (c.kind == .lval_to_rval or (c.implicit and c.kind == .no_op)) {
                cur = c.operand;
            } else return false,
            .addr_of_expr => return true,
            .cond_expr, .builtin_choose_expr => |c| return t.mayYieldSingleItemPtr(c.then_expr) or t.mayYieldSingleItemPtr(c.else_expr),
            .binary_cond_expr => |c| return t.mayYieldSingleItemPtr(c.cond) or t.mayYieldSingleItemPtr(c.else_expr),
            .comma_expr => |b| cur = b.rhs,
            else => return false,
        }
    }
}

/// Lifts `memcmp(a, b, n) == 0`, `!= 0`, or `!memcmp(a, b, n)` into
/// `std.mem.eql(u8, a[0..n], b[0..n])` (negated for `!= 0`).
fn maybeTransMemcmpZero(
    t: *Translator,
    scope: *Scope,
    mc: Analysis.MemcmpZeroMatch,
) TransError!?ZigNode {
    const a_pk = t.getExprPtrKind(mc.a.expr);
    const b_pk = t.getExprPtrKind(mc.b.expr);
    if (a_pk == .single_ptr or a_pk == .opt_single_ptr or
        b_pk == .single_ptr or b_pk == .opt_single_ptr) return null;

    const a_opt = a_pk == .opt_many_ptr or a_pk == .opt_slice_ptr;
    const b_opt = b_pk == .opt_many_ptr or b_pk == .opt_slice_ptr;
    const a_nullable = t.isNullableStdlibPtrArg(mc.a.expr, a_pk);
    const b_nullable = t.isNullableStdlibPtrArg(mc.b.expr, b_pk);
    const len_known_nonzero = if (Analysis.evalConstU64(t.tree, t.comp, mc.len_expr)) |k| k > 0 else false;
    const needs_zero_guard = (a_nullable or b_nullable) and !len_known_nonzero;
    const a_shortcut = t.isPairedSliceShortcut(mc.a.expr, mc.len_expr);
    const b_shortcut = t.isPairedSliceShortcut(mc.b.expr, mc.len_expr);
    const len_uses: u32 = @as(u32, @intFromBool(!a_shortcut)) + @as(u32, @intFromBool(!b_shortcut)) + @as(u32, @intFromBool(needs_zero_guard));
    const hoist_len = len_uses > 1 and !t.isPureSimpleLenExpr(mc.len_expr);
    const hoist_a = needs_zero_guard and !t.isPureSimplePtrExpr(mc.a.expr);
    const hoist_b = needs_zero_guard and !t.isPureSimplePtrExpr(mc.b.expr);
    const use_inline = t.isStdNameShadowed(scope);

    if (hoist_len or hoist_a or hoist_b) {
        var block_scope = try Scope.Block.init(t, scope, true);
        defer block_scope.deinit();

        const a_hoisted: ?ZigNode = if (hoist_a) blk_ha: {
            const name = try block_scope.reserveMangledName("lhs");
            const init_node = try t.transExpr(&block_scope.base, mc.a.expr, .used);
            try block_scope.statements.append(t.gpa, try ZigTag.var_simple.create(t.arena, .{ .name = name, .init = init_node }));
            break :blk_ha try ZigTag.identifier.create(t.arena, name);
        } else null;

        const b_hoisted: ?ZigNode = if (hoist_b) blk_hb: {
            const name = try block_scope.reserveMangledName("rhs");
            const init_node = try t.transExpr(&block_scope.base, mc.b.expr, .used);
            try block_scope.statements.append(t.gpa, try ZigTag.var_simple.create(t.arena, .{ .name = name, .init = init_node }));
            break :blk_hb try ZigTag.identifier.create(t.arena, name);
        } else null;

        const len_node: ZigNode = if (hoist_len) blk_hl: {
            const name = try block_scope.reserveMangledName("len");
            const init_node = try t.transStdlibLenNode(&block_scope.base, mc.len_expr);
            try block_scope.statements.append(t.gpa, try t.createTypedConstDecl(name, "usize", init_node));
            break :blk_hl try ZigTag.identifier.create(t.arena, name);
        } else try t.transStdlibLenNode(&block_scope.base, mc.len_expr);

        const a_slice = if (a_hoisted) |ah|
            try t.makeStdlibSlice(ah, a_opt, len_node)
        else
            ((try t.transStdlibSliceArg(&block_scope.base, mc.a.expr, mc.len_expr, len_node, false)) orelse return null).slice;
        const b_slice = if (b_hoisted) |bh|
            try t.makeStdlibSlice(bh, b_opt, len_node)
        else
            ((try t.transStdlibSliceArg(&block_scope.base, mc.b.expr, mc.len_expr, len_node, false)) orelse return null).slice;

        const eql_args = try t.arena.alloc(ZigNode, 3);
        eql_args[0] = try ZigTag.type.create(t.arena, "u8");
        eql_args[1] = a_slice;
        eql_args[2] = b_slice;
        const eql_call = try ZigTag.std_mem_call.create(t.arena, .{
            .fn_name = "eql",
            .args = eql_args,
            .use_inline_import = use_inline,
        });
        const cmp_val = if (needs_zero_guard) blk_opt: {
            const eq_cond = try t.createBinOpNode(.equal, len_node, ZigTag.zero_literal.init());
            break :blk_opt try ZigTag.@"if".create(t.arena, .{
                .cond = eq_cond,
                .then = ZigTag.true_literal.init(),
                .@"else" = eql_call,
            });
        } else eql_call;
        const final_val = if (mc.is_eq_zero) cmp_val else try ZigTag.not.create(t.arena, cmp_val);
        try block_scope.statements.append(t.gpa, try ZigTag.break_val.create(t.arena, .{
            .label = block_scope.label,
            .val = final_val,
        }));
        return try block_scope.complete();
    }

    const len_node = try t.transStdlibLenNode(scope, mc.len_expr);
    const a_res = (try t.transStdlibSliceArg(scope, mc.a.expr, mc.len_expr, len_node, false)) orelse return null;
    const b_res = (try t.transStdlibSliceArg(scope, mc.b.expr, mc.len_expr, len_node, false)) orelse return null;
    const eql_args = try t.arena.alloc(ZigNode, 3);
    eql_args[0] = try ZigTag.type.create(t.arena, "u8");
    eql_args[1] = a_res.slice;
    eql_args[2] = b_res.slice;
    const eql_call = try ZigTag.std_mem_call.create(t.arena, .{
        .fn_name = "eql",
        .args = eql_args,
        .use_inline_import = use_inline,
    });
    const res_bool = if (needs_zero_guard) blk_opt: {
        const eq_cond = try t.createBinOpNode(.equal, len_node, ZigTag.zero_literal.init());
        break :blk_opt try ZigTag.@"if".create(t.arena, .{
            .cond = eq_cond,
            .then = ZigTag.true_literal.init(),
            .@"else" = eql_call,
        });
    } else eql_call;
    return if (mc.is_eq_zero) res_bool else try ZigTag.not.create(t.arena, res_bool);
}
