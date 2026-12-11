//! Pass 1 AST indexing, inheritance, shadowing, and usage analysis.
//!
//! Walks all filtered Clang AST user declarations once before emission to
//! populate `CppTranslator`'s flat symbol tables:
//! - Overload, template specialization, operator, and out-of-line definition
//!   mapping (`decl_zig_names`, `out_of_line_defs`, `record_ctor_by_sig`).
//! - VTable interface discovery, concrete base embedding, and transitive
//!   derived-interface propagation.
//! - Zig lexical shadowing disambiguation across enclosing containers,
//!   namespaces, structs, functions, and nested blocks.
//! - Pointer nullability, indexing (`[*]T` vs `?*T`), mutability (`var` vs
//!   `const`), and GTest error-returning function propagation.

const std = @import("std");
const ClangAst = @import("ClangAst.zig");
const Root = @import("CppTranslator.zig");
const CppTranslator = Root.CppTranslator;
const VTableMethodInfo = Root.VTableMethodInfo;
const VTableInterfaceInfo = Root.VTableInterfaceInfo;
const ConcreteBaseInfo = Root.ConcreteBaseInfo;
const TemplateParamInfo = Root.TemplateParamInfo;
const ClassTemplateInfo = Root.ClassTemplateInfo;
const ExternalDecls = @import("external_decls.zig");
const Decls = @import("decls.zig");
const Types = @import("types.zig");
const AstUtils = @import("ast_utils.zig");

pub fn indexTopLevel(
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
        // Pure forward declarations (`class Foo;`) and non-emitted decls
        // (`ClassTemplateSpecializationDecl`, `ClassTemplatePartialSpecializationDecl`,
        // `StaticAssertDecl`, `UsingDirectiveDecl`) do not emit a top-level Zig
        // declaration named `gname`, so do not reserve their names in
        // `top_level_global_names` (otherwise demand-driven external templates like
        // `StringViewTemplate` are falsely treated as already emitted!).
        if ((std.mem.eql(u8, dk, "CXXRecordDecl") and
            !ClangAst.getBool(decl, "completeDefinition") and
            ClangAst.getInner(decl).len == 0) or
            std.mem.eql(u8, dk, "ClassTemplateSpecializationDecl") or
            std.mem.eql(u8, dk, "ClassTemplatePartialSpecializationDecl") or
            std.mem.eql(u8, dk, "StaticAssertDecl") or
            std.mem.eql(u8, dk, "UsingDirectiveDecl"))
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
                if ((std.mem.eql(u8, ck, "CXXRecordDecl") and
                    !ClangAst.getBool(child, "completeDefinition") and
                    ClangAst.getInner(child).len == 0) or
                    std.mem.eql(u8, ck, "ClassTemplateSpecializationDecl") or
                    std.mem.eql(u8, ck, "ClassTemplatePartialSpecializationDecl") or
                    std.mem.eql(u8, ck, "StaticAssertDecl") or
                    std.mem.eql(u8, ck, "UsingDirectiveDecl"))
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

    try ExternalDecls.indexExternalSymbols(self);

    var scope_counts: std.StringHashMapUnmanaged(usize) = .empty;
    for (decls, 0..) |decl, idx| {
        if (idx < decl_files.len) {
            if (decl_files[idx]) |f| self.current_source_file = f;
        }
        try indexDecl(self, decl, &scope_counts, null);
    }
    // Resolve derived-from-interface relationships now that all records are indexed,
    // then transitively close through concrete/intermediate base classes so multi-level
    // hierarchies (`ConcreteWriter -> IArchive -> IWrite`) inherit their VTable bases.
    for (decls) |decl| {
        try indexDerivedInterfaces(self, decl);
    }
    try propagateTransitiveDerivedInterfaces(self);
    // Re-index params of functions/methods that take VTable interfaces so
    // `ref_var_ids` does NOT mark `const Shape&` as a pointer ref!
    for (decls) |decl| {
        try refineVTableParams(self, decl);
    }
    // Detect `void` functions/methods containing GTest/GMock assertions (or
    // transitively calling such helpers) so they emit `!void` and `try` calls.
    for (0..2) |_| {
        for (decls) |decl| {
            try indexErrorReturningFns(self, decl);
        }
    }
    // Pre-scan referenced external root identifiers (e.g. `model`, `IplImage`,
    // `uchar`, `REG_ESPACE`, `cv`) BEFORE shadowing resolution so function
    // parameters and locals never shadow demand-emitted file-scope declarations.
    if (!self.options.auto_imports) {
        try ExternalDecls.prescanDemandedExternalRoots(self, decls);
    }
    // Resolve per-function local/param shadowing cleanly against file-scope
    // globals, external imports, all enclosing namespace/struct declarations
    // (including out-of-line methods on records), active `@This()` aliases,
    // and outer lexical variables within the same function.
    try resolveShadowingInDeclList(self, decls);
    // Two usage passes propagate `indexed_ptr_ids` across call chains
    // (e.g. `TRON::tron(w)` -> `function::fun(w)` and `trcg(g,s,r)` -> `Hv(d,Hd)`).
    for (0..2) |_| {
        for (decls) |decl| {
            try analyzeUsage(self, decl);
        }
        try propagatePtrUsage(self);
        try syncDerivedInterfaceParamPtrs(self, decls);
    }
    // Remove any `new`/`new[]` variables disqualified by reassignment,
    // null checks, pointer arithmetic, return, or aliasing to another var.
    var disq_it = self.disqualified_new_vars.keyIterator();
    while (disq_it.next()) |key_ptr| {
        _ = self.new_array_var_ids.remove(key_ptr.*);
        _ = self.new_single_var_ids.remove(key_ptr.*);
    }
    try propagatePtrUsage(self);
}

fn indexDecl(
    self: *CppTranslator,
    node: std.json.Value,
    scope_counts: *std.StringHashMapUnmanaged(usize),
    owner_record_name: ?[]const u8,
) !void {
    const kind = ClangAst.getKind(node);
    if (ClangAst.getBool(node, "isImplicit")) return;

    // Only index `ClassTemplateSpecializationDecl` nodes owned by a complete
    // user `ClassTemplateDecl` (emitted via `class_template_specs`). Standalone
    // explicit instantiations (`template class extns::ViewTpl<int>;`) and sibling
    // unemitted specializations (`template<> struct SumSqr_SIMD<uchar, int, int>`)
    // are skipped so they never pollute `user_decl_ids` or `fn_param_ids`.
    if (std.mem.eql(u8, kind, "ClassTemplateSpecializationDecl")) {
        if (!self.indexing_owned_tpl_spec) {
            return;
        }
    }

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
        // A nested `LinkageSpecDecl` (`extern "C" { extern "C++" { ... } }`) overrides
        // the enclosing linkage specification rather than accumulating, whereas a
        // `NamespaceDecl` preserves the current `in_extern_c` state.
        const is_linkage = std.mem.eql(u8, kind, "LinkageSpecDecl");
        const is_c_linkage = is_linkage and
            std.mem.eql(u8, ClangAst.getStr(node, "language") orelse "C", "C");
        const prev_in_extern_c = self.in_extern_c;
        if (is_linkage) self.in_extern_c = if (is_c_linkage) 1 else 0;
        defer self.in_extern_c = prev_in_extern_c;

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
            try indexDecl(self, child, child_counts, null);
        }
        return;
    }

    if (std.mem.eql(u8, kind, "UsingDirectiveDecl")) {
        if (ClangAst.getObj(node)) |obj| {
            if (obj.get("nominatedNamespace")) |nn| {
                if (ClangAst.getStr(nn, "name")) |ns_n| {
                    if (ns_n.len > 0 and !std.mem.eql(u8, ns_n, "std")) {
                        try self.using_namespaces.put(self.arena, ns_n, {});
                    }
                }
            }
        }
        return;
    }

    if (std.mem.eql(u8, kind, "VarDecl")) {
        if (ClangAst.getStr(node, "previousDecl")) |prev_id| {
            // Only mark `prev_id` as superseded by a later non-member definition:
            // - Never let a trailing `extern const T x;` redeclaration drop an
            //   earlier initialized definition (`inner.len == 0` with `extern`).
            // - Out-of-line static class member definitions (`Foo::kTable = ...;`)
            //   merge directly into the owning struct and are skipped at namespace/TU scope!
            const is_extern_fwd = std.mem.eql(u8, ClangAst.getStr(node, "storageClass") orelse "", "extern") and
                ClangAst.getInner(node).len == 0;
            const is_class_static = self.decl_owner_record_path.contains(prev_id) or
                self.record_stack.items.len > 0 or
                ClangAst.getStr(node, "parentDeclContextId") != null;
            if (!is_extern_fwd and !is_class_static) {
                try self.out_of_line_var_defs.put(self.arena, prev_id, node);
                try self.user_decl_ids.put(self.arena, prev_id, {});
                try self.recordDeclNs(prev_id);
            } else if (is_class_static and self.record_stack.items.len == 0 and !is_extern_fwd) {
                try self.out_of_line_static_member_defs.put(self.arena, prev_id, node);
                if (node_id.len > 0) {
                    try self.out_of_line_static_member_def_ids.put(self.arena, node_id, {});
                }
            }
        } else if (self.record_stack.items.len == 0 and ClangAst.getStr(node, "parentDeclContextId") != null) {
            // Out-of-line static member definition whose class declaration lived in a
            // skipped header or synthetic macro (e.g. GTest `TEST_F` `test_info_`):
            // avoid duplicate top-level collisions across multiple classes.
            if (node_id.len > 0) {
                try self.out_of_line_static_member_def_ids.put(self.arena, node_id, {});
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
                const elem_qt = Types.stripFixedArrayDims(qt);
                const clean_qt = Types.stripTypeQualifiers(elem_qt);
                if (Types.isAnonymousRecordQualType(clean_qt)) {
                    const anon_id = ClangAst.getId(anon_node);
                    if (!self.decl_zig_names.contains(anon_id)) {
                        const has_call_op = self.anon_record_has_call_op.contains(anon_id);
                        const raw_synth = try Types.makeAnonRecordTypeName(self.arena, vname, has_call_op);
                        const synth_name = try Types.nextDisambiguatedName(self.arena, scope_counts, raw_synth);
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
        const underlying_zig = try Decls.inferEnumUnderlyingZigType(self, node);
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
                const ec_qt = Types.stripTypeQualifiers(ClangAst.getQualType(child));
                if (Types.isAnonymousEnumQualType(ec_qt)) {
                    try self.enum_underlying_types.put(self.arena, ec_qt, underlying_zig);
                }
                const cname = ClangAst.getStr(child, "name") orelse continue;
                const tag = try Types.toZigEnumTag(self.arena, cname);
                const c_inner = ClangAst.getInner(child);
                var eval_val: ?i128 = null;
                if (c_inner.len > 0) {
                    if (AstUtils.extractConstantExprValue(c_inner[0])) |vs| {
                        if (std.mem.eql(u8, vs, "false")) {
                            eval_val = 0;
                        } else if (std.mem.eql(u8, vs, "true")) {
                            eval_val = 1;
                        } else {
                            eval_val = std.fmt.parseInt(i128, vs, 10) catch null;
                        }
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
            const ta_qt = ClangAst.getQualType(node);
            const ta_dqt = ClangAst.getDesugaredQualType(node);
            const ta_target = if (ta_dqt.len > 0) ta_dqt else ta_qt;
            if (ta_target.len > 0) {
                const qual_ta_all = try self.qualifyWithCurrentNs(tname);
                if (!self.user_type_alias_targets.contains(tname)) {
                    try self.user_type_alias_targets.put(self.arena, tname, ta_target);
                }
                if (!std.mem.eql(u8, qual_ta_all, tname)) {
                    try self.user_type_alias_targets.put(self.arena, qual_ta_all, ta_target);
                }
            }
            // Only register non-pointer value aliases (`using IntVec = std::vector<int>`),
            // NEVER pointer aliases (`using IntVecPtr = std::vector<int>*`), and record
            // both qualified (`ns::Alias`) and bare names so qualified lookups resolve first.
            if (!Types.isPointerType(ta_qt) and !Types.isPointerType(ta_dqt)) {
                const qual_ta = try self.qualifyWithCurrentNs(tname);
                if (Types.isStlMapType(ta_qt) or Types.isStlMapType(ta_dqt)) {
                    try self.stl_map_alias_names.put(self.arena, tname, {});
                    if (!std.mem.eql(u8, qual_ta, tname)) try self.stl_map_alias_names.put(self.arena, qual_ta, {});
                }
                if (Types.isStlVectorType(ta_qt) or Types.isStlVectorType(ta_dqt) or Types.isAnyStlStringType(ta_qt) or Types.isAnyStlStringType(ta_dqt)) {
                    try self.stl_vector_alias_names.put(self.arena, tname, {});
                    if (!std.mem.eql(u8, qual_ta, tname)) try self.stl_vector_alias_names.put(self.arena, qual_ta, {});
                }
                if (Types.isStlSetType(ta_qt) or Types.isStlSetType(ta_dqt)) {
                    try self.stl_set_alias_names.put(self.arena, tname, {});
                    if (!std.mem.eql(u8, qual_ta, tname)) try self.stl_set_alias_names.put(self.arena, qual_ta, {});
                }
            }
            if (self.ns_stack.items.len == 1 and self.record_stack.items.len == 0) {
                if (!self.user_ns_type_owner.contains(tname)) {
                    try self.user_ns_type_owner.put(self.arena, tname, self.ns_stack.items[0]);
                }
            }
            // Handle C-style `typedef struct { ... } Name;` and `typedef enum { ... } Name;`
            // by assigning the typedef's name to the underlying anonymous record/enum ID
            // and propagating namespace-scoped `extern "C"` linkage and enum underlying types.
            if (AstUtils.findTypedefTargetDeclId(node)) |target_id| {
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
            try Decls.mangleSpecializationName(self, node)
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
                            if (fid.len > 0) {
                                try self.user_decl_ids.put(self.arena, fid, {});
                                if (ClangAst.getBool(child, "mutable")) {
                                    try self.mutable_field_ids.put(self.arena, fid, {});
                                }
                                const afqt = ClangAst.getQualType(child);
                                const afdqt = ClangAst.getDesugaredQualType(child);
                                if ((Types.isReferenceType(afqt) or Types.isReferenceType(afdqt)) and
                                    !AstUtils.isVTableInterfaceRefOrPtr(self, afqt) and
                                    !AstUtils.isVTableInterfaceRefOrPtr(self, afdqt))
                                {
                                    try self.ref_field_ids.put(self.arena, fid, {});
                                }
                            }
                        } else if (!ClangAst.getBool(child, "isImplicit")) {
                            if (std.mem.eql(u8, ClangAst.getStr(child, "name") orelse "", "operator()")) {
                                try self.anon_record_has_call_op.put(self.arena, rec_id, {});
                            }
                            try indexDecl(self, child, &anon_member_counts, null);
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
        if (ClangAst.getBool(node, "completeDefinition") and self.ns_stack.items.len == 1 and self.record_stack.items.len == 1) {
            if (!self.user_ns_type_owner.contains(rec_name)) {
                try self.user_ns_type_owner.put(self.arena, rec_name, self.ns_stack.items[0]);
            }
        }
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
            const cpp_spec = try Decls.formatCppTemplateName(self, raw_name, node);
            try self.template_type_names.put(self.arena, cpp_spec, rec_name);
            if (self.ns_stack.items.len > 0) {
                const qual = try self.qualifyWithCurrentNs(cpp_spec);
                try self.template_type_names.put(self.arena, qual, rec_name);
            }
        }

        var member_counts: std.StringHashMapUnmanaged(usize) = .empty;
        var field_names: std.ArrayList([]const u8) = .empty;
        var field_ids: std.ArrayList([]const u8) = .empty;
        var virtual_methods: std.ArrayList(VTableMethodInfo) = .empty;
        var all_virtual_const = true;
        var all_virtual_pure = true;
        var has_non_virtual_methods = false;

        for (ClangAst.getInner(node)) |child| {
            const ck = ClangAst.getKind(child);
            if (std.mem.eql(u8, ck, "FieldDecl")) {
                const fid = ClangAst.getId(child);
                if (ClangAst.getStr(child, "name")) |fnm| {
                    try field_names.append(self.arena, fnm);
                    try field_ids.append(self.arena, fid);
                }
                if (fid.len > 0) {
                    try self.user_decl_ids.put(self.arena, fid, {});
                    if (ClangAst.getBool(child, "mutable")) {
                        try self.mutable_field_ids.put(self.arena, fid, {});
                    }
                }
                const fqt = ClangAst.getQualType(child);
                const fdqt = ClangAst.getDesugaredQualType(child);
                if (fid.len > 0 and (Types.isReferenceType(fqt) or Types.isReferenceType(fdqt)) and
                    !AstUtils.isVTableInterfaceRefOrPtr(self, fqt) and
                    !AstUtils.isVTableInterfaceRefOrPtr(self, fdqt))
                {
                    try self.ref_field_ids.put(self.arena, fid, {});
                }
                if (!Types.isPointerType(fqt) and !Types.isReferenceType(fqt) and
                    (Types.isStlVectorType(fqt) or Types.isStlVectorType(fdqt) or Types.isAnyStlStringType(fqt) or Types.isAnyStlStringType(fdqt) or Types.isStlMapType(fqt) or Types.isStlMapType(fdqt)))
                {
                    try self.records_with_owned_fields.put(self.arena, rec_name, {});
                    if (self.ns_stack.items.len > 0) {
                        const qual_rn = try self.qualifyWithCurrentNs(rec_name);
                        try self.records_with_owned_fields.put(self.arena, qual_rn, {});
                    }
                }
            }
            try indexDecl(self, child, &member_counts, rec_name);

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
                        .ret_qt = Types.extractReturnType(mqt),
                        .param_ids = try pids.toOwnedSlice(self.arena),
                        .param_names = try pnames.toOwnedSlice(self.arena),
                        .param_qts = try pqts.toOwnedSlice(self.arena),
                    });
                } else if (!std.mem.eql(u8, ClangAst.getStr(child, "storageClass") orelse "", "static")) {
                    // A class with non-virtual instance methods (e.g. `PageDataIface::SetDocument`)
                    // is a partial base class rather than a pure stateless VTable interface.
                    has_non_virtual_methods = true;
                }
            }
        }

        if (field_names.items.len > 0) {
            const fn_slice = try field_names.toOwnedSlice(self.arena);
            const fi_slice = try field_ids.toOwnedSlice(self.arena);
            // Global records own the unqualified name; namespaced records
            // always register under their qualified name and only populate the
            // bare fallback if no global record already claimed it.
            if ((self.ns_stack.items.len == 0 and self.record_stack.items.len == 1) or !self.record_field_names.contains(rec_name)) {
                try self.record_field_names.put(self.arena, rec_name, fn_slice);
                try self.record_field_ids.put(self.arena, rec_name, fi_slice);
            }
            if (self.record_stack.items.len > 1) {
                const full_nested = try std.mem.join(self.arena, "::", self.record_stack.items);
                try self.record_field_names.put(self.arena, full_nested, fn_slice);
                try self.record_field_ids.put(self.arena, full_nested, fi_slice);
                if (self.ns_stack.items.len > 0) {
                    const qfull = try self.qualifyWithCurrentNs(full_nested);
                    try self.record_field_names.put(self.arena, qfull, fn_slice);
                    try self.record_field_ids.put(self.arena, qfull, fi_slice);
                }
            }
            if (owner_record_name) |orn| {
                const nested = try self.arena.print("{s}::{s}", .{ orn, rec_name });
                try self.record_field_names.put(self.arena, nested, fn_slice);
                try self.record_field_ids.put(self.arena, nested, fi_slice);
                if (self.ns_stack.items.len > 0) {
                    const qnested = try self.qualifyWithCurrentNs(nested);
                    try self.record_field_names.put(self.arena, qnested, fn_slice);
                    try self.record_field_ids.put(self.arena, qnested, fi_slice);
                }
            }
            if (self.ns_stack.items.len > 0) {
                const qual = try self.qualifyWithCurrentNs(rec_name);
                try self.record_field_names.put(self.arena, qual, fn_slice);
                try self.record_field_ids.put(self.arena, qual, fi_slice);
            }
        }

        // Register pure abstract interface classes (no fields, no non-virtual
        // instance methods, and all virtual methods pure virtual) as Zig VTable interfaces.
        if (ClangAst.getBool(node, "completeDefinition") and
            field_names.items.len == 0 and
            !has_non_virtual_methods and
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
        for (ClangAst.getInner(node)) |tp| {
            const tpk = ClangAst.getKind(tp);
            if (std.mem.eql(u8, tpk, "TemplateTypeParmDecl") or std.mem.eql(u8, tpk, "NonTypeTemplateParmDecl")) {
                if (ClangAst.getStr(tp, "name")) |tpn| {
                    if (tpn.len > 0) try self.known_template_param_names.put(self.arena, tpn, {});
                }
            }
        }
        var spec_count: usize = 0;
        var pattern_fn: ?std.json.Value = null;
        for (ClangAst.getInner(node)) |child| {
            const ck = ClangAst.getKind(child);
            const is_fn = std.mem.eql(u8, ck, "FunctionDecl");
            const is_method = std.mem.eql(u8, ck, "CXXMethodDecl") or std.mem.eql(u8, ck, "CXXConversionDecl");
            if (is_fn or is_method) {
                // Only specializations carry TemplateArgument children.
                if (AstUtils.hasTemplateArgs(child)) {
                    spec_count += 1;
                    const raw_spec_name = try Decls.mangleSpecializationName(self, child);
                    const spec_name = try Types.nextDisambiguatedName(self.arena, scope_counts, raw_spec_name);
                    const cid = ClangAst.getId(child);
                    try self.user_decl_ids.put(self.arena, cid, {});
                    try self.decl_zig_names.put(self.arena, cid, spec_name);
                    try self.recordDeclNs(cid);
                    if (self.record_stack.items.len > 0 and cid.len > 0) {
                        const rpath = try self.arena.dupe([]const u8, self.record_stack.items);
                        try self.decl_owner_record_path.put(self.arena, cid, rpath);
                    }
                    if (is_method) {
                        const mqt = ClangAst.getQualType(child);
                        if (std.mem.endsWith(u8, std.mem.trimEnd(u8, mqt, " "), "const")) {
                            try self.method_is_const.put(self.arena, cid, {});
                        }
                        if ((try Types.mapCppOperatorNameEx(self.arena, base_name, true, AstUtils.countParmVarDecls(child))) != null) {
                            try self.member_op_ids.put(self.arena, cid, {});
                        }
                    }
                    try indexParams(self, child);
                } else {
                    pattern_fn = child;
                }
            }
        }
        if (spec_count == 0) {
            const tid = ClangAst.getId(node);
            const is_member_tpl = owner_record_name != null;
            const p_count = if (pattern_fn) |pfn| AstUtils.countParmVarDecls(pfn) else 0;
            const mapped_base = (try Types.mapCppOperatorNameEx(self.arena, base_name, is_member_tpl, p_count)) orelse base_name;
            const zig_name = try Types.nextDisambiguatedName(self.arena, scope_counts, mapped_base);
            try self.decl_zig_names.put(self.arena, tid, zig_name);
            try self.recordDeclNs(tid);
            if (self.record_stack.items.len > 0 and tid.len > 0) {
                const rpath = try self.arena.dupe([]const u8, self.record_stack.items);
                try self.decl_owner_record_path.put(self.arena, tid, rpath);
            }
            if (pattern_fn) |pfn| {
                const pid = ClangAst.getId(pfn);
                if (pid.len > 0) {
                    try self.decl_zig_names.put(self.arena, pid, zig_name);
                    try self.recordDeclNs(pid);
                    if (self.record_stack.items.len > 0) {
                        const rpath = try self.arena.dupe([]const u8, self.record_stack.items);
                        try self.decl_owner_record_path.put(self.arena, pid, rpath);
                    }
                }
                try indexParams(self, pfn);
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
            if (std.mem.eql(u8, ck, "TemplateTypeParmDecl") or std.mem.eql(u8, ck, "NonTypeTemplateParmDecl")) {
                if (ClangAst.getStr(child, "name")) |tpn| {
                    if (tpn.len > 0) try self.known_template_param_names.put(self.arena, tpn, {});
                }
            }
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
            try self.user_class_template_defs.put(self.arena, tpl_name, {});
            // Index all complete specializations owned by this template (including any
            // attached by Clang to an earlier forward declaration `template<class T> class Pt;`).
            if (spec_key.len > 0) {
                if (self.class_template_specs.get(spec_key)) |spec_list| {
                    const prev_allow = self.indexing_owned_tpl_spec;
                    self.indexing_owned_tpl_spec = true;
                    defer self.indexing_owned_tpl_spec = prev_allow;
                    for (spec_list.items) |sp_node| {
                        try indexDecl(self, sp_node, scope_counts, owner_record_name);
                    }
                }
            }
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
                    const zig_vty = if (pqt.len > 0) try Types.translateType(self, pqt, false) else "usize";
                    const def_arg = try AstUtils.extractNonTypeDefaultLiteral(self.arena, child);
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
        const is_ext_defined_tpl = if (self.ext_sym_by_name.get(tpl_name)) |es|
            (es.kind == .class_template and es.is_definition)
        else
            false;
        // Recurse into materialized `ClassTemplateSpecializationDecl` children
        // for user-defined templates (even when Clang attaches them to an earlier
        // in-TU forward declaration), while skipping specializations of templates
        // whose definition lives in a skipped external header (`GENERIC_2D_ARRAY`,
        // `ExtMatrix`) so their methods stay eligible for external member synthesis.
        if (has_complete_body or !is_ext_defined_tpl) {
            for (ClangAst.getInner(node)) |child| {
                const ck = ClangAst.getKind(child);
                if ((std.mem.eql(u8, ck, "ClassTemplateSpecializationDecl") or
                    std.mem.eql(u8, ck, "CXXRecordDecl")) and
                    ClangAst.getBool(child, "completeDefinition"))
                {
                    try indexDecl(self, child, scope_counts, null);
                }
            }
        }
        return;
    }

    if (std.mem.eql(u8, kind, "CXXDestructorDecl")) {
        if (ClangAst.getStr(node, "previousDecl")) |prev_id| {
            try self.out_of_line_defs.put(self.arena, prev_id, node);
        } else if (owner_record_name) |rn| {
            if (AstUtils.hasCompoundStmt(node) or ClangAst.getBool(node, "virtual") == false) {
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
            try indexParams(self, node);
            const id = ClangAst.getId(node);
            if (self.param_is_ref.get(id)) |flags| try self.param_is_ref.put(self.arena, prev_id, flags);
            if (self.fn_param_ids.get(id)) |pids| try self.fn_param_ids.put(self.arena, prev_id, pids);
            if (self.fn_param_is_ptr.get(id)) |pptr| try self.fn_param_is_ptr.put(self.arena, prev_id, pptr);
            if (self.fn_param_is_cstr.get(id)) |pcstr| try self.fn_param_is_cstr.put(self.arena, prev_id, pcstr);
            try propagateParamDefaultExprs(self, prev_id, id);
            return;
        }
        const ctor_id = ClangAst.getId(node);
        const zig_name = try Types.nextDisambiguatedName(self.arena, scope_counts, "init");
        try self.decl_zig_names.put(self.arena, ctor_id, zig_name);
        if (owner_record_name) |rn| {
            try self.records_with_ctor.put(self.arena, rn, {});
            var arity: usize = 0;
            for (ClangAst.getInner(node)) |c| {
                if (std.mem.eql(u8, ClangAst.getKind(c), "ParmVarDecl")) arity += 1;
            }
            const ctor_qt = ClangAst.getQualType(node);
            const ctor_dqt = ClangAst.getDesugaredQualType(node);
            const akey = try self.arena.print("{s}|{d}", .{ rn, arity });
            if (!self.record_ctor_by_arity.contains(akey)) {
                try self.record_ctor_by_arity.put(self.arena, akey, zig_name);
                if (ctor_id.len > 0) try self.record_ctor_id_by_arity.put(self.arena, akey, ctor_id);
            }
            if (ctor_qt.len > 0) {
                const sk = try self.arena.print("{s}|{s}", .{ rn, ctor_qt });
                if (!self.record_ctor_by_sig.contains(sk)) {
                    try self.record_ctor_by_sig.put(self.arena, sk, zig_name);
                    if (ctor_id.len > 0) try self.record_ctor_id_by_sig.put(self.arena, sk, ctor_id);
                }
                const norm_sig = try Types.normalizeTemplateCtorSig(self.arena, ctor_qt);
                if (!std.mem.eql(u8, norm_sig, ctor_qt)) {
                    const nsk = try self.arena.print("{s}|{s}", .{ rn, norm_sig });
                    if (!self.record_ctor_by_sig.contains(nsk)) {
                        try self.record_ctor_by_sig.put(self.arena, nsk, zig_name);
                        if (ctor_id.len > 0) try self.record_ctor_id_by_sig.put(self.arena, nsk, ctor_id);
                    }
                }
            }
            if (ctor_dqt.len > 0) {
                const sdk = try self.arena.print("{s}|{s}", .{ rn, ctor_dqt });
                if (!self.record_ctor_by_sig.contains(sdk)) {
                    try self.record_ctor_by_sig.put(self.arena, sdk, zig_name);
                    if (ctor_id.len > 0) try self.record_ctor_id_by_sig.put(self.arena, sdk, ctor_id);
                }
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
        try indexParams(self, node);
        return;
    }

    if (std.mem.eql(u8, kind, "CXXMethodDecl") or std.mem.eql(u8, kind, "CXXConversionDecl")) {
        const qual_type = ClangAst.getQualType(node);
        const is_const = std.mem.endsWith(u8, std.mem.trimEnd(u8, qual_type, " "), "const");
        const is_static = std.mem.eql(u8, ClangAst.getStr(node, "storageClass") orelse "", "static");
        const id = ClangAst.getId(node);
        if (is_const) try self.method_is_const.put(self.arena, id, {});

        const raw_name = ClangAst.getStr(node, "name") orelse "";
        const param_count = AstUtils.countParmVarDecls(node);
        const is_op = (try Types.mapCppOperatorNameEx(self.arena, raw_name, true, param_count)) != null;
        if (is_op) try self.member_op_ids.put(self.arena, id, {});

        if (ClangAst.getStr(node, "previousDecl")) |prev_id| {
            try self.out_of_line_defs.put(self.arena, prev_id, node);
            if (is_const) try self.method_is_const.put(self.arena, prev_id, {});
            if (is_op) try self.member_op_ids.put(self.arena, prev_id, {});
            try indexParams(self, node);
            if (self.param_is_ref.get(id)) |flags| try self.param_is_ref.put(self.arena, prev_id, flags);
            if (self.fn_param_ids.get(id)) |pids| try self.fn_param_ids.put(self.arena, prev_id, pids);
            if (self.fn_param_is_ptr.get(id)) |pptr| try self.fn_param_is_ptr.put(self.arena, prev_id, pptr);
            if (self.fn_param_is_cstr.get(id)) |pcstr| try self.fn_param_is_cstr.put(self.arena, prev_id, pcstr);
            if (self.variadic_fn_fixed_params.get(id)) |fc| try self.variadic_fn_fixed_params.put(self.arena, prev_id, fc);
            try propagateParamDefaultExprs(self, prev_id, id);
            if (self.decl_zig_names.get(prev_id)) |zn| {
                try self.decl_zig_names.put(self.arena, id, zn);
            } else if (raw_name.len > 0) {
                const mapped_base = (try Types.mapCppOperatorNameEx(self.arena, raw_name, true, param_count)) orelse raw_name;
                const zig_name = try Types.nextDisambiguatedName(self.arena, scope_counts, mapped_base);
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
        const mapped_base = (try Types.mapCppOperatorNameEx(self.arena, raw_name, true, param_count)) orelse raw_name;
        const zig_name = try Types.nextDisambiguatedName(self.arena, scope_counts, mapped_base);
        try self.decl_zig_names.put(self.arena, id, zig_name);
        if (self.record_stack.items.len > 0 and id.len > 0) {
            const rpath = try self.arena.dupe([]const u8, self.record_stack.items);
            try self.decl_owner_record_path.put(self.arena, id, rpath);
            try self.recordDeclNs(id);
        }
        _ = is_static;
        try indexParams(self, node);
        if (owner_record_name) |rn| {
            if (self.param_is_ref.get(id)) |rflags| {
                const mkey = try self.arena.print("{s}|{s}|{d}", .{ rn, raw_name, param_count });
                if (!self.method_param_is_ref_by_key.contains(mkey)) {
                    try self.method_param_is_ref_by_key.put(self.arena, mkey, rflags);
                }
                if (self.ns_stack.items.len > 0) {
                    const qrn = try self.qualifyWithCurrentNs(rn);
                    const qmkey = try self.arena.print("{s}|{s}|{d}", .{ qrn, raw_name, param_count });
                    if (!self.method_param_is_ref_by_key.contains(qmkey)) {
                        try self.method_param_is_ref_by_key.put(self.arena, qmkey, rflags);
                    }
                }
            }
        }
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
                const mapped_base = (try Types.mapCppOperatorNameEx(self.arena, raw_name, false, AstUtils.countParmVarDecls(node))) orelse raw_name;
                const zig_name = try Types.nextDisambiguatedName(self.arena, scope_counts, mapped_base);
                try self.decl_zig_names.put(self.arena, id, zig_name);
                try self.decl_zig_names.put(self.arena, prev_id, zig_name);
            }
            if (self.decl_ns_paths.get(prev_id)) |ns| {
                try self.decl_ns_paths.put(self.arena, id, ns);
            } else {
                try self.recordDeclNs(id);
                try self.recordDeclNs(prev_id);
            }
            try indexParams(self, node);
            if (self.param_is_ref.get(id)) |flags| try self.param_is_ref.put(self.arena, prev_id, flags);
            if (self.fn_param_ids.get(id)) |pids| try self.fn_param_ids.put(self.arena, prev_id, pids);
            if (self.fn_param_is_ptr.get(id)) |pptr| try self.fn_param_is_ptr.put(self.arena, prev_id, pptr);
            if (self.fn_param_is_cstr.get(id)) |pcstr| try self.fn_param_is_cstr.put(self.arena, prev_id, pcstr);
            if (self.variadic_fn_fixed_params.get(id)) |fc| try self.variadic_fn_fixed_params.put(self.arena, prev_id, fc);
            try propagateParamDefaultExprs(self, prev_id, id);
            return;
        }
        const raw_name = ClangAst.getStr(node, "name") orelse return;
        // Index `INSTANTIATE_TEST_SUITE_P(Prefix, Fixture, Values(...))` markers
        // before Pass 2 emits `TEST_P` records (even if declared later in the file).
        if (std.mem.startsWith(u8, raw_name, "__zest_gtest_inst_")) {
            try indexParamTestInstantiation(self, raw_name, node);
        }
        const mapped_base = (try Types.mapCppOperatorNameEx(self.arena, raw_name, false, AstUtils.countParmVarDecls(node))) orelse raw_name;
        const zig_name = try Types.nextDisambiguatedName(self.arena, scope_counts, mapped_base);
        try self.decl_zig_names.put(self.arena, id, zig_name);
        try self.recordDeclNs(id);
        try indexParams(self, node);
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
            try indexDerivedInterfaces(self, c);
        }
        return;
    }

    if (std.mem.eql(u8, kind, "CXXRecordDecl") or std.mem.eql(u8, kind, "ClassTemplateSpecializationDecl")) {
        const is_tpl_spec = std.mem.eql(u8, kind, "ClassTemplateSpecializationDecl");
        const rec_id = ClangAst.getId(node);
        const rec_name = if (is_tpl_spec)
            (self.decl_zig_names.get(rec_id) orelse "")
        else
            (ClangAst.getStr(node, "name") orelse "");
        const is_gtest_synth = std.mem.startsWith(u8, rec_name, "__zest_gtest_fixture_") or
            std.mem.startsWith(u8, rec_name, "__zest_gtest_param_");
        const bases = ClangAst.getBases(node);
        if (bases.len > 0) {
            var vt_bases: std.ArrayList([]const u8) = .empty;
            var other_bases: std.ArrayList([]const u8) = .empty;
            var other_desugared_bases: std.ArrayList([]const u8) = .empty;
            for (bases) |b| {
                const bty = ClangAst.getQualType(b);
                const bdty = ClangAst.getDesugaredQualType(b);
                const clean_base = Types.stripTypeQualifiers(bty);
                const clean_dbase = Types.stripTypeQualifiers(bdty);
                if (self.vtable_interfaces.contains(clean_base)) {
                    try vt_bases.append(self.arena, clean_base);
                } else if (clean_base.len > 0 and !Types.isGtestBaseType(clean_base)) {
                    try other_bases.append(self.arena, clean_base);
                    try other_desugared_bases.append(self.arena, if (clean_dbase.len > 0 and !std.mem.eql(u8, clean_dbase, clean_base)) clean_dbase else "");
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
                    for (other_slice, 0..) |cb_clean, bi| {
                        const bare = Types.bareNameAfterColons(cb_clean);
                        const base_zig_ty = try Types.translateType(self, cb_clean, false);
                        var candidate: []const u8 = if (other_slice.len == 1 and !own_fields.contains("base"))
                            "base"
                        else
                            try makeConcreteBaseFieldName(self, bare);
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
                            .base_desugared_clean_name = other_desugared_bases.items[bi],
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
        try indexDerivedInterfaces(self, c);
    }
}

/// Transitively propagates pure-virtual VTable interface bases through
/// concrete/intermediate base classes (`ConcreteWriter -> IArchive -> IWrite`)
/// so concrete leaf classes receive `as<Interface>()` adapters even when the
/// pure-virtual interface is inherited through an intermediate abstract class.
fn propagateTransitiveDerivedInterfaces(self: *CppTranslator) !void {
    // Bounded fixed-point over concrete_bases_by_id (handles hierarchies up to depth 8).
    var iter: usize = 0;
    while (iter < 8) : (iter += 1) {
        var changed = false;
        var rec_ids: std.ArrayList([]const u8) = .empty;
        var it = self.concrete_bases_by_id.keyIterator();
        while (it.next()) |k| try rec_ids.append(self.arena, k.*);

        for (rec_ids.items) |rec_id| {
            const cbases = self.concrete_bases_by_id.get(rec_id) orelse continue;
            var merged: std.ArrayList([]const u8) = .empty;
            var seen: std.StringHashMapUnmanaged(void) = .empty;
            if (self.derived_from_interfaces.get(rec_id)) |existing| {
                for (existing) |b| {
                    try merged.append(self.arena, b);
                    try seen.put(self.arena, b, {});
                }
            }
            const before_len = merged.items.len;
            for (cbases) |cb| {
                const base_node = self.record_nodes_by_name.get(cb.base_clean_name) orelse
                    self.record_nodes_by_name.get(cb.base_bare_name) orelse continue;
                const base_id = ClangAst.getId(base_node);
                if (self.derived_from_interfaces.get(base_id)) |base_vts| {
                    for (base_vts) |vt| {
                        if (!seen.contains(vt)) {
                            try seen.put(self.arena, vt, {});
                            try merged.append(self.arena, vt);
                        }
                    }
                }
            }
            if (merged.items.len > before_len) {
                try self.derived_from_interfaces.put(self.arena, rec_id, try merged.toOwnedSlice(self.arena));
                changed = true;
            }
        }
        if (!changed) break;
    }
}

/// Collects all concrete (non-pure-virtual) Zig method names implemented on
/// `rec_node` directly or forwarded from its visible concrete base classes.
fn collectImplementedRecordMethods(
    self: *CppTranslator,
    rec_node: std.json.Value,
    rec_id: []const u8,
    out: *std.StringHashMapUnmanaged(void),
    depth: usize,
) !void {
    if (depth >= 8) return;
    for (ClangAst.getInner(rec_node)) |ch| {
        if (ClangAst.getBool(ch, "isImplicit")) continue;
        if (!std.mem.eql(u8, ClangAst.getKind(ch), "CXXMethodDecl")) continue;
        if (ClangAst.getBool(ch, "isPure")) continue;
        const mid = ClangAst.getId(ch);
        const raw_m = ClangAst.getStr(ch, "name") orelse continue;
        const zname = self.decl_zig_names.get(mid) orelse raw_m;
        if (zname.len > 0) try out.put(self.arena, zname, {});
    }
    if (self.concrete_bases_by_id.get(rec_id)) |cbases| {
        for (cbases) |cb| {
            const base_node = self.record_nodes_by_name.get(cb.base_clean_name) orelse
                self.record_nodes_by_name.get(cb.base_bare_name) orelse continue;
            try collectImplementedRecordMethods(self, base_node, ClangAst.getId(base_node), out, depth + 1);
        }
    }
}

/// Returns true only when `rec_node` (directly or via visible concrete bases)
/// provides concrete implementations for EVERY method in `methods`. Prevents
/// emitting broken `as<Interface>()` trampolines on intermediate abstract
/// base classes (e.g. `IFX_ArchiveStream` inheriting pure-virtual `WriteBlock`).
pub fn recordImplementsAllVTableMethods(
    self: *CppTranslator,
    rec_node: std.json.Value,
    rec_id: []const u8,
    methods: []const VTableMethodInfo,
) !bool {
    var impls: std.StringHashMapUnmanaged(void) = .empty;
    try collectImplementedRecordMethods(self, rec_node, rec_id, &impls, 0);
    for (methods) |m| {
        if (!impls.contains(m.zig_name)) return false;
    }
    return true;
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
            const is_vt = AstUtils.isVTableInterfaceRefOrPtr(self, qt);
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
        try refineVTableParams(self, c);
    }
}

/// Returns true if `name` collides with any active enclosing Zig container
/// declaration (file-scope globals, external imports, enclosing namespaces,
/// enclosing structs, current struct, or any active `@This()` alias).
pub fn shadowsEnclosingDecl(self: *const CppTranslator, name: []const u8) bool {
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
pub fn shadowsOuterContainerDecl(self: *const CppTranslator, name: []const u8) bool {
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
pub fn shadowsEnclosingFnLocal(self: *const CppTranslator, name: []const u8) bool {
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
pub fn collectRecordFieldNames(
    self: *CppTranslator,
    node: std.json.Value,
    out: *std.StringHashMapUnmanaged(void),
) !void {
    const rec_id = ClangAst.getId(node);
    for (ClangAst.getBases(node)) |base| {
        const clean_bqt = Types.stripTypeQualifiers(ClangAst.getQualType(base));
        if (Types.extractTemplateArg1(clean_bqt, &.{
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
pub fn chooseRecordSelfAlias(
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
    if (!shadowsEnclosingDecl(self, first) and !own_decls.contains(first) and !own_fields.contains(first)) {
        return first;
    }
    var n: usize = 2;
    while (true) : (n += 1) {
        const cand = try self.arena.print("{s}Self_{d}", .{ prefix, n });
        if (!shadowsEnclosingDecl(self, cand) and !own_decls.contains(cand) and !own_fields.contains(cand)) {
            return cand;
        }
    }
}

/// Collects all Zig container-level declaration names emitted directly by a
/// declaration list (file scope or merged namespace body). Mirrors `emitDeclList`
/// so reopened namespaces, anonymous namespaces, `extern "C"` blocks, anonymous
/// enum constants, and overload-disambiguated functions are all captured.
pub fn collectContainerDeclListNames(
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
                try collectContainerDeclListNames(self, ClangAst.getInner(decl), out);
            } else if (!std.mem.eql(u8, raw_ns.?, "std")) {
                try out.put(self.arena, raw_ns.?, {});
            }
        } else if (std.mem.eql(u8, dk, "LinkageSpecDecl")) {
            try collectContainerDeclListNames(self, ClangAst.getInner(decl), out);
        } else if (std.mem.eql(u8, dk, "CXXRecordDecl")) {
            if (!ClangAst.getBool(decl, "completeDefinition") and ClangAst.getInner(decl).len == 0) continue;
            const rname = self.decl_zig_names.get(id) orelse ClangAst.getStr(decl, "name") orelse "";
            if (rname.len == 0 or
                std.mem.startsWith(u8, rname, "__zest_gtest_fixture_") or
                std.mem.startsWith(u8, rname, "__zest_gtest_param_")) continue;
            try out.put(self.arena, rname, {});
        } else if (std.mem.eql(u8, dk, "ClassTemplateDecl")) {
            var has_complete_tpl_def = false;
            for (ClangAst.getInner(decl)) |child| {
                if (std.mem.eql(u8, ClangAst.getKind(child), "CXXRecordDecl") and
                    ClangAst.getBool(child, "completeDefinition"))
                {
                    has_complete_tpl_def = true;
                    break;
                }
            }
            if (has_complete_tpl_def) {
                if (ClangAst.getStr(decl, "name")) |tname| {
                    if (tname.len > 0) try out.put(self.arena, tname, {});
                }
            }
            for (ClangAst.getInner(decl)) |child| {
                if (std.mem.eql(u8, ClangAst.getKind(child), "ClassTemplateSpecializationDecl") and
                    ClangAst.getBool(child, "completeDefinition"))
                {
                    const sid = ClangAst.getId(child);
                    const sname = self.decl_zig_names.get(sid) orelse try Decls.mangleSpecializationName(self, child);
                    if (sname.len > 0) try out.put(self.arena, sname, {});
                }
            }
        } else if (std.mem.eql(u8, dk, "FunctionDecl")) {
            if (!AstUtils.hasCompoundStmt(decl) and self.out_of_line_defs.contains(id)) continue;
            const fname = self.decl_zig_names.get(id) orelse ClangAst.getStr(decl, "name") orelse "";
            if (fname.len > 0 and !std.mem.startsWith(u8, fname, "__zest_gtest_")) {
                try out.put(self.arena, fname, {});
            }
        } else if (std.mem.eql(u8, dk, "FunctionTemplateDecl")) {
            var had_specs = false;
            var pattern_name: ?[]const u8 = null;
            for (ClangAst.getInner(decl)) |child| {
                if (std.mem.eql(u8, ClangAst.getKind(child), "FunctionDecl")) {
                    if (AstUtils.hasTemplateArgs(child)) {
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
                const clean_qt = Types.stripTypeQualifiers(ClangAst.getQualType(decl));
                if (tname.len > 0 and !std.mem.eql(u8, clean_qt, tname)) {
                    try out.put(self.arena, tname, {});
                }
            }
        } else if (std.mem.eql(u8, dk, "VarDecl")) {
            if (self.out_of_line_static_member_def_ids.contains(id)) continue;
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
pub fn collectRecordContainerDeclNames(
    self: *CppTranslator,
    node: std.json.Value,
    out: *std.StringHashMapUnmanaged(void),
) anyerror!void {
    const inner = ClangAst.getInner(node);
    const rec_id = ClangAst.getId(node);

    var is_gtest_fixture = false;
    var has_test_param = false;
    for (ClangAst.getBases(node)) |base| {
        const clean_bqt = Types.stripTypeQualifiers(ClangAst.getQualType(base));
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
            if (!Types.isPointerType(qt) and !Types.isReferenceType(qt) and
                (Types.isStlVectorType(qt) or Types.isStlVectorType(dqt) or Types.isAnyStlStringType(qt) or Types.isAnyStlStringType(dqt) or Types.isStlMapType(qt) or Types.isStlMapType(dqt)))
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
                (try Types.mapCppOperatorNameEx(self.arena, raw_mname, true, AstUtils.countParmVarDecls(def))) orelse
                raw_mname;
            if (zn.len > 0) try out.put(self.arena, zn, {});
        } else if (std.mem.eql(u8, ck, "FunctionTemplateDecl")) {
            if (self.anon_record_has_call_op.contains(rec_id)) {
                var had_specs = false;
                var pat_name: ?[]const u8 = null;
                for (ClangAst.getInner(child)) |mc| {
                    if (std.mem.eql(u8, ClangAst.getKind(mc), "CXXMethodDecl")) {
                        if (AstUtils.hasTemplateArgs(mc)) {
                            had_specs = true;
                            const mcid = ClangAst.getId(mc);
                            const raw_m = ClangAst.getStr(mc, "name") orelse "";
                            const mzn = self.decl_zig_names.get(mcid) orelse
                                (try Types.mapCppOperatorNameEx(self.arena, raw_m, true, AstUtils.countParmVarDecls(mc))) orelse
                                raw_m;
                            if (mzn.len > 0) try out.put(self.arena, mzn, {});
                        } else {
                            const raw_m = ClangAst.getStr(mc, "name") orelse "";
                            pat_name = (try Types.mapCppOperatorNameEx(self.arena, raw_m, true, AstUtils.countParmVarDecls(mc))) orelse raw_m;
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
                const clean_qt = Types.stripTypeQualifiers(ClangAst.getQualType(child));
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
        try collectInheritedForwardingDeclNames(self, node, cbases, out);
    }
    if (self.derived_from_interfaces.get(rec_id)) |base_names| {
        for (base_names) |bname| {
            if (self.vtable_interfaces.get(bname)) |iface| {
                const as_name = try Types.makeAsInterfaceMethodName(self.arena, iface.name);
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
        try collectForwardingNamesForBase(self, cb.base_clean_name, cb.base_bare_name, &defined, out, 0);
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
            (try Types.mapCppOperatorNameEx(self.arena, raw_mname, true, AstUtils.countParmVarDecls(def))) orelse
            raw_mname;
        if (defined.contains(zig_name)) continue;
        try defined.put(self.arena, zig_name, {});
        try out.put(self.arena, zig_name, {});
    }
    const base_id = ClangAst.getId(base_node);
    if (self.concrete_bases_by_id.get(base_id)) |grand_bases| {
        for (grand_bases) |gb| {
            try collectForwardingNamesForBase(self, gb.base_clean_name, gb.base_bare_name, defined, out, depth + 1);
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
    try collectContainerDeclListNames(self, decls, &scope_decls);
    try self.enclosing_container_decls.append(self.arena, scope_decls);
    defer _ = self.enclosing_container_decls.pop();

    try resolveShadowingInDeclListItems(self, decls);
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
                try resolveShadowingInDeclListItems(self, ClangAst.getInner(decl));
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
            try resolveShadowingInDeclList(self, merged_children.items);
        } else if (std.mem.eql(u8, dk, "LinkageSpecDecl")) {
            try resolveShadowingInDeclListItems(self, ClangAst.getInner(decl));
        } else if (std.mem.eql(u8, dk, "CXXRecordDecl")) {
            try resolveShadowingInRecord(self, decl, false);
        } else if (std.mem.eql(u8, dk, "ClassTemplateDecl")) {
            try resolveShadowingInClassTemplate(self, decl);
        } else if (std.mem.eql(u8, dk, "FunctionDecl")) {
            if (!AstUtils.hasCompoundStmt(decl) and self.out_of_line_defs.contains(ClangAst.getId(decl))) continue;
            try resolveShadowingInFn(self, decl, false, &.{});
        } else if (std.mem.eql(u8, dk, "FunctionTemplateDecl")) {
            try resolveShadowingInFnTemplate(self, decl, false);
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
            try resolveShadowingInRecord(self, child, true);
        } else if (std.mem.eql(u8, ck, "CXXRecordDecl") and ClangAst.getBool(child, "completeDefinition")) {
            // Inside generic `pub fn Tpl(comptime T: type) type { return struct { ... }; }`,
            // template parameter names are in scope for every method of the returned struct.
            var tp_set: std.StringHashMapUnmanaged(void) = .empty;
            for (tparams.items) |tp| try tp_set.put(self.arena, tp, {});
            try self.enclosing_container_decls.append(self.arena, tp_set);
            defer _ = self.enclosing_container_decls.pop();
            try resolveShadowingInRecord(self, child, false);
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
            if (AstUtils.hasTemplateArgs(child)) {
                had_specs = true;
                const is_static = std.mem.eql(u8, ClangAst.getStr(child, "storageClass") orelse "", "static");
                try resolveShadowingInFn(self, child, is_member and !is_static, &.{});
            } else {
                pattern_fn = child;
            }
        }
    }
    if (!had_specs) {
        if (pattern_fn) |pfn| {
            const is_static = std.mem.eql(u8, ClangAst.getStr(pfn, "storageClass") orelse "", "static");
            try resolveShadowingInFn(self, pfn, is_member and !is_static, tparams.items);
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
        (if (is_specialization) try Decls.mangleSpecializationName(self, node) else ClangAst.getStr(node, "name") orelse "AnonymousStruct");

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
                try resolveShadowingInFn(self, def, true, &.{ "__body", "run" });
                break;
            }
        }
        return;
    }

    // Pure VTable interfaces emit only synthesized forwarding thunks (no user bodies).
    if (!is_specialization and self.vtable_interfaces.contains(rec_id)) return;

    var rec_decls: std.StringHashMapUnmanaged(void) = .empty;
    try collectRecordContainerDeclNames(self, node, &rec_decls);
    var own_fields: std.StringHashMapUnmanaged(void) = .empty;
    try collectRecordFieldNames(self, node, &own_fields);
    const self_alias = try chooseRecordSelfAlias(self, rec_name, &rec_decls, &own_fields);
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
            try resolveShadowingInFn(self, def, true, &.{});
        } else if (std.mem.eql(u8, ck, "CXXDestructorDecl")) {
            if (ClangAst.getBool(child, "explicitlyDeleted")) continue;
            const def = self.out_of_line_defs.get(cid) orelse child;
            try resolveShadowingInFn(self, def, true, &.{});
        } else if (std.mem.eql(u8, ck, "CXXMethodDecl") or std.mem.eql(u8, ck, "CXXConversionDecl")) {
            if (ClangAst.getBool(child, "explicitlyDeleted")) continue;
            const def = self.out_of_line_defs.get(cid) orelse child;
            if (ClangAst.getBool(def, "explicitlyDeleted")) continue;
            const is_static = std.mem.eql(u8, ClangAst.getStr(child, "storageClass") orelse "", "static");
            try resolveShadowingInFn(self, def, !is_static, &.{});
        } else if (std.mem.eql(u8, ck, "FunctionTemplateDecl")) {
            if (self.anon_record_has_call_op.contains(rec_id)) {
                try resolveShadowingInFnTemplate(self, child, true);
            }
        } else if (std.mem.eql(u8, ck, "CXXRecordDecl")) {
            try resolveShadowingInRecord(self, child, false);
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
    try collectFnLocalNames(self, fn_node, &all_fn_names);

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
        const collides = shadowsEnclosingDecl(self, base_name) or
            shadows_self_fn or
            sliceContainsStr(active_lexical.items, base_name) or
            (is_unnamed and all_fn_names.contains(base_name));
        if (collides) {
            const chosen = try pickNonShadowingName(self, base_name, &all_fn_names, active_lexical.items, fn_zig_name);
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
        try resolveShadowingInStmt(self, child, &all_fn_names, &active_lexical, fn_zig_name);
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
            try resolveShadowingInStmt(self, c, all_fn_names, active_lexical, fn_zig_name);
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
            try resolveShadowingInStmt(self, cap_init, all_fn_names, active_lexical, fn_zig_name);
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
                    const collides = shadowsEnclosingDecl(self, base_name) or
                        shadows_self_fn or
                        sliceContainsStr(active_lexical.items, base_name) or
                        (is_unnamed and all_fn_names.contains(base_name));
                    if (collides) {
                        const chosen = try pickNonShadowingName(self, base_name, all_fn_names, active_lexical.items, fn_zig_name);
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
        try resolveShadowingInStmt(self, inner[inner.len - 1], all_fn_names, active_lexical, fn_zig_name);
        return;
    }

    if (std.mem.eql(u8, kind, "CXXRecordDecl")) {
        try resolveShadowingInRecord(self, node, false);
        return;
    }

    if (std.mem.eql(u8, kind, "VarDecl") or std.mem.eql(u8, kind, "BindingDecl")) {
        // Visit initializer expressions before binding this variable's name.
        for (ClangAst.getInner(node)) |c| {
            try resolveShadowingInStmt(self, c, all_fn_names, active_lexical, fn_zig_name);
        }
        const did = ClangAst.getId(node);
        if (self.top_level_var_ids.contains(did)) return;
        const raw = ClangAst.getStr(node, "name") orelse return;
        if (raw.len == 0 or std.mem.startsWith(u8, raw, "__")) return;
        const shadows_self_fn = fn_zig_name.len > 0 and std.mem.eql(u8, raw, fn_zig_name);
        if (shadowsEnclosingDecl(self, raw) or shadows_self_fn or sliceContainsStr(active_lexical.items, raw)) {
            const chosen = try pickNonShadowingName(self, raw, all_fn_names, active_lexical.items, fn_zig_name);
            try self.decl_zig_names.put(self.arena, did, chosen);
            try all_fn_names.put(self.arena, chosen, {});
            try active_lexical.append(self.arena, chosen);
        } else {
            try active_lexical.append(self.arena, raw);
        }
        return;
    }

    for (ClangAst.getInner(node)) |c| {
        try resolveShadowingInStmt(self, c, all_fn_names, active_lexical, fn_zig_name);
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
        try collectFnLocalNames(self, c, names);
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
    if (!shadowsEnclosingDecl(self, first) and
        !(fn_zig_name.len > 0 and std.mem.eql(u8, first, fn_zig_name)) and
        !local_names.contains(first) and
        !sliceContainsStr(active_lexical, first))
    {
        return first;
    }
    var n: usize = 2;
    while (true) : (n += 1) {
        const cand = try self.arena.print("{s}_val_{d}", .{ base, n });
        if (!shadowsEnclosingDecl(self, cand) and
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
pub fn pickSafeWrapperParamName(
    self: *CppTranslator,
    raw: []const u8,
    extra_forbidden: *const std.StringHashMapUnmanaged(void),
    used_params: *const std.StringHashMapUnmanaged(void),
) ![]const u8 {
    if (!shadowsEnclosingDecl(self, raw) and
        !extra_forbidden.contains(raw) and
        !used_params.contains(raw) and
        !std.mem.eql(u8, raw, "self"))
    {
        return raw;
    }
    const first = try self.arena.print("{s}_val", .{raw});
    if (!shadowsEnclosingDecl(self, first) and
        !extra_forbidden.contains(first) and
        !used_params.contains(first) and
        !std.mem.eql(u8, first, "self"))
    {
        return first;
    }
    var n: usize = 2;
    while (true) : (n += 1) {
        const cand = try self.arena.print("{s}_val_{d}", .{ raw, n });
        if (!shadowsEnclosingDecl(self, cand) and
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
pub fn collectResolvedFnLocalNames(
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
        try collectResolvedFnLocalNames(self, c, names);
    }
}

/// Pushes the resolved parameter/local/binding identifiers of the current
/// function/method/test/lambda onto `enclosing_fn_locals` before emitting its
/// body so nested lambdas' reassigned `_arg` params never shadow outer locals.
pub fn pushEnclosingFnLocals(
    self: *CppTranslator,
    body_opt: ?std.json.Value,
    params: []const Decls.ParamInfo,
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
        try collectResolvedFnLocalNames(self, bs, &set);
    }
    try self.enclosing_fn_locals.append(self.arena, set);
}

/// Picks a reassigned-parameter shadow name (`<p>_arg`, `<p>_arg_1`, ...)
/// guaranteed not to collide with any other parameter/local in the function,
/// any outer enclosing function/lambda local (`enclosing_fn_locals`), OR any
/// enclosing Zig container declaration (methods, constants, types, namespaces,
/// file-scope globals, or active `@This()` aliases).
pub fn pickUniqueParamShadowName(
    self: *CppTranslator,
    pname: []const u8,
    used: *const std.StringHashMapUnmanaged(void),
) ![]const u8 {
    const base = try self.arena.print("{s}_arg", .{pname});
    if (!used.contains(base) and !shadowsEnclosingDecl(self, base) and !shadowsEnclosingFnLocal(self, base)) return base;
    var suffix: usize = 1;
    while (true) : (suffix += 1) {
        const cand = try self.arena.print("{s}_arg_{d}", .{ pname, suffix });
        if (!used.contains(cand) and !shadowsEnclosingDecl(self, cand) and !shadowsEnclosingFnLocal(self, cand)) return cand;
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
            const ret_qt = std.mem.trim(u8, Types.extractReturnType(ClangAst.getQualType(node)), " \t");
            if (std.mem.eql(u8, ret_qt, "void")) {
                if (AstUtils.findCompoundStmt(node)) |bs| {
                    if (subtreeHasTestAssert(self, bs)) {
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
        try indexErrorReturningFns(self, c);
    }
}

fn subtreeHasTestAssert(self: *const CppTranslator, node: std.json.Value) bool {
    const k = ClangAst.getKind(node);
    const inner = ClangAst.getInner(node);
    if (std.mem.eql(u8, k, "CallExpr") and inner.len >= 1) {
        if (AstUtils.findCalleeName(inner[0])) |cname| {
            if (std.mem.startsWith(u8, cname, "__zest_expect_")) return true;
        }
        if (AstUtils.findCalleeRefId(inner[0])) |cid| {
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
        if (subtreeHasTestAssert(self, c)) return true;
    }
    return false;
}

/// Keeps `indexed_ptr_ids` consistent between VTable interface methods and
/// concrete overriding methods in derived classes.
fn syncDerivedInterfaceParamPtrs(self: *CppTranslator, decls: []const std.json.Value) !void {
    for (decls) |decl| {
        try syncDerivedNode(self, decl);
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
        try syncDerivedNode(self, c);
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
    var cstr_flags: std.ArrayList(bool) = .empty;
    var param_ids: std.ArrayList([]const u8) = .empty;
    var default_exprs: std.ArrayList(?std.json.Value) = .empty;
    var has_any_default = false;
    var count: usize = 0;

    for (ClangAst.getInner(fn_node)) |child| {
        if (std.mem.eql(u8, ClangAst.getKind(child), "ParmVarDecl")) {
            const qt = ClangAst.getQualType(child);
            const dqt = ClangAst.getDesugaredQualType(child);
            const is_ref = Types.isReferenceType(qt) or Types.isReferenceType(dqt);
            const is_ptr = Types.isPointerType(qt) or Types.isPointerType(dqt);
            const is_cstr = Types.isConstCharPtrType(dqt) or Types.isConstCharPtrType(qt) or Types.isConstWCharPtrType(dqt) or Types.isConstWCharPtrType(qt);
            const pid = ClangAst.getId(child);
            try self.user_decl_ids.put(self.arena, pid, {});
            try ref_flags.append(self.arena, is_ref);
            try ptr_flags.append(self.arena, is_ptr);
            try cstr_flags.append(self.arena, is_cstr);
            try param_ids.append(self.arena, pid);

            const p_inner = ClangAst.getInner(child);
            if (p_inner.len > 0) {
                try default_exprs.append(self.arena, p_inner[0]);
                has_any_default = true;
            } else {
                try default_exprs.append(self.arena, null);
            }

            if (is_ref) try self.ref_var_ids.put(self.arena, pid, {});
            if (Types.isStlLiftedType(qt) or Types.isStlLiftedType(dqt)) try self.stl_lifted_ids.put(self.arena, pid, {});
            if (Types.isStlVectorType(qt) or Types.isStlVectorType(dqt) or Types.isAnyStlStringType(qt) or Types.isAnyStlStringType(dqt)) try self.stl_vector_ids.put(self.arena, pid, {});
            if (Types.isPointerType(qt) or Types.isPointerType(dqt)) {
                const p_qt = Types.stripPtrRefQuals(qt);
                const p_dqt = Types.stripPtrRefQuals(dqt);
                if (Types.isStlVectorType(p_qt) or Types.isStlVectorType(p_dqt) or Types.isAnyStlStringType(p_qt) or Types.isAnyStlStringType(p_dqt)) {
                    try self.stl_vector_ptr_ids.put(self.arena, pid, {});
                }
                if (Types.isStlMapType(p_qt) or Types.isStlMapType(p_dqt)) {
                    try self.stl_map_ptr_ids.put(self.arena, pid, {});
                }
            }
            if (Types.isStlMapType(qt) or Types.isStlMapType(dqt)) {
                try self.stl_map_ids.put(self.arena, pid, {});
                if (Types.isStlStringKeyMapType(qt) or Types.isStlStringKeyMapType(dqt)) {
                    try self.stl_string_map_ids.put(self.arena, pid, {});
                }
            }
            if (Types.isStlStringType(qt) or Types.isStlStringType(dqt)) try self.stl_string_ids.put(self.arena, pid, {});
            if (Types.isStlWStringType(qt) or Types.isStlWStringType(dqt)) try self.stl_wstring_ids.put(self.arena, pid, {});
            if (Types.isStlOptionalType(qt) or Types.isStlOptionalType(dqt)) try self.stl_optional_ids.put(self.arena, pid, {});
            if (Types.isCheckedNumericType(qt) or Types.isCheckedNumericType(dqt)) try self.checked_numeric_ids.put(self.arena, pid, {});
            count += 1;
        }
    }
    const fn_id = ClangAst.getId(fn_node);
    try self.param_is_ref.put(self.arena, fn_id, try ref_flags.toOwnedSlice(self.arena));
    try self.fn_param_is_ptr.put(self.arena, fn_id, try ptr_flags.toOwnedSlice(self.arena));
    try self.fn_param_is_cstr.put(self.arena, fn_id, try cstr_flags.toOwnedSlice(self.arena));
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
        if (Types.isReferenceType(qt) and !AstUtils.isVTableInterfaceRefOrPtr(self, qt)) {
            try self.ref_var_ids.put(self.arena, vid, {});
        }
        if (Types.isStlLiftedType(qt) or Types.isStlLiftedType(dqt)) try self.stl_lifted_ids.put(self.arena, vid, {});
        if (Types.isStlVectorType(qt) or Types.isStlVectorType(dqt) or Types.isAnyStlStringType(qt) or Types.isAnyStlStringType(dqt)) {
            try self.stl_vector_ids.put(self.arena, vid, {});
        }
        if (Types.isStlStringType(qt) or Types.isStlStringType(dqt)) {
            try self.stl_string_ids.put(self.arena, vid, {});
        }
        if (Types.isStlWStringType(qt) or Types.isStlWStringType(dqt)) {
            try self.stl_wstring_ids.put(self.arena, vid, {});
        }
        if (Types.isStlMapType(qt) or Types.isStlMapType(dqt)) {
            try self.stl_map_ids.put(self.arena, vid, {});
            if (Types.isStlStringKeyMapType(qt) or Types.isStlStringKeyMapType(dqt)) {
                try self.stl_string_map_ids.put(self.arena, vid, {});
            }
        }
        if (Types.isPointerType(qt) or Types.isPointerType(dqt)) {
            const p_qt = Types.stripPtrRefQuals(qt);
            const p_dqt = Types.stripPtrRefQuals(dqt);
            if (Types.isStlVectorType(p_qt) or Types.isStlVectorType(p_dqt) or Types.isAnyStlStringType(p_qt) or Types.isAnyStlStringType(p_dqt)) {
                try self.stl_vector_ptr_ids.put(self.arena, vid, {});
            }
            if (Types.isStlMapType(p_qt) or Types.isStlMapType(p_dqt)) {
                try self.stl_map_ptr_ids.put(self.arena, vid, {});
            }
        }
        if (Types.isStlOptionalType(qt) or Types.isStlOptionalType(dqt)) try self.stl_optional_ids.put(self.arena, vid, {});
        if (Types.isCheckedNumericType(qt) or Types.isCheckedNumericType(dqt)) try self.checked_numeric_ids.put(self.arena, vid, {});
        if (std.mem.startsWith(u8, qt, "(lambda at ")) {
            try self.lambda_var_ids.put(self.arena, vid, {});
        }

        if (inner.len == 0 and !Types.isVaListType(qt) and !Types.isVaListType(dqt)) {
            // Uninitialized local (`var x: T = undefined;`) must be `var`
            // (except `va_list` locals initialized only via `va_start`).
            try self.mutated_var_ids.put(self.arena, vid, {});
        } else if (inner.len > 0) {
            // Non-const reference binding (`auto& field_ref = obj.member;`) takes
            // `&obj.member`, so mark the bound target expression mutated (`var`).
            if (Types.isReferenceType(qt) and !Types.isConstPointee(qt) and !AstUtils.isVTableInterfaceRefOrPtr(self, qt)) {
                try markExprMutated(self, inner[0]);
            }
            const init_unwrapped = AstUtils.unwrapCastsAndParens(inner[0]);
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
                if (AstUtils.isLambdaMutable(init_unwrapped)) {
                    try self.mutated_var_ids.put(self.arena, vid, {});
                }
            } else if (Types.isPointerType(qt)) {
                // Aliasing a `new`/`new[]` var into another pointer var (`int* saved = p;`)
                // disqualifies slice/non-null promotion so both pointers share compatible types.
                try disqualifyNewVarIfDeclRef(self, inner[0]);
                if (AstUtils.isNullLiteralExpr(inner[0])) {
                    try self.nullable_ptr_ids.put(self.arena, vid, {});
                }
                if (AstUtils.extractDeclOrMemberId(inner[0])) |src_id| {
                    try self.ptr_flow_edges.append(self.arena, .{ .dst = vid, .src = src_id });
                }
                if (!Types.isConstPointee(qt) and AstUtils.isFixedArrayDecayExpr(inner[0])) {
                    try markExprMutated(self, AstUtils.unwrapArrayToPointerDecay(inner[0]));
                }
            }
        }
        if (!Types.isPointerType(qt) and !Types.isReferenceType(qt) and
            !Types.isStlLiftedType(qt) and !Types.isStlVectorType(qt) and !Types.isAnyStlStringType(qt) and !Types.isStlOptionalType(qt) and
            AstUtils.typeHasDestructor(self, qt))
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
        const is_mut_ref = Types.isReferenceType(decomp_qt) and !Types.isConstPointee(decomp_qt);
        var init_expr: ?std.json.Value = null;
        for (inner) |c| {
            if (std.mem.eql(u8, ClangAst.getKind(c), "BindingDecl")) {
                const bid = ClangAst.getId(c);
                if (bid.len > 0) {
                    try self.user_decl_ids.put(self.arena, bid, {});
                    if (is_mut_ref) {
                        try self.ref_var_ids.put(self.arena, bid, {});
                    }
                    const bqt = AstUtils.getBindingQualType(c);
                    const bdqt = AstUtils.getBindingDesugaredQualType(c);
                    if (Types.isStlLiftedType(bqt) or Types.isStlLiftedType(bdqt)) try self.stl_lifted_ids.put(self.arena, bid, {});
                    if (Types.isStlVectorType(bqt) or Types.isStlVectorType(bdqt) or Types.isAnyStlStringType(bqt) or Types.isAnyStlStringType(bdqt)) try self.stl_vector_ids.put(self.arena, bid, {});
                    if (Types.isStlStringType(bqt) or Types.isStlStringType(bdqt)) try self.stl_string_ids.put(self.arena, bid, {});
                    if (Types.isStlWStringType(bqt) or Types.isStlWStringType(bdqt)) try self.stl_wstring_ids.put(self.arena, bid, {});
                    if (Types.isStlOptionalType(bqt) or Types.isStlOptionalType(bdqt)) try self.stl_optional_ids.put(self.arena, bid, {});
                }
            } else if (init_expr == null) {
                init_expr = c;
            }
        }
        if (init_expr) |ie| {
            if (is_mut_ref) {
                try markExprMutated(self, ie);
            }
            try analyzeUsage(self, ie);
        }
        return;
    } else if (std.mem.eql(u8, kind, "DeclRefExpr")) {
        if (ClangAst.getRefDecl(node)) |rd| {
            const rid = ClangAst.getId(rd);
            const rkind = ClangAst.getKind(rd);
            if (rid.len > 0) {
                if (std.mem.eql(u8, rkind, "BindingDecl")) {
                    try self.used_binding_ids.put(self.arena, rid, {});
                } else if (std.mem.eql(u8, rkind, "VarDecl") or std.mem.eql(u8, rkind, "ParmVarDecl")) {
                    try self.used_local_var_ids.put(self.arena, rid, {});
                }
            }
        }
    } else if (std.mem.eql(u8, kind, "VAArgExpr")) {
        // `@cVaArg(&ap, T)` mutates the `va_list` argument in place.
        if (inner.len >= 1) {
            try markExprMutated(self, inner[0]);
        }
    } else if (std.mem.eql(u8, kind, "CXXCtorInitializer")) {
        if (ClangAst.getAnyInitId(node)) |dst_id| {
            if (inner.len > 0) {
                if (AstUtils.extractDeclOrMemberId(inner[0])) |src_id| {
                    try self.ptr_flow_edges.append(self.arena, .{ .dst = dst_id, .src = src_id });
                }
            }
        }
    } else if (std.mem.eql(u8, kind, "ReturnStmt")) {
        if (inner.len > 0) {
            try disqualifyNewVarIfDeclRef(self, inner[0]);
            if (AstUtils.extractReturnedVarId(inner[0])) |rid| {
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
        if ((Types.isSpanType(qt) or Types.isSpanType(dqt)) and !Types.isConstSpanType(dqt) and !Types.isConstSpanType(qt)) {
            if (inner.len >= 1) {
                const a0 = AstUtils.unwrapCastsAndParens(inner[0]);
                const a0_qt = ClangAst.getQualType(a0);
                const a0_dqt = ClangAst.getDesugaredQualType(a0);
                if (!AstUtils.isSpanExpr(self, inner[0]) and
                    (Types.isFixedArrayType(a0_qt) or Types.isFixedArrayType(a0_dqt) or Types.isStdArrayType(a0_qt) or Types.isStdArrayType(a0_dqt)))
                {
                    try markExprMutated(self, inner[0]);
                }
            }
        }
        // Passing a local variable to a non-const lvalue reference constructor parameter
        // on a real user/external class (`RefHolder(const int& c, int& m, ...)` -> `&m`)
        // requires `var`. Skip natively-lifted STL/vocabulary types (`std::optional`,
        // `std::span`, `std::vector`, etc.) whose constructors lower by value/slice.
        const is_lifted_ctor = Types.isSpanType(qt) or Types.isSpanType(dqt) or
            Types.isStringViewType(qt) or Types.isStringViewType(dqt) or
            Types.isStlWStringViewType(qt) or Types.isStlWStringViewType(dqt) or
            Types.isStlOptionalType(qt) or Types.isStlOptionalType(dqt) or
            Types.isStlVectorType(qt) or Types.isStlVectorType(dqt) or
            Types.isAnyStlStringType(qt) or Types.isAnyStlStringType(dqt) or
            Types.isStlMapType(qt) or Types.isStlMapType(dqt) or
            Types.isStlSetType(qt) or Types.isStlSetType(dqt) or
            Types.isStlPairType(qt) or Types.isStlPairType(dqt) or
            Types.isStlTupleType(qt) or Types.isStlTupleType(dqt) or
            Types.isSmartPtrType(qt) or Types.isSmartPtrType(dqt) or
            Types.isCheckedNumericType(qt) or Types.isCheckedNumericType(dqt) or
            Types.isStrictNumericType(qt) or Types.isStrictNumericType(dqt) or
            Types.isStdArrayType(qt) or Types.isStdArrayType(dqt) or
            Types.isStlIterType(qt) or Types.isStlIterType(dqt);
        if (!is_lifted_ctor) {
            const ctor_ty = ClangAst.getCtorType(node);
            if (ctor_ty.len > 0) {
                for (inner, 0..) |arg, idx| {
                    if (Types.fnParamIsNonConstRef(ctor_ty, idx)) {
                        try markExprMutated(self, arg);
                    }
                }
            }
        }
        // Move-constructing a lifted `std::vector` / `std::string` / `std::map`
        // resets the moved-from source (`src = .empty`), so mark `src` mutated
        // ONLY when the destination actually owns a lifted container (not `std::variant`).
        if (inner.len == 1 and
            (Types.isStlVectorType(qt) or Types.isStlVectorType(dqt) or Types.isAnyStlStringType(qt) or Types.isAnyStlStringType(dqt) or Types.isStlMapType(qt) or Types.isStlMapType(dqt)))
        {
            if (AstUtils.extractStdMoveArg(inner[0])) |moved_src| {
                try markExprMutated(self, moved_src);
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
                if (Types.isReferenceType(lv_qt) and !Types.isConstPointee(lv_qt) and !AstUtils.isSpanExpr(self, range_e.?)) {
                    try markExprMutated(self, range_e.?);
                }
            }
            // Analyze loop variable metadata, range expression, and body explicitly
            // WITHOUT letting `VarDecl`'s `inner.len == 0` rule falsely mark an
            // uninstantiated template range-for loop var (`for (auto x : v)`) mutated!
            if (loop_v) |lv| {
                const lvk = ClangAst.getKind(lv);
                if (std.mem.eql(u8, lvk, "DecompositionDecl")) {
                    try analyzeUsage(self, lv);
                } else if (std.mem.eql(u8, lvk, "VarDecl")) {
                    const lvid = ClangAst.getId(lv);
                    const lv_qt = ClangAst.getQualType(lv);
                    const lv_dqt = ClangAst.getDesugaredQualType(lv);
                    if (lvid.len > 0) try self.user_decl_ids.put(self.arena, lvid, {});
                    if (Types.isReferenceType(lv_qt) and !AstUtils.isVTableInterfaceRefOrPtr(self, lv_qt)) {
                        try self.ref_var_ids.put(self.arena, lvid, {});
                    }
                    if (Types.isStlLiftedType(lv_qt) or Types.isStlLiftedType(lv_dqt)) try self.stl_lifted_ids.put(self.arena, lvid, {});
                    if (Types.isStlVectorType(lv_qt) or Types.isStlVectorType(lv_dqt) or Types.isAnyStlStringType(lv_qt) or Types.isAnyStlStringType(lv_dqt)) {
                        try self.stl_vector_ids.put(self.arena, lvid, {});
                    }
                    if (Types.isStlStringType(lv_qt) or Types.isStlStringType(lv_dqt)) try self.stl_string_ids.put(self.arena, lvid, {});
                    if (Types.isStlWStringType(lv_qt) or Types.isStlWStringType(lv_dqt)) try self.stl_wstring_ids.put(self.arena, lvid, {});
                    if (Types.isStlOptionalType(lv_qt) or Types.isStlOptionalType(lv_dqt)) try self.stl_optional_ids.put(self.arena, lvid, {});
                }
            }
            if (range_e) |re| try analyzeUsage(self, re);
            try analyzeUsage(self, inner[inner.len - 1]);
            return;
        }
    } else if (std.mem.eql(u8, kind, "ImplicitCastExpr")) {
        const cast_kind = ClangAst.getStr(node, "castKind") orelse "";
        if (std.mem.eql(u8, cast_kind, "PointerToBoolean") and inner.len >= 1) {
            try disqualifyNewVarIfDeclRef(self, inner[0]);
            try markPtrNullable(self, inner[0]);
        }
        if ((std.mem.eql(u8, cast_kind, "DerivedToBase") or
            std.mem.eql(u8, cast_kind, "UncheckedDerivedToBase")) and inner.len >= 1)
        {
            const dst_qt = ClangAst.getQualType(node);
            const base_clean = Types.stripTypeQualifiers(dst_qt);
            const needs_mut = if (self.vtable_interfaces.get(base_clean)) |iface|
                !iface.all_const
            else
                (Types.isPointerType(dst_qt) or Types.isReferenceType(dst_qt)) and
                    !Types.isConstPointee(dst_qt) and !std.mem.startsWith(u8, std.mem.trimStart(u8, dst_qt, " "), "const ");
            if (needs_mut) {
                var target = AstUtils.unwrapCastsAndParens(inner[0]);
                const is_addr_of = std.mem.eql(u8, ClangAst.getKind(target), "UnaryOperator") and
                    std.mem.eql(u8, ClangAst.getStr(target, "opcode") orelse "", "&");
                if (is_addr_of) {
                    const u_in = ClangAst.getInner(target);
                    if (u_in.len >= 1) target = u_in[0];
                    try markExprMutated(self, target);
                } else if (!Types.isPointerType(ClangAst.getQualType(inner[0]))) {
                    // Value-to-base conversion (`Derived` -> `Base&`) mutates value `target`,
                    // whereas pointer conversion (`Derived*` -> `Base*`) never mutates the pointer binding itself!
                    try markExprMutated(self, target);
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
                        try indexParams(self, m);
                    }
                } else if (std.mem.eql(u8, mk, "FieldDecl")) {
                    if (field_idx < cap_exprs.len) {
                        const fqt = ClangAst.getQualType(m);
                        if (Types.isReferenceType(fqt) and !std.mem.startsWith(u8, fqt, "const ")) {
                            try markExprMutated(self, cap_exprs[field_idx]);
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
        if (AstUtils.isAssignmentOp(op) and inner.len >= 1) {
            try markExprMutated(self, inner[0]);
            // Direct reassignment of a `new`/`new[]` pointer disqualifies `[]T`/`*T`.
            try disqualifyNewVarIfDeclRef(self, inner[0]);
            if (inner.len >= 2) {
                // Follow chained assignments (`a = b = 0;`, `a = b = ptr;`) so
                // nullability and pointer-flow edges propagate to outer targets.
                var chain_rhs = inner[1];
                var chain_src = inner[1];
                var first_chain = true;
                var chain_depth: usize = 0;
                while (chain_depth < 16) : (chain_depth += 1) {
                    const cu = AstUtils.unwrapCastsAndParens(chain_rhs);
                    if (std.mem.eql(u8, ClangAst.getKind(cu), "BinaryOperator") and
                        std.mem.eql(u8, ClangAst.getStr(cu, "opcode") orelse "", "="))
                    {
                        const cin = ClangAst.getInner(cu);
                        if (cin.len == 2) {
                            if (first_chain) {
                                chain_src = cin[0];
                                first_chain = false;
                            }
                            chain_rhs = cin[1];
                            continue;
                        }
                    }
                    break;
                }
                if (AstUtils.isNullLiteralExpr(chain_rhs)) {
                    try markPtrNullable(self, inner[0]);
                }
                if (Types.isPointerType(ClangAst.getQualType(inner[0]))) {
                    try disqualifyNewVarIfDeclRef(self, chain_src);
                    if (AstUtils.extractDeclOrMemberId(inner[0])) |dst_id| {
                        if (AstUtils.extractDeclOrMemberId(chain_src)) |src_id| {
                            try self.ptr_flow_edges.append(self.arena, .{ .dst = dst_id, .src = src_id });
                        }
                    }
                }
                // Assigning a user free function (`&my_jpeg_error_exit` / `my_fn`)
                // to a function-pointer field on an external C struct requires
                // `callconv(.c)` on the callback function in Zig.
                const lhs_cb_u = AstUtils.unwrapCastsAndParens(inner[0]);
                if (std.mem.eql(u8, ClangAst.getKind(lhs_cb_u), "MemberExpr")) {
                    const mid_cb = ClangAst.getReferencedMemberDeclId(lhs_cb_u) orelse "";
                    const lqt_cb = ClangAst.getQualType(lhs_cb_u);
                    const ldqt_cb = ClangAst.getDesugaredQualType(lhs_cb_u);
                    if ((mid_cb.len == 0 or !self.user_decl_ids.contains(mid_cb)) and
                        (Types.findTopLevelFnPtrMarker(lqt_cb) != null or Types.findTopLevelFnPtrMarker(ldqt_cb) != null))
                    {
                        const rhs_cb = AstUtils.unwrapCastsAndParens(AstUtils.unwrapFunctionDecay(inner[1]));
                        const fn_ref = if (std.mem.eql(u8, ClangAst.getKind(rhs_cb), "UnaryOperator") and
                            std.mem.eql(u8, ClangAst.getStr(rhs_cb, "opcode") orelse "", "&") and
                            ClangAst.getInner(rhs_cb).len == 1)
                            AstUtils.unwrapCastsAndParens(ClangAst.getInner(rhs_cb)[0])
                        else
                            rhs_cb;
                        if (std.mem.eql(u8, ClangAst.getKind(fn_ref), "DeclRefExpr")) {
                            if (ClangAst.getRefDecl(fn_ref)) |rd| {
                                const fn_id = ClangAst.getId(rd);
                                if (fn_id.len > 0 and self.user_decl_ids.contains(fn_id) and
                                    std.mem.eql(u8, ClangAst.getKind(rd), "FunctionDecl"))
                                {
                                    // If the target field uses an indexed external typedef explicitly
                                    // declared outside `extern "C"` (e.g. inside nested `extern "C++"`),
                                    // do NOT force `callconv(.c)` onto the assigned C++ callback!
                                    const clean_cb_td = Types.stripTypeQualifiers(lqt_cb);
                                    const is_non_c_ext_typedef = blk_nc: {
                                        if (clean_cb_td.len > 0 and Types.isSimpleIdent(clean_cb_td)) {
                                            if (self.ext_sym_by_name.get(clean_cb_td)) |sym| {
                                                if (sym.kind == .typedef and !sym.is_extern_c) break :blk_nc true;
                                            }
                                        }
                                        break :blk_nc false;
                                    };
                                    if (!is_non_c_ext_typedef) {
                                        try self.c_callback_fn_ids.put(self.arena, fn_id, {});
                                        if (clean_cb_td.len > 0 and Types.isSimpleIdent(clean_cb_td)) {
                                            try self.extern_c_cb_typedefs.put(self.arena, clean_cb_td, {});
                                        }
                                        // Propagate across forward-decl <-> out-of-line definition chains
                                        // so `void cb(void*);` assigned before its definition still gets
                                        // `callconv(.c)` when the definition is emitted.
                                        if (self.out_of_line_defs.get(fn_id)) |def_n| {
                                            const def_id = ClangAst.getId(def_n);
                                            if (def_id.len > 0) try self.c_callback_fn_ids.put(self.arena, def_id, {});
                                        }
                                        var walk_id: ?[]const u8 = fn_id;
                                        var hop: usize = 0;
                                        while (walk_id != null and hop < 8) : (hop += 1) {
                                            const cur_n = self.decl_nodes_by_id.get(walk_id.?) orelse break;
                                            const prev_id = ClangAst.getStr(cur_n, "previousDecl") orelse break;
                                            try self.c_callback_fn_ids.put(self.arena, prev_id, {});
                                            if (self.out_of_line_defs.get(prev_id)) |def_n| {
                                                const def_id = ClangAst.getId(def_n);
                                                if (def_id.len > 0) try self.c_callback_fn_ids.put(self.arena, def_id, {});
                                            }
                                            walk_id = prev_id;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if ((std.mem.eql(u8, op, "==") or std.mem.eql(u8, op, "!=")) and inner.len >= 2) {
            if (AstUtils.isNullLiteralExpr(inner[0])) {
                try disqualifyNewVarIfDeclRef(self, inner[1]);
                try markPtrNullable(self, inner[1]);
            } else if (AstUtils.isNullLiteralExpr(inner[1])) {
                try disqualifyNewVarIfDeclRef(self, inner[0]);
                try markPtrNullable(self, inner[0]);
            }
        }
        if ((std.mem.eql(u8, op, "+") or std.mem.eql(u8, op, "-") or
            std.mem.eql(u8, op, "+=") or std.mem.eql(u8, op, "-=")) and inner.len >= 1)
        {
            if (Types.isPointerType(ClangAst.getQualType(inner[0])) or Types.isPointerType(ClangAst.getDesugaredQualType(inner[0]))) {
                try markPtrIndexed(self, inner[0]);
                try disqualifyNewVarIfDeclRef(self, inner[0]);
            }
        }
    } else if (std.mem.eql(u8, kind, "UnaryOperator")) {
        const op = ClangAst.getStr(node, "opcode") orelse "";
        if ((std.mem.eql(u8, op, "++") or std.mem.eql(u8, op, "--") or
            std.mem.eql(u8, op, "&")) and inner.len >= 1)
        {
            try markExprMutated(self, inner[0]);
            if ((std.mem.eql(u8, op, "++") or std.mem.eql(u8, op, "--")) and
                (Types.isPointerType(ClangAst.getQualType(inner[0])) or Types.isPointerType(ClangAst.getDesugaredQualType(inner[0]))))
            {
                try markPtrIndexed(self, inner[0]);
                try disqualifyNewVarIfDeclRef(self, inner[0]);
            }
        }
    } else if (std.mem.eql(u8, kind, "ArraySubscriptExpr")) {
        if (inner.len >= 1) {
            try markPtrIndexed(self, inner[0]);
        }
    } else if (std.mem.eql(u8, kind, "CXXMemberCallExpr")) {
        if (inner.len >= 1 and std.mem.eql(u8, ClangAst.getKind(inner[0]), "MemberExpr")) {
            const mexpr = inner[0];
            const mdecl_id = ClangAst.getReferencedMemberDeclId(mexpr) orelse "";
            const mname = ClangAst.getStr(mexpr, "name") orelse "";
            const m_inner = ClangAst.getInner(mexpr);
            const is_lifted_readonly = m_inner.len >= 1 and
                ExternalDecls.isLiftedReadOnlyMemberCall(self, m_inner[0], mname);
            const is_const_call = self.method_is_const.contains(mdecl_id) or
                AstUtils.isBaseConstCast(mexpr) or
                is_lifted_readonly;
            if (!is_const_call) {
                // Only value receivers (`obj.mutMethod()`) require `var obj` in Zig;
                // pointer receivers (`ptr->mutMethod()` with `isArrow == true`) mutate
                // the pointee, NOT the pointer binding itself (unless decaying a fixed array).
                const m_is_arrow = ClangAst.getBool(mexpr, "isArrow");
                if (m_inner.len >= 1) {
                    if (!m_is_arrow) {
                        try markExprMutated(self, m_inner[0]);
                    } else if (AstUtils.isFixedArrayDecayExpr(m_inner[0])) {
                        try markExprMutated(self, AstUtils.unwrapArrayToPointerDecay(m_inner[0]));
                    }
                }
            }
            if (self.param_is_ref.get(mdecl_id)) |ref_flags| {
                for (inner[1..], 0..) |arg, idx| {
                    if (idx < ref_flags.len and ref_flags[idx] and !AstUtils.isArgConstRef(arg)) {
                        try markExprMutated(self, arg);
                    }
                }
            } else if (self.ext_method_by_id.get(mdecl_id)) |em| {
                for (inner[1..], 0..) |arg, idx| {
                    if (Types.fnParamIsNonConstRef(em.qual_type, idx)) {
                        try markExprMutated(self, arg);
                    }
                }
            }
            if (self.fn_param_ids.get(mdecl_id)) |pids| {
                for (inner[1..], 0..) |arg, idx| {
                    if (idx < pids.len and AstUtils.isExprIndexedOrArrayPtr(self, arg)) {
                        try self.indexed_ptr_ids.put(self.arena, pids[idx], {});
                    }
                }
            }
            // Passing a fixed-size array by pointer decay to a non-const pointer
            // parameter of a member function (e.g. `self.points(pt)` where `pts: T*`)
            // requires `var pt: [N]T` so `&pt` coerces to `[*]T`.
            for (inner[1..]) |arg| {
                const aqt = ClangAst.getQualType(arg);
                const adqt = ClangAst.getDesugaredQualType(arg);
                if ((Types.isPointerType(aqt) or Types.isPointerType(adqt)) and
                    !Types.isConstPointee(aqt) and !Types.isConstPointee(adqt) and
                    AstUtils.isFixedArrayDecayExpr(arg))
                {
                    try markExprMutated(self, AstUtils.unwrapArrayToPointerDecay(arg));
                }
            }
        }
    } else if (std.mem.eql(u8, kind, "InitListExpr")) {
        for (inner) |elem| {
            const eq = ClangAst.getQualType(elem);
            if (Types.isPointerType(eq) and !Types.isConstPointee(eq) and AstUtils.isFixedArrayDecayExpr(elem)) {
                try markExprMutated(self, AstUtils.unwrapArrayToPointerDecay(elem));
            }
        }
        // Propagate `null` / `nullptr` initializers inside struct aggregate
        // initializers (e.g. `{ false, nullptr, 0 }`) onto the target struct's
        // `FieldDecl` IDs so indexed pointer fields widen to `?[*]T`.
        const il_qt = Types.stripTypeQualifiers(ClangAst.getQualType(node));
        const il_dqt = Types.stripTypeQualifiers(ClangAst.getDesugaredQualType(node));
        const fids_opt = self.record_field_ids.get(il_qt) orelse
            self.record_field_ids.get(il_dqt) orelse
            self.record_field_ids.get(Types.bareNameAfterColons(il_qt));
        if (fids_opt) |fids| {
            for (inner, 0..) |c, idx| {
                if (idx < fids.len and fids[idx].len > 0 and AstUtils.isNullLiteralExpr(c)) {
                    try self.nullable_ptr_ids.put(self.arena, fids[idx], {});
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
            const call_cid = AstUtils.findCalleeRefId(inner[0]);
            const call_cname = AstUtils.findCalleeName(inner[0]) orelse "";
            const is_lifted_stl_algo = (call_cid == null or !self.user_decl_ids.contains(call_cid.?)) and
                (std.mem.eql(u8, call_cname, "equal") or
                    std.mem.eql(u8, call_cname, "copy") or
                    std.mem.eql(u8, call_cname, "fill") or
                    std.mem.eql(u8, call_cname, "Copy") or
                    std.mem.eql(u8, call_cname, "Fill"));
            if (!is_lifted_stl_algo) {
                for (inner[1..]) |arg| {
                    const aqt = ClangAst.getQualType(arg);
                    if (Types.isPointerType(aqt) and !Types.isConstPointee(aqt) and AstUtils.isFixedArrayDecayExpr(arg)) {
                        try markExprMutated(self, AstUtils.unwrapArrayToPointerDecay(arg));
                    }
                }
            }
            if (AstUtils.findCalleeName(inner[0])) |cname| {
                if (std.mem.eql(u8, cname, "Copy") and inner.len == 3 and
                    AstUtils.isCopyableContainerExpr(self, inner[1]) and AstUtils.isCopyableContainerExpr(self, inner[2]))
                {
                    if (!AstUtils.isSpanExpr(self, inner[2])) try markExprMutated(self, inner[2]);
                } else if ((std.mem.eql(u8, cname, "Fill") or std.mem.eql(u8, cname, "fill")) and
                    inner.len == 3 and AstUtils.isCopyableContainerExpr(self, inner[1]))
                {
                    if (!AstUtils.isSpanExpr(self, inner[1])) try markExprMutated(self, inner[1]);
                } else if (std.mem.eql(u8, cname, "copy") and inner.len == 4) {
                    if (AstUtils.extractBeginEndTarget(inner[3])) |be| {
                        if (!AstUtils.isSpanExpr(self, be.target)) try markExprMutated(self, be.target);
                    } else if (!AstUtils.isSpanExpr(self, inner[3])) {
                        try markExprMutated(self, inner[3]);
                    }
                } else if (std.mem.eql(u8, cname, "fill") and inner.len == 4) {
                    if (AstUtils.extractBeginEndTarget(inner[1])) |be| {
                        if (!AstUtils.isSpanExpr(self, be.target)) try markExprMutated(self, be.target);
                    } else if (AstUtils.isFixedArrayDecayExpr(inner[1])) {
                        try markExprMutated(self, AstUtils.unwrapArrayToPointerDecay(inner[1]));
                    } else if (!AstUtils.isSpanExpr(self, inner[1])) {
                        try markExprMutated(self, inner[1]);
                    }
                } else if (std.mem.eql(u8, cname, "swap") and inner.len >= 3) {
                    try markExprMutated(self, inner[1]);
                    try markExprMutated(self, inner[2]);
                } else if ((std.mem.eql(u8, cname, "__builtin_va_start") or std.mem.eql(u8, cname, "va_start")) and inner.len >= 2) {
                    try markExprMutated(self, AstUtils.unwrapArrayToPointerDecay(inner[1]));
                } else if ((std.mem.eql(u8, cname, "__builtin_va_copy") or std.mem.eql(u8, cname, "va_copy")) and inner.len >= 3) {
                    try markExprMutated(self, AstUtils.unwrapArrayToPointerDecay(inner[1]));
                    try markExprMutated(self, AstUtils.unwrapArrayToPointerDecay(inner[2]));
                } else if ((std.mem.eql(u8, cname, "__builtin_va_end") or std.mem.eql(u8, cname, "va_end")) and inner.len >= 2) {
                    try markExprMutated(self, AstUtils.unwrapArrayToPointerDecay(inner[1]));
                }
            }
            if (AstUtils.findCalleeRefId(inner[0])) |cid| {
                if (self.param_is_ref.get(cid)) |ref_flags| {
                    for (inner[1..], 0..) |arg, idx| {
                        if (idx < ref_flags.len and ref_flags[idx] and !AstUtils.isArgConstRef(arg)) {
                            try markExprMutated(self, arg);
                        }
                    }
                } else if (self.ext_sym_by_id.get(cid)) |es| {
                    if (es.kind == .function and es.qual_type.len > 0) {
                        for (inner[1..], 0..) |arg, idx| {
                            if (Types.fnParamIsNonConstRef(es.qual_type, idx)) {
                                try markExprMutated(self, arg);
                            }
                        }
                    }
                }
                if (self.fn_param_ids.get(cid)) |pids| {
                    for (inner[1..], 0..) |arg, idx| {
                        if (idx < pids.len and AstUtils.isExprIndexedOrArrayPtr(self, arg)) {
                            try self.indexed_ptr_ids.put(self.arena, pids[idx], {});
                        }
                    }
                }
            }
        }
    } else if (std.mem.eql(u8, kind, "CXXOperatorCallExpr")) {
        if (inner.len >= 2) {
            const op_name = AstUtils.findCalleeName(inner[0]) orelse "";
            // Reassignment or compound assignment on any lifted/external type
            // (e.g. `data = data.subspan(fill)`, `pitch *= width`) mutates LHS!
            // Also `std::map::operator[]` (`m[k]`, `h.m[k]`) default-inserts on miss
            // and `std::mt19937::operator()` (`rng()`) advances PRNG state!
            const lhs_qt_op = ClangAst.getQualType(inner[1]);
            const lhs_dqt_op = ClangAst.getDesugaredQualType(inner[1]);
            if (std.mem.eql(u8, op_name, "operator=") or AstUtils.isCompoundAssignOpName(op_name) or
                std.mem.eql(u8, op_name, "operator++") or std.mem.eql(u8, op_name, "operator--") or
                (std.mem.eql(u8, op_name, "operator[]") and AstUtils.isStlMapExpr(self, inner[1])) or
                (std.mem.eql(u8, op_name, "operator()") and (Types.isStdMt19937Type(lhs_qt_op) or Types.isStdMt19937Type(lhs_dqt_op))))
            {
                try markExprMutated(self, inner[1]);
            }
            if (std.mem.eql(u8, op_name, "operator=") and inner.len >= 3 and
                (AstUtils.isStlVectorExpr(self, inner[1]) or AstUtils.isStlMapExpr(self, inner[1])))
            {
                if (AstUtils.extractStdMoveArg(inner[2])) |moved_src| {
                    try markExprMutated(self, moved_src);
                }
            }
            // `std::ranges::fill(dst, val)` invokes `operator()` on CPO `fill`.
            if (std.mem.eql(u8, op_name, "operator()") and inner.len >= 4) {
                const cpo_name = AstUtils.findCalleeName(inner[1]) orelse "";
                if (std.mem.eql(u8, cpo_name, "fill")) {
                    if (!AstUtils.isSpanExpr(self, inner[2])) try markExprMutated(self, inner[2]);
                }
            }
            var handled_op_callee = false;
            if (AstUtils.findCalleeRefId(inner[0])) |cid| {
                const is_mem = self.member_op_ids.contains(cid);
                if (is_mem or self.user_decl_ids.contains(cid) or self.param_is_ref.contains(cid)) {
                    handled_op_callee = true;
                    if (is_mem and !self.method_is_const.contains(cid)) {
                        try markExprMutated(self, inner[1]);
                    }
                    if (self.param_is_ref.get(cid)) |ref_flags| {
                        const arg_slice = if (is_mem) inner[2..] else inner[1..];
                        for (arg_slice, 0..) |arg, idx| {
                            if (idx < ref_flags.len and ref_flags[idx] and !AstUtils.isArgConstRef(arg)) {
                                try markExprMutated(self, arg);
                            }
                        }
                    }
                } else if (self.ext_method_by_id.get(cid)) |em| {
                    handled_op_callee = true;
                    if (!em.is_const) try markExprMutated(self, inner[1]);
                    for (inner[2..], 0..) |arg, idx| {
                        if (Types.fnParamIsNonConstRef(em.qual_type, idx)) {
                            try markExprMutated(self, arg);
                        }
                    }
                } else if (self.ext_sym_by_id.get(cid)) |es| {
                    if (es.kind == .function and es.qual_type.len > 0) {
                        handled_op_callee = true;
                        for (inner[1..], 0..) |arg, idx| {
                            if (Types.fnParamIsNonConstRef(es.qual_type, idx)) {
                                try markExprMutated(self, arg);
                            }
                        }
                    }
                }
            }
            // Fallback for unindexed stdlib stream extraction (`std::istream >> x`),
            // ONLY when the callee was not already resolved via user/external signatures
            // so user-defined `const` bitshift `operator>>(int shift) const` never
            // falsely marks its receiver or shift count mutated.
            if (!handled_op_callee and std.mem.eql(u8, op_name, "operator>>")) {
                try markExprMutated(self, inner[1]);
                if (inner.len >= 3) try markExprMutated(self, inner[2]);
            }
        }
    }

    for (inner) |child| {
        try analyzeUsage(self, child);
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
    const u = AstUtils.unwrapCastsAndParens(expr);
    if (std.mem.eql(u8, ClangAst.getKind(u), "DeclRefExpr")) {
        if (ClangAst.getRefDecl(u)) |rd| {
            const rid = ClangAst.getId(rd);
            if (rid.len > 0) try self.disqualified_new_vars.put(self.arena, rid, {});
        }
    }
}

fn markPtrNullable(self: *CppTranslator, expr: std.json.Value) !void {
    const u = AstUtils.unwrapCastsAndParens(expr);
    const k = ClangAst.getKind(u);
    if (std.mem.eql(u8, k, "DeclRefExpr")) {
        if (ClangAst.getRefDecl(u)) |rd| {
            const rid = ClangAst.getId(rd);
            if (rid.len > 0) try self.nullable_ptr_ids.put(self.arena, rid, {});
        }
    } else if (std.mem.eql(u8, k, "MemberExpr")) {
        if (ClangAst.getReferencedMemberDeclId(u)) |mid| {
            if (mid.len > 0) {
                try self.nullable_ptr_ids.put(self.arena, mid, {});
                if (!self.user_decl_ids.contains(mid)) {
                    try self.ext_nullable_field_ids.put(self.arena, mid, {});
                }
            }
        }
    }
}

fn markExprMutated(self: *CppTranslator, expr: std.json.Value) !void {
    const unwrapped = AstUtils.unwrapCastsAndParens(expr);
    const k = ClangAst.getKind(unwrapped);
    if (std.mem.eql(u8, k, "DeclRefExpr")) {
        if (ClangAst.getRefDecl(unwrapped)) |rd| {
            try self.mutated_var_ids.put(self.arena, ClangAst.getId(rd), {});
        }
    } else if (std.mem.eql(u8, k, "MemberExpr")) {
        const sub = ClangAst.getInner(unwrapped);
        if (!ClangAst.getBool(unwrapped, "isArrow")) {
            if (sub.len >= 1) try markExprMutated(self, sub[0]);
        } else if (sub.len >= 1 and AstUtils.isFixedArrayDecayExpr(sub[0])) {
            // `arr->field = val` on a fixed-size C array decays `arr` to `&arr`,
            // requiring `var arr` so `(&arr)[0]` is mutable.
            try markExprMutated(self, AstUtils.unwrapArrayToPointerDecay(sub[0]));
        }
    } else if (std.mem.eql(u8, k, "ArraySubscriptExpr")) {
        // Mutating `arr[i]` requires `var arr` ONLY for value arrays (`T[N]` /
        // `std::array`), NOT for pointers or slices (`T*` / `[]T` / `[*]T`).
        const sub = ClangAst.getInner(unwrapped);
        if (sub.len >= 1) {
            const base_u = AstUtils.unwrapCastsAndParens(sub[0]);
            const base_qt = ClangAst.getQualType(base_u);
            const base_dqt = ClangAst.getDesugaredQualType(base_u);
            if (!Types.isPointerType(base_qt) and !Types.isSpanType(base_qt) and !Types.isSpanType(base_dqt) and !AstUtils.isNewArrayExpr(self, sub[0])) {
                try markExprMutated(self, sub[0]);
            }
        }
    } else if (std.mem.eql(u8, k, "CXXReinterpretCastExpr") or std.mem.eql(u8, k, "CXXConstCastExpr")) {
        const sub = ClangAst.getInner(unwrapped);
        if (sub.len >= 1) try markExprMutated(self, sub[0]);
    } else if (std.mem.eql(u8, k, "CXXOperatorCallExpr")) {
        // Deep mutability for `std::array` subscript writes (`ctx.total[0] = 0;`,
        // `iv[i] = ct[i];`): recurse into the base value container, while NOT
        // falsely marking slice/span headers (`data[i] = 0;`) as mutated.
        const sub = ClangAst.getInner(unwrapped);
        if (sub.len >= 2) {
            const op_name = AstUtils.findCalleeName(sub[0]) orelse "";
            if (std.mem.eql(u8, op_name, "operator[]")) {
                const base_u = AstUtils.unwrapCastsAndParens(sub[1]);
                const base_qt = ClangAst.getQualType(base_u);
                const base_dqt = ClangAst.getDesugaredQualType(base_u);
                if (!Types.isPointerType(base_qt) and !Types.isSpanType(base_qt) and !Types.isSpanType(base_dqt) and !AstUtils.isStlVectorExpr(self, base_u)) {
                    try markExprMutated(self, sub[1]);
                }
            }
        }
    } else if (std.mem.eql(u8, k, "CallExpr")) {
        // Mutating `std::get<I>(t) = val;` / `std::get<T>(t) = val;` requires `var t`.
        const sub = ClangAst.getInner(unwrapped);
        if (sub.len >= 2) {
            if (AstUtils.findCalleeName(sub[0])) |cname| {
                if (std.mem.eql(u8, cname, "get")) {
                    try markExprMutated(self, sub[1]);
                }
            }
        }
    }
}

fn markPtrIndexed(self: *CppTranslator, expr: std.json.Value) !void {
    const unwrapped = AstUtils.unwrapCastsAndParens(expr);
    const k = ClangAst.getKind(unwrapped);
    if (std.mem.eql(u8, k, "DeclRefExpr")) {
        if (ClangAst.getRefDecl(unwrapped)) |rd| {
            try self.indexed_ptr_ids.put(self.arena, ClangAst.getId(rd), {});
        }
    } else if (std.mem.eql(u8, k, "MemberExpr")) {
        if (ClangAst.getReferencedMemberDeclId(unwrapped)) |mid| {
            if (mid.len > 0) {
                try self.indexed_ptr_ids.put(self.arena, mid, {});
                if (!self.user_decl_ids.contains(mid)) {
                    try self.ext_indexed_field_ids.put(self.arena, mid, {});
                }
            }
        }
    }
}

// -----------------------------------------------------------------------
// Pass 2: Emission
// -----------------------------------------------------------------------

/// Extracts parameter value expressions from a `__zest_gtest_inst_<Prefix>__<Fixture>`
/// helper function generated by `INSTANTIATE_TEST_SUITE_P(Prefix, Fixture, Values(...))`.
fn indexParamTestInstantiation(self: *CppTranslator, raw_name: []const u8, fn_node: std.json.Value) !void {
    const rest = raw_name["__zest_gtest_inst_".len..];
    const sep = std.mem.find(u8, rest, "__") orelse return;
    const prefix = rest[0..sep];
    const fixture = rest[sep + 2 ..];
    if (fixture.len == 0) return;

    var values_list: std.ArrayList(std.json.Value) = .empty;
    try AstUtils.collectValuesCallArgs(self.arena, fn_node, &values_list);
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
