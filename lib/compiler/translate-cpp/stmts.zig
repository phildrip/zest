//! Statement lowering for `CppTranslator`.
//!
//! Lowers C++ statement AST nodes into idiomatic Zig blocks and control flow:
//! - Compound scopes, `delete`, local `VarDecl`s (including `static` local
//!   storage containers, fixed-array string initialization, and RAII `defer`
//!   guards), and C++17 structured bindings (`DecompositionDecl`).
//! - `if`, `while`, `do`, `for`, range-for (`CXXForRangeStmt` over slices,
//!   arrays, `std::vector`, `std::map`, and generic iterators), `switch`, and
//!   `try`/`catch`.
//! - Expression statements, assignments, bare-union field assignments,
//!   rvalue/cross-type assignment blocks, pointer coercions, and `CHECK` /
//!   `assert` macro lifting.

const std = @import("std");
const ClangAst = @import("ClangAst.zig");
const Root = @import("CppTranslator.zig");
const CppTranslator = Root.CppTranslator;
const Indexing = @import("indexing.zig");
const ExternalDecls = @import("external_decls.zig");
const Decls = @import("decls.zig");
const Exprs = @import("exprs.zig");
const Types = @import("types.zig");
const AstUtils = @import("ast_utils.zig");

pub fn emitCompoundContents(self: *CppTranslator, compound: std.json.Value, indent: usize) anyerror!void {
    for (ClangAst.getInner(compound)) |stmt| {
        try emitStmt(self, stmt, indent);
    }
}

pub fn emitStmt(self: *CppTranslator, node: std.json.Value, indent: usize) anyerror!void {
    const kind = ClangAst.getKind(node);
    if (kind.len == 0) return;

    // Always emit statement comments as regular `//` (NEVER `///` doc comments!).
    if (!std.mem.eql(u8, kind, "ExprWithCleanups") and
        !std.mem.eql(u8, kind, "NullStmt"))
    {
        try Decls.emitNodeComments(self, node, indent, false);
    }

    if (std.mem.eql(u8, kind, "CompoundStmt")) {
        try self.writeIndent(indent);
        try self.write("{\n");
        try emitCompoundContents(self, node, indent + 1);
        try self.writeIndent(indent);
        try self.write("}\n");
    } else if (std.mem.eql(u8, kind, "DeclStmt")) {
        for (ClangAst.getInner(node)) |d| {
            const dk = ClangAst.getKind(d);
            if (std.mem.eql(u8, dk, "VarDecl")) {
                try emitLocalVarDecl(self, d, indent);
            } else if (std.mem.eql(u8, dk, "DecompositionDecl")) {
                try emitDecompositionDecl(self, d, indent);
            }
        }
    } else if (std.mem.eql(u8, kind, "ReturnStmt")) {
        const inner = ClangAst.getInner(node);
        // If returning a local RAII/`std::vector` variable by value (or via
        // `std::move`), mark its move-guard flag before returning so `defer`
        // skips `.deinit()` on this path while still cleaning up on early returns.
        if (inner.len > 0) {
            if (AstUtils.extractReturnedVarId(inner[0])) |rid| {
                if (self.raii_moved_var_names.get(rid)) |moved_flag| {
                    try self.writeIndent(indent);
                    try self.print("{s} = true;\n", .{try Types.escapeZigIdent(self.arena, moved_flag)});
                }
            }
            // C++ allows returning an assignment/compound-assignment expression
            // (`return c &= b;`, `return *p++ = 42;`, `return x += 1;`). Zig forbids
            // assignments inside `return`, so split into `<assign>; return <outer_casts(lhs)>;`.
            // For side-effecting LHS expressions, capture `const _ret_lhs_N = &lhs;`
            // once so `*p++` / `a[i++]` is NEVER evaluated twice, and fall through to
            // the standard `return` emitter with `ret_u` substituted so outer implicit
            // casts (`IntegralToBoolean`, `IntegralToFloating`, `ret_needs_ptr_cast`)
            // are preserved intact.
            const prev_subst_target = self.expr_subst_target;
            const prev_subst_text = self.expr_subst_text;
            const prev_subst_node = self.expr_subst_node;
            defer {
                self.expr_subst_target = prev_subst_target;
                self.expr_subst_text = prev_subst_text;
                self.expr_subst_node = prev_subst_node;
            }
            var ret_u = AstUtils.unwrapCastsAndParens(inner[0]);
            // Unwrap transparent single-arg `std::optional` / smart-ptr copy
            // construction wrapping an assignment (`return (*op++) = 7;`).
            if (!willEmitZigAssignment(self, ret_u) and
                std.mem.eql(u8, ClangAst.getKind(ret_u), "CXXConstructExpr") and
                (AstUtils.isStlOptionalExpr(self, ret_u) or AstUtils.isSmartPtrExpr(self, ret_u)))
            {
                const c_in = ClangAst.getInner(ret_u);
                if (c_in.len == 1) {
                    const cand = AstUtils.unwrapCastsAndParens(c_in[0]);
                    if (willEmitZigAssignment(self, cand)) ret_u = cand;
                }
            }
            if (willEmitZigAssignment(self, ret_u)) {
                const r_in = ClangAst.getInner(ret_u);
                const lhs_opt: ?std.json.Value = if (std.mem.eql(u8, ClangAst.getKind(ret_u), "CXXOperatorCallExpr") and r_in.len >= 2)
                    r_in[1]
                else if (r_in.len >= 1)
                    r_in[0]
                else
                    null;
                if (lhs_opt) |lhs_expr| {
                    if (AstUtils.isPureLvalueExpr(lhs_expr)) {
                        try emitExprStmt(self, ret_u, indent);
                        if (self.current_fn_returns_ref) {
                            try self.writeIndent(indent);
                            try self.write("return ");
                            try Exprs.emitArgForRef(self, lhs_expr);
                            try self.write(";\n");
                            return;
                        }
                        self.expr_subst_target = AstUtils.astNodeIdentity(ret_u);
                        self.expr_subst_text = "";
                        self.expr_subst_node = lhs_expr;
                    } else {
                        const seq = self.next_blk_id;
                        self.next_blk_id += 1;
                        const ptr_name = try self.arena.print("_ret_lhs_{d}", .{seq});
                        const deref_text = try self.arena.print("{s}.*", .{ptr_name});
                        try self.writeIndent(indent);
                        try self.print("const {s} = &(", .{ptr_name});
                        try Exprs.emitExpr(self, lhs_expr);
                        try self.write(");\n");
                        self.expr_subst_target = AstUtils.astNodeIdentity(lhs_expr);
                        self.expr_subst_text = deref_text;
                        self.expr_subst_node = null;
                        try emitExprStmt(self, ret_u, indent);
                        if (self.current_fn_returns_ref) {
                            try self.writeIndent(indent);
                            try self.print("return {s};\n", .{ptr_name});
                            return;
                        }
                        self.expr_subst_target = AstUtils.astNodeIdentity(ret_u);
                        self.expr_subst_text = deref_text;
                        self.expr_subst_node = null;
                    }
                }
            }
            try self.writeIndent(indent);
            try self.write("return ");
            if (self.current_fn_returns_ref) {
                const u = AstUtils.unwrapCastsAndParens(inner[0]);
                if (std.mem.eql(u8, ClangAst.getKind(u), "UnaryOperator") and
                    std.mem.eql(u8, ClangAst.getStr(u, "opcode") orelse "", "*") and
                    ClangAst.getInner(u).len == 1 and
                    std.mem.eql(u8, ClangAst.getKind(AstUtils.unwrapCastsAndParens(ClangAst.getInner(u)[0])), "CXXThisExpr"))
                {
                    try Exprs.emitThisExpr(self);
                } else {
                    try Exprs.emitArgForRef(self, inner[0]);
                }
            } else {
                const ret_needs_ptr_cast = self.current_fn_ret_is_single_ptr and
                    !AstUtils.isNullLiteralExpr(inner[0]) and !AstUtils.isFixedArrayDecayExpr(inner[0]) and
                    (AstUtils.isExprIndexedPtr(self, inner[0]) or AstUtils.isPtrArithExpr(inner[0]) or blk_ri: {
                        const ru = AstUtils.unwrapCastsAndParens(inner[0]);
                        if (std.mem.eql(u8, ClangAst.getKind(ru), "ConditionalOperator")) {
                            const ci = ClangAst.getInner(ru);
                            if (ci.len == 3 and (AstUtils.isExprIndexedPtr(self, ci[1]) or AstUtils.isExprIndexedPtr(self, ci[2]) or
                                AstUtils.isPtrArithExpr(ci[1]) or AstUtils.isPtrArithExpr(ci[2])))
                            {
                                break :blk_ri true;
                            }
                        }
                        break :blk_ri false;
                    });
                if (ret_needs_ptr_cast) try self.write("@ptrCast(");
                try Exprs.emitExpr(self, inner[0]);
                if (ret_needs_ptr_cast) try self.write(")");
            }
            try self.write(";\n");
            return;
        }
        try self.writeIndent(indent);
        if (self.in_ctor_body) {
            // Early `return;` inside a C++ constructor returns the constructed `self`.
            try self.write("return self;\n");
        } else {
            try self.write("return;\n");
        }
    } else if (std.mem.eql(u8, kind, "IfStmt")) {
        try emitIfStmt(self, node, indent);
    } else if (std.mem.eql(u8, kind, "ForStmt")) {
        try emitForStmt(self, node, indent);
    } else if (std.mem.eql(u8, kind, "CXXForRangeStmt")) {
        try emitCXXForRangeStmt(self, node, indent);
    } else if (std.mem.eql(u8, kind, "WhileStmt")) {
        try emitWhileStmt(self, node, indent);
    } else if (std.mem.eql(u8, kind, "DoStmt")) {
        try emitDoStmt(self, node, indent);
    } else if (std.mem.eql(u8, kind, "SwitchStmt")) {
        try emitSwitchStmt(self, node, indent);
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
                try emitStmt(self, c, indent);
            }
        }
    } else if (std.mem.eql(u8, kind, "CXXTryStmt")) {
        try emitTryStmt(self, node, indent);
    } else if (std.mem.eql(u8, kind, "GotoStmt")) {
        // Zig has no unstructured `goto`; emit a clean panic statement rather than
        // falling through to `emitExprStmt` -> `undefined;`!
        try self.writeIndent(indent);
        if (self.options.emit_todos) {
            try self.write("// TODO(control-flow): unstructured C++ `goto` requires refactoring to labeled break/continue\n");
            try self.writeIndent(indent);
        }
        try self.write("@panic(\"unsupported C++ goto\");\n");
    } else if (std.mem.eql(u8, kind, "LabelStmt")) {
        const inner = ClangAst.getInner(node);
        if (inner.len > 0) try emitStmt(self, inner[0], indent);
    } else if (std.mem.eql(u8, kind, "CXXDeleteExpr")) {
        try emitDeleteStmt(self, node, indent);
    } else if (std.mem.eql(u8, kind, "ExprWithCleanups")) {
        const inner = ClangAst.getInner(node);
        if (inner.len > 0) try emitStmt(self, inner[0], indent);
    } else {
        // Expression statement (call, assignment, ++/--).
        try emitExprStmt(self, node, indent);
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
        if (AstUtils.isNewArrayExpr(self, target)) {
            try self.print("{s}.heap.c_allocator.free(", .{self.std_alias});
            try Exprs.emitExpr(self, target);
            try self.write(");\n");
        } else {
            // Unknown raw pointer `delete[]` fallback — cannot infer slice length.
            // Take `&target` for simple lvalues (`DeclRefExpr`/`MemberExpr`) so
            // Zig never rejects `_ = local_var;` as `pointless discard` while
            // still marking otherwise-unused parameters/locals as referenced.
            const tu = AstUtils.unwrapCastsAndParens(target);
            const tk = ClangAst.getKind(tu);
            if (std.mem.eql(u8, tk, "DeclRefExpr") or std.mem.eql(u8, tk, "MemberExpr")) {
                try self.write("_ = &");
                try Exprs.emitExpr(self, tu);
                try self.write("; // TODO(memory): free slice with known length\n");
            } else {
                try self.write("_ = ");
                try Exprs.emitExpr(self, target);
                try self.write("; // TODO(memory): free slice with known length\n");
            }
        }
    } else {
        // Ensure destroyed external pointees (`delete seam;` -> `c_allocator.destroy`)
        // upgrade from `opaque {}` to a sized `extern struct {}` so `@sizeOf(T)` works!
        _ = try ExternalDecls.resolveExternalRecordKey(self, ClangAst.getQualType(target), ClangAst.getDesugaredQualType(target));
        if (!AstUtils.exprProducesOptionalPtr(self, target)) {
            try self.print("{s}.heap.c_allocator.destroy(", .{self.std_alias});
            try Exprs.emitExpr(self, target);
            try self.write(");\n");
        } else {
            try self.write("if (");
            try Exprs.emitExpr(self, target);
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
    const eff_qt = if (Types.shouldPreferDesugaredType(qt, dqt) or
        ExternalDecls.isUnqualifiedMemberTypedefToTemplateOrQual(self, qt, dqt))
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
        if (Indexing.shadowsEnclosingDecl(self, container_name) or Indexing.shadowsEnclosingFnLocal(self, container_name)) {
            self.static_local_container_seq += 1;
            container_name = try self.arena.print("_static_{s}_{d}", .{ name, self.static_local_container_seq });
        }
        const escaped_cname = try Types.escapeZigIdent(self.arena, container_name);
        const static_path = try self.arena.print("{s}.val", .{escaped_cname});
        if (vid.len > 0) {
            try self.static_local_var_paths.put(self.arena, vid, static_path);
        }
        const eff_indexed = self.indexed_ptr_ids.contains(vid);
        const eff_nullable = self.nullable_ptr_ids.contains(vid);
        const is_ref_st = Types.isReferenceType(qt) and !AstUtils.isVTableInterfaceRefOrPtr(self, qt);
        const is_dep_auto_st = inner.len > 0 and Types.isDependentOrAutoType(eff_qt);
        const zig_ty = if (is_dep_auto_st) "" else try Types.translateTypeFull(self, eff_qt, eff_indexed, eff_nullable, false);
        const is_vec_st = (Types.isStlVectorType(qt) or Types.isStlVectorType(dqt) or Types.isAnyStlStringType(qt) or Types.isAnyStlStringType(dqt)) and !Types.isPointerType(qt) and !Types.isReferenceType(qt);
        const is_map_st = (Types.isStlMapType(qt) or Types.isStlMapType(dqt)) and !Types.isPointerType(qt) and !Types.isReferenceType(qt);
        const is_opt_st = (Types.isStlOptionalType(qt) or Types.isSmartPtrType(qt) or Types.isSmartPtrType(dqt)) and !Types.isPointerType(qt) and !Types.isReferenceType(qt);
        const comptime_init = if (inner.len == 0)
            !AstUtils.typeHasConstructor(self, qt)
        else
            (!is_ref_st and ExternalDecls.isStaticComptimeSafeInit(self, inner[0]));

        try Decls.emitNodeComments(self, node, indent, false);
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
                if (!(try tryEmitFixedArrayStringInit(self, eff_qt, inner[0]))) {
                    try Exprs.emitExpr(self, inner[0]);
                }
            } else if (is_vec_st or is_map_st) {
                try self.write(".empty");
            } else if (is_opt_st or Types.isPointerType(eff_qt)) {
                try self.write("null");
            } else if (std.mem.eql(u8, zig_ty, "bool")) {
                try self.write("false");
            } else if (Types.zigIntInfo(zig_ty) != null or Types.isFloatZigType(zig_ty)) {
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
                    try Exprs.emitArgForRef(self, inner[0]);
                } else {
                    try Exprs.emitExpr(self, inner[0]);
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
                    try Exprs.emitArgForRef(self, inner[0]);
                } else if (!(try tryEmitFixedArrayStringInit(self, eff_qt, inner[0]))) {
                    try Exprs.emitExpr(self, inner[0]);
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
    const is_vec = (Types.isStlVectorType(qt) or Types.isStlVectorType(dqt) or Types.isAnyStlStringType(qt) or Types.isAnyStlStringType(dqt)) and !Types.isPointerType(qt) and !Types.isReferenceType(qt);
    const is_map = (Types.isStlMapType(qt) or Types.isStlMapType(dqt) or Types.isStlSetType(qt) or Types.isStlSetType(dqt)) and !Types.isPointerType(qt) and !Types.isReferenceType(qt);
    const is_owned_container = is_vec or is_map;
    const is_dtor_obj = !is_owned_container and !Types.isPointerType(qt) and !Types.isReferenceType(qt) and
        !Types.isStlLiftedType(qt) and !Types.isStlLiftedType(dqt) and
        !Types.isStlOptionalType(qt) and !Types.isCheckedNumericType(dqt) and
        !Types.isSmartPtrType(qt) and !Types.isSmartPtrType(dqt) and
        !Types.isStlTupleType(qt) and !Types.isStlTupleType(dqt) and
        !Types.isStlPairType(qt) and !Types.isStlPairType(dqt) and
        AstUtils.typeHasDestructor(self, qt);
    const is_mut = self.mutated_var_ids.contains(vid) or is_owned_container or is_dtor_obj;
    const is_ref = Types.isReferenceType(qt) and !AstUtils.isVTableInterfaceRefOrPtr(self, qt);
    // C++ references (`T& r = expr`) lower to non-rebindable Zig pointers (`const r: *T = &expr;`);
    // writing through `r.* = v` mutates the pointee, never `r` itself!
    const kw = if (!is_ref and is_mut) "var" else "const";

    try Decls.emitNodeComments(self, node, indent, false);
    try self.writeIndent(indent);
    const is_map_find_it = inner.len > 0 and AstUtils.isStlMapFindExpr(self, inner[0]);
    if (is_map_find_it and vid.len > 0) {
        try self.map_opt_entry_var_ids.put(self.arena, vid, {});
    }
    const is_set_insert_res = inner.len > 0 and AstUtils.isStlSetInsertExpr(self, inner[0]);
    var var_is_anyopaque = false;
    const is_dep_auto = inner.len > 0 and (Types.isDependentOrAutoType(eff_qt) or Types.isUnresolvedStlTypedefType(eff_qt));
    if (is_lambda or is_dep_auto or is_map_find_it or is_set_insert_res) {
        try self.print("{s} {s} = ", .{ kw, try Types.escapeZigIdent(self.arena, name) });
    } else if (is_new_array) {
        const elem_ty = try Types.translatePointeeType(self, if (Types.isPointerType(qt)) qt else dqt);
        try self.print("{s} {s}: []{s} = ", .{ kw, try Types.escapeZigIdent(self.arena, name), elem_ty });
    } else if (is_new_single) {
        const elem_ty = try Types.translatePointeeType(self, if (Types.isPointerType(qt)) qt else dqt);
        try self.print("{s} {s}: *{s} = ", .{ kw, try Types.escapeZigIdent(self.arena, name), elem_ty });
    } else {
        var eff_indexed = self.indexed_ptr_ids.contains(vid);
        var eff_nullable = self.nullable_ptr_ids.contains(vid);
        if (inner.len > 0 and Types.isPointerType(qt) and !AstUtils.isVTableInterfaceRefOrPtr(self, qt)) {
            const init_u = AstUtils.unwrapCastsAndParens(inner[0]);
            if (std.mem.eql(u8, ClangAst.getKind(init_u), "DeclRefExpr")) {
                if (ClangAst.getRefDecl(init_u)) |rd| {
                    const sid = ClangAst.getId(rd);
                    if (self.indexed_ptr_ids.contains(sid)) eff_indexed = true;
                    if (self.nullable_ptr_ids.contains(sid)) eff_nullable = true;
                }
            }
        }
        const eff_var_qt = if (eff_indexed and !Types.isPointerType(eff_qt) and Types.isPointerType(dqt)) dqt else eff_qt;
        const zig_ty = try Types.translateTypeFull(self, eff_var_qt, eff_indexed, eff_nullable, false);
        var_is_anyopaque = std.mem.find(u8, zig_ty, "anyopaque") != null;
        try self.print("{s} {s}: {s} = ", .{ kw, try Types.escapeZigIdent(self.arena, name), zig_ty });
    }

    if (inner.len > 0) {
        if (is_ref) {
            try Exprs.emitArgForRef(self, inner[0]);
        } else {
            const init_u = AstUtils.unwrapCastsAndParens(inner[0]);
            const eff_var_indexed = self.indexed_ptr_ids.contains(vid) and !is_new_array;
            const eff_var_nullable = self.nullable_ptr_ids.contains(vid);
            if (std.mem.eql(u8, ClangAst.getKind(init_u), "CXXNewExpr") and AstUtils.unwrapToDerivedToBase(inner[0]) == null) {
                // When a `new[]` var was disqualified from `[]T` promotion,
                // extract `.ptr` from `alloc(...)` and `@ptrCast` if destination is `?*T`.
                const is_arr_new = ClangAst.getBool(init_u, "isArray");
                const needs_cast = is_arr_new and Types.isPointerType(qt) and !eff_var_indexed and !is_new_array;
                if (needs_cast) try self.write("@ptrCast(");
                try Exprs.emitNewExprEx(self, init_u, !is_new_array);
                if (needs_cast) try self.write(")");
            } else if (!is_new_array and (Types.isPointerType(qt) or Types.isPointerType(dqt)) and AstUtils.isNewArrayExpr(self, inner[0])) {
                // Initializing a pointer (including pointer typedefs like `typedef uint64_t* EDGE_ARRAY`)
                // from a `new[]` slice variable (`[]T`) requires `.ptr` (and `@ptrCast` for single-item `?*T`).
                if (!eff_var_indexed) try self.write("@ptrCast(");
                try Exprs.emitExpr(self, inner[0]);
                try self.write(".ptr");
                if (!eff_var_indexed) try self.write(")");
            } else if (eff_var_indexed and try tryEmitBitCastForIndexedPtr(self, inner[0], eff_var_nullable)) {
                // Emitted `@as([*]T / ?[*]T, @ptrCast(...))` matching destination directly.
            } else if (eff_var_indexed and (Types.isPointerType(qt) or Types.isPointerType(dqt)) and !AstUtils.isSmartPtrExpr(self, inner[0]) and !AstUtils.isNullLiteralExpr(inner[0]) and !AstUtils.isFixedArrayDecayExpr(inner[0]) and
                (!AstUtils.isExprIndexedPtr(self, inner[0]) or (!eff_var_nullable and AstUtils.exprProducesOptionalPtr(self, inner[0]))))
            {
                // Single-item `?*T` expression initializing an indexed many-pointer
                // `[*]T` / `?[*]T` local. Include `@alignCast` only for non-`anyopaque`
                // targets (Zig forbids `@alignCast` onto `anyopaque`!).
                const use_ac = !var_is_anyopaque and !std.mem.eql(u8, Types.stripPtrRefQuals(dqt), "void") and !std.mem.eql(u8, Types.stripPtrRefQuals(qt), "void");
                try self.write(if (use_ac) "@ptrCast(@alignCast(" else "@ptrCast(");
                try Exprs.emitExpr(self, inner[0]);
                if (!eff_var_nullable and AstUtils.exprProducesOptionalPtr(self, inner[0])) {
                    try self.write(".?");
                }
                try self.write(if (use_ac) "))" else ")");
            } else if (!eff_var_indexed and (Types.isPointerType(qt) or Types.isPointerType(dqt)) and
                !AstUtils.isSmartPtrExpr(self, inner[0]) and
                !Types.isConstCharPtrType(dqt) and !Types.isConstCharPtrType(qt) and
                !Types.isConstWCharPtrType(dqt) and !Types.isConstWCharPtrType(qt) and
                (AstUtils.isPtrArithExpr(inner[0]) or (AstUtils.isExprIndexedPtr(self, inner[0]) and !AstUtils.isNullLiteralExpr(inner[0]) and !AstUtils.isFixedArrayDecayExpr(inner[0]))))
            {
                // Pointer arithmetic (`[*]T`) or indexed many-pointer initializing a
                // single-item `?*T` local requires `@ptrCast` (with `@alignCast` only
                // when destination is not `anyopaque`).
                const use_ac = !var_is_anyopaque and !std.mem.eql(u8, Types.stripPtrRefQuals(dqt), "void") and !std.mem.eql(u8, Types.stripPtrRefQuals(qt), "void");
                try self.write(if (use_ac) "@ptrCast(@alignCast(" else "@ptrCast(");
                try Exprs.emitExpr(self, inner[0]);
                try self.write(if (use_ac) "))" else ")");
            } else if (!(try tryEmitFixedArrayStringInit(self, eff_qt, inner[0]))) {
                try Exprs.emitExpr(self, inner[0]);
            }
        }
    } else if (is_owned_container) {
        try self.write(".empty");
    } else if ((Types.isStlOptionalType(qt) or Types.isSmartPtrType(qt) or Types.isSmartPtrType(dqt)) and !Types.isPointerType(qt) and !Types.isReferenceType(qt)) {
        try self.write("null");
    } else {
        try self.write("undefined");
    }
    try self.write(";\n");

    // Silence Zig's `unused local constant` / `unused local variable` check
    // for genuinely unreferenced C++ locals (e.g. RAII scope guards without
    // visible destructors, or dead local bindings like `const x = rect.x;`).
    if (!is_owned_container and !is_dtor_obj and vid.len > 0 and !self.used_local_var_ids.contains(vid)) {
        try self.writeIndent(indent);
        if (!is_ref and is_mut) {
            try self.print("_ = &{s};\n", .{try Types.escapeZigIdent(self.arena, name)});
        } else {
            try self.print("_ = {s};\n", .{try Types.escapeZigIdent(self.arena, name)});
        }
    }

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
            try self.print("var {s}: bool = false;\n", .{try Types.escapeZigIdent(self.arena, moved_flag)});
            try self.writeIndent(indent);
            if (is_map) {
                self.uses_map_helpers = true;
                try self.print("defer if (!{s}) zest_map.deinit(&{s});\n", .{
                    try Types.escapeZigIdent(self.arena, moved_flag),
                    try Types.escapeZigIdent(self.arena, name),
                });
            } else if (is_vec) {
                self.uses_std = true;
                try self.print("defer if (!{s}) {s}.deinit({s}.heap.c_allocator);\n", .{
                    try Types.escapeZigIdent(self.arena, moved_flag),
                    try Types.escapeZigIdent(self.arena, name),
                    self.std_alias,
                });
            } else {
                try self.print("defer if (!{s}) {s}.deinit();\n", .{
                    try Types.escapeZigIdent(self.arena, moved_flag),
                    try Types.escapeZigIdent(self.arena, name),
                });
            }
        } else if (is_map) {
            self.uses_map_helpers = true;
            try self.writeIndent(indent);
            try self.print("defer zest_map.deinit(&{s});\n", .{try Types.escapeZigIdent(self.arena, name)});
        } else if (is_vec) {
            self.uses_std = true;
            try self.writeIndent(indent);
            try self.print("defer {s}.deinit({s}.heap.c_allocator);\n", .{ try Types.escapeZigIdent(self.arena, name), self.std_alias });
        } else {
            try self.writeIndent(indent);
            try self.print("defer {s}.deinit();\n", .{try Types.escapeZigIdent(self.arena, name)});
        }
    }
}

/// Emits a NUL-padded Zig array literal when a C/C++ fixed byte or wide-char
/// array (`char[N]`, `uint8_t[N]`, `signed char[N]`, `wchar_t[N]`) is
/// initialized directly from a `StringLiteral`, re-encoding C escapes / wide
/// codepoints into valid Zig literals and preserving exact C array length.
pub fn tryEmitFixedArrayStringInit(
    self: *CppTranslator,
    var_qt: []const u8,
    init_expr: std.json.Value,
) anyerror!bool {
    const u = AstUtils.unwrapCastsAndParens(init_expr);
    if (!std.mem.eql(u8, ClangAst.getKind(u), "StringLiteral")) return false;
    const raw_s = ClangAst.getStr(u, "value") orelse "\"\"";

    if (Types.extractFixedWCharArrayLen(var_qt)) |arr_len| {
        const cps = try AstUtils.decodeWideStringLiteral(self.arena, raw_s);
        if (arr_len < cps.len) return false;
        const formatted = try AstUtils.formatWideCodepoints(self.arena, cps, arr_len);
        try self.write(formatted);
        return true;
    }

    const info = Types.extractFixedByteArrayInfo(var_qt) orelse return false;

    const enc = try AstUtils.reencodeCStringLiteralForZig(self.arena, raw_s);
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
        try self.print("({s}.* ++ @as([{d}]u8, @splat(0)))", .{ enc.zig_quoted, pad });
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
    const is_ref = Types.isReferenceType(qt);
    const is_mut_ref = is_ref and !Types.isConstPointee(qt);
    const decomp_name = try self.arena.print("__decomp_{d}", .{self.decomp_counter});
    self.decomp_counter += 1;

    try self.writeIndent(indent);
    if (is_mut_ref) {
        try self.print("const {s} = ", .{decomp_name});
        try Exprs.emitArgForRef(self, ie);
        try self.write(";\n");
        try emitDecompositionBindings(self, node, decomp_name, true, true, indent);
    } else if (is_ref and std.mem.eql(u8, ClangAst.getStr(ie, "valueCategory") orelse "", "lvalue")) {
        try self.print("const {s} = ", .{decomp_name});
        try Exprs.emitArgForRef(self, ie);
        try self.write(";\n");
        try emitDecompositionBindings(self, node, decomp_name, true, false, indent);
    } else {
        try self.print("const {s} = ", .{decomp_name});
        try Exprs.emitExpr(self, ie);
        try self.write(";\n");
        try emitDecompositionBindings(self, node, decomp_name, false, false, indent);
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
    const is_tuple = Types.isStlTupleType(qt) or Types.isStlTupleType(dqt);
    const is_pair = Types.isStlPairType(qt) or Types.isStlPairType(dqt);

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
            try Types.escapeZigIdent(self.arena, bname),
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
        } else if (AstUtils.findBindingMemberFieldName(c)) |field_name| {
            try self.print(".{s};\n", .{try Types.escapeZigIdent(self.arena, field_name)});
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
        (Types.isReferenceType(ClangAst.getQualType(ld)) and !Types.isConstPointee(ClangAst.getQualType(ld)))
    else if (loop_var) |lv|
        self.ref_var_ids.contains(ClangAst.getId(lv))
    else
        return;

    // Range-for over `std::set` / `std::unordered_set` (`AutoHashMapUnmanaged(K, void)`):
    // iterate via `.keyIterator()` (`var __it = set.keyIterator(); while (__it.next()) |__k|`).
    if (AstUtils.isStlSetExpr(self, re) and loop_var != null) {
        const lv = loop_var.?;
        const lvid = ClangAst.getId(lv);
        const lv_raw = ClangAst.getStr(lv, "name") orelse "item";
        const lv_name = self.decl_zig_names.get(lvid) orelse lv_raw;
        const lv_is_used = ClangAst.getBool(lv, "isUsed") or
            AstUtils.subtreeUsesDeclId(body_stmt, lvid) or
            AstUtils.subtreeUsesUnresolvedName(body_stmt, lv_raw);
        const set_seq = self.decomp_counter;
        self.decomp_counter += 1;
        const it_name = try self.arena.print("__set_it_{d}", .{set_seq});
        const k_name = try self.arena.print("__set_k_{d}", .{set_seq});
        try self.writeIndent(indent);
        try self.print("var {s} = ", .{it_name});
        const re_u = AstUtils.unwrapCastsAndParens(re);
        if (std.mem.eql(u8, ClangAst.getKind(re_u), "DeclRefExpr")) {
            try Exprs.emitDeclRef(self, re_u, false);
        } else {
            try Exprs.emitExpr(self, re);
        }
        try self.write(".keyIterator();\n");
        try self.writeIndent(indent);
        if (!lv_is_used) {
            try self.print("while ({s}.next()) |_| {{\n", .{it_name});
        } else {
            try self.print("while ({s}.next()) |{s}| {{\n", .{ it_name, k_name });
            try self.writeIndent(indent + 1);
            const kw: []const u8 = if (!lv_is_ref and self.mutated_var_ids.contains(lvid)) "var" else "const";
            const deref: []const u8 = if (lv_is_ref) "" else ".*";
            try self.print("{s} {s} = {s}{s};\n", .{ kw, try Types.escapeZigIdent(self.arena, lv_name), k_name, deref });
        }
        try emitStmtBody(self, body_stmt, indent + 1);
        try self.writeIndent(indent);
        try self.write("}\n");
        return;
    }

    // Range-for over `std::map` / `std::unordered_map` (`AutoHashMapUnmanaged` /
    // `StringHashMapUnmanaged`): iterate via `.iterator()`, registering the loop
    // variable in `map_entry_var_ids` so `kv.first` -> `kv.key_ptr.*` and
    // `kv.second` -> `kv.value_ptr.*` (supporting both reads and mutable writes!).
    if (AstUtils.isStlMapExpr(self, re) and loop_var != null) {
        const lv = loop_var.?;
        const lvid = ClangAst.getId(lv);
        const lv_raw = ClangAst.getStr(lv, "name") orelse "item";
        const lv_name = self.decl_zig_names.get(lvid) orelse lv_raw;
        const lv_is_used = ClangAst.getBool(lv, "isUsed") or
            AstUtils.subtreeUsesDeclId(body_stmt, lvid) or
            AstUtils.subtreeUsesUnresolvedName(body_stmt, lv_raw);
        if (lvid.len > 0) {
            try self.map_entry_var_ids.put(self.arena, lvid, {});
        }
        const map_seq = self.decomp_counter;
        self.decomp_counter += 1;
        const it_name = try self.arena.print("__map_it_{d}", .{map_seq});
        try self.writeIndent(indent);
        try self.print("var {s} = ", .{it_name});
        const re_u = AstUtils.unwrapCastsAndParens(re);
        if (std.mem.eql(u8, ClangAst.getKind(re_u), "DeclRefExpr")) {
            try Exprs.emitDeclRef(self, re_u, false);
        } else {
            try Exprs.emitExpr(self, re);
        }
        try self.write(".iterator();\n");
        try self.writeIndent(indent);
        if (!lv_is_used) {
            try self.print("while ({s}.next()) |_| {{\n", .{it_name});
        } else {
            try self.print("while ({s}.next()) |{s}| {{\n", .{ it_name, try Types.escapeZigIdent(self.arena, lv_name) });
        }
        try emitStmtBody(self, body_stmt, indent + 1);
        try self.writeIndent(indent);
        try self.write("}\n");
        return;
    }

    // Range-for over a non-Zig-iterable C++ class/struct with custom `begin()` / `end()`
    // methods (e.g. `CFDF_Document` inheriting `CPDF_IndirectObjectHolder::begin()/end()`,
    // `StringViewTemplate`, `WideString`, `HolderWithMap`): lower to a C++ iterator loop
    // `var __rng_it_N = obj.begin(); const __rng_end_N = obj.end(); while (__rng_it_N.notEql(...))`!
    const re_u_chk = AstUtils.unwrapCastsAndParens(re);
    const re_qt_chk = ClangAst.getQualType(re_u_chk);
    const re_dqt_chk = ClangAst.getDesugaredQualType(re_u_chk);
    const is_zig_for_iterable = AstUtils.isStlVectorExpr(self, re) or
        AstUtils.isStlLiftedExpr(self, re) or
        AstUtils.isSpanExpr(self, re) or
        AstUtils.isStdInitializerListExpr(re) or
        Types.isFixedArrayType(re_qt_chk) or Types.isFixedArrayType(re_dqt_chk) or
        Types.isStdArrayType(re_qt_chk) or Types.isStdArrayType(re_dqt_chk) or
        re_qt_chk.len == 0 or Types.isDependentOrAutoType(re_qt_chk) or
        self.known_template_param_names.contains(Types.stripTypeQualifiers(re_qt_chk)) or
        std.mem.find(u8, re_qt_chk, "[") != null;
    if (!is_zig_for_iterable and loop_var != null) {
        const lv = loop_var.?;
        const lvid = ClangAst.getId(lv);
        const lv_raw = ClangAst.getStr(lv, "name") orelse "item";
        const lv_name = self.decl_zig_names.get(lvid) orelse lv_raw;
        const lv_is_used = ClangAst.getBool(lv, "isUsed") or
            AstUtils.subtreeUsesDeclId(body_stmt, lvid) or
            AstUtils.subtreeUsesUnresolvedName(body_stmt, lv_raw);
        // Check Clang's synthesized `__begin` initializer inside `CXXForRangeStmt`
        // for an inherited `DerivedToBase` projection (e.g. `CFDF_Document` ->
        // `CPDF_IndirectObjectHolder::begin()`) AND recover the iterator return type!
        var base_chain_opt: ?[]const []const u8 = null;
        var begin_ret_qt: []const u8 = "";
        var begin_ret_dqt: []const u8 = "";
        var base_ext_qt: []const u8 = "";
        for (inner[0 .. inner.len - 1]) |ch_rng| {
            if (!std.mem.eql(u8, ClangAst.getKind(ch_rng), "DeclStmt")) continue;
            const d_in = ClangAst.getInner(ch_rng);
            if (d_in.len == 0 or !std.mem.eql(u8, ClangAst.getKind(d_in[0]), "VarDecl")) continue;
            const vnm = ClangAst.getStr(d_in[0], "name") orelse "";
            const v_in = ClangAst.getInner(d_in[0]);
            if (v_in.len == 0 or !std.mem.startsWith(u8, vnm, "__begin")) continue;
            begin_ret_qt = ClangAst.getQualType(d_in[0]);
            begin_ret_dqt = ClangAst.getDesugaredQualType(d_in[0]);
            const bi_u = AstUtils.unwrapCastsAndParens(v_in[0]);
            if (std.mem.eql(u8, ClangAst.getKind(bi_u), "CXXMemberCallExpr")) {
                const bi_in = ClangAst.getInner(bi_u);
                if (bi_in.len >= 1 and std.mem.eql(u8, ClangAst.getKind(bi_in[0]), "MemberExpr")) {
                    const bm_in = ClangAst.getInner(bi_in[0]);
                    if (bm_in.len >= 1) {
                        if (AstUtils.unwrapToDerivedToBase(bm_in[0])) |d2b| {
                            const d2b_dst = if (ClangAst.getDesugaredQualType(d2b).len > 0) ClangAst.getDesugaredQualType(d2b) else ClangAst.getQualType(d2b);
                            const re_src = if (re_dqt_chk.len > 0) re_dqt_chk else re_qt_chk;
                            base_chain_opt = try Exprs.findConcreteBaseFieldChain(self, re_src, d2b_dst);
                            base_ext_qt = d2b_dst;
                        }
                    }
                }
            }
            break;
        }
        // Synthesize `begin()` / `end()` on external range or external concrete base
        // with the exact iterator return type from `__begin`, and synthesize iterator
        // ops (`notEql`/`inc`/`deref`) if the iterator itself is an external record!
        const ext_owner_rk = if (base_ext_qt.len > 0)
            try ExternalDecls.resolveExternalRecordKey(self, base_ext_qt, "")
        else
            try ExternalDecls.resolveExternalRecordKey(self, re_qt_chk, re_dqt_chk);
        if (ext_owner_rk) |rk| {
            // Infer template-parameter return types for external template `begin()` /
            // `end()` (e.g. `ViewTpl<T>::begin() -> const CharType*` => `?*const _P0`),
            // keeping `is_cstr = false` so pointer-iterator `.?.*` deref works in Zig.
            const eff_recv_qt = if (base_ext_qt.len > 0) base_ext_qt else re_qt_chk;
            const eff_recv_dqt = if (base_ext_qt.len > 0) "" else re_dqt_chk;
            const tpl_match = try ExternalDecls.inferTemplateReturnParam(
                self,
                rk,
                eff_recv_qt,
                eff_recv_dqt,
                begin_ret_qt,
                begin_ret_dqt,
            );
            _ = try ExternalDecls.recordDemandedExtMember(self, rk, .{
                .name = "begin",
                .kind = .method,
                .qual_type = begin_ret_qt,
                .desugared_qual_type = begin_ret_dqt,
                .param_count = 0,
                .template_ret_param_idx = tpl_match.param_idx,
                .template_ret_is_ptr = tpl_match.is_ptr,
                .template_ret_is_const = tpl_match.is_const,
                .template_ret_is_cstr = false,
                .template_ret_is_unsigned_of_param = tpl_match.is_unsigned_of_param,
            });
            _ = try ExternalDecls.recordDemandedExtMember(self, rk, .{
                .name = "end",
                .kind = .method,
                .qual_type = begin_ret_qt,
                .desugared_qual_type = begin_ret_dqt,
                .param_count = 0,
                .template_ret_param_idx = tpl_match.param_idx,
                .template_ret_is_ptr = tpl_match.is_ptr,
                .template_ret_is_const = tpl_match.is_const,
                .template_ret_is_cstr = false,
                .template_ret_is_unsigned_of_param = tpl_match.is_unsigned_of_param,
            });
        }
        if (try ExternalDecls.resolveExternalRecordKey(self, begin_ret_qt, begin_ret_dqt)) |it_rk| {
            _ = try ExternalDecls.recordDemandedExtMember(self, it_rk, .{
                .name = "notEql",
                .kind = .method,
                .qual_type = "bool",
                .param_count = 1,
            });
            _ = try ExternalDecls.recordDemandedExtMember(self, it_rk, .{
                .name = "inc",
                .kind = .method,
                .qual_type = begin_ret_qt,
                .desugared_qual_type = begin_ret_dqt,
                .param_count = 0,
                .returns_ref = true,
            });
            _ = try ExternalDecls.recordDemandedExtMember(self, it_rk, .{
                .name = "deref",
                .kind = .method,
                .qual_type = ClangAst.getQualType(lv),
                .desugared_qual_type = ClangAst.getDesugaredQualType(lv),
                .param_count = 0,
                .returns_ref = true,
            });
        }
        const rng_seq = self.decomp_counter;
        self.decomp_counter += 1;
        const rng_name = try self.arena.print("__rng_{d}", .{rng_seq});
        const it_name = try self.arena.print("__rng_it_{d}", .{rng_seq});
        const end_name = try self.arena.print("__rng_end_{d}", .{rng_seq});
        const is_ptr_iter = Types.isPointerType(begin_ret_qt) or Types.isPointerType(begin_ret_dqt);
        const ptr_iter_is_const = Types.isConstPointee(begin_ret_dqt) or Types.isConstPointee(begin_ret_qt);
        // Evaluate the range expression ONCE per C++11 range-for semantics:
        // - For a reference variable (`DeclRefExpr` in `ref_var_ids`), alias its pointer.
        // - For any other addressable lvalue, bind `const __rng_N = &(re);`.
        // - For a prvalue/temporary (e.g. `makeRange(&calls)`), bind `var __rng_N = re;`
        //   so mutating `.begin()` taking `*Self` works and `makeRange` runs once!
        const re_is_ref_decl = std.mem.eql(u8, ClangAst.getKind(re_u_chk), "DeclRefExpr") and
            ClangAst.getRefDecl(re_u_chk) != null and
            self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(re_u_chk).?));
        const re_is_lval = re_is_ref_decl or AstUtils.isLvalueExpr(re) or
            std.mem.eql(u8, ClangAst.getKind(re_u_chk), "DeclRefExpr");
        try self.writeIndent(indent);
        if (re_is_ref_decl) {
            try self.print("const {s} = ", .{rng_name});
            try Exprs.emitDeclRef(self, re_u_chk, false);
            try self.write(";\n");
        } else if (re_is_lval) {
            try self.print("const {s} = &(", .{rng_name});
            try Exprs.emitExpr(self, re);
            try self.write(");\n");
        } else {
            try self.print("var {s} = ", .{rng_name});
            try Exprs.emitExpr(self, re);
            try self.write(";\n");
            // Silence Zig's `local variable is never mutated` when `.begin()`/`.end()`
            // take `*const Self`, while keeping `var` for mutating `.begin()`/`.end()`.
            try self.writeIndent(indent);
            try self.print("_ = &{s};\n", .{rng_name});
        }
        try self.writeIndent(indent);
        try self.print("var {s} = {s}", .{ it_name, rng_name });
        if (base_chain_opt) |chain| try Exprs.emitFieldChain(self, chain);
        try self.write(".begin();\n");
        try self.writeIndent(indent);
        try self.print("const {s} = {s}", .{ end_name, rng_name });
        if (base_chain_opt) |chain| try Exprs.emitFieldChain(self, chain);
        try self.write(".end();\n");
        try self.writeIndent(indent);
        if (is_ptr_iter) {
            // Preserve pointee constness (`[*]const Child` vs `[*]Child`) so mutable
            // pointer iterators (`int* begin(); int* end();`) support `for (int& x : buf)`.
            const cqual: []const u8 = if (ptr_iter_is_const) "const " else "";
            try self.print("while ({s} != {s}) : ({s} = @ptrCast(@as([*]{s}@typeInfo(@typeInfo(@TypeOf({s})).optional.child).pointer.child, @ptrCast({s}.?)) + 1)) {{\n", .{ it_name, end_name, it_name, cqual, it_name, it_name });
            if (lv_is_used) {
                try self.writeIndent(indent + 1);
                const kw: []const u8 = if (!lv_is_ref and self.mutated_var_ids.contains(lvid)) "var" else "const";
                const deref_sfx: []const u8 = if (lv_is_ref) ".?" else ".?.*";
                // When a range-for loop variable declares a different scalar integer
                // type than the iterator's pointee (e.g. `for (uint32_t c : wide_view)`
                // over `const wchar_t*`), emit the explicit integer conversion.
                var converted_lv = false;
                if (!lv_is_ref) {
                    const lv_qt = ClangAst.getQualType(lv);
                    const lv_dqt = ClangAst.getDesugaredQualType(lv);
                    // Inspect `lv_dqt` first (without calling `translateType` on a
                    // nested member typedef like `WideView::UnsignedType`, which would
                    // demand a fake `WideView.UnsignedType` container!).
                    const lv_zig = Types.mapPrimitiveType(Types.stripTypeQualifiers(lv_qt)) orelse
                        Types.mapPrimitiveType(Types.stripTypeQualifiers(lv_dqt)) orelse "";
                    const iter_elem_raw = Types.stripPtrRefQuals(if (begin_ret_dqt.len > 0) begin_ret_dqt else begin_ret_qt);
                    var elem_zig = Types.mapPrimitiveType(Types.stripTypeQualifiers(iter_elem_raw)) orelse "";
                    if (lv_zig.len > 0 and elem_zig.len == 0 and ext_owner_rk != null) {
                        const eff_r_qt = if (base_ext_qt.len > 0) base_ext_qt else re_qt_chk;
                        const eff_r_dqt = if (base_ext_qt.len > 0) "" else re_dqt_chk;
                        const tm = try ExternalDecls.inferTemplateReturnParam(self, ext_owner_rk.?, eff_r_qt, eff_r_dqt, begin_ret_qt, begin_ret_dqt);
                        if (tm.param_idx) |pidx| {
                            const tpl_src = if (std.mem.findScalar(u8, eff_r_dqt, '<') != null) eff_r_dqt else eff_r_qt;
                            if (Types.findMatchingOpenAngle(Types.stripTypeQualifiers(tpl_src))) |lt| {
                                const clean_ts = Types.stripTypeQualifiers(tpl_src);
                                var ait = Types.splitTopLevelCommas(clean_ts[lt + 1 .. clean_ts.len - 1]);
                                var ai: usize = 0;
                                while (ait.next()) |ra| : (ai += 1) {
                                    if (ai == pidx) {
                                        elem_zig = Types.mapPrimitiveType(Types.stripTypeQualifiers(std.mem.trim(u8, ra, " \t"))) orelse "";
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if (Types.zigIntInfo(lv_zig) != null and Types.zigIntInfo(elem_zig) != null and !std.mem.eql(u8, lv_zig, elem_zig)) {
                        const wrap = try Types.computeIntConvertWrap(self.arena, elem_zig, lv_zig, false);
                        try self.print("{s} {s}: {s} = {s}{s}{s}{s};\n", .{
                            kw,
                            try Types.escapeZigIdent(self.arena, lv_name),
                            lv_zig,
                            wrap.prefix,
                            it_name,
                            deref_sfx,
                            wrap.suffix,
                        });
                        converted_lv = true;
                    }
                }
                if (!converted_lv) {
                    try self.print("{s} {s} = {s}{s};\n", .{ kw, try Types.escapeZigIdent(self.arena, lv_name), it_name, deref_sfx });
                }
            }
        } else {
            try self.print("while ({s}.notEql({s})) : (_ = {s}.inc().*) {{\n", .{ it_name, end_name, it_name });
            if (lv_is_used) {
                try self.writeIndent(indent + 1);
                const kw: []const u8 = if (!lv_is_ref and self.mutated_var_ids.contains(lvid)) "var" else "const";
                const deref_sfx: []const u8 = if (lv_is_ref) "" else ".*";
                try self.print("{s} {s} = {s}.deref(){s};\n", .{ kw, try Types.escapeZigIdent(self.arena, lv_name), it_name, deref_sfx });
            }
        }
        try emitStmtBody(self, body_stmt, indent + 1);
        try self.writeIndent(indent);
        try self.write("}\n");
        return;
    }

    try self.writeIndent(indent);
    try self.write("for (");
    if (AstUtils.isStlVectorExpr(self, re)) {
        const re_u = AstUtils.unwrapCastsAndParens(re);
        if (std.mem.eql(u8, ClangAst.getKind(re_u), "DeclRefExpr")) {
            try Exprs.emitDeclRef(self, re_u, false);
        } else {
            try Exprs.emitExpr(self, re);
        }
        try self.write(".items");
    } else {
        const re_u = AstUtils.unwrapCastsAndParens(re);
        const re_qt = ClangAst.getQualType(re_u);
        const is_ref_decl = std.mem.eql(u8, ClangAst.getKind(re_u), "DeclRefExpr") and
            ClangAst.getRefDecl(re_u) != null and
            self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(re_u).?));
        const is_array_ref = is_ref_decl and (std.mem.find(u8, re_qt, "[") != null or std.mem.find(u8, re_qt, "std::array<") != null);
        const is_by_val_array = !is_ref_decl and !Types.isPointerType(re_qt) and
            (std.mem.endsWith(u8, std.mem.trimEnd(u8, re_qt, " "), "]") or
                std.mem.find(u8, re_qt, "std::array<") != null);

        if (is_array_ref) {
            // `const int (&arr)[4]` is already `*const [4]i32` which Zig iterates directly.
            try Exprs.emitDeclRef(self, re_u, false);
        } else if (lv_is_ref and is_by_val_array) {
            // Zig requires `for (&arr) |*e|` for mutable pointer capture over a value array.
            try self.write("&");
            try Exprs.emitExpr(self, re);
        } else {
            // `const std::span<T>& s` (`*const []T`) auto-derefs to `s.*` via `emitExpr`.
            try Exprs.emitExpr(self, re);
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
            try emitStmtBody(self, body_stmt, indent + 1);
        } else {
            const decomp_name = try self.arena.print("__decomp_{d}", .{self.decomp_counter});
            self.decomp_counter += 1;
            if (lv_is_ref) try self.write("*");
            try self.print("{s}| {{\n", .{decomp_name});
            try emitDecompositionBindings(self, ld, decomp_name, lv_is_ref, lv_is_ref, indent + 1);
            try emitStmtBody(self, body_stmt, indent + 1);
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
        AstUtils.subtreeUsesDeclId(body_stmt, lvid) or
        AstUtils.subtreeUsesUnresolvedName(body_stmt, lv_raw);
    const lv_val_mutated = !lv_is_ref and self.mutated_var_ids.contains(lvid);
    if (!lv_is_used) {
        try self.write("_| {\n");
        try emitStmtBody(self, body_stmt, indent + 1);
    } else if (lv_val_mutated) {
        const shadow_cap = try self.arena.print("__{s}_cap", .{lv_name});
        try self.print("{s}| {{\n", .{try Types.escapeZigIdent(self.arena, shadow_cap)});
        try self.writeIndent(indent + 1);
        try self.print("var {s} = {s};\n", .{ try Types.escapeZigIdent(self.arena, lv_name), try Types.escapeZigIdent(self.arena, shadow_cap) });
        try emitStmtBody(self, body_stmt, indent + 1);
    } else {
        if (lv_is_ref) try self.write("*");
        try self.print("{s}| {{\n", .{try Types.escapeZigIdent(self.arena, lv_name)});
        try emitStmtBody(self, body_stmt, indent + 1);
    }
    try self.writeIndent(indent);
    try self.write("}\n");
}

fn emitIfStmt(self: *CppTranslator, node: std.json.Value, indent: usize) anyerror!void {
    const inner = ClangAst.getInner(node);
    const has_init = ClangAst.getBool(node, "hasInit");
    const has_var = ClangAst.getBool(node, "hasVar");
    var cur: usize = 0;
    const init_stmt: ?std.json.Value = if (has_init and cur < inner.len) blk: {
        const s = inner[cur];
        cur += 1;
        break :blk s;
    } else null;
    const cond_var_stmt: ?std.json.Value = if (has_var and cur < inner.len) blk: {
        const s = inner[cur];
        cur += 1;
        break :blk s;
    } else null;
    if (cur + 2 > inner.len) return;
    const cond = inner[cur];
    const then_stmt = inner[cur + 1];
    const else_stmt: ?std.json.Value = if (cur + 2 < inner.len) inner[cur + 2] else null;

    const scoped = init_stmt != null or cond_var_stmt != null;
    const body_indent = if (scoped) indent + 1 else indent;
    if (scoped) {
        try self.writeIndent(indent);
        try self.write("{\n");
        if (init_stmt) |is| try emitStmt(self, is, body_indent);
        if (cond_var_stmt) |cvs| try emitStmt(self, cvs, body_indent);
    }

    try self.writeIndent(body_indent);
    try self.write("if (");
    try emitBoolExpr(self, cond);
    try self.write(") {\n");
    try emitStmtBody(self, then_stmt, body_indent + 1);
    if (else_stmt) |es| {
        const es_has_scope = std.mem.eql(u8, ClangAst.getKind(es), "IfStmt") and
            (ClangAst.getBool(es, "hasInit") or ClangAst.getBool(es, "hasVar"));
        if (std.mem.eql(u8, ClangAst.getKind(es), "IfStmt") and !es_has_scope) {
            try self.writeIndent(body_indent);
            try self.write("} else ");
            try emitIfStmtInline(self, es, body_indent);
            if (scoped) {
                try self.writeIndent(indent);
                try self.write("}\n");
            }
            return;
        }
        try self.writeIndent(body_indent);
        try self.write("} else {\n");
        try emitStmtBody(self, es, body_indent + 1);
    }
    try self.writeIndent(body_indent);
    try self.write("}\n");
    if (scoped) {
        try self.writeIndent(indent);
        try self.write("}\n");
    }
}

fn emitIfStmtInline(self: *CppTranslator, node: std.json.Value, indent: usize) anyerror!void {
    const inner = ClangAst.getInner(node);
    if (inner.len < 2) return;
    try self.write("if (");
    try emitBoolExpr(self, inner[0]);
    try self.write(") {\n");
    try emitStmtBody(self, inner[1], indent + 1);
    if (inner.len >= 3) {
        const es_has_scope = std.mem.eql(u8, ClangAst.getKind(inner[2]), "IfStmt") and
            (ClangAst.getBool(inner[2], "hasInit") or ClangAst.getBool(inner[2], "hasVar"));
        if (std.mem.eql(u8, ClangAst.getKind(inner[2]), "IfStmt") and !es_has_scope) {
            try self.writeIndent(indent);
            try self.write("} else ");
            try emitIfStmtInline(self, inner[2], indent);
            return;
        }
        try self.writeIndent(indent);
        try self.write("} else {\n");
        try emitStmtBody(self, inner[2], indent + 1);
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
    try emitBoolExpr(self, inner[0]);
    try self.write(") {\n");
    try emitStmtBody(self, inner[1], indent + 1);
    try self.writeIndent(indent);
    try self.write("}\n");
}

fn emitDoStmt(self: *CppTranslator, node: std.json.Value, indent: usize) anyerror!void {
    const inner = ClangAst.getInner(node);
    if (inner.len < 2) return;
    // Lift Chromium/PDFium `CHECK` / `CHECK_LE` / `CHECK_EQ` / `CHECK_NE`
    // expansions (`do { if (__builtin_expect(..., 0)) pdfium::ImmediateCrash(); } while (false);`)
    // into clean `if (<cond>) @panic("CHECK failed");` statements!
    if (try tryEmitCheckMacro(self, inner[0], inner[1], indent)) return;

    const prev_sw_lbl = self.active_switch_break_label;
    self.active_switch_break_label = null;
    defer self.active_switch_break_label = prev_sw_lbl;

    try self.writeIndent(indent);
    try self.write("while (true) {\n");
    try emitStmtBody(self, inner[0], indent + 1);
    try self.writeIndent(indent + 1);
    try self.write("if (!(");
    try emitBoolExpr(self, inner[1]);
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
    if (!AstUtils.isFalseLiteralExpr(loop_cond)) return false;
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
    if (!AstUtils.stmtCallsImmediateCrash(if_inner[1])) return false;

    const clean_cond = AstUtils.unwrapCheckCond(if_inner[0]);
    try self.writeIndent(indent);
    try self.write("if (");
    try emitBoolExpr(self, clean_cond);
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

    if (try tryEmitRangeFor(self, init_node, cond_node, inc_node, body_node, indent)) {
        return;
    }

    const has_init = ClangAst.getKind(init_node).len > 0;
    const inner_indent = if (has_init) indent + 1 else indent;
    if (has_init) {
        try self.writeIndent(indent);
        try self.write("{\n");
        try emitStmt(self, init_node, inner_indent);
    }

    try self.writeIndent(inner_indent);
    try self.write("while (");
    if (ClangAst.getKind(cond_node).len > 0) {
        try emitBoolExpr(self, cond_node);
    } else {
        try self.write("true");
    }
    try self.write(")");
    if (ClangAst.getKind(inc_node).len > 0) {
        try self.write(" : (");
        try emitLoopContinueExpr(self, inc_node);
        try self.write(")");
    }
    try self.write(" {\n");
    try emitStmtBody(self, body_node, inner_indent + 1);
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
    const zig_ty = try Types.translateType(self, qt, false);
    if (!std.mem.eql(u8, zig_ty, "usize")) return false;

    const var_id = ClangAst.getId(vd);
    const var_name = self.decl_zig_names.get(var_id) orelse ClangAst.getStr(vd, "name") orelse return false;
    const vd_inner = ClangAst.getInner(vd);
    if (vd_inner.len != 1) return false;
    const start_expr = AstUtils.unwrapCastsAndParens(vd_inner[0]);
    if (!std.mem.eql(u8, ClangAst.getKind(start_expr), "IntegerLiteral")) return false;
    const start_val = ClangAst.getStr(start_expr, "value") orelse return false;

    // Check `cond` is `i < bound`
    if (!std.mem.eql(u8, ClangAst.getKind(cond_node), "BinaryOperator")) return false;
    if (!std.mem.eql(u8, ClangAst.getStr(cond_node, "opcode") orelse "", "<")) return false;
    const cond_inner = ClangAst.getInner(cond_node);
    if (cond_inner.len != 2) return false;
    if (!AstUtils.exprIsDeclRef(cond_inner[0], var_id)) return false;

    // Check `inc` is `++i` or `i++`, and ensure the body never mutates `i`
    // (Zig `for (0..N) |i|` captures `i` as an immutable constant!).
    if (!std.mem.eql(u8, ClangAst.getKind(inc_node), "UnaryOperator")) return false;
    if (!std.mem.eql(u8, ClangAst.getStr(inc_node, "opcode") orelse "", "++")) return false;
    const inc_inner = ClangAst.getInner(inc_node);
    if (inc_inner.len != 1 or !AstUtils.exprIsDeclRef(inc_inner[0], var_id)) return false;
    if (AstUtils.subtreeMutatesDeclId(body_node, var_id)) return false;

    try self.writeIndent(indent);
    try self.print("for ({s}..", .{start_val});
    try Exprs.emitExpr(self, cond_inner[1]);
    if (AstUtils.subtreeUsesDeclId(body_node, var_id)) {
        try self.print(") |{s}| {{\n", .{try Types.escapeZigIdent(self.arena, var_name)});
    } else {
        try self.write(") |_| {\n");
    }
    try emitStmtBody(self, body_node, indent + 1);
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
    const is_nonvoid_tail = self.switch_is_nonvoid_fn_tail;
    self.switch_is_nonvoid_fn_tail = false;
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
                    } else if (!AstUtils.isEmptyOrFallthroughStmt(cnode)) {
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
                if (!AstUtils.isEmptyOrFallthroughStmt(stmts[idx])) {
                    try arm_stmts.append(self.arena, stmts[idx]);
                }
                idx += 1;
            }
        }

        if (!is_default and case_vals.items.len == 0) continue;
        if (is_default) has_else = true;

        const last_exits = arm_stmts.items.len > 0 and AstUtils.stmtAlwaysTerminates(arm_stmts.items[arm_stmts.items.len - 1]);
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

    // Determine whether the switch condition is a Zig integer (not an enum),
    // passing the concrete integer type so named enum `case` labels emit
    // `@intFromEnum(Enum.tag)` converted to match `cond_zig_ty` (avoiding
    // signed/unsigned or width mismatches on `switch (u32) { case kSignedEnum: }`).
    const cond_qt = ClangAst.getQualType(cond);
    const cond_dqt = ClangAst.getDesugaredQualType(cond);
    const cond_zig_ty = try Types.translateType(self, if (cond_dqt.len > 0) cond_dqt else cond_qt, false);
    const cond_int_ty: ?[]const u8 = if (Types.zigIntInfo(cond_zig_ty) != null) cond_zig_ty else null;

    // Pass 2: emit the Zig switch and each prong.
    try self.writeIndent(indent);
    if (switch_lbl) |slbl| {
        try self.print("{s}: switch (", .{slbl});
    } else {
        try self.write("switch (");
    }
    try Exprs.emitExpr(self, cond);
    try self.write(") {\n");

    for (arms.items, 0..) |arm, ai| {
        try self.writeIndent(indent + 1);
        if (arm.is_default) {
            try self.write("else");
        } else {
            for (arm.labels, 0..) |cv, cidx| {
                if (cidx > 0) try self.write(", ");
                try emitSwitchCaseValue(self, cv.lhs, cond_int_ty);
                if (cv.rhs) |rhs| {
                    try self.write("...");
                    try emitSwitchCaseValue(self, rhs, cond_int_ty);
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
            if (AstUtils.stmtContainsSwitchBreak(arm_s)) {
                needs_sw_break_label = true;
                break;
            }
        }
        if (!needs_sw_break_label and inline_next_arm != null) {
            for (arms.items[inline_next_arm.?].stmts) |arm_s| {
                if (AstUtils.stmtContainsSwitchBreak(arm_s)) {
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
                try emitStmt(self, arm_s, indent + 2);
            }
            if (continue_target_label) |target_lhs| {
                try self.writeIndent(indent + 2);
                try self.print("continue :{s} ", .{switch_lbl.?});
                try emitSwitchCaseValue(self, target_lhs, cond_int_ty);
                try self.write(";\n");
            } else if (inline_next_arm) |next_idx| {
                const next_arm = arms.items[next_idx];
                for (next_arm.stmts) |ns| {
                    try emitStmt(self, ns, indent + 2);
                }
                if (next_arm.falls_through and next_idx + 1 < arms.items.len and
                    !arms.items[next_idx + 1].is_default and arms.items[next_idx + 1].labels.len > 0)
                {
                    try self.writeIndent(indent + 2);
                    try self.print("continue :{s} ", .{switch_lbl.?});
                    try emitSwitchCaseValue(self, arms.items[next_idx + 1].labels[0].lhs, cond_int_ty);
                    try self.write(";\n");
                }
            }
            try self.writeIndent(indent + 1);
            try self.write("},\n");
        }
    }

    if (!has_else) {
        // Only emit `else => unreachable,` when this switch is the FINAL statement
        // of a non-void function/method body (no fallback code follows it) AND every
        // arm unconditionally returns/throws (e.g. exhaustive switch over a forward-
        // declared/non-exhaustive enum). Partial non-tail switches and void functions
        // MUST emit `else => {},` so unmatched cases fall through to the code after!
        var all_arms_return = is_nonvoid_tail and cond_int_ty == null and arms.items.len > 0;
        if (all_arms_return) {
            for (arms.items) |arm| {
                if (arm.falls_through) continue;
                if (arm.stmts.len == 0) {
                    all_arms_return = false;
                    break;
                }
                const last_k = ClangAst.getKind(arm.stmts[arm.stmts.len - 1]);
                if (!std.mem.eql(u8, last_k, "ReturnStmt") and !std.mem.eql(u8, last_k, "CXXThrowExpr")) {
                    all_arms_return = false;
                    break;
                }
            }
        }
        try self.writeIndent(indent + 1);
        try self.write(if (all_arms_return) "else => unreachable,\n" else "else => {},\n");
    }
    try self.writeIndent(indent);
    try self.write("}\n");
}

fn emitSwitchCaseValue(self: *CppTranslator, val_node: std.json.Value, cond_int_ty: ?[]const u8) !void {
    const inner = ClangAst.getInner(val_node);
    // Unwrap ConstantExpr to preserve named enum tag `.ok` for enum switches,
    // emit `@intFromEnum(Enum.tag)` (converted to `cond_int_ty` when signedness/width
    // differs) when switching on an integer (`switch (int_fmt)`), and emit anonymous
    // enum constants (`pub const MODE_A: i32 = 1;`) directly.
    if (std.mem.eql(u8, ClangAst.getKind(val_node), "ConstantExpr") and inner.len > 0) {
        const sub = AstUtils.unwrapCastsAndParens(inner[0]);
        if (std.mem.eql(u8, ClangAst.getKind(sub), "DeclRefExpr")) {
            if (ClangAst.getRefDecl(sub)) |rd| {
                const rid = ClangAst.getId(rd);
                if (self.enum_consts.get(rid)) |ec| {
                    const eff_enum_name = if (ec.enum_name.len > 0)
                        ec.enum_name
                    else
                        self.decl_zig_names.get(ec.enum_decl_id) orelse "";
                    if (eff_enum_name.len == 0) {
                        try Exprs.emitDeclRef(self, sub, false);
                    } else if (cond_int_ty) |target_int_ty| {
                        const tag_name = self.enum_alias_canonical_tag.get(rid) orelse ec.variant_name;
                        const needs_conv = !std.mem.eql(u8, ec.underlying_zig, target_int_ty);
                        const wrap = if (needs_conv)
                            try Types.computeIntConvertWrap(self.arena, ec.underlying_zig, target_int_ty, false)
                        else
                            Types.IntConvertWrap{ .prefix = "", .suffix = "" };
                        try self.write(wrap.prefix);
                        try self.write("@intFromEnum(");
                        try Exprs.emitRelativeScopePrefix(self, rid, eff_enum_name);
                        try self.print("{s}.{s})", .{
                            try Types.escapeZigIdent(self.arena, eff_enum_name),
                            try Types.escapeZigIdent(self.arena, tag_name),
                        });
                        try self.write(wrap.suffix);
                    } else {
                        // Map duplicate-value enum alias (`kLast = kLuminosity`) to
                        // its canonical Zig enum tag (`.k_luminosity`) in switch prongs.
                        const tag_name = self.enum_alias_canonical_tag.get(rid) orelse ec.variant_name;
                        try self.print(".{s}", .{try Types.escapeZigIdent(self.arena, tag_name)});
                    }
                    return;
                }
            }
        }
    }
    try Exprs.emitExpr(self, val_node);
}

fn emitTryStmt(self: *CppTranslator, node: std.json.Value, indent: usize) anyerror!void {
    if (self.options.emit_todos) {
        try self.writeIndent(indent);
        try self.write("// TODO(exceptions): C++ try/catch requires lifting to Zig error unions\n");
    }
    const inner = ClangAst.getInner(node);
    if (inner.len > 0) {
        try emitStmt(self, inner[0], indent);
    }
}

fn emitStmtBody(self: *CppTranslator, stmt: std.json.Value, indent: usize) anyerror!void {
    if (std.mem.eql(u8, ClangAst.getKind(stmt), "CompoundStmt")) {
        try emitCompoundContents(self, stmt, indent);
    } else {
        try emitStmt(self, stmt, indent);
    }
}

pub fn emitExprStmt(self: *CppTranslator, node: std.json.Value, indent: usize) anyerror!void {
    // Lift glibc `assert(cond)` / PDFium `DCHECK(cond)` ternary expansions
    // `(cond ? (void)0 : __assert_fail(...))` -> `std.debug.assert(cond);`.
    if (try tryEmitAssertMacro(self, node, indent)) return;

    // Flatten C/C++ comma-operator statement expressions `(a, b, c);`
    // (common in macros like PDFium AES `ADD_ROUND_KEY_4()`) into sequential Zig statements.
    const comma_u = AstUtils.unwrapCastsAndParens(node);
    if (std.mem.eql(u8, ClangAst.getKind(comma_u), "BinaryOperator") and
        std.mem.eql(u8, ClangAst.getStr(comma_u, "opcode") orelse "", ","))
    {
        const c_in = ClangAst.getInner(comma_u);
        if (c_in.len == 2) {
            try emitExprStmt(self, c_in[0], indent);
            try emitExprStmt(self, c_in[1], indent);
            return;
        }
    }

    // Unwrap `ExprWithCleanups` / `ParenExpr` around assignment statements
    // (`(x = a);`, `(safe_code <<= bits);`) and GTest streaming chains
    // (`EXPECT_EQ(a, b) << msg;`) so Zig never sees parenthesized assignments
    // or bogus `_ = try std.testing.expect*`.
    const stmt_node = AstUtils.unwrapGtestStreamExpr(AstUtils.unwrapStmtExpr(node));
    const kind = ClangAst.getKind(stmt_node);
    if (std.mem.eql(u8, kind, "UnaryOperator")) {
        const op = ClangAst.getStr(stmt_node, "opcode") orelse "";
        const inner = ClangAst.getInner(stmt_node);
        if ((std.mem.eql(u8, op, "++") or std.mem.eql(u8, op, "--")) and inner.len == 1) {
            const target_dqt = ClangAst.getDesugaredQualType(inner[0]);
            if (Types.isPointerType(target_dqt) and AstUtils.exprProducesOptionalPtr(self, inner[0])) {
                // Zig forbids `+= 1` on optional many-pointers (`?[*]T`); emit `p = p.? + 1;`.
                try self.writeIndent(indent);
                try Exprs.emitExpr(self, inner[0]);
                try self.write(" = ");
                try Exprs.emitExpr(self, inner[0]);
                try self.write(if (std.mem.eql(u8, op, "++")) ".? + 1;\n" else ".? - 1;\n");
                return;
            }
            const elem_ty = try Types.translateType(self, target_dqt, false);
            const is_unsigned = Types.isUnsignedIntZigType(elem_ty);
            try self.writeIndent(indent);
            try Exprs.emitExpr(self, inner[0]);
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
            try emitAssignStmt(self, inner[0], inner[1], indent);
            return;
        }
    }

    // Lower void-typed `ConditionalOperator` expression statements (such as
    // `ASSERT_HOST(cond)` -> `(cond) ? (void)0 : ASSERT_FAILED.error(...)`) to a
    // proper Zig `if (cond) { ... } else { ... }` statement so Zig never tries
    // peer type resolution between a literal (`0`) and `void`.
    if (std.mem.eql(u8, kind, "ConditionalOperator")) {
        const cond_in = ClangAst.getInner(stmt_node);
        if (cond_in.len >= 3) {
            const cqt = ClangAst.getQualType(stmt_node);
            const tqt = ClangAst.getQualType(cond_in[1]);
            const eqt = ClangAst.getQualType(cond_in[2]);
            if (std.mem.eql(u8, cqt, "void") or std.mem.eql(u8, tqt, "void") or std.mem.eql(u8, eqt, "void") or
                AstUtils.isLiftedVoidCall(self, cond_in[1]) or AstUtils.isLiftedVoidCall(self, cond_in[2]))
            {
                try self.writeIndent(indent);
                try self.write("if (");
                try emitBoolExpr(self, cond_in[0]);
                try self.write(") {\n");
                if (!AstUtils.isTrivialVoidDiscardExpr(cond_in[1])) {
                    try emitExprStmt(self, cond_in[1], indent + 1);
                }
                try self.writeIndent(indent);
                try self.write("} else {\n");
                if (!AstUtils.isTrivialVoidDiscardExpr(cond_in[2])) {
                    try emitExprStmt(self, cond_in[2], indent + 1);
                }
                try self.writeIndent(indent);
                try self.write("}\n");
                return;
            }
        }
    }

    // Skip bare `CXXDefaultArgExpr` / empty expression statements that would
    // emit `undefined;` (failing Zig Sema with `value of type '@TypeOf(undefined)' ignored`).
    if (std.mem.eql(u8, kind, "CXXDefaultArgExpr") and ClangAst.getInner(stmt_node).len == 0) {
        return;
    }
    // Skip trivial `(void)0;` / `(void)x;` no-op cast statements cleanly.
    if (AstUtils.isTrivialVoidDiscardExpr(stmt_node)) {
        return;
    }

    const is_assign = willEmitZigAssignment(self, stmt_node);
    const qt = ClangAst.getQualType(stmt_node);
    const is_void = std.mem.eql(u8, qt, "void") or qt.len == 0 or AstUtils.isLiftedVoidCall(self, stmt_node);

    // Void-returning non-lvalue `operator=` (e.g. `AssertHelper(...) = Message();`):
    // emit a clean Zig block statement without trailing `;` (since Zig rejects
    // `blk: { ... };` and `invalid left-hand side to assignment`).
    if (is_void and isExternalCrossTypeOrRvalueAssign(self, stmt_node)) {
        const op_in = ClangAst.getInner(stmt_node);
        if (op_in.len >= 3 and !isZigAssignableLvalueExpr(op_in[1])) {
            try self.writeIndent(indent);
            try emitRvalueAssignBlock(self, stmt_node, true);
            try self.write("\n");
            return;
        }
    }

    try self.writeIndent(indent);
    if (!is_assign and !is_void) {
        try self.write("_ = ");
    }
    try Exprs.emitExpr(self, stmt_node);
    try self.write(";\n");
}

/// Returns true when `expr` lowers to a valid Zig assignable lvalue (variable,
/// field, pointer deref, array subscript, or reference-returning call) rather
/// than a prvalue/temporary constructor/call (`AssertHelper(...)`, `Mat()`).
pub fn isZigAssignableLvalueExpr(expr: std.json.Value) bool {
    var cur = expr;
    while (true) {
        const k = ClangAst.getKind(cur);
        if (std.mem.eql(u8, k, "ParenExpr") or
            std.mem.eql(u8, k, "ImplicitCastExpr") or
            std.mem.eql(u8, k, "CXXBindTemporaryExpr") or
            std.mem.eql(u8, k, "MaterializeTemporaryExpr") or
            std.mem.eql(u8, k, "ExprWithCleanups"))
        {
            const ci = ClangAst.getInner(cur);
            if (ci.len == 1) {
                cur = ci[0];
                continue;
            }
        }
        break;
    }
    const uk = ClangAst.getKind(cur);
    if (std.mem.eql(u8, uk, "CXXTemporaryObjectExpr") or
        std.mem.eql(u8, uk, "CXXConstructExpr") or
        std.mem.eql(u8, uk, "CXXFunctionalCastExpr") or
        std.mem.eql(u8, uk, "InitListExpr") or
        std.mem.eql(u8, uk, "IntegerLiteral") or
        std.mem.eql(u8, uk, "FloatingLiteral") or
        std.mem.eql(u8, uk, "StringLiteral") or
        std.mem.eql(u8, uk, "CXXBoolLiteralExpr") or
        std.mem.eql(u8, uk, "CXXNullPtrLiteralExpr"))
    {
        return false;
    }
    if (std.mem.eql(u8, uk, "CallExpr") or std.mem.eql(u8, uk, "CXXMemberCallExpr")) {
        return AstUtils.isCallReturningRef(cur);
    }
    if (std.mem.eql(u8, uk, "CXXOperatorCallExpr")) {
        const op_in = ClangAst.getInner(cur);
        if (op_in.len >= 1) {
            const opn = AstUtils.findCalleeName(op_in[0]) orelse "";
            if (std.mem.eql(u8, opn, "operator*") or std.mem.eql(u8, opn, "operator[]")) return true;
            const cqt = ClangAst.getQualType(AstUtils.unwrapCastsAndParens(op_in[0]));
            if (cqt.len > 0 and Types.isReferenceType(Types.extractReturnType(cqt))) return true;
        }
        return false;
    }
    return true;
}

/// Returns true when a `CXXOperatorCallExpr` for `operator=` either assigns to
/// a non-lvalue temporary (`AssertHelper(...) = Msg{}`) or invokes a cross-type
/// external `operator=` (`Mat = MatExpr`, `ByteString = "lit"`, `variant = T`)
/// where direct Zig `lhs = rhs` would fail `ast-check` or Deep Sema.
pub fn isExternalCrossTypeOrRvalueAssign(self: *const CppTranslator, node: std.json.Value) bool {
    if (!std.mem.eql(u8, ClangAst.getKind(node), "CXXOperatorCallExpr")) return false;
    const inner = ClangAst.getInner(node);
    if (inner.len < 3) return false;
    const op_name = AstUtils.findCalleeName(inner[0]) orelse return false;
    if (!std.mem.eql(u8, op_name, "operator=")) return false;
    if (AstUtils.isStlStringExpr(self, inner[1]) or AstUtils.isStlWStringExpr(self, inner[1]) or
        AstUtils.isStlVectorExpr(self, inner[1]) or AstUtils.isStlMapExpr(self, inner[1]) or
        AstUtils.isSmartPtrExpr(self, inner[1]) or AstUtils.isStlLiftedExpr(self, inner[1]) or
        AstUtils.isStlOptionalExpr(self, inner[1]) or AstUtils.isCheckedNumericExpr(self, inner[1]))
    {
        return false;
    }
    if (AstUtils.findCalleeRefId(inner[0])) |cid| {
        if (self.decl_zig_names.contains(cid)) return false;
    }
    // Any non-lvalue LHS (e.g. `AssertHelper(...) = Msg{}`) can never be a Zig LHS.
    if (!isZigAssignableLvalueExpr(inner[1])) return true;
    // Never treat `std::vector<bool>` element proxy (`_Bit_reference` /
    // `vector<bool>::reference`, which lowers to Zig `v.items[i]: bool`) as an
    // external struct needing `.assign(...)`!
    const lhs_u_chk = AstUtils.unwrapCastsAndParens(inner[1]);
    const lhs_qt_chk = ClangAst.getQualType(inner[1]);
    const lhs_dqt_chk = ClangAst.getDesugaredQualType(inner[1]);
    if (std.mem.find(u8, lhs_qt_chk, "_Bit_reference") != null or
        std.mem.find(u8, lhs_dqt_chk, "_Bit_reference") != null or
        std.mem.find(u8, lhs_qt_chk, "__bit_reference") != null or
        std.mem.find(u8, lhs_dqt_chk, "__bit_reference") != null or
        (std.mem.eql(u8, ClangAst.getKind(lhs_u_chk), "CXXOperatorCallExpr") and
            ClangAst.getInner(lhs_u_chk).len >= 2 and
            AstUtils.isStlVectorExpr(self, ClangAst.getInner(lhs_u_chk)[1])))
    {
        return false;
    }
    // Cross-type external `operator=` (`ExtType = OtherType`, `std::variant<A,B> = A`):
    // LHS and RHS have distinct underlying C++ types AND `resolveExternalRecordKey`
    // MUST actually resolve LHS to an external record so `willEmitZigAssignment` and
    // `emitOperatorCallExpr` never disagree (e.g. dependent template `T&` lvalues).
    const lhs_t = Types.stripTypeQualifiers(if (lhs_dqt_chk.len > 0) lhs_dqt_chk else lhs_qt_chk);
    const rhs_raw = ClangAst.getDesugaredQualType(inner[2]);
    const rhs_t = Types.stripTypeQualifiers(if (rhs_raw.len > 0) rhs_raw else ClangAst.getQualType(inner[2]));
    if (lhs_t.len > 0 and rhs_t.len > 0 and !std.mem.eql(u8, lhs_t, rhs_t)) {
        if (Types.mapPrimitiveType(lhs_t) != null or Types.isPointerType(lhs_t)) return false;
        return ExternalDecls.wouldResolveExternalRecordKey(self, ClangAst.getQualType(lhs_u_chk), ClangAst.getDesugaredQualType(lhs_u_chk)) or
            ExternalDecls.wouldResolveExternalRecordKey(self, lhs_qt_chk, lhs_dqt_chk);
    }
    return false;
}

/// Emits a block binding a temporary LHS (`var _tmp_N = <lhs>;`) and invoking
/// either its synthesized external `.assign(<rhs>)` method (when external /
/// cross-type) or direct `_tmp_N = <rhs>` (when same-type).
pub fn emitRvalueAssignBlock(self: *CppTranslator, node: std.json.Value, as_stmt_block: bool) !void {
    const inner = ClangAst.getInner(node);
    const seq = self.next_blk_id;
    const lbl = try self.allocBlkLabel();
    const op_ret_qt = ClangAst.getQualType(node);
    const is_void = std.mem.eql(u8, op_ret_qt, "void") or op_ret_qt.len == 0;
    const op_ret_lval = !is_void and ExternalDecls.isLvalueRefReturnCall(self, node, "operator=");

    const lhs_unw = AstUtils.unwrapCastsAndParens(inner[1]);
    const rk_opt = (try ExternalDecls.resolveExternalRecordKey(self, ClangAst.getQualType(lhs_unw), ClangAst.getDesugaredQualType(lhs_unw))) orelse
        try ExternalDecls.resolveExternalRecordKey(self, ClangAst.getQualType(inner[1]), ClangAst.getDesugaredQualType(inner[1]));

    const use_assign_method = rk_opt != null;
    var assign_m: []const u8 = "assign";
    if (rk_opt) |rk| {
        assign_m = try ExternalDecls.recordDemandedExtMember(self, rk, .{
            .name = "assign",
            .kind = .method,
            .qual_type = op_ret_qt,
            .desugared_qual_type = ClangAst.getDesugaredQualType(node),
            .param_count = 1,
            .returns_ref = op_ret_lval,
        });
    }

    if (as_stmt_block) {
        try self.print("{{ var _tmp_{d} = ", .{seq});
        try Exprs.emitExpr(self, inner[1]);
        if (use_assign_method) {
            try self.print("; _tmp_{d}.{s}(", .{ seq, try Types.escapeZigIdent(self.arena, assign_m) });
            try Exprs.emitExpr(self, inner[2]);
            try self.write("); }");
        } else {
            try self.print("; _tmp_{d} = ", .{seq});
            try Exprs.emitExpr(self, inner[2]);
            try self.print("; _ = &_tmp_{d}; }}", .{seq});
        }
    } else {
        try self.print("({s}: {{ var _tmp_{d} = ", .{ lbl, seq });
        try Exprs.emitExpr(self, inner[1]);
        if (use_assign_method) {
            try self.print("; break :{s} _tmp_{d}.{s}(", .{ lbl, seq, try Types.escapeZigIdent(self.arena, assign_m) });
            try Exprs.emitExpr(self, inner[2]);
            try self.write("); })");
            if (op_ret_lval) try self.write(".*");
        } else if (is_void) {
            try self.print("; _tmp_{d} = ", .{seq});
            try Exprs.emitExpr(self, inner[2]);
            try self.print("; _ = &_tmp_{d}; break :{s}; }})", .{ seq, lbl });
        } else {
            try self.print("; _tmp_{d} = ", .{seq});
            try Exprs.emitExpr(self, inner[2]);
            try self.print("; break :{s} _tmp_{d}; }})", .{ lbl, seq });
        }
    }
}

/// Returns true when `emitExpr(node)` emits a Zig assignment or compound-
/// assignment statement (`a = b`, `a += b`, `a +%= b`, etc.), which Zig
/// forbids wrapping in `_ = ...;` (`expected ';' after statement`).
pub fn willEmitZigAssignment(self: *const CppTranslator, node: std.json.Value) bool {
    const kind = ClangAst.getKind(node);
    if (std.mem.eql(u8, kind, "CompoundAssignOperator")) {
        // `bool |= / &= / ^=` lowers to a value-returning labeled block expression
        // `(blk_N: { ... break :blk_N _lhs.*; })`, so statement context MUST prepend `_ = `.
        const op = ClangAst.getStr(node, "opcode") orelse "";
        const dqt = ClangAst.getDesugaredQualType(node);
        const qt = ClangAst.getQualType(node);
        if ((std.mem.eql(u8, op, "|=") or std.mem.eql(u8, op, "&=") or std.mem.eql(u8, op, "^=")) and
            (std.mem.eql(u8, Types.stripTypeQualifiers(dqt), "bool") or std.mem.eql(u8, Types.stripTypeQualifiers(qt), "bool")))
        {
            return false;
        }
        return true;
    }
    if (std.mem.eql(u8, kind, "BinaryOperator") and AstUtils.isAssignmentOp(ClangAst.getStr(node, "opcode") orelse "")) {
        return true;
    }
    if (std.mem.eql(u8, kind, "CallExpr")) {
        const inner = ClangAst.getInner(node);
        if (inner.len >= 1) {
            if (AstUtils.findCalleeName(inner[0])) |cname| {
                if (std.mem.eql(u8, cname, "__builtin_va_start") or
                    std.mem.eql(u8, cname, "va_start") or
                    std.mem.eql(u8, cname, "__builtin_va_copy") or
                    std.mem.eql(u8, cname, "va_copy"))
                {
                    return true;
                }
            }
        }
    }
    if (std.mem.eql(u8, kind, "CXXOperatorCallExpr")) {
        const inner = ClangAst.getInner(node);
        if (inner.len < 2) return false;
        const op_name = AstUtils.findCalleeName(inner[0]) orelse return false;
        if (std.mem.eql(u8, op_name, "operator=")) {
            // Lifted `std::string`/`std::wstring`/`std::vector`/`std::map` `operator=`
            // lowers to a block expression returning a true Zig lvalue (`(_blk: { ... }).*`)
            // so chained `a = (b = "hi")`, `(s = "hi").size()`, and `return (v = makeVec())`
            // all work; standalone statements MUST therefore discard with `_ = `.
            if (AstUtils.isStlStringExpr(self, inner[1]) or AstUtils.isStlWStringExpr(self, inner[1]) or
                AstUtils.isStlVectorExpr(self, inner[1]) or AstUtils.isStlMapExpr(self, inner[1]))
            {
                return false;
            }
            if (AstUtils.isSmartPtrExpr(self, inner[1]) or
                AstUtils.isStlLiftedExpr(self, inner[1]) or AstUtils.isStlOptionalExpr(self, inner[1]) or
                AstUtils.isCheckedNumericExpr(self, inner[1]))
            {
                return true;
            }
            if (AstUtils.findCalleeRefId(inner[0])) |cid| {
                if (self.decl_zig_names.contains(cid)) return false;
            }
            if (isExternalCrossTypeOrRvalueAssign(self, node)) return false;
            return true;
        }
        if (AstUtils.isCompoundAssignOpName(op_name)) {
            // If `emitOperatorCallExpr` lowers to a user/skipped-header method
            // call (`x.addAssign(&y)`), it may return a value (`*Self` or `Self`);
            // only fallback compound-assign (`x += y`) emits a Zig assignment stmt.
            if (AstUtils.isStlStringExpr(self, inner[1]) or AstUtils.isStlWStringExpr(self, inner[1]) or AstUtils.isCheckedNumericExpr(self, inner[1])) {
                return true;
            }
            if (AstUtils.findCalleeRefId(inner[0])) |cid| {
                if (self.decl_zig_names.contains(cid)) return false;
            }
            if (AstUtils.findCalleeRefKind(inner[0])) |ckind| {
                if (std.mem.eql(u8, ckind, "CXXMethodDecl") or std.mem.eql(u8, ckind, "CXXConversionDecl")) {
                    return false;
                }
            }
            // Non-member overloaded compound-assign on an external struct/record
            // (`ExtCoord operator+=(ExtCoord&, ...)`) lowers in `emitOperatorCallExpr`
            // to `lhs.addAssign(rhs)`, which returns a value and MUST be discarded.
            // Enums (`u->flags |= FLAG`), user templates (`tmp /= b`), and primitives
            // fall through to native Zig compound assignment (`lhs |= rhs`), which
            // MUST NOT be prefixed with `_ = `! Match `resolveExternalRecordKey` exactly.
            const lhs_dqt = ClangAst.getDesugaredQualType(inner[1]);
            const lhs_qt = ClangAst.getQualType(inner[1]);
            if (ExternalDecls.wouldResolveExternalRecordKey(self, lhs_qt, lhs_dqt)) {
                return false;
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
    const u = AstUtils.unwrapCastsAndParens(node);
    if (!std.mem.eql(u8, ClangAst.getKind(u), "ConditionalOperator")) return false;
    const inner = ClangAst.getInner(u);
    if (inner.len != 3) return false;
    if (AstUtils.exprCallsAssertFail(inner[2])) {
        self.uses_std = true;
        try self.writeIndent(indent);
        try self.print("{s}.debug.assert(", .{self.std_alias});
        try emitBoolExpr(self, inner[0]);
        try self.write(");\n");
        return true;
    }
    if (AstUtils.exprCallsAssertFail(inner[1])) {
        self.uses_std = true;
        try self.writeIndent(indent);
        try self.print("{s}.debug.assert(!(", .{self.std_alias});
        try emitBoolExpr(self, inner[0]);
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
    const clean_qt = Types.stripTypeQualifiers(qt);
    const clean_dqt = Types.stripTypeQualifiers(dqt);
    const rnode = self.record_nodes_by_name.get(clean_qt) orelse
        self.record_nodes_by_name.get(clean_dqt) orelse return false;
    const tag = ClangAst.getStr(rnode, "tagUsed") orelse "struct";
    return std.mem.eql(u8, tag, "union") and !Decls.isRecordNodeCAbiCompatible(self, rnode, 0);
}

/// If `lhs` is a direct field access (`u.field` or `p->field`) on a bare Zig
/// `union`, emits `u = .{ .field = <rhs> }` (activating the union tag) and
/// returns `true`.
pub fn tryEmitBareUnionFieldAssign(
    self: *CppTranslator,
    lhs: std.json.Value,
    rhs: std.json.Value,
) anyerror!bool {
    const lu = AstUtils.unwrapCastsAndParens(lhs);
    if (!std.mem.eql(u8, ClangAst.getKind(lu), "MemberExpr")) return false;
    const m_in = ClangAst.getInner(lu);
    if (m_in.len == 0) return false;
    const base = m_in[0];
    const bqt = ClangAst.getQualType(base);
    const bdqt = ClangAst.getDesugaredQualType(base);
    if (!isBareUnionQualType(self, bqt, bdqt)) return false;
    const field = ClangAst.getStr(lu, "name") orelse return false;
    const is_arrow = ClangAst.getBool(lu, "isArrow");
    if (is_arrow) {
        const base_u = AstUtils.unwrapCastsAndParens(base);
        const base_k = ClangAst.getKind(base_u);
        const is_decayed_arr = AstUtils.isFixedArrayDecayExpr(base);
        // Many-item pointers (`[*]T`, `?[*]T`), pointer arithmetic `(p + 1)`,
        // and decayed fixed arrays (`(&arr)`) cannot use single-item `.*` in
        // Zig — index element `[0]` (or `.?[0]` when optional) instead.
        const is_many_ptr = std.mem.eql(u8, base_k, "BinaryOperator") or
            AstUtils.isExprIndexedPtr(self, base) or is_decayed_arr;
        const needs_parens = std.mem.eql(u8, base_k, "UnaryOperator") or
            std.mem.eql(u8, base_k, "BinaryOperator") or
            std.mem.eql(u8, base_k, "ConditionalOperator") or
            is_decayed_arr;
        if (needs_parens) try self.write("(");
        try Exprs.emitExpr(self, base);
        if (needs_parens) try self.write(")");
        if (is_many_ptr) {
            if (AstUtils.exprProducesOptionalPtr(self, base)) {
                try self.write(".?[0]");
            } else {
                try self.write("[0]");
            }
        } else if (AstUtils.exprProducesOptionalPtr(self, base)) {
            try self.write(".?.*");
        } else {
            try self.write(".*");
        }
    } else {
        try Exprs.emitExpr(self, base);
    }
    try self.print(" = .{{ .{s} = ", .{try Types.escapeZigIdent(self.arena, field)});
    try Exprs.emitExpr(self, rhs);
    try self.write(" }");
    return true;
}

/// Emits `lhs = rhs;` cleanly, flattening C++ chained assignments
/// (`d = i = 3;` -> `i = 3; d = @as(f64, @floatFromInt(i));`) while
/// preserving any implicit/explicit conversion wrappers around the inner RHS.
fn emitAssignStmt(self: *CppTranslator, lhs: std.json.Value, rhs: std.json.Value, indent: usize) anyerror!void {
    const rhs_u = AstUtils.unwrapCastsAndParens(rhs);
    if (std.mem.eql(u8, ClangAst.getKind(rhs_u), "BinaryOperator") and
        std.mem.eql(u8, ClangAst.getStr(rhs_u, "opcode") orelse "", "="))
    {
        const r_in = ClangAst.getInner(rhs_u);
        if (r_in.len == 2) {
            try emitAssignStmt(self, r_in[0], r_in[1], indent);
            try self.writeIndent(indent);
            try Exprs.emitExpr(self, lhs);
            try self.write(" = ");
            if (castChainHasNumericCast(rhs, rhs_u)) {
                try emitCastChainAround(self, rhs, rhs_u, r_in[0]);
            } else {
                // Reconcile pointer shape/nullability mismatches (`[*]const T = ?[*]T`,
                // `?[*]const T = ?*const T`) on outer chained pointer assignments too.
                try emitPtrCoercedRhs(self, lhs, r_in[0]);
            }
            try self.write(";\n");
            return;
        }
    }
    try self.writeIndent(indent);
    // Lift `m[k] = v;` on `std::map` / `std::unordered_map` directly to
    // `zest_map.put(&m, k, v);` (duping string keys on insert and freeing
    // any overwritten owned value cleanly).
    const lhs_u = AstUtils.unwrapCastsAndParens(lhs);
    // Skip specialized LHS rewrites (`zest_map.put`, bare-union assign) when
    // `ReturnStmt` assignment splitting already captured `const _ret_lhs_N = &lhs;`
    // so side-effecting LHS expressions (`return m[i++] = 42;`) write through
    // `_ret_lhs_N.*` without double-evaluating `i++` or rehashing.
    const lhs_is_subst = self.expr_subst_target != null and
        (AstUtils.astNodeIdentity(lhs) == self.expr_subst_target or AstUtils.astNodeIdentity(lhs_u) == self.expr_subst_target);
    if (!lhs_is_subst and std.mem.eql(u8, ClangAst.getKind(lhs_u), "CXXOperatorCallExpr")) {
        const l_in = ClangAst.getInner(lhs_u);
        if (l_in.len >= 3 and std.mem.eql(u8, AstUtils.findCalleeName(l_in[0]) orelse "", "operator[]") and
            AstUtils.isStlMapExpr(self, l_in[1]))
        {
            self.uses_map_helpers = true;
            try self.write("zest_map.put(");
            try Exprs.emitMapPtrExpr(self, l_in[1], false);
            try self.write(", ");
            try Exprs.emitMapKeyArg(self, l_in[2], AstUtils.isStlStringMapExpr(self, l_in[1]));
            try self.write(", ");
            try Exprs.emitExpr(self, rhs);
            try self.write(");\n");
            return;
        }
    }
    if (!lhs_is_subst and try tryEmitBareUnionFieldAssign(self, lhs, rhs)) {
        try self.write(";\n");
        return;
    }
    try Exprs.emitExpr(self, lhs);
    try self.write(" = ");
    try emitPtrCoercedRhs(self, lhs, rhs);
    try self.write(";\n");
}

/// Emits `rhs` for assignment to `lhs`, reconciling pointer shape mismatches
/// between C/C++ raw pointers and Zig's distinct `?*T` / `[*]T` / `?[*]T` types:
/// - `(T*)malloc(...)` (`BitCast`) assigned to `[*]T` / `?[*]T` -> `@as([*]T / ?[*]T, @ptrCast(@alignCast(...)))`
/// - `new T[n]` (`.ptr`, type `[*]T`) assigned to `?*T` -> `@ptrCast((alloc(...)).ptr)`
/// - Single-item `?*T` assigned to `[*]T` / `?[*]T` -> `@ptrCast(...)` (with `.?` if non-optional)
fn emitPtrCoercedRhs(self: *CppTranslator, lhs: std.json.Value, rhs: std.json.Value) anyerror!void {
    const lhs_qt = ClangAst.getQualType(lhs);
    const lhs_u_for_ext = AstUtils.unwrapCastsAndParens(lhs);
    // For external struct fields (`amatchres.pmatch`), `renderExtRecordBody`
    // chooses `[*]T` vs `?*T` strictly via `ext_indexed_field_names`, so match
    // that exact criterion here instead of `indexed_ptr_ids` (which may be
    // propagated by `propagatePtrUsage` without widening the external field).
    const lhs_indexed = blk: {
        if (!Types.isPointerType(lhs_qt) or AstUtils.isNewArrayExpr(self, lhs)) break :blk false;
        // A C++ reference-to-pointer (`T*& dst`, emitted as `*?*T`) ALWAYS holds a
        // single-item `?*T` slot — never treat it as `[*]T` even if `dst` is indexed
        // elsewhere (`dst[0]`), so `dst = new T[n]` wraps `@ptrCast((alloc(...)).ptr)`.
        if (std.mem.eql(u8, ClangAst.getKind(lhs_u_for_ext), "DeclRefExpr")) {
            if (ClangAst.getRefDecl(lhs_u_for_ext)) |rd| {
                if (self.ref_var_ids.contains(ClangAst.getId(rd))) break :blk false;
            }
        }
        if (std.mem.eql(u8, ClangAst.getKind(lhs_u_for_ext), "MemberExpr")) {
            const mid = ClangAst.getReferencedMemberDeclId(lhs_u_for_ext) orelse "";
            if (mid.len > 0 and !self.user_decl_ids.contains(mid)) {
                break :blk self.ext_indexed_field_ids.contains(mid);
            }
        }
        break :blk AstUtils.isExprIndexedPtr(self, lhs);
    };
    const lhs_nullable = Types.isPointerType(lhs_qt) and AstUtils.isExprNullablePtr(self, lhs);
    const rhs_u = AstUtils.unwrapCastsAndParens(rhs);
    if (std.mem.eql(u8, ClangAst.getKind(rhs_u), "CXXNewExpr") and AstUtils.unwrapToDerivedToBase(rhs) == null) {
        const is_arr_new = ClangAst.getBool(rhs_u, "isArray");
        const needs_ptr_cast = is_arr_new and Types.isPointerType(lhs_qt) and !lhs_indexed and !AstUtils.isNewArrayExpr(self, lhs);
        if (needs_ptr_cast) try self.write("@ptrCast(");
        try Exprs.emitNewExprEx(self, rhs_u, !AstUtils.isNewArrayExpr(self, lhs));
        if (needs_ptr_cast) try self.write(")");
        return;
    }
    if (lhs_indexed) {
        if (try tryEmitBitCastForIndexedPtr(self, rhs, lhs_nullable)) return;
        if (AstUtils.isAddressOfExpr(rhs)) {
            // Assigning `&single_val` (`*T`) to an indexed pointer (`[*]T` / `?[*]T`)
            // requires `@ptrCast(&single_val)` in Zig.
            try self.write("@ptrCast(");
            try Exprs.emitExpr(self, rhs);
            try self.write(")");
            return;
        }
        if (AstUtils.isExprIndexedPtr(self, rhs) and !lhs_nullable and AstUtils.exprProducesOptionalPtr(self, rhs)) {
            // Assigning nullable indexed pointer (`?[*]T`, e.g. `m.data`) to
            // non-nullable indexed pointer (`[*]const T`, e.g. `m.datastart`) requires `.?`.
            try Exprs.emitExpr(self, rhs);
            try self.write(".?");
            return;
        }
        if (!AstUtils.isExprIndexedPtr(self, rhs) and !AstUtils.isNullLiteralExpr(rhs) and !AstUtils.isFixedArrayDecayExpr(rhs) and
            Types.isPointerType(ClangAst.getQualType(rhs)))
        {
            // Single-item `?*T` expression (e.g. `prob->x[i]`) assigned to `[*]T` / `?[*]T`.
            try self.write("@ptrCast(");
            try Exprs.emitExpr(self, rhs);
            if (!lhs_nullable and AstUtils.exprProducesOptionalPtr(self, rhs)) {
                try self.write(".?");
            }
            try self.write(")");
            return;
        }
    } else if (Types.isPointerType(lhs_qt) and
        (AstUtils.isExprIndexedPtr(self, rhs) or AstUtils.isPtrArithExpr(rhs) or AstUtils.isSpanOrVecDataPtrExpr(self, rhs)) and
        !Types.isConstCharPtrType(lhs_qt) and !Types.isConstWCharPtrType(lhs_qt) and
        !AstUtils.isNullLiteralExpr(rhs) and !AstUtils.isFixedArrayDecayExpr(rhs) and
        (Types.isPointerType(ClangAst.getQualType(rhs)) or Types.isPointerType(ClangAst.getDesugaredQualType(rhs))))
    {
        // Indexed many-pointer or pointer-arithmetic (`[*]T` / `?[*]T`) assigned
        // to single-item `?*T` (e.g. `amatchres.pmatch = pmatchres;`, `ptr = base + off;`)
        // requires `@ptrCast(...)` in Zig.
        try self.write("@ptrCast(");
        try Exprs.emitExpr(self, rhs);
        try self.write(")");
        return;
    }
    try Exprs.emitExpr(self, rhs);
}

/// When `rhs` is a `BitCast` (`CStyleCastExpr` / `CXXStaticCastExpr` /
/// `ImplicitCastExpr`, e.g. `(Item*)malloc(...)`) targeting a destination
/// known to be `[*]T` / `?[*]T`, emits the target many-pointer type directly
/// instead of single-item `?*T` so Zig never rejects `expected '[*]T', found '?*T'`.
pub fn tryEmitBitCastForIndexedPtr(self: *CppTranslator, rhs: std.json.Value, target_nullable: bool) anyerror!bool {
    var cur = rhs;
    while (true) {
        const k = ClangAst.getKind(cur);
        if (std.mem.eql(u8, k, "ParenExpr") or std.mem.eql(u8, k, "ExprWithCleanups")) {
            const ci = ClangAst.getInner(cur);
            if (ci.len == 0) return false;
            cur = ci[0];
            continue;
        }
        if (std.mem.eql(u8, k, "CStyleCastExpr") or
            std.mem.eql(u8, k, "CXXStaticCastExpr") or
            std.mem.eql(u8, k, "CXXReinterpretCastExpr") or
            std.mem.eql(u8, k, "ImplicitCastExpr"))
        {
            const ck = ClangAst.getStr(cur, "castKind") orelse "";
            const ci = ClangAst.getInner(cur);
            if (ci.len == 0) return false;
            if (std.mem.eql(u8, ck, "BitCast")) {
                const dst_dqt = ClangAst.getDesugaredQualType(cur);
                const dst_qt = ClangAst.getQualType(cur);
                const src_qt = ClangAst.getQualType(ci[0]);
                const src_dqt = ClangAst.getDesugaredQualType(ci[0]);
                const dst = try Types.translateTypeFull(self, dst_dqt, true, target_nullable, false);
                // When casting an optional source pointer (`malloc` -> `?*anyopaque`,
                // `?*U`) into a non-optional many-pointer (`[*]T`), unwrap `.?` inside
                // `@ptrCast` / `@alignCast` so Zig never rejects `expected '[*]T', found '?[*]T'`.
                const needs_unwrap = !target_nullable and AstUtils.exprProducesOptionalPtr(self, ci[0]);
                const needs_const_cast = (Types.isConstPointee(src_dqt) or Types.isConstPointee(src_qt)) and
                    !Types.isConstPointee(dst_dqt) and !Types.isConstPointee(dst_qt);
                const needs_align_cast = std.mem.find(u8, dst, "anyopaque") == null;
                try self.print("@as({s}, @ptrCast(", .{dst});
                if (needs_align_cast) try self.write("@alignCast(");
                if (needs_const_cast) try self.write("@constCast(");
                try Exprs.emitExpr(self, ci[0]);
                if (needs_unwrap) try self.write(".?");
                if (needs_const_cast) try self.write(")");
                if (needs_align_cast) try self.write(")");
                try self.write("))");
                return true;
            }
            if (std.mem.eql(u8, ck, "NoOp") or std.mem.eql(u8, ck, "LValueToRValue")) {
                cur = ci[0];
                continue;
            }
        }
        return false;
    }
}

/// Returns true when the implicit cast chain between `wrapper` and `target_node`
/// contains a numeric conversion (`FloatingToIntegral`, `IntegralToFloating`,
/// `FloatingCast`, `IntegralCast`) that must be preserved around the replaced LHS.
fn castChainHasNumericCast(wrapper: std.json.Value, target_node: std.json.Value) bool {
    var cur = wrapper;
    const tid = ClangAst.getId(target_node);
    var depth: usize = 0;
    while (depth < 32) : (depth += 1) {
        const wid = ClangAst.getId(cur);
        if (wid.len > 0 and std.mem.eql(u8, wid, tid)) return false;
        const wk = ClangAst.getKind(cur);
        const inner = ClangAst.getInner(cur);
        if (inner.len == 0) return false;
        if (std.mem.eql(u8, wk, "ImplicitCastExpr")) {
            const ck = ClangAst.getStr(cur, "castKind") orelse "";
            if (std.mem.eql(u8, ck, "FloatingToIntegral") or
                std.mem.eql(u8, ck, "IntegralToFloating") or
                std.mem.eql(u8, ck, "FloatingCast") or
                std.mem.eql(u8, ck, "IntegralCast"))
            {
                return true;
            }
        }
        cur = inner[0];
    }
    return false;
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
        try Exprs.emitExpr(self, replacement);
        return;
    }
    const wk = ClangAst.getKind(wrapper);
    const inner = ClangAst.getInner(wrapper);
    if (inner.len == 0) {
        try Exprs.emitExpr(self, replacement);
        return;
    }
    if (std.mem.eql(u8, wk, "ImplicitCastExpr")) {
        const ck = ClangAst.getStr(wrapper, "castKind") orelse "";
        const dst_qt = ClangAst.getQualType(wrapper);
        const src_qt = ClangAst.getQualType(inner[0]);
        if (std.mem.eql(u8, ck, "FloatingToIntegral")) {
            const dst = try Types.translateType(self, dst_qt, false);
            try self.print("@as({s}, @intFromFloat(", .{dst});
            try emitCastChainAround(self, inner[0], target_node, replacement);
            try self.write("))");
            return;
        }
        if (std.mem.eql(u8, ck, "IntegralToFloating")) {
            const dst = try Types.translateType(self, dst_qt, false);
            try self.print("@as({s}, @floatFromInt(", .{dst});
            try emitCastChainAround(self, inner[0], target_node, replacement);
            try self.write("))");
            return;
        }
        if (std.mem.eql(u8, ck, "FloatingCast")) {
            const dst = try Types.translateType(self, dst_qt, false);
            const src = try Types.translateType(self, src_qt, false);
            if (!std.mem.eql(u8, dst, src)) {
                try self.print("@as({s}, @floatCast(", .{dst});
                try emitCastChainAround(self, inner[0], target_node, replacement);
                try self.write("))");
                return;
            }
        }
        if (std.mem.eql(u8, ck, "IntegralCast")) {
            const dst = try Types.translateType(self, dst_qt, false);
            const src = try Types.translateType(self, src_qt, false);
            if (!std.mem.eql(u8, dst, src)) {
                try self.print("@as({s}, @intCast(", .{dst});
                try emitCastChainAround(self, inner[0], target_node, replacement);
                try self.write("))");
                return;
            }
        }
    }
    try emitCastChainAround(self, inner[0], target_node, replacement);
}

/// Emits a `for (...; ...; inc)` continue expression inside Zig's `while (...) : (inc)`.
/// Flattens C++ comma-operator continue chains (`i++, j += 2`) into a clean
/// Zig block `{ i += 1; j += 2; }` so void assignments never wrap `break :blk`.
fn emitLoopContinueExpr(self: *CppTranslator, node: std.json.Value) anyerror!void {
    const u = AstUtils.unwrapCastsAndParens(node);
    const kind = ClangAst.getKind(u);
    if (std.mem.eql(u8, kind, "BinaryOperator") and
        std.mem.eql(u8, ClangAst.getStr(u, "opcode") orelse "", ","))
    {
        const inner = ClangAst.getInner(u);
        if (inner.len == 2) {
            try self.write("{ ");
            try emitLoopContinueItems(self, u);
            try self.write("}");
            return;
        }
    }
    try emitLoopContinueSingle(self, u);
}

fn emitLoopContinueItems(self: *CppTranslator, node: std.json.Value) anyerror!void {
    const u = AstUtils.unwrapCastsAndParens(node);
    if (std.mem.eql(u8, ClangAst.getKind(u), "BinaryOperator") and
        std.mem.eql(u8, ClangAst.getStr(u, "opcode") orelse "", ","))
    {
        const inner = ClangAst.getInner(u);
        if (inner.len == 2) {
            try emitLoopContinueItems(self, inner[0]);
            try emitLoopContinueItems(self, inner[1]);
            return;
        }
    }
    try emitLoopContinueSingle(self, u);
    try self.write("; ");
}

fn emitLoopContinueSingle(self: *CppTranslator, node: std.json.Value) anyerror!void {
    const u = AstUtils.unwrapStmtExpr(node);
    const kind = ClangAst.getKind(u);
    if (std.mem.eql(u8, kind, "UnaryOperator")) {
        const op = ClangAst.getStr(u, "opcode") orelse "";
        const inner = ClangAst.getInner(u);
        if ((std.mem.eql(u8, op, "++") or std.mem.eql(u8, op, "--")) and inner.len == 1) {
            const elem_ty = try Types.translateType(self, ClangAst.getDesugaredQualType(inner[0]), false);
            const is_unsigned = Types.isUnsignedIntZigType(elem_ty);
            try Exprs.emitExpr(self, inner[0]);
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
            if (try tryEmitBareUnionFieldAssign(self, inner[0], inner[1])) {
                return;
            }
            try Exprs.emitExpr(self, inner[0]);
            try self.write(" = ");
            try Exprs.emitExpr(self, inner[1]);
            return;
        }
    }
    const is_assign = willEmitZigAssignment(self, u);
    const qt = ClangAst.getQualType(u);
    const is_void = std.mem.eql(u8, qt, "void") or qt.len == 0 or AstUtils.isLiftedVoidCall(self, u);
    if (!is_assign and !is_void) {
        try self.write("_ = ");
    }
    try Exprs.emitExpr(self, u);
}

// -----------------------------------------------------------------------
// Expressions
// -----------------------------------------------------------------------

pub fn emitBoolExpr(self: *CppTranslator, node: std.json.Value) anyerror!void {
    // Lift `while (1)` -> `while (true)` and `if (0)` -> `if (false)`.
    const unwrapped = AstUtils.unwrapCastsAndParens(node);
    if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "IntegerLiteral")) {
        const val = ClangAst.getStr(unwrapped, "value") orelse "0";
        try self.write(if (std.mem.eql(u8, val, "0")) "false" else "true");
        return;
    }
    const qt = ClangAst.getQualType(node);
    if (std.mem.eql(u8, qt, "bool")) {
        try Exprs.emitExpr(self, node);
        return;
    }
    // Dependent template comparisons and logical ops (`a == 0`, `a && b`, `!x`)
    // carry `qualType = "<dependent type>"` in Clang AST, yet always emit Zig `bool`.
    // Never append `) != 0` onto them (which fails with `incompatible types: 'bool' and 'comptime_int'`).
    if (Types.isDependentOrAutoType(qt)) {
        const uk = ClangAst.getKind(unwrapped);
        if (std.mem.eql(u8, uk, "BinaryOperator")) {
            const bop = ClangAst.getStr(unwrapped, "opcode") orelse "";
            if (std.mem.eql(u8, bop, "==") or std.mem.eql(u8, bop, "!=") or
                std.mem.eql(u8, bop, "<") or std.mem.eql(u8, bop, "<=") or
                std.mem.eql(u8, bop, ">") or std.mem.eql(u8, bop, ">=") or
                std.mem.eql(u8, bop, "&&") or std.mem.eql(u8, bop, "||"))
            {
                try Exprs.emitExpr(self, node);
                return;
            }
        } else if (std.mem.eql(u8, uk, "UnaryOperator") and
            std.mem.eql(u8, ClangAst.getStr(unwrapped, "opcode") orelse "", "!"))
        {
            try Exprs.emitExpr(self, node);
            return;
        } else if (std.mem.eql(u8, uk, "CXXOperatorCallExpr")) {
            const o_in = ClangAst.getInner(unwrapped);
            if (o_in.len >= 1) {
                const oname = AstUtils.findCalleeName(o_in[0]) orelse "";
                if (std.mem.eql(u8, oname, "operator==") or std.mem.eql(u8, oname, "operator!=") or
                    std.mem.eql(u8, oname, "operator<") or std.mem.eql(u8, oname, "operator<=") or
                    std.mem.eql(u8, oname, "operator>") or std.mem.eql(u8, oname, "operator>=") or
                    std.mem.eql(u8, oname, "operator&&") or std.mem.eql(u8, oname, "operator||") or
                    std.mem.eql(u8, oname, "operator!"))
                {
                    try Exprs.emitExpr(self, node);
                    return;
                }
            }
        }
    }
    if (Types.isPointerType(qt) or Types.isStlOptionalType(qt) or AstUtils.isSmartPtrExpr(self, node)) {
        try self.write("(");
        try Exprs.emitExpr(self, node);
        try self.write(") != null");
        return;
    }
    try self.write("(");
    try Exprs.emitExpr(self, node);
    try self.write(") != 0");
}
