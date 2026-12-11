//! Core expression, cast, reference, and operator lowering for `CppTranslator`.
//!
//! Lowers non-call C++ expression AST nodes and shared operand adapters:
//! - Primary expressions (`emitExpr`), `new`, `this`, `InitListExpr`, and
//!   capturing `LambdaExpr` closures.
//! - Implicit and explicit C++ casts (`emitImplicitCast`, `emitExplicitCast`,
//!   checked integer/enum conversions).
//! - `DeclRefExpr`, `MemberExpr`, relative namespace/record qualification, and
//!   transitive concrete `DerivedToBase` field-chain projection.
//! - Binary and unary operators, slice/pointer/index/reference adapters, and
//!   lifted STL container operand emitters (`zest_map`, `zest_vec`, strings,
//!   and pointer ranges).

const std = @import("std");
const ClangAst = @import("ClangAst.zig");
const Root = @import("CppTranslator.zig");
const CppTranslator = Root.CppTranslator;
const Indexing = @import("indexing.zig");
const ExternalDecls = @import("external_decls.zig");
const Decls = @import("decls.zig");
const Stmts = @import("stmts.zig");
const Calls = @import("calls.zig");
const Types = @import("types.zig");
const AstUtils = @import("ast_utils.zig");

pub fn emitExpr(self: *CppTranslator, node: std.json.Value) anyerror!void {
    if (self.expr_subst_target) |target| {
        if (AstUtils.astNodeIdentity(node) == target) {
            if (self.expr_subst_node) |subst_node| {
                const saved_target = self.expr_subst_target;
                self.expr_subst_target = null;
                defer self.expr_subst_target = saved_target;
                try emitExpr(self, subst_node);
            } else {
                try self.write(self.expr_subst_text);
            }
            return;
        }
    }
    const kind = ClangAst.getKind(node);
    const inner = ClangAst.getInner(node);

    if (std.mem.eql(u8, kind, "ImplicitCastExpr")) {
        try emitImplicitCast(self, node);
    } else if (std.mem.eql(u8, kind, "CXXStaticCastExpr") or
        std.mem.eql(u8, kind, "CStyleCastExpr") or
        std.mem.eql(u8, kind, "CXXFunctionalCastExpr"))
    {
        try emitExplicitCast(self, node);
    } else if (std.mem.eql(u8, kind, "CXXReinterpretCastExpr")) {
        const ck = ClangAst.getStr(node, "castKind") orelse "";
        const vcat = ClangAst.getStr(node, "valueCategory") orelse "";
        if (inner.len > 0 and (std.mem.eql(u8, ck, "LValueBitCast") or
            (std.mem.eql(u8, vcat, "lvalue") and !Types.isPointerType(ClangAst.getQualType(node)))))
        {
            const dst_qt = ClangAst.getQualType(node);
            const dst_dqt = ClangAst.getDesugaredQualType(node);
            const src_qt = ClangAst.getQualType(inner[0]);
            const src_dqt = ClangAst.getDesugaredQualType(inner[0]);
            if (try ExternalDecls.resolveExternalRecordKey(self, src_qt, src_dqt)) |src_rk| {
                try ExternalDecls.ensureExternalRecordNonEmpty(self, src_rk);
            }
            const eff_dst = if (Types.shouldPreferDesugaredType(dst_qt, dst_dqt)) dst_dqt else dst_qt;
            const dst_ty = try Types.translateType(self, eff_dst, false);
            const is_const_dst = std.mem.startsWith(u8, dst_qt, "const ") or std.mem.endsWith(u8, dst_qt, " const") or
                std.mem.startsWith(u8, dst_dqt, "const ") or std.mem.endsWith(u8, dst_dqt, " const") or
                blk_ac: {
                    if (self.user_type_alias_targets.get(Types.stripTypeQualifiers(dst_qt))) |at| {
                        const at_t = std.mem.trim(u8, at, " \t");
                        break :blk_ac std.mem.endsWith(u8, at_t, " const") or
                            (std.mem.startsWith(u8, at_t, "const ") and !Types.isPointerType(at_t));
                    }
                    break :blk_ac false;
                };
            const needs_align = std.mem.find(u8, dst_ty, "anyopaque") == null;
            try self.print("@as(*{s}{s}, @ptrCast({s}", .{
                if (is_const_dst) "const " else "",
                dst_ty,
                if (needs_align) "@alignCast(" else "",
            });
            try emitArgForRef(self, inner[0]);
            try self.write(if (needs_align) "))).*" else ")).*");
        } else {
            try emitImplicitCast(self, node);
        }
    } else if (std.mem.eql(u8, kind, "CXXConstCastExpr")) {
        if (inner.len > 0) {
            // VTable interface values (`?function` / `function`) are passed
            // by value, not raw pointers — skip `@constCast`.
            const vcat = ClangAst.getStr(node, "valueCategory") orelse "";
            if (AstUtils.isVTableInterfaceRefOrPtr(self, ClangAst.getQualType(node))) {
                try emitExpr(self, inner[0]);
            } else if (std.mem.eql(u8, vcat, "lvalue") or std.mem.eql(u8, vcat, "xvalue")) {
                // `const_cast<T&>(const_lval)` / `const_cast<T&&>(const_lval)` casts away
                // constness on an lvalue/xvalue reference -> `@constCast(&expr).*` (or `@constCast(ref).*`).
                try self.write("@constCast(");
                try emitArgForRef(self, inner[0]);
                try self.write(").*");
            } else {
                try self.write("@constCast(");
                try emitExpr(self, inner[0]);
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
            try emitExpr(self, inner[0]);
        } else if (std.mem.eql(u8, kind, "CXXDefaultInitExpr")) {
            const qt = ClangAst.getDesugaredQualType(node);
            if (Types.isPointerType(qt) or Types.isStlOptionalType(qt)) {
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
                    try emitExpr(self, oin[0]);
                    return;
                }
            }
        }
        if (inner.len > 0) try emitExpr(self, inner[0]);
    } else if (std.mem.eql(u8, kind, "ParenExpr")) {
        if (inner.len > 0) {
            const ik = ClangAst.getKind(inner[0]);
            const is_inner_assign = std.mem.eql(u8, ik, "CompoundAssignOperator") or
                (std.mem.eql(u8, ik, "BinaryOperator") and AstUtils.isAssignmentOp(ClangAst.getStr(inner[0], "opcode") orelse "")) or
                (std.mem.eql(u8, ik, "CXXOperatorCallExpr") and AstUtils.innerAssignOp(inner[0]));
            if (is_inner_assign) {
                try emitExpr(self, inner[0]);
            } else {
                try self.write("(");
                try emitExpr(self, inner[0]);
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
        if (AstUtils.isWideStringLiteral(node)) {
            const cps = try AstUtils.decodeWideStringLiteral(self.arena, raw_s);
            const formatted = try AstUtils.formatWideCodepoints(self.arena, cps, null);
            try self.write(formatted);
        } else {
            const enc = try AstUtils.reencodeCStringLiteralForZig(self.arena, raw_s);
            try self.write(enc.zig_quoted);
        }
    } else if (std.mem.eql(u8, kind, "CharacterLiteral")) {
        const val_num = ClangAst.getInt(node, "value") orelse 0;
        try self.print("{d}", .{val_num});
    } else if (std.mem.eql(u8, kind, "CXXDefaultArgExpr")) {
        if (inner.len > 0) {
            try emitExpr(self, inner[0]);
        } else {
            try self.write("undefined");
        }
    } else if (std.mem.eql(u8, kind, "ImplicitValueInitExpr") or
        std.mem.eql(u8, kind, "CXXScalarValueInitExpr"))
    {
        const qt = ClangAst.getQualType(node);
        const dqt = ClangAst.getDesugaredQualType(node);
        if (Types.isPointerType(qt) or Types.isPointerType(dqt) or
            Types.findTopLevelFnPtrMarker(qt) != null or Types.findTopLevelFnPtrMarker(dqt) != null or
            Types.isStlOptionalType(qt) or Types.isStlOptionalType(dqt))
        {
            try self.write("null");
        } else if (std.mem.eql(u8, qt, "bool") or std.mem.eql(u8, dqt, "bool")) {
            try self.write("false");
        } else {
            try self.write("0");
        }
    } else if (std.mem.eql(u8, kind, "CXXThisExpr")) {
        // Inside a C++ constructor (`pub fn init(...) Self`), `self` is a value
        // `Self` (not `*Self`), whereas C++ `this` is always a pointer `Self*`.
        if (self.in_ctor_body and self.captured_this_field == null) {
            try self.write("&self");
        } else {
            try emitThisExpr(self);
        }
    } else if (std.mem.eql(u8, kind, "DeclRefExpr")) {
        try emitDeclRef(self, node, true);
    } else if (std.mem.eql(u8, kind, "MemberExpr")) {
        try emitMemberExpr(self, node);
    } else if (std.mem.eql(u8, kind, "CXXConstructExpr") or
        std.mem.eql(u8, kind, "CXXTemporaryObjectExpr"))
    {
        try Calls.emitConstructExpr(self, node);
    } else if (std.mem.eql(u8, kind, "CXXMemberCallExpr")) {
        try Calls.emitMemberCallExpr(self, node);
    } else if (std.mem.eql(u8, kind, "CXXOperatorCallExpr")) {
        try Calls.emitOperatorCallExpr(self, node);
    } else if (std.mem.eql(u8, kind, "CallExpr")) {
        try Calls.emitCallExpr(self, node);
    } else if (std.mem.eql(u8, kind, "LambdaExpr")) {
        try emitLambdaExpr(self, node);
    } else if (std.mem.eql(u8, kind, "ArraySubscriptExpr")) {
        if (inner.len >= 2) {
            // C++ negative constant pointer subscript `ptr[-k]` (e.g. `m.size.p[-1] = _dims;`):
            // Zig rejects `ptr[@as(usize, @intCast(-1))]` at comptime — emit `(ptr - k)[0]`!
            const idx_u = AstUtils.unwrapCastsAndParens(inner[1]);
            const neg_lit_opt: ?[]const u8 = blk_neg: {
                if (std.mem.eql(u8, ClangAst.getKind(idx_u), "UnaryOperator") and
                    std.mem.eql(u8, ClangAst.getStr(idx_u, "opcode") orelse "", "-"))
                {
                    const ui = ClangAst.getInner(idx_u);
                    if (ui.len == 1 and std.mem.eql(u8, ClangAst.getKind(AstUtils.unwrapCastsAndParens(ui[0])), "IntegerLiteral")) {
                        break :blk_neg ClangAst.getStr(AstUtils.unwrapCastsAndParens(ui[0]), "value");
                    }
                }
                break :blk_neg null;
            };
            if (neg_lit_opt) |neg_mag| {
                try self.write("(");
                if (AstUtils.isExprIndexedPtr(self, inner[0]) or AstUtils.isPtrArithExpr(inner[0])) {
                    try emitExpr(self, inner[0]);
                    if (AstUtils.exprProducesOptionalPtr(self, inner[0])) try self.write(".?");
                } else {
                    try emitSliceTarget(self, inner[0]);
                }
                try self.print(" - {s})[0]", .{neg_mag});
                return;
            }
            // Unwrap ArrayToPointerDecay on fixed arrays so `arr[i]` doesn't become `(&arr)[i]`.
            const sub_base = AstUtils.unwrapArrayToPointerDecay(inner[0]);
            const sub_k = ClangAst.getKind(sub_base);
            const sub_qt = ClangAst.getQualType(sub_base);
            const sub_dqt = ClangAst.getDesugaredQualType(sub_base);
            const is_fixed_arr = Types.isFixedArrayType(sub_qt) or Types.isFixedArrayType(sub_dqt) or AstUtils.isStringLiteralExpr(inner[0]);
            const is_sentinel_str = Types.isConstCharPtrType(sub_dqt) or Types.isConstCharPtrType(sub_qt) or
                Types.isConstWCharPtrType(sub_dqt) or Types.isConstWCharPtrType(sub_qt);
            const is_already_indexable = is_fixed_arr or is_sentinel_str or
                AstUtils.isNewArrayExpr(self, inner[0]) or
                AstUtils.isExprIndexedPtr(self, inner[0]) or
                AstUtils.isStlLiftedExpr(self, inner[0]) or
                AstUtils.isPtrArithExpr(inner[0]);
            const is_single_ptr = !is_already_indexable and
                (Types.isPointerType(ClangAst.getQualType(inner[0])) or Types.isPointerType(ClangAst.getDesugaredQualType(inner[0])));
            if (is_single_ptr) {
                // Single-item Zig pointers (`*T`, `?*T`, e.g. elements of `float**`
                // or returns of `operator[]` returning `T*`) do not support `[i]`.
                // Coerce cleanly to `[*]T` / `[*]const T` via `emitSliceTarget`.
                try emitSliceTarget(self, inner[0]);
            } else {
                const needs_parens = AstUtils.isWideStringLiteral(sub_base) or
                    std.mem.eql(u8, sub_k, "BinaryOperator") or
                    std.mem.eql(u8, sub_k, "ConditionalOperator");
                if (needs_parens) try self.write("(");
                try emitExpr(self, sub_base);
                if (needs_parens) try self.write(")");
                if (AstUtils.exprProducesOptionalPtr(self, inner[0])) {
                    try self.write(".?");
                }
            }
            try self.write("[");
            try emitIndexExpr(self, inner[1]);
            try self.write("]");
        }
    } else if (std.mem.eql(u8, kind, "BinaryOperator") or
        std.mem.eql(u8, kind, "CompoundAssignOperator"))
    {
        try emitBinaryOp(self, node);
    } else if (std.mem.eql(u8, kind, "UnaryOperator")) {
        try emitUnaryOp(self, node);
    } else if (std.mem.eql(u8, kind, "ConditionalOperator")) {
        if (inner.len >= 3) {
            // Zig rejects `if (runtime_cond) 27 else 0` when peer type
            // resolution yields comptime-only `comptime_int`/`comptime_float`.
            // Also coerce single-item `?*T`/`?*const T` vs many-pointer `[*]T`
            // (e.g. `r >= 0 ? grid[r] : vec.data()`) so peer resolution succeeds.
            const cond_qt = ClangAst.getQualType(node);
            const cond_dqt = ClangAst.getDesugaredQualType(node);
            const raw_ty = try Types.translateType(self, cond_qt, false);
            const res_ty = if (Types.isNumericZigType(raw_ty)) raw_ty else try Types.translateType(self, cond_dqt, false);
            const pin_numeric = (Types.zigIntInfo(res_ty) != null and
                AstUtils.isComptimeIntExpr(inner[1]) and AstUtils.isComptimeIntExpr(inner[2])) or
                (Types.isFloatZigType(res_ty) and
                    AstUtils.isComptimeFloatExpr(inner[1]) and AstUtils.isComptimeFloatExpr(inner[2]));
            const res_is_single_ptr = std.mem.startsWith(u8, res_ty, "?*") and !std.mem.startsWith(u8, res_ty, "?[*");
            const b1_is_many = res_is_single_ptr and !AstUtils.isFixedArrayDecayExpr(inner[1]) and (AstUtils.isExprIndexedPtr(self, inner[1]) or AstUtils.isStlDataCall(self, inner[1]));
            const b2_is_many = res_is_single_ptr and !AstUtils.isFixedArrayDecayExpr(inner[2]) and (AstUtils.isExprIndexedPtr(self, inner[2]) or AstUtils.isStlDataCall(self, inner[2]));
            try self.write("if (");
            try Stmts.emitBoolExpr(self, inner[0]);
            try self.write(") ");
            const cond_allow_ac = std.mem.find(u8, res_ty, "anyopaque") == null;
            if (pin_numeric) {
                try self.print("@as({s}, ", .{res_ty});
                try emitExpr(self, inner[1]);
                try self.write(")");
            } else if (b1_is_many) {
                try self.print("@as({s}, {s}", .{ res_ty, if (cond_allow_ac) "@ptrCast(@alignCast(" else "@ptrCast(" });
                try emitExpr(self, inner[1]);
                try self.write(if (cond_allow_ac) ")))" else "))");
            } else {
                try emitExpr(self, inner[1]);
            }
            try self.write(" else ");
            if (b2_is_many) {
                try self.print("@as({s}, {s}", .{ res_ty, if (cond_allow_ac) "@ptrCast(@alignCast(" else "@ptrCast(" });
                try emitExpr(self, inner[2]);
                try self.write(if (cond_allow_ac) ")))" else "))");
            } else {
                try emitExpr(self, inner[2]);
            }
        }
    } else if (std.mem.eql(u8, kind, "UnaryExprOrTypeTraitExpr")) {
        const op_name = ClangAst.getStr(node, "name") orelse "sizeof";
        const arg_ty = AstUtils.getArgTypeQualType(node);
        if (std.mem.eql(u8, op_name, "sizeof") and arg_ty.len > 0) {
            const zig_ty = try Types.translateType(self, arg_ty, false);
            try self.print("@sizeOf({s})", .{zig_ty});
        } else if (std.mem.eql(u8, op_name, "sizeof") and inner.len > 0) {
            try self.write("@sizeOf(@TypeOf(");
            try emitExpr(self, inner[0]);
            try self.write("))");
        } else {
            try self.write("@sizeOf(usize)");
        }
    } else if (std.mem.eql(u8, kind, "VAArgExpr")) {
        // Lift C/C++ `va_arg(ap, T)` -> `@cVaArg(&ap, ZigT)`.
        if (inner.len >= 1) {
            const target_ty = try Types.translateType(self, ClangAst.getDesugaredQualType(node), false);
            try self.write("@cVaArg(&");
            try emitExpr(self, AstUtils.unwrapArrayToPointerDecay(inner[0]));
            try self.print(", {s})", .{target_ty});
        } else {
            try self.write("undefined");
        }
    } else if (std.mem.eql(u8, kind, "CXXStdInitializerListExpr")) {
        // Lift `std::initializer_list<T>{a, b, c}` -> `&.{ a, b, c }` (coercing cleanly to `[]const T`).
        if (inner.len >= 1) {
            const u_il = AstUtils.unwrapCastsAndParens(inner[0]);
            if (std.mem.eql(u8, ClangAst.getKind(u_il), "InitListExpr")) {
                const elems = ClangAst.getInner(u_il);
                try self.write("&.{ ");
                for (elems, 0..) |e, idx| {
                    if (idx > 0) try self.write(", ");
                    try emitExpr(self, e);
                }
                try self.write(" }");
            } else {
                try self.write("&");
                try emitExpr(self, inner[0]);
            }
        } else {
            try self.write("&.{}");
        }
    } else if (std.mem.eql(u8, kind, "CXXNewExpr")) {
        try emitNewExpr(self, node);
    } else if (std.mem.eql(u8, kind, "InitListExpr")) {
        try emitInitListExpr(self, node);
    } else if (std.mem.eql(u8, kind, "UnresolvedLookupExpr") or
        std.mem.eql(u8, kind, "DependentScopeDeclRefExpr"))
    {
        if (ClangAst.getStr(node, "name")) |uname| {
            try self.write(try Types.escapeZigIdent(self.arena, uname));
        } else {
            try self.write("undefined");
        }
    } else if (std.mem.eql(u8, kind, "CXXDependentScopeMemberExpr")) {
        // Clang JSON stores the dependent member name in `"member"` (not `"name"`).
        // When the base is `CXXThisExpr` inside a constructor body (`this->val[0] = v0`),
        // emit `self.val` rather than `&self.val` (which parses as `&(self.val)` — invalid LHS!).
        // If the receiver is a user class template inheriting from a concrete base
        // (`template<T> class Derived : public Base<T, 4>`) and does NOT declare `mname`
        // directly, route through `.base.{mname}` and demand `mname` on the external base!
        const mname = ClangAst.getStr(node, "member") orelse ClangAst.getStr(node, "name") orelse "undefined";
        if (inner.len > 0) {
            const base_u = AstUtils.unwrapCastsAndParens(inner[0]);
            const recv_qt = Types.stripTypeQualifiers(Types.stripPtrRefQuals(ClangAst.getQualType(inner[0])));
            var route_base_field: ?[]const u8 = null;
            var emit_mname: []const u8 = mname;
            // Chained dependent call on an inherited external base field
            // (`this->inherited_field.run(1)`): resolve `inherited_field`'s declared type
            // from the external base header and demand `.method` `run` on it!
            if (self.active_call_ctx != null and Types.isDependentOrAutoType(recv_qt) and
                std.mem.eql(u8, ClangAst.getKind(base_u), "CXXDependentScopeMemberExpr"))
            {
                const ch_mname = ClangAst.getStr(base_u, "member") orelse ClangAst.getStr(base_u, "name") orelse "";
                const ch_in = ClangAst.getInner(base_u);
                if (ch_mname.len > 0 and ch_in.len > 0) {
                    const ch_rqt = Types.stripTypeQualifiers(Types.stripPtrRefQuals(ClangAst.getQualType(ch_in[0])));
                    const ch_head = if (Types.findMatchingOpenAngle(ch_rqt)) |lt|
                        std.mem.trim(u8, ch_rqt[0..lt], " \t")
                    else
                        ch_rqt;
                    const ch_bare = Types.bareNameAfterColons(ch_head);
                    const ch_bases = self.concrete_bases_by_name.get(ch_head) orelse
                        self.concrete_bases_by_name.get(ch_bare);
                    if (ch_bases) |cbs| {
                        if (cbs.len > 0) {
                            if (try ExternalDecls.resolveExternalRecordKey(self, cbs[0].base_clean_name, "")) |brk| {
                                if (ExternalDecls.findExternalFieldQualType(self, brk, ch_mname, 0)) |ef| {
                                    if (try ExternalDecls.resolveExternalRecordKey(self, ef.qual_type, ef.desugared_qual_type)) |frk| {
                                        const cctx = self.active_call_ctx.?;
                                        emit_mname = try ExternalDecls.recordDemandedExtMember(self, frk, .{
                                            .name = mname,
                                            .kind = .method,
                                            .qual_type = cctx.ret_qt,
                                            .desugared_qual_type = cctx.ret_dqt,
                                            .param_count = cctx.arg_count,
                                            .returns_ref = cctx.returns_ref,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (recv_qt.len > 0) {
                const recv_head = if (Types.findMatchingOpenAngle(recv_qt)) |lt|
                    std.mem.trim(u8, recv_qt[0..lt], " \t")
                else
                    recv_qt;
                const recv_bare = Types.bareNameAfterColons(recv_head);
                const own_fields = self.record_field_names.get(recv_head) orelse
                    self.record_field_names.get(recv_bare);
                var is_own = false;
                if (own_fields) |ofs| {
                    for (ofs) |of| {
                        if (std.mem.eql(u8, of, mname)) {
                            is_own = true;
                            break;
                        }
                    }
                }
                // Never treat a known method or member function template of the derived
                // class template (e.g. `b.conj()`, `this->convert<int>(x)`) as an inherited
                // member of the base class!
                if (!is_own) {
                    if (self.record_nodes_by_name.get(recv_head) orelse self.record_nodes_by_name.get(recv_bare)) |rnode| {
                        for (ClangAst.getInner(rnode)) |rc| {
                            const rck = ClangAst.getKind(rc);
                            if (std.mem.eql(u8, rck, "CXXMethodDecl") or std.mem.eql(u8, rck, "FunctionTemplateDecl")) {
                                if (std.mem.eql(u8, ClangAst.getStr(rc, "name") orelse "", mname)) {
                                    is_own = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                if (!is_own) {
                    const cbases = self.concrete_bases_by_name.get(recv_head) orelse
                        self.concrete_bases_by_name.get(recv_bare);
                    if (cbases) |cbs| {
                        if (cbs.len > 0) {
                            route_base_field = cbs[0].field_name;
                            if (try ExternalDecls.resolveExternalRecordKey(self, cbs[0].base_clean_name, "")) |brk| {
                                if (self.active_call_ctx) |cctx| {
                                    emit_mname = try ExternalDecls.recordDemandedExtMember(self, brk, .{
                                        .name = mname,
                                        .kind = .method,
                                        .qual_type = cctx.ret_qt,
                                        .desugared_qual_type = cctx.ret_dqt,
                                        .param_count = cctx.arg_count,
                                        .returns_ref = cctx.returns_ref,
                                    });
                                } else {
                                    _ = try ExternalDecls.recordDemandedExtMember(self, brk, .{
                                        .name = mname,
                                        .kind = .field,
                                        .qual_type = ClangAst.getQualType(node),
                                        .desugared_qual_type = ClangAst.getDesugaredQualType(node),
                                    });
                                }
                            }
                        }
                    }
                }
            }
            if (std.mem.eql(u8, ClangAst.getKind(base_u), "CXXThisExpr")) {
                try emitThisExpr(self);
            } else {
                // Clear `active_call_ctx` while emitting the receiver sub-expression so
                // chained calls like `this->inherited_field.run(1)` do not leak the outer
                // call context into `inherited_field` and misclassify it as `.method`.
                const saved_call_ctx = self.active_call_ctx;
                self.active_call_ctx = null;
                defer self.active_call_ctx = saved_call_ctx;
                try emitExpr(self, inner[0]);
            }
            if (route_base_field) |bf| {
                try self.print(".{s}", .{try Types.escapeZigIdent(self.arena, bf)});
            }
            try self.print(".{s}", .{try Types.escapeZigIdent(self.arena, emit_mname)});
        } else {
            try self.write(try Types.escapeZigIdent(self.arena, mname));
        }
    } else if (std.mem.eql(u8, kind, "CXXUnresolvedConstructExpr")) {
        const u_qt = ClangAst.getQualType(node);
        const u_dqt = ClangAst.getDesugaredQualType(node);
        const eff_u_qt = if (Types.shouldPreferDesugaredType(u_qt, u_dqt)) u_dqt else u_qt;
        const ty = try Types.translateType(self, eff_u_qt, false);
        // 0-arg value-initialization of scalars or template parameters (`double()`, `int()`, `bool()`, `T()`).
        if (inner.len == 0) {
            if (Types.isFloatZigType(ty)) {
                try self.print("@as({s}, 0.0)", .{ty});
                return;
            }
            if (Types.zigIntInfo(ty) != null) {
                try self.print("@as({s}, 0)", .{ty});
                return;
            }
            if (std.mem.eql(u8, ty, "bool")) {
                try self.write("false");
                return;
            }
            if (self.active_template_params.contains(ty) or self.known_template_param_names.contains(ty)) {
                self.uses_default_init = true;
                try self.print("zestDefaultInit({s})", .{ty});
                return;
            }
        }
        // Functional scalar cast inside a template body (`double(x)`, `int(v)`, `bool(x)`):
        // emit a comptime-dispatched Zig numeric/bool conversion instead of invalid `f64.init(x)`.
        if (inner.len == 1 and Types.isFloatZigType(ty)) {
            try emitComptimeFloatConvert(self, ty, inner[0]);
        } else if (inner.len == 1 and std.mem.eql(u8, ty, "bool")) {
            const seq = self.next_blk_id;
            const lbl = try self.allocBlkLabel();
            try self.print("({s}: {{ const _cv_{d} = ", .{ lbl, seq });
            try emitExpr(self, inner[0]);
            try self.print(
                "; break :{0s} switch (@typeInfo(@TypeOf(_cv_{1d}))) {{ .bool => _cv_{1d}, .optional => _cv_{1d} != null, .float, .comptime_float => _cv_{1d} != 0.0, else => _cv_{1d} != 0 }}; }})",
                .{ lbl, seq },
            );
        } else if (inner.len == 1 and Types.zigIntInfo(ty) != null) {
            const seq = self.next_blk_id;
            const lbl = try self.allocBlkLabel();
            try self.print("({s}: {{ const _cv_{d} = ", .{ lbl, seq });
            try emitExpr(self, inner[0]);
            try self.print(
                "; break :{0s} switch (@typeInfo(@TypeOf(_cv_{1d}))) {{ .bool => @as({2s}, @intFromBool(_cv_{1d})), .float, .comptime_float => @as({2s}, @intFromFloat(_cv_{1d})), else => @as({2s}, @intCast(_cv_{1d})) }}; }})",
                .{ lbl, seq, ty },
            );
        } else {
            // Resolve overloaded constructors on user class templates (`Pair2_<T>(x, -y)` ->
            // `Pair2_(T).init_2(x, -y)`) and synthesize external template ctors (`Vec<T, 2>(x, y)`).
            var ctor_fn_name: []const u8 = "init";
            var ctor_decl_id: ?[]const u8 = null;
            if (try Calls.resolveCtorByArity(self, u_qt, u_dqt, ty, inner.len)) |ck| {
                ctor_fn_name = self.record_ctor_by_arity.get(ck) orelse "init";
                ctor_decl_id = self.record_ctor_id_by_arity.get(ck);
            } else if (try ExternalDecls.resolveExternalRecordKey(self, u_qt, u_dqt)) |rec_key| {
                if (inner.len == 0) {
                    self.uses_default_init = true;
                    try self.print("zestDefaultInit({s})", .{ty});
                    return;
                }
                ctor_fn_name = try ExternalDecls.recordDemandedExtMember(self, rec_key, .{
                    .name = "init",
                    .kind = .ctor,
                    .param_count = inner.len,
                });
            }
            const ref_flags = if (ctor_decl_id) |cid| self.param_is_ref.get(cid) else null;
            try self.print("{s}.{s}(", .{ ty, ctor_fn_name });
            for (inner, 0..) |arg, idx| {
                if (idx > 0) try self.write(", ");
                if (ref_flags != null and idx < ref_flags.?.len and ref_flags.?[idx]) {
                    try emitArgForRef(self, arg);
                } else {
                    try emitExpr(self, arg);
                }
            }
            try self.write(")");
        }
    } else {
        try self.write("undefined");
    }
}

/// Lowers C++ `new T[n]` and `new T(...)` into `c_allocator.alloc(T, n)` /
/// `c_allocator.create(T)` expressions. When `as_raw_ptr` is true (e.g. for
/// disqualified `new[]` vars kept as raw pointers), appends `.ptr` to `alloc`.
fn emitNewExpr(self: *CppTranslator, node: std.json.Value) anyerror!void {
    try emitNewExprEx(self, node, false);
}

pub fn emitNewExprEx(self: *CppTranslator, node: std.json.Value, as_raw_ptr: bool) anyerror!void {
    self.uses_std = true;
    const qt = ClangAst.getQualType(node);
    const dqt = ClangAst.getDesugaredQualType(node);
    // Ensure allocated external pointee types (`new SEAM(...)` -> `c_allocator.create(SEAM)`)
    // upgrade from `opaque {}` to a sized `extern struct {}` so Zig can allocate them!
    _ = try ExternalDecls.resolveExternalRecordKey(self, qt, dqt);
    const elem_ty = try Types.translatePointeeType(self, qt);
    const is_array = ClangAst.getBool(node, "isArray");
    const inner = ClangAst.getInner(node);

    if (is_array) {
        if (as_raw_ptr) try self.write("(");
        try self.print("{s}.heap.c_allocator.alloc({s}, ", .{ self.std_alias, elem_ty });
        if (inner.len > 0) {
            try emitIndexExpr(self, inner[0]);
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
            try emitExpr(self, inner[0]);
            try self.print("; break :{s} _p; }}", .{lbl});
        } else {
            try self.print("{s}.heap.c_allocator.create({s}) catch @panic(\"OOM\")", .{ self.std_alias, elem_ty });
        }
    }
}

pub fn emitThisExpr(self: *CppTranslator) !void {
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
    if (Types.isSpanType(raw_qt) or Types.isSpanType(raw_dqt)) {
        if (inner.len == 0) {
            try self.write("&.{}");
            return;
        }
        if (inner.len == 2) {
            try emitSliceTarget(self, inner[0]);
            try self.write("[0..");
            try emitIndexExpr(self, inner[1]);
            try self.write("]");
            return;
        }
    }

    // `std::array<T, N> a = {{ ... }};`: Clang wraps the inner C array's
    // InitListExpr inside the outer struct's InitListExpr — unwrap it so Zig
    // receives a flat `.{ ... }` matching `[N]T`!
    if ((Types.isStdArrayType(raw_qt) or Types.isStdArrayType(raw_dqt)) and inner.len == 1 and
        std.mem.eql(u8, ClangAst.getKind(inner[0]), "InitListExpr"))
    {
        try emitInitListExpr(self, inner[0]);
        return;
    }

    // Empty braced zero-init for fixed C arrays or `std::array` (`uint8_t buf[32] = {};`)
    // -> `@splat(0)` (or `std.mem.zeroes(T)` for non-scalar elements) because
    // Zig forbids `.{}` for a non-zero-length `[N]T` array!
    if (inner.len == 0 and (Types.isFixedArrayType(raw_qt) or Types.isFixedArrayType(raw_dqt) or Types.isStdArrayType(raw_qt) or Types.isStdArrayType(raw_dqt))) {
        const zig_ty = try Types.translateType(self, raw_dqt, false);
        if (std.mem.findScalar(u8, zig_ty, ']')) |rbrack| {
            const elem_ty = zig_ty[rbrack + 1 ..];
            if (Types.isScalarZeroableZigType(elem_ty)) {
                const zero_lit = if (std.mem.eql(u8, elem_ty, "bool")) "false" else "0";
                try self.print("@splat({s})", .{zero_lit});
                return;
            }
        }
        self.uses_std = true;
        try self.print("{s}.mem.zeroes({s})", .{ self.std_alias, zig_ty });
        return;
    }

    // Unwrap empty or recursively all-ImplicitValueInitExpr struct zero-init
    // (`struct stat s = {};`, `JpegCommon jc = {};`) -> `zestDefaultInit(ZigTy)`
    // so Zig never hits `type 'T' does not support array initialization syntax`.
    const is_arr_init = Types.isFixedArrayType(raw_qt) or Types.isFixedArrayType(raw_dqt) or Types.isStdArrayType(raw_qt) or Types.isStdArrayType(raw_dqt);
    if (!is_arr_init) {
        if (AstUtils.isAllImplicitZeroInit(node) and raw_qt.len > 0) {
            const eff_zqt = if (Types.shouldPreferDesugaredType(raw_qt, raw_dqt)) raw_dqt else raw_qt;
            const zig_ty = try Types.translateType(self, eff_zqt, false);
            if (!std.mem.startsWith(u8, zig_ty, "[")) {
                self.uses_default_init = true;
                try self.print("zestDefaultInit({s})", .{zig_ty});
                return;
            }
        }
    }

    const qt = Types.stripTypeQualifiers(raw_qt);
    const dqt_clean = Types.stripTypeQualifiers(raw_dqt);
    const fields_opt = self.record_field_names.get(qt) orelse
        self.record_field_names.get(Types.bareNameAfterColons(qt)) orelse
        self.record_field_names.get(dqt_clean) orelse
        (if (self.template_type_names.get(dqt_clean)) |mangled| self.record_field_names.get(mangled) else null);
    if (fields_opt) |fields| {
        if (inner.len <= fields.len) {
            try self.write(".{ ");
            for (inner, 0..) |c, idx| {
                if (idx > 0) try self.write(", ");
                try self.print(".{s} = ", .{try Types.escapeZigIdent(self.arena, fields[idx])});
                try emitExpr(self, c);
            }
            try self.write(" }");
            return;
        }
    } else if (!is_arr_init) {
        const ext_rec_sym: ?ClangAst.ExternalSymbol = blk_es: {
            const cands = [_][]const u8{
                qt,
                Types.bareNameAfterColons(qt),
                dqt_clean,
                Types.bareNameAfterColons(dqt_clean),
            };
            for (cands) |cand| {
                if (cand.len == 0) continue;
                if (self.ext_sym_by_qual.get(cand)) |s| {
                    if (s.fields.len > 0) break :blk_es s;
                }
                if (self.ext_sym_by_name.get(cand)) |s| {
                    if (s.fields.len > 0) break :blk_es s;
                }
            }
            break :blk_es null;
        };
        if (ext_rec_sym) |es| {
            if (es.fields.len > 0 and inner.len <= es.fields.len) {
                const rec_key_opt = try ExternalDecls.resolveExternalRecordKey(self, raw_qt, raw_dqt);
                try self.write(".{ ");
                for (inner, 0..) |c, idx| {
                    if (idx > 0) try self.write(", ");
                    if (rec_key_opt) |rk| {
                        _ = try ExternalDecls.recordDemandedExtMember(self, rk, .{
                            .name = es.fields[idx].name,
                            .kind = .field,
                            .qual_type = es.fields[idx].qual_type,
                            .desugared_qual_type = es.fields[idx].desugared_qual_type,
                        });
                    }
                    try self.print(".{s} = ", .{try Types.escapeZigIdent(self.arena, es.fields[idx].name)});
                    try emitExpr(self, c);
                }
                try self.write(" }");
                return;
            }
        } else if (inner.len > 0) {
            // Positional aggregate `InitListExpr` on a nested or opaque external
            // struct whose field names were not indexed (`LocationStaticStorage`, etc.):
            // Zig rejects `.{ a, b, c }` array init syntax on non-tuple structs, so
            // synthesize and call `ExtType.init(a, b, c)`!
            if (try ExternalDecls.resolveExternalRecordKey(self, raw_qt, raw_dqt)) |rk| {
                const eff_iqt = if (Types.shouldPreferDesugaredType(raw_qt, raw_dqt)) raw_dqt else raw_qt;
                const ext_zig_ty = try Types.translateType(self, eff_iqt, false);
                const ctor_nm = try ExternalDecls.recordDemandedExtMember(self, rk, .{
                    .name = "init",
                    .kind = .ctor,
                    .param_count = inner.len,
                });
                try self.print("{s}.{s}(", .{ ext_zig_ty, try Types.escapeZigIdent(self.arena, ctor_nm) });
                for (inner, 0..) |c, idx| {
                    if (idx > 0) try self.write(", ");
                    try emitExpr(self, c);
                }
                try self.write(")");
                return;
            }
        }
    }
    try self.write(".{ ");
    for (inner, 0..) |c, idx| {
        if (idx > 0) try self.write(", ");
        const c_qt = ClangAst.getQualType(c);
        const c_dqt = ClangAst.getDesugaredQualType(c);
        const c_eff = if (c_dqt.len > 0) c_dqt else c_qt;
        if (is_arr_init and Types.isFixedArrayType(c_eff) and try Stmts.tryEmitFixedArrayStringInit(self, c_eff, c)) {
            continue;
        }
        if (is_arr_init and Types.isPointerType(c_eff) and !Types.isConstCharPtrType(c_eff) and !Types.isConstWCharPtrType(c_eff) and AstUtils.isFixedArrayDecayExpr(c)) {
            try self.write("@ptrCast(");
            try emitExpr(self, c);
            try self.write(")");
            continue;
        }
        try emitExpr(self, c);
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
    const prev_in_ctor = self.in_constructor;
    self.in_constructor = false;
    defer self.in_constructor = prev_in_ctor;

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
    try collectBodyDeclaredVarIds(self, body_stmt, &body_declared_ids);
    for (ClangAst.getInner(op_fn)) |p| {
        if (std.mem.eql(u8, ClangAst.getKind(p), "ParmVarDecl")) {
            try body_declared_ids.put(self.arena, ClangAst.getId(p), {});
        }
    }
    const SyntheticRef = struct { id: []const u8, name: []const u8, qt: []const u8 };
    var init_cap_refs: std.ArrayList(SyntheticRef) = .empty;
    var init_cap_seen: std.StringHashMapUnmanaged(void) = .empty;
    try collectInitCaptureRefs(self, body_stmt, &body_declared_ids, &init_cap_seen, &init_cap_refs);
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
        const is_ref = Types.isReferenceType(fqt);
        const u = AstUtils.unwrapCastsAndParens(init_e);

        if (std.mem.eql(u8, ClangAst.getKind(u), "CXXThisExpr")) {
            has_this_capture = true;
            const pointee = try Types.translatePointeeType(self, fqt);
            const this_ty = if (Types.isConstPointee(fqt))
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

        var zig_ty = try Types.translateType(self, fqt, false);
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
                    const elem_ty = try Types.translatePointeeType(self, fqt);
                    zig_ty = try self.arena.print("[]{s}", .{elem_ty});
                    is_new_arr = true;
                } else if (!is_ref and self.new_single_var_ids.contains(outer_id)) {
                    const elem_ty = try Types.translatePointeeType(self, fqt);
                    zig_ty = try self.arena.print("*{s}", .{elem_ty});
                } else if (!is_ref and self.indexed_ptr_ids.contains(outer_id)) {
                    zig_ty = try Types.translateVarType(self, fqt, outer_id);
                }
            }
        } else {
            // Init-capture (`[c = x + 1]`): bind to the matching synthetic VarDecl
            // referenced inside the lambda body.
            var matched_idx: ?usize = null;
            for (init_cap_refs.items, 0..) |sr, sidx| {
                if (!init_cap_used[sidx] and std.mem.eql(u8, Types.stripTypeQualifiers(sr.qt), Types.stripTypeQualifiers(fqt))) {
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
    const ret_ty = try Types.translateType(self, Types.extractReturnType(op_qt), false);

    try self.write("(struct {\n");
    for (specs.items) |sp| {
        try self.print("    {s}: {s},\n", .{ try Types.escapeZigIdent(self.arena, sp.field_name), sp.zig_ty });
    }
    if (is_mut_lambda) {
        try self.write("    pub fn call(__lam: *@This()");
    } else {
        try self.write("    pub fn call(__lam: @This()");
    }
    const params = try Decls.emitParamList(self, op_fn, true, false);
    try self.print(") {s} {{\n", .{ret_ty});
    try Indexing.pushEnclosingFnLocals(self, body_stmt, params, &.{ "call", "__lam" });
    defer _ = self.enclosing_fn_locals.pop();
    try Decls.emitUnusedParamDiscards(self, params, 2);
    if (specs.items.len == 0) {
        try self.write("        _ = __lam;\n");
    }
    try Stmts.emitCompoundContents(self, body_stmt, 2);
    // Pop capture scope BEFORE emitting capture initializer expressions
    // (which evaluate in the enclosing scope, not inside `self`).
    self.lambda_captures.shrinkRetainingCapacity(prev_cap_len);
    self.captured_this_field = prev_this;
    try self.write("    }\n}){");
    for (specs.items, 0..) |sp, idx| {
        if (idx > 0) try self.write(", ");
        try self.print(" .{s} = ", .{try Types.escapeZigIdent(self.arena, sp.field_name)});
        if (sp.is_this) {
            if (self.in_ctor_body and self.captured_this_field == null) try self.write("&");
            try emitThisExpr(self);
        } else if (sp.is_ref) {
            try emitArgForRef(self, sp.init_expr);
        } else {
            try emitExpr(self, sp.init_expr);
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
        try collectBodyDeclaredVarIds(self, c, out_set);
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
        try collectInitCaptureRefs(self, c, body_declared, seen, out_list);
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
        const base_clean = Types.stripTypeQualifiers(dst_qt);
        if (self.vtable_interfaces.get(base_clean)) |iface| {
            const as_name = try Types.makeAsInterfaceMethodName(self.arena, iface.name);
            const unwrapped = AstUtils.unwrapCastsAndParens(child);
            const needs_const_cast = !iface.all_const and Types.isConstPointee(src_qt);

            // `this` inside a derived method (`read_opt(this, k)`) -> `self.asIRead()` (non-null!).
            if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "CXXThisExpr")) {
                if (needs_const_cast) {
                    try self.write("@constCast(");
                    try emitThisExpr(self);
                    try self.print(").{s}()", .{try Types.escapeZigIdent(self.arena, as_name)});
                } else {
                    try emitThisExpr(self);
                    try self.print(".{s}()", .{try Types.escapeZigIdent(self.arena, as_name)});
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
                        try emitExpr(self, u_in[0]);
                        try self.print(").{s}()", .{try Types.escapeZigIdent(self.arena, as_name)});
                    } else {
                        try emitExpr(self, u_in[0]);
                        try self.print(".{s}()", .{try Types.escapeZigIdent(self.arena, as_name)});
                    }
                    return;
                }
            }
            if (Types.isPointerType(src_qt)) {
                if (AstUtils.isNewSingleExpr(self, child) or !AstUtils.exprProducesOptionalPtr(self, child)) {
                    // Non-null `*Derived` from `new Derived(...)` or `make_unique<Derived>(...)`.
                    if (needs_const_cast) {
                        try self.write("@constCast(");
                        try emitExpr(self, child);
                        try self.print(").{s}()", .{try Types.escapeZigIdent(self.arena, as_name)});
                    } else {
                        try emitExpr(self, child);
                        try self.print(".{s}()", .{try Types.escapeZigIdent(self.arena, as_name)});
                    }
                } else if (Types.isPointerType(dst_qt)) {
                    // Nullable `Derived* -> Base*` preserves `null` safely!
                    try self.write("(if (");
                    try emitExpr(self, child);
                    if (needs_const_cast) {
                        try self.print(") |_p| @constCast(_p).{s}() else null)", .{try Types.escapeZigIdent(self.arena, as_name)});
                    } else {
                        try self.print(") |_p| _p.{s}() else null)", .{try Types.escapeZigIdent(self.arena, as_name)});
                    }
                } else {
                    try emitExpr(self, child);
                    try self.print(".?.{s}()", .{try Types.escapeZigIdent(self.arena, as_name)});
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
                    try emitDeclRef(self, unwrapped, false);
                    try self.print(").{s}()", .{try Types.escapeZigIdent(self.arena, as_name)});
                } else {
                    // Safe only for const-view calls on a mixed-const interface.
                    try self.write("@constCast(&");
                    try emitExpr(self, child);
                    try self.print(").{s}()", .{try Types.escapeZigIdent(self.arena, as_name)});
                }
            } else if (is_ref_decl) {
                try emitDeclRef(self, unwrapped, false);
                try self.print(".{s}()", .{try Types.escapeZigIdent(self.arena, as_name)});
            } else {
                try emitExpr(self, child);
                try self.print(".{s}()", .{try Types.escapeZigIdent(self.arena, as_name)});
            }
            return;
        }

        // Concrete Derived -> Base conversion (`Derived* -> Base*`, `Derived -> Base&`,
        // `Base b = d;`, `this->base_field`, `d.base_method()`):
        // prefer desugared types so STL typedef targets (`std::set<const Base*>::value_type`
        // -> `const Base *`) resolve cleanly through the embedded base field chain!
        const d2b_src_qt = if (ClangAst.getDesugaredQualType(child).len > 0) ClangAst.getDesugaredQualType(child) else src_qt;
        const d2b_dst_qt = if (ClangAst.getDesugaredQualType(node).len > 0) ClangAst.getDesugaredQualType(node) else dst_qt;
        if (try findConcreteBaseFieldChain(self, d2b_src_qt, d2b_dst_qt)) |chain| {
            try emitConcreteDerivedToBase(self, child, d2b_src_qt, d2b_dst_qt, chain);
            return;
        }
        // Fallback for external/opaque base hierarchies (e.g. external `SquishedDawg*` ->
        // external opaque `Dawg*`) where no embedded `.base` field exists in Zig.
        if (Types.isPointerType(d2b_src_qt) and Types.isPointerType(d2b_dst_qt)) {
            const dst = try Types.translateType(self, d2b_dst_qt, false);
            const dst_pointee = try Types.translatePointeeType(self, d2b_dst_qt);
            const is_opaque_dst = std.mem.eql(u8, dst_pointee, "anyopaque") or
                ExternalDecls.isOpaqueExternalType(self, Types.stripPtrRefQuals(d2b_dst_qt)) or
                ExternalDecls.isOpaqueExternalType(self, dst_pointee);
            const strip_const = (Types.isConstPointee(d2b_src_qt) or Types.isConstPointee(src_qt)) and !Types.isConstPointee(d2b_dst_qt);
            try self.print("@as({s}, @ptrCast(", .{dst});
            if (!is_opaque_dst) try self.write("@alignCast(");
            if (strip_const) try self.write("@constCast(");
            try emitExpr(self, child);
            if (strip_const) try self.write(")");
            if (!is_opaque_dst) try self.write(")");
            try self.write("))");
            return;
        }
    }

    // `(void)0` / `static_cast<void>(expr)`: emit `{}` (Zig `void`) for pure
    // literals so ternary expressions like `cond ? (void)0 : fail()` unify
    // cleanly to `void` instead of `incompatible types: 'comptime_int' and 'void'`.
    if (std.mem.eql(u8, cast_kind, "ToVoid")) {
        if (AstUtils.isTrivialVoidDiscardExpr(node)) {
            try self.write("{}");
        } else {
            const lbl = try self.allocBlkLabel();
            try self.print("({s}: {{ _ = ", .{lbl});
            try emitExpr(self, child);
            try self.print("; break :{s}; }})", .{lbl});
        }
        return;
    }

    // Function value -> function pointer (`self.cb = default_print;` -> `&default_print`).
    // Direct call sites unwrap FunctionToPointerDecay in `emitCallExpr`.
    if (std.mem.eql(u8, cast_kind, "FunctionToPointerDecay")) {
        try self.write("&");
        try emitExpr(self, child);
        return;
    }

    // `std::optional<T>` and smart-pointer (`UnownedPtr`/`RetainPtr`/`unique_ptr`)
    // contextual bool conversion (`if (opt)`, `if (stream_)`).
    if (std.mem.eql(u8, cast_kind, "UserDefinedConversion") and
        std.mem.eql(u8, dst_qt, "bool") and
        (AstUtils.isStlOptionalExpr(self, child) or AstUtils.isSmartPtrExpr(self, child)))
    {
        try self.write("(");
        try emitExpr(self, child);
        try self.write(" != null)");
        return;
    }

    // Transparently unwrap:
    // 1. `StrictNumeric<T>::operator T()` (lifted directly to `T`)
    // 2. `std::vector<bool>::__bit_reference::operator bool()` (lifted to `bool`, no `.toBool()`)
    // 3. Smart-pointer `operator T*()` / `operator const T*()` (already lifted to `?*T`, no `.to_T_ptr()`)
    if (std.mem.eql(u8, cast_kind, "UserDefinedConversion") and
        std.mem.eql(u8, ClangAst.getKind(child), "CXXMemberCallExpr"))
    {
        const c_in = ClangAst.getInner(child);
        if (c_in.len >= 1 and std.mem.eql(u8, ClangAst.getKind(c_in[0]), "MemberExpr")) {
            const m_in = ClangAst.getInner(c_in[0]);
            if (m_in.len >= 1) {
                if (AstUtils.isStrictNumericNode(m_in[0])) {
                    try emitExpr(self, m_in[0]);
                    return;
                }
                if (std.mem.eql(u8, dst_qt, "bool") and AstUtils.isVectorBoolRefExpr(m_in[0])) {
                    try emitExpr(self, m_in[0]);
                    return;
                }
                if (Types.isPointerType(dst_qt) and AstUtils.isSmartPtrExpr(self, m_in[0])) {
                    try emitExpr(self, m_in[0]);
                    return;
                }
            }
        }
    }

    const dst_dqt = ClangAst.getDesugaredQualType(node);
    const src_dqt = ClangAst.getDesugaredQualType(child);

    if (std.mem.eql(u8, cast_kind, "FloatingToIntegral")) {
        const dst = try Types.translateType(self, dst_dqt, false);
        try self.print("@as({s}, @intFromFloat(", .{dst});
        try emitExpr(self, child);
        try self.write("))");
        return;
    }
    if (std.mem.eql(u8, cast_kind, "IntegralToFloating")) {
        if (AstUtils.isNumericLiteral(child)) {
            try emitExpr(self, child);
            return;
        }
        const dst = try Types.translateType(self, dst_dqt, false);
        try self.print("@as({s}, @floatFromInt(", .{dst});
        try emitExpr(self, child);
        try self.write("))");
        return;
    }
    if (std.mem.eql(u8, cast_kind, "FloatingCast")) {
        if (AstUtils.isNumericLiteral(child)) {
            try emitExpr(self, child);
            return;
        }
        const dst = try Types.translateType(self, dst_dqt, false);
        const src = try Types.translateType(self, src_dqt, false);
        if (!std.mem.eql(u8, dst, src)) {
            try self.print("@as({s}, @floatCast(", .{dst});
            try emitExpr(self, child);
            try self.write("))");
            return;
        }
    }
    if (std.mem.eql(u8, cast_kind, "IntegralCast") or std.mem.eql(u8, cast_kind, "BooleanToIntegral")) {
        // Prefer exact stdint typedef names (`uint64_t` -> `u64`, `size_t` -> `usize`)
        // over desugared platform types (`unsigned long` -> `usize`) when both
        // map to Zig primitive integers.
        const dst_raw = try Types.translateType(self, dst_qt, false);
        const dst = if (Types.zigIntInfo(dst_raw) != null) dst_raw else try Types.translateType(self, dst_dqt, false);
        const src_raw = try Types.translateType(self, src_qt, false);
        const src = if (Types.zigIntInfo(src_raw) != null) src_raw else try Types.translateType(self, src_dqt, false);
        const clean_dst_enum_lit = Types.stripTypeQualifiers(dst_dqt);
        const clean_dst_qt_lit = Types.stripTypeQualifiers(dst_qt);
        const dst_is_enum_lit = (self.enum_underlying_types.get(dst) orelse
            self.enum_underlying_types.get(clean_dst_enum_lit) orelse
            self.enum_underlying_types.get(Types.bareNameAfterColons(clean_dst_enum_lit)) orelse
            self.enum_underlying_types.get(clean_dst_qt_lit) orelse
            self.enum_underlying_types.get(Types.bareNameAfterColons(clean_dst_qt_lit))) != null;
        if (!dst_is_enum_lit and AstUtils.isPlainIntLiteralExpr(child)) {
            // C++ allows unsigned literals exceeding signed destination max
            // (e.g. `18446744073709551615ULL` -> `int64_t` = `-1`). Zig rejects
            // `type 'i64' cannot represent integer value '18446744073709551615'`,
            // so wrap with explicit two's-complement `@bitCast` when out of range.
            if (Types.zigIntInfo(dst)) |dinfo| {
                if (!dinfo.is_unsigned and dinfo.bits <= 64) {
                    const cu = AstUtils.unwrapCastsAndParens(child);
                    if (std.mem.eql(u8, ClangAst.getKind(cu), "IntegerLiteral")) {
                        const val_s = ClangAst.getStr(cu, "value") orelse "0";
                        if (std.fmt.parseInt(u64, val_s, 10)) |v| {
                            const max_signed: u64 = (@as(u64, 1) << @intCast(dinfo.bits - 1)) - 1;
                            if (v > max_signed) {
                                const u_ty = Types.unsignedZigTypeForInfo(dinfo);
                                try self.print("@as({s}, @bitCast(@as({s}, {s})))", .{ dst, u_ty, val_s });
                                return;
                            }
                        } else |_| {}
                    }
                }
                // Explicit casts (`static_cast<int>(5u)`, `(uint64_t)1`) must
                // preserve their concrete Zig integer type `@as(dst, ...)` rather
                // than degrading to untyped `comptime_int`, matching `isComptimeIntExpr`.
                if (!std.mem.eql(u8, ClangAst.getKind(node), "ImplicitCastExpr")) {
                    try self.print("@as({s}, ", .{dst});
                    try emitExpr(self, child);
                    try self.write(")");
                    return;
                }
            }
            try emitExpr(self, child);
            return;
        }
        const is_ext_bool_enum = blk_ebe: {
            const bare_s = Types.bareNameAfterColons(Types.stripTypeQualifiers(src_dqt));
            const bare_q = Types.bareNameAfterColons(Types.stripTypeQualifiers(src_qt));
            if (self.ext_sym_by_name.get(bare_s) orelse self.ext_sym_by_name.get(bare_q)) |es| {
                if (es.kind == .enum_decl and std.mem.eql(u8, es.qual_type, "bool")) break :blk_ebe true;
            }
            break :blk_ebe false;
        };
        const clean_dst_enum = Types.stripTypeQualifiers(dst_dqt);
        const clean_dst_qt_enum = Types.stripTypeQualifiers(dst_qt);
        const dst_enum_underlying = self.enum_underlying_types.get(dst) orelse
            self.enum_underlying_types.get(clean_dst_enum) orelse
            self.enum_underlying_types.get(Types.bareNameAfterColons(clean_dst_enum)) orelse
            self.enum_underlying_types.get(clean_dst_qt_enum) orelse
            self.enum_underlying_types.get(Types.bareNameAfterColons(clean_dst_qt_enum));
        if (std.mem.eql(u8, src, "bool") or std.mem.eql(u8, src_dqt, "bool") or
            is_ext_bool_enum or
            std.mem.eql(u8, cast_kind, "BooleanToIntegral"))
        {
            if (dst_enum_underlying) |dst_eu| {
                // `static_cast<FlagBool>(b)` -> `@as(FlagBool, @enumFromInt(@as(u1, @intFromBool(b))))`
                try self.print("@as({s}, @enumFromInt(@as({s}, @intFromBool(", .{ dst, dst_eu });
                try emitExpr(self, child);
                try self.write("))))");
                return;
            }
            try self.print("@as({s}, @intFromBool(", .{dst});
            try emitExpr(self, child);
            try self.write("))");
            return;
        }
        // Anonymous C/C++ enum constants (both file-scope `(unnamed enum ...)`
        // and namespace/struct-scoped `ns::(unnamed enum ...)`) are emitted as
        // direct integer `pub const NAME: T = ...;` decls, so use their inferred
        // underlying Zig integer type rather than an enum or bogus sanitized ident.
        if (Types.isAnonymousEnumQualType(src_qt) or Types.isAnonymousEnumQualType(src_dqt)) {
            const anon_src_ty: []const u8 = blk: {
                const cu = AstUtils.unwrapCastsAndParens(child);
                if (std.mem.eql(u8, ClangAst.getKind(cu), "DeclRefExpr")) {
                    if (ClangAst.getRefDecl(cu)) |rd| {
                        if (self.enum_consts.get(ClangAst.getId(rd))) |ec| {
                            break :blk ec.underlying_zig;
                        }
                    }
                }
                if (self.enum_underlying_types.get(Types.stripTypeQualifiers(src_qt))) |eu| break :blk eu;
                if (self.enum_underlying_types.get(Types.stripTypeQualifiers(src_dqt))) |eu| break :blk eu;
                break :blk "i32";
            };
            if (!std.mem.eql(u8, dst, anon_src_ty)) {
                try emitIntConvert(self, child, anon_src_ty, dst);
            } else {
                try emitExpr(self, child);
            }
            return;
        }
        // Enum -> integer conversion (`static_cast<uint32_t>(kLimit)` or implicit
        // unscoped enum promotion, including nested/namespaced enums like
        // `tesseract::LSTMSoftMax::WeightType`): extract the underlying int with
        // `@intFromEnum` first so Zig never rejects `@intCast(EnumVal)`.
        const clean_src_enum = Types.stripTypeQualifiers(src_dqt);
        const clean_src_qt_enum = Types.stripTypeQualifiers(src_qt);
        const enum_underlying = self.enum_underlying_types.get(src) orelse
            self.enum_underlying_types.get(clean_src_enum) orelse
            self.enum_underlying_types.get(Types.bareNameAfterColons(clean_src_enum)) orelse
            self.enum_underlying_types.get(clean_src_qt_enum) orelse
            self.enum_underlying_types.get(Types.bareNameAfterColons(clean_src_qt_enum)) orelse blk_ec: {
            const cu = AstUtils.unwrapCastsAndParens(child);
            if (std.mem.eql(u8, ClangAst.getKind(cu), "DeclRefExpr")) {
                if (ClangAst.getRefDecl(cu)) |rd| {
                    if (self.enum_consts.get(ClangAst.getId(rd))) |ec| {
                        if (ec.enum_name.len > 0 or self.decl_zig_names.contains(ec.enum_decl_id)) {
                            break :blk_ec ec.underlying_zig;
                        }
                    }
                }
            }
            break :blk_ec null;
        };
        if (enum_underlying) |eu| {
            if (std.mem.eql(u8, eu, dst)) {
                try self.write("@intFromEnum(");
                try emitExpr(self, child);
                try self.write(")");
            } else {
                try emitIntFromEnumConvert(self, child, eu, dst);
            }
            return;
        }
        // Integer -> enum conversion (`static_cast<FX_Charset>(value)`):
        // convert to the enum's underlying Zig integer type first, then `@enumFromInt`.
        if (dst_enum_underlying) |dst_eu| {
            try self.print("@as({s}, @enumFromInt(", .{dst});
            if (!std.mem.eql(u8, src, dst_eu)) {
                try emitIntConvert(self, child, src, dst_eu);
            } else {
                try emitExpr(self, child);
            }
            try self.write("))");
            return;
        }
        if (!std.mem.eql(u8, dst, src)) {
            try emitIntConvert(self, child, src, dst);
            return;
        }
    }
    if (std.mem.eql(u8, cast_kind, "BaseToDerived") and Types.isPointerType(dst_qt)) {
        // Downcast `static_cast<Derived*>(base_ptr)`:
        // 1. VTable interface base (`IShape*` -> `Circle*`): unwrap fat-pointer `.ptr`
        //    with a unique capture so nested casts never shadow.
        // 2. Concrete inheritance chain (single, multi-level `Leaf : Mid : Base`,
        //    or multiple inheritance `Multi : BaseA, BaseB` at non-zero offset):
        //    chain `@fieldParentPtr` across EVERY hop in reverse order (using
        //    `&_b2d[0]` when `child` is an indexed `[*]Base` many-pointer!).
        // 3. Fallback for external/opaque hierarchy: `@as(dst, @ptrCast(@alignCast(child)))`.
        const dst = try Types.translateType(self, dst_qt, false);
        const dst_clean = Types.stripPtrRefQuals(dst_qt);
        const src_clean = Types.stripPtrRefQuals(src_qt);
        const cap_name = try self.arena.print("_b2d_{d}", .{self.next_blk_id});
        self.next_blk_id += 1;

        if (self.vtable_interfaces.get(src_clean) orelse self.vtable_interfaces.get(Types.bareNameAfterColons(src_clean))) |viface| {
            // Const-only VTable interfaces store `ptr: *const anyopaque`; when
            // downcasting to a mutable `*Derived`, apply `@constCast` before `@ptrCast`.
            const needs_cc = viface.all_const and !Types.isConstPointee(dst_qt);
            if (AstUtils.exprProducesOptionalPtr(self, child)) {
                try self.write("(if (");
                try emitExpr(self, child);
                if (needs_cc) {
                    try self.print(") |{s}| @as({s}, @ptrCast(@alignCast(@constCast({s}.ptr)))) else null)", .{ cap_name, dst, cap_name });
                } else {
                    try self.print(") |{s}| @as({s}, @ptrCast(@alignCast({s}.ptr))) else null)", .{ cap_name, dst, cap_name });
                }
            } else {
                if (needs_cc) {
                    try self.print("@as({s}, @ptrCast(@alignCast(@constCast((", .{dst});
                    try emitExpr(self, child);
                    try self.write(").ptr))))");
                } else {
                    try self.print("@as({s}, @ptrCast(@alignCast((", .{dst});
                    try emitExpr(self, child);
                    try self.write(").ptr)))");
                }
            }
            return;
        }

        if (try findConcreteBaseTypedChain(self, dst_clean, src_clean)) |typed_chain| {
            const is_const_dst = Types.isConstPointee(dst_qt);
            const ptr_pfx: []const u8 = if (is_const_dst) "*const " else "*";
            const is_many_base = AstUtils.isExprIndexedPtr(self, child) or AstUtils.isNewArrayExpr(self, child);
            if (AstUtils.exprProducesOptionalPtr(self, child)) {
                try self.write("(if (");
                try emitExpr(self, child);
                try self.print(") |{s}| ", .{cap_name});
                for (typed_chain) |hop| {
                    const hop_ty = try Types.translateType(self, hop.parent_type, false);
                    try self.print("@as({s}{s}, @alignCast(@fieldParentPtr(\"{s}\", ", .{ ptr_pfx, hop_ty, hop.field_name });
                }
                if (is_many_base) {
                    try self.print("&{s}[0]", .{cap_name});
                } else {
                    try self.write(cap_name);
                }
                for (typed_chain) |_| try self.write(")))");
                try self.write(" else null)");
            } else {
                for (typed_chain) |hop| {
                    const hop_ty = try Types.translateType(self, hop.parent_type, false);
                    try self.print("@as({s}{s}, @alignCast(@fieldParentPtr(\"{s}\", ", .{ ptr_pfx, hop_ty, hop.field_name });
                }
                if (is_many_base) {
                    try self.write("&(");
                    try emitExpr(self, child);
                    try self.write(")[0]");
                } else {
                    try emitExpr(self, child);
                }
                for (typed_chain) |_| try self.write(")))");
            }
            return;
        }
        try self.print("@as({s}, @ptrCast(@alignCast(", .{dst});
        try emitExpr(self, child);
        try self.write(")))");
        return;
    }
    if (std.mem.eql(u8, cast_kind, "FloatingToBoolean")) {
        try self.write("(");
        try emitExpr(self, child);
        try self.write(" != 0.0)");
        return;
    }
    if (std.mem.eql(u8, cast_kind, "IntegralToBoolean")) {
        const is_anon_src_enum = Types.isAnonymousEnumQualType(src_qt) or Types.isAnonymousEnumQualType(src_dqt);
        const src_is_named_enum = !is_anon_src_enum and blk_ne: {
            const clean_s_d = Types.stripTypeQualifiers(src_dqt);
            const clean_s_q = Types.stripTypeQualifiers(src_qt);
            if (self.enum_underlying_types.contains(clean_s_d) or
                self.enum_underlying_types.contains(Types.bareNameAfterColons(clean_s_d)) or
                self.enum_underlying_types.contains(clean_s_q) or
                self.enum_underlying_types.contains(Types.bareNameAfterColons(clean_s_q)))
            {
                break :blk_ne true;
            }
            const cu = AstUtils.unwrapCastsAndParens(child);
            if (std.mem.eql(u8, ClangAst.getKind(cu), "DeclRefExpr")) {
                if (ClangAst.getRefDecl(cu)) |rd| {
                    if (self.enum_consts.get(ClangAst.getId(rd))) |ec| {
                        if (ec.enum_name.len > 0 or self.decl_zig_names.contains(ec.enum_decl_id)) {
                            break :blk_ne true;
                        }
                    }
                }
            }
            break :blk_ne false;
        };
        const clean_dst_e = Types.stripTypeQualifiers(dst_dqt);
        const clean_dst_qe = Types.stripTypeQualifiers(dst_qt);
        const dst_raw_b = try Types.translateType(self, dst_qt, false);
        const dst_eu_b = self.enum_underlying_types.get(dst_raw_b) orelse
            self.enum_underlying_types.get(clean_dst_e) orelse
            self.enum_underlying_types.get(Types.bareNameAfterColons(clean_dst_e)) orelse
            self.enum_underlying_types.get(clean_dst_qe) orelse
            self.enum_underlying_types.get(Types.bareNameAfterColons(clean_dst_qe));
        if (dst_eu_b) |dst_eu| {
            // `static_cast<EnumBool>(b)` / `static_cast<EnumBool>(n)` where the enum
            // has fixed underlying type `bool` (normalized to Zig `enum(u1)`).
            const src_b = try Types.translateType(self, if (src_dqt.len > 0) src_dqt else src_qt, false);
            try self.print("@as({s}, @enumFromInt(@as({s}, @intFromBool(", .{ dst_raw_b, dst_eu });
            if (std.mem.eql(u8, src_b, "bool")) {
                try emitExpr(self, child);
            } else if (src_is_named_enum) {
                try self.write("@intFromEnum(");
                try emitExpr(self, child);
                try self.write(") != 0");
            } else {
                try self.write("(");
                try emitExpr(self, child);
                try self.write(") != 0");
            }
            try self.write("))))");
            return;
        }
        if (std.mem.eql(u8, ClangAst.getKind(child), "IntegerLiteral")) {
            const v = ClangAst.getStr(child, "value") orelse "0";
            try self.write(if (std.mem.eql(u8, v, "0")) "false" else "true");
            return;
        }
        if (src_is_named_enum) {
            try self.write("(@intFromEnum(");
            try emitExpr(self, child);
            try self.write(") != 0)");
            return;
        }
        try self.write("(");
        try emitExpr(self, child);
        try self.write(" != 0)");
        return;
    }
    if (std.mem.eql(u8, cast_kind, "PointerToBoolean")) {
        try self.write("(");
        try emitExpr(self, child);
        try self.write(" != null)");
        return;
    }
    if (std.mem.eql(u8, cast_kind, "PointerToIntegral")) {
        const dst_raw = try Types.translateType(self, dst_qt, false);
        const dst = if (Types.zigIntInfo(dst_raw) != null) dst_raw else try Types.translateType(self, dst_dqt, false);
        if (std.mem.eql(u8, dst, "usize")) {
            try self.write("@intFromPtr(");
            try emitExpr(self, child);
            try self.write(")");
        } else if (Types.zigIntInfo(dst) != null) {
            // Delegate `usize -> dst` to `computeIntConvertWrap` so signed narrowing
            // (`usize -> i32`) uses `@bitCast(@truncate(...))` and `usize -> i64`
            // uses non-trapping `@bitCast` rather than illegal signed `@truncate`/`@intCast`.
            const wrap = try Types.computeIntConvertWrap(self.arena, "usize", dst, false);
            try self.write(wrap.prefix);
            try self.write("@intFromPtr(");
            try emitExpr(self, child);
            try self.write(")");
            try self.write(wrap.suffix);
        } else {
            try self.print("@as({s}, @intCast(@intFromPtr(", .{dst});
            try emitExpr(self, child);
            try self.write(")))");
        }
        return;
    }
    if (std.mem.eql(u8, cast_kind, "IntegralToPointer")) {
        const dst = try Types.translateType(self, dst_dqt, false);
        const src_raw = try Types.translateType(self, src_qt, false);
        const src = if (Types.zigIntInfo(src_raw) != null) src_raw else try Types.translateType(self, src_dqt, false);
        try self.print("@as({s}, @ptrFromInt(", .{dst});
        if (std.mem.eql(u8, src, "usize")) {
            try emitExpr(self, child);
        } else {
            try emitIntConvert(self, child, src, "usize");
        }
        try self.write("))");
        return;
    }
    if (std.mem.eql(u8, cast_kind, "BitCast")) {
        const dst = try Types.translateType(self, dst_dqt, false);
        const dst_is_ptr = Types.isPointerType(dst_dqt) or Types.isPointerType(dst_qt);
        const src_is_const = Types.isConstPointee(src_dqt) or Types.isConstPointee(src_qt);
        const dst_is_const = Types.isConstPointee(dst_dqt) or Types.isConstPointee(dst_qt);
        const needs_const_cast = dst_is_ptr and src_is_const and !dst_is_const;
        // In Zig 0.17, `@alignCast` is valid on both `opaque {}` and sized structs
        // (only `anyopaque` has alignment 1 and needs no `@alignCast`), preventing
        // forward-order alignment bugs when an external struct is upgraded later.
        const needs_align_cast = dst_is_ptr and std.mem.find(u8, dst, "anyopaque") == null;
        try self.print("@as({s}, @ptrCast(", .{dst});
        if (needs_align_cast) try self.write("@alignCast(");
        if (needs_const_cast) try self.write("@constCast(");
        try emitExpr(self, child);
        if (needs_const_cast) try self.write(")");
        if (needs_align_cast) try self.write(")");
        try self.write("))");
        return;
    }

    // Fixed-size C array decaying to a pointer (`uint8_t kData[8]` -> `const uint8_t*`)
    // requires `&kData` in Zig so `*const [8]u8` coerces to `[*]const u8`.
    // String literals in Zig are already `*const [N:0]u8`, so emit them directly.
    if (std.mem.eql(u8, cast_kind, "ArrayToPointerDecay") and !AstUtils.isStringLiteralExpr(child)) {
        const cu = AstUtils.unwrapCastsAndParens(child);
        const cu_qt = ClangAst.getQualType(cu);
        if (Types.isFixedArrayType(cu_qt) and !Types.isReferenceType(cu_qt)) {
            // Non-sentinel C `char[N]` / `wchar_t[N]` decaying to `const char*` / `const wchar_t*`
            // (`?[*:0]const u8` / `?[*:0]const i32`) requires `@as(dst, @ptrCast(&arr))`
            // (with explicit `@as` so passing to `anytype` has a known result type!).
            const is_cstr = Types.isConstCharPtrType(dst_dqt) or Types.isConstCharPtrType(dst_qt);
            const is_wcstr = Types.isConstWCharPtrType(dst_dqt) or Types.isConstWCharPtrType(dst_qt);
            if (is_cstr or is_wcstr) {
                const target_s: []const u8 = if (is_wcstr) "?[*:0]const i32" else "?[*:0]const u8";
                try self.print("@as({s}, @ptrCast(&", .{target_s});
                try emitExpr(self, child);
                try self.write("))");
            } else {
                try self.write("&");
                try emitExpr(self, child);
            }
            return;
        }
    }

    // C++ `NoOp` adding `const` on top of:
    // 1) an `ArrayToPointerDecay` of a non-sentinel `char[N]` / `wchar_t[N]`
    // 2) a mutable `char*` (`?*u8`/`[*]u8`) or `wchar_t*` (`?*i32`/`[*]i32`)
    //    converted to `const char*` (`?[*:0]const u8`) / `const wchar_t*` (`?[*:0]const i32`)
    if (std.mem.eql(u8, cast_kind, "NoOp")) {
        const is_cstr = Types.isConstCharPtrType(dst_dqt) or Types.isConstCharPtrType(dst_qt);
        const is_wcstr = Types.isConstWCharPtrType(dst_dqt) or Types.isConstWCharPtrType(dst_qt);
        if ((is_cstr or is_wcstr) and !AstUtils.isStringLiteralExpr(child)) {
            const target_s: []const u8 = if (is_wcstr) "?[*:0]const i32" else "?[*:0]const u8";
            if (AstUtils.isFixedArrayDecayExpr(child)) {
                const raw_arr = AstUtils.unwrapArrayToPointerDecay(child);
                const arr_qt = ClangAst.getQualType(AstUtils.unwrapCastsAndParens(raw_arr));
                if (Types.isFixedArrayType(arr_qt) and !Types.isReferenceType(arr_qt)) {
                    try self.print("@as({s}, @ptrCast(&", .{target_s});
                    try emitExpr(self, raw_arr);
                    try self.write("))");
                    return;
                }
            } else {
                const eff_src_qt = if (src_dqt.len > 0) src_dqt else src_qt;
                if (Types.isPointerType(eff_src_qt) and (!Types.isConstPointee(eff_src_qt) or AstUtils.isAddressOfExpr(child)) and !AstUtils.isNullLiteralExpr(child)) {
                    try self.print("@as({s}, @ptrCast(", .{target_s});
                    try emitExpr(self, child);
                    try self.write("))");
                    return;
                }
            }
        }
    }

    // C++ `0` / `NULL` converted to pointer or member-pointer (`NullToPointer` /
    // `NullToMemberPointer`): MUST emit Zig `null`, never `0`!
    if (std.mem.eql(u8, cast_kind, "NullToPointer") or std.mem.eql(u8, cast_kind, "NullToMemberPointer")) {
        try self.write("null");
        return;
    }
    // Dependent template explicit cast to float (`static_cast<double>(t)` where
    // `t` has dependent template type `_Tp`): comptime-dispatch `@floatFromInt` vs `@floatCast`.
    if (std.mem.eql(u8, cast_kind, "Dependent")) {
        const dep_dst = try Types.translateType(self, dst_qt, false);
        if (Types.isFloatZigType(dep_dst)) {
            const seq = self.next_blk_id;
            const lbl = try self.allocBlkLabel();
            try self.print("({s}: {{ const _cv_{d} = ", .{ lbl, seq });
            try emitExpr(self, child);
            try self.print("; break :{s} switch (@typeInfo(@TypeOf(_cv_{d}))) {{ .int, .comptime_int => @as({s}, @floatFromInt(_cv_{d})), else => @as({s}, @floatCast(_cv_{d})) }}; }})", .{ lbl, seq, dep_dst, seq, dep_dst, seq });
            return;
        }
    }

    // Transparent casts: LValueToRValue, NoOp, etc.
    try emitExpr(self, child);
}

/// Emits a sound C++20-semantics integer conversion from `src_zig` to `dst_zig`
/// by delegating to `computeIntConvertWrap` (single source of truth shared with
/// enum conversions and mixed-sign compound `/=` / `%=`).
pub fn emitIntConvert(
    self: *CppTranslator,
    expr: std.json.Value,
    src_zig: []const u8,
    dst_zig: []const u8,
) anyerror!void {
    if (std.mem.eql(u8, src_zig, "bool")) {
        try self.print("@as({s}, @intFromBool(", .{dst_zig});
        try emitExpr(self, expr);
        try self.write("))");
        return;
    }
    const wrap = try Types.computeIntConvertWrap(self.arena, src_zig, dst_zig, AstUtils.isComptimeIntExpr(expr));
    try self.write(wrap.prefix);
    try emitExpr(self, expr);
    try self.write(wrap.suffix);
}

/// Emits a C++ enum-to-integer conversion by extracting `@intFromEnum(expr)`
/// (of type `enum_underlying_zig`) and converting that integer to `dst_zig`
/// using the exact same `computeIntConvertWrap` C++20 two's-complement rules.
pub fn emitIntFromEnumConvert(
    self: *CppTranslator,
    expr: std.json.Value,
    enum_underlying_zig: []const u8,
    dst_zig: []const u8,
) anyerror!void {
    const wrap = try Types.computeIntConvertWrap(self.arena, enum_underlying_zig, dst_zig, false);
    try self.write(wrap.prefix);
    try self.print("@as({s}, @intFromEnum(", .{enum_underlying_zig});
    try emitExpr(self, expr);
    try self.write("))");
    try self.write(wrap.suffix);
}

fn emitExplicitCast(self: *CppTranslator, node: std.json.Value) anyerror!void {
    const inner = ClangAst.getInner(node);
    if (inner.len == 0) return;
    const child = inner[0];
    const cast_kind = ClangAst.getStr(node, "castKind") orelse "";

    // Explicit C++ casts (`static_cast<int>(5u)`, `(int)-1`) are NOT untyped
    // `comptime_int` (`isComptimeIntExpr` returns false for them). When Clang
    // marks the outer explicit cast `NoOp` over a `comptime_int` child (or an
    // inner `ImplicitCastExpr` on a literal), pin the concrete Zig integer type
    // with `@as(dst, ...)` so downstream `@bitCast` / `@truncate` / `@memset`
    // never receive an untyped `comptime_int`.
    if (std.mem.eql(u8, cast_kind, "NoOp") and AstUtils.isComptimeIntExpr(child)) {
        const dst_qt = ClangAst.getQualType(node);
        const dst_dqt = ClangAst.getDesugaredQualType(node);
        const dst_raw = try Types.translateType(self, dst_qt, false);
        const dst = if (Types.zigIntInfo(dst_raw) != null) dst_raw else try Types.translateType(self, dst_dqt, false);
        if (Types.zigIntInfo(dst) != null) {
            try self.print("@as({s}, ", .{dst});
            if (std.mem.eql(u8, ClangAst.getKind(child), "ImplicitCastExpr")) {
                try emitImplicitCast(self, child);
            } else {
                try emitExpr(self, child);
            }
            try self.write(")");
            return;
        }
    }

    // C-style const-stripping reference cast (`(T&)const_ref`) arrives as
    // `CStyleCastExpr(castKind="NoOp", valueCategory="lvalue")` from `const T`
    // to non-const `T`. Emit `@constCast(&expr).*` so field writes succeed in Zig.
    if (std.mem.eql(u8, cast_kind, "NoOp") and
        std.mem.eql(u8, ClangAst.getStr(node, "valueCategory") orelse "", "lvalue"))
    {
        const dst_qt = ClangAst.getQualType(node);
        if (!Types.isPointerType(dst_qt) and !Types.isReferenceType(dst_qt)) {
            const src_qt_lval = ClangAst.getQualType(child);
            const src_is_const = std.mem.startsWith(u8, src_qt_lval, "const ") or std.mem.endsWith(u8, src_qt_lval, " const");
            const dst_is_const = std.mem.startsWith(u8, dst_qt, "const ") or std.mem.endsWith(u8, dst_qt, " const");
            if (src_is_const and !dst_is_const) {
                try self.write("@constCast(");
                try emitArgForRef(self, child);
                try self.write(").*");
                return;
            }
        }
    }

    // When Clang places the real conversion on an inner ImplicitCastExpr and
    // marks the outer CXXStaticCastExpr/CStyleCastExpr as NoOp, delegate directly.
    if (std.mem.eql(u8, cast_kind, "NoOp") and
        std.mem.eql(u8, ClangAst.getKind(child), "ImplicitCastExpr"))
    {
        try emitImplicitCast(self, child);
        return;
    }
    try emitImplicitCast(self, node);
}

pub fn emitDeclRef(self: *CppTranslator, node: std.json.Value, auto_deref_ref: bool) !void {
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
                try self.print("__lam.{s}.*", .{try Types.escapeZigIdent(self.arena, cap.field_name)});
            } else {
                try self.print("__lam.{s}", .{try Types.escapeZigIdent(self.arena, cap.field_name)});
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
            try emitRelativeScopePrefix(self, rid, ec.raw_name);
            try self.write(try Types.escapeZigIdent(self.arena, ec.raw_name));
        } else {
            try emitRelativeScopePrefix(self, rid, eff_enum_name);
            try self.print("{s}.{s}", .{ try Types.escapeZigIdent(self.arena, eff_enum_name), try Types.escapeZigIdent(self.arena, ec.variant_name) });
        }
        return;
    }

    const raw_name = ClangAst.getStr(rd, "name") orelse "unknown";

    // Lift `std::basic_string::npos` / `std::string_view::npos` directly to
    // `std.math.maxInt(usize)` and `std::ios_base::openmode` flags (`in`, `out`,
    // `binary`, `app`, `ate`, `trunc`) directly to `u32` bitmasks so they never
    // emit colliding `extern "c" var out: openmode;` or `extern "c" var npos: size_type;`.
    if (rid.len > 0 and !self.user_decl_ids.contains(rid) and std.mem.eql(u8, ClangAst.getKind(rd), "VarDecl")) {
        const v_qt = ClangAst.getQualType(rd);
        const v_dqt = ClangAst.getDesugaredQualType(rd);
        if (std.mem.eql(u8, raw_name, "npos") and
            (std.mem.find(u8, v_qt, "size_type") != null or std.mem.find(u8, v_dqt, "unsigned long") != null or std.mem.find(u8, v_dqt, "unsigned int") != null))
        {
            self.uses_std = true;
            try self.print("{s}.math.maxInt(usize)", .{self.std_alias});
            return;
        }
        if (std.mem.find(u8, v_qt, "openmode") != null or std.mem.find(u8, v_dqt, "Ios_Openmode") != null) {
            const mask: ?u32 = if (std.mem.eql(u8, raw_name, "app"))
                0x01
            else if (std.mem.eql(u8, raw_name, "ate"))
                0x02
            else if (std.mem.eql(u8, raw_name, "binary"))
                0x04
            else if (std.mem.eql(u8, raw_name, "in"))
                0x08
            else if (std.mem.eql(u8, raw_name, "out"))
                0x10
            else if (std.mem.eql(u8, raw_name, "trunc"))
                0x20
            else
                null;
            if (mask) |m| {
                try self.print("@as(u32, 0x{x:0>2})", .{m});
                return;
            }
        }
    }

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
    var ext_func_name_override: ?[]const u8 = null;
    if (rid.len > 0 and !self.user_decl_ids.contains(rid)) {
        var matched_local_import = false;
        if (self.options.auto_imports) {
            if (try ExternalDecls.lookupExternalSymbol(self, raw_name)) |ext_sym| {
                if (!ext_sym.is_system_header) {
                    try ExternalDecls.recordAutoImport(self, ext_sym, false);
                    matched_local_import = true;
                }
            }
        }
        if (!matched_local_import) {
            const rkind = ClangAst.getKind(rd);
            const is_cpp_op = std.mem.startsWith(u8, raw_name, "operator");
            if (std.mem.eql(u8, rkind, "EnumConstantDecl")) {
                if (!self.options.auto_imports) {
                    try ExternalDecls.demandExternalEnumConst(self, rid, raw_name, ClangAst.getQualType(rd));
                }
            } else if (std.mem.eql(u8, rkind, "VarDecl")) {
                const v_qt = ClangAst.getQualType(rd);
                const v_dqt = ClangAst.getDesugaredQualType(rd);
                const eff_vqt = if (v_dqt.len > 0 and ExternalDecls.shouldPreferDesugaredReturnType(self, v_qt, v_dqt)) v_dqt else v_qt;
                const const_val: ?[]const u8 = if (self.ext_sym_by_id.get(rid)) |sym|
                    if (sym.kind == .variable) sym.enum_const_value else null
                else
                    null;
                try ExternalDecls.recordAutoExternVarEx(self, raw_name, eff_vqt, const_val);
            } else if ((std.mem.eql(u8, rkind, "FunctionDecl") or std.mem.eql(u8, rkind, "CXXMethodDecl")) and !is_cpp_op) {
                const fqt = ClangAst.getQualType(rd);
                const fdqt = ClangAst.getDesugaredQualType(rd);
                const ext_sym_opt = self.ext_sym_by_id.get(rid);
                const has_ext_ns = ext_sym_opt != null and ext_sym_opt.?.ns_prefix.len > 0;
                const found_rd = ClangAst.getFoundRefDecl(node);
                const is_fn_tpl_inst = found_rd != null and std.mem.eql(u8, ClangAst.getKind(found_rd.?), "FunctionTemplateDecl");
                const c_sig_collides = self.top_level_global_names.contains(raw_name) or
                    (if (self.auto_extern_fns_sigs.get(raw_name)) |prev_qt| !std.mem.eql(u8, prev_qt, fqt) else false);
                const is_pure_c_sig = std.mem.eql(u8, rkind, "FunctionDecl") and
                    !has_ext_ns and
                    !is_fn_tpl_inst and
                    !c_sig_collides and
                    std.mem.findScalar(u8, fqt, '&') == null and
                    std.mem.find(u8, fqt, "::") == null and
                    std.mem.findScalar(u8, fqt, '<') == null;
                if (is_pure_c_sig) {
                    try ExternalDecls.recordAutoExternFn(self, raw_name, fqt);
                } else if (!self.options.auto_imports) {
                    const target = try ExternalDecls.demandExternalCppFunc(self, rid, raw_name, fqt, fdqt, ext_sym_opt);
                    ext_ns_prefix_to_emit = target.prefix;
                    if (!std.mem.eql(u8, target.name, raw_name)) {
                        ext_func_name_override = target.name;
                    }
                }
            }
        }
    }

    const name = ext_func_name_override orelse
        self.decl_zig_names.get(rid) orelse
        (try Types.mapCppOperatorNameEx(self.arena, raw_name, false, 2)) orelse
        raw_name;

    if (auto_deref_ref and self.ref_var_ids.contains(rid)) {
        // Dereferencing a C++ reference (`dv.*`) loads the pointee value in Zig,
        // so ensure any external pointee type upgrades from `opaque {}` to a sized
        // `extern struct {}` (avoiding `cannot load opaque type`).
        _ = try ExternalDecls.resolveExternalRecordKey(self, ClangAst.getQualType(rd), ClangAst.getDesugaredQualType(rd));
        try self.print("{s}.*", .{try Types.escapeZigIdent(self.arena, name)});
        return;
    }

    // Emit relative namespace / owning-struct qualifiers when referencing
    // declarations across scopes (including external namespaced functions).
    if (ext_ns_prefix_to_emit.len > 0) {
        try self.print("{s}.", .{ext_ns_prefix_to_emit});
    } else if (rid.len > 0 and !self.user_decl_ids.contains(rid) and ExternalDecls.isDeclaredInInnerContainer(self, name)) {
        // Disambiguate a root-scope C extern or auto-extern function (`fgets`,
        // `MatrixDotVector`, `clashFn`) called from inside a struct/namespace
        // that ALSO declares a member of the same name.
        self.uses_root_alias = true;
        try self.write("_zest_root.");
    } else {
        try emitRelativeScopePrefix(self, rid, name);
    }

    try self.write(try Types.escapeZigIdent(self.arena, name));
}

/// Emits any relative namespace path and/or owning-record nesting path required
/// to reference declaration `rid` (`decl_name`) from the current `ns_stack` /
/// `record_stack`. When referencing an ancestor struct's static member from a
/// nested struct, or a current struct's static member that also exists in an
/// outer container, qualifies via the unambiguous `@This()` alias so Zig never
/// reports `error: ambiguous reference` or silently resolves to the wrong scope.
pub fn emitRelativeScopePrefix(self: *CppTranslator, rid: []const u8, decl_name: []const u8) !void {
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
                try self.print("{s}.", .{try Types.escapeZigIdent(self.arena, seg)});
            }
            emitted_ns = true;
        } else if (common < self.ns_stack.items.len and target_ns.len > 0) {
            for (target_ns) |seg| {
                try self.print("{s}.", .{try Types.escapeZigIdent(self.arena, seg)});
            }
            emitted_ns = true;
        }
    }

    if (self.decl_owner_record_path.get(rid)) |target_rec| {
        if (emitted_ns) {
            for (target_rec) |seg| {
                try self.print("{s}.", .{try Types.escapeZigIdent(self.arena, seg)});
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
                if (Indexing.shadowsOuterContainerDecl(self, decl_name)) {
                    try self.print("{s}.", .{try Types.escapeZigIdent(self.arena, self.currentSelfAlias())});
                }
                return;
            }
            // Inside a nested struct inside `target_rec`: qualify via the
            // ancestor's unique `@This()` alias (e.g. `Self.kVal`, `Self.make`)
            // so a nested struct shadowing `kVal` or `make` never silently
            // resolves to the inner member or recurses infinitely!
            if (target_rec.len <= self.record_self_aliases.items.len) {
                try self.print("{s}.", .{try Types.escapeZigIdent(self.arena, self.record_self_aliases.items[target_rec.len - 1])});
            } else {
                for (target_rec) |seg| {
                    try self.print("{s}.", .{try Types.escapeZigIdent(self.arena, seg)});
                }
            }
            return;
        }
        if (common_rec == self.record_stack.items.len) {
            for (target_rec[common_rec..]) |seg| {
                try self.print("{s}.", .{try Types.escapeZigIdent(self.arena, seg)});
            }
        } else {
            for (target_rec) |seg| {
                try self.print("{s}.", .{try Types.escapeZigIdent(self.arena, seg)});
            }
        }
    }
}

const ConcreteBaseHop = struct {
    parent_type: []const u8,
    field_name: []const u8,
};

/// Resolves the typed parent-field chain from derived `src_qt` down to
/// ancestor concrete base `dst_qt` (e.g. `Leaf -> Mid -> Base` returns
/// `[.{ "Leaf", "base" }, .{ "Mid", "base" }]`) so `BaseToDerived` can chain
/// nested `@fieldParentPtr` casts accurately across multi-level and multiple
/// inheritance hierarchies.
fn findConcreteBaseTypedChain(
    self: *CppTranslator,
    src_qt: []const u8,
    dst_qt: []const u8,
) !?[]const ConcreteBaseHop {
    const src_clean = Types.stripPtrRefQuals(src_qt);
    const dst_clean = Types.stripPtrRefQuals(dst_qt);
    const dst_bare = Types.bareNameAfterColons(dst_clean);
    if (src_clean.len == 0 or dst_clean.len == 0) return null;
    if (std.mem.eql(u8, src_clean, dst_clean)) return null;

    var path: std.ArrayList(ConcreteBaseHop) = .empty;
    if (try findConcreteBaseTypedChainDfs(self, src_clean, dst_clean, dst_bare, &path, 0)) {
        return try path.toOwnedSlice(self.arena);
    }
    return null;
}

fn findConcreteBaseTypedChainDfs(
    self: *CppTranslator,
    cur_clean: []const u8,
    dst_clean: []const u8,
    dst_bare: []const u8,
    path: *std.ArrayList(ConcreteBaseHop),
    depth: usize,
) !bool {
    if (depth >= 8) return false;
    const cur_bare = Types.bareNameAfterColons(cur_clean);
    const cbases = self.concrete_bases_by_name.get(cur_clean) orelse
        self.concrete_bases_by_name.get(cur_bare) orelse
        (if (self.template_type_names.get(cur_clean)) |spec| self.concrete_bases_by_name.get(spec) else null) orelse
        return false;
    for (cbases) |cb| {
        try path.append(self.arena, .{ .parent_type = cur_clean, .field_name = cb.field_name });
        if (std.mem.eql(u8, cb.base_clean_name, dst_clean) or
            std.mem.eql(u8, cb.base_bare_name, dst_bare))
        {
            return true;
        }
        if (try findConcreteBaseTypedChainDfs(self, cb.base_clean_name, dst_clean, dst_bare, path, depth + 1)) {
            return true;
        }
        _ = path.pop();
    }
    return false;
}

/// Resolves the embedded field chain (e.g. `&.{ "base" }`, `&.{ "base", "base" }`,
/// `&.{ "base_BaseA" }`) projecting a concrete derived C++ type `src_qt` onto
/// an ancestor concrete base `dst_qt`, bounded to depth 8 against cycles.
pub fn findConcreteBaseFieldChain(
    self: *CppTranslator,
    src_qt: []const u8,
    dst_qt: []const u8,
) !?[]const []const u8 {
    const src_clean = Types.stripPtrRefQuals(src_qt);
    const dst_clean = Types.stripPtrRefQuals(dst_qt);
    const dst_bare = Types.bareNameAfterColons(dst_clean);
    if (src_clean.len == 0 or dst_clean.len == 0) return null;
    if (std.mem.eql(u8, src_clean, dst_clean)) return null;

    var path: std.ArrayList([]const u8) = .empty;
    if (try findConcreteBaseChainDfs(self, src_clean, dst_clean, dst_bare, &path, 0)) {
        return try path.toOwnedSlice(self.arena);
    }
    return null;
}

/// Returns true when external base class `cur_clean` inherits (directly or
/// transitively up to depth 6) from `dst_clean` / `dst_bare` via skipped-header
/// `ext_sym.base_names` (including template bases such as `fxcrt::TreeNode<T>`).
fn externalBaseLeadsTo(
    self: *const CppTranslator,
    cur_clean: []const u8,
    dst_clean: []const u8,
    dst_bare: []const u8,
    depth: usize,
) bool {
    if (depth >= 6) return false;
    const cur_no_tpl = if (std.mem.findScalar(u8, cur_clean, '<')) |lt|
        std.mem.trimEnd(u8, cur_clean[0..lt], " \t")
    else
        cur_clean;
    const dst_no_tpl = if (std.mem.findScalar(u8, dst_clean, '<')) |lt|
        std.mem.trimEnd(u8, dst_clean[0..lt], " \t")
    else
        dst_clean;
    const dst_bare_no_tpl = Types.bareNameAfterColons(dst_no_tpl);
    const sym = self.ext_sym_by_qual.get(cur_no_tpl) orelse
        self.ext_sym_by_name.get(Types.bareNameAfterColons(cur_no_tpl)) orelse return false;
    for (sym.base_names) |raw_b| {
        const b_clean = Types.stripTypeQualifiers(raw_b);
        const b_no_tpl = if (std.mem.findScalar(u8, b_clean, '<')) |lt|
            std.mem.trimEnd(u8, b_clean[0..lt], " \t")
        else
            b_clean;
        const b_bare = Types.bareNameAfterColons(b_no_tpl);
        if (std.mem.eql(u8, b_clean, dst_clean) or
            std.mem.eql(u8, b_no_tpl, dst_no_tpl) or
            std.mem.eql(u8, b_bare, dst_bare) or
            std.mem.eql(u8, b_bare, dst_bare_no_tpl))
        {
            return true;
        }
        if (externalBaseLeadsTo(self, b_no_tpl, dst_clean, dst_bare, depth + 1)) {
            return true;
        }
    }
    return false;
}

/// Returns the C++ name of the terminal base class along the concrete base
/// field chain from `src_qt` to `dst_qt` (used to record demanded fields/methods
/// on an external embedded base class when accessing inherited grandparent members).
pub fn findConcreteBaseTerminalName(
    self: *const CppTranslator,
    src_qt: []const u8,
    dst_qt: []const u8,
) ?[]const u8 {
    const src_clean = Types.stripPtrRefQuals(src_qt);
    const dst_clean = Types.stripPtrRefQuals(dst_qt);
    const dst_bare = Types.bareNameAfterColons(dst_clean);
    if (src_clean.len == 0 or dst_clean.len == 0) return null;
    return findConcreteBaseTerminalDfs(self, src_clean, dst_clean, dst_bare, 0);
}

fn findConcreteBaseTerminalDfs(
    self: *const CppTranslator,
    cur_clean: []const u8,
    dst_clean: []const u8,
    dst_bare: []const u8,
    depth: usize,
) ?[]const u8 {
    if (depth >= 8) return null;
    const cur_bare = Types.bareNameAfterColons(cur_clean);
    const cbases = self.concrete_bases_by_name.get(cur_clean) orelse
        self.concrete_bases_by_name.get(cur_bare) orelse
        (if (self.template_type_names.get(cur_clean)) |spec| self.concrete_bases_by_name.get(spec) else null) orelse
        return null;
    for (cbases) |cb| {
        const db_bare = if (cb.base_desugared_clean_name.len > 0) Types.bareNameAfterColons(cb.base_desugared_clean_name) else "";
        if (std.mem.eql(u8, cb.base_clean_name, dst_clean) or
            std.mem.eql(u8, cb.base_bare_name, dst_bare) or
            (cb.base_desugared_clean_name.len > 0 and
                (std.mem.eql(u8, cb.base_desugared_clean_name, dst_clean) or std.mem.eql(u8, db_bare, dst_bare))))
        {
            return if (cb.base_desugared_clean_name.len > 0) cb.base_desugared_clean_name else cb.base_clean_name;
        }
        if (findConcreteBaseTerminalDfs(self, cb.base_clean_name, dst_clean, dst_bare, depth + 1)) |term| {
            return term;
        }
        const ext_probe = if (cb.base_desugared_clean_name.len > 0) cb.base_desugared_clean_name else cb.base_clean_name;
        if (!self.concrete_bases_by_name.contains(cb.base_clean_name) and
            !self.concrete_bases_by_name.contains(cb.base_bare_name) and
            externalBaseLeadsTo(self, ext_probe, dst_clean, dst_bare, 0))
        {
            return ext_probe;
        }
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
    const cur_bare = Types.bareNameAfterColons(cur_clean);
    const cbases = self.concrete_bases_by_name.get(cur_clean) orelse
        self.concrete_bases_by_name.get(cur_bare) orelse
        (if (self.template_type_names.get(cur_clean)) |spec| self.concrete_bases_by_name.get(spec) else null) orelse
        return false;
    for (cbases) |cb| {
        try path.append(self.arena, cb.field_name);
        const db_bare = if (cb.base_desugared_clean_name.len > 0) Types.bareNameAfterColons(cb.base_desugared_clean_name) else "";
        if (std.mem.eql(u8, cb.base_clean_name, dst_clean) or
            std.mem.eql(u8, cb.base_bare_name, dst_bare) or
            (cb.base_desugared_clean_name.len > 0 and
                (std.mem.eql(u8, cb.base_desugared_clean_name, dst_clean) or std.mem.eql(u8, db_bare, dst_bare))))
        {
            return true;
        }
        if (try findConcreteBaseChainDfs(self, cb.base_clean_name, dst_clean, dst_bare, path, depth + 1)) {
            return true;
        }
        // When `cb` is an external base class (e.g. `Maxpool : Reconfig` where
        // external `Reconfig : Network`, or `CFX_XMLElement : CFX_XMLNode` where
        // external `CFX_XMLNode : TreeNode<CFX_XMLNode>`), stop the Zig field
        // chain at `self.base` and synthesize grandparent members directly on `cb`!
        const ext_probe = if (cb.base_desugared_clean_name.len > 0) cb.base_desugared_clean_name else cb.base_clean_name;
        if (!self.concrete_bases_by_name.contains(cb.base_clean_name) and
            !self.concrete_bases_by_name.contains(cb.base_bare_name) and
            externalBaseLeadsTo(self, ext_probe, dst_clean, dst_bare, 0))
        {
            return true;
        }
        _ = path.pop();
    }
    return false;
}

/// Emits a `.f1.f2` field projection chain for embedded concrete bases.
pub fn emitFieldChain(self: *CppTranslator, chain: []const []const u8) !void {
    for (chain) |f| {
        try self.print(".{s}", .{try Types.escapeZigIdent(self.arena, f)});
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
    const unwrapped = AstUtils.unwrapTransparentForBase(child);
    const uk = ClangAst.getKind(unwrapped);

    if (Types.isPointerType(src_qt) and Types.isPointerType(dst_qt)) {
        if (std.mem.eql(u8, uk, "CXXThisExpr")) {
            try self.write("&");
            try emitThisExpr(self);
            try emitFieldChain(self, chain);
            return;
        }
        if (std.mem.eql(u8, uk, "UnaryOperator") and
            std.mem.eql(u8, ClangAst.getStr(unwrapped, "opcode") orelse "", "&"))
        {
            const u_in = ClangAst.getInner(unwrapped);
            if (u_in.len >= 1) {
                const inner_u = AstUtils.unwrapTransparentForBase(u_in[0]);
                try self.write("&");
                if (std.mem.eql(u8, ClangAst.getKind(inner_u), "DeclRefExpr") and
                    ClangAst.getRefDecl(inner_u) != null and
                    self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(inner_u).?)))
                {
                    try emitDeclRef(self, inner_u, false);
                } else {
                    try emitExpr(self, u_in[0]);
                }
                try emitFieldChain(self, chain);
                return;
            }
        }
        if (AstUtils.isFixedArrayDecayExpr(child)) {
            const arr = AstUtils.unwrapArrayToPointerDecay(child);
            try self.write("&(");
            try emitExpr(self, arr);
            try self.write(")[0]");
            try emitFieldChain(self, chain);
            return;
        }
        const is_many_ptr = AstUtils.isExprIndexedPtr(self, child) or AstUtils.isNewArrayExpr(self, child);
        const is_opt = AstUtils.exprProducesOptionalPtr(self, child);
        if (!is_opt) {
            if (is_many_ptr) {
                try self.write("&(");
                try emitExpr(self, child);
                try self.write(")[0]");
            } else {
                try self.write("&(");
                try emitExpr(self, child);
                try self.write(")");
            }
            try emitFieldChain(self, chain);
            return;
        }
        // General nullable `Derived* -> Base*` (single `?*Derived` or many `?[*]Derived`)
        // preserves `null` safely. Wrap the ENTIRE `if` in `@as(dst_opt_ty, ...)`
        // so Zig 0.17 never attempts lvalue peer-type resolution between `*Base`
        // and `@TypeOf(null)` when `.?` is immediately applied to the result!
        const dst_opt_ty = try Types.translateType(self, dst_qt, false);
        try self.print("@as({s}, if (", .{dst_opt_ty});
        try emitExpr(self, child);
        if (is_many_ptr) {
            try self.write(") |_p| &_p[0]");
        } else {
            try self.write(") |_p| &_p");
        }
        try emitFieldChain(self, chain);
        try self.write(" else null)");
        return;
    }

    // Value or lvalue reference projection `Derived -> Base`.
    if (std.mem.eql(u8, uk, "DeclRefExpr") and
        ClangAst.getRefDecl(unwrapped) != null and
        self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(unwrapped).?)))
    {
        try emitDeclRef(self, unwrapped, false);
        try emitFieldChain(self, chain);
        return;
    }
    if (std.mem.eql(u8, uk, "CXXThisExpr")) {
        try emitThisExpr(self);
        try emitFieldChain(self, chain);
        return;
    }
    try emitExpr(self, child);
    try emitFieldChain(self, chain);
}

/// If `base_expr` is a concrete `DerivedToBase` / `UncheckedDerivedToBase`
/// receiver for `MemberExpr` or `CXXMemberCallExpr`, emits the direct
/// base-subobject receiver (`self.base`, `d.base`, `dp.?.base`) without
/// redundant `&(...)` or bogus `.?.` on non-null `this`/`&d`, and returns true.
pub fn tryEmitConcreteBaseMemberReceiver(
    self: *CppTranslator,
    base_expr: std.json.Value,
    is_arrow: bool,
) anyerror!bool {
    const d2b = AstUtils.unwrapToDerivedToBase(base_expr) orelse return false;
    const d2b_in = ClangAst.getInner(d2b);
    if (d2b_in.len == 0) return false;
    const child = d2b_in[0];
    const src_qt = ClangAst.getQualType(child);
    const dst_qt = ClangAst.getQualType(d2b);
    const chain = (try findConcreteBaseFieldChain(self, src_qt, dst_qt)) orelse return false;

    const unwrapped = AstUtils.unwrapTransparentForBase(child);
    const uk = ClangAst.getKind(unwrapped);

    if (is_arrow) {
        if (std.mem.eql(u8, uk, "CXXThisExpr")) {
            try emitThisExpr(self);
            try emitFieldChain(self, chain);
            return true;
        }
        if (std.mem.eql(u8, uk, "UnaryOperator") and
            std.mem.eql(u8, ClangAst.getStr(unwrapped, "opcode") orelse "", "&"))
        {
            const u_in = ClangAst.getInner(unwrapped);
            if (u_in.len >= 1) {
                const inner_u = AstUtils.unwrapTransparentForBase(u_in[0]);
                if (std.mem.eql(u8, ClangAst.getKind(inner_u), "DeclRefExpr") and
                    ClangAst.getRefDecl(inner_u) != null and
                    self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(inner_u).?)))
                {
                    try emitDeclRef(self, inner_u, false);
                } else {
                    try emitExpr(self, u_in[0]);
                }
                try emitFieldChain(self, chain);
                return true;
            }
        }
        if (AstUtils.isFixedArrayDecayExpr(child)) {
            const arr = AstUtils.unwrapArrayToPointerDecay(child);
            try self.write("(");
            try emitExpr(self, arr);
            try self.write(")[0]");
            try emitFieldChain(self, chain);
            return true;
        }
        const is_many_ptr = AstUtils.isExprIndexedPtr(self, child) or AstUtils.isNewArrayExpr(self, child);
        const is_opt = AstUtils.exprProducesOptionalPtr(self, child);
        try emitExpr(self, child);
        if (is_opt) try self.write(".?");
        if (is_many_ptr) try self.write("[0]");
        try emitFieldChain(self, chain);
        return true;
    }

    // Non-arrow member access on a concrete derived value/ref (`d.get()`, `d.x`).
    try emitConcreteDerivedToBase(self, child, src_qt, dst_qt, chain);
    return true;
}

fn emitMemberExpr(self: *CppTranslator, node: std.json.Value) anyerror!void {
    try emitMemberExprEx(self, node, true);
}

fn emitMemberExprEx(self: *CppTranslator, node: std.json.Value, deref_ref_field: bool) anyerror!void {
    const inner = ClangAst.getInner(node);
    const raw_field = ClangAst.getStr(node, "name") orelse return;
    const fdecl_id_early = ClangAst.getReferencedMemberDeclId(node) orelse "";
    const field = if (raw_field.len > 0)
        raw_field
    else
        (self.anon_field_names_by_id.get(fdecl_id_early) orelse "anon_0");
    const is_arrow = ClangAst.getBool(node, "isArrow");

    if (inner.len > 0) {
        // Lifted `std::map` / `std::unordered_map` range-for entry (`kv.first` / `kv.second`)
        // and `map.find(k)` optional iterator (`it->first` / `it->second`):
        // map directly onto Zig `HashMap.Entry` `.key_ptr.*` / `.value_ptr.*`!
        if (std.mem.eql(u8, field, "first") or std.mem.eql(u8, field, "second")) {
            const entry_u = AstUtils.unwrapCastsAndParens(inner[0]);
            const zig_slot: []const u8 = if (std.mem.eql(u8, field, "first")) "key_ptr.*" else "value_ptr.*";
            if (std.mem.eql(u8, ClangAst.getKind(entry_u), "DeclRefExpr")) {
                if (ClangAst.getRefDecl(entry_u)) |rd| {
                    const rid = ClangAst.getId(rd);
                    if (self.map_entry_var_ids.contains(rid)) {
                        try emitDeclRef(self, entry_u, false);
                        try self.print(".{s}", .{zig_slot});
                        return;
                    }
                    if (self.map_opt_entry_var_ids.contains(rid)) {
                        try emitDeclRef(self, entry_u, false);
                        try self.print(".?.{s}", .{zig_slot});
                        return;
                    }
                }
            } else if (AstUtils.isMapOptEntryExpr(self, inner[0])) {
                try emitExpr(self, inner[0]);
                try self.print(".?.{s}", .{zig_slot});
                return;
            } else if (std.mem.eql(u8, ClangAst.getKind(entry_u), "CXXOperatorCallExpr")) {
                // `it->first` / `it->second` and `(*it).first` / `(*it).second` on a lifted
                // `std::map` iterator (`zest_map.Iter(K, V)`): lower directly to
                // `it.keyPtr().*` / `it.valPtr().*` so reads always reflect live HashMap
                // mutations and writes target the live entry in place!
                const op_in = ClangAst.getInner(entry_u);
                const op_nm = if (op_in.len >= 1) (AstUtils.findCalleeName(op_in[0]) orelse "") else "";
                if (op_in.len >= 2 and (std.mem.eql(u8, op_nm, "operator->") or std.mem.eql(u8, op_nm, "operator*"))) {
                    const it_qt = ClangAst.getQualType(op_in[1]);
                    const it_dqt = ClangAst.getDesugaredQualType(op_in[1]);
                    if (Types.extractStlMapIterKeyValueTypes(it_qt) != null or Types.extractStlMapIterKeyValueTypes(it_dqt) != null) {
                        const ptr_method: []const u8 = if (std.mem.eql(u8, field, "first")) "keyPtr()" else "valPtr()";
                        try emitExpr(self, op_in[1]);
                        try self.print(".{s}.*", .{ptr_method});
                        return;
                    }
                }
            }
        }

        // Demand-driven external struct field collection: if `inner[0]` (or its
        // unwrapped derived receiver before `UncheckedDerivedToBase` cast!) is a
        // skipped-header external type, upgrade it from `opaque {}` -> `extern struct { ... }`
        // and record `field` on the concrete derived receiver (so inherited fields work!).
        const fdecl_id = ClangAst.getReferencedMemberDeclId(node) orelse "";
        const unwrapped_recv = AstUtils.unwrapCastsAndParens(inner[0]);
        const u_recv_qt = ClangAst.getQualType(unwrapped_recv);
        const u_recv_dqt = ClangAst.getDesugaredQualType(unwrapped_recv);
        var ext_recorded_on_derived = false;
        if (try ExternalDecls.resolveExternalRecordKey(self, u_recv_qt, u_recv_dqt)) |rec_key| {
            ext_recorded_on_derived = true;
            _ = try ExternalDecls.recordDemandedExtMember(self, rec_key, .{
                .name = field,
                .kind = .field,
                .decl_id = fdecl_id,
                .qual_type = ClangAst.getQualType(node),
                .desugared_qual_type = ClangAst.getDesugaredQualType(node),
            });
        } else if (AstUtils.unwrapToDerivedToBase(inner[0])) |d2b| {
            const d2b_in = ClangAst.getInner(d2b);
            const ext_term = if (d2b_in.len > 0)
                findConcreteBaseTerminalName(self, ClangAst.getQualType(d2b_in[0]), ClangAst.getQualType(d2b))
            else
                null;
            const ext_key_opt = if (ext_term) |et|
                try ExternalDecls.resolveExternalRecordKey(self, et, "")
            else
                try ExternalDecls.resolveExternalRecordKey(self, ClangAst.getQualType(inner[0]), ClangAst.getDesugaredQualType(inner[0]));
            if (ext_key_opt) |rec_key| {
                _ = try ExternalDecls.recordDemandedExtMember(self, rec_key, .{
                    .name = field,
                    .kind = .field,
                    .decl_id = fdecl_id,
                    .qual_type = ClangAst.getQualType(node),
                    .desugared_qual_type = ClangAst.getDesugaredQualType(node),
                });
            }
        } else {
            const recv_qt = ClangAst.getQualType(inner[0]);
            const recv_dqt = ClangAst.getDesugaredQualType(inner[0]);
            if (try ExternalDecls.resolveExternalRecordKey(self, recv_qt, recv_dqt)) |rec_key| {
                _ = try ExternalDecls.recordDemandedExtMember(self, rec_key, .{
                    .name = field,
                    .kind = .field,
                    .decl_id = fdecl_id,
                    .qual_type = ClangAst.getQualType(node),
                    .desugared_qual_type = ClangAst.getDesugaredQualType(node),
                });
            }
        }

        const ref_deref_suffix: []const u8 = if (deref_ref_field and fdecl_id.len > 0 and self.ref_field_ids.contains(fdecl_id)) ".*" else "";

        // Preserve concrete `DerivedToBase` / `UncheckedDerivedToBase` field
        // routing (`this->x` -> `self.base.x`, `d.x` -> `d.base.x`) before
        // `unwrapCastsAndParens` would strip the cast away.
        if (try tryEmitConcreteBaseMemberReceiver(self, inner[0], is_arrow)) {
            try self.print(".{s}{s}", .{ try Types.escapeZigIdent(self.arena, field), ref_deref_suffix });
            return;
        }

        const base = AstUtils.unwrapCastsAndParens(inner[0]);
        const base_kind = ClangAst.getKind(base);

        if (std.mem.eql(u8, base_kind, "CXXThisExpr")) {
            if (!self.in_constructor and self.in_const_method and fdecl_id.len > 0 and self.mutable_field_ids.contains(fdecl_id)) {
                try self.write("@constCast(");
                try emitThisExpr(self);
                try self.write(")");
            } else {
                try emitThisExpr(self);
            }
            try self.print(".{s}{s}", .{ try Types.escapeZigIdent(self.arena, field), ref_deref_suffix });
            return;
        }

        // When accessing a field on a C++ reference (`const Vec2& other; other.x`),
        // Zig auto-derefs `*const Vec2` on `.x` — emit `other.x` without `.*`!
        // Only for `.` access (`!is_arrow`): a reference to a pointer (`Node* const& p; p->x`)
        // still needs `.?` before `.x`!
        if (!is_arrow and std.mem.eql(u8, base_kind, "DeclRefExpr")) {
            if (ClangAst.getRefDecl(base)) |rd| {
                if (self.ref_var_ids.contains(ClangAst.getId(rd))) {
                    try emitDeclRef(self, base, false);
                    try self.print(".{s}{s}", .{ try Types.escapeZigIdent(self.arena, field), ref_deref_suffix });
                    return;
                }
            }
        }

        // When an inherited field was recorded on the derived external receiver
        // (`ExtReadStream`) and no concrete `.base` chain exists, emit the
        // derived receiver directly instead of casting it to the empty external base!
        const eff_recv = if (ext_recorded_on_derived) blk_er: {
            if (AstUtils.unwrapToDerivedToBase(inner[0])) |d2b| {
                const d2b_in = ClangAst.getInner(d2b);
                if (d2b_in.len > 0) break :blk_er d2b_in[0];
            }
            break :blk_er inner[0];
        } else inner[0];

        if (is_arrow and AstUtils.isFixedArrayDecayExpr(eff_recv)) {
            const arr_base = AstUtils.unwrapArrayToPointerDecay(eff_recv);
            try emitExpr(self, arr_base);
            try self.print("[0].{s}{s}", .{ try Types.escapeZigIdent(self.arena, field), ref_deref_suffix });
        } else {
            try emitExpr(self, eff_recv);
            if (is_arrow) {
                const is_opt = AstUtils.exprProducesOptionalPtr(self, eff_recv);
                const is_many = AstUtils.isExprIndexedPtr(self, eff_recv) and !AstUtils.isNewArrayExpr(self, eff_recv);
                if (is_opt) try self.write(".?");
                if (is_many) try self.write("[0]");
                try self.print(".{s}{s}", .{ try Types.escapeZigIdent(self.arena, field), ref_deref_suffix });
            } else {
                try self.print(".{s}{s}", .{ try Types.escapeZigIdent(self.arena, field), ref_deref_suffix });
            }
        }
        return;
    }
    try self.write(try Types.escapeZigIdent(self.arena, field));
}

/// Emits a sliceable target (`[]T`, `[N]T`, `[*]T`, or `[*]const T`) for typed
/// `@memcpy`/`@memmove`/`@memset`, preserving `const` on read-only pointees
/// and unwrapping nullable indexed pointers without losing array semantics.
pub fn emitSliceTarget(self: *CppTranslator, expr: std.json.Value) anyerror!void {
    if (AstUtils.extractBeginEndTarget(expr)) |be| {
        try emitContainerBeginEndPtr(self, be.target, be.is_end);
        return;
    }
    if (AstUtils.isFixedArrayDecayExpr(expr)) {
        try emitExpr(self, AstUtils.unwrapArrayToPointerDecay(expr));
        return;
    }
    if (AstUtils.isNewArrayExpr(self, expr)) {
        try emitExpr(self, expr);
        return;
    }
    const u_expr = AstUtils.unwrapArrayToPointerDecay(expr);
    const u_kind = ClangAst.getKind(u_expr);
    if (AstUtils.isStringLiteralExpr(expr)) {
        // Wide string literals lower to prefix `&[_:0]i32{...}`, which must be
        // parenthesized so postfix `[0..len]` binds to the pointer, not the array.
        // Check both `u_expr` (which unwraps transparent explicit casts like
        // `static_cast<const wchar_t*>(L"hello")`) and `unwrapCastsAndParens(u_expr)`.
        const is_wide_lit = AstUtils.isWideStringLiteral(u_expr) or AstUtils.isWideStringLiteral(AstUtils.unwrapCastsAndParens(u_expr));
        if (is_wide_lit) try self.write("(");
        try emitExpr(self, expr);
        if (is_wide_lit) try self.write(")");
        return;
    }
    // Lifted STL `.c_str()` / `.data()` and pointer arithmetic (`dst + 1`, `cp + 1`)
    // already emit non-optional Zig multi/sentinel pointers (`[*:0]const T` / `[*]T`),
    // so slice them directly without a redundant `@ptrCast` (which can also
    // see libc++'s un-desugared `const value_type *` typedef). Parenthesize
    // `BinaryOperator` so every `[0..len]` caller (`@memcpy`, `@memset`, views)
    // slices `(dst + 1)[0..n]` rather than `dst + 1[0..n]`.
    if (AstUtils.isPtrArithExpr(expr)) {
        try self.write("(");
        try emitExpr(self, u_expr);
        try self.write(")");
        return;
    }
    if (std.mem.eql(u8, u_kind, "CXXMemberCallExpr")) {
        const u_in = ClangAst.getInner(u_expr);
        if (u_in.len >= 1 and std.mem.eql(u8, ClangAst.getKind(u_in[0]), "MemberExpr")) {
            const mname = ClangAst.getStr(u_in[0], "name") orelse "";
            const m_in = ClangAst.getInner(u_in[0]);
            if (m_in.len > 0 and (AstUtils.isStlVectorExpr(self, m_in[0]) or AstUtils.isStlLiftedExpr(self, m_in[0])) and
                (std.mem.eql(u8, mname, "c_str") or std.mem.eql(u8, mname, "data")))
            {
                try emitExpr(self, u_expr);
                return;
            }
        }
    }
    if (AstUtils.isExprIndexedPtr(self, expr)) {
        try emitExpr(self, expr);
        if (AstUtils.exprProducesOptionalPtr(self, expr)) try self.write(".?");
        return;
    }
    const raw_qt = ClangAst.getQualType(expr);
    const raw_dqt = ClangAst.getDesugaredQualType(expr);
    // Prefer `desugaredQualType` so libc++ typedef returns like `const value_type *`
    // (from `std::string::c_str()` / `std::wstring::c_str()`) resolve to `u8` / `i32`.
    const qt = if (raw_dqt.len > 0) raw_dqt else raw_qt;
    const elem_ty = try Types.translateElementOrPointeeType(self, qt);
    const needs_align = !std.mem.eql(u8, elem_ty, "anyopaque");
    if (Types.isConstPointee(qt)) {
        try self.print("@as([*]const {s}, @ptrCast(", .{elem_ty});
    } else {
        try self.print("@as([*]{s}, @ptrCast(", .{elem_ty});
    }
    if (needs_align) try self.write("@alignCast(");
    try emitRawPtrNonNull(self, expr);
    if (needs_align) try self.write(")");
    try self.write("))");
}

/// Emits a guaranteed non-null raw pointer for `@ptrCast` / `std.mem.len`:
/// extracts `.ptr` from `new[]` slices, takes `&arr` for fixed-size C arrays,
/// preserves string literals directly, and unwraps optional pointers via `.?`
/// only when `exprProducesOptionalPtr` confirms the emitted Zig type is optional.
pub fn emitRawPtrNonNull(self: *CppTranslator, expr: std.json.Value) anyerror!void {
    if (AstUtils.isNewArrayExpr(self, expr)) {
        try emitExpr(self, expr);
        try self.write(".ptr");
        return;
    }
    if (AstUtils.isStringLiteralExpr(expr)) {
        try emitExpr(self, expr);
        return;
    }
    if (AstUtils.isFixedArrayDecayExpr(expr)) {
        try self.write("&");
        try emitExpr(self, AstUtils.unwrapArrayToPointerDecay(expr));
        return;
    }
    try emitExpr(self, expr);
    if (AstUtils.exprProducesOptionalPtr(self, expr)) {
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
pub fn emitArgForRef(self: *CppTranslator, raw_arg: std.json.Value) !void {
    const arg = if (std.mem.eql(u8, ClangAst.getKind(raw_arg), "CXXDefaultArgExpr") and ClangAst.getInner(raw_arg).len > 0)
        ClangAst.getInner(raw_arg)[0]
    else
        raw_arg;
    // Concrete Derived -> Base reference argument (`const Base& b = d` -> `&d.base`):
    // handle BEFORE `unwrapCastsAndParens` strips the `DerivedToBase` cast!
    if (AstUtils.unwrapToDerivedToBase(arg)) |d2b| {
        const d2b_in = ClangAst.getInner(d2b);
        if (d2b_in.len > 0) {
            const src_qt = ClangAst.getQualType(d2b_in[0]);
            const dst_qt = ClangAst.getQualType(d2b);
            if (try findConcreteBaseFieldChain(self, src_qt, dst_qt)) |chain| {
                try self.write("&");
                try emitConcreteDerivedToBase(self, d2b_in[0], src_qt, dst_qt, chain);
                return;
            }
        }
    }
    const unwrapped = AstUtils.unwrapCastsAndParens(arg);
    // Passing `*this` to a `const T&` / `T&` parameter inside a method: emit `self` directly.
    if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "UnaryOperator") and
        std.mem.eql(u8, ClangAst.getStr(unwrapped, "opcode") orelse "", "*"))
    {
        const u_in = ClangAst.getInner(unwrapped);
        if (u_in.len == 1 and std.mem.eql(u8, ClangAst.getKind(AstUtils.unwrapCastsAndParens(u_in[0])), "CXXThisExpr")) {
            if (self.in_ctor_body and self.captured_this_field == null) try self.write("&");
            try emitThisExpr(self);
            return;
        }
    }
    if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr")) {
        if (ClangAst.getRefDecl(unwrapped)) |rd| {
            if (self.ref_var_ids.contains(ClangAst.getId(rd))) {
                try emitDeclRef(self, unwrapped, false);
                return;
            }
        }
    }
    if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "MemberExpr")) {
        const fdecl_id = ClangAst.getReferencedMemberDeclId(unwrapped) orelse "";
        if (fdecl_id.len > 0 and self.ref_field_ids.contains(fdecl_id)) {
            try emitMemberExprEx(self, unwrapped, false);
            return;
        }
    }
    if (AstUtils.isComptimeIntExpr(unwrapped) or AstUtils.isComptimeFloatExpr(unwrapped)) {
        const arg_qt = ClangAst.getQualType(arg);
        const arg_dqt = ClangAst.getDesugaredQualType(arg);
        const raw_ty = try Types.translateType(self, arg_qt, false);
        const concrete_ty = if (Types.isNumericZigType(raw_ty)) raw_ty else try Types.translateType(self, arg_dqt, false);
        if (Types.isNumericZigType(concrete_ty)) {
            try self.print("&@as({s}, ", .{concrete_ty});
            try emitExpr(self, unwrapped);
            try self.write(")");
            return;
        }
    }
    try self.write("&");
    try emitExpr(self, unwrapped);
}

pub fn emitIndexExpr(self: *CppTranslator, idx_node: std.json.Value) !void {
    const qt = ClangAst.getQualType(idx_node);
    const dqt = ClangAst.getDesugaredQualType(idx_node);
    const zig_ty = try Types.translateType(self, dqt, false);
    const clean_e = Types.stripTypeQualifiers(dqt);
    const is_enum_idx = self.enum_underlying_types.contains(zig_ty) or
        self.enum_underlying_types.contains(clean_e) or
        self.enum_underlying_types.contains(Types.stripTypeQualifiers(qt)) or
        self.enum_underlying_types.contains(Types.bareNameAfterColons(clean_e));
    if (is_enum_idx) {
        try self.write("@as(usize, @intCast(@intFromEnum(");
        try emitExpr(self, idx_node);
        try self.write(")))");
    } else if (std.mem.eql(u8, zig_ty, "usize") or AstUtils.isNumericLiteral(AstUtils.unwrapCastsAndParens(idx_node))) {
        try emitExpr(self, idx_node);
    } else {
        try self.write("@as(usize, @intCast(");
        try emitExpr(self, idx_node);
        try self.write("))");
    }
}

fn emitBinaryOp(self: *CppTranslator, node: std.json.Value) anyerror!void {
    const inner = ClangAst.getInner(node);
    if (inner.len < 2) return;
    const op = ClangAst.getStr(node, "opcode") orelse return;
    const kind = ClangAst.getKind(node);
    const res_dqt = ClangAst.getDesugaredQualType(node);
    const res_zig = try Types.translateType(self, res_dqt, false);
    const is_unsigned = Types.isUnsignedIntZigType(res_zig);

    if (std.mem.eql(u8, op, "->*") or std.mem.eql(u8, op, ".*")) {
        // Standalone pointer-to-member access outside a direct `CallExpr`:
        // emit a valid Zig block discarding `obj` and yielding `pm` rather
        // than emitting invalid Zig `->*` syntax.
        const lbl = try self.allocBlkLabel();
        try self.print("({s}: {{ _ = ", .{lbl});
        try emitExpr(self, inner[0]);
        try self.print("; break :{s} ", .{lbl});
        try emitExpr(self, inner[1]);
        try self.write("; })");
        return;
    }
    if ((std.mem.eql(u8, op, "==") or std.mem.eql(u8, op, "!=")) and
        (AstUtils.isStringLiteralExpr(inner[0]) or AstUtils.isStringLiteralExpr(inner[1])))
    {
        // In C++, built-in `BinaryOperator` `==`/`!=` with a string literal is
        // pointer identity comparison (`nullptr == ""` MUST be `false`, and
        // unindexed `?*const u8` must never hit `zest_str.asBytes` `@compileError`).
        // Only rewrite to `std.mem.eql` when an operand is actually a Zig
        // slice/string type; otherwise compare as nullable opaque pointers so
        // Zig never rejects `p == "foo"` as `cannot compare strings with ==`.
        const is_wide = AstUtils.isWideStringLiteral(AstUtils.unwrapCastsAndParens(inner[0])) or
            AstUtils.isWideStringLiteral(AstUtils.unwrapCastsAndParens(inner[1])) or
            AstUtils.isStlWStringExpr(self, inner[0]) or AstUtils.isStlWStringExpr(self, inner[1]);
        const is_slice_cmp = AstUtils.isStlStringExpr(self, inner[0]) or AstUtils.isStlStringExpr(self, inner[1]) or
            AstUtils.isStlWStringExpr(self, inner[0]) or AstUtils.isStlWStringExpr(self, inner[1]) or
            AstUtils.isSpanExpr(self, inner[0]) or AstUtils.isSpanExpr(self, inner[1]) or
            Types.isStringViewType(ClangAst.getQualType(inner[0])) or Types.isStringViewType(ClangAst.getQualType(inner[1])) or
            Types.isStlWStringViewType(ClangAst.getQualType(inner[0])) or Types.isStlWStringViewType(ClangAst.getQualType(inner[1]));
        if (is_slice_cmp) {
            self.uses_std = true;
            if (std.mem.eql(u8, op, "!=")) try self.write("!");
            if (is_wide) {
                self.uses_wstring_helpers = true;
                try self.print("{s}.mem.eql(i32, zest_wstr.asSlice(", .{self.std_alias});
                try emitExpr(self, inner[0]);
                try self.write("), zest_wstr.asSlice(");
                try emitExpr(self, inner[1]);
                try self.write("))");
            } else {
                self.uses_string_helpers = true;
                try self.print("{s}.mem.eql(u8, ", .{self.std_alias});
                try emitStringArgAsBytes(self, inner[0]);
                try self.write(", ");
                try emitStringArgAsBytes(self, inner[1]);
                try self.write(")");
            }
        } else {
            // Direct `nullptr == ""` / `NULL == ""` cannot pass `null` into
            // `@ptrCast(...)` in Zig (`@TypeOf(null)` is not a pointer type).
            try self.write("(");
            if (AstUtils.isNullLiteralExpr(inner[0])) {
                try self.write("@as(?*const anyopaque, null)");
            } else {
                try self.write("@as(?*const anyopaque, @ptrCast(");
                try emitExpr(self, inner[0]);
                try self.write("))");
            }
            try self.print(" {s} ", .{op});
            if (AstUtils.isNullLiteralExpr(inner[1])) {
                try self.write("@as(?*const anyopaque, null)");
            } else {
                try self.write("@as(?*const anyopaque, @ptrCast(");
                try emitExpr(self, inner[1]);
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
        try Stmts.emitExprStmt(self, inner[0], 0);
        const rhs_u = AstUtils.unwrapStmtExpr(inner[1]);
        const rhs_k = ClangAst.getKind(rhs_u);
        // Only split compound-assign RHS into `<assign>; break :blk <lhs>;` when
        // `emitExpr(rhs_u)` actually emits a Zig assignment statement; value-returning
        // block lowerings (`bool |= / &= / ^=`) fall through to `break :blk <expr>;`
        // so LHS is evaluated once and the returned `bool` is not discarded!
        if (std.mem.eql(u8, rhs_k, "CompoundAssignOperator") and Stmts.willEmitZigAssignment(self, rhs_u)) {
            const rhs_in = ClangAst.getInner(rhs_u);
            try emitExpr(self, rhs_u);
            try self.print("; break :{s} ", .{lbl});
            if (rhs_in.len >= 1) try emitExpr(self, rhs_in[0]) else try self.write("{}");
            try self.write("; })");
            return;
        }
        if (std.mem.eql(u8, res_dqt, "void")) {
            try Stmts.emitExprStmt(self, inner[1], 0);
            try self.print("break :{s}; }})", .{lbl});
            return;
        }
        try self.print("break :{s} ", .{lbl});
        try emitExpr(self, inner[1]);
        try self.write("; })");
        return;
    }
    if (std.mem.eql(u8, op, "=")) {
        // Assignment nested inside an expression (e.g. `while ((x = f()) != 0)`).
        const lbl = try self.allocBlkLabel();
        try self.print("{s}: {{ ", .{lbl});
        try emitExpr(self, inner[0]);
        try self.write(" = ");
        try emitExpr(self, inner[1]);
        try self.print("; break :{s} ", .{lbl});
        try emitExpr(self, inner[0]);
        try self.write("; }");
        return;
    }
    if (std.mem.eql(u8, op, "&&")) {
        try Stmts.emitBoolExpr(self, inner[0]);
        try self.write(" and ");
        try Stmts.emitBoolExpr(self, inner[1]);
        return;
    }
    if (std.mem.eql(u8, op, "||")) {
        try Stmts.emitBoolExpr(self, inner[0]);
        try self.write(" or ");
        try Stmts.emitBoolExpr(self, inner[1]);
        return;
    }
    if (std.mem.eql(u8, op, "/")) {
        if (Types.isSignedIntZigType(res_zig)) {
            try self.write("@divTrunc(");
            try emitExpr(self, inner[0]);
            try self.write(", ");
            try emitExpr(self, inner[1]);
            try self.write(")");
            return;
        }
        const lhs_qt_d = Types.stripTypeQualifiers(ClangAst.getQualType(AstUtils.unwrapCastsAndParens(inner[0])));
        const rhs_qt_d = Types.stripTypeQualifiers(ClangAst.getQualType(AstUtils.unwrapCastsAndParens(inner[1])));
        if (self.known_template_param_names.contains(lhs_qt_d) or
            self.known_template_param_names.contains(rhs_qt_d) or
            std.mem.startsWith(u8, lhs_qt_d, "type-parameter-") or
            std.mem.startsWith(u8, rhs_qt_d, "type-parameter-") or
            std.mem.eql(u8, res_dqt, "<dependent type>"))
        {
            try emitDependentDiv(self, inner[0], inner[1]);
            return;
        }
    }
    if (std.mem.eql(u8, op, "%")) {
        if (Types.isSignedIntZigType(res_zig)) {
            try self.write("@rem(");
            try emitExpr(self, inner[0]);
            try self.write(", ");
            try emitExpr(self, inner[1]);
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
        if (AstUtils.isComptimeIntExpr(inner[0]) and Types.zigIntInfo(res_zig) != null) {
            try self.print("@as({s}, ", .{res_zig});
            try emitExpr(self, inner[0]);
            try self.write(")");
        } else {
            try emitExpr(self, inner[0]);
        }
        try self.print(" {s} ", .{op});
        // Only plain integer literals stay untyped `comptime_int`; compound
        // literal expressions (`32u - 5u`, `1 << 2`) now emit concrete Zig
        // types (`u32`/`i32`) and require `@intCast(...)` on shift RHS.
        if (AstUtils.isPlainIntLiteralExpr(inner[1])) {
            try emitExpr(self, inner[1]);
        } else {
            try self.write("@intCast(");
            try emitExpr(self, inner[1]);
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
            try Types.translateType(self, comp_dqt, false)
        else
            try Types.translateType(self, rhs_dqt, false);
        const needs_widen = Types.zigIntInfo(res_zig) != null and Types.zigIntInfo(calc_zig) != null and !std.mem.eql(u8, res_zig, calc_zig);
        const needs_signed_fn = Types.isSignedIntZigType(calc_zig);
        if (needs_widen or needs_signed_fn) {
            const is_div = std.mem.eql(u8, op, "/=");
            if (AstUtils.isTrivialExpr(inner[0])) {
                try emitExpr(self, inner[0]);
                try self.write(" = ");
                try emitCompoundDivRemRhs(self, inner[0], inner[1], res_zig, calc_zig, is_div, false);
            } else {
                const lbl = try self.allocBlkLabel();
                try self.print("({s}: {{ const _lhs = &(", .{lbl});
                try emitExpr(self, inner[0]);
                try self.write("); _lhs.* = ");
                try emitCompoundDivRemRhs(self, inner[0], inner[1], res_zig, calc_zig, is_div, true);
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

    // CompoundAssignOperator `+=` / `-=` on a pointer (`outptr += numchars`,
    // `pLine += nStride`, `dest_scan += y_step`):
    // Zig pointer arithmetic requires `usize` offsets and traps on `@intCast`
    // of negative signed strides. Branch on `_off >= 0` vs `@abs(_off)` for
    // signed offsets, and bind `_lhs = &lhs` once so optional LHS expressions
    // with side effects (`nextSlot() += neg`) are NEVER evaluated twice!
    if (std.mem.eql(u8, kind, "CompoundAssignOperator") and
        (std.mem.eql(u8, op, "+=") or std.mem.eql(u8, op, "-=")) and
        Types.isPointerType(res_dqt))
    {
        const lhs_is_opt = AstUtils.exprProducesOptionalPtr(self, inner[0]);
        const lhs_is_single = !AstUtils.isExprIndexedPtr(self, inner[0]) and !Types.isConstCharPtrType(res_dqt) and !Types.isConstWCharPtrType(res_dqt);
        const rhs_dqt = ClangAst.getDesugaredQualType(inner[1]);
        const rhs_zig = try Types.translateType(self, rhs_dqt, false);
        const is_signed_off = Types.isSignedIntZigType(rhs_zig) and !AstUtils.isPlainIntLiteralExpr(inner[1]);
        const is_sub = std.mem.eql(u8, op, "-=");
        if (is_signed_off or lhs_is_opt or lhs_is_single) {
            const seq = self.next_blk_id;
            const lbl = try self.allocBlkLabel();
            const pos_op: []const u8 = if (is_sub) "-" else "+";
            const neg_op: []const u8 = if (is_sub) "+" else "-";
            const raw_many_ty = if (lhs_is_single) try Types.translateType(self, res_dqt, true) else "";
            const many_ty = if (std.mem.startsWith(u8, raw_many_ty, "?")) raw_many_ty[1..] else raw_many_ty;
            try self.print("({s}: {{ const _lhs_{d} = &(", .{ lbl, seq });
            try emitExpr(self, inner[0]);
            try self.write("); ");
            if (is_signed_off) {
                try self.print("const _off_{d}: isize = @intCast(", .{seq});
                try emitExpr(self, inner[1]);
                if (lhs_is_single) {
                    const unwrap_s: []const u8 = if (lhs_is_opt) ".?" else "";
                    try self.print("); const _mp_{d}: {s} = @ptrCast(_lhs_{d}.*{s}); _lhs_{d}.* = @ptrCast(if (_off_{d} >= 0) _mp_{d} {s} @as(usize, @intCast(_off_{d})) else _mp_{d} {s} @as(usize, @abs(_off_{d}))); break :{s}; }})", .{
                        seq, many_ty, seq, unwrap_s, seq, seq, seq, pos_op, seq, seq, neg_op, seq, lbl,
                    });
                } else if (lhs_is_opt) {
                    try self.print("); _lhs_{d}.* = if (_off_{d} >= 0) _lhs_{d}.*.? {s} @as(usize, @intCast(_off_{d})) else _lhs_{d}.*.? {s} @as(usize, @abs(_off_{d})); break :{s}; }})", .{
                        seq, seq, seq, pos_op, seq, seq, neg_op, seq, lbl,
                    });
                } else {
                    try self.print("); if (_off_{d} >= 0) _lhs_{d}.* {s}= @as(usize, @intCast(_off_{d})) else _lhs_{d}.* {s}= @as(usize, @abs(_off_{d})); break :{s}; }})", .{
                        seq, seq, pos_op, seq, seq, neg_op, seq, lbl,
                    });
                }
            } else if (lhs_is_single) {
                const unwrap_s: []const u8 = if (lhs_is_opt) ".?" else "";
                try self.print("const _mp_{d}: {s} = @ptrCast(_lhs_{d}.*{s}); _lhs_{d}.* = @ptrCast(_mp_{d} {s} ", .{ seq, many_ty, seq, unwrap_s, seq, seq, pos_op });
                try emitIndexExpr(self, inner[1]);
                try self.print("); break :{s}; }})", .{lbl});
            } else {
                // Unsigned or non-negative literal offset on optional LHS (single-eval via `_lhs`).
                try self.print("_lhs_{d}.* = _lhs_{d}.*.? {s} ", .{ seq, seq, pos_op });
                try emitIndexExpr(self, inner[1]);
                try self.print("; break :{s}; }})", .{lbl});
            }
        } else {
            try emitExpr(self, inner[0]);
            try self.print(" {s} ", .{op});
            try emitIndexExpr(self, inner[1]);
        }
        return;
    }

    // C++ allows bitwise compound-assign on `bool` (`flag |= cond;` / `flag &= cond;` /
    // `flag ^= cond;`), which NEVER short-circuits RHS, evaluates LHS exactly once,
    // and returns the updated `bool` lvalue. Bind `_lhs = &(lhs)` and `_rhs: bool = (rhs)`
    // in a labeled block so side effects and comparison RHS (`flag ^= (a == b)`) work!
    if (std.mem.eql(u8, kind, "CompoundAssignOperator") and
        std.mem.eql(u8, res_zig, "bool") and
        (std.mem.eql(u8, op, "|=") or std.mem.eql(u8, op, "&=") or std.mem.eql(u8, op, "^=")))
    {
        const seq = self.next_blk_id;
        const lbl = try self.allocBlkLabel();
        const bool_op: []const u8 = if (std.mem.eql(u8, op, "|="))
            "or"
        else if (std.mem.eql(u8, op, "&="))
            "and"
        else
            "!=";
        try self.print("({s}: {{ const _lhs_{d} = &(", .{ lbl, seq });
        try emitExpr(self, inner[0]);
        try self.print("); const _rhs_{d}: bool = (", .{seq});
        try Stmts.emitBoolExpr(self, inner[1]);
        try self.print("); _lhs_{d}.* = _lhs_{d}.* {s} _rhs_{d}; break :{s} _lhs_{d}.*; }})", .{
            seq, seq, bool_op, seq, lbl, seq,
        });
        return;
    }

    // CompoundAssignOperator where C++ promoted LHS to a wider/different type
    // for modulo-2^N commuting ops (`+`, `-`, `*`, `&`, `|`, `^`):
    // e.g. `u32 += usize` (`context->total[0] += data.size() << 3;`) or `u8 ^= i32`.
    if (std.mem.eql(u8, kind, "CompoundAssignOperator") and !AstUtils.isPlainIntLiteralExpr(inner[1])) {
        const rhs_dqt = ClangAst.getDesugaredQualType(inner[1]);
        const rhs_zig = try Types.translateType(self, rhs_dqt, false);
        if (Types.zigIntInfo(res_zig) != null and Types.zigIntInfo(rhs_zig) != null and !std.mem.eql(u8, res_zig, rhs_zig)) {
            try emitExpr(self, inner[0]);
            try self.print(" {s} ", .{zig_op});
            try emitIntConvert(self, inner[1], rhs_zig, res_zig);
            return;
        }
        if (std.mem.eql(u8, rhs_zig, "bool") and Types.zigIntInfo(res_zig) != null) {
            try emitExpr(self, inner[0]);
            try self.print(" {s} @as({s}, @intFromBool(", .{ zig_op, res_zig });
            try emitExpr(self, inner[1]);
            try self.write("))");
            return;
        }
        // Float compound-assignment widening/narrowing (`float += double` -> `@as(f32, @floatCast(...))`).
        if (Types.isFloatZigType(res_zig) and Types.isFloatZigType(rhs_zig) and !std.mem.eql(u8, res_zig, rhs_zig)) {
            try emitExpr(self, inner[0]);
            try self.print(" {s} @as({s}, @floatCast(", .{ zig_op, res_zig });
            try emitExpr(self, inner[1]);
            try self.write("))");
            return;
        }
    }

    // Pointer equality against C integer zero literal (`ptr != 0` / `ptr == 0` -> `ptr != null`)
    // or across single-item vs many-item pointers (`?*const T` vs `[*]const T`, e.g.
    // `std::find(begin, end, x) != end` where `result` is `?*const T` and `end` is `[*]const T`).
    if (std.mem.eql(u8, kind, "BinaryOperator") and
        (std.mem.eql(u8, op, "==") or std.mem.eql(u8, op, "!=")))
    {
        const l_dqt = ClangAst.getDesugaredQualType(inner[0]);
        const r_dqt = ClangAst.getDesugaredQualType(inner[1]);
        if (Types.isPointerType(l_dqt) and AstUtils.isZeroIntLiteralExpr(inner[1])) {
            try emitExpr(self, inner[0]);
            try self.print(" {s} null", .{op});
            return;
        }
        if (Types.isPointerType(r_dqt) and AstUtils.isZeroIntLiteralExpr(inner[0])) {
            try self.print("null {s} ", .{op});
            try emitExpr(self, inner[1]);
            return;
        }
        if (Types.isPointerType(l_dqt) and Types.isPointerType(r_dqt) and
            !AstUtils.isNullLiteralExpr(inner[0]) and !AstUtils.isNullLiteralExpr(inner[1]))
        {
            const l_many = AstUtils.isExprIndexedPtr(self, inner[0]) or AstUtils.isPtrArithExpr(inner[0]) or AstUtils.isFixedArrayDecayExpr(inner[0]) or AstUtils.isStdBeginEndCall(inner[0]);
            const r_many = AstUtils.isExprIndexedPtr(self, inner[1]) or AstUtils.isPtrArithExpr(inner[1]) or AstUtils.isFixedArrayDecayExpr(inner[1]) or AstUtils.isStdBeginEndCall(inner[1]);
            if (l_many != r_many) {
                try self.write("(@as(?*const anyopaque, @ptrCast(");
                try emitExpr(self, inner[0]);
                try self.print(")) {s} @as(?*const anyopaque, @ptrCast(", .{op});
                try emitExpr(self, inner[1]);
                try self.write(")))");
                return;
            }
        }
    }

    // Pointer relational comparison (`p1 < p2`, `p1 >= p2`, etc.):
    // Zig forbids ordering operators directly on pointers (`*T`, `[*]T`, `[*:0]T`, `?*T`),
    // so compare their integer addresses via `@intFromPtr(...)` (handling `null` as `0`).
    if (std.mem.eql(u8, kind, "BinaryOperator") and
        (std.mem.eql(u8, op, "<") or std.mem.eql(u8, op, "<=") or
            std.mem.eql(u8, op, ">") or std.mem.eql(u8, op, ">=")))
    {
        const l_dqt = ClangAst.getDesugaredQualType(inner[0]);
        const r_dqt = ClangAst.getDesugaredQualType(inner[1]);
        if (Types.isPointerType(l_dqt) or Types.isPointerType(r_dqt)) {
            if (AstUtils.isNullLiteralExpr(inner[0])) {
                try self.write("@as(usize, 0)");
            } else {
                try self.write("@intFromPtr(");
                try emitExpr(self, inner[0]);
                if (AstUtils.isNewArrayExpr(self, inner[0])) try self.write(".ptr");
                try self.write(")");
            }
            try self.print(" {s} ", .{op});
            if (AstUtils.isNullLiteralExpr(inner[1])) {
                try self.write("@as(usize, 0)");
            } else {
                try self.write("@intFromPtr(");
                try emitExpr(self, inner[1]);
                if (AstUtils.isNewArrayExpr(self, inner[1])) try self.write(".ptr");
                try self.write(")");
            }
            return;
        }
    }

    // Pointer subtraction `p1 - p2` (including optional pointers `?[*:0]const i32`):
    // Zig forbids subtracting two optional pointers (`invalid operands: 'optional' and 'optional'`)
    // and requires explicit element-stride division via `@intFromPtr`.
    // Omit `@divExact` on `anyopaque` / opaque external pointees (where `@sizeOf`
    // fails Sema), and clamp `@max(1, @sizeOf(T))` so zero-sized `extern struct {}`
    // pointees never trigger division-by-zero!
    if (std.mem.eql(u8, kind, "BinaryOperator") and std.mem.eql(u8, op, "-")) {
        const l_dqt = ClangAst.getDesugaredQualType(inner[0]);
        const r_dqt = ClangAst.getDesugaredQualType(inner[1]);
        if (Types.isPointerType(l_dqt) and Types.isPointerType(r_dqt)) {
            const elem_ty = try Types.translatePointeeType(self, l_dqt);
            const clean_pointee = Types.stripPtrRefQuals(l_dqt);
            const is_opaque_elem = std.mem.eql(u8, elem_ty, "anyopaque") or
                ExternalDecls.isOpaqueExternalType(self, clean_pointee) or
                ExternalDecls.isOpaqueExternalType(self, elem_ty);
            if (is_opaque_elem) {
                try self.write("@as(isize, @bitCast(@intFromPtr(");
                try emitExpr(self, inner[0]);
                if (AstUtils.isNewArrayExpr(self, inner[0])) try self.write(".ptr");
                try self.write(") -% @intFromPtr(");
                try emitExpr(self, inner[1]);
                if (AstUtils.isNewArrayExpr(self, inner[1])) try self.write(".ptr");
                try self.write(")))");
            } else {
                try self.write("@divExact(@as(isize, @bitCast(@intFromPtr(");
                try emitExpr(self, inner[0]);
                if (AstUtils.isNewArrayExpr(self, inner[0])) try self.write(".ptr");
                try self.write(") -% @intFromPtr(");
                try emitExpr(self, inner[1]);
                if (AstUtils.isNewArrayExpr(self, inner[1])) try self.write(".ptr");
                try self.print("))), @as(isize, @intCast(@max(1, @sizeOf({s})))))", .{elem_ty});
            }
            return;
        }
    }

    // Pointer arithmetic `p + n` / `p - n` / `n + p` (optional AND non-optional,
    // single-item `*T` AND many-item `[*]T` / `[*:0]T`):
    // - Single-item pointers (`*T`, `?*T`) are coerced to `[*]T` / `[*]const T`
    //   via `emitSliceTarget` so Zig never fails with `incompatible types: '*T' and 'usize'`.
    // - Sentinel C-strings (`?[*:0]const u8/i32`) and already-indexed `[*]T` keep
    //   their exact pointer type (preserving `[*:0]` sentinel!).
    // - Signed runtime offsets branch on `_off >= 0` vs `@abs(_off)` so `p + (-1)` never traps.
    if (std.mem.eql(u8, kind, "BinaryOperator") and
        (std.mem.eql(u8, op, "+") or std.mem.eql(u8, op, "-")) and
        Types.isPointerType(res_dqt))
    {
        const l_dqt = ClangAst.getDesugaredQualType(inner[0]);
        const ptr_is_lhs = Types.isPointerType(l_dqt) or Types.isPointerType(ClangAst.getQualType(inner[0]));
        const ptr_node = if (ptr_is_lhs) inner[0] else inner[1];
        const off_node = if (ptr_is_lhs) inner[1] else inner[0];
        const ptr_u = AstUtils.unwrapArrayToPointerDecay(ptr_node);
        const ptr_u_qt = ClangAst.getQualType(ptr_u);
        const ptr_u_dqt = ClangAst.getDesugaredQualType(ptr_u);
        const is_sentinel_cstr = Types.isConstCharPtrType(ptr_u_dqt) or Types.isConstCharPtrType(ptr_u_qt) or
            Types.isConstWCharPtrType(ptr_u_dqt) or Types.isConstWCharPtrType(ptr_u_qt) or
            AstUtils.isStringLiteralExpr(ptr_node);
        const is_already_many = is_sentinel_cstr or AstUtils.isExprIndexedPtr(self, ptr_node) or
            AstUtils.isPtrArithExpr(ptr_node);
        const ptr_is_opt = AstUtils.exprProducesOptionalPtr(self, ptr_node);
        const off_dqt = ClangAst.getDesugaredQualType(off_node);
        const off_zig = try Types.translateType(self, off_dqt, false);
        const is_signed_off = Types.isSignedIntZigType(off_zig) and !AstUtils.isPlainIntLiteralExpr(off_node);

        if (is_signed_off) {
            const seq = self.next_blk_id;
            const lbl = try self.allocBlkLabel();
            const is_sub = std.mem.eql(u8, op, "-");
            const pos_op: []const u8 = if (is_sub) "-" else "+";
            const neg_op: []const u8 = if (is_sub) "+" else "-";
            try self.print("({s}: {{ const _p_{d} = ", .{ lbl, seq });
            if (is_already_many) {
                if (ptr_is_opt) try self.write("(");
                try emitExpr(self, ptr_node);
                if (ptr_is_opt) try self.write(").?");
            } else {
                try emitSliceTarget(self, ptr_node);
            }
            try self.print("; const _off_{d}: isize = @intCast(", .{seq});
            try emitExpr(self, off_node);
            try self.print("); break :{s} if (_off_{d} >= 0) _p_{d} {s} @as(usize, @intCast(_off_{d})) else _p_{d} {s} @as(usize, @abs(_off_{d})); }})", .{
                lbl, seq, seq, pos_op, seq, seq, neg_op, seq,
            });
        } else {
            if (is_already_many) {
                if (ptr_is_opt) try self.write("(");
                try emitExpr(self, ptr_node);
                if (ptr_is_opt) try self.write(").?");
            } else {
                try emitSliceTarget(self, ptr_node);
            }
            try self.print(" {s} ", .{op});
            try emitIndexExpr(self, off_node);
        }
        return;
    }

    // Mixed concrete-float (`f64`/`f32`) with a dependent template-parameter operand
    // inside a class/function template (e.g. `double(x) * pt.x`, `val[0] * scale`):
    // C++ implicitly promotes `_Tp` (which may instantiate as `i32`/`isize`/`f32`/`f64`)
    // to the concrete float type. Emit a comptime-dispatched numeric cast so Zig
    // accepts `f64 * isize` without error.
    if (std.mem.eql(u8, kind, "BinaryOperator") and
        (std.mem.eql(u8, op, "+") or std.mem.eql(u8, op, "-") or
            std.mem.eql(u8, op, "*") or std.mem.eql(u8, op, "/") or
            std.mem.eql(u8, op, "==") or std.mem.eql(u8, op, "!=") or
            std.mem.eql(u8, op, "<") or std.mem.eql(u8, op, "<=") or
            std.mem.eql(u8, op, ">") or std.mem.eql(u8, op, ">=")))
    {
        const l_qt = Types.stripTypeQualifiers(ClangAst.getQualType(inner[0]));
        const r_qt = Types.stripTypeQualifiers(ClangAst.getQualType(inner[1]));
        const l_dqt = Types.stripTypeQualifiers(ClangAst.getDesugaredQualType(inner[0]));
        const r_dqt = Types.stripTypeQualifiers(ClangAst.getDesugaredQualType(inner[1]));
        const l_float = Types.mapPrimitiveType(l_qt) orelse Types.mapPrimitiveType(l_dqt) orelse "";
        const r_float = Types.mapPrimitiveType(r_qt) orelse Types.mapPrimitiveType(r_dqt) orelse "";
        const l_is_dep = Types.isDependentOrAutoType(l_qt) or self.known_template_param_names.contains(l_qt) or
            std.mem.startsWith(u8, l_qt, "type-parameter-") or std.mem.startsWith(u8, l_dqt, "type-parameter-");
        const r_is_dep = Types.isDependentOrAutoType(r_qt) or self.known_template_param_names.contains(r_qt) or
            std.mem.startsWith(u8, r_qt, "type-parameter-") or std.mem.startsWith(u8, r_dqt, "type-parameter-");
        if ((Types.isFloatZigType(l_float) and r_is_dep) or (Types.isFloatZigType(r_float) and l_is_dep)) {
            try emitDependentBinaryOp(self, op, inner[0], inner[1]);
            return;
        }
    }

    // Zig forbids wrapping operators (`+%`, `-%`, `*%`) when BOTH operands are
    // untyped `comptime_int` (e.g. `1u + 2u`): give LHS concrete type `@as(res_zig, ...)`.
    const is_wrap_bin = is_unsigned and (std.mem.eql(u8, op, "+") or std.mem.eql(u8, op, "-") or std.mem.eql(u8, op, "*"));
    if (is_wrap_bin and AstUtils.isComptimeIntExpr(inner[0]) and AstUtils.isComptimeIntExpr(inner[1])) {
        try self.print("@as({s}, ", .{res_zig});
        try emitExpr(self, inner[0]);
        try self.write(")");
    } else {
        try emitExpr(self, inner[0]);
    }
    try self.print(" {s} ", .{zig_op});
    try emitExpr(self, inner[1]);
}

/// Emits a comptime-dispatched division for template-dependent operands,
/// supporting overloaded struct `div` methods, signed integer (`@divTrunc`),
/// unsigned integer (`/`), float (`/`), and mixed int/float/comptime_float
/// without hitting Zig's `@TypeOf(isize, f64)` or `@TypeOf(i32, comptime_float)` errors.
pub fn emitDependentDiv(self: *CppTranslator, lhs: std.json.Value, rhs: std.json.Value) anyerror!void {
    const seq = self.next_blk_id;
    const lbl = try self.allocBlkLabel();
    try self.print("({s}: {{ const _da_{d} = ", .{ lbl, seq });
    try emitExpr(self, lhs);
    try self.print("; const _db_{d} = ", .{seq});
    try emitExpr(self, rhs);
    try self.print(
        "; const _TA_{0d} = @TypeOf(_da_{0d}); const _TB_{0d} = @TypeOf(_db_{0d}); " ++
            "if (comptime @typeInfo(_TA_{0d}) == .@\"struct\" and @hasDecl(_TA_{0d}, \"div\")) {{ " ++
            "const _fi_{0d} = @typeInfo(@TypeOf(_TA_{0d}.div)).@\"fn\"; " ++
            "const _p1p_{0d} = _fi_{0d}.param_types.len >= 2 and (if (_fi_{0d}.param_types[1]) |_pt| @typeInfo(_pt) == .pointer and @typeInfo(_pt).pointer.size == .one else false); " ++
            "break :{1s} if (comptime _p1p_{0d}) _da_{0d}.div(&_db_{0d}) else _da_{0d}.div(_db_{0d}); }} " ++
            "else if (comptime @typeInfo(_TA_{0d}) == .float or @typeInfo(_TA_{0d}) == .comptime_float or @typeInfo(_TB_{0d}) == .float or @typeInfo(_TB_{0d}) == .comptime_float) {{ " ++
            "const _FT_{0d} = if (comptime @typeInfo(_TA_{0d}) == .float and @typeInfo(_TB_{0d}) == .float) @TypeOf(_da_{0d}, _db_{0d}) else if (comptime @typeInfo(_TA_{0d}) == .float) _TA_{0d} else if (comptime @typeInfo(_TB_{0d}) == .float) _TB_{0d} else f64; " ++
            "const _fa_{0d}: _FT_{0d} = if (comptime @typeInfo(_TA_{0d}) == .int or @typeInfo(_TA_{0d}) == .comptime_int) @floatFromInt(_da_{0d}) else @floatCast(_da_{0d}); " ++
            "const _fb_{0d}: _FT_{0d} = if (comptime @typeInfo(_TB_{0d}) == .int or @typeInfo(_TB_{0d}) == .comptime_int) @floatFromInt(_db_{0d}) else @floatCast(_db_{0d}); " ++
            "break :{1s} _fa_{0d} / _fb_{0d}; }} else {{ " ++
            "const _DT_{0d} = @TypeOf(_da_{0d}, _db_{0d}); break :{1s} if (@typeInfo(_DT_{0d}) == .int and @typeInfo(_DT_{0d}).int.signedness == .signed) @divTrunc(@as(_DT_{0d}, _da_{0d}), @as(_DT_{0d}, _db_{0d})) else @as(_DT_{0d}, _da_{0d}) / @as(_DT_{0d}, _db_{0d}); }} }})",
        .{ seq, lbl },
    );
}

/// Emits a comptime-dispatched unary operator (`-`, `~`, `!`, `+`) for a
/// template-dependent operand, supporting user structs with overloaded operator
/// methods (`neg`/`bitNot`/`logicalNot`/`pos`), unsigned wrapping negation (`-%`),
/// and C++ boolean coercion for `!` (bool, optional, float, int).
pub fn emitDependentUnaryOp(self: *CppTranslator, sym: []const u8, operand: std.json.Value) anyerror!void {
    const seq = self.next_blk_id;
    const lbl = try self.allocBlkLabel();
    try self.print("({s}: {{ const _uv_{d} = ", .{ lbl, seq });
    try emitExpr(self, operand);
    try self.print("; const _UT_{0d} = @TypeOf(_uv_{0d}); ", .{seq});
    if (std.mem.eql(u8, sym, "-")) {
        try self.print(
            "if (comptime @typeInfo(_UT_{0d}) == .@\"struct\" and @hasDecl(_UT_{0d}, \"neg\")) {{ break :{1s} _uv_{0d}.neg(); }} " ++
                "else if (comptime @typeInfo(_UT_{0d}) == .int and @typeInfo(_UT_{0d}).int.signedness == .unsigned) {{ break :{1s} -%_uv_{0d}; }} " ++
                "else {{ break :{1s} -_uv_{0d}; }} }})",
            .{ seq, lbl },
        );
    } else if (std.mem.eql(u8, sym, "~")) {
        try self.print(
            "if (comptime @typeInfo(_UT_{0d}) == .@\"struct\" and @hasDecl(_UT_{0d}, \"bitNot\")) {{ break :{1s} _uv_{0d}.bitNot(); }} " ++
                "else {{ break :{1s} ~_uv_{0d}; }} }})",
            .{ seq, lbl },
        );
    } else if (std.mem.eql(u8, sym, "!")) {
        try self.print(
            "if (comptime @typeInfo(_UT_{0d}) == .@\"struct\" and @hasDecl(_UT_{0d}, \"logicalNot\")) {{ break :{1s} _uv_{0d}.logicalNot(); }} " ++
                "else if (comptime @typeInfo(_UT_{0d}) == .bool) {{ break :{1s} !_uv_{0d}; }} " ++
                "else if (comptime @typeInfo(_UT_{0d}) == .optional) {{ break :{1s} _uv_{0d} == null; }} " ++
                "else if (comptime @typeInfo(_UT_{0d}) == .float or @typeInfo(_UT_{0d}) == .comptime_float) {{ break :{1s} _uv_{0d} == 0.0; }} " ++
                "else {{ break :{1s} _uv_{0d} == 0; }} }})",
            .{ seq, lbl },
        );
    } else {
        try self.print(
            "if (comptime @typeInfo(_UT_{0d}) == .@\"struct\" and @hasDecl(_UT_{0d}, \"pos\")) {{ break :{1s} _uv_{0d}.pos(); }} " ++
                "else {{ break :{1s} _uv_{0d}; }} }})",
            .{ seq, lbl },
        );
    }
}

/// Emits a comptime-dispatched binary operator for template-dependent operands
/// in `CXXOperatorCallExpr`, handling logical `&&`/`||`, division `/`, struct
/// operator methods (`add`/`sub`/`mul`/`mod`/`eql`/`notEql`/`lt`/`le`/`gt`/`ge`),
/// mixed float/int promotion, and wrapping unsigned arithmetic cleanly.
pub fn emitDependentBinaryOp(
    self: *CppTranslator,
    sym: []const u8,
    lhs: std.json.Value,
    rhs: std.json.Value,
) anyerror!void {
    if (std.mem.eql(u8, sym, "/")) {
        try emitDependentDiv(self, lhs, rhs);
        return;
    }
    if (std.mem.eql(u8, sym, "&&") or std.mem.eql(u8, sym, "||")) {
        const zig_logic: []const u8 = if (std.mem.eql(u8, sym, "&&")) "and" else "or";
        const seq_a = self.next_blk_id;
        const lbl_a = try self.allocBlkLabel();
        try self.print("(({0s}: {{ const _ba_{1d} = ", .{ lbl_a, seq_a });
        try emitExpr(self, lhs);
        try self.print(
            "; break :{0s} switch (@typeInfo(@TypeOf(_ba_{1d}))) {{ .bool => _ba_{1d}, .optional => _ba_{1d} != null, .float, .comptime_float => _ba_{1d} != 0.0, else => _ba_{1d} != 0 }}; }}) {2s} ",
            .{ lbl_a, seq_a, zig_logic },
        );
        const seq_b = self.next_blk_id;
        const lbl_b = try self.allocBlkLabel();
        try self.print("({0s}: {{ const _bb_{1d} = ", .{ lbl_b, seq_b });
        try emitExpr(self, rhs);
        try self.print(
            "; break :{0s} switch (@typeInfo(@TypeOf(_bb_{1d}))) {{ .bool => _bb_{1d}, .optional => _bb_{1d} != null, .float, .comptime_float => _bb_{1d} != 0.0, else => _bb_{1d} != 0 }}; }}))",
            .{ lbl_b, seq_b },
        );
        return;
    }
    const method_name: ?[]const u8 = if (std.mem.eql(u8, sym, "+"))
        "add"
    else if (std.mem.eql(u8, sym, "-"))
        "sub"
    else if (std.mem.eql(u8, sym, "*"))
        "mul"
    else if (std.mem.eql(u8, sym, "%"))
        "mod"
    else if (std.mem.eql(u8, sym, "=="))
        "eql"
    else if (std.mem.eql(u8, sym, "!="))
        "notEql"
    else if (std.mem.eql(u8, sym, "<"))
        "lt"
    else if (std.mem.eql(u8, sym, "<="))
        "le"
    else if (std.mem.eql(u8, sym, ">"))
        "gt"
    else if (std.mem.eql(u8, sym, ">="))
        "ge"
    else
        null;
    const is_commutative = std.mem.eql(u8, sym, "+") or std.mem.eql(u8, sym, "*") or
        std.mem.eql(u8, sym, "==") or std.mem.eql(u8, sym, "!=");

    const seq = self.next_blk_id;
    const lbl = try self.allocBlkLabel();
    try self.print("({s}: {{ const _da_{d} = ", .{ lbl, seq });
    try emitExpr(self, lhs);
    try self.print("; const _db_{d} = ", .{seq});
    try emitExpr(self, rhs);
    try self.print("; const _TA_{0d} = @TypeOf(_da_{0d}); const _TB_{0d} = @TypeOf(_db_{0d}); ", .{seq});

    var opened_if = false;
    if (method_name) |mname| {
        try self.print(
            "if (comptime @typeInfo(_TA_{0d}) == .@\"struct\" and @hasDecl(_TA_{0d}, \"{2s}\")) {{ " ++
                "const _fi_{0d} = @typeInfo(@TypeOf(_TA_{0d}.{2s})).@\"fn\"; " ++
                "const _p1p_{0d} = _fi_{0d}.param_types.len >= 2 and (if (_fi_{0d}.param_types[1]) |_pt| @typeInfo(_pt) == .pointer and @typeInfo(_pt).pointer.size == .one else false); " ++
                "break :{1s} if (comptime _p1p_{0d}) _da_{0d}.{2s}(&_db_{0d}) else _da_{0d}.{2s}(_db_{0d}); }} ",
            .{ seq, lbl, mname },
        );
        opened_if = true;
        if (is_commutative) {
            try self.print(
                "else if (comptime @typeInfo(_TB_{0d}) == .@\"struct\" and @hasDecl(_TB_{0d}, \"{2s}\")) {{ " ++
                    "const _fi2_{0d} = @typeInfo(@TypeOf(_TB_{0d}.{2s})).@\"fn\"; " ++
                    "const _p1p2_{0d} = _fi2_{0d}.param_types.len >= 2 and (if (_fi2_{0d}.param_types[1]) |_pt| @typeInfo(_pt) == .pointer and @typeInfo(_pt).pointer.size == .one else false); " ++
                    "break :{1s} if (comptime _p1p2_{0d}) _db_{0d}.{2s}(&_da_{0d}) else _db_{0d}.{2s}(_da_{0d}); }} ",
                .{ seq, lbl, mname },
            );
        }
    }
    if (std.mem.eql(u8, sym, "%")) {
        try self.print(
            "{2s} {{ const _DT_{0d} = @TypeOf(_da_{0d}, _db_{0d}); break :{1s} if (@typeInfo(_DT_{0d}) == .int and @typeInfo(_DT_{0d}).int.signedness == .signed) @rem(@as(_DT_{0d}, _da_{0d}), @as(_DT_{0d}, _db_{0d})) else @as(_DT_{0d}, _da_{0d}) % @as(_DT_{0d}, _db_{0d}); }} }})",
            .{ seq, lbl, if (opened_if) "else" else "" },
        );
    } else {
        try self.print(
            "{3s}if (comptime @typeInfo(_TA_{0d}) == .float or @typeInfo(_TA_{0d}) == .comptime_float or @typeInfo(_TB_{0d}) == .float or @typeInfo(_TB_{0d}) == .comptime_float) {{ " ++
                "const _FT_{0d} = if (comptime @typeInfo(_TA_{0d}) == .float and @typeInfo(_TB_{0d}) == .float) @TypeOf(_da_{0d}, _db_{0d}) else if (comptime @typeInfo(_TA_{0d}) == .float) _TA_{0d} else if (comptime @typeInfo(_TB_{0d}) == .float) _TB_{0d} else f64; " ++
                "const _fa_{0d}: _FT_{0d} = if (comptime @typeInfo(_TA_{0d}) == .int or @typeInfo(_TA_{0d}) == .comptime_int) @floatFromInt(_da_{0d}) else @floatCast(_da_{0d}); " ++
                "const _fb_{0d}: _FT_{0d} = if (comptime @typeInfo(_TB_{0d}) == .int or @typeInfo(_TB_{0d}) == .comptime_int) @floatFromInt(_db_{0d}) else @floatCast(_db_{0d}); " ++
                "break :{1s} _fa_{0d} {2s} _fb_{0d}; }} else {{ break :{1s} _da_{0d} {2s} _db_{0d}; }} }})",
            .{ seq, lbl, sym, if (opened_if) "else " else "" },
        );
    }
}

/// Emits a comptime-dispatched conversion of a template-dependent numeric operand
/// to concrete float type `float_ty` (`f32` or `f64`), handling integer
/// (`@floatFromInt`), bool (`@intFromBool`), and floating-point (`@floatCast`).
pub fn emitComptimeFloatConvert(self: *CppTranslator, float_ty: []const u8, expr: std.json.Value) anyerror!void {
    const seq = self.next_blk_id;
    const lbl = try self.allocBlkLabel();
    try self.print("({s}: {{ const _cv_{d} = ", .{ lbl, seq });
    try emitExpr(self, expr);
    try self.print(
        "; break :{0s} switch (@typeInfo(@TypeOf(_cv_{1d}))) {{ .bool => @as({2s}, @floatFromInt(@intFromBool(_cv_{1d}))), .int, .comptime_int => @as({2s}, @floatFromInt(_cv_{1d})), else => @as({2s}, @floatCast(_cv_{1d})) }}; }})",
        .{ lbl, seq, float_ty },
    );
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
    const back_wrap = try Types.computeIntConvertWrap(self.arena, calc_zig, res_zig, false);
    try self.write(back_wrap.prefix);

    if (Types.isSignedIntZigType(calc_zig)) {
        try self.write(if (is_div) "@divTrunc(" else "@rem(");
        try emitWidenLhsForDiv(self, lhs_node, res_zig, calc_zig, use_ptr_lhs);
        try self.write(", ");
        try emitExpr(self, rhs_node);
        try self.write(")");
    } else {
        try emitWidenLhsForDiv(self, lhs_node, res_zig, calc_zig, use_ptr_lhs);
        try self.write(if (is_div) " / " else " % ");
        try emitExpr(self, rhs_node);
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
    const lhs_wrap = try Types.computeIntConvertWrap(self.arena, res_zig, calc_zig, false);
    try self.write(lhs_wrap.prefix);
    if (use_ptr_lhs) try self.write("_lhs.*") else try emitExpr(self, lhs_node);
    try self.write(lhs_wrap.suffix);
}

fn emitUnaryOp(self: *CppTranslator, node: std.json.Value) anyerror!void {
    const inner = ClangAst.getInner(node);
    if (inner.len == 0) return;
    const op = ClangAst.getStr(node, "opcode") orelse return;

    if (std.mem.eql(u8, op, "*")) {
        // Pointer dereference:
        // - Function-pointer dereference `(*fp)(args)`: in Zig, dereferencing
        //   `*const fn(...)` yields comptime-only `fn(...)` (`cannot load comptime-only type`).
        //   Unwrap `.?` if optional and omit `.*`!
        // - `*this` inside a constructor (`self` is a value `var self: Self`, not `*Self`):
        //   emit `self` directly without `.*`.
        // - VTable interface pointer `?Shape` unwraps to `Shape` via `.?` (no `.*`).
        // - Non-null `*T` (`new T`, `this`) uses `.*`; indexed `[*]T`/`[]T`/`?[*]T`
        //   uses `[0]`/`.?[0]`; nullable `?*T` uses `.?.*`.
        const operand = inner[0];
        const op_qt = ClangAst.getQualType(operand);
        const op_dqt = ClangAst.getDesugaredQualType(operand);
        if (Types.findTopLevelFnPtrMarker(op_qt) != null or Types.findTopLevelFnPtrMarker(op_dqt) != null) {
            try emitExpr(self, operand);
            if (AstUtils.exprProducesOptionalPtr(self, operand)) try self.write(".?");
            return;
        }
        if (AstUtils.isVTableInterfaceRefOrPtr(self, op_qt)) {
            try emitExpr(self, operand);
            try self.write(".?");
            return;
        }
        const op_u = AstUtils.unwrapCastsAndParens(operand);
        if (std.mem.eql(u8, ClangAst.getKind(op_u), "CXXThisExpr")) {
            try emitThisExpr(self);
            if (!self.in_constructor) {
                try self.write(".*");
            }
            return;
        }
        try emitExpr(self, operand);
        if (AstUtils.isNewSingleExpr(self, operand)) {
            try self.write(".*");
        } else if (AstUtils.isNewArrayExpr(self, operand)) {
            try self.write("[0]");
        } else if (AstUtils.isExprIndexedPtr(self, operand)) {
            if (AstUtils.exprProducesOptionalPtr(self, operand)) {
                try self.write(".?[0]");
            } else {
                try self.write("[0]");
            }
        } else if (AstUtils.isPtrArithExpr(operand)) {
            try self.write("[0]");
        } else if (Types.isConstCharPtrType(op_dqt) or Types.isConstCharPtrType(op_qt) or
            Types.isConstWCharPtrType(op_dqt) or Types.isConstWCharPtrType(op_qt))
        {
            // `const char*` / `const wchar_t*` lower to sentinel-terminated
            // many-pointers `?[*:0]const u8/i32`, requiring `[0]`/`.?[0]`!
            if (AstUtils.exprProducesOptionalPtr(self, operand)) {
                try self.write(".?[0]");
            } else {
                try self.write("[0]");
            }
        } else if (AstUtils.exprProducesOptionalPtr(self, operand)) {
            try self.write(".?.*");
        } else {
            try self.write(".*");
        }
        return;
    }
    if (std.mem.eql(u8, op, "&")) {
        try self.write("&");
        try emitExpr(self, inner[0]);
        return;
    }
    if (std.mem.eql(u8, op, "!")) {
        const n_qt = Types.stripTypeQualifiers(ClangAst.getQualType(node));
        const a_qt = Types.stripTypeQualifiers(ClangAst.getQualType(inner[0]));
        if (Types.isDependentOrAutoType(n_qt) or Types.isDependentOrAutoType(a_qt) or
            self.known_template_param_names.contains(n_qt) or self.known_template_param_names.contains(a_qt))
        {
            try emitDependentUnaryOp(self, "!", inner[0]);
            return;
        }
        try self.write("!(");
        try Stmts.emitBoolExpr(self, inner[0]);
        try self.write(")");
        return;
    }
    if (std.mem.eql(u8, op, "-")) {
        // Zig rejects integer literal `-0` as ambiguous (`error: integer literal '-0' is ambiguous`).
        // Preserve `-0.0` for floats, but emit plain `0` for integer zero literals.
        const u_arg = AstUtils.unwrapCastsAndParens(inner[0]);
        if (std.mem.eql(u8, ClangAst.getKind(u_arg), "IntegerLiteral")) {
            const v = ClangAst.getStr(u_arg, "value") orelse "";
            if (std.mem.eql(u8, v, "0")) {
                try self.write("0");
                return;
            }
        }
        const n_qt = Types.stripTypeQualifiers(ClangAst.getQualType(node));
        const a_qt = Types.stripTypeQualifiers(ClangAst.getQualType(inner[0]));
        if (Types.isDependentOrAutoType(n_qt) or Types.isDependentOrAutoType(a_qt) or
            self.known_template_param_names.contains(n_qt) or self.known_template_param_names.contains(a_qt))
        {
            try emitDependentUnaryOp(self, "-", inner[0]);
            return;
        }
        const res_zig = try Types.translateType(self, ClangAst.getDesugaredQualType(node), false);
        if (Types.isUnsignedIntZigType(res_zig)) {
            // Zig forbids `-x` on unsigned types — use wrapping `-%` with
            // concrete `@as(res_zig, ...)` if the operand is `comptime_int`.
            try self.write("-%");
            if (AstUtils.isComptimeIntExpr(inner[0])) {
                try self.print("@as({s}, ", .{res_zig});
                try emitExpr(self, inner[0]);
                try self.write(")");
            } else {
                try emitExpr(self, inner[0]);
            }
        } else {
            try self.write("-");
            try emitExpr(self, inner[0]);
        }
        return;
    }
    if (std.mem.eql(u8, op, "~")) {
        const n_qt = Types.stripTypeQualifiers(ClangAst.getQualType(node));
        const a_qt = Types.stripTypeQualifiers(ClangAst.getQualType(inner[0]));
        if (Types.isDependentOrAutoType(n_qt) or Types.isDependentOrAutoType(a_qt) or
            self.known_template_param_names.contains(n_qt) or self.known_template_param_names.contains(a_qt))
        {
            try emitDependentUnaryOp(self, "~", inner[0]);
            return;
        }
        const res_zig = try Types.translateType(self, ClangAst.getDesugaredQualType(node), false);
        try self.write("~");
        if (AstUtils.isComptimeIntExpr(inner[0]) and Types.zigIntInfo(res_zig) != null) {
            try self.print("@as({s}, ", .{res_zig});
            try emitExpr(self, inner[0]);
            try self.write(")");
        } else {
            try emitExpr(self, inner[0]);
        }
        return;
    }
    if (std.mem.eql(u8, op, "+")) {
        const n_qt = Types.stripTypeQualifiers(ClangAst.getQualType(node));
        const a_qt = Types.stripTypeQualifiers(ClangAst.getQualType(inner[0]));
        if (Types.isDependentOrAutoType(n_qt) or Types.isDependentOrAutoType(a_qt) or
            self.known_template_param_names.contains(n_qt) or self.known_template_param_names.contains(a_qt))
        {
            try emitDependentUnaryOp(self, "+", inner[0]);
            return;
        }
        try emitExpr(self, inner[0]);
        return;
    }
    if (std.mem.eql(u8, op, "++") or std.mem.eql(u8, op, "--")) {
        // Expression-level `++x` / `x++` lowered to a uniquely labeled Zig block expression.
        const is_post = ClangAst.getBool(node, "isPostfix");
        const target_dqt = ClangAst.getDesugaredQualType(inner[0]);
        const is_opt_ptr = Types.isPointerType(target_dqt) and AstUtils.exprProducesOptionalPtr(self, inner[0]);
        const elem_ty = try Types.translateType(self, target_dqt, false);
        const is_unsigned = Types.isUnsignedIntZigType(elem_ty);
        const step = if (std.mem.eql(u8, op, "++"))
            (if (is_unsigned) "+%= 1" else "+= 1")
        else
            (if (is_unsigned) "-%= 1" else "-= 1");
        const ptr_arith = if (std.mem.eql(u8, op, "++")) ".? + 1" else ".? - 1";
        const lbl = try self.allocBlkLabel();
        if (is_post) {
            try self.print("({s}: {{ const _old = ", .{lbl});
            try emitExpr(self, inner[0]);
            try self.write("; ");
            try emitExpr(self, inner[0]);
            if (is_opt_ptr) {
                try self.write(" = ");
                try emitExpr(self, inner[0]);
                try self.print("{s}; break :{s} _old; }})", .{ ptr_arith, lbl });
            } else {
                try self.print(" {s}; break :{s} _old; }})", .{ step, lbl });
            }
        } else {
            try self.print("({s}: {{ ", .{lbl});
            try emitExpr(self, inner[0]);
            if (is_opt_ptr) {
                try self.write(" = ");
                try emitExpr(self, inner[0]);
                try self.print("{s}; break :{s} ", .{ ptr_arith, lbl });
            } else {
                try self.print(" {s}; break :{s} ", .{ step, lbl });
            }
            try emitExpr(self, inner[0]);
            try self.write("; })");
        }
        return;
    }
    try emitExpr(self, inner[0]);
}

// -----------------------------------------------------------------------
// Type Lowering
// -----------------------------------------------------------------------

/// Emits the value/dereferenced receiver for a lifted `std::map`/`std::unordered_map`,
/// preserving Zig auto-deref on reference variables and unwrapping optional
/// map pointers (`mp->size()` -> `mp.?.count()`).
pub fn emitMapBaseExpr(self: *CppTranslator, expr: std.json.Value, is_arrow: bool) anyerror!void {
    const base = AstUtils.unwrapCastsAndParens(expr);
    if (is_arrow) {
        try emitExpr(self, expr);
        if (AstUtils.exprProducesOptionalPtr(self, expr)) {
            try self.write(".?");
        }
        return;
    }
    if (std.mem.eql(u8, ClangAst.getKind(base), "DeclRefExpr") and
        ClangAst.getRefDecl(base) != null and
        self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(base).?)))
    {
        try emitDeclRef(self, base, false);
    } else {
        try emitExpr(self, expr);
    }
}

/// Emits a pointer (`*Map` / `*const Map`) to a lifted `std::map`/`std::unordered_map`
/// for `zest_map.*` helper calls, avoiding redundant `&` on references and
/// unwrapping optional pointers (`mp->clear()` -> `zest_map.clear(mp.?)`).
pub fn emitMapPtrExpr(self: *CppTranslator, expr: std.json.Value, is_arrow: bool) anyerror!void {
    const base = AstUtils.unwrapCastsAndParens(expr);
    if (is_arrow) {
        try emitExpr(self, expr);
        if (AstUtils.exprProducesOptionalPtr(self, expr)) {
            try self.write(".?");
        }
        return;
    }
    if (std.mem.eql(u8, ClangAst.getKind(base), "DeclRefExpr") and
        ClangAst.getRefDecl(base) != null and
        self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(base).?)))
    {
        try emitDeclRef(self, base, false);
        return;
    }
    try self.write("&");
    try emitExpr(self, expr);
}

/// Extracts the `usize` element index from a C++ `std::vector` iterator
/// expression (`v.begin()`, `v.begin() + idx`, `v.end()`, `v.end() - idx`,
/// or `std::next(v.begin(), idx)`) for `ArrayListUnmanaged.insert` / `orderedRemove`.
pub fn emitVectorIterOffset(
    self: *CppTranslator,
    iter_expr: std.json.Value,
    vec_recv: std.json.Value,
    vec_is_arrow: bool,
) anyerror!void {
    var u = AstUtils.unwrapCastsAndParens(iter_expr);
    // Unwrap implicit `const_iterator(iterator)` converting constructors
    // emitted by `std::vector::insert(const_iterator, val)` / `erase(const_iterator)`.
    var unwrap_depth: usize = 0;
    while (unwrap_depth < 4) : (unwrap_depth += 1) {
        const uk = ClangAst.getKind(u);
        const uin = ClangAst.getInner(u);
        if ((std.mem.eql(u8, uk, "CXXConstructExpr") or
            std.mem.eql(u8, uk, "MaterializeTemporaryExpr") or
            std.mem.eql(u8, uk, "CXXBindTemporaryExpr") or
            std.mem.eql(u8, uk, "ExprWithCleanups")) and uin.len == 1)
        {
            u = AstUtils.unwrapCastsAndParens(uin[0]);
        } else break;
    }
    const k = ClangAst.getKind(u);
    const in = ClangAst.getInner(u);

    // `v.begin()` -> `0`, `v.end()` -> `v.items.len`
    if (std.mem.eql(u8, k, "CXXMemberCallExpr") and in.len >= 1 and
        std.mem.eql(u8, ClangAst.getKind(in[0]), "MemberExpr"))
    {
        const mname = ClangAst.getStr(in[0], "name") orelse "";
        if (std.mem.eql(u8, mname, "begin") or std.mem.eql(u8, mname, "cbegin")) {
            try self.write("0");
            return;
        }
        if (std.mem.eql(u8, mname, "end") or std.mem.eql(u8, mname, "cend")) {
            try emitMapBaseExpr(self, vec_recv, vec_is_arrow);
            try self.write(".items.len");
            return;
        }
    }

    // `v.begin() + idx` / `v.end() - idx` (`CXXOperatorCallExpr` or `BinaryOperator`)
    if ((std.mem.eql(u8, k, "CXXOperatorCallExpr") and in.len >= 3) or
        (std.mem.eql(u8, k, "BinaryOperator") and in.len >= 2))
    {
        const is_op_call = std.mem.eql(u8, k, "CXXOperatorCallExpr");
        const op = if (is_op_call) (AstUtils.findCalleeName(in[0]) orelse "") else (ClangAst.getStr(u, "opcode") orelse "");
        const lhs = if (is_op_call) in[1] else in[0];
        const rhs = if (is_op_call) in[2] else in[1];
        const is_add = std.mem.eql(u8, op, "+") or std.mem.eql(u8, op, "operator+");
        const is_sub = std.mem.eql(u8, op, "-") or std.mem.eql(u8, op, "operator-");
        if (is_add or is_sub) {
            const lu = AstUtils.unwrapCastsAndParens(lhs);
            if (std.mem.eql(u8, ClangAst.getKind(lu), "CXXMemberCallExpr") and
                ClangAst.getInner(lu).len >= 1 and
                std.mem.eql(u8, ClangAst.getKind(ClangAst.getInner(lu)[0]), "MemberExpr"))
            {
                const mname = ClangAst.getStr(ClangAst.getInner(lu)[0], "name") orelse "";
                if (is_add and (std.mem.eql(u8, mname, "begin") or std.mem.eql(u8, mname, "cbegin"))) {
                    try emitIndexExpr(self, rhs);
                    return;
                }
                if (is_sub and (std.mem.eql(u8, mname, "end") or std.mem.eql(u8, mname, "cend"))) {
                    try self.write("(");
                    try emitMapBaseExpr(self, vec_recv, vec_is_arrow);
                    try self.write(".items.len - ");
                    try emitIndexExpr(self, rhs);
                    try self.write(")");
                    return;
                }
            }
        }
    }

    // Iterator variable (e.g. `v.erase(it)` where `it: zest_vec.Iter(T)`) or integer index.
    const u_qt = ClangAst.getQualType(u);
    const u_dqt = ClangAst.getDesugaredQualType(u);
    if (Types.isStlIterType(u_qt) or Types.isStlIterType(u_dqt)) {
        self.uses_vec_iter_helpers = true;
        try self.write("zest_vec.iterIdx(");
        try emitExpr(self, u);
        try self.write(")");
        return;
    }
    try emitIndexExpr(self, iter_expr);
}

const VecIterReceiver = struct {
    expr: std.json.Value,
    is_arrow: bool,
};

/// Extracts `{ expr, is_arrow }` from either a direct `vec.begin()`/`cbegin()`/`end()`/`cend()`
/// call OR an offset iterator expression (`vec.begin() + k`, `vec.end() - k`), so `std::sort`
/// handles arbitrary subranges like `std::sort(v.begin() + lo, v.begin() + hi)`.
pub fn extractVectorReceiverFromIterExpr(
    self: *const CppTranslator,
    arg: std.json.Value,
) ?VecIterReceiver {
    if (extractVectorReceiverFromIterCall(self, arg, "begin")) |r| return r;
    if (extractVectorReceiverFromIterCall(self, arg, "cbegin")) |r| return r;
    if (extractVectorReceiverFromIterCall(self, arg, "end")) |r| return r;
    if (extractVectorReceiverFromIterCall(self, arg, "cend")) |r| return r;
    const u = AstUtils.unwrapCastsAndParens(arg);
    const k = ClangAst.getKind(u);
    const in = ClangAst.getInner(u);
    if (std.mem.eql(u8, k, "CXXOperatorCallExpr") and in.len >= 3) {
        const op = AstUtils.findCalleeName(in[0]) orelse "";
        if (std.mem.eql(u8, op, "operator+") or std.mem.eql(u8, op, "operator-")) {
            return extractVectorReceiverFromIterExpr(self, in[1]);
        }
    }
    if (std.mem.eql(u8, k, "BinaryOperator") and in.len >= 2) {
        const op = ClangAst.getStr(u, "opcode") orelse "";
        if (std.mem.eql(u8, op, "+") or std.mem.eql(u8, op, "-")) {
            return extractVectorReceiverFromIterExpr(self, in[0]);
        }
    }
    return null;
}

/// Extracts `{ expr, is_arrow }` when `arg` is `vec.begin()` / `vec->begin()`
/// (or `cbegin`), returning `null` if `arg` is not a lifted vector iterator call.
pub fn extractVectorReceiverFromIterCall(
    self: *const CppTranslator,
    arg: std.json.Value,
    method_name: []const u8,
) ?VecIterReceiver {
    const u = AstUtils.unwrapCastsAndParens(arg);
    if (!std.mem.eql(u8, ClangAst.getKind(u), "CXXMemberCallExpr")) return null;
    const in = ClangAst.getInner(u);
    if (in.len < 1 or !std.mem.eql(u8, ClangAst.getKind(in[0]), "MemberExpr")) return null;
    const mname = ClangAst.getStr(in[0], "name") orelse return null;
    if (!std.mem.eql(u8, mname, method_name)) return null;
    const m_in = ClangAst.getInner(in[0]);
    if (m_in.len == 0) return null;
    const is_arrow = ClangAst.getBool(in[0], "isArrow");
    if (!AstUtils.isStlVectorReceiverExpr(self, m_in[0], is_arrow)) return null;
    return .{ .expr = m_in[0], .is_arrow = is_arrow };
}

/// Emits a key argument for a lifted `std::map`/`std::unordered_map`.
///
/// Why temporary `std::string` unwrapping matters for `StringHashMapUnmanaged`:
/// In `sm["alpha"] = 7`, Clang synthesizes a temporary `CXXConstructExpr`
/// constructing `std::string("alpha")`. Emitting `zest_str.fromCStr("alpha").items`
/// would heap-allocate a temporary buffer that is never freed (memory leak!).
/// Unwrapping the temporary `CXXConstructExpr` to a zero-allocation `[]const u8`
/// slice avoids both heap traffic and leaks.
pub fn emitMapKeyArg(self: *CppTranslator, key_expr: std.json.Value, is_str_map: bool) anyerror!void {
    if (!is_str_map) {
        try emitExpr(self, key_expr);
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
            const a0 = AstUtils.unwrapCastsAndParens(c_in[0]);
            if (AstUtils.isStringLiteralExpr(a0)) {
                self.uses_string_helpers = true;
                try self.write("zest_str.asBytes(");
                try emitExpr(self, a0);
                try self.write(")");
                return;
            }
            if (AstUtils.isStlStringExpr(self, c_in[0])) {
                try self.write("(");
                try emitExpr(self, c_in[0]);
                try self.write(").items");
                return;
            }
            try emitStringArgAsBytes(self, c_in[0]);
            return;
        }
    }
    if (AstUtils.isStlStringExpr(self, key_expr)) {
        try self.write("(");
        try emitExpr(self, key_expr);
        try self.write(").items");
        return;
    }
    try emitStringArgAsBytes(self, key_expr);
}

/// Emits a `[]const u8` (or `[]const i32` when `is_wide`) slice operand for
/// `std::string_view` / `std::wstring_view` equality comparisons (`==` / `!=`),
/// normalizing `std::string`/`std::wstring` via `.items` and C-string pointers/literals
/// via `zest_str.asBytes` / `zest_wstr.asSlice`.
pub fn emitStringViewOperand(self: *CppTranslator, expr: std.json.Value, is_wide: bool) anyerror!void {
    const u = AstUtils.unwrapCastsAndParens(expr);
    const qt = ClangAst.getQualType(u);
    const dqt = ClangAst.getDesugaredQualType(u);
    if (is_wide) {
        if (Types.isStlWStringViewType(qt) or Types.isStlWStringViewType(dqt)) {
            try emitExpr(self, expr);
            return;
        }
        if (AstUtils.isStlWStringExpr(self, expr)) {
            try self.write("(");
            try emitExpr(self, expr);
            try self.write(").items");
            return;
        }
        self.uses_wstring_helpers = true;
        try self.write("zest_wstr.asSlice(");
        try emitExpr(self, expr);
        try self.write(")");
        return;
    }
    if (Types.isStringViewType(qt) or Types.isStringViewType(dqt) or AstUtils.isSpanExpr(self, expr)) {
        try emitExpr(self, expr);
        return;
    }
    if (AstUtils.isStlStringExpr(self, expr)) {
        try self.write("(");
        try emitExpr(self, expr);
        try self.write(").items");
        return;
    }
    self.uses_string_helpers = true;
    try self.write("zest_str.asBytes(");
    try emitExpr(self, expr);
    try self.write(")");
}

/// Emits a pointer to an lvalue expression (`v` when `v` is already a C++
/// reference stored as `*T`/`*const T`, otherwise `&v`).
pub fn emitRefPtr(self: *CppTranslator, expr: std.json.Value) anyerror!void {
    // Check scoped AST-node substitution BEFORE `unwrapCastsAndParens` so
    // parenthesized side-effecting LHS expressions (`return (*p++) = ...;`)
    // hit `_ret_lhs_N.*` directly without double-evaluating.
    if (self.expr_subst_target) |target| {
        if (AstUtils.astNodeIdentity(expr) == target) {
            try self.write("&");
            try emitExpr(self, expr);
            return;
        }
    }
    if (AstUtils.unwrapToDerivedToBase(expr)) |d2b| {
        const d2b_in = ClangAst.getInner(d2b);
        if (d2b_in.len > 0) {
            const src_qt = ClangAst.getQualType(d2b_in[0]);
            const dst_qt = ClangAst.getQualType(d2b);
            if (try findConcreteBaseFieldChain(self, src_qt, dst_qt)) |chain| {
                try self.write("&");
                try emitConcreteDerivedToBase(self, d2b_in[0], src_qt, dst_qt, chain);
                return;
            }
        }
    }
    const u = AstUtils.unwrapCastsAndParens(expr);
    if (std.mem.eql(u8, ClangAst.getKind(u), "DeclRefExpr")) {
        if (ClangAst.getRefDecl(u)) |rd| {
            if (self.ref_var_ids.contains(ClangAst.getId(rd))) {
                try emitDeclRef(self, u, false);
                return;
            }
        }
    }
    try self.write("&");
    try emitExpr(self, u);
}

/// Emits a move-transfer expression `(blk: { const _src = &src; const _tmp = _src.*; _src.* = .empty; break :blk _tmp; })`
/// for `std::move(src)` on owning `std::vector` / `std::string` lvalues so the
/// moved-from variable's `defer .deinit(...)` is a safe no-op.
pub fn emitMoveResetExpr(self: *CppTranslator, moved_src: std.json.Value) anyerror!void {
    if (!AstUtils.isLvalueExpr(moved_src)) {
        try emitExpr(self, moved_src);
        return;
    }
    const lbl = try self.allocBlkLabel();
    try self.print("({s}: {{ const _src = ", .{lbl});
    try emitRefPtr(self, moved_src);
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
pub fn emitMapValArg(self: *CppTranslator, val_expr: std.json.Value) anyerror!void {
    if (AstUtils.extractStdMoveArg(val_expr)) |moved_src| {
        if (AstUtils.isStlMapExpr(self, moved_src) or AstUtils.isStlVectorExpr(self, moved_src) or
            AstUtils.isStlStringExpr(self, moved_src) or AstUtils.isStlWStringExpr(self, moved_src))
        {
            try emitMoveResetExpr(self, moved_src);
            return;
        }
    }
    if (AstUtils.isLvalueExpr(val_expr) and
        (AstUtils.isStlMapExpr(self, val_expr) or AstUtils.isStlVectorExpr(self, val_expr) or
            AstUtils.isStlStringExpr(self, val_expr) or AstUtils.isStlWStringExpr(self, val_expr)))
    {
        self.uses_map_helpers = true;
        try self.write("zest_map.cloneValue(");
        try emitRefPtr(self, val_expr);
        try self.write(")");
        return;
    }
    try emitExpr(self, val_expr);
}

pub fn emitStringArgAsBytes(self: *CppTranslator, expr: std.json.Value) anyerror!void {
    const u = AstUtils.unwrapCastsAndParens(expr);
    const qt = ClangAst.getQualType(u);
    const dqt = ClangAst.getDesugaredQualType(u);
    if (AstUtils.isSpanExpr(self, expr) or Types.isStringViewType(qt) or Types.isStringViewType(dqt)) {
        try emitExpr(self, expr);
        return;
    }
    self.uses_string_helpers = true;
    if (AstUtils.isFixedArrayDecayExpr(expr)) {
        const arr = AstUtils.unwrapArrayToPointerDecay(expr);
        try self.write("zest_str.asBytes(&");
        try emitExpr(self, arr);
        try self.write(")");
        return;
    }
    try self.write("zest_str.asBytes(");
    try emitExpr(self, expr);
    try self.write(")");
}

/// Emits a Zig many-item pointer (`[*]T` / `[*]const T`) for `std::begin(x)`
/// (`is_end = false`) or `std::end(x)` (`is_end = true`), binding non-trivial
/// expressions once in a labeled block so `std::end(getContainer())` never
/// double-evaluates side effects.
pub fn emitContainerBeginEndPtr(self: *CppTranslator, target: std.json.Value, is_end: bool) anyerror!void {
    const u = AstUtils.unwrapCastsAndParens(target);
    if (AstUtils.isStlVectorExpr(self, u)) {
        if (is_end and !AstUtils.isTrivialExpr(u)) {
            const lbl = try self.allocBlkLabel();
            try self.print("({s}: {{ const _c = ", .{lbl});
            try emitExpr(self, u);
            try self.print("; break :{s} _c.items.ptr + _c.items.len; }})", .{lbl});
        } else {
            try self.write("(");
            try emitExpr(self, u);
            if (is_end) {
                try self.write(").items.ptr + (");
                try emitExpr(self, u);
                try self.write(").items.len");
            } else {
                try self.write(").items.ptr");
            }
        }
        return;
    }
    if (AstUtils.isSpanExpr(self, u)) {
        if (is_end and !AstUtils.isTrivialExpr(u)) {
            const lbl = try self.allocBlkLabel();
            try self.print("({s}: {{ const _c = ", .{lbl});
            try emitExpr(self, u);
            try self.print("; break :{s} _c.ptr + _c.len; }})", .{lbl});
        } else {
            try self.write("(");
            try emitExpr(self, u);
            if (is_end) {
                try self.write(").ptr + (");
                try emitExpr(self, u);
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
        AstUtils.isCallReturningRef(u);
    if (is_end and !AstUtils.isTrivialExpr(u)) {
        const lbl = try self.allocBlkLabel();
        try self.print("({s}: {{ const _c = ", .{lbl});
        if (is_ref_arr) {
            if (std.mem.eql(u8, ClangAst.getKind(u), "DeclRefExpr")) {
                try emitDeclRef(self, u, false);
            } else {
                try emitExpr(self, u);
            }
        } else {
            try self.write("&");
            try emitExpr(self, u);
        }
        try self.print("; break :{s} _c[0..].ptr + _c.len; }})", .{lbl});
        return;
    }
    if (is_ref_arr) {
        try self.write("(");
        if (std.mem.eql(u8, ClangAst.getKind(u), "DeclRefExpr")) {
            try emitDeclRef(self, u, false);
        } else {
            try emitExpr(self, u);
        }
        if (is_end) {
            try self.write(")[0..].ptr + (");
            if (std.mem.eql(u8, ClangAst.getKind(u), "DeclRefExpr")) {
                try emitDeclRef(self, u, false);
            } else {
                try emitExpr(self, u);
            }
            try self.write(").len");
        } else {
            try self.write(")[0..].ptr");
        }
    } else {
        try self.write("(&");
        try emitExpr(self, u);
        if (is_end) {
            try self.write(")[0..].ptr + (");
            try emitExpr(self, u);
            try self.write(").len");
        } else {
            try self.write(")[0..].ptr");
        }
    }
}

/// Emits a mutable many-item pointer (`[*]T`) for iterator destination arguments
/// (e.g. `std::copy(..., dst)`), ensuring fixed C arrays take `&arr` rather than
/// copying the array by value.
pub fn emitMutableDstPtr(self: *CppTranslator, expr: std.json.Value) anyerror!void {
    if (AstUtils.extractBeginEndTarget(expr)) |be| {
        try emitContainerBeginEndPtr(self, be.target, be.is_end);
        return;
    }
    if (AstUtils.isFixedArrayDecayExpr(expr)) {
        const arr = AstUtils.unwrapArrayToPointerDecay(expr);
        try self.write("(&");
        try emitExpr(self, arr);
        try self.write(")[0..].ptr");
        return;
    }
    if (AstUtils.isNewArrayExpr(self, expr) or AstUtils.isSpanExpr(self, expr)) {
        try self.write("(");
        try emitExpr(self, expr);
        try self.write(").ptr");
        return;
    }
    try emitSliceTarget(self, expr);
}

/// Emits a Zig slice (or pointer-to-array coercing to a slice) for a C++
/// iterator/pointer half-open range `(first, last)`:
/// - `(std::begin(x), std::end(x))` / `(x.begin(), x.end())` -> `&x` / `x.items` / `x`
/// - `(ptr, ptr + n)` -> `(&arr)[0..n]` (when `mutable_range`) or `(ptr)[0..n]`
/// - general `(first, last)` -> null-safe pointer-difference slice (empty when `_first == _last`).
pub fn emitPointerRangeSlice(
    self: *CppTranslator,
    first: std.json.Value,
    last: std.json.Value,
    mutable_range: bool,
) anyerror!void {
    if (AstUtils.extractBeginEndTarget(first)) |be_first| {
        if (!be_first.is_end) {
            if (AstUtils.extractBeginEndTarget(last)) |be_last| {
                if (be_last.is_end and AstUtils.sameSimpleTarget(be_first.target, be_last.target)) {
                    const t = AstUtils.unwrapCastsAndParens(be_first.target);
                    if (AstUtils.isStlVectorExpr(self, t)) {
                        try self.write("(");
                        try emitExpr(self, t);
                        try self.write(").items");
                    } else if (AstUtils.isSpanExpr(self, t)) {
                        try emitExpr(self, t);
                    } else {
                        const is_ref_arr = (std.mem.eql(u8, ClangAst.getKind(t), "DeclRefExpr") and
                            ClangAst.getRefDecl(t) != null and
                            self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(t).?))) or
                            AstUtils.isCallReturningRef(t);
                        if (is_ref_arr) {
                            if (std.mem.eql(u8, ClangAst.getKind(t), "DeclRefExpr")) {
                                try emitDeclRef(self, t, false);
                            } else {
                                try emitExpr(self, t);
                            }
                        } else {
                            try self.write("&");
                            try emitExpr(self, t);
                        }
                    }
                    return;
                }
            }
        }
    }
    // `(base + start, base + end)` pattern (e.g. `std::copy(ov + 2, ov + 5, ov)`)
    const first_u = AstUtils.unwrapCastsAndParens(first);
    const last_u = AstUtils.unwrapCastsAndParens(last);
    if (std.mem.eql(u8, ClangAst.getKind(first_u), "BinaryOperator") and
        std.mem.eql(u8, ClangAst.getStr(first_u, "opcode") orelse "", "+") and
        std.mem.eql(u8, ClangAst.getKind(last_u), "BinaryOperator") and
        std.mem.eql(u8, ClangAst.getStr(last_u, "opcode") orelse "", "+"))
    {
        const fin = ClangAst.getInner(first_u);
        const lin = ClangAst.getInner(last_u);
        if (fin.len == 2 and lin.len == 2 and AstUtils.sameSimpleTarget(fin[0], lin[0])) {
            if (mutable_range and AstUtils.isFixedArrayDecayExpr(fin[0])) {
                try self.write("(&");
                try emitExpr(self, AstUtils.unwrapArrayToPointerDecay(fin[0]));
                try self.write(")[");
            } else if (AstUtils.isFixedArrayDecayExpr(fin[0])) {
                try self.write("(&");
                try emitExpr(self, AstUtils.unwrapArrayToPointerDecay(fin[0]));
                try self.write(")[");
            } else {
                try self.write("(");
                try emitSliceTarget(self, fin[0]);
                try self.write(")[");
            }
            try emitIndexExpr(self, fin[1]);
            try self.write("..");
            try emitIndexExpr(self, lin[1]);
            try self.write("]");
            return;
        }
    }
    // `(ptr, ptr + n)` pattern
    if (std.mem.eql(u8, ClangAst.getKind(last_u), "BinaryOperator") and
        std.mem.eql(u8, ClangAst.getStr(last_u, "opcode") orelse "", "+"))
    {
        const lin = ClangAst.getInner(last_u);
        if (lin.len == 2 and AstUtils.sameSimpleTarget(first, lin[0])) {
            if (mutable_range and AstUtils.isFixedArrayDecayExpr(first)) {
                try self.write("(&");
                try emitExpr(self, AstUtils.unwrapArrayToPointerDecay(first));
                try self.write(")[0..");
                try emitIndexExpr(self, lin[1]);
                try self.write("]");
            } else {
                try self.write("(");
                try emitSliceTarget(self, first);
                try self.write(")[0..");
                try emitIndexExpr(self, lin[1]);
                try self.write("]");
            }
            return;
        }
    }
    // General `(first, last)` pointer-difference fallback — handles nullable
    // pointers cleanly so empty `(nullptr, nullptr)` yields an empty slice!
    const first_nullable = AstUtils.isExprNullablePtr(self, first) or AstUtils.isNullLiteralExpr(first);
    const last_nullable = AstUtils.isExprNullablePtr(self, last) or AstUtils.isNullLiteralExpr(last);
    const lbl = try self.allocBlkLabel();
    if (first_nullable or last_nullable) {
        const elem_ty = try Types.translateElementOrPointeeType(self, ClangAst.getDesugaredQualType(first));
        const is_c = Types.isConstPointee(ClangAst.getDesugaredQualType(first));
        const slice_ty = if (is_c or !mutable_range)
            try self.arena.print("[]const {s}", .{elem_ty})
        else
            try self.arena.print("[]{s}", .{elem_ty});
        const ptr_ty = if (is_c or !mutable_range)
            try self.arena.print("[*]const {s}", .{elem_ty})
        else
            try self.arena.print("[*]{s}", .{elem_ty});
        try self.print("({s}: {{ const _f = ", .{lbl});
        try emitExpr(self, first);
        try self.write("; const _l = ");
        try emitExpr(self, last);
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
        try emitMutableDstPtr(self, first);
    } else {
        try emitSliceTarget(self, first);
    }
    try self.write("; const _last = ");
    if (mutable_range) {
        try emitMutableDstPtr(self, last);
    } else {
        try emitSliceTarget(self, last);
    }
    try self.print("; break :{s} _first[0..(@intFromPtr(_last) - @intFromPtr(_first)) / @sizeOf(@TypeOf(_first[0]))]; }})", .{lbl});
}

/// Emits a span/array receiver expression safely parenthesized whenever it
/// expands to a prefix `&arr` expression (so `(&md5_padding)[0..padn]` and
/// `(&arr).len` always bind with the right Zig precedence).
pub fn emitSpanBase(self: *CppTranslator, expr: std.json.Value) anyerror!void {
    const u = AstUtils.unwrapCastsAndParens(expr);
    const k = ClangAst.getKind(u);
    const needs_parens = std.mem.eql(u8, k, "CXXConstructExpr") or
        std.mem.eql(u8, k, "CXXTemporaryObjectExpr") or
        std.mem.eql(u8, k, "CXXFunctionalCastExpr") or
        std.mem.eql(u8, k, "UnaryOperator");
    if (needs_parens) try self.write("(");
    try emitExpr(self, expr);
    if (needs_parens) try self.write(")");
}

/// Emits a slice/array argument for `@memcpy` / `@memset` (`fxcrt::Copy`,
/// `fxcrt::Fill`, `std::ranges::fill`): value C arrays and `std::array` are
/// emitted as `&arr` (`*[N]T` / `*const [N]T`, which expose `.len` and
/// coerce to slices), while spans and string literals already coerce directly.
pub fn emitSliceOrArrayArg(self: *CppTranslator, expr: std.json.Value) anyerror!void {
    const u = AstUtils.unwrapCastsAndParens(expr);
    const qt = ClangAst.getQualType(u);
    const dqt = ClangAst.getDesugaredQualType(u);
    if (!AstUtils.isSpanExpr(self, expr) and !AstUtils.isStringLiteralExpr(u) and
        (Types.isFixedArrayType(qt) or Types.isFixedArrayType(dqt) or Types.isStdArrayType(qt) or Types.isStdArrayType(dqt)))
    {
        try self.write("&");
        try emitExpr(self, u);
        return;
    }
    try emitExpr(self, expr);
}
