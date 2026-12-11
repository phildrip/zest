//! Stateless Clang AST query helpers, string codecs, and expression predicates.
//!
//! Groups reusable AST inspection utilities shared across indexing,
//! declarations, statements, expressions, and calls:
//! - AST unwrapping, subtree scans, literal/lvalue/termination predicates, and
//!   C / wide string literal decoding and Zig re-encoding.
//! - Translator-state expression classifiers (`isExprNullablePtr`,
//!   `isExprIndexedPtr`, `exprProducesOptionalPtr`, `isLiftedVoidCall`, and
//!   lifted STL container/string/optional/smart-ptr expression detectors).

const std = @import("std");
const Allocator = std.mem.Allocator;
const ClangAst = @import("ClangAst.zig");
const Root = @import("CppTranslator.zig");
const CppTranslator = Root.CppTranslator;
const Types = @import("types.zig");

pub fn isExprNullablePtr(self: *const CppTranslator, expr: std.json.Value) bool {
    const unwrapped = unwrapCastsAndParens(expr);
    const k = ClangAst.getKind(unwrapped);
    if (std.mem.eql(u8, k, "DeclRefExpr")) {
        if (ClangAst.getRefDecl(unwrapped)) |rd| {
            return self.nullable_ptr_ids.contains(ClangAst.getId(rd));
        }
    } else if (std.mem.eql(u8, k, "MemberExpr")) {
        if (ClangAst.getReferencedMemberDeclId(unwrapped)) |mid| {
            // Match `renderExtRecordBody`: external struct fields are only emitted
            // as `?[*]T` when present in `ext_nullable_field_ids`.
            if (mid.len > 0 and !self.user_decl_ids.contains(mid)) {
                return self.ext_nullable_field_ids.contains(mid);
            }
            return self.nullable_ptr_ids.contains(mid);
        }
    } else if (std.mem.eql(u8, k, "UnaryOperator")) {
        const op = ClangAst.getStr(unwrapped, "opcode") orelse "";
        const u_in = ClangAst.getInner(unwrapped);
        if ((std.mem.eql(u8, op, "++") or std.mem.eql(u8, op, "--")) and u_in.len >= 1) {
            return isExprNullablePtr(self, u_in[0]);
        }
    }
    return false;
}

pub fn isVTableInterfaceRefOrPtr(self: *const CppTranslator, qt: []const u8) bool {
    const clean = Types.stripTypeQualifiers(qt);
    return self.vtable_interfaces.contains(clean);
}

pub fn isArgVTableInterface(self: *const CppTranslator, arg: std.json.Value) bool {
    return isVTableInterfaceRefOrPtr(self, ClangAst.getQualType(arg));
}

pub fn typeHasConstructor(self: *const CppTranslator, qt: []const u8) bool {
    const clean = Types.stripTypeQualifiers(qt);
    if (self.records_with_ctor.contains(clean)) return true;
    if (self.template_type_names.get(clean)) |mangled| {
        if (self.records_with_ctor.contains(mangled)) return true;
    }
    return false;
}

pub fn typeHasDestructor(self: *const CppTranslator, qt: []const u8) bool {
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

pub fn isStlLiftedExpr(self: *const CppTranslator, expr: std.json.Value) bool {
    const unwrapped = unwrapCastsAndParens(expr);
    if (Types.isStlLiftedType(ClangAst.getQualType(unwrapped)) or
        Types.isStlLiftedType(ClangAst.getDesugaredQualType(unwrapped))) return true;
    if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr")) {
        if (ClangAst.getRefDecl(unwrapped)) |rd| {
            return self.stl_lifted_ids.contains(ClangAst.getId(rd));
        }
    }
    return false;
}

pub fn isSpanExpr(self: *const CppTranslator, expr: std.json.Value) bool {
    const unwrapped = unwrapCastsAndParens(expr);
    if (Types.isSpanType(ClangAst.getQualType(unwrapped)) or
        Types.isSpanType(ClangAst.getDesugaredQualType(unwrapped))) return true;
    if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr")) {
        if (ClangAst.getRefDecl(unwrapped)) |rd| {
            return Types.isSpanType(ClangAst.getQualType(rd)) or Types.isSpanType(ClangAst.getDesugaredQualType(rd));
        }
    }
    _ = self;
    return false;
}

pub fn isCheckedNumericExpr(self: *const CppTranslator, expr: std.json.Value) bool {
    const unwrapped = unwrapCastsAndParens(expr);
    if (Types.isCheckedNumericType(ClangAst.getQualType(unwrapped)) or
        Types.isCheckedNumericType(ClangAst.getDesugaredQualType(unwrapped))) return true;
    if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr")) {
        if (ClangAst.getRefDecl(unwrapped)) |rd| {
            return self.checked_numeric_ids.contains(ClangAst.getId(rd));
        }
    }
    return false;
}

fn isStlVectorAliasName(self: *const CppTranslator, clean_ty: []const u8) bool {
    if (clean_ty.len == 0) return false;
    if (self.stl_vector_alias_names.contains(clean_ty)) return true;
    const bare = Types.bareNameAfterColons(clean_ty);
    if (bare.len == 0) return false;
    if (!self.record_nodes_by_name.contains(bare)) {
        if (self.stl_vector_alias_names.contains(bare)) return true;
        if (self.ext_sym_by_name.get(bare)) |es| {
            if (es.kind == .typedef) {
                if (Types.isStlVectorType(es.qual_type) or Types.isStlVectorType(es.desugared_qual_type) or
                    Types.isAnyStlStringType(es.qual_type) or Types.isAnyStlStringType(es.desugared_qual_type))
                {
                    return true;
                }
            }
        }
    }
    return false;
}

fn isStlMapAliasName(self: *const CppTranslator, clean_ty: []const u8) bool {
    if (clean_ty.len == 0) return false;
    if (self.stl_map_alias_names.contains(clean_ty)) return true;
    const bare = Types.bareNameAfterColons(clean_ty);
    if (bare.len == 0) return false;
    if (!self.record_nodes_by_name.contains(bare)) {
        if (self.stl_map_alias_names.contains(bare)) return true;
        if (self.ext_sym_by_name.get(bare)) |es| {
            if (es.kind == .typedef) {
                if (Types.isStlMapType(es.qual_type) or Types.isStlMapType(es.desugared_qual_type)) {
                    return true;
                }
            }
        }
    }
    return false;
}

fn isStlSetAliasName(self: *const CppTranslator, clean_ty: []const u8) bool {
    if (clean_ty.len == 0) return false;
    if (self.stl_set_alias_names.contains(clean_ty)) return true;
    const bare = Types.bareNameAfterColons(clean_ty);
    if (bare.len == 0) return false;
    if (!self.record_nodes_by_name.contains(bare)) {
        if (self.stl_set_alias_names.contains(bare)) return true;
        if (self.ext_sym_by_name.get(bare)) |es| {
            if (es.kind == .typedef) {
                if (Types.isStlSetType(es.qual_type) or Types.isStlSetType(es.desugared_qual_type)) {
                    return true;
                }
            }
        }
    }
    return false;
}

pub fn isStlSetExpr(self: *const CppTranslator, expr: std.json.Value) bool {
    const u = unwrapCastsAndParens(expr);
    const qt = ClangAst.getQualType(u);
    const dqt = ClangAst.getDesugaredQualType(u);
    if (Types.isStlSetType(qt) or Types.isStlSetType(dqt)) return true;
    return !Types.isPointerType(qt) and isStlSetAliasName(self, Types.stripTypeQualifiers(qt));
}

/// Returns true when `expr` is a lifted `std::set::insert(...)` call whose
/// lowered Zig helper (`zest_map.insertSet`) returns `{ first: void, second: bool }`.
pub fn isStlSetInsertExpr(self: *const CppTranslator, expr: std.json.Value) bool {
    const u = unwrapCastsAndParens(expr);
    if (!std.mem.eql(u8, ClangAst.getKind(u), "CXXMemberCallExpr")) return false;
    const in = ClangAst.getInner(u);
    if (in.len < 1 or !std.mem.eql(u8, ClangAst.getKind(in[0]), "MemberExpr")) return false;
    const mname = ClangAst.getStr(in[0], "name") orelse return false;
    if (!std.mem.eql(u8, mname, "insert")) return false;
    const m_in = ClangAst.getInner(in[0]);
    if (m_in.len == 0) return false;
    return isStlSetReceiverExpr(self, m_in[0], ClangAst.getBool(in[0], "isArrow"));
}

pub fn isStlStringSetExpr(self: *const CppTranslator, expr: std.json.Value, is_arrow: bool) bool {
    const unwrapped = unwrapCastsAndParens(expr);
    const qt = ClangAst.getQualType(unwrapped);
    const dqt = ClangAst.getDesugaredQualType(unwrapped);
    if (is_arrow) {
        const o_qt = Types.stripPtrRefQuals(qt);
        const o_dqt = Types.stripPtrRefQuals(dqt);
        if (Types.isStlStringKeySetType(o_qt) or Types.isStlStringKeySetType(o_dqt)) return true;
    } else {
        if (Types.isStlStringKeySetType(qt) or Types.isStlStringKeySetType(dqt)) return true;
    }
    _ = self;
    return false;
}

pub fn isStlSetReceiverExpr(self: *const CppTranslator, expr: std.json.Value, is_arrow: bool) bool {
    if (isStlSetExpr(self, expr)) return true;
    if (is_arrow) {
        const o_qt = Types.stripPtrRefQuals(ClangAst.getQualType(expr));
        const o_dqt = Types.stripPtrRefQuals(ClangAst.getDesugaredQualType(expr));
        if (Types.isStlSetType(o_qt) or Types.isStlSetType(o_dqt) or isStlSetAliasName(self, o_qt)) return true;
        const u = unwrapCastsAndParens(expr);
        const qt = Types.stripPtrRefQuals(ClangAst.getQualType(u));
        const dqt = Types.stripPtrRefQuals(ClangAst.getDesugaredQualType(u));
        return Types.isStlSetType(qt) or Types.isStlSetType(dqt) or isStlSetAliasName(self, qt);
    }
    return false;
}

pub fn isStlVectorExpr(self: *const CppTranslator, expr: std.json.Value) bool {
    const unwrapped = unwrapCastsAndParens(expr);
    const qt = ClangAst.getQualType(unwrapped);
    const dqt = ClangAst.getDesugaredQualType(unwrapped);
    if (Types.isStlVectorType(qt) or Types.isStlVectorType(dqt) or Types.isAnyStlStringType(qt) or Types.isAnyStlStringType(dqt) or Types.isStlU16StringType(qt) or Types.isStlU16StringType(dqt)) return true;
    if (!Types.isPointerType(qt) and isStlVectorAliasName(self, Types.stripTypeQualifiers(qt))) return true;
    if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr")) {
        if (ClangAst.getRefDecl(unwrapped)) |rd| {
            return self.stl_vector_ids.contains(ClangAst.getId(rd));
        }
    }
    return false;
}

/// Recognizes a lifted `std::vector<T>` / `std::string` receiver in `CXXMemberCallExpr`,
/// including pointer receivers (`vec->push_back(x)` where `is_arrow == true`),
/// checking outer/inner `desugaredQualType`, `stl_vector_ptr_ids`, and `using`/`typedef` aliases.
pub fn isStlVectorReceiverExpr(self: *const CppTranslator, expr: std.json.Value, is_arrow: bool) bool {
    if (isStlVectorExpr(self, expr)) return true;
    if (is_arrow) {
        const o_qt = Types.stripPtrRefQuals(ClangAst.getQualType(expr));
        const o_dqt = Types.stripPtrRefQuals(ClangAst.getDesugaredQualType(expr));
        if (Types.isStlVectorType(o_qt) or Types.isStlVectorType(o_dqt) or Types.isAnyStlStringType(o_qt) or Types.isAnyStlStringType(o_dqt) or Types.isStlU16StringType(o_qt) or Types.isStlU16StringType(o_dqt) or isStlVectorAliasName(self, o_qt)) {
            return true;
        }
        const unwrapped = unwrapCastsAndParens(expr);
        if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr")) {
            if (ClangAst.getRefDecl(unwrapped)) |rd| {
                if (self.stl_vector_ptr_ids.contains(ClangAst.getId(rd))) return true;
            }
        }
        const qt = Types.stripPtrRefQuals(ClangAst.getQualType(unwrapped));
        const dqt = Types.stripPtrRefQuals(ClangAst.getDesugaredQualType(unwrapped));
        if (Types.isStlVectorType(qt) or Types.isStlVectorType(dqt) or Types.isAnyStlStringType(qt) or Types.isAnyStlStringType(dqt) or Types.isStlU16StringType(qt) or Types.isStlU16StringType(dqt) or isStlVectorAliasName(self, qt)) {
            return true;
        }
    }
    return false;
}

/// Returns true if `expr` has `std::map<K, V>` or `std::unordered_map<K, V>` type
/// (including typedef pointer-to-map receivers like `SizeGlyphCache *` when `is_arrow == true`).
pub fn isStlMapReceiverExpr(self: *const CppTranslator, expr: std.json.Value, is_arrow: bool) bool {
    if (isStlMapExpr(self, expr)) return true;
    if (is_arrow) {
        const o_qt = Types.stripPtrRefQuals(ClangAst.getQualType(expr));
        const o_dqt = Types.stripPtrRefQuals(ClangAst.getDesugaredQualType(expr));
        if (Types.isStlMapType(o_qt) or Types.isStlMapType(o_dqt) or isStlMapAliasName(self, o_qt)) return true;
        const unwrapped = unwrapCastsAndParens(expr);
        if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr")) {
            if (ClangAst.getRefDecl(unwrapped)) |rd| {
                if (self.stl_map_ptr_ids.contains(ClangAst.getId(rd))) return true;
            }
        }
        const qt = Types.stripPtrRefQuals(ClangAst.getQualType(unwrapped));
        const dqt = Types.stripPtrRefQuals(ClangAst.getDesugaredQualType(unwrapped));
        if (Types.isStlMapType(qt) or Types.isStlMapType(dqt) or isStlMapAliasName(self, qt)) return true;
    }
    return false;
}

/// Returns true if `expr` is a lifted `.data()` call on a `std::span` or
/// `std::vector` (which emits `.ptr` of Zig type `[*]T` / `[*]const T`).
pub fn isSpanOrVecDataPtrExpr(self: *const CppTranslator, expr: std.json.Value) bool {
    const u = unwrapCastsAndParens(expr);
    if (!std.mem.eql(u8, ClangAst.getKind(u), "CXXMemberCallExpr")) return false;
    const inner = ClangAst.getInner(u);
    if (inner.len < 1 or !std.mem.eql(u8, ClangAst.getKind(inner[0]), "MemberExpr")) return false;
    const mname = ClangAst.getStr(inner[0], "name") orelse return false;
    if (!std.mem.eql(u8, mname, "data")) return false;
    const m_in = ClangAst.getInner(inner[0]);
    return m_in.len > 0 and (isSpanExpr(self, m_in[0]) or isStlVectorExpr(self, m_in[0]));
}

/// Returns true if `expr` has `std::map<K, V>` or `std::unordered_map<K, V>` type.
pub fn isStlMapExpr(self: *const CppTranslator, expr: std.json.Value) bool {
    const unwrapped = unwrapCastsAndParens(expr);
    const qt = ClangAst.getQualType(unwrapped);
    const dqt = ClangAst.getDesugaredQualType(unwrapped);
    if (Types.isStlMapType(qt) or Types.isStlMapType(dqt)) return true;
    if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr")) {
        if (ClangAst.getRefDecl(unwrapped)) |rd| {
            return self.stl_map_ids.contains(ClangAst.getId(rd));
        }
    }
    return false;
}

/// Returns true if `expr` is a `std::map` / `std::unordered_map` keyed by
/// `std::string` (lifted to `std.StringHashMapUnmanaged(V)`).
pub fn isStlStringMapExpr(self: *const CppTranslator, expr: std.json.Value) bool {
    const unwrapped = unwrapCastsAndParens(expr);
    const qt = ClangAst.getQualType(unwrapped);
    const dqt = ClangAst.getDesugaredQualType(unwrapped);
    if (Types.isStlStringKeyMapType(qt) or Types.isStlStringKeyMapType(dqt)) return true;
    if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr")) {
        if (ClangAst.getRefDecl(unwrapped)) |rd| {
            return self.stl_string_map_ids.contains(ClangAst.getId(rd));
        }
    }
    return false;
}

/// Returns true ONLY when the emitted Zig expression for `expr` has an
/// optional pointer type (`?[*:0]const u8`, `?[*:0]const i32`, `?[*]T`, `?*T`)
/// requiring `.?` before subscripting, pointer arithmetic, or `@ptrCast` —
/// excluding non-optional pointer expressions (`this`, `c_str()`, `data()`,
/// pointer arithmetic `p + 1`, string literals, `&x`, non-nullable indexed `[*]T`,
/// lifted `std::begin`/`std::end`/`std::data`, and promoted `new`/`new[]` vars).
pub fn exprProducesOptionalPtr(self: *const CppTranslator, expr: std.json.Value) bool {
    const u = unwrapArrayToPointerDecay(expr);
    const k = ClangAst.getKind(u);
    if (std.mem.eql(u8, k, "CXXThisExpr")) return false;
    if (std.mem.eql(u8, k, "CXXNewExpr")) return false;
    if (std.mem.eql(u8, k, "StringLiteral")) return false;
    if (isPtrArithExpr(u)) return false;
    if (isAddressOfExpr(expr)) return false;
    if (std.mem.eql(u8, k, "CXXConstCastExpr") or
        std.mem.eql(u8, k, "MaterializeTemporaryExpr"))
    {
        const c_in = ClangAst.getInner(u);
        if (c_in.len > 0) return exprProducesOptionalPtr(self, c_in[0]);
    }
    if (std.mem.eql(u8, k, "CXXConstructExpr") or std.mem.eql(u8, k, "CXXTemporaryObjectExpr")) {
        const c_in = ClangAst.getInner(u);
        if (c_in.len == 1 and !isNullLiteralExpr(c_in[0]) and !exprProducesOptionalPtr(self, c_in[0])) {
            return false;
        }
    }
    if (std.mem.eql(u8, k, "ImplicitCastExpr") or
        std.mem.eql(u8, k, "CXXStaticCastExpr") or
        std.mem.eql(u8, k, "CXXReinterpretCastExpr") or
        std.mem.eql(u8, k, "CStyleCastExpr"))
    {
        const ck = ClangAst.getStr(u, "castKind") orelse "";
        const c_in = ClangAst.getInner(u);
        if (c_in.len > 0) {
            if (std.mem.eql(u8, ck, "DerivedToBase") or std.mem.eql(u8, ck, "UncheckedDerivedToBase")) {
                // Concrete base chains preserve inner optionality, whereas fallback
                // external/opaque `DerivedToBase` emits `@as(?*Base, @ptrCast(@alignCast(...)))`
                // which is ALWAYS optional.
                const src_clean_o = Types.stripTypeQualifiers(Types.stripPtrRefQuals(ClangAst.getDesugaredQualType(c_in[0])));
                const has_concrete = self.concrete_bases_by_name.contains(src_clean_o) or
                    self.concrete_bases_by_name.contains(Types.bareNameAfterColons(src_clean_o));
                if (has_concrete) {
                    return exprProducesOptionalPtr(self, c_in[0]);
                }
                if (Types.isPointerType(ClangAst.getDesugaredQualType(u)) or Types.isPointerType(ClangAst.getQualType(u))) {
                    return true;
                }
                return exprProducesOptionalPtr(self, c_in[0]);
            }
            if (std.mem.eql(u8, ck, "NoOp")) {
                // Explicit `reinterpret_cast<T*>(&field)` with `castKind == "NoOp"` emits
                // the inner `&field` directly (non-optional `*T`), so preserve inner optionality.
                return exprProducesOptionalPtr(self, c_in[0]);
            }
            if (std.mem.eql(u8, ck, "BitCast") and !std.mem.eql(u8, k, "ImplicitCastExpr")) {
                if (Types.isPointerType(ClangAst.getDesugaredQualType(u)) or Types.isPointerType(ClangAst.getQualType(u))) {
                    return true;
                }
            }
        }
    }
    if (std.mem.eql(u8, k, "CXXMemberCallExpr")) {
        const inner = ClangAst.getInner(u);
        if (inner.len >= 1 and std.mem.eql(u8, ClangAst.getKind(inner[0]), "MemberExpr")) {
            const mname = ClangAst.getStr(inner[0], "name") orelse "";
            const m_in = ClangAst.getInner(inner[0]);
            if (m_in.len > 0 and (isStlVectorExpr(self, m_in[0]) or isStlLiftedExpr(self, m_in[0]))) {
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
                        std.mem.eql(u8, cname, "data") or
                        std.mem.eql(u8, cname, "make_unique"))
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
    if (Types.isConstCharPtrType(u_dqt) or Types.isConstCharPtrType(u_qt) or
        Types.isConstWCharPtrType(u_dqt) or Types.isConstWCharPtrType(u_qt))
    {
        return true;
    }
    if (isExprIndexedPtr(self, expr)) {
        return isExprNullablePtr(self, expr);
    }
    const u_unw = unwrapCastsAndParens(u);
    return Types.isPointerType(u_qt) or Types.isPointerType(u_dqt) or
        Types.findTopLevelFnPtrMarker(u_qt) != null or Types.findTopLevelFnPtrMarker(u_dqt) != null or
        Types.findTopLevelFnPtrMarker(ClangAst.getQualType(u_unw)) != null or
        Types.findTopLevelFnPtrMarker(ClangAst.getDesugaredQualType(u_unw)) != null or
        Types.isSmartPtrType(u_qt) or Types.isSmartPtrType(u_dqt);
}

/// Returns true when `expr` is a lifted `std::vector::data()` / `std::string::data()`
/// call that emits `.items.ptr` (a Zig many-pointer `[*]T`).
pub fn isStlDataCall(self: *const CppTranslator, expr: std.json.Value) bool {
    const u = unwrapCastsAndParens(expr);
    if (!std.mem.eql(u8, ClangAst.getKind(u), "CXXMemberCallExpr")) return false;
    const inner = ClangAst.getInner(u);
    if (inner.len != 1 or !std.mem.eql(u8, ClangAst.getKind(inner[0]), "MemberExpr")) return false;
    const mname = ClangAst.getStr(inner[0], "name") orelse return false;
    if (!std.mem.eql(u8, mname, "data")) return false;
    const m_in = ClangAst.getInner(inner[0]);
    return m_in.len > 0 and (isStlVectorExpr(self, m_in[0]) or isStlLiftedExpr(self, m_in[0]));
}

/// Returns true when `expr` is a lifted `std::map::find(k)` call (which lowers
/// to `map.getEntry(k)` returning `?Map.Entry`).
pub fn isStlMapFindExpr(self: *const CppTranslator, expr: std.json.Value) bool {
    const u = unwrapCastsAndParens(expr);
    if (!std.mem.eql(u8, ClangAst.getKind(u), "CXXMemberCallExpr")) return false;
    const inner = ClangAst.getInner(u);
    if (inner.len < 2 or !std.mem.eql(u8, ClangAst.getKind(inner[0]), "MemberExpr")) return false;
    const mname = ClangAst.getStr(inner[0], "name") orelse return false;
    if (!std.mem.eql(u8, mname, "find")) return false;
    const m_in = ClangAst.getInner(inner[0]);
    return m_in.len > 0 and isStlMapReceiverExpr(self, m_in[0], ClangAst.getBool(inner[0], "isArrow"));
}

/// Returns true when `expr` is a lifted `std::map::end()` / `cend()` call.
pub fn isStlMapEndExpr(self: *const CppTranslator, expr: std.json.Value) bool {
    const u = unwrapCastsAndParens(expr);
    if (!std.mem.eql(u8, ClangAst.getKind(u), "CXXMemberCallExpr")) return false;
    const inner = ClangAst.getInner(u);
    if (inner.len != 1 or !std.mem.eql(u8, ClangAst.getKind(inner[0]), "MemberExpr")) return false;
    const mname = ClangAst.getStr(inner[0], "name") orelse return false;
    if (!std.mem.eql(u8, mname, "end") and !std.mem.eql(u8, mname, "cend")) return false;
    const m_in = ClangAst.getInner(inner[0]);
    return m_in.len > 0 and isStlMapReceiverExpr(self, m_in[0], ClangAst.getBool(inner[0], "isArrow"));
}

/// Returns true when `expr` evaluates to a lifted `std::map::find(k)` optional
/// entry (`?Map.Entry`), either directly or via a local iterator variable or
/// `CXXOperatorCallExpr("operator->")` on one.
pub fn isMapOptEntryExpr(self: *const CppTranslator, expr: std.json.Value) bool {
    const u = unwrapCastsAndParens(expr);
    const k = ClangAst.getKind(u);
    if (std.mem.eql(u8, k, "DeclRefExpr")) {
        if (ClangAst.getRefDecl(u)) |rd| {
            return self.map_opt_entry_var_ids.contains(ClangAst.getId(rd));
        }
    }
    if (std.mem.eql(u8, k, "CXXOperatorCallExpr")) {
        const inner = ClangAst.getInner(u);
        const op_n = if (inner.len == 2) (findCalleeName(inner[0]) orelse "") else "";
        if (std.mem.eql(u8, op_n, "operator->") or std.mem.eql(u8, op_n, "operator*")) {
            return isMapOptEntryExpr(self, inner[1]);
        }
    }
    return isStlMapFindExpr(self, u);
}

pub fn isStlStringExpr(self: *const CppTranslator, expr: std.json.Value) bool {
    const unwrapped = unwrapCastsAndParens(expr);
    const qt = ClangAst.getQualType(unwrapped);
    const dqt = ClangAst.getDesugaredQualType(unwrapped);
    if (Types.isStlStringType(qt) or Types.isStlStringType(dqt)) return true;
    if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr")) {
        if (ClangAst.getRefDecl(unwrapped)) |rd| {
            return self.stl_string_ids.contains(ClangAst.getId(rd));
        }
    }
    return false;
}

/// Returns true when `expr` evaluates to `std::wstring` (`std::basic_string<wchar_t, ...>`).
pub fn isStlWStringExpr(self: *const CppTranslator, expr: std.json.Value) bool {
    const unwrapped = unwrapCastsAndParens(expr);
    const qt = ClangAst.getQualType(unwrapped);
    const dqt = ClangAst.getDesugaredQualType(unwrapped);
    if (Types.isStlWStringType(qt) or Types.isStlWStringType(dqt)) return true;
    if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr")) {
        if (ClangAst.getRefDecl(unwrapped)) |rd| {
            return self.stl_wstring_ids.contains(ClangAst.getId(rd));
        }
    }
    return false;
}

pub fn isStlOptionalExpr(self: *const CppTranslator, expr: std.json.Value) bool {
    const unwrapped = unwrapCastsAndParens(expr);
    if (Types.isStlOptionalType(ClangAst.getQualType(unwrapped)) or
        Types.isStlOptionalType(ClangAst.getDesugaredQualType(unwrapped))) return true;
    if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr")) {
        if (ClangAst.getRefDecl(unwrapped)) |rd| {
            return self.stl_optional_ids.contains(ClangAst.getId(rd));
        }
    }
    return false;
}

pub fn isSmartPtrExpr(self: *const CppTranslator, expr: std.json.Value) bool {
    _ = self;
    if (Types.isSmartPtrType(ClangAst.getQualType(expr)) or Types.isSmartPtrType(ClangAst.getDesugaredQualType(expr))) return true;
    const unwrapped = unwrapCastsAndParens(expr);
    return Types.isSmartPtrType(ClangAst.getQualType(unwrapped)) or Types.isSmartPtrType(ClangAst.getDesugaredQualType(unwrapped));
}

/// Returns true if `expr` has a sliceable container/array/string type
/// (`span`, `std::array`, fixed C array, `std::vector`/`DataVector`, or
/// string literal) — used to guard bare-name `Copy`/`Fill`/`fill` lifting
/// so unrelated user/external scalar functions are never hijacked.
pub fn isCopyableContainerExpr(self: *const CppTranslator, expr: std.json.Value) bool {
    const u = unwrapCastsAndParens(expr);
    const qt = ClangAst.getQualType(u);
    const dqt = ClangAst.getDesugaredQualType(u);
    return isSpanExpr(self, expr) or
        isStlVectorExpr(self, expr) or
        isStringLiteralExpr(u) or
        Types.isFixedArrayType(qt) or Types.isFixedArrayType(dqt) or
        Types.isStdArrayType(qt) or Types.isStdArrayType(dqt);
}

pub fn isNewArrayExpr(self: *const CppTranslator, expr: std.json.Value) bool {
    const unwrapped = unwrapCastsAndParens(expr);
    if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr")) {
        if (ClangAst.getRefDecl(unwrapped)) |rd| {
            return self.new_array_var_ids.contains(ClangAst.getId(rd));
        }
    }
    return false;
}

pub fn isNewSingleExpr(self: *const CppTranslator, expr: std.json.Value) bool {
    const unwrapped = unwrapCastsAndParens(expr);
    if (std.mem.eql(u8, ClangAst.getKind(unwrapped), "DeclRefExpr")) {
        if (ClangAst.getRefDecl(unwrapped)) |rd| {
            return self.new_single_var_ids.contains(ClangAst.getId(rd));
        }
    }
    return false;
}

pub fn isExprIndexedPtr(self: *const CppTranslator, expr: std.json.Value) bool {
    const unwrapped = unwrapCastsAndParens(expr);
    const k = ClangAst.getKind(unwrapped);
    if (std.mem.eql(u8, k, "DeclRefExpr")) {
        if (ClangAst.getRefDecl(unwrapped)) |rd| {
            const rid = ClangAst.getId(rd);
            // C++ reference-to-pointer (`T*&`, lowered to `*?*T`) always holds
            // a single-item `?*T` slot, never a many-item `[*]T` pointer.
            if (self.ref_var_ids.contains(rid)) return false;
            return self.indexed_ptr_ids.contains(rid);
        }
    } else if (std.mem.eql(u8, k, "MemberExpr")) {
        if (ClangAst.getReferencedMemberDeclId(unwrapped)) |mid| {
            // Match `renderExtRecordBody`: external struct fields are only emitted
            // as `[*]T` when present in `ext_indexed_field_ids` (otherwise `?*T`).
            if (mid.len > 0 and !self.user_decl_ids.contains(mid)) {
                return self.ext_indexed_field_ids.contains(mid);
            }
            return self.indexed_ptr_ids.contains(mid);
        }
    } else if (std.mem.eql(u8, k, "UnaryOperator")) {
        const op = ClangAst.getStr(unwrapped, "opcode") orelse "";
        const u_in = ClangAst.getInner(unwrapped);
        if ((std.mem.eql(u8, op, "++") or std.mem.eql(u8, op, "--")) and u_in.len >= 1) {
            return isExprIndexedPtr(self, u_in[0]);
        }
    }
    return false;
}

pub fn isExprIndexedOrArrayPtr(self: *const CppTranslator, expr: std.json.Value) bool {
    // A `Derived* -> Base*` conversion always yields a single-item `*Base`
    // pointer (`&arr[0].base`), never a many-item `[*]Base` pointer.
    if (unwrapToDerivedToBase(expr) != null) return false;
    return isExprIndexedPtr(self, expr) or isNewArrayExpr(self, expr);
}

pub fn isLiftedVoidCall(self: *const CppTranslator, raw_node: std.json.Value) bool {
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
                        isCopyableContainerExpr(self, inner[1]) and isCopyableContainerExpr(self, inner[2])) or
                    ((std.mem.eql(u8, cname, "Fill") or std.mem.eql(u8, cname, "fill")) and inner.len == 3 and
                        isCopyableContainerExpr(self, inner[1])) or
                    std.mem.eql(u8, cname, "ImmediateCrash") or
                    std.mem.eql(u8, cname, "__builtin_trap") or
                    std.mem.eql(u8, cname, "__builtin_va_end") or
                    std.mem.eql(u8, cname, "va_end") or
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
        if (isCheckedNumericExpr(self, inner[1]) and isCompoundAssignOpName(op_name)) {
            return true;
        }
        if (std.mem.eql(u8, op_name, "operator+=") and inner.len >= 3 and
            (isStlStringExpr(self, inner[1]) or isStlWStringExpr(self, inner[1])))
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
        if (m_inner.len > 0 and isStlVectorReceiverExpr(self, m_inner[0], ClangAst.getBool(inner[0], "isArrow"))) {
            return std.mem.eql(u8, mname, "push_back") or
                (std.mem.eql(u8, mname, "emplace_back") and inner.len == 2) or
                (std.mem.eql(u8, mname, "insert") and inner.len == 3) or
                std.mem.eql(u8, mname, "append") or
                std.mem.eql(u8, mname, "pop_back") or
                std.mem.eql(u8, mname, "clear") or
                std.mem.eql(u8, mname, "reserve");
        }
        if (m_inner.len > 0 and isStlOptionalExpr(self, m_inner[0])) {
            return std.mem.eql(u8, mname, "reset");
        }
        if (m_inner.len > 0 and isSmartPtrExpr(self, m_inner[0])) {
            return std.mem.eql(u8, mname, "Reset") or std.mem.eql(u8, mname, "reset");
        }
    }
    return false;
}

/// Counts explicit `ParmVarDecl` children on a function/method AST node so
/// unary vs binary overloaded operators (`operator*` -> `deref` vs `mul`)
/// disambiguate deterministically.
pub fn countParmVarDecls(node: std.json.Value) usize {
    var count: usize = 0;
    for (ClangAst.getInner(node)) |c| {
        if (std.mem.eql(u8, ClangAst.getKind(c), "ParmVarDecl")) count += 1;
    }
    return count;
}

/// Returns the Clang `referencedDecl.kind` for a call target expression
/// (unwrapping `ImplicitCastExpr(FunctionToPointerDecay)` and parens).
pub fn findCalleeRefKind(expr: std.json.Value) ?[]const u8 {
    const u = unwrapCastsAndParens(expr);
    if (std.mem.eql(u8, ClangAst.getKind(u), "DeclRefExpr")) {
        if (ClangAst.getRefDecl(u)) |rd| {
            const k = ClangAst.getKind(rd);
            if (k.len > 0) return k;
        }
    }
    return null;
}

/// Walks a `TypedefDecl`'s inner type nodes (`ElaboratedType` -> `RecordType` / `EnumType`)
/// to find the Clang ID of an anonymous struct/enum defined inline in `typedef struct { ... } Foo;`.
pub fn findTypedefTargetDeclId(node: std.json.Value) ?[]const u8 {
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

pub fn unwrapFunctionDecay(node: std.json.Value) std.json.Value {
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
pub fn unwrapVoidBitCast(node: std.json.Value) std.json.Value {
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
pub fn extractTypedElementCount(len_node: std.json.Value) ?TypedElementCount {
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

pub fn isTrivialExpr(node: std.json.Value) bool {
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
pub fn isStringLiteralExpr(node: std.json.Value) bool {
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

pub fn isFixedArrayDecayExpr(node: std.json.Value) bool {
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
    return std.mem.endsWith(u8, qt, "]") and !Types.isReferenceType(qt);
}

pub fn isAddressOfExpr(node: std.json.Value) bool {
    const u = unwrapCastsAndParens(node);
    return std.mem.eql(u8, ClangAst.getKind(u), "UnaryOperator") and
        std.mem.eql(u8, ClangAst.getStr(u, "opcode") orelse "", "&");
}

pub fn isNullLiteralExpr(node: std.json.Value) bool {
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

pub fn isLambdaMutable(lambda_node: std.json.Value) bool {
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

pub fn isStdInitializerListExpr(expr: std.json.Value) bool {
    const u = unwrapCastsAndParens(expr);
    const qt = ClangAst.getQualType(u);
    const dqt = ClangAst.getDesugaredQualType(u);
    return std.mem.find(u8, qt, "initializer_list<") != null or
        std.mem.find(u8, dqt, "initializer_list<") != null;
}

/// Returns true when an `InitListExpr` consists solely of `ImplicitValueInitExpr`
/// leaves (including recursively nested zero-init `InitListExpr`s such as
/// `struct stat s = {};` with nested `timespec` / `long[3]` members).
pub fn isAllImplicitZeroInit(node: std.json.Value) bool {
    const inner = ClangAst.getInner(node);
    for (inner) |c| {
        const ck = ClangAst.getKind(c);
        if (std.mem.eql(u8, ck, "ImplicitValueInitExpr")) continue;
        if (std.mem.eql(u8, ck, "InitListExpr") and isAllImplicitZeroInit(c)) continue;
        return false;
    }
    return true;
}

/// Returns true when `ident` appears in `haystack` delimited by non-identifier
/// characters on both sides (so `_P1` never false-matches `_P10`).
pub fn containsIdentToken(haystack: []const u8, ident: []const u8) bool {
    if (ident.len == 0 or haystack.len < ident.len) return false;
    var start: usize = 0;
    while (std.mem.findPos(u8, haystack, start, ident)) |pos| {
        const before_ok = pos == 0 or !Types.isIdentChar(haystack[pos - 1]);
        const after_pos = pos + ident.len;
        const after_ok = after_pos >= haystack.len or !Types.isIdentChar(haystack[after_pos]);
        if (before_ok and after_ok) return true;
        start = pos + 1;
    }
    return false;
}

/// Extracts the declared symbol name from a top-level rendered Zig decl snippet
/// (`pub const Name = ...;` or `pub fn Name(...)`), used by `NsEmitter.emit`
/// to prevent demanded `body_buf` members from colliding with nested decls.
pub fn extractTopDeclNameFromZigSnippet(snippet: []const u8) ?[]const u8 {
    const trimmed = std.mem.trimStart(u8, snippet, " \t\n");
    const rest = if (std.mem.startsWith(u8, trimmed, "pub const "))
        trimmed["pub const ".len..]
    else if (std.mem.startsWith(u8, trimmed, "pub fn "))
        trimmed["pub fn ".len..]
    else
        return null;
    var end: usize = 0;
    while (end < rest.len and Types.isIdentChar(rest[end])) : (end += 1) {}
    return if (end > 0) rest[0..end] else null;
}

pub fn isStrictNumericNode(node: std.json.Value) bool {
    return Types.isStrictNumericType(ClangAst.getQualType(node)) or
        Types.isStrictNumericType(ClangAst.getDesugaredQualType(node));
}

pub fn extractDeclOrMemberId(expr: std.json.Value) ?[]const u8 {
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

/// Walks past transparent wrappers (`ParenExpr`, `ExprWithCleanups`,
/// `MaterializeTemporaryExpr`, and `NoOp`/`LValueToRValue` casts) to locate an
/// inner `DerivedToBase` or `UncheckedDerivedToBase` cast node, if present.
pub fn unwrapToDerivedToBase(node: std.json.Value) ?std.json.Value {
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
            std.mem.eql(u8, k, "MaterializeTemporaryExpr") or
            std.mem.eql(u8, k, "CXXBindTemporaryExpr"))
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
pub fn unwrapTransparentForBase(node: std.json.Value) std.json.Value {
    var cur = node;
    while (true) {
        const k = ClangAst.getKind(cur);
        const in = ClangAst.getInner(cur);
        if (in.len == 0) return cur;
        if (std.mem.eql(u8, k, "ParenExpr") or
            std.mem.eql(u8, k, "ExprWithCleanups") or
            std.mem.eql(u8, k, "MaterializeTemporaryExpr") or
            std.mem.eql(u8, k, "CXXBindTemporaryExpr"))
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

/// Extracts `{ key, val }` expression nodes from a `m.insert({k, v})` or
/// `m.insert(std::make_pair(k, v))` argument (`InitListExpr`, `CXXConstructExpr`
/// of `std::pair`, or `CallExpr` to `std::make_pair`), peeling temporary/cast
/// wrappers including `CXXBindTemporaryExpr`.
pub fn extractMapInsertPairArgs(arg: std.json.Value) ?struct { key: std.json.Value, val: std.json.Value } {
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

/// Returns true when `expr` is a call to `std::begin(...)` / `std::end(...)`
/// (which lowers to a many-item pointer `(&arr)[0..].ptr [+ len]`).
pub fn isStdBeginEndCall(expr: std.json.Value) bool {
    const u = unwrapCastsAndParens(expr);
    if (!std.mem.eql(u8, ClangAst.getKind(u), "CallExpr")) return false;
    const in = ClangAst.getInner(u);
    if (in.len == 0) return false;
    const cname = findCalleeName(in[0]) orelse return false;
    return std.mem.eql(u8, cname, "begin") or std.mem.eql(u8, cname, "end") or
        std.mem.eql(u8, cname, "cbegin") or std.mem.eql(u8, cname, "cend");
}

/// Returns true when `node` is a wide `StringLiteral` (`L"..."` or `wchar_t[N]`).
pub fn isWideStringLiteral(node: std.json.Value) bool {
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
pub fn decodeWideStringLiteral(arena: Allocator, raw_c_quoted: []const u8) ![]const u32 {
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
pub fn formatWideCodepoints(arena: Allocator, cps: []const u32, fixed_len: ?usize) ![]const u8 {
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
pub fn extractConstantExprValue(node: std.json.Value) ?[]const u8 {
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

/// Returns true for empty statements (`NullStmt`) and C++17 `[[fallthrough]];`
/// `AttributedStmt` wrappers around a `NullStmt`, so empty stacked cases like
/// `case 1: [[fallthrough]]; case 2: ...` coalesce into one Zig switch prong.
pub fn isEmptyOrFallthroughStmt(node: std.json.Value) bool {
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

/// Returns true when a statement unconditionally terminates control flow
/// (`return`, `break`, `continue`, `throw`, exhaustive `if/else` where both
/// branches terminate, or `AttributedStmt` wrapping a terminating statement),
/// so a switch arm ending with it never emits unreachable `continue :sw_loop`.
pub fn stmtAlwaysTerminates(node: std.json.Value) bool {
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
pub fn stmtContainsSwitchBreak(node: std.json.Value) bool {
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
pub fn reencodeCStringLiteralForZig(arena: Allocator, raw_c_quoted: []const u8) !ReencodedZigString {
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
pub fn extractStdMoveArg(expr: std.json.Value) ?std.json.Value {
    const u = unwrapCastsAndParens(expr);
    if (!std.mem.eql(u8, ClangAst.getKind(u), "CallExpr")) return null;
    const inner = ClangAst.getInner(u);
    if (inner.len != 2) return null;
    const cname = findCalleeName(inner[0]) orelse return null;
    if (std.mem.eql(u8, cname, "move")) return inner[1];
    return null;
}

/// Returns true when `expr` denotes a C++ lvalue (copy source rather than prvalue/xvalue).
pub fn isLvalueExpr(expr: std.json.Value) bool {
    const vc = ClangAst.getStr(expr, "valueCategory") orelse "";
    if (std.mem.eql(u8, vc, "lvalue")) return true;
    const u = unwrapCastsAndParens(expr);
    const uvc = ClangAst.getStr(u, "valueCategory") orelse "";
    return std.mem.eql(u8, uvc, "lvalue");
}

/// Returns true when a `CallExpr` / `CXXMemberCallExpr` invokes a function whose
/// C++ return type is a reference (`T&` / `T (&)[N]`), so the Zig call already
/// yields a pointer (`*T` / `*[N]T`).
pub fn isCallReturningRef(expr: std.json.Value) bool {
    const u = unwrapCastsAndParens(expr);
    const k = ClangAst.getKind(u);
    if (!std.mem.eql(u8, k, "CallExpr") and !std.mem.eql(u8, k, "CXXMemberCallExpr")) return false;
    const inner = ClangAst.getInner(u);
    if (inner.len == 0) return false;
    const callee_u = unwrapCastsAndParens(inner[0]);
    const cqt = ClangAst.getQualType(callee_u);
    if (cqt.len > 0 and Types.isReferenceType(Types.extractReturnType(cqt))) return true;
    if (ClangAst.getRefDecl(callee_u)) |rd| {
        const rqt = ClangAst.getQualType(rd);
        if (rqt.len > 0 and Types.isReferenceType(Types.extractReturnType(rqt))) return true;
    }
    return false;
}

/// Distinguishes a 4th iterator/pointer argument (`std::equal(b1, e1, b2, e2)`)
/// from a 4th binary predicate (`std::equal(b1, e1, b2, pred)`).
pub fn isIteratorOrPtrExpr(expr: std.json.Value) bool {
    if (extractBeginEndTarget(expr) != null) return true;
    const u = unwrapCastsAndParens(expr);
    if (std.mem.eql(u8, ClangAst.getKind(u), "LambdaExpr")) return false;
    const dqt = ClangAst.getDesugaredQualType(expr);
    const qt = ClangAst.getQualType(expr);
    // Function pointers (`bool (*)(int, int)`) are predicates, NOT iterators!
    if (std.mem.find(u8, dqt, "(*)") != null or std.mem.find(u8, qt, "(*)") != null) return false;
    if (Types.isPointerType(dqt) or Types.isPointerType(qt)) return true;
    if (std.mem.find(u8, dqt, "iter") != null or std.mem.find(u8, qt, "iter") != null) return true;
    return false;
}

pub fn isPtrArithExpr(expr: std.json.Value) bool {
    const u = unwrapCastsAndParens(expr);
    if (!std.mem.eql(u8, ClangAst.getKind(u), "BinaryOperator")) return false;
    const op = ClangAst.getStr(u, "opcode") orelse "";
    return (std.mem.eql(u8, op, "+") or std.mem.eql(u8, op, "-")) and Types.isPointerType(ClangAst.getDesugaredQualType(u));
}

pub fn getBindingQualType(binding: std.json.Value) []const u8 {
    for (ClangAst.getInner(binding)) |c| {
        const qt = ClangAst.getQualType(c);
        if (qt.len > 0) return qt;
    }
    return "";
}

pub fn getBindingDesugaredQualType(binding: std.json.Value) []const u8 {
    for (ClangAst.getInner(binding)) |c| {
        const dqt = ClangAst.getDesugaredQualType(c);
        if (dqt.len > 0) return dqt;
    }
    return "";
}

/// Returns the struct field name accessed by a struct `BindingDecl` (whose child
/// expression is a `MemberExpr`), or `null` for tuple/pair/array bindings.
pub fn findBindingMemberFieldName(binding: std.json.Value) ?[]const u8 {
    for (ClangAst.getInner(binding)) |c| {
        if (std.mem.eql(u8, ClangAst.getKind(c), "MemberExpr")) {
            return ClangAst.getStr(c, "name");
        }
    }
    return null;
}

const BeginEndTarget = struct {
    target: std.json.Value,
    is_end: bool,
};

/// Recognizes `std::begin(x)` / `std::cbegin(x)` / `std::end(x)` / `std::cend(x)`
/// and member `x.begin()` / `x.cbegin()` / `x.end()` / `x.cend()`.
pub fn extractBeginEndTarget(expr: std.json.Value) ?BeginEndTarget {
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
pub fn sameSimpleTarget(a: std.json.Value, b: std.json.Value) bool {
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

pub fn findInitListInStdInitList(node: std.json.Value) ?std.json.Value {
    if (std.mem.eql(u8, ClangAst.getKind(node), "InitListExpr")) return node;
    for (ClangAst.getInner(node)) |c| {
        if (findInitListInStdInitList(c)) |found| return found;
    }
    return null;
}

pub fn isCompoundAssignOpName(op_name: []const u8) bool {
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

pub fn innerAssignOp(node: std.json.Value) bool {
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
pub fn unwrapArrayToPointerDecay(node: std.json.Value) std.json.Value {
    var cur = node;
    while (true) {
        const k = ClangAst.getKind(cur);
        const inner = ClangAst.getInner(cur);
        if (inner.len == 0) return cur;
        if (std.mem.eql(u8, k, "ParenExpr") or
            std.mem.eql(u8, k, "ExprWithCleanups") or
            std.mem.eql(u8, k, "MaterializeTemporaryExpr") or
            std.mem.eql(u8, k, "CXXBindTemporaryExpr"))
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

/// Returns true when `node` is a side-effect-free `(void)0` / `(void)x` discard
/// expression (such as the true branch of `ASSERT_HOST(cond)` -> `cond ? (void)0 : fail()`).
pub fn isTrivialVoidDiscardExpr(node: std.json.Value) bool {
    const k = ClangAst.getKind(node);
    if (std.mem.eql(u8, k, "ParenExpr") or std.mem.eql(u8, k, "ExprWithCleanups")) {
        const inner = ClangAst.getInner(node);
        return inner.len == 1 and isTrivialVoidDiscardExpr(inner[0]);
    }
    if (std.mem.eql(u8, k, "CStyleCastExpr") or std.mem.eql(u8, k, "CXXStaticCastExpr") or std.mem.eql(u8, k, "ImplicitCastExpr")) {
        const ck = ClangAst.getStr(node, "castKind") orelse "";
        if (std.mem.eql(u8, ck, "ToVoid")) {
            const inner = ClangAst.getInner(node);
            if (inner.len == 0) return true;
            const cu = unwrapCastsAndParens(inner[0]);
            const cuk = ClangAst.getKind(cu);
            return std.mem.eql(u8, cuk, "IntegerLiteral") or
                std.mem.eql(u8, cuk, "CXXBoolLiteralExpr") or
                std.mem.eql(u8, cuk, "CXXNullPtrLiteralExpr") or
                std.mem.eql(u8, cuk, "DeclRefExpr");
        }
    }
    if (std.mem.eql(u8, k, "IntegerLiteral")) return true;
    return false;
}

/// Returns true when `expr` is a `std::vector<bool>` element proxy (`__bit_reference`
/// / `__bit_const_reference` / `std::_Bit_reference`) whose lifted Zig type is `bool`.
pub fn isVectorBoolRefExpr(expr: std.json.Value) bool {
    const u = unwrapCastsAndParens(expr);
    const qt = ClangAst.getQualType(u);
    const dqt = ClangAst.getDesugaredQualType(u);
    return std.mem.find(u8, qt, "__bit_reference") != null or
        std.mem.find(u8, dqt, "__bit_reference") != null or
        std.mem.find(u8, qt, "__bit_const_reference") != null or
        std.mem.find(u8, dqt, "__bit_const_reference") != null or
        std.mem.find(u8, qt, "_Bit_reference") != null or
        std.mem.find(u8, dqt, "_Bit_reference") != null or
        std.mem.find(u8, qt, "vector<bool>::reference") != null or
        std.mem.find(u8, dqt, "vector<bool>::reference") != null;
}

/// Returns true when `expr` is a plain integer literal `0` (used to lower C-style
/// `ptr != 0` / `ptr == 0` to `ptr != null` / `ptr == null`).
pub fn isZeroIntLiteralExpr(expr: std.json.Value) bool {
    const u = unwrapCastsAndParens(expr);
    if (!std.mem.eql(u8, ClangAst.getKind(u), "IntegerLiteral")) return false;
    return std.mem.eql(u8, ClangAst.getStr(u, "value") orelse "", "0");
}

/// Returns true when `expr` lowers in Zig to a primitive scalar (`i32`, `f64`,
/// `bool`, `comptime_int`, or transparently-lifted `StrictNumeric<T>`) that
/// cannot have Zig methods like `.lt()` or `.logicalNot()`.
pub fn isPrimitiveOrLiftedScalarExpr(expr: std.json.Value) bool {
    if (isStrictNumericNode(expr)) return true;
    const u = unwrapCastsAndParens(expr);
    if (isStrictNumericNode(u)) return true;
    if (isNumericLiteral(u) or std.mem.eql(u8, ClangAst.getKind(u), "CXXBoolLiteralExpr")) return true;
    const dqt = ClangAst.getDesugaredQualType(expr);
    const qt = ClangAst.getQualType(expr);
    const clean = Types.stripTypeQualifiers(if (dqt.len > 0) dqt else qt);
    if (Types.mapPrimitiveType(clean) != null) return true;
    if (Types.isAnonymousEnumQualType(clean)) return true;
    return false;
}

pub fn isFalseLiteralExpr(node: std.json.Value) bool {
    const u = unwrapCastsAndParens(node);
    const k = ClangAst.getKind(u);
    if (std.mem.eql(u8, k, "CXXBoolLiteralExpr")) return !ClangAst.getBool(u, "value");
    if (std.mem.eql(u8, k, "IntegerLiteral")) return std.mem.eql(u8, ClangAst.getStr(u, "value") orelse "", "0");
    return false;
}

pub fn stmtCallsImmediateCrash(stmt: std.json.Value) bool {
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
pub fn unwrapCheckCond(node: std.json.Value) std.json.Value {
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

pub fn exprCallsAssertFail(node: std.json.Value) bool {
    const u = unwrapCastsAndParens(node);
    if (!std.mem.eql(u8, ClangAst.getKind(u), "CallExpr")) return false;
    const inner = ClangAst.getInner(u);
    if (inner.len == 0) return false;
    const cname = findCalleeName(inner[0]) orelse return false;
    return std.mem.eql(u8, cname, "__assert_fail") or
        std.mem.eql(u8, cname, "__assert_rtn") or
        std.mem.eql(u8, cname, "_wassert");
}

pub fn isAssignmentOp(op: []const u8) bool {
    return std.mem.eql(u8, op, "=") or
        std.mem.eql(u8, op, "+=") or std.mem.eql(u8, op, "-=") or
        std.mem.eql(u8, op, "*=") or std.mem.eql(u8, op, "/=") or
        std.mem.eql(u8, op, "%=") or std.mem.eql(u8, op, "&=") or
        std.mem.eql(u8, op, "|=") or std.mem.eql(u8, op, "^=") or
        std.mem.eql(u8, op, "<<=") or std.mem.eql(u8, op, ">>=");
}

pub fn getArgTypeQualType(node: std.json.Value) []const u8 {
    const obj = ClangAst.getObj(node) orelse return "";
    const at = obj.get("argType") orelse return "";
    return switch (at) {
        .string => |s| s,
        .object => ClangAst.getStr(at, "qualType") orelse "",
        else => "",
    };
}

pub fn findCompoundStmt(node: std.json.Value) ?std.json.Value {
    for (ClangAst.getInner(node)) |c| {
        if (std.mem.eql(u8, ClangAst.getKind(c), "CompoundStmt")) return c;
    }
    return null;
}

pub fn hasCompoundStmt(node: std.json.Value) bool {
    return findCompoundStmt(node) != null;
}

pub fn hasTemplateArgs(node: std.json.Value) bool {
    for (ClangAst.getInner(node)) |c| {
        if (std.mem.eql(u8, ClangAst.getKind(c), "TemplateArgument")) return true;
    }
    return false;
}

pub fn subtreeUsesThis(node: std.json.Value) bool {
    if (std.mem.eql(u8, ClangAst.getKind(node), "CXXThisExpr")) return true;
    for (ClangAst.getInner(node)) |c| {
        if (subtreeUsesThis(c)) return true;
    }
    return false;
}

/// Returns true if any `DeclRefExpr` inside `node` references `target_id`.
/// Used by `tryEmitRangeFor` to emit `|_|` when a counting loop ignores its
/// index variable (avoiding Zig's `error: unused capture`).
/// Returns true when `node` mutates variable `target_id` via assignment, compound
/// assignment, `++`/`--`, or non-const `&target` address-of. Used to prevent lifting
/// C++ `for (size_t i = 0; i < n; ++i)` loops that mutate `i` inside the body into
/// Zig `for (0..n) |i|` (where `i` is immutable).
pub fn subtreeMutatesDeclId(node: std.json.Value, target_id: []const u8) bool {
    const k = ClangAst.getKind(node);
    const inner = ClangAst.getInner(node);
    if (std.mem.eql(u8, k, "UnaryOperator") and inner.len >= 1) {
        const op = ClangAst.getStr(node, "opcode") orelse "";
        if ((std.mem.eql(u8, op, "++") or std.mem.eql(u8, op, "--") or std.mem.eql(u8, op, "&")) and
            exprIsDeclRef(inner[0], target_id))
        {
            return true;
        }
    } else if ((std.mem.eql(u8, k, "CompoundAssignOperator") or
        (std.mem.eql(u8, k, "BinaryOperator") and isAssignmentOp(ClangAst.getStr(node, "opcode") orelse ""))) and
        inner.len >= 1)
    {
        if (exprIsDeclRef(inner[0], target_id)) return true;
    }
    for (inner) |c| {
        if (subtreeMutatesDeclId(c, target_id)) return true;
    }
    return false;
}

pub fn subtreeUsesDeclId(node: std.json.Value, target_id: []const u8) bool {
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

pub fn unwrapCastsAndParens(node: std.json.Value) std.json.Value {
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

pub fn isBaseConstCast(member_expr: std.json.Value) bool {
    const inner = ClangAst.getInner(member_expr);
    if (inner.len == 0) return false;
    const base = inner[0];
    if (std.mem.eql(u8, ClangAst.getKind(base), "ImplicitCastExpr")) {
        return std.mem.startsWith(u8, ClangAst.getQualType(base), "const ");
    }
    return std.mem.startsWith(u8, ClangAst.getQualType(base), "const ");
}

pub fn isArgConstRef(arg: std.json.Value) bool {
    return std.mem.startsWith(u8, ClangAst.getQualType(arg), "const ");
}

pub fn isNumericLiteral(node: std.json.Value) bool {
    const k = ClangAst.getKind(node);
    return std.mem.eql(u8, k, "IntegerLiteral") or std.mem.eql(u8, k, "FloatingLiteral");
}

/// Returns true for a pure integer/character literal optionally wrapped in
/// `ConstantExpr` or `ParenExpr` (never unary `-` or `~`, which require
/// concrete integer typing when cast to unsigned).
pub fn isPlainIntLiteralExpr(node: std.json.Value) bool {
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

/// Returns a stable arena-unique identity pointer for a parsed JSON AST object
/// node so scoped expression substitution (`ReturnStmt` assignment splitting)
/// matches exact AST nodes without requiring Clang `"id"` strings on exprs.
pub fn astNodeIdentity(node: std.json.Value) ?*const anyopaque {
    if (node != .object) return null;
    if (node.object.entries.len == 0) return null;
    return @ptrCast(node.object.entries.bytes);
}

/// Returns true when `node` is a side-effect-free lvalue expression (`x`,
/// `this->field`, `s.a.b`) safe to reference after emitting an assignment.
pub fn isPureLvalueExpr(node: std.json.Value) bool {
    const k = ClangAst.getKind(node);
    if (std.mem.eql(u8, k, "DeclRefExpr") or std.mem.eql(u8, k, "CXXThisExpr")) return true;
    if (std.mem.eql(u8, k, "ParenExpr") or std.mem.eql(u8, k, "MemberExpr")) {
        const inner = ClangAst.getInner(node);
        return inner.len == 1 and isPureLvalueExpr(inner[0]);
    }
    if (std.mem.eql(u8, k, "ImplicitCastExpr")) {
        const ck = ClangAst.getStr(node, "castKind") orelse "";
        if (std.mem.eql(u8, ck, "NoOp") or std.mem.eql(u8, ck, "DerivedToBase") or std.mem.eql(u8, ck, "UncheckedDerivedToBase")) {
            const inner = ClangAst.getInner(node);
            return inner.len == 1 and isPureLvalueExpr(inner[0]);
        }
    }
    return false;
}

/// Returns true ONLY for plain non-negative integer/character literals (not
/// negated `-1` and not explicit `static_cast`/`CStyleCastExpr`), safe to pass
/// directly into typed integer slots like `@memset(u8_slice, 0)` without conversion.
pub fn isPlainNonNegIntLiteralExpr(node: std.json.Value) bool {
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
        return inner.len > 0 and isPlainNonNegIntLiteralExpr(inner[0]);
    }
    if (std.mem.eql(u8, k, "ImplicitCastExpr")) {
        const ck = ClangAst.getStr(node, "castKind") orelse "";
        if (std.mem.eql(u8, ck, "NoOp") or std.mem.eql(u8, ck, "IntegralCast")) {
            const inner = ClangAst.getInner(node);
            return inner.len > 0 and isPlainNonNegIntLiteralExpr(inner[0]);
        }
    }
    return false;
}

/// Returns true when `node` emits a Zig `comptime_int` expression (literals,
/// `ConstantExpr`, parens, unary `-`/`+`/`~`, comptime binary ops, or ternary
/// with comptime branches), which MUST be pinned via `@as(T, ...)` before
/// `@bitCast`, `@truncate`, shifts, or unsigned wrapping arithmetic.
/// Explicit casts (`CXXStaticCastExpr`/`CStyleCastExpr`) emit concretely-typed
/// Zig expressions and are NOT untyped `comptime_int`.
pub fn isComptimeIntExpr(node: std.json.Value) bool {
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
    if (std.mem.eql(u8, k, "ImplicitCastExpr")) {
        const ck = ClangAst.getStr(node, "castKind") orelse "";
        if (std.mem.eql(u8, ck, "NoOp") or std.mem.eql(u8, ck, "IntegralCast")) {
            const inner = ClangAst.getInner(node);
            return inner.len > 0 and isComptimeIntExpr(inner[0]);
        }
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
    return false;
}

/// Returns true when `node` emits a Zig `comptime_float` expression (floating
/// literal, `ConstantExpr`, parens, unary `-`/`+`, or literal float/int-to-float
/// cast), which must be pinned to a concrete float type in runtime ternaries.
pub fn isComptimeFloatExpr(node: std.json.Value) bool {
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

/// Recursively unwraps casts, parens, temporaries, single-arg constructors
/// (including `std::optional(v)` and copy/move ctors), and `std::move(v)` /
/// `std::forward(v)` calls in a `ReturnStmt` to locate the underlying returned
/// local variable ID so RAII/vector cleanup defers can be guarded cleanly.
pub fn extractReturnedVarId(expr: std.json.Value) ?[]const u8 {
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
        if (std.mem.eql(u8, k, "CXXOperatorCallExpr")) {
            const inner = ClangAst.getInner(cur);
            if (inner.len >= 3 and std.mem.eql(u8, findCalleeName(inner[0]) orelse "", "operator=")) {
                cur = inner[1];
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
pub fn formatZigStringLiteral(arena: Allocator, s: []const u8) ![]const u8 {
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

pub fn exprIsDeclRef(node: std.json.Value, target_id: []const u8) bool {
    const u = unwrapCastsAndParens(node);
    if (!std.mem.eql(u8, ClangAst.getKind(u), "DeclRefExpr")) return false;
    const rd = ClangAst.getRefDecl(u) orelse return false;
    return std.mem.eql(u8, ClangAst.getId(rd), target_id);
}

pub fn findCalleeRefId(callee_expr: std.json.Value) ?[]const u8 {
    const u = unwrapCastsAndParens(callee_expr);
    if (std.mem.eql(u8, ClangAst.getKind(u), "DeclRefExpr")) {
        if (ClangAst.getRefDecl(u)) |rd| return ClangAst.getId(rd);
    }
    return null;
}

pub fn findCalleeName(callee_expr: std.json.Value) ?[]const u8 {
    const u = unwrapCastsAndParens(callee_expr);
    if (std.mem.eql(u8, ClangAst.getKind(u), "DeclRefExpr")) {
        if (ClangAst.getRefDecl(u)) |rd| return ClangAst.getStr(rd, "name");
    }
    if (std.mem.eql(u8, ClangAst.getKind(u), "UnresolvedLookupExpr")) {
        return ClangAst.getStr(u, "name");
    }
    return null;
}

/// Unwraps transparent statement wrappers (`ExprWithCleanups`, `ParenExpr`, and
/// explicit `(void)(...)` `ToVoid` casts) so statement-position assignments like
/// `(void)(x += 2);` or `(x = 5);` lower directly to Zig assignment statements
/// without `_ = ` prefixes or value-yielding `blk_N:` expressions.
pub fn unwrapStmtExpr(node: std.json.Value) std.json.Value {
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

/// Returns true if `node` contains an `UnresolvedLookupExpr` or `DeclRefExpr`
/// referencing `name` (used alongside `subtreeUsesDeclId` for dependent
/// template range-for loop variables whose `isUsed` flag is unset by Clang).
pub fn subtreeUsesUnresolvedName(node: std.json.Value, name: []const u8) bool {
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
pub fn unwrapGtestStreamExpr(node: std.json.Value) std.json.Value {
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
pub fn extractNonTypeDefaultLiteral(arena: Allocator, node: std.json.Value) !?[]const u8 {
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
pub fn collectValuesCallArgs(arena: Allocator, node: std.json.Value, out: *std.ArrayList(std.json.Value)) !void {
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

/// Formats a boolean `TemplateArgument` value (`0`/`"false"` -> `"false"`,
/// non-zero/`-1`/`"true"` -> `"true"`).
pub fn formatBoolTemplateArg(arg_node: std.json.Value) []const u8 {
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
pub fn formatNonTypeArgValue(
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
pub fn formatTemplateArgIntegral(arena: Allocator, arg_node: std.json.Value) !?[]const u8 {
    if (ClangAst.getStr(arg_node, "value")) |s| return s;
    if (ClangAst.getInt(arg_node, "value")) |n| return try std.fmt.allocPrint(arena, "{d}", .{n});
    return null;
}
