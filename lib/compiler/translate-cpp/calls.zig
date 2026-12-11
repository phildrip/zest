//! Call, constructor, operator-call, and STL algorithm lowering.
//!
//! Lowers every C++ invocation form into idiomatic Zig calls:
//! - `CXXConstructExpr` and `pdfium::span` / `std::span` construction.
//! - `CXXMemberCallExpr` (lifted STL containers, strings, maps, sets,
//!   optional/smart pointers, VTable calls, and regular/forwarded methods).
//! - `CXXOperatorCallExpr` (overloaded subscript, dereference, comparison,
//!   stream, arithmetic, and assignment operators).
//! - Free/indirect `CallExpr`, default-argument resolution, argument
//!   marshaling, and `tryEmitLiftedStdCall` (`std::sort`, `std::copy`,
//!   `std::find`, `std::min`/`max`, `std::make_unique`, math/memory builtins,
//!   and GTest/GMock expectations).

const std = @import("std");
const ClangAst = @import("ClangAst.zig");
const Root = @import("CppTranslator.zig");
const CppTranslator = Root.CppTranslator;
const ExternalDecls = @import("external_decls.zig");
const Decls = @import("decls.zig");
const Stmts = @import("stmts.zig");
const Exprs = @import("exprs.zig");
const Types = @import("types.zig");
const AstUtils = @import("ast_utils.zig");

/// Resolves the Zig constructor overload name (`init`, `init_2`, ...) and Clang
/// `CXXConstructorDecl` ID for a user record or class template (stripping `<...>`
/// template argument lists and following user type aliases like `Point2f -> Point_<float>`).
pub fn resolveCtorByArity(
    self: *CppTranslator,
    qt: []const u8,
    dqt: []const u8,
    zig_ty: []const u8,
    arg_count: usize,
) !?[]const u8 {
    const clean_qt = Types.stripTypeQualifiers(qt);
    const clean_dqt = Types.stripTypeQualifiers(dqt);
    const candidates = [_][]const u8{
        clean_qt,
        clean_dqt,
        Types.bareNameAfterColons(clean_qt),
        Types.bareNameAfterColons(clean_dqt),
        zig_ty,
    };
    for (candidates) |cand| {
        if (cand.len == 0) continue;
        const k = try self.arena.print("{s}|{d}", .{ cand, arg_count });
        if (self.record_ctor_by_arity.contains(k)) return k;
        // Strip template argument list (`Point_<float>`, `Complex<_Tp>` -> `Point_`, `Complex`)
        // to match primary `ClassTemplateDecl` constructor keys!
        if (Types.findMatchingOpenAngle(cand)) |lt| {
            const head = std.mem.trim(u8, cand[0..lt], " \t");
            if (head.len > 0) {
                const kh = try self.arena.print("{s}|{d}", .{ head, arg_count });
                if (self.record_ctor_by_arity.contains(kh)) return kh;
                const bare_h = Types.bareNameAfterColons(head);
                const kbh = try self.arena.print("{s}|{d}", .{ bare_h, arg_count });
                if (self.record_ctor_by_arity.contains(kbh)) return kbh;
            }
        }
        // Strip Zig comptime call args (`Point_(f32)` -> `Point_`).
        if (std.mem.findScalar(u8, cand, '(')) |lp| {
            const head = std.mem.trim(u8, cand[0..lp], " \t");
            if (head.len > 0) {
                const kh = try self.arena.print("{s}|{d}", .{ head, arg_count });
                if (self.record_ctor_by_arity.contains(kh)) return kh;
                if (std.mem.findScalarLast(u8, head, '.')) |dp| {
                    const kbh = try self.arena.print("{s}|{d}", .{ head[dp + 1 ..], arg_count });
                    if (self.record_ctor_by_arity.contains(kbh)) return kbh;
                }
            }
        }
        // Follow user type aliases (`Point2f` -> `Point_<float>` -> `Point_`).
        if (self.user_type_alias_targets.get(cand)) |at| {
            const at_clean = Types.stripTypeQualifiers(at);
            if (Types.findMatchingOpenAngle(at_clean)) |lt| {
                const head = std.mem.trim(u8, at_clean[0..lt], " \t");
                if (head.len > 0) {
                    const kh = try self.arena.print("{s}|{d}", .{ head, arg_count });
                    if (self.record_ctor_by_arity.contains(kh)) return kh;
                    const bare_h = Types.bareNameAfterColons(head);
                    const kbh = try self.arena.print("{s}|{d}", .{ bare_h, arg_count });
                    if (self.record_ctor_by_arity.contains(kbh)) return kbh;
                }
            }
        }
    }
    if (self.template_type_names.get(clean_dqt)) |spec_nm| {
        const k3 = try self.arena.print("{s}|{d}", .{ spec_nm, arg_count });
        if (self.record_ctor_by_arity.contains(k3)) return k3;
    }
    return null;
}

/// Looks up `param_is_ref` flags for a method call by `(receiver_type, method_name, arity)`
/// when exact Clang `mdecl_id` lookup misses (e.g. calls on `ClassTemplateSpecializationDecl`
/// methods like `pt.dot(pt)` or `CXXDependentScopeMemberExpr` like `r.contains(*this)`).
pub fn lookupMethodRefFlagsByRecv(
    self: *CppTranslator,
    recv_qt: []const u8,
    recv_dqt: []const u8,
    method_name: []const u8,
    arity: usize,
) !?[]const bool {
    if (method_name.len == 0) return null;
    const raw_cands = [_][]const u8{
        Types.stripTypeQualifiers(Types.stripPtrRefQuals(recv_qt)),
        Types.stripTypeQualifiers(Types.stripPtrRefQuals(recv_dqt)),
    };
    for (raw_cands) |cand| {
        if (cand.len == 0) continue;
        const k1 = try self.arena.print("{s}|{s}|{d}", .{ cand, method_name, arity });
        if (self.method_param_is_ref_by_key.get(k1)) |rf| return rf;
        const bare = Types.bareNameAfterColons(cand);
        const kb = try self.arena.print("{s}|{s}|{d}", .{ bare, method_name, arity });
        if (self.method_param_is_ref_by_key.get(kb)) |rf| return rf;
        if (Types.findMatchingOpenAngle(cand)) |lt| {
            const head = std.mem.trim(u8, cand[0..lt], " \t");
            const kh = try self.arena.print("{s}|{s}|{d}", .{ head, method_name, arity });
            if (self.method_param_is_ref_by_key.get(kh)) |rf| return rf;
            const bare_h = Types.bareNameAfterColons(head);
            const kbh = try self.arena.print("{s}|{s}|{d}", .{ bare_h, method_name, arity });
            if (self.method_param_is_ref_by_key.get(kbh)) |rf| return rf;
        }
        if (self.user_type_alias_targets.get(cand) orelse self.user_type_alias_targets.get(bare)) |at| {
            const at_c = Types.stripTypeQualifiers(Types.stripPtrRefQuals(at));
            if (Types.findMatchingOpenAngle(at_c)) |lt| {
                const head = std.mem.trim(u8, at_c[0..lt], " \t");
                const kh = try self.arena.print("{s}|{s}|{d}", .{ head, method_name, arity });
                if (self.method_param_is_ref_by_key.get(kh)) |rf| return rf;
                const bare_h = Types.bareNameAfterColons(head);
                const kbh = try self.arena.print("{s}|{s}|{d}", .{ bare_h, method_name, arity });
                if (self.method_param_is_ref_by_key.get(kbh)) |rf| return rf;
            }
        }
    }
    return null;
}

pub fn emitConstructExpr(self: *CppTranslator, node: std.json.Value) anyerror!void {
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
    if (Types.isStrictNumericType(qt) or Types.isStrictNumericType(dqt)) {
        if (args.len >= 1) {
            try Exprs.emitExpr(self, args[0]);
        } else {
            try self.write("0");
        }
        return;
    }

    // `CheckedNumeric<T>` / `FX_SAFE_UINT32` construction -> `CheckedNumeric(T).init(x)`.
    // Pass through directly ONLY when copying the exact same `CheckedNumeric(T)` type;
    // cross-type construction (`FX_SAFE_SIZE_T(safe_u32)`) must call `.init(safe_u32)`.
    if (Types.isCheckedNumericType(qt) or Types.isCheckedNumericType(dqt)) {
        const zig_ty = try Types.translateType(self, if (Types.isCheckedNumericType(dqt)) dqt else qt, false);
        if (args.len == 1 and AstUtils.isCheckedNumericExpr(self, args[0])) {
            const arg_dqt = ClangAst.getDesugaredQualType(args[0]);
            const arg_qt = ClangAst.getQualType(args[0]);
            const arg_zig = try Types.translateType(self, if (Types.isCheckedNumericType(arg_dqt)) arg_dqt else arg_qt, false);
            if (std.mem.eql(u8, zig_ty, arg_zig)) {
                try Exprs.emitExpr(self, args[0]);
                return;
            }
        }
        if (args.len == 0) {
            try self.print("{s}.init(0)", .{zig_ty});
        } else {
            try self.print("{s}.init(", .{zig_ty});
            try Exprs.emitExpr(self, args[0]);
            try self.write(")");
        }
        return;
    }

    // `pdfium::span` / `pdfium::raw_span` / `std::span` / `std::string_view` / `std::wstring_view` -> Zig slice!
    if (Types.isSpanType(qt) or Types.isSpanType(dqt) or Types.isStringViewType(qt) or Types.isStringViewType(dqt) or Types.isStlWStringViewType(qt) or Types.isStlWStringViewType(dqt)) {
        try emitSpanConstruct(self, qt, dqt, args);
        return;
    }

    // `std::tuple<T1, T2, ...>` construction -> Zig tuple literal `@as(TupleT, .{ a, b, ... })`!
    if (Types.isStlTupleType(qt) or Types.isStlTupleType(dqt)) {
        const eff_qt = if (Types.shouldPreferDesugaredType(qt, dqt)) dqt else qt;
        const tup_ty = try Types.translateType(self, eff_qt, false);
        if (args.len == 0) {
            self.uses_default_init = true;
            try self.print("zestDefaultInit({s})", .{tup_ty});
            return;
        }
        if (args.len == 1) {
            // Only treat 1-arg construction as a copy/move pass-through when `args[0]`
            // has the exact same tuple Zig type — NOT for 1-element nested tuples like
            // `std::tuple<std::tuple<int, int>> outer(inner)`.
            const a0_u = AstUtils.unwrapCastsAndParens(args[0]);
            const a0_qt = ClangAst.getQualType(a0_u);
            const a0_dqt = ClangAst.getDesugaredQualType(a0_u);
            const a0_eff = if (Types.shouldPreferDesugaredType(a0_qt, a0_dqt)) a0_dqt else a0_qt;
            const a0_zig = try Types.translateType(self, a0_eff, false);
            const target_desug_zig = try Types.translateType(self, if (dqt.len > 0) dqt else qt, false);
            const a0_desug_zig = try Types.translateType(self, if (a0_dqt.len > 0) a0_dqt else a0_qt, false);
            if (std.mem.eql(u8, tup_ty, a0_zig) or std.mem.eql(u8, target_desug_zig, a0_desug_zig)) {
                try Exprs.emitExpr(self, args[0]);
                return;
            }
        }
        try self.print("@as({s}, .{{ ", .{tup_ty});
        for (args, 0..) |arg, idx| {
            if (idx > 0) try self.write(", ");
            try Exprs.emitExpr(self, arg);
        }
        try self.write(" })");
        return;
    }

    // `std::pair<T1, T2>` construction -> `@as(PairT, .{ .first = a, .second = b })`!
    if (Types.isStlPairType(qt) or Types.isStlPairType(dqt)) {
        const eff_qt = if (Types.shouldPreferDesugaredType(qt, dqt)) dqt else qt;
        const pair_ty = try Types.translateType(self, eff_qt, false);
        if (args.len == 0) {
            self.uses_default_init = true;
            try self.print("zestDefaultInit({s})", .{pair_ty});
            return;
        }
        if (args.len == 1) {
            const a0_u = AstUtils.unwrapCastsAndParens(args[0]);
            const a0_qt = ClangAst.getQualType(a0_u);
            const a0_dqt = ClangAst.getDesugaredQualType(a0_u);
            const target_desug_zig = try Types.translateType(self, if (dqt.len > 0) dqt else qt, false);
            const a0_desug_zig = try Types.translateType(self, if (a0_dqt.len > 0) a0_dqt else a0_qt, false);
            if (std.mem.eql(u8, target_desug_zig, a0_desug_zig)) {
                try Exprs.emitExpr(self, args[0]);
                return;
            }
        }
        if (args.len == 2) {
            try self.print("@as({s}, .{{ .first = ", .{pair_ty});
            try Exprs.emitExpr(self, args[0]);
            try self.write(", .second = ");
            try Exprs.emitExpr(self, args[1]);
            try self.write(" })");
            return;
        }
    }

    // `std::string` / `std::wstring` construction -> `std.ArrayListUnmanaged(u8|i32)`
    // via `zest_str` / `zest_wstr` (maintaining trailing-NUL invariant and safe deep-copy / move ownership).
    if (Types.isAnyStlStringType(qt) or Types.isAnyStlStringType(dqt)) {
        if (args.len == 0) {
            try self.write(".empty");
            return;
        }
        const is_wide = Types.isStlWStringType(qt) or Types.isStlWStringType(dqt);
        const helper = if (is_wide) "zest_wstr" else "zest_str";
        self.uses_std = true;
        if (is_wide) self.uses_wstring_helpers = true else self.uses_string_helpers = true;
        if (args.len == 1) {
            if (AstUtils.extractStdMoveArg(args[0])) |moved_src| {
                try Exprs.emitMoveResetExpr(self, moved_src);
                return;
            }
            const arg_same_str = if (is_wide) AstUtils.isStlWStringExpr(self, args[0]) else AstUtils.isStlStringExpr(self, args[0]);
            if (arg_same_str) {
                // Prvalue temporary (`makeStr()`, `CXXConstructExpr`) moves directly;
                // lvalue (`std::string b = a;`) deep-clones to avoid double-free / aliasing!
                if (AstUtils.isLvalueExpr(args[0])) {
                    try self.print("{s}.fromSlice((", .{helper});
                    try Exprs.emitExpr(self, args[0]);
                    try self.write(").items)");
                } else {
                    try Exprs.emitExpr(self, args[0]);
                }
                return;
            }
            const a0 = AstUtils.unwrapCastsAndParens(args[0]);
            if (AstUtils.isStringLiteralExpr(a0)) {
                // Use `fromCStr` on 1-arg string literals so embedded `\0`
                // obeys C++ `basic_string(const CharT*)` `traits::length` semantics.
                try self.print("{s}.fromCStr(", .{helper});
                try Exprs.emitExpr(self, a0);
                try self.write(")");
            } else if (AstUtils.isSpanExpr(self, args[0])) {
                try self.print("{s}.fromSlice(", .{helper});
                try Exprs.emitExpr(self, args[0]);
                try self.write(")");
            } else if (AstUtils.isFixedArrayDecayExpr(args[0])) {
                const base_arr = AstUtils.unwrapArrayToPointerDecay(args[0]);
                try self.print("{s}.fromCStr(&", .{helper});
                try Exprs.emitExpr(self, base_arr);
                try self.write(")");
            } else {
                try self.print("{s}.fromCStr(", .{helper});
                try Exprs.emitExpr(self, args[0]);
                try self.write(")");
            }
            return;
        }
        if (args.len == 2) {
            const a0_dqt = ClangAst.getDesugaredQualType(args[0]);
            if (Types.isIntegralCppType(a0_dqt)) {
                // `std::basic_string(count, ch)`
                try self.print("{s}.fromFill(", .{helper});
                try Exprs.emitIndexExpr(self, args[0]);
                try self.write(", ");
                try Exprs.emitExpr(self, args[1]);
                try self.write(")");
                return;
            }
            // `std::basic_string(ptr, len)` or `(first, last)`
            try self.print("{s}.fromSlice(", .{helper});
            if (Types.isIntegralCppType(ClangAst.getDesugaredQualType(args[1]))) {
                try self.write("(");
                try Exprs.emitSliceTarget(self, args[0]);
                try self.write(")[0..");
                try Exprs.emitIndexExpr(self, args[1]);
                try self.write("]");
            } else {
                try Exprs.emitPointerRangeSlice(self, args[0], args[1], false);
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
    if (Types.isStlVectorType(qt) or Types.isStlVectorType(dqt) or Types.isStlU16StringType(qt) or Types.isStlU16StringType(dqt)) {
        if (args.len == 0) {
            try self.write(".empty");
            return;
        }
        if (args.len == 1) {
            const a0_u = AstUtils.unwrapCastsAndParens(args[0]);
            if (std.mem.eql(u8, ClangAst.getKind(a0_u), "CXXStdInitializerListExpr")) {
                self.uses_std = true;
                const vec_qt = if (Types.isStlVectorType(dqt)) dqt else qt;
                const vec_ty = try Types.translateType(self, vec_qt, false);
                const elem_ty = try Types.extractVectorElemZigType(self, vec_qt);
                const lbl = try self.allocBlkLabel();
                try self.print("({s}: {{ var _v: {s} = .empty; _v.appendSlice({s}.heap.c_allocator, &[_]{s}{{ ", .{
                    lbl,
                    vec_ty,
                    self.std_alias,
                    elem_ty,
                });
                if (AstUtils.findInitListInStdInitList(a0_u)) |il| {
                    for (ClangAst.getInner(il), 0..) |elem, eidx| {
                        if (eidx > 0) try self.write(", ");
                        try Exprs.emitExpr(self, elem);
                    }
                }
                try self.print(" }}) catch @panic(\"OOM\"); break :{s} _v; }})", .{lbl});
                return;
            }
            if (AstUtils.extractStdMoveArg(args[0])) |moved_src| {
                try Exprs.emitMoveResetExpr(self, moved_src);
                return;
            }
            if (Types.isCopyOrMoveCtor(ctor_ty, qt) or AstUtils.isStlVectorExpr(self, args[0])) {
                if (AstUtils.isLvalueExpr(args[0])) {
                    self.uses_std = true;
                    const vec_ty = try Types.translateType(self, if (Types.isStlVectorType(dqt)) dqt else qt, false);
                    const lbl = try self.allocBlkLabel();
                    try self.print("({s}: {{ var _v: {s} = .empty; _v.appendSlice({s}.heap.c_allocator, (", .{
                        lbl,
                        vec_ty,
                        self.std_alias,
                    });
                    try Exprs.emitExpr(self, args[0]);
                    try self.print(").items) catch @panic(\"OOM\"); break :{s} _v; }})", .{lbl});
                } else {
                    try Exprs.emitExpr(self, args[0]);
                }
                return;
            }
            self.uses_std = true;
            self.uses_default_init = true;
            const vec_ty = try Types.translateType(self, if (Types.isStlVectorType(dqt)) dqt else qt, false);
            const lbl = try self.allocBlkLabel();
            try self.print("({s}: {{ var _v: {s} = .empty; _v.resize({s}.heap.c_allocator, ", .{
                lbl,
                vec_ty,
                self.std_alias,
            });
            try Exprs.emitIndexExpr(self, args[0]);
            try self.print(") catch @panic(\"OOM\"); for (_v.items) |*_e| _e.* = zestDefaultInit(@TypeOf(_e.*)); break :{s} _v; }})", .{lbl});
            return;
        }
        if (args.len == 2) {
            self.uses_std = true;
            const vec_ty = try Types.translateType(self, if (Types.isStlVectorType(dqt)) dqt else qt, false);
            const lbl = try self.allocBlkLabel();
            if (Types.isIntegralCppType(ClangAst.getDesugaredQualType(args[0]))) {
                // `std::vector<T>(count, fill_val)`
                try self.print("({s}: {{ var _v: {s} = .empty; _v.resize({s}.heap.c_allocator, ", .{
                    lbl,
                    vec_ty,
                    self.std_alias,
                });
                try Exprs.emitIndexExpr(self, args[0]);
                try self.write(") catch @panic(\"OOM\"); @memset(_v.items, ");
                try Exprs.emitExpr(self, args[1]);
                try self.print("); break :{s} _v; }})", .{lbl});
            } else {
                // `std::vector<T>(first, last)` range constructor (e.g. `std::begin(a), std::end(a)` or `ptr, ptr + n`)
                try self.print("({s}: {{ var _v: {s} = .empty; _v.appendSlice({s}.heap.c_allocator, ", .{
                    lbl,
                    vec_ty,
                    self.std_alias,
                });
                try Exprs.emitPointerRangeSlice(self, args[0], args[1], false);
                try self.print(") catch @panic(\"OOM\"); break :{s} _v; }})", .{lbl});
            }
            return;
        }
    }

    // `std::map<K, V>` / `std::unordered_map<K, V>` / `std::set<K>` construction:
    // - 0 args -> `.empty`
    // - `std::initializer_list` (`std::set<int> s{10, 20};`, `std::map<K,V> m{{k,v}};`)
    //   -> allocate `.empty` and insert each element in a labeled block
    // - 1 arg `std::move(src)` or rvalue move ctor (`&&`, e.g. `return m;`) -> O(1) transfer & reset `src = .empty`
    // - 1 arg lvalue map copy ctor -> deep clone via `zest_map.clone(&src)`
    // - 1 arg prvalue map -> move elision pass-through
    if (Types.isStlMapType(qt) or Types.isStlMapType(dqt) or Types.isStlSetType(qt) or Types.isStlSetType(dqt)) {
        if (args.len == 0) {
            try self.write(".empty");
            return;
        }
        if (args.len >= 1) {
            const a0_u = AstUtils.unwrapCastsAndParens(args[0]);
            if (std.mem.eql(u8, ClangAst.getKind(a0_u), "CXXStdInitializerListExpr")) {
                const is_set = Types.isStlSetType(qt) or Types.isStlSetType(dqt);
                const is_str_set = is_set and (Types.isStlStringKeySetType(qt) or Types.isStlStringKeySetType(dqt));
                const is_str_map = !is_set and (Types.isStlStringKeyMapType(qt) or Types.isStlStringKeyMapType(dqt));
                const map_qt = if (Types.isStlMapType(dqt) or Types.isStlSetType(dqt)) dqt else qt;
                const map_ty = try Types.translateType(self, map_qt, false);
                const lbl = try self.allocBlkLabel();
                self.uses_std = true;
                try self.print("({s}: {{ var _m: {s} = .empty; ", .{ lbl, map_ty });
                if (AstUtils.findInitListInStdInitList(a0_u)) |il| {
                    for (ClangAst.getInner(il)) |elem| {
                        if (is_set) {
                            // Use `zest_map.insertSet` with `emitMapKeyArg` so `std::set<std::string>`
                            // dupes keys onto `c_allocator` (matching `defer zest_map.deinit(&s)`).
                            self.uses_map_helpers = true;
                            try self.write("_ = zest_map.insertSet(&_m, ");
                            try Exprs.emitMapKeyArg(self, elem, is_str_set);
                            try self.write("); ");
                        } else if (AstUtils.extractMapInsertPairArgs(elem)) |kv| {
                            self.uses_map_helpers = true;
                            try self.write("_ = zest_map.insert(&_m, ");
                            try Exprs.emitMapKeyArg(self, kv.key, is_str_map);
                            try self.write(", ");
                            try Exprs.emitMapValArg(self, kv.val);
                            try self.write("); ");
                        } else {
                            const eu = AstUtils.unwrapCastsAndParens(elem);
                            const ein = ClangAst.getInner(eu);
                            if (std.mem.eql(u8, ClangAst.getKind(eu), "InitListExpr") and ein.len == 2) {
                                self.uses_map_helpers = true;
                                try self.write("_ = zest_map.insert(&_m, ");
                                try Exprs.emitMapKeyArg(self, ein[0], is_str_map);
                                try self.write(", ");
                                try Exprs.emitMapValArg(self, ein[1]);
                                try self.write("); ");
                            }
                        }
                    }
                }
                try self.print("break :{s} _m; }})", .{lbl});
                return;
            }
        }
        if (args.len == 1) {
            if (AstUtils.extractStdMoveArg(args[0])) |moved_src| {
                try Exprs.emitMoveResetExpr(self, moved_src);
                return;
            }
            if (std.mem.find(u8, ctor_ty, "&&") != null) {
                try Exprs.emitMoveResetExpr(self, args[0]);
                return;
            }
            if (Types.isCopyOrMoveCtor(ctor_ty, qt) or Types.isCopyOrMoveCtor(ctor_ty, dqt) or AstUtils.isStlMapExpr(self, args[0])) {
                if (AstUtils.isLvalueExpr(args[0])) {
                    self.uses_map_helpers = true;
                    try self.write("zest_map.clone(");
                    try Exprs.emitMapPtrExpr(self, args[0], false);
                    try self.write(")");
                } else {
                    try Exprs.emitExpr(self, args[0]);
                }
                return;
            }
        }
    }

    // `std::optional<T>` construction -> `null` or inner value!
    if (Types.isStlOptionalType(qt) or Types.isStlOptionalType(dqt)) {
        if (args.len == 0) {
            try self.write("null");
            return;
        }
        const a0 = AstUtils.unwrapCastsAndParens(args[0]);
        if (std.mem.find(u8, ClangAst.getQualType(a0), "nullopt_t") != null) {
            try self.write("null");
            return;
        }
        try Exprs.emitExpr(self, args[0]);
        return;
    }

    // `pdfium::UnownedPtr<T>` / `pdfium::RetainPtr<T>` / `std::unique_ptr<T>` -> `null` or pointer!
    if (Types.isSmartPtrType(qt) or Types.isSmartPtrType(dqt)) {
        if (args.len == 0) {
            try self.write("null");
            return;
        }
        const dst_inner_opt = Types.extractSmartPtrInner(dqt) orelse Types.extractSmartPtrInner(qt);
        if (dst_inner_opt) |dst_sp| {
            var d_it = Types.splitTopLevelCommas(dst_sp);
            const dst_first = std.mem.trim(u8, d_it.next() orelse dst_sp, " \t");
            // Array smart pointer `std::unique_ptr<T[]>(raw_ptr)` lowers to `?[*]T`;
            // bridge single-item `?*T` constructor argument via `@ptrCast(...)`.
            if (std.mem.endsWith(u8, dst_first, "[]")) {
                const a0 = args[0];
                if (!AstUtils.isSmartPtrExpr(self, a0) and !AstUtils.isExprIndexedPtr(self, a0) and !AstUtils.isNewArrayExpr(self, a0) and !AstUtils.isNullLiteralExpr(a0) and
                    (Types.isPointerType(ClangAst.getQualType(a0)) or Types.isPointerType(ClangAst.getDesugaredQualType(a0))))
                {
                    try self.write("@ptrCast(");
                    try Exprs.emitExpr(self, a0);
                    try self.write(")");
                    return;
                }
                try Exprs.emitExpr(self, a0);
                return;
            }
            // Converting smart-pointer constructor `unique_ptr<Base>(unique_ptr<Derived>)` /
            // `RetainPtr<Base>(RetainPtr<Derived>)`: project through `.base` chain!
            const a0_qt = ClangAst.getQualType(args[0]);
            const a0_dqt = ClangAst.getDesugaredQualType(args[0]);
            const src_inner_opt: ?[]const u8 = blk_si: {
                if (Types.extractSmartPtrInner(a0_dqt) orelse Types.extractSmartPtrInner(a0_qt)) |sp| {
                    var s_it = Types.splitTopLevelCommas(sp);
                    break :blk_si std.mem.trim(u8, s_it.next() orelse sp, " \t");
                }
                if (Types.isPointerType(a0_dqt)) break :blk_si Types.stripPtrRefQuals(a0_dqt);
                if (Types.isPointerType(a0_qt)) break :blk_si Types.stripPtrRefQuals(a0_qt);
                break :blk_si null;
            };
            if (src_inner_opt) |src_first| {
                const dst_clean = Types.stripTypeQualifiers(dst_first);
                const src_clean = Types.stripTypeQualifiers(src_first);
                if (dst_clean.len > 0 and src_clean.len > 0 and
                    !std.mem.eql(u8, dst_clean, src_clean) and
                    !std.mem.eql(u8, Types.bareNameAfterColons(dst_clean), Types.bareNameAfterColons(src_clean)))
                {
                    // Converting smart-pointer to a pure VTable interface (`std::unique_ptr<Iface>`
                    // lowered to `?Iface` fat pointer, NOT a raw Zig pointer): invoke the concrete
                    // class's `.as<Iface>()` adapter instead of invalid `@ptrCast` onto a struct!
                    if (self.vtable_interfaces.get(dst_clean) orelse self.vtable_interfaces.get(Types.bareNameAfterColons(dst_clean))) |viface| {
                        const as_name = try Types.makeAsInterfaceMethodName(self.arena, viface.name);
                        if (AstUtils.isNullLiteralExpr(args[0])) {
                            try self.write("null");
                        } else if (AstUtils.exprProducesOptionalPtr(self, args[0])) {
                            try self.write("(if (");
                            try Exprs.emitExpr(self, args[0]);
                            try self.print(") |_p| _p.{s}() else null)", .{try Types.escapeZigIdent(self.arena, as_name)});
                        } else {
                            try self.write("(");
                            try Exprs.emitExpr(self, args[0]);
                            try self.print(").{s}()", .{try Types.escapeZigIdent(self.arena, as_name)});
                        }
                        return;
                    }
                    if (try Exprs.findConcreteBaseFieldChain(self, src_clean, dst_clean)) |chain| {
                        if (AstUtils.exprProducesOptionalPtr(self, args[0])) {
                            try self.write("(if (");
                            try Exprs.emitExpr(self, args[0]);
                            try self.write(") |_p| &_p");
                            try Exprs.emitFieldChain(self, chain);
                            try self.write(" else null)");
                        } else {
                            try self.write("&(");
                            try Exprs.emitExpr(self, args[0]);
                            try self.write(")");
                            try Exprs.emitFieldChain(self, chain);
                        }
                        return;
                    } else if (!AstUtils.isNullLiteralExpr(args[0])) {
                        // External class hierarchy (`std::unique_ptr<ExtBase>(std::unique_ptr<ExtDerived>)`):
                        // skipped headers don't emit `.base` fields, so bridge via `@as(DstPtr, @ptrCast(...))`
                        // (adding `@alignCast` only when target is not `anyopaque`), ONLY when
                        // the source and destination Zig pointer types actually differ (avoiding
                        // spurious casts when `dqt` merely desugared a typedef like `uint64_t` -> `unsigned long`).
                        const eff_dst_qt = if (Types.shouldPreferDesugaredType(qt, dqt)) dqt else qt;
                        const dst_sp_zig = try Types.translateType(self, eff_dst_qt, false);
                        const eff_src_qt = if (Types.shouldPreferDesugaredType(a0_qt, a0_dqt)) a0_dqt else a0_qt;
                        const src_sp_zig = try Types.translateType(self, eff_src_qt, false);
                        if (std.mem.eql(u8, dst_sp_zig, src_sp_zig)) {
                            try Exprs.emitExpr(self, args[0]);
                            return;
                        }
                        const sp_allow_ac = std.mem.find(u8, dst_sp_zig, "anyopaque") == null;
                        try self.print("@as({s}, {s}", .{ dst_sp_zig, if (sp_allow_ac) "@ptrCast(@alignCast(" else "@ptrCast(" });
                        try Exprs.emitExpr(self, args[0]);
                        try self.write(if (sp_allow_ac) ")))" else "))");
                        return;
                    }
                }
            }
        }
        try Exprs.emitExpr(self, args[0]);
        return;
    }

    // Copy/move construction of a lifted STL slice/array or trivial single-arg copy ctor
    // lowers directly to the value expression itself (checking both `qt` and desugared `dqt`
    // so member typedefs like `using SizeType = SizeF;` match `SizeTemplate<float>`).
    if (args.len == 1 and (Types.isStlLiftedType(qt) or Types.isStlLiftedType(dqt) or
        Types.isCopyOrMoveCtor(ctor_ty, qt) or Types.isCopyOrMoveCtor(ctor_ty, dqt)))
    {
        try Exprs.emitExpr(self, args[0]);
        return;
    }

    // Implicit default construction of an array of owning STL containers
    // (`std::string arr[2];`, `std::vector<int> arr[2];`) MUST default-init
    // each element via `zestDefaultInit` rather than leaving garbage `undefined`.
    if (args.len == 0 and (Types.isFixedArrayType(qt) or Types.isFixedArrayType(dqt))) {
        const arr_ty = try Types.translateType(self, if (dqt.len > 0) dqt else qt, false);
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
    if (inner.len == 0 and !AstUtils.typeHasConstructor(self, qt)) {
        const clean_qt = Types.stripTypeQualifiers(qt);
        const clean_dqt = Types.stripTypeQualifiers(dqt);
        if (Decls.recordTypeHasOwnedFields(self, clean_qt, 0) or Decls.recordTypeHasOwnedFields(self, clean_dqt, 0)) {
            self.uses_default_init = true;
            const rec_zig = try Types.translateType(self, qt, false);
            try self.print("zestDefaultInit({s})", .{rec_zig});
            return;
        }
        try self.write("undefined");
        return;
    }

    // `std::mt19937` / `std::mt19937_64` construction -> `ZestMt19937{}` or `ZestMt19937.init(seed)`.
    if (Types.isStdMt19937Type(qt) or Types.isStdMt19937Type(dqt)) {
        self.uses_mt19937 = true;
        if (args.len == 0) {
            try self.write(".{}");
        } else {
            try self.write("ZestMt19937.init(");
            try Exprs.emitExpr(self, args[0]);
            try self.write(")");
        }
        return;
    }

    // Pass through 1-arg STL iterator converting constructors (e.g. `const_iterator(iterator)`,
    // `std::__map_const_iterator(__map_iterator)`, `std::__wrap_iter(iter)`).
    if (args.len == 1 and (Types.isStlIterType(qt) or Types.isStlIterType(dqt))) {
        try Exprs.emitExpr(self, args[0]);
        return;
    }

    // User-defined Zig `init(...)` constructors take all declared parameters,
    // so pass full `inner` arguments (preserving `CXXDefaultArgExpr` defaults!)
    // rather than `args` which only stripped trailing allocator defaults for STL types.
    const user_args = inner;
    const eff_ctor_qt = if (Types.shouldPreferDesugaredType(qt, dqt) or
        ExternalDecls.shouldPreferDesugaredReturnType(self, qt, dqt)) dqt else qt;
    const zig_ty = try Types.translateType(self, eff_ctor_qt, false);
    // Prefer exact `(record_name | ctor_signature)` match so overloaded same-arity
    // constructors (e.g. `DualStream(ExtStreamBase*, int)` vs `DualStream(vector<u8>, int)`)
    // select the exact `init` vs `init_2` overload instead of colliding on arity.
    const ctor_sig_key: ?[]const u8 = if (ctor_ty.len > 0) blk_sig: {
        const clean_qt = Types.stripTypeQualifiers(qt);
        const clean_dqt = Types.stripTypeQualifiers(dqt);
        const sk1 = try self.arena.print("{s}|{s}", .{ clean_qt, ctor_ty });
        if (self.record_ctor_by_sig.contains(sk1)) break :blk_sig sk1;
        const sk2 = try self.arena.print("{s}|{s}", .{ clean_dqt, ctor_ty });
        if (self.record_ctor_by_sig.contains(sk2)) break :blk_sig sk2;
        const bare_qt = Types.bareNameAfterColons(clean_qt);
        const sk_bare = try self.arena.print("{s}|{s}", .{ bare_qt, ctor_ty });
        if (self.record_ctor_by_sig.contains(sk_bare)) break :blk_sig sk_bare;
        if (self.template_type_names.get(clean_dqt)) |spec_nm| {
            const sk3 = try self.arena.print("{s}|{s}", .{ spec_nm, ctor_ty });
            if (self.record_ctor_by_sig.contains(sk3)) break :blk_sig sk3;
        }
        const sk4 = try self.arena.print("{s}|{s}", .{ zig_ty, ctor_ty });
        if (self.record_ctor_by_sig.contains(sk4)) break :blk_sig sk4;
        // Match overloaded template constructors by normalized signature (`<...>` -> `<>`),
        // e.g. `Rect_<float>(const Point_<float>&, const Point_<float>&)` -> `Rect_|void (const Point_<> &, const Point_<> &)`.
        const norm_ct = try Types.normalizeTemplateCtorSig(self.arena, ctor_ty);
        for ([_][]const u8{ clean_qt, clean_dqt, bare_qt }) |cand| {
            if (cand.len == 0) continue;
            const head = if (Types.findMatchingOpenAngle(cand)) |lt|
                Types.bareNameAfterColons(std.mem.trim(u8, cand[0..lt], " \t"))
            else
                Types.bareNameAfterColons(cand);
            if (head.len > 0) {
                const nsk = try self.arena.print("{s}|{s}", .{ head, norm_ct });
                if (self.record_ctor_by_sig.contains(nsk)) break :blk_sig nsk;
            }
            if (self.user_type_alias_targets.get(cand) orelse self.user_type_alias_targets.get(head)) |at| {
                const at_c = Types.stripTypeQualifiers(at);
                if (Types.findMatchingOpenAngle(at_c)) |lt| {
                    const ah = Types.bareNameAfterColons(std.mem.trim(u8, at_c[0..lt], " \t"));
                    const nsk = try self.arena.print("{s}|{s}", .{ ah, norm_ct });
                    if (self.record_ctor_by_sig.contains(nsk)) break :blk_sig nsk;
                }
            }
        }
        break :blk_sig null;
    } else null;
    const ctor_key = if (ctor_sig_key == null)
        try resolveCtorByArity(self, qt, dqt, zig_ty, user_args.len)
    else
        null;
    var ctor_fn_name = if (ctor_sig_key) |sk|
        self.record_ctor_by_sig.get(sk) orelse "init"
    else if (ctor_key) |ck|
        self.record_ctor_by_arity.get(ck) orelse "init"
    else
        "init";
    const ctor_decl_id = if (ctor_sig_key) |sk|
        self.record_ctor_id_by_sig.get(sk)
    else if (ctor_key) |ck|
        self.record_ctor_id_by_arity.get(ck)
    else
        null;

    // Demand-driven external constructor synthesis:
    // - For 0-arg construction on an external type, use `zestDefaultInit(T)` so
    //   0-arg default construction never collides with `init(args...)` overloads!
    // - For 1+ arg construction on an external type, record `pub fn init[_N](...) @This()`,
    //   disambiguating differing arities cleanly (`init`, `init_2`, ...).
    if (ctor_decl_id == null) {
        if (try ExternalDecls.resolveExternalRecordKey(self, qt, dqt)) |rec_key| {
            if (user_args.len == 0) {
                self.uses_default_init = true;
                try self.print("zestDefaultInit({s})", .{zig_ty});
                return;
            }
            ctor_fn_name = try ExternalDecls.recordDemandedExtMember(self, rec_key, .{
                .name = ctor_fn_name,
                .kind = .ctor,
                .param_count = user_args.len,
            });
        }
    }

    const ctor_param_ids = if (ctor_decl_id) |cid| self.fn_param_ids.get(cid) else null;
    const ctor_ref_flags = if (ctor_decl_id) |cid| self.param_is_ref.get(cid) else null;
    try self.print("{s}.{s}(", .{ zig_ty, ctor_fn_name });
    for (user_args, 0..) |raw_arg, idx| {
        if (idx > 0) try self.write(", ");
        const arg = resolveDefaultArgExpr(self, raw_arg, ctor_decl_id, idx) orelse raw_arg;
        const pid_opt: ?[]const u8 = if (ctor_param_ids != null and idx < ctor_param_ids.?.len) ctor_param_ids.?[idx] else null;
        const param_is_indexed_ptr = pid_opt != null and self.indexed_ptr_ids.contains(pid_opt.?);
        const param_is_nullable_ptr = pid_opt != null and self.nullable_ptr_ids.contains(pid_opt.?);
        const param_is_ref = Types.ctorParamIsRef(ctor_ty, idx) or
            (ctor_ref_flags != null and idx < ctor_ref_flags.?.len and ctor_ref_flags.?[idx]);
        if (param_is_ref and !AstUtils.isArgVTableInterface(self, arg)) {
            try Exprs.emitArgForRef(self, arg);
        } else if (Types.ctorParamIsPtr(ctor_ty, idx) and AstUtils.isNewArrayExpr(self, arg)) {
            try Exprs.emitExpr(self, arg);
            try self.write(".ptr");
        } else if (param_is_indexed_ptr and !param_is_nullable_ptr and
            AstUtils.isExprIndexedPtr(self, arg) and AstUtils.exprProducesOptionalPtr(self, arg))
        {
            try Exprs.emitExpr(self, arg);
            try self.write(".?");
        } else if (param_is_indexed_ptr and
            !AstUtils.isExprIndexedPtr(self, arg) and !AstUtils.isNewArrayExpr(self, arg) and
            !AstUtils.isNullLiteralExpr(arg) and !AstUtils.isFixedArrayDecayExpr(arg) and
            !AstUtils.isStringLiteralExpr(arg) and
            (Types.isPointerType(ClangAst.getQualType(arg)) or Types.isPointerType(ClangAst.getDesugaredQualType(arg))) and
            !Types.isConstCharPtrType(ClangAst.getDesugaredQualType(arg)) and
            !Types.isConstWCharPtrType(ClangAst.getDesugaredQualType(arg)))
        {
            // Passing single-item pointer (`&arr[0]` of type `*T` / `?*T`) to a
            // constructor parameter promoted to indexed many-pointer (`[*]T` / `?[*]T`).
            try self.write("@ptrCast(");
            try Exprs.emitExpr(self, arg);
            if (!param_is_nullable_ptr and AstUtils.exprProducesOptionalPtr(self, arg)) {
                try self.write(".?");
            }
            try self.write(")");
        } else if (ctor_decl_id != null and Types.ctorParamIsPtr(ctor_ty, idx) and !param_is_indexed_ptr and
            (AstUtils.isExprIndexedPtr(self, arg) or AstUtils.isPtrArithExpr(arg) or AstUtils.isFixedArrayDecayExpr(arg)) and
            !AstUtils.isNullLiteralExpr(arg) and
            !Types.isVaListType(ClangAst.getQualType(arg)) and
            !Types.isVaListType(ClangAst.getQualType(AstUtils.unwrapArrayToPointerDecay(arg))) and
            !Types.isConstCharPtrType(ClangAst.getDesugaredQualType(arg)) and
            !Types.isConstWCharPtrType(ClangAst.getDesugaredQualType(arg)))
        {
            try self.write("@ptrCast(");
            try Exprs.emitExpr(self, arg);
            try self.write(")");
        } else {
            try Exprs.emitExpr(self, arg);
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
        const a0 = AstUtils.unwrapCastsAndParens(args[0]);
        if (std.mem.eql(u8, ClangAst.getKind(a0), "InitListExpr") and ClangAst.getInner(a0).len == 0) {
            try self.write("&.{}");
            return;
        }
        if (AstUtils.isSpanExpr(self, args[0])) {
            try Exprs.emitExpr(self, args[0]);
            return;
        }
        if (AstUtils.isStlVectorExpr(self, args[0])) {
            try Exprs.emitExpr(self, args[0]);
            try self.write(".items");
            return;
        }
        const is_wsv = Types.isStlWStringViewType(qt) or Types.isStlWStringViewType(dqt);
        const is_sv = Types.isStringViewType(qt) or Types.isStringViewType(dqt);
        if (is_wsv or is_sv) {
            const a0_qt = ClangAst.getQualType(args[0]);
            const a0_dqt = ClangAst.getDesugaredQualType(args[0]);
            if (AstUtils.isStringLiteralExpr(a0) or Types.isPointerType(a0_qt) or Types.isPointerType(a0_dqt) or AstUtils.isFixedArrayDecayExpr(args[0])) {
                if (is_wsv) {
                    self.uses_wstring_helpers = true;
                    try self.write("zest_wstr.asSlice(");
                } else {
                    self.uses_string_helpers = true;
                    try self.write("zest_str.asBytes(");
                }
                try Exprs.emitExpr(self, if (AstUtils.isStringLiteralExpr(a0)) a0 else args[0]);
                try self.write(")");
                return;
            }
        }
        const a0_qt = ClangAst.getQualType(a0);
        const a0_dqt = ClangAst.getDesugaredQualType(a0);
        if (!AstUtils.isStringLiteralExpr(a0) and
            (Types.isFixedArrayType(a0_qt) or Types.isFixedArrayType(a0_dqt) or Types.isStdArrayType(a0_qt) or Types.isStdArrayType(a0_dqt)))
        {
            // If `a0` is already a C++ reference to array (`*const [N]T`), don't double-`&`.
            const is_ref_arr = std.mem.eql(u8, ClangAst.getKind(a0), "DeclRefExpr") and
                ClangAst.getRefDecl(a0) != null and
                self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(a0).?));
            if (is_ref_arr) {
                try Exprs.emitDeclRef(self, a0, false);
            } else {
                try self.write("&");
                try Exprs.emitExpr(self, a0);
            }
            return;
        }
        try Exprs.emitExpr(self, args[0]);
        return;
    }
    if (args.len >= 2) {
        const span_ty = try Types.translateType(self, if (Types.isSpanType(dqt)) dqt else qt, false);
        const ptr_is_const = std.mem.startsWith(u8, span_ty, "[]const ");
        const elem_ty = if (ptr_is_const) span_ty["[]const ".len..] else if (std.mem.startsWith(u8, span_ty, "[]")) span_ty["[]".len..] else "u8";
        if (AstUtils.isFixedArrayDecayExpr(args[0])) {
            const base_arr = AstUtils.unwrapArrayToPointerDecay(args[0]);
            if (ptr_is_const) {
                try self.print("@as([*]const {s}, &", .{elem_ty});
            } else {
                try self.print("@as([*]{s}, &", .{elem_ty});
            }
            try Exprs.emitExpr(self, base_arr);
            try self.write(")[0..");
            try Exprs.emitIndexExpr(self, args[1]);
            try self.write("]");
        } else {
            // Parenthesize slice target so prefix `&[_:0]i32{...}` wide literals
            // and `p.? + 1` pointer arithmetic bind tighter than `[0..len]`.
            try self.write("(");
            try Exprs.emitSliceTarget(self, args[0]);
            try self.write(")[0..");
            try Exprs.emitIndexExpr(self, args[1]);
            try self.write("]");
        }
        return;
    }
}

pub fn emitMemberCallExpr(self: *CppTranslator, node: std.json.Value) anyerror!void {
    const inner = ClangAst.getInner(node);
    if (inner.len == 0) return;

    const callee = inner[0];
    const args = inner[1..];

    if (std.mem.eql(u8, ClangAst.getKind(callee), "MemberExpr")) {
        const raw_method = ClangAst.getStr(callee, "name") orelse "";
        const m_inner = ClangAst.getInner(callee);

        // STL lifting for `std::set<T>` / `std::unordered_set<T>` -> `AutoHashMapUnmanaged(T, void)` / `StringHashMapUnmanaged(void)`.
        if (m_inner.len > 0 and AstUtils.isStlSetReceiverExpr(self, m_inner[0], ClangAst.getBool(callee, "isArrow"))) {
            const set_is_arrow = ClangAst.getBool(callee, "isArrow");
            const is_str_set = AstUtils.isStlStringSetExpr(self, m_inner[0], set_is_arrow);
            if (std.mem.eql(u8, raw_method, "insert") and args.len == 1) {
                // Return `{ first: void, second: bool }` via `zest_map.insertSet` (duping
                // string keys cleanly) so both `s.insert(x).second` and standalone `s.insert(x);` work!
                self.uses_map_helpers = true;
                try self.write("zest_map.insertSet(");
                try Exprs.emitMapPtrExpr(self, m_inner[0], set_is_arrow);
                try self.write(", ");
                try Exprs.emitMapKeyArg(self, args[0], is_str_set);
                try self.write(")");
                return;
            }
            if (std.mem.eql(u8, raw_method, "erase") and args.len == 1) {
                // Use `zest_map.erase` so removed `std::set<std::string>` keys are freed
                // and the return value is `usize` (`0` or `1`, matching C++ `size_type`).
                self.uses_map_helpers = true;
                try self.write("zest_map.erase(");
                try Exprs.emitMapPtrExpr(self, m_inner[0], set_is_arrow);
                try self.write(", ");
                try Exprs.emitMapKeyArg(self, args[0], is_str_set);
                try self.write(")");
                return;
            }
            if (std.mem.eql(u8, raw_method, "find") and args.len == 1) {
                try Exprs.emitMapBaseExpr(self, m_inner[0], set_is_arrow);
                try self.write(".getEntry(");
                try Exprs.emitMapKeyArg(self, args[0], is_str_set);
                try self.write(")");
                return;
            }
            if (std.mem.eql(u8, raw_method, "contains") and args.len == 1) {
                try Exprs.emitMapBaseExpr(self, m_inner[0], set_is_arrow);
                try self.write(".contains(");
                try Exprs.emitMapKeyArg(self, args[0], is_str_set);
                try self.write(")");
                return;
            }
            if (std.mem.eql(u8, raw_method, "count") and args.len == 1) {
                try self.write("@as(usize, @intFromBool(");
                try Exprs.emitMapBaseExpr(self, m_inner[0], set_is_arrow);
                try self.write(".contains(");
                try Exprs.emitMapKeyArg(self, args[0], is_str_set);
                try self.write(")))");
                return;
            }
            if (std.mem.eql(u8, raw_method, "size") and args.len == 0) {
                try self.write("@as(usize, ");
                try Exprs.emitMapBaseExpr(self, m_inner[0], set_is_arrow);
                try self.write(".count())");
                return;
            }
            if (std.mem.eql(u8, raw_method, "empty") and args.len == 0) {
                try self.write("(");
                try Exprs.emitMapBaseExpr(self, m_inner[0], set_is_arrow);
                try self.write(".count() == 0)");
                return;
            }
        }

        // STL lifting for `std::map<K, V>` / `std::unordered_map<K, V>`
        // -> `std.AutoHashMapUnmanaged(K, V)` / `std.StringHashMapUnmanaged(V)`!
        if (m_inner.len > 0 and AstUtils.isStlMapReceiverExpr(self, m_inner[0], ClangAst.getBool(callee, "isArrow"))) {
            const is_str_map = AstUtils.isStlStringMapExpr(self, m_inner[0]) or
                (ClangAst.getBool(callee, "isArrow") and Types.isStlStringKeyMapType(Types.stripPtrRefQuals(ClangAst.getDesugaredQualType(AstUtils.unwrapCastsAndParens(m_inner[0])))));
            const map_is_arrow = ClangAst.getBool(callee, "isArrow");
            if (std.mem.eql(u8, raw_method, "size") and args.len == 0) {
                try self.write("@as(usize, ");
                try Exprs.emitMapBaseExpr(self, m_inner[0], map_is_arrow);
                try self.write(".count())");
                return;
            }
            if (std.mem.eql(u8, raw_method, "empty") and args.len == 0) {
                try self.write("(");
                try Exprs.emitMapBaseExpr(self, m_inner[0], map_is_arrow);
                try self.write(".count() == 0)");
                return;
            }
            if (std.mem.eql(u8, raw_method, "clear") and args.len == 0) {
                self.uses_map_helpers = true;
                try self.write("zest_map.clear(");
                try Exprs.emitMapPtrExpr(self, m_inner[0], map_is_arrow);
                try self.write(")");
                return;
            }
            if (std.mem.eql(u8, raw_method, "find") and args.len == 1) {
                try Exprs.emitMapBaseExpr(self, m_inner[0], map_is_arrow);
                try self.write(".getEntry(");
                try Exprs.emitMapKeyArg(self, args[0], is_str_map);
                try self.write(")");
                return;
            }
            if (std.mem.eql(u8, raw_method, "contains") and args.len == 1) {
                try Exprs.emitMapBaseExpr(self, m_inner[0], map_is_arrow);
                try self.write(".contains(");
                try Exprs.emitMapKeyArg(self, args[0], is_str_map);
                try self.write(")");
                return;
            }
            if (std.mem.eql(u8, raw_method, "count") and args.len == 1) {
                try self.write("@as(usize, @intFromBool(");
                try Exprs.emitMapBaseExpr(self, m_inner[0], map_is_arrow);
                try self.write(".contains(");
                try Exprs.emitMapKeyArg(self, args[0], is_str_map);
                try self.write(")))");
                return;
            }
            if (std.mem.eql(u8, raw_method, "erase") and args.len == 1) {
                self.uses_map_helpers = true;
                try self.write("zest_map.erase(");
                try Exprs.emitMapPtrExpr(self, m_inner[0], map_is_arrow);
                try self.write(", ");
                const a0_qt = ClangAst.getQualType(args[0]);
                const a0_dqt = ClangAst.getDesugaredQualType(args[0]);
                if (Types.isStlIterType(a0_qt) or Types.isStlIterType(a0_dqt) or AstUtils.isMapOptEntryExpr(self, args[0])) {
                    try Exprs.emitExpr(self, args[0]);
                } else {
                    try Exprs.emitMapKeyArg(self, args[0], is_str_map);
                }
                try self.write(")");
                return;
            }
            if (std.mem.eql(u8, raw_method, "erase") and args.len == 2) {
                self.uses_map_helpers = true;
                try self.write("zest_map.eraseRange(");
                try Exprs.emitMapPtrExpr(self, m_inner[0], map_is_arrow);
                try self.write(", ");
                try Exprs.emitExpr(self, args[0]);
                try self.write(", ");
                try Exprs.emitExpr(self, args[1]);
                try self.write(")");
                return;
            }
            if ((std.mem.eql(u8, raw_method, "begin") or std.mem.eql(u8, raw_method, "cbegin")) and args.len == 0) {
                self.uses_map_helpers = true;
                try self.write("zest_map.begin(");
                try Exprs.emitMapPtrExpr(self, m_inner[0], map_is_arrow);
                try self.write(")");
                return;
            }
            if ((std.mem.eql(u8, raw_method, "end") or std.mem.eql(u8, raw_method, "cend")) and args.len == 0) {
                self.uses_map_helpers = true;
                try self.write("zest_map.end(");
                try Exprs.emitMapPtrExpr(self, m_inner[0], map_is_arrow);
                try self.write(")");
                return;
            }
            if (std.mem.eql(u8, raw_method, "lower_bound") and args.len == 1) {
                self.uses_map_helpers = true;
                try self.write("zest_map.lowerBound(");
                try Exprs.emitMapPtrExpr(self, m_inner[0], map_is_arrow);
                try self.write(", ");
                try Exprs.emitMapKeyArg(self, args[0], is_str_map);
                try self.write(")");
                return;
            }
            if (std.mem.eql(u8, raw_method, "at") and args.len == 1) {
                // Use `getPtr(k).?.*` so BOTH reads (`m.at(k)`) and writes
                // (`m.at(k) = v`, `m.at(k) += 1`) work as mutable lvalues!
                try Exprs.emitMapBaseExpr(self, m_inner[0], map_is_arrow);
                try self.write(".getPtr(");
                try Exprs.emitMapKeyArg(self, args[0], is_str_map);
                try self.write(").?.*");
                return;
            }
            if (std.mem.eql(u8, raw_method, "insert") and args.len == 1) {
                if (AstUtils.extractMapInsertPairArgs(args[0])) |kv| {
                    self.uses_map_helpers = true;
                    try self.write("zest_map.insert(");
                    try Exprs.emitMapPtrExpr(self, m_inner[0], map_is_arrow);
                    try self.write(", ");
                    try Exprs.emitMapKeyArg(self, kv.key, is_str_map);
                    try self.write(", ");
                    try Exprs.emitMapValArg(self, kv.val);
                    try self.write(")");
                    return;
                }
                self.uses_map_helpers = true;
                try self.write("zest_map.insertPairResult(");
                try Exprs.emitMapPtrExpr(self, m_inner[0], map_is_arrow);
                try self.write(", ");
                try Exprs.emitExpr(self, args[0]);
                try self.write(")");
                return;
            }
            if (std.mem.eql(u8, raw_method, "insert") and args.len == 2) {
                // `m.insert(hint_it, pair_val)` -> ignore hint, insert pair directly.
                self.uses_map_helpers = true;
                try self.write("zest_map.insertPair(");
                try Exprs.emitMapPtrExpr(self, m_inner[0], map_is_arrow);
                try self.write(", ");
                try Exprs.emitExpr(self, args[1]);
                try self.write(")");
                return;
            }
            if (std.mem.eql(u8, raw_method, "emplace") and args.len == 2) {
                self.uses_map_helpers = true;
                try self.write("zest_map.insert(");
                try Exprs.emitMapPtrExpr(self, m_inner[0], map_is_arrow);
                try self.write(", ");
                try Exprs.emitMapKeyArg(self, args[0], is_str_map);
                try self.write(", ");
                try Exprs.emitMapValArg(self, args[1]);
                try self.write(")");
                return;
            }
        }

        // STL lifting for `std::vector<T>` (both value/ref `v.push_back` and
        // pointer `vec->push_back`) -> `std.ArrayListUnmanaged(T)`!
        if (m_inner.len > 0 and AstUtils.isStlVectorReceiverExpr(self, m_inner[0], ClangAst.getBool(callee, "isArrow"))) {
            const vec_is_arrow = ClangAst.getBool(callee, "isArrow");
            const is_str_base = AstUtils.isStlStringExpr(self, m_inner[0]) or (vec_is_arrow and Types.isStlStringType(Types.stripPtrRefQuals(ClangAst.getDesugaredQualType(AstUtils.unwrapCastsAndParens(m_inner[0])))));
            const is_wstr_base = AstUtils.isStlWStringExpr(self, m_inner[0]) or (vec_is_arrow and Types.isStlWStringType(Types.stripPtrRefQuals(ClangAst.getDesugaredQualType(AstUtils.unwrapCastsAndParens(m_inner[0])))));
            const is_any_str_base = is_str_base or is_wstr_base;
            const str_helper = if (is_wstr_base) "zest_wstr" else "zest_str";

            // Defaulted copy/move assignment (`T::operator=(T&&) = default` lowers member
            // field assignments to `CXXMemberCallExpr` calling `operator=`).
            if (std.mem.eql(u8, raw_method, "operator=") and args.len == 1) {
                self.uses_std = true;
                if (is_any_str_base) {
                    if (is_wstr_base) self.uses_wstring_helpers = true else self.uses_string_helpers = true;
                }
                const seq = self.next_blk_id;
                const lbl = try self.allocBlkLabel();
                if (AstUtils.extractStdMoveArg(args[0])) |moved_src| {
                    try self.print("({s}: {{ const _dst_{d} = ", .{ lbl, seq });
                    try Exprs.emitMapPtrExpr(self, m_inner[0], vec_is_arrow);
                    try self.print("; const _src_{d} = ", .{seq});
                    try Exprs.emitRefPtr(self, moved_src);
                    try self.print("; if (_dst_{d} != _src_{d}) {{ _dst_{d}.deinit({s}.heap.c_allocator); _dst_{d}.* = _src_{d}.*; _src_{d}.* = .empty; }} break :{s} _dst_{d}; }}).*", .{ seq, seq, seq, self.std_alias, seq, seq, seq, lbl, seq });
                    return;
                }
                if (AstUtils.isLvalueExpr(args[0])) {
                    try self.print("({s}: {{ const _dst_{d} = ", .{ lbl, seq });
                    try Exprs.emitMapPtrExpr(self, m_inner[0], vec_is_arrow);
                    try self.print("; const _src_{d} = ", .{seq});
                    try Exprs.emitRefPtr(self, args[0]);
                    if (is_any_str_base) {
                        try self.print("; {s}.assignCopy(_dst_{d}, _src_{d}); break :{s} _dst_{d}; }}).*", .{ str_helper, seq, seq, lbl, seq });
                    } else {
                        try self.print("; if (_dst_{d} != _src_{d}) {{ _dst_{d}.clearRetainingCapacity(); _dst_{d}.appendSlice({s}.heap.c_allocator, _src_{d}.items) catch @panic(\"OOM\"); }} break :{s} _dst_{d}; }}).*", .{ seq, seq, seq, seq, self.std_alias, seq, lbl, seq });
                    }
                    return;
                }
                try self.print("({s}: {{ const _dst_{d} = ", .{ lbl, seq });
                try Exprs.emitMapPtrExpr(self, m_inner[0], vec_is_arrow);
                try self.print("; const _val_{d}: @TypeOf(_dst_{d}.*) = ", .{ seq, seq });
                try Exprs.emitExpr(self, args[0]);
                try self.print("; _dst_{d}.deinit({s}.heap.c_allocator); _dst_{d}.* = _val_{d}; break :{s} _dst_{d}; }}).*", .{ seq, self.std_alias, seq, seq, lbl, seq });
                return;
            }
            if ((std.mem.eql(u8, raw_method, "begin") or std.mem.eql(u8, raw_method, "cbegin")) and args.len == 0) {
                self.uses_vec_iter_helpers = true;
                try self.write("zest_vec.begin(");
                try Exprs.emitMapPtrExpr(self, m_inner[0], vec_is_arrow);
                try self.write(")");
                return;
            }
            if ((std.mem.eql(u8, raw_method, "end") or std.mem.eql(u8, raw_method, "cend")) and args.len == 0) {
                self.uses_vec_iter_helpers = true;
                try self.write("zest_vec.end(");
                try Exprs.emitMapPtrExpr(self, m_inner[0], vec_is_arrow);
                try self.write(")");
                return;
            }
            if (std.mem.eql(u8, raw_method, "insert") and args.len == 2 and !is_any_str_base) {
                // `v.insert(v.begin() + idx, val)` -> `v.insert(c_allocator, idx, val) catch @panic("OOM")`
                self.uses_std = true;
                try Exprs.emitMapBaseExpr(self, m_inner[0], vec_is_arrow);
                try self.print(".insert({s}.heap.c_allocator, ", .{self.std_alias});
                try Exprs.emitVectorIterOffset(self, args[0], m_inner[0], vec_is_arrow);
                try self.write(", ");
                try Exprs.emitExpr(self, args[1]);
                try self.write(") catch @panic(\"OOM\")");
                return;
            }
            if (std.mem.eql(u8, raw_method, "erase") and args.len == 1 and !is_any_str_base) {
                // `v.erase(it)` -> `zest_vec.erase(&v, idx)` returning the next `zest_vec.Iter`
                // with updated `v.items` slice so `it = v.erase(it);` erase-in-loop works!
                self.uses_vec_iter_helpers = true;
                try self.write("zest_vec.erase(");
                try Exprs.emitMapPtrExpr(self, m_inner[0], vec_is_arrow);
                try self.write(", ");
                try Exprs.emitVectorIterOffset(self, args[0], m_inner[0], vec_is_arrow);
                try self.write(")");
                return;
            }
            if (std.mem.eql(u8, raw_method, "find") and is_any_str_base and (args.len == 1 or args.len == 2)) {
                if (is_wstr_base) self.uses_wstring_helpers = true else self.uses_string_helpers = true;
                try self.print("{s}.find(", .{str_helper});
                try Exprs.emitMapPtrExpr(self, m_inner[0], vec_is_arrow);
                try self.write(", ");
                try Exprs.emitExpr(self, args[0]);
                try self.write(", ");
                if (args.len == 2) try Exprs.emitIndexExpr(self, args[1]) else try self.write("0");
                try self.write(")");
                return;
            }
            if ((std.mem.eql(u8, raw_method, "push_back") or std.mem.eql(u8, raw_method, "emplace_back")) and args.len == 1) {
                self.uses_std = true;
                if (is_any_str_base) {
                    if (is_wstr_base) self.uses_wstring_helpers = true else self.uses_string_helpers = true;
                    try self.print("{s}.pushBack(", .{str_helper});
                    try Exprs.emitMapPtrExpr(self, m_inner[0], vec_is_arrow);
                    try self.write(", ");
                    try Exprs.emitExpr(self, args[0]);
                    try self.write(")");
                    return;
                }
                try Exprs.emitMapBaseExpr(self, m_inner[0], vec_is_arrow);
                try self.print(".append({s}.heap.c_allocator, ", .{self.std_alias});
                try Exprs.emitExpr(self, args[0]);
                try self.write(") catch @panic(\"OOM\")");
                return;
            }
            // `vec.emplace_back()` (0 args): allocate default-initialized slot and return
            // a genuine mutable Zig lvalue (`(_blk: { ... break :_blk _ep_N; }).*`) so both
            // `vec.emplace_back().x = 5` and `auto& r = vec.emplace_back()` mutate in-place.
            if (std.mem.eql(u8, raw_method, "emplace_back") and args.len == 0 and !is_any_str_base) {
                self.uses_std = true;
                self.uses_default_init = true;
                const seq = self.next_blk_id;
                const lbl = try self.allocBlkLabel();
                try self.print("({s}: {{ const _ep_{d} = ", .{ lbl, seq });
                try Exprs.emitMapBaseExpr(self, m_inner[0], vec_is_arrow);
                try self.print(".addOne({s}.heap.c_allocator) catch @panic(\"OOM\"); _ep_{d}.* = zestDefaultInit(@TypeOf(_ep_{d}.*)); break :{s} _ep_{d}; }}).*", .{ self.std_alias, seq, seq, lbl, seq });
                return;
            }
            // `list.emplace_front(a, b)` -> insert at index 0 and return lvalue.
            if (std.mem.eql(u8, raw_method, "emplace_front") and args.len == 2 and !is_any_str_base) {
                const recv_dqt = if (vec_is_arrow)
                    Types.stripPtrRefQuals(ClangAst.getDesugaredQualType(AstUtils.unwrapCastsAndParens(m_inner[0])))
                else
                    ClangAst.getDesugaredQualType(m_inner[0]);
                const elem_ty = try Types.extractVectorElemZigType(self, recv_dqt);
                if (std.mem.startsWith(u8, elem_ty, "ZestPair(")) {
                    self.uses_std = true;
                    const seq = self.next_blk_id;
                    const lbl = try self.allocBlkLabel();
                    try self.print("({s}: {{ const _vp_{d} = ", .{ lbl, seq });
                    try Exprs.emitMapPtrExpr(self, m_inner[0], vec_is_arrow);
                    try self.print("; _vp_{d}.insert({s}.heap.c_allocator, 0, .{{ .first = ", .{ seq, self.std_alias });
                    try Exprs.emitExpr(self, args[0]);
                    try self.write(", .second = ");
                    try Exprs.emitExpr(self, args[1]);
                    try self.print(" }}) catch @panic(\"OOM\"); break :{s} &_vp_{d}.items[0]; }}).*", .{ lbl, seq });
                    return;
                }
            }
            // `vec_of_pairs.emplace_back(a, b)` -> append `ZestPair` literal and return lvalue;
            // `vec_of_structs.emplace_back(a, b, ...)` -> allocate slot & call `ElemTy.init(...)`!
            if (std.mem.eql(u8, raw_method, "emplace_back") and args.len >= 2 and !is_any_str_base) {
                const recv_dqt = if (vec_is_arrow)
                    Types.stripPtrRefQuals(ClangAst.getDesugaredQualType(AstUtils.unwrapCastsAndParens(m_inner[0])))
                else
                    ClangAst.getDesugaredQualType(m_inner[0]);
                const elem_ty = try Types.extractVectorElemZigType(self, recv_dqt);
                self.uses_std = true;
                const seq = self.next_blk_id;
                const lbl = try self.allocBlkLabel();
                if (args.len == 2 and std.mem.startsWith(u8, elem_ty, "ZestPair(")) {
                    // Extract pair element types `(F, S)` so external derived-to-base
                    // pointer arguments (e.g. `RetainPtr<const ExtDictObj>` -> `?*const ExtObj`)
                    // cast cleanly into `.first` / `.second` instead of failing Zig peer check.
                    const pair_inner = elem_ty["ZestPair(".len .. elem_ty.len - 1];
                    var pit = Types.splitTopLevelCommas(pair_inner);
                    const first_zig = std.mem.trim(u8, pit.next() orelse "", " \t");
                    const second_zig = std.mem.trim(u8, pit.next() orelse "", " \t");
                    const a0_zig = try Types.translateType(self, if (ClangAst.getDesugaredQualType(args[0]).len > 0) ClangAst.getDesugaredQualType(args[0]) else ClangAst.getQualType(args[0]), false);
                    const a1_zig = try Types.translateType(self, if (ClangAst.getDesugaredQualType(args[1]).len > 0) ClangAst.getDesugaredQualType(args[1]) else ClangAst.getQualType(args[1]), false);
                    const cast0 = std.mem.startsWith(u8, first_zig, "?*") and std.mem.startsWith(u8, a0_zig, "?*") and !std.mem.eql(u8, first_zig, a0_zig) and !AstUtils.isNullLiteralExpr(args[0]);
                    const cast1 = std.mem.startsWith(u8, second_zig, "?*") and std.mem.startsWith(u8, a1_zig, "?*") and !std.mem.eql(u8, second_zig, a1_zig) and !AstUtils.isNullLiteralExpr(args[1]);
                    const ac0 = std.mem.find(u8, first_zig, "anyopaque") == null;
                    const ac1 = std.mem.find(u8, second_zig, "anyopaque") == null;
                    try self.print("({s}: {{ const _ep_{d} = ", .{ lbl, seq });
                    try Exprs.emitMapBaseExpr(self, m_inner[0], vec_is_arrow);
                    try self.print(".addOne({s}.heap.c_allocator) catch @panic(\"OOM\"); _ep_{d}.* = .{{ .first = ", .{ self.std_alias, seq });
                    if (cast0) try self.print("@as({s}, {s}", .{ first_zig, if (ac0) "@ptrCast(@alignCast(" else "@ptrCast(" });
                    try Exprs.emitExpr(self, args[0]);
                    if (cast0) try self.write(if (ac0) ")))" else "))");
                    try self.write(", .second = ");
                    if (cast1) try self.print("@as({s}, {s}", .{ second_zig, if (ac1) "@ptrCast(@alignCast(" else "@ptrCast(" });
                    try Exprs.emitExpr(self, args[1]);
                    if (cast1) try self.write(if (ac1) ")))" else "))");
                    try self.print(" }}; break :{s} _ep_{d}; }}).*", .{ lbl, seq });
                    return;
                }
                // Look up constructor overload for `elem_ty` (or synthesize external ctor).
                var ctor_nm: []const u8 = "init";
                const akey = try self.arena.print("{s}|{d}", .{ elem_ty, args.len });
                if (self.record_ctor_by_arity.get(akey)) |cn| {
                    ctor_nm = cn;
                } else if (Types.extractTemplateArg1(Types.stripTypeQualifiers(recv_dqt), &.{
                    "std::vector<",
                    "std::__1::vector<",
                    "vector<",
                    "std::list<",
                    "std::__1::list<",
                    "std::deque<",
                    "std::__1::deque<",
                })) |elem_cpp| {
                    const clean_ec = Types.stripTypeQualifiers(elem_cpp);
                    const ekey = try self.arena.print("{s}|{d}", .{ clean_ec, args.len });
                    if (self.record_ctor_by_arity.get(ekey)) |cn| {
                        ctor_nm = cn;
                    } else if (try ExternalDecls.resolveExternalRecordKey(self, clean_ec, "")) |rk| {
                        ctor_nm = try ExternalDecls.recordDemandedExtMember(self, rk, .{
                            .name = "init",
                            .kind = .ctor,
                            .param_count = args.len,
                        });
                    }
                }
                try self.print("({s}: {{ const _ep_{d} = ", .{ lbl, seq });
                try Exprs.emitMapBaseExpr(self, m_inner[0], vec_is_arrow);
                try self.print(".addOne({s}.heap.c_allocator) catch @panic(\"OOM\"); _ep_{d}.* = {s}.{s}(", .{ self.std_alias, seq, elem_ty, ctor_nm });
                for (args, 0..) |ea, eidx| {
                    if (eidx > 0) try self.write(", ");
                    try Exprs.emitExpr(self, ea);
                }
                try self.print("); break :{s} _ep_{d}; }}).*", .{ lbl, seq });
                return;
            }
            if (std.mem.eql(u8, raw_method, "append") and is_any_str_base and (args.len == 1 or args.len == 2)) {
                self.uses_std = true;
                if (is_wstr_base) self.uses_wstring_helpers = true else self.uses_string_helpers = true;
                if (args.len == 1) {
                    try self.print("{s}.append(", .{str_helper});
                    try Exprs.emitMapPtrExpr(self, m_inner[0], vec_is_arrow);
                    try self.write(", ");
                    try Exprs.emitExpr(self, args[0]);
                    try self.write(")");
                    return;
                }
                const a0_dqt = ClangAst.getDesugaredQualType(args[0]);
                if (Types.isIntegralCppType(a0_dqt)) {
                    // `s.append(count, ch)`
                    try self.print("{s}.appendFill(", .{str_helper});
                    try Exprs.emitMapPtrExpr(self, m_inner[0], vec_is_arrow);
                    try self.write(", ");
                    try Exprs.emitIndexExpr(self, args[0]);
                    try self.write(", ");
                    try Exprs.emitExpr(self, args[1]);
                    try self.write(")");
                    return;
                }
                // `s.append(ptr, len)` or `(first, last)`
                try self.print("{s}.appendSlice(", .{str_helper});
                try Exprs.emitMapPtrExpr(self, m_inner[0], vec_is_arrow);
                try self.write(", ");
                if (Types.isIntegralCppType(ClangAst.getDesugaredQualType(args[1]))) {
                    try self.write("(");
                    try Exprs.emitSliceTarget(self, args[0]);
                    try self.write(")[0..");
                    try Exprs.emitIndexExpr(self, args[1]);
                    try self.write("]");
                } else {
                    try Exprs.emitPointerRangeSlice(self, args[0], args[1], false);
                }
                try self.write(")");
                return;
            }
            if (std.mem.eql(u8, raw_method, "pop_back") and args.len == 0) {
                if (is_any_str_base) {
                    if (is_wstr_base) self.uses_wstring_helpers = true else self.uses_string_helpers = true;
                    try self.print("{s}.popBack(", .{str_helper});
                    try Exprs.emitMapPtrExpr(self, m_inner[0], vec_is_arrow);
                    try self.write(")");
                    return;
                }
                try self.write("_ = ");
                try Exprs.emitMapBaseExpr(self, m_inner[0], vec_is_arrow);
                try self.write(".pop()");
                return;
            }
            if ((std.mem.eql(u8, raw_method, "size") or std.mem.eql(u8, raw_method, "length")) and args.len == 0) {
                try Exprs.emitMapBaseExpr(self, m_inner[0], vec_is_arrow);
                try self.write(".items.len");
                return;
            }
            if (std.mem.eql(u8, raw_method, "empty") and args.len == 0) {
                try self.write("(");
                try Exprs.emitMapBaseExpr(self, m_inner[0], vec_is_arrow);
                try self.write(".items.len == 0)");
                return;
            }
            if (std.mem.eql(u8, raw_method, "clear") and args.len == 0) {
                if (is_any_str_base) {
                    if (is_wstr_base) self.uses_wstring_helpers = true else self.uses_string_helpers = true;
                    try self.print("{s}.clear(", .{str_helper});
                    try Exprs.emitMapPtrExpr(self, m_inner[0], vec_is_arrow);
                    try self.write(")");
                    return;
                }
                try Exprs.emitMapBaseExpr(self, m_inner[0], vec_is_arrow);
                try self.write(".clearRetainingCapacity()");
                return;
            }
            if (std.mem.startsWith(u8, raw_method, "operator basic_string_view") and args.len == 0) {
                try Exprs.emitMapBaseExpr(self, m_inner[0], vec_is_arrow);
                try self.write(".items");
                return;
            }
            if (std.mem.eql(u8, raw_method, "c_str") and args.len == 0) {
                if (is_wstr_base) self.uses_wstring_helpers = true else self.uses_string_helpers = true;
                try self.print("{s}.cStr(", .{str_helper});
                try Exprs.emitMapPtrExpr(self, m_inner[0], vec_is_arrow);
                try self.write(")");
                return;
            }
            if (std.mem.eql(u8, raw_method, "data") and args.len == 0) {
                const data_ret_dqt = ClangAst.getDesugaredQualType(node);
                const data_ret_qt = ClangAst.getQualType(node);
                if (is_any_str_base and (Types.isConstPointee(data_ret_qt) or Types.isConstPointee(data_ret_dqt) or
                    Types.isConstCharPtrType(data_ret_dqt) or Types.isConstCharPtrType(data_ret_qt) or
                    Types.isConstWCharPtrType(data_ret_dqt) or Types.isConstWCharPtrType(data_ret_qt)))
                {
                    // C++11+ `std::basic_string::data()` is guaranteed NUL-terminated;
                    // emit `cStr(...)` for `const` calls so `[*:0]const Elem` matches
                    // `?[*:0]const u8` / `?[*:0]const i32` C-string parameters.
                    if (is_wstr_base) self.uses_wstring_helpers = true else self.uses_string_helpers = true;
                    try self.print("{s}.cStr(", .{str_helper});
                    try Exprs.emitMapPtrExpr(self, m_inner[0], vec_is_arrow);
                    try self.write(")");
                } else {
                    try Exprs.emitMapBaseExpr(self, m_inner[0], vec_is_arrow);
                    try self.write(".items.ptr");
                }
                return;
            }
            if (std.mem.eql(u8, raw_method, "resize") and (args.len == 1 or args.len == 2)) {
                self.uses_std = true;
                if (is_any_str_base) {
                    if (is_wstr_base) self.uses_wstring_helpers = true else self.uses_string_helpers = true;
                    try self.print("{s}.resize(", .{str_helper});
                    try Exprs.emitMapPtrExpr(self, m_inner[0], vec_is_arrow);
                    try self.write(", ");
                    try Exprs.emitIndexExpr(self, args[0]);
                    try self.write(", ");
                    if (args.len == 2) try Exprs.emitExpr(self, args[1]) else try self.write("0");
                    try self.write(")");
                    return;
                }
                const lbl = try self.allocBlkLabel();
                try self.print("({s}: {{ const _vp = ", .{lbl});
                try Exprs.emitMapPtrExpr(self, m_inner[0], vec_is_arrow);
                try self.write("; const _old_len = _vp.items.len; const _new_len: usize = ");
                try Exprs.emitIndexExpr(self, args[0]);
                try self.print("; _vp.resize({s}.heap.c_allocator, _new_len) catch @panic(\"OOM\"); if (_new_len > _old_len) ", .{self.std_alias});
                if (args.len == 2) {
                    try self.write("@memset(_vp.items[_old_len..], ");
                    try Exprs.emitExpr(self, args[1]);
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
                    try Exprs.emitMapPtrExpr(self, m_inner[0], vec_is_arrow);
                    try self.write(", ");
                    try Exprs.emitIndexExpr(self, args[0]);
                    try self.write(")");
                    return;
                }
                try Exprs.emitMapBaseExpr(self, m_inner[0], vec_is_arrow);
                try self.print(".ensureTotalCapacity({s}.heap.c_allocator, ", .{self.std_alias});
                try Exprs.emitIndexExpr(self, args[0]);
                try self.write(") catch @panic(\"OOM\")");
                return;
            }
            if (std.mem.eql(u8, raw_method, "at") and args.len == 1) {
                try Exprs.emitMapBaseExpr(self, m_inner[0], vec_is_arrow);
                try self.write(".items[");
                try Exprs.emitIndexExpr(self, args[0]);
                try self.write("]");
                return;
            }
            if (std.mem.eql(u8, raw_method, "front") and args.len == 0) {
                try Exprs.emitMapBaseExpr(self, m_inner[0], vec_is_arrow);
                try self.write(".items[0]");
                return;
            }
            if (std.mem.eql(u8, raw_method, "back") and args.len == 0) {
                if (AstUtils.isTrivialExpr(m_inner[0]) and !vec_is_arrow) {
                    try Exprs.emitMapBaseExpr(self, m_inner[0], false);
                    try self.write(".items[");
                    try Exprs.emitMapBaseExpr(self, m_inner[0], false);
                    try self.write(".items.len - 1]");
                } else {
                    const lbl = try self.allocBlkLabel();
                    try self.print("({s}: {{ const _v = ", .{lbl});
                    try Exprs.emitMapBaseExpr(self, m_inner[0], vec_is_arrow);
                    try self.print("; break :{s} _v.items[_v.items.len - 1]; }})", .{lbl});
                }
                return;
            }
        }

        // Smart-pointer lifting (`pdfium::UnownedPtr<T>`, `pdfium::RetainPtr<T>`, `std::unique_ptr<T>`) -> `?*T`!
        if (m_inner.len > 0 and AstUtils.isSmartPtrExpr(self, m_inner[0])) {
            if ((std.mem.eql(u8, raw_method, "Get") or std.mem.eql(u8, raw_method, "get") or
                std.mem.eql(u8, raw_method, "Leak") or std.mem.eql(u8, raw_method, "Release") or
                std.mem.eql(u8, raw_method, "release")) and args.len == 0)
            {
                try Exprs.emitExpr(self, m_inner[0]);
                return;
            }
            if (std.mem.eql(u8, raw_method, "operator bool") and args.len == 0) {
                try self.write("(");
                try Exprs.emitExpr(self, m_inner[0]);
                try self.write(" != null)");
                return;
            }
            if (std.mem.eql(u8, raw_method, "Reset") or std.mem.eql(u8, raw_method, "reset")) {
                try Exprs.emitExpr(self, m_inner[0]);
                if (args.len == 0) {
                    try self.write(" = null");
                } else {
                    try self.write(" = ");
                    try Exprs.emitExpr(self, args[0]);
                }
                return;
            }
            // Defaulted move/copy assignment of smart-pointer fields (`unique_ptr::operator=`)
            // inside `T& operator=(T&&) = default` bodies.
            if (std.mem.eql(u8, raw_method, "operator=") and args.len == 1) {
                const seq = self.next_blk_id;
                const lbl = try self.allocBlkLabel();
                try self.print("({s}: {{ const _dst_{d} = &(", .{ lbl, seq });
                try Exprs.emitExpr(self, m_inner[0]);
                try self.write("); ");
                if (AstUtils.extractStdMoveArg(args[0])) |moved_src| {
                    try self.print("const _src_{d} = &(", .{seq});
                    try Exprs.emitExpr(self, moved_src);
                    try self.print("); if (_dst_{d} != _src_{d}) {{ _dst_{d}.* = _src_{d}.*; _src_{d}.* = null; }} ", .{ seq, seq, seq, seq, seq });
                } else {
                    try self.print("_dst_{d}.* = ", .{seq});
                    try Exprs.emitExpr(self, args[0]);
                    try self.write("; ");
                }
                try self.print("break :{s} _dst_{d}; }}).*", .{ lbl, seq });
                return;
            }
        }

        // STL lifting for `std::optional<T>` -> `?T`!
        if (m_inner.len > 0 and AstUtils.isStlOptionalExpr(self, m_inner[0])) {
            if (std.mem.eql(u8, raw_method, "has_value") and args.len == 0) {
                try self.write("(");
                try Exprs.emitExpr(self, m_inner[0]);
                try self.write(" != null)");
                return;
            }
            if (std.mem.eql(u8, raw_method, "value") and args.len == 0) {
                try Exprs.emitExpr(self, m_inner[0]);
                try self.write(".?");
                return;
            }
            if (std.mem.eql(u8, raw_method, "value_or") and args.len == 1) {
                try self.write("(");
                try Exprs.emitExpr(self, m_inner[0]);
                try self.write(" orelse ");
                try Exprs.emitExpr(self, args[0]);
                try self.write(")");
                return;
            }
            if (std.mem.eql(u8, raw_method, "reset") and args.len == 0) {
                try Exprs.emitExpr(self, m_inner[0]);
                try self.write(" = null");
                return;
            }
        }

        // Lifting for `CheckedNumeric<T>` / `FX_SAFE_*` methods!
        if (m_inner.len > 0 and AstUtils.isCheckedNumericExpr(self, m_inner[0])) {
            if (std.mem.eql(u8, raw_method, "IsValid") and args.len == 0) {
                try Exprs.emitExpr(self, m_inner[0]);
                try self.write(".isValid()");
                return;
            }
            if (std.mem.eql(u8, raw_method, "ValueOrDie") and args.len == 0) {
                try Exprs.emitExpr(self, m_inner[0]);
                try self.write(".valueOrDie()");
                return;
            }
            if (std.mem.eql(u8, raw_method, "ValueOrDefault") and args.len == 1) {
                try Exprs.emitExpr(self, m_inner[0]);
                try self.write(".valueOrDefault(");
                try Exprs.emitExpr(self, args[0]);
                try self.write(")");
                return;
            }
        }

        // STL / PDFium lifting for std::span / pdfium::span / pdfium::raw_span / std::string_view / std::array!
        if (m_inner.len > 0 and AstUtils.isStlLiftedExpr(self, m_inner[0])) {
            if ((std.mem.eql(u8, raw_method, "size") or std.mem.eql(u8, raw_method, "length")) and args.len == 0) {
                try Exprs.emitSpanBase(self, m_inner[0]);
                try self.write(".len");
                return;
            }
            if (std.mem.eql(u8, raw_method, "empty") and args.len == 0) {
                try self.write("(");
                try Exprs.emitSpanBase(self, m_inner[0]);
                try self.write(".len == 0)");
                return;
            }
            if (std.mem.eql(u8, raw_method, "data") and args.len == 0) {
                try Exprs.emitSpanBase(self, m_inner[0]);
                try self.write(".ptr");
                return;
            }
            if (std.mem.eql(u8, raw_method, "front") and args.len == 0) {
                try Exprs.emitSpanBase(self, m_inner[0]);
                try self.write("[0]");
                return;
            }
            if (std.mem.eql(u8, raw_method, "back") and args.len == 0) {
                if (AstUtils.isTrivialExpr(m_inner[0])) {
                    try Exprs.emitSpanBase(self, m_inner[0]);
                    try self.write("[");
                    try Exprs.emitSpanBase(self, m_inner[0]);
                    try self.write(".len - 1]");
                } else {
                    const lbl = try self.allocBlkLabel();
                    try self.print("({s}: {{ const _s = ", .{lbl});
                    try Exprs.emitExpr(self, m_inner[0]);
                    try self.print("; break :{s} _s[_s.len - 1]; }})", .{lbl});
                }
                return;
            }
            if (std.mem.eql(u8, raw_method, "first")) {
                if (args.len == 1) {
                    try Exprs.emitSpanBase(self, m_inner[0]);
                    try self.write("[0..");
                    try Exprs.emitIndexExpr(self, args[0]);
                    try self.write("]");
                    return;
                }
                if (args.len == 0) {
                    const targs = try Decls.extractTemplateArgsFromNode(self, callee);
                    const n_str = if (targs.len >= 1)
                        Types.stripCppIntSuffix(targs[0])
                    else
                        Types.extractSpanStaticExtent(ClangAst.getDesugaredQualType(node)) orelse
                            Types.extractSpanStaticExtent(ClangAst.getQualType(node)) orelse "0";
                    try Exprs.emitSpanBase(self, m_inner[0]);
                    try self.print("[0..{s}]", .{n_str});
                    return;
                }
            }
            if (std.mem.eql(u8, raw_method, "last")) {
                if (args.len == 1) {
                    if (AstUtils.isTrivialExpr(m_inner[0])) {
                        try Exprs.emitSpanBase(self, m_inner[0]);
                        try self.write("[");
                        try Exprs.emitSpanBase(self, m_inner[0]);
                        try self.write(".len - ");
                        try Exprs.emitIndexExpr(self, args[0]);
                        try self.write("..]");
                    } else {
                        const lbl = try self.allocBlkLabel();
                        try self.print("({s}: {{ const _s = ", .{lbl});
                        try Exprs.emitExpr(self, m_inner[0]);
                        try self.write("; break :");
                        try self.print("{s} _s[_s.len - ", .{lbl});
                        try Exprs.emitIndexExpr(self, args[0]);
                        try self.write("..]; })");
                    }
                    return;
                }
                if (args.len == 0) {
                    const targs = try Decls.extractTemplateArgsFromNode(self, callee);
                    const n_str = if (targs.len >= 1)
                        Types.stripCppIntSuffix(targs[0])
                    else
                        Types.extractSpanStaticExtent(ClangAst.getDesugaredQualType(node)) orelse "0";
                    if (AstUtils.isTrivialExpr(m_inner[0])) {
                        try Exprs.emitSpanBase(self, m_inner[0]);
                        try self.write("[");
                        try Exprs.emitSpanBase(self, m_inner[0]);
                        try self.print(".len - {s}..]", .{n_str});
                    } else {
                        const lbl = try self.allocBlkLabel();
                        try self.print("({s}: {{ const _s = ", .{lbl});
                        try Exprs.emitExpr(self, m_inner[0]);
                        try self.print("; break :{s} _s[_s.len - {s}..]; }})", .{ lbl, n_str });
                    }
                    return;
                }
            }
            if (std.mem.eql(u8, raw_method, "split_at") and args.len == 1) {
                const lbl = try self.allocBlkLabel();
                try self.print("({s}: {{ const _s = ", .{lbl});
                try Exprs.emitSpanBase(self, m_inner[0]);
                try self.write("; const _n: usize = ");
                try Exprs.emitIndexExpr(self, args[0]);
                try self.print("; break :{s} .{{ .first = _s[0.._n], .second = _s[_n..] }}; }})", .{lbl});
                return;
            }
            if (std.mem.eql(u8, raw_method, "subspan")) {
                // Strip trailing defaulted count args (`dynamic_extent`) from runtime subspan(off).
                var rt_args = args;
                while (rt_args.len > 0 and std.mem.eql(u8, ClangAst.getKind(rt_args[rt_args.len - 1]), "CXXDefaultArgExpr")) {
                    rt_args = rt_args[0 .. rt_args.len - 1];
                }
                if (rt_args.len == 1) {
                    try Exprs.emitSpanBase(self, m_inner[0]);
                    try self.write("[");
                    try Exprs.emitIndexExpr(self, rt_args[0]);
                    try self.write("..]");
                    return;
                }
                if (rt_args.len == 2) {
                    try Exprs.emitSpanBase(self, m_inner[0]);
                    try self.write("[");
                    try Exprs.emitIndexExpr(self, rt_args[0]);
                    try self.write("..][0..");
                    try Exprs.emitIndexExpr(self, rt_args[1]);
                    try self.write("]");
                    return;
                }
                if (rt_args.len == 0) {
                    const targs = try Decls.extractTemplateArgsFromNode(self, callee);
                    const off_s = if (targs.len >= 1) Types.stripCppIntSuffix(targs[0]) else "0";
                    try Exprs.emitSpanBase(self, m_inner[0]);
                    try self.print("[{s}..]", .{off_s});
                    if (targs.len >= 2) {
                        const len_s = Types.stripCppIntSuffix(targs[1]);
                        try self.print("[0..{s}]", .{len_s});
                    } else if (Types.extractSpanStaticExtent(ClangAst.getDesugaredQualType(node))) |ext| {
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

        // `std::initializer_list<T>` lifted to `[]const T`: `.size()` -> `.len`, `.empty()` -> `(.len == 0)`.
        if (m_inner.len > 0 and AstUtils.isStdInitializerListExpr(m_inner[0])) {
            if (std.mem.eql(u8, raw_method, "size") and args.len == 0) {
                try Exprs.emitExpr(self, m_inner[0]);
                try self.write(".len");
                return;
            }
            if (std.mem.eql(u8, raw_method, "empty") and args.len == 0) {
                try self.write("(");
                try Exprs.emitExpr(self, m_inner[0]);
                try self.write(".len == 0)");
                return;
            }
        }

        const mdecl_id = ClangAst.getReferencedMemberDeclId(callee) orelse "";
        var zig_method = self.decl_zig_names.get(mdecl_id) orelse
            (try Types.mapCppOperatorNameEx(self.arena, raw_method, true, args.len)) orelse
            raw_method;
        const ref_flags = self.param_is_ref.get(mdecl_id) orelse
            (if (m_inner.len > 0)
                try lookupMethodRefFlagsByRecv(self, ClangAst.getQualType(m_inner[0]), ClangAst.getDesugaredQualType(m_inner[0]), raw_method, args.len)
            else
                null);
        const ptr_flags = self.fn_param_is_ptr.get(mdecl_id);
        const vt_flags = self.fn_param_is_vtable.get(mdecl_id);
        const variadic_fixed = self.variadic_fn_fixed_params.get(mdecl_id);
        const is_arrow = ClangAst.getBool(callee, "isArrow");
        const method_returns_err = mdecl_id.len > 0 and self.fn_returns_error.contains(mdecl_id);
        const ret_is_lval = ExternalDecls.isLvalueRefReturnCall(self, node, raw_method);

        // Demand-driven external method synthesis: when calling a method on a
        // skipped-header external record/template (including inherited base methods
        // accessed through a derived receiver, or virtual overrides declared in the
        // user TU but invoked through an external base class pointer like
        // `dict->CloneNonCyclic(...)`), upgrade the concrete receiver type and
        // synthesize the exact typed stub method on it (disambiguating differing
        // arities into `m`, `m_2`, ... so call sites and stubs match!).
        var ext_call_recorded_on_derived = false;
        if (m_inner.len > 0) {
            const unwrapped_mrecv = AstUtils.unwrapCastsAndParens(m_inner[0]);
            const u_mrecv_qt = ClangAst.getQualType(unwrapped_mrecv);
            const u_mrecv_dqt = ClangAst.getDesugaredQualType(unwrapped_mrecv);
            const recv_is_ext = ExternalDecls.wouldResolveExternalRecordKey(self, u_mrecv_qt, u_mrecv_dqt) or
                ExternalDecls.wouldResolveExternalRecordKey(self, ClangAst.getQualType(m_inner[0]), ClangAst.getDesugaredQualType(m_inner[0]));
            if (mdecl_id.len == 0 or !self.user_decl_ids.contains(mdecl_id) or recv_is_ext) {
                var rec_key_opt = try ExternalDecls.resolveExternalRecordKey(self, u_mrecv_qt, u_mrecv_dqt);
                if (rec_key_opt != null) {
                    // Only peel `ImplicitCastExpr(DerivedToBase)` later when emitting the
                    // receiver — NEVER peel an explicit `CXXStaticCastExpr` like
                    // `static_cast<const ExtObj*>(dict)->CloneIt()`, which stays on `ExtObj`!
                    if (std.mem.eql(u8, ClangAst.getKind(m_inner[0]), "ImplicitCastExpr")) {
                        ext_call_recorded_on_derived = true;
                    }
                } else {
                    if (AstUtils.unwrapToDerivedToBase(m_inner[0])) |d2b| {
                        const d2b_in = ClangAst.getInner(d2b);
                        if (d2b_in.len > 0) {
                            if (Exprs.findConcreteBaseTerminalName(self, ClangAst.getQualType(d2b_in[0]), ClangAst.getQualType(d2b))) |et| {
                                rec_key_opt = try ExternalDecls.resolveExternalRecordKey(self, et, "");
                            }
                        }
                    }
                }
                if (rec_key_opt == null) {
                    rec_key_opt = try ExternalDecls.resolveExternalRecordKey(self, ClangAst.getQualType(m_inner[0]), ClangAst.getDesugaredQualType(m_inner[0]));
                }
                if (rec_key_opt) |rec_key| {
                    const tpl_match = try ExternalDecls.inferTemplateReturnParam(
                        self,
                        rec_key,
                        if (ext_call_recorded_on_derived) u_mrecv_qt else ClangAst.getQualType(m_inner[0]),
                        if (ext_call_recorded_on_derived) u_mrecv_dqt else ClangAst.getDesugaredQualType(m_inner[0]),
                        ClangAst.getQualType(node),
                        ClangAst.getDesugaredQualType(node),
                    );
                    zig_method = try ExternalDecls.recordDemandedExtMember(self, rec_key, .{
                        .name = zig_method,
                        .kind = .method,
                        .qual_type = ClangAst.getQualType(node),
                        .desugared_qual_type = ClangAst.getDesugaredQualType(node),
                        .param_count = args.len,
                        .returns_ref = ret_is_lval,
                        .template_ret_param_idx = tpl_match.param_idx,
                        .template_ret_is_ptr = tpl_match.is_ptr,
                        .template_ret_is_const = tpl_match.is_const,
                        .template_ret_is_cstr = tpl_match.is_cstr,
                        .template_ret_is_unsigned_of_param = tpl_match.is_unsigned_of_param,
                    });
                }
            }
        }

        // Build non-const reference flags from external method signatures so
        // out-parameters (`int& out_val` -> `&out_val`) pass by pointer cleanly.
        var ext_ref_flags_opt: ?[]const bool = ref_flags;
        if (ext_ref_flags_opt == null and mdecl_id.len > 0) {
            if (self.ext_method_by_id.get(mdecl_id)) |em| {
                if (args.len > 0) {
                    const buf = try self.arena.alloc(bool, args.len);
                    for (0..args.len) |i| buf[i] = Types.fnParamIsNonConstRef(em.qual_type, i);
                    ext_ref_flags_opt = buf;
                }
            }
        }

        if (method_returns_err and self.current_fn_can_try) try self.write("try ");
        if (m_inner.len > 0) {
            if (try Exprs.tryEmitConcreteBaseMemberReceiver(self, m_inner[0], is_arrow)) {
                try self.print(".{s}(", .{try Types.escapeZigIdent(self.arena, zig_method)});
            } else {
                const base = AstUtils.unwrapCastsAndParens(m_inner[0]);
                if (std.mem.eql(u8, ClangAst.getKind(base), "CXXThisExpr")) {
                    try Exprs.emitThisExpr(self);
                    try self.print(".{s}(", .{try Types.escapeZigIdent(self.arena, zig_method)});
                } else if (!is_arrow and std.mem.eql(u8, ClangAst.getKind(base), "DeclRefExpr") and
                    ClangAst.getRefDecl(base) != null and
                    self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(base).?)))
                {
                    try Exprs.emitDeclRef(self, base, false);
                    try self.print(".{s}(", .{try Types.escapeZigIdent(self.arena, zig_method)});
                } else {
                    const eff_mrecv = if (ext_call_recorded_on_derived) blk_mr: {
                        if (AstUtils.unwrapToDerivedToBase(m_inner[0])) |d2b| {
                            const d2b_in = ClangAst.getInner(d2b);
                            if (d2b_in.len > 0) break :blk_mr d2b_in[0];
                        }
                        break :blk_mr m_inner[0];
                    } else m_inner[0];
                    if (is_arrow and AstUtils.isFixedArrayDecayExpr(eff_mrecv)) {
                        // Fixed-size array decayed to pointer for `arr->method()` (e.g.
                        // `step->beams_->heap()`): index element `[0]` directly on the array
                        // instead of emitting a stray leading `&` that breaks `&arr->method()`.
                        const arr_base = AstUtils.unwrapArrayToPointerDecay(eff_mrecv);
                        try Exprs.emitExpr(self, arr_base);
                        try self.print("[0].{s}(", .{try Types.escapeZigIdent(self.arena, zig_method)});
                    } else {
                        try Exprs.emitExpr(self, eff_mrecv);
                        if (is_arrow) {
                            const is_opt = AstUtils.exprProducesOptionalPtr(self, eff_mrecv);
                            const is_many = AstUtils.isExprIndexedPtr(self, eff_mrecv) and !AstUtils.isNewArrayExpr(self, eff_mrecv);
                            if (is_opt) try self.write(".?");
                            if (is_many) try self.write("[0]");
                            try self.print(".{s}(", .{try Types.escapeZigIdent(self.arena, zig_method)});
                        } else {
                            try self.print(".{s}(", .{try Types.escapeZigIdent(self.arena, zig_method)});
                        }
                    }
                }
            }
        } else {
            try Exprs.emitThisExpr(self);
            try self.print(".{s}(", .{try Types.escapeZigIdent(self.arena, zig_method)});
        }

        try emitCallArgList(self, args, ext_ref_flags_opt, ptr_flags, vt_flags, variadic_fixed, false, if (mdecl_id.len > 0) mdecl_id else null);
        try self.write(")");
        if (ret_is_lval) {
            _ = try ExternalDecls.resolveExternalRecordKey(self, ClangAst.getQualType(node), ClangAst.getDesugaredQualType(node));
            try self.write(".*");
        }
        if (method_returns_err and !self.current_fn_can_try) try self.write(" catch unreachable");
        return;
    }

    try emitCallExpr(self, node);
}

pub fn emitOperatorCallExpr(self: *CppTranslator, node: std.json.Value) anyerror!void {
    const inner = ClangAst.getInner(node);
    if (inner.len < 2) return;
    const op_name = AstUtils.findCalleeName(inner[0]) orelse "";

    // 0. Unwrap GTest diagnostic streaming (`EXPECT_EQ(a, b) << msg << val`).
    if (std.mem.eql(u8, op_name, "operator<<") and inner.len >= 3) {
        const root = AstUtils.unwrapGtestStreamExpr(node);
        if (!std.mem.eql(u8, ClangAst.getId(root), ClangAst.getId(node))) {
            try Exprs.emitExpr(self, root);
            return;
        }
    }

    // 0b. Smart pointer operators (`UnownedPtr`/`RetainPtr`/`unique_ptr` -> `?*T`).
    if (AstUtils.isSmartPtrExpr(self, inner[1])) {
        if (std.mem.eql(u8, op_name, "operator->") and inner.len == 2) {
            // Outer `MemberExpr` / `CXXMemberCallExpr` already appends `.?.member`.
            try Exprs.emitExpr(self, inner[1]);
            return;
        }
        if (std.mem.eql(u8, op_name, "operator*") and inner.len == 2) {
            try Exprs.emitExpr(self, inner[1]);
            try self.write(".?.*");
            return;
        }
        if (std.mem.eql(u8, op_name, "operator[]") and inner.len >= 3) {
            try Exprs.emitExpr(self, inner[1]);
            try self.write(".?[");
            try Exprs.emitIndexExpr(self, inner[2]);
            try self.write("]");
            return;
        }
        if (std.mem.eql(u8, op_name, "operator=") and inner.len >= 3) {
            try Exprs.emitExpr(self, inner[1]);
            try self.write(" = ");
            try Exprs.emitExpr(self, inner[2]);
            return;
        }
        if ((std.mem.eql(u8, op_name, "operator==") or std.mem.eql(u8, op_name, "operator!=")) and inner.len >= 3) {
            const sym = op_name["operator".len..];
            try self.write("(");
            try Exprs.emitExpr(self, inner[1]);
            try self.print(" {s} ", .{sym});
            try Exprs.emitExpr(self, inner[2]);
            try self.write(")");
            return;
        }
    }

    // 0c. Lifted `std::map` / `std::unordered_map` iterator operators:
    // - `it != m.end()` / `it == m.end()` (or `m.find(k) != m.end()`) -> `(it != null)` / `(it == null)`
    // - `it->first` / `it->second` (`operator->` on `map_opt_entry`) -> pass `it` to outer `MemberExpr`
    if ((std.mem.eql(u8, op_name, "operator==") or std.mem.eql(u8, op_name, "operator!=")) and inner.len >= 3) {
        const sym = op_name["operator".len..];
        if (AstUtils.isStlMapEndExpr(self, inner[2]) and AstUtils.isMapOptEntryExpr(self, inner[1])) {
            try self.write("(");
            try Exprs.emitExpr(self, inner[1]);
            try self.print(" {s} null)", .{sym});
            return;
        }
        if (AstUtils.isStlMapEndExpr(self, inner[1]) and AstUtils.isMapOptEntryExpr(self, inner[2])) {
            try self.write("(");
            try Exprs.emitExpr(self, inner[2]);
            try self.print(" {s} null)", .{sym});
            return;
        }
    }
    if ((std.mem.eql(u8, op_name, "operator->") or std.mem.eql(u8, op_name, "operator*")) and inner.len == 2 and AstUtils.isMapOptEntryExpr(self, inner[1])) {
        try Exprs.emitExpr(self, inner[1]);
        return;
    }

    // 1. STL `std::map<K, V>::operator[]` and `std::vector<T>::operator[]`
    if (std.mem.eql(u8, op_name, "operator[]") and inner.len >= 3) {
        if (AstUtils.isStlMapExpr(self, inner[1])) {
            // Emit `zest_map.getOrPutPtr(&m, k).*` with NO outer parens so
            // it remains a genuine mutable Zig lvalue (`m[k] += 5`, `m[k]++`,
            // `ms[k] = "hi"`, `mv[k].push_back(7)`).
            self.uses_map_helpers = true;
            try self.write("zest_map.getOrPutPtr(");
            try Exprs.emitMapPtrExpr(self, inner[1], false);
            try self.write(", ");
            try Exprs.emitMapKeyArg(self, inner[2], AstUtils.isStlStringMapExpr(self, inner[1]));
            try self.write(").*");
            return;
        }
        if (AstUtils.isStlVectorExpr(self, inner[1])) {
            const base = AstUtils.unwrapCastsAndParens(inner[1]);
            if (std.mem.eql(u8, ClangAst.getKind(base), "DeclRefExpr") and
                ClangAst.getRefDecl(base) != null and
                self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(base).?)))
            {
                try Exprs.emitDeclRef(self, base, false);
            } else {
                try Exprs.emitExpr(self, inner[1]);
            }
            try self.write(".items[");
            try Exprs.emitIndexExpr(self, inner[2]);
            try self.write("]");
            return;
        }
        if (AstUtils.isStlLiftedExpr(self, inner[1])) {
            try Exprs.emitSpanBase(self, inner[1]);
            try self.write("[");
            try Exprs.emitIndexExpr(self, inner[2]);
            try self.write("]");
            return;
        }
    }

    // `operator==` / `operator!=` on `std::pair<A, B>` (`ZestPair`) -> `lhs.eql(rhs)` / `!lhs.eql(rhs)`.
    if ((std.mem.eql(u8, op_name, "operator==") or std.mem.eql(u8, op_name, "operator!=")) and
        inner.len >= 3 and (Types.isStlPairType(ClangAst.getQualType(inner[1])) or Types.isStlPairType(ClangAst.getDesugaredQualType(inner[1]))))
    {
        if (std.mem.eql(u8, op_name, "operator!=")) try self.write("!");
        try self.write("(");
        try Exprs.emitExpr(self, inner[1]);
        try self.write(").eql(");
        try Exprs.emitExpr(self, inner[2]);
        try self.write(")");
        return;
    }
    // 1b. Direct assignment & equality on lifted spans / std::array / std::optional / std::vector / std::string
    // (e.g. `data = data.subspan(fill);` -> `data = data[fill..];` NOT `data.assign(...)`!)
    if ((std.mem.eql(u8, op_name, "operator==") or std.mem.eql(u8, op_name, "operator!=")) and
        inner.len >= 3 and (Types.isStringViewType(ClangAst.getQualType(inner[1])) or Types.isStringViewType(ClangAst.getDesugaredQualType(inner[1])) or
        Types.isStringViewType(ClangAst.getQualType(inner[2])) or Types.isStringViewType(ClangAst.getDesugaredQualType(inner[2])) or
        Types.isStlWStringViewType(ClangAst.getQualType(inner[1])) or Types.isStlWStringViewType(ClangAst.getDesugaredQualType(inner[1])) or
        Types.isStlWStringViewType(ClangAst.getQualType(inner[2])) or Types.isStlWStringViewType(ClangAst.getDesugaredQualType(inner[2]))))
    {
        const is_wide_sv = Types.isStlWStringViewType(ClangAst.getQualType(inner[1])) or Types.isStlWStringViewType(ClangAst.getDesugaredQualType(inner[1])) or
            Types.isStlWStringViewType(ClangAst.getQualType(inner[2])) or Types.isStlWStringViewType(ClangAst.getDesugaredQualType(inner[2]));
        self.uses_std = true;
        if (std.mem.eql(u8, op_name, "operator!=")) try self.write("!");
        try self.print("{s}.mem.eql({s}, ", .{ self.std_alias, if (is_wide_sv) "i32" else "u8" });
        try Exprs.emitStringViewOperand(self, inner[1], is_wide_sv);
        try self.write(", ");
        try Exprs.emitStringViewOperand(self, inner[2], is_wide_sv);
        try self.write(")");
        return;
    }
    // `operator==` / `operator!=` on lifted `std::span<T>` slices (including
    // `span == vec` / `vec == span`) -> `std.mem.eql` with `.items` on any vector side.
    if ((std.mem.eql(u8, op_name, "operator==") or std.mem.eql(u8, op_name, "operator!=")) and
        inner.len >= 3 and (AstUtils.isSpanExpr(self, inner[1]) or AstUtils.isSpanExpr(self, inner[2])))
    {
        const span_side = if (AstUtils.isSpanExpr(self, inner[1])) inner[1] else inner[2];
        self.uses_std = true;
        if (std.mem.eql(u8, op_name, "operator!=")) try self.write("!");
        try self.print("{s}.mem.eql(@TypeOf((", .{self.std_alias});
        try Exprs.emitExpr(self, span_side);
        try self.write(")[0]), ");
        if (AstUtils.isStlVectorExpr(self, inner[1])) {
            try self.write("(");
            try Exprs.emitExpr(self, inner[1]);
            try self.write(").items");
        } else {
            try Exprs.emitExpr(self, inner[1]);
        }
        try self.write(", ");
        if (AstUtils.isStlVectorExpr(self, inner[2])) {
            try self.write("(");
            try Exprs.emitExpr(self, inner[2]);
            try self.write(").items");
        } else {
            try Exprs.emitExpr(self, inner[2]);
        }
        try self.write(")");
        return;
    }
    if ((std.mem.eql(u8, op_name, "operator==") or std.mem.eql(u8, op_name, "operator!=")) and
        inner.len >= 3 and (AstUtils.isStlVectorExpr(self, inner[1]) or AstUtils.isStlVectorExpr(self, inner[2])))
    {
        self.uses_std = true;
        if (std.mem.eql(u8, op_name, "operator!=")) try self.write("!");
        try self.print("{s}.mem.eql(", .{self.std_alias});
        if (AstUtils.isStlVectorExpr(self, inner[1]) and AstUtils.isStlVectorExpr(self, inner[2])) {
            try self.write("@TypeOf((");
            try Exprs.emitExpr(self, inner[1]);
            try self.write(").items[0]), (");
            try Exprs.emitExpr(self, inner[1]);
            try self.write(").items, (");
            try Exprs.emitExpr(self, inner[2]);
            try self.write(").items)");
        } else if (AstUtils.isStlVectorExpr(self, inner[1])) {
            const is_w = AstUtils.isStlWStringExpr(self, inner[1]);
            if (is_w) self.uses_wstring_helpers = true else self.uses_string_helpers = true;
            try self.print("{s}, (", .{if (is_w) "i32" else "u8"});
            try Exprs.emitExpr(self, inner[1]);
            try self.write(").items, ");
            if (is_w) {
                try self.write("zest_wstr.asSlice(");
                try Exprs.emitExpr(self, inner[2]);
                try self.write(")");
            } else {
                try Exprs.emitStringArgAsBytes(self, inner[2]);
            }
            try self.write(")");
        } else {
            const is_w = AstUtils.isStlWStringExpr(self, inner[2]);
            if (is_w) self.uses_wstring_helpers = true else self.uses_string_helpers = true;
            try self.print("{s}, ", .{if (is_w) "i32" else "u8"});
            if (is_w) {
                try self.write("zest_wstr.asSlice(");
                try Exprs.emitExpr(self, inner[1]);
                try self.write(")");
            } else {
                try Exprs.emitStringArgAsBytes(self, inner[1]);
            }
            try self.write(", (");
            try Exprs.emitExpr(self, inner[2]);
            try self.write(").items)");
        }
        return;
    }
    // `operator+=` on `std::string` / `std::wstring`:
    // - single character (`text += ch`, `s += 'x'`) -> `zest_wstr.pushBack(text, ch)`
    // - string/slice/ptr/array (`text += L"foo"`, `s += "bar"`) -> `zest_wstr.append(text, ...)`
    if (std.mem.eql(u8, op_name, "operator+=") and inner.len >= 3 and
        (AstUtils.isStlStringExpr(self, inner[1]) or AstUtils.isStlWStringExpr(self, inner[1])))
    {
        const is_wide = AstUtils.isStlWStringExpr(self, inner[1]);
        const helper = if (is_wide) "zest_wstr" else "zest_str";
        self.uses_std = true;
        if (is_wide) self.uses_wstring_helpers = true else self.uses_string_helpers = true;
        const rhs_u = AstUtils.unwrapCastsAndParens(inner[2]);
        const rhs_qt = ClangAst.getQualType(inner[2]);
        const rhs_dqt = ClangAst.getDesugaredQualType(inner[2]);
        const is_single_char = std.mem.eql(u8, ClangAst.getKind(rhs_u), "CharacterLiteral") or
            Types.isIntegralCppType(rhs_dqt) or Types.isIntegralCppType(rhs_qt);
        if (is_single_char) {
            try self.print("{s}.pushBack(", .{helper});
            try Exprs.emitRefPtr(self, inner[1]);
            try self.write(", ");
            try Exprs.emitExpr(self, inner[2]);
            try self.write(")");
        } else {
            try self.print("{s}.append(", .{helper});
            try Exprs.emitRefPtr(self, inner[1]);
            try self.write(", ");
            try Exprs.emitExpr(self, inner[2]);
            try self.write(")");
        }
        return;
    }
    // `operator+` on `std::string` / `std::wstring` -> `zest_str.concat(a, b)` / `zest_wstr.concat(a, b)`.
    if (std.mem.eql(u8, op_name, "operator+") and inner.len >= 3 and
        (AstUtils.isStlStringExpr(self, inner[1]) or AstUtils.isStlStringExpr(self, inner[2]) or
            AstUtils.isStlWStringExpr(self, inner[1]) or AstUtils.isStlWStringExpr(self, inner[2])))
    {
        const is_wide = AstUtils.isStlWStringExpr(self, inner[1]) or AstUtils.isStlWStringExpr(self, inner[2]);
        const helper = if (is_wide) "zest_wstr" else "zest_str";
        self.uses_std = true;
        if (is_wide) self.uses_wstring_helpers = true else self.uses_string_helpers = true;
        try self.print("{s}.concat(", .{helper});
        try Exprs.emitExpr(self, inner[1]);
        try self.write(", ");
        try Exprs.emitExpr(self, inner[2]);
        try self.write(")");
        return;
    }
    if (std.mem.eql(u8, op_name, "operator=") and inner.len >= 3) {
        if (AstUtils.isStlStringExpr(self, inner[1]) or AstUtils.isStlWStringExpr(self, inner[1])) {
            const is_wide = AstUtils.isStlWStringExpr(self, inner[1]);
            const helper = if (is_wide) "zest_wstr" else "zest_str";
            self.uses_std = true;
            if (is_wide) self.uses_wstring_helpers = true else self.uses_string_helpers = true;
            // All 4 `std::string`/`std::wstring` `operator=` branches return a genuine
            // Zig lvalue (`(_blk: { const _dst_N = ...; break :_blk _dst_N; }).*`)
            // so chained `a = (b = "hi")`, `(s = "hi").size()`, `s = std::string()`,
            // and `return (s = makeStr())` all compile and run cleanly.
            if (AstUtils.extractStdMoveArg(inner[2])) |moved_src| {
                // Move-assign: guard self-move, free destination, transfer ownership, reset source.
                const seq = self.next_blk_id;
                const lbl = try self.allocBlkLabel();
                try self.print("({s}: {{ const _dst_{d} = ", .{ lbl, seq });
                try Exprs.emitRefPtr(self, inner[1]);
                try self.print("; const _src_{d} = ", .{seq});
                try Exprs.emitRefPtr(self, moved_src);
                try self.print("; if (_dst_{d} != _src_{d}) {{ _dst_{d}.deinit({s}.heap.c_allocator); _dst_{d}.* = _src_{d}.*; _src_{d}.* = .empty; }} break :{s} _dst_{d}; }}).*", .{ seq, seq, seq, self.std_alias, seq, seq, seq, lbl, seq });
                return;
            }
            const rhs_same_str = if (is_wide) AstUtils.isStlWStringExpr(self, inner[2]) else AstUtils.isStlStringExpr(self, inner[2]);
            if (rhs_same_str) {
                if (AstUtils.isLvalueExpr(inner[2])) {
                    const seq = self.next_blk_id;
                    const lbl = try self.allocBlkLabel();
                    try self.print("({s}: {{ const _dst_{d} = ", .{ lbl, seq });
                    try Exprs.emitRefPtr(self, inner[1]);
                    try self.print("; {s}.assignCopy(_dst_{d}, ", .{ helper, seq });
                    try Exprs.emitRefPtr(self, inner[2]);
                    try self.print("); break :{s} _dst_{d}; }}).*", .{ lbl, seq });
                } else {
                    // Prvalue string (`s = makeStr()`, `s = std::string()` -> `.empty`):
                    // pin `_val_N: @TypeOf(_dst_N.*)` so `.empty` resolves cleanly,
                    // and evaluate RHS before freeing LHS.
                    const seq = self.next_blk_id;
                    const lbl = try self.allocBlkLabel();
                    try self.print("({s}: {{ const _dst_{d} = ", .{ lbl, seq });
                    try Exprs.emitRefPtr(self, inner[1]);
                    try self.print("; const _val_{d}: @TypeOf(_dst_{d}.*) = ", .{ seq, seq });
                    try Exprs.emitExpr(self, inner[2]);
                    try self.print("; _dst_{d}.deinit({s}.heap.c_allocator); _dst_{d}.* = _val_{d}; break :{s} _dst_{d}; }}).*", .{ seq, self.std_alias, seq, seq, lbl, seq });
                }
                return;
            }
            // Assigning C-string literal, `const char*`/`const wchar_t*`, `string_view`, or fixed array.
            const seq = self.next_blk_id;
            const lbl = try self.allocBlkLabel();
            try self.print("({s}: {{ const _dst_{d} = ", .{ lbl, seq });
            try Exprs.emitRefPtr(self, inner[1]);
            if (is_wide) {
                try self.print("; zest_wstr.assignCStr(_dst_{d}, ", .{seq});
                try Exprs.emitExpr(self, inner[2]);
            } else {
                try self.print("; zest_str.assignSlice(_dst_{d}, ", .{seq});
                try Exprs.emitStringArgAsBytes(self, inner[2]);
            }
            try self.print("); break :{s} _dst_{d}; }}).*", .{ lbl, seq });
            return;
        }
        if (AstUtils.isStlVectorExpr(self, inner[1])) {
            self.uses_std = true;
            // Unique `_dst_N`/`_src_N`/`_val_N` names prevent shadowing in chained
            // `a = (b = makeVec())`, and trailing `.*` produces a true Zig lvalue
            // so `.size()`, chained copy-assign, and `return (v = makeVec())` all work!
            if (AstUtils.extractStdMoveArg(inner[2])) |moved_src| {
                const seq = self.next_blk_id;
                const lbl = try self.allocBlkLabel();
                try self.print("({s}: {{ const _dst_{d} = ", .{ lbl, seq });
                try Exprs.emitRefPtr(self, inner[1]);
                try self.print("; const _src_{d} = ", .{seq});
                try Exprs.emitRefPtr(self, moved_src);
                try self.print("; if (_dst_{d} != _src_{d}) {{ _dst_{d}.deinit({s}.heap.c_allocator); _dst_{d}.* = _src_{d}.*; _src_{d}.* = .empty; }} break :{s} _dst_{d}; }}).*", .{ seq, seq, seq, self.std_alias, seq, seq, seq, lbl, seq });
                return;
            }
            if (AstUtils.isLvalueExpr(inner[2])) {
                const seq = self.next_blk_id;
                const lbl = try self.allocBlkLabel();
                try self.print("({s}: {{ const _dst_{d} = ", .{ lbl, seq });
                try Exprs.emitRefPtr(self, inner[1]);
                try self.print("; const _src_{d} = ", .{seq});
                try Exprs.emitRefPtr(self, inner[2]);
                try self.print("; if (_dst_{d} != _src_{d}) {{ _dst_{d}.clearRetainingCapacity(); _dst_{d}.appendSlice({s}.heap.c_allocator, _src_{d}.items) catch @panic(\"OOM\"); }} break :{s} _dst_{d}; }}).*", .{ seq, seq, seq, seq, self.std_alias, seq, lbl, seq });
                return;
            }
            const seq = self.next_blk_id;
            const lbl = try self.allocBlkLabel();
            try self.print("({s}: {{ const _dst_{d} = ", .{ lbl, seq });
            try Exprs.emitRefPtr(self, inner[1]);
            try self.print("; const _val_{d}: @TypeOf(_dst_{d}.*) = ", .{ seq, seq });
            try Exprs.emitExpr(self, inner[2]);
            try self.print("; _dst_{d}.deinit({s}.heap.c_allocator); _dst_{d}.* = _val_{d}; break :{s} _dst_{d}; }}).*", .{ seq, self.std_alias, seq, seq, lbl, seq });
            return;
        }
        if (AstUtils.isStlMapExpr(self, inner[1])) {
            self.uses_map_helpers = true;
            if (AstUtils.extractStdMoveArg(inner[2])) |moved_src| {
                // Move-assign: guard self-move, free destination keys/values, transfer table, reset source.
                const seq = self.next_blk_id;
                const lbl = try self.allocBlkLabel();
                try self.print("({s}: {{ const _dst_{d} = ", .{ lbl, seq });
                try Exprs.emitMapPtrExpr(self, inner[1], false);
                try self.print("; const _src_{d} = ", .{seq});
                try Exprs.emitMapPtrExpr(self, moved_src, false);
                try self.print("; if (_dst_{d} != _src_{d}) {{ zest_map.deinit(_dst_{d}); _dst_{d}.* = _src_{d}.*; _src_{d}.* = .empty; }} break :{s} _dst_{d}; }}).*", .{ seq, seq, seq, seq, seq, seq, lbl, seq });
                return;
            }
            if (AstUtils.isLvalueExpr(inner[2])) {
                // Copy-assign: guard self-assign, deep-clone source before freeing destination.
                const seq = self.next_blk_id;
                const lbl = try self.allocBlkLabel();
                try self.print("({s}: {{ const _dst_{d} = ", .{ lbl, seq });
                try Exprs.emitMapPtrExpr(self, inner[1], false);
                try self.print("; const _src_{d} = ", .{seq});
                try Exprs.emitMapPtrExpr(self, inner[2], false);
                try self.print("; if (_dst_{d} != _src_{d}) {{ const _cloned_{d} = zest_map.clone(_src_{d}); zest_map.deinit(_dst_{d}); _dst_{d}.* = _cloned_{d}; }} break :{s} _dst_{d}; }}).*", .{ seq, seq, seq, seq, seq, seq, seq, lbl, seq });
                return;
            }
            // Prvalue map (`m = std::map<K, V>()` -> `.empty` or `m = makeMap()`):
            // pin `_val_N: @TypeOf(_dst_N.*)` so `.empty` resolves cleanly!
            const seq = self.next_blk_id;
            const lbl = try self.allocBlkLabel();
            try self.print("({s}: {{ const _dst_{d} = ", .{ lbl, seq });
            try Exprs.emitMapPtrExpr(self, inner[1], false);
            try self.print("; const _val_{d}: @TypeOf(_dst_{d}.*) = ", .{ seq, seq });
            try Exprs.emitExpr(self, inner[2]);
            try self.print("; zest_map.deinit(_dst_{d}); _dst_{d}.* = _val_{d}; break :{s} _dst_{d}; }}).*", .{ seq, seq, seq, lbl, seq });
            return;
        }
        if (AstUtils.isStlLiftedExpr(self, inner[1]) or AstUtils.isStlOptionalExpr(self, inner[1])) {
            try Exprs.emitExpr(self, inner[1]);
            try self.write(" = ");
            try Exprs.emitExpr(self, inner[2]);
            return;
        }
        if (AstUtils.isCheckedNumericExpr(self, inner[1])) {
            try Exprs.emitExpr(self, inner[1]);
            try self.write(" = ");
            if (AstUtils.isCheckedNumericExpr(self, inner[2])) {
                try Exprs.emitExpr(self, inner[2]);
            } else {
                const cn_ty = try Types.translateType(self, ClangAst.getDesugaredQualType(inner[1]), false);
                try self.print("{s}.init(", .{cn_ty});
                try Exprs.emitExpr(self, inner[2]);
                try self.write(")");
            }
            return;
        }
    }

    // 1c. `CheckedNumeric<T>` compound assignment operators (`+=`, `-=`, `*=`, `/=`, `%=`, `<<=`, `>>=`, `|=`, `&=`, `^=`)!
    if (inner.len >= 3 and AstUtils.isCheckedNumericExpr(self, inner[1])) {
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
        else if (std.mem.eql(u8, op_name, "operator+"))
            "add"
        else if (std.mem.eql(u8, op_name, "operator-"))
            "sub"
        else if (std.mem.eql(u8, op_name, "operator*"))
            "mul"
        else if (std.mem.eql(u8, op_name, "operator/"))
            "div"
        else
            null;
        if (cn_method) |cm| {
            try Exprs.emitExpr(self, inner[1]);
            try self.print(".{s}(", .{cm});
            try Exprs.emitExpr(self, inner[2]);
            try self.write(")");
            return;
        }
    }

    // 1c-1b. Commutative/non-commutative `scalar <op> CheckedNumeric<T>` (e.g. `1 + cn`, `100 - cn`):
    // lift LHS into `CheckedNumeric(T).init(lhs)` and invoke `.add`/`.sub`/`.mul`/`.div`.
    if (inner.len >= 3 and !AstUtils.isCheckedNumericExpr(self, inner[1]) and AstUtils.isCheckedNumericExpr(self, inner[2])) {
        const cn_bin_method: ?[]const u8 = if (std.mem.eql(u8, op_name, "operator+"))
            "add"
        else if (std.mem.eql(u8, op_name, "operator-"))
            "sub"
        else if (std.mem.eql(u8, op_name, "operator*"))
            "mul"
        else if (std.mem.eql(u8, op_name, "operator/"))
            "div"
        else
            null;
        if (cn_bin_method) |cm| {
            const res_cn_dqt = ClangAst.getDesugaredQualType(node);
            const cn_ty = if (Types.isCheckedNumericType(res_cn_dqt))
                try Types.translateType(self, res_cn_dqt, false)
            else
                try Types.translateType(self, ClangAst.getDesugaredQualType(inner[2]), false);
            try self.print("{s}.init(", .{cn_ty});
            try Exprs.emitExpr(self, inner[1]);
            try self.print(").{s}(", .{cm});
            try Exprs.emitExpr(self, inner[2]);
            try self.write(")");
            return;
        }
    }

    // 1c-2. Unary `operator-` on `CheckedNumeric<T>` -> `.neg()`.
    if (inner.len == 2 and std.mem.eql(u8, op_name, "operator-") and AstUtils.isCheckedNumericExpr(self, inner[1])) {
        try Exprs.emitExpr(self, inner[1]);
        try self.write(".neg()");
        return;
    }

    // 1c-3. Overloaded operator where operands are primitive scalars,
    // transparently-lifted `StrictNumeric<T>`, enum-typed integers, or dependent
    // template params (`_Tp`) — e.g. `cur_low.ValueOrDie() < high`,
    // `!(u->flags & USER_ALLOCATED)`, `1 / b`, `-self.im`, `a + b` on `_Tp`.
    // NEVER hijack user-defined free operators (like `operator*(float, Vec2)`).
    if (std.mem.startsWith(u8, op_name, "operator")) {
        const callee_id_1c3 = AstUtils.findCalleeRefId(inner[0]);
        const is_user_defined_op = callee_id_1c3 != null and self.decl_zig_names.contains(callee_id_1c3.?);
        const lhs_u_1c3 = AstUtils.unwrapCastsAndParens(inner[1]);
        const lhs_is_tparam = self.known_template_param_names.contains(Types.stripTypeQualifiers(ClangAst.getQualType(lhs_u_1c3)));
        const lhs_zig_1c3 = if (!is_user_defined_op and !lhs_is_tparam)
            try Types.translateType(self, if (ClangAst.getDesugaredQualType(inner[1]).len > 0) ClangAst.getDesugaredQualType(inner[1]) else ClangAst.getQualType(inner[1]), false)
        else
            "";
        const lhs_is_ext_enum = blk_lee: {
            const b1 = Types.bareNameAfterColons(Types.stripTypeQualifiers(ClangAst.getDesugaredQualType(inner[1])));
            const b2 = Types.bareNameAfterColons(Types.stripTypeQualifiers(ClangAst.getQualType(inner[1])));
            if (self.ext_sym_by_name.get(b1) orelse self.ext_sym_by_name.get(b2)) |es| {
                if (es.kind == .enum_decl) break :blk_lee true;
            }
            break :blk_lee self.enum_underlying_types.contains(b1) or self.enum_underlying_types.contains(b2);
        };
        const lhs_is_prim = !is_user_defined_op and (AstUtils.isPrimitiveOrLiftedScalarExpr(inner[1]) or lhs_is_tparam or lhs_is_ext_enum or Types.isNumericZigType(lhs_zig_1c3) or std.mem.eql(u8, lhs_zig_1c3, "bool"));
        if (lhs_is_prim and inner.len == 2 and std.mem.eql(u8, op_name, "operator!")) {
            try self.write("!(");
            try Stmts.emitBoolExpr(self, inner[1]);
            try self.write(")");
            return;
        }
        if (lhs_is_prim and inner.len == 2 and std.mem.eql(u8, op_name, "operator-")) {
            try self.write("-(");
            try Exprs.emitExpr(self, inner[1]);
            try self.write(")");
            return;
        }
        if (lhs_is_prim and inner.len >= 3) {
            const sym = op_name["operator".len..];
            if (std.mem.eql(u8, sym, "<") or std.mem.eql(u8, sym, "<=") or
                std.mem.eql(u8, sym, ">") or std.mem.eql(u8, sym, ">=") or
                std.mem.eql(u8, sym, "==") or std.mem.eql(u8, sym, "!=") or
                std.mem.eql(u8, sym, "+") or std.mem.eql(u8, sym, "-") or
                std.mem.eql(u8, sym, "*") or std.mem.eql(u8, sym, "/") or
                std.mem.eql(u8, sym, "%") or std.mem.eql(u8, sym, "&") or
                std.mem.eql(u8, sym, "|") or std.mem.eql(u8, sym, "^"))
            {
                const rhs_u = AstUtils.unwrapCastsAndParens(inner[2]);
                const rhs_is_tparam = self.known_template_param_names.contains(Types.stripTypeQualifiers(ClangAst.getQualType(rhs_u)));
                const rhs_zig_1c3 = if (!rhs_is_tparam)
                    try Types.translateType(self, if (ClangAst.getDesugaredQualType(inner[2]).len > 0) ClangAst.getDesugaredQualType(inner[2]) else ClangAst.getQualType(inner[2]), false)
                else
                    "";
                if (AstUtils.isPrimitiveOrLiftedScalarExpr(inner[2]) or rhs_is_tparam or Types.isNumericZigType(rhs_zig_1c3) or std.mem.eql(u8, rhs_zig_1c3, "bool")) {
                    if (std.mem.eql(u8, sym, "/") and (lhs_is_tparam or rhs_is_tparam)) {
                        try Exprs.emitDependentDiv(self, inner[1], inner[2]);
                        return;
                    }
                    if (std.mem.eql(u8, sym, "/") and Types.isSignedIntZigType(lhs_zig_1c3)) {
                        try self.write("@divTrunc(");
                        try Exprs.emitExpr(self, inner[1]);
                        try self.write(", ");
                        try Exprs.emitExpr(self, inner[2]);
                        try self.write(")");
                        return;
                    }
                    try self.write("(");
                    if (Types.isFloatZigType(lhs_zig_1c3) and rhs_is_tparam) {
                        try Exprs.emitExpr(self, inner[1]);
                        try self.print(" {s} ", .{sym});
                        try Exprs.emitComptimeFloatConvert(self, lhs_zig_1c3, inner[2]);
                    } else if (Types.isFloatZigType(rhs_zig_1c3) and lhs_is_tparam) {
                        try Exprs.emitComptimeFloatConvert(self, rhs_zig_1c3, inner[1]);
                        try self.print(" {s} ", .{sym});
                        try Exprs.emitExpr(self, inner[2]);
                    } else {
                        try Exprs.emitExpr(self, inner[1]);
                        try self.print(" {s} ", .{sym});
                        try Exprs.emitExpr(self, inner[2]);
                    }
                    try self.write(")");
                    return;
                }
            }
        }
    }

    // 1d. `std::ranges::fill(dst, val)` CPO invocation (`operator()` on `fill`)!
    // Coerce fill value to the destination span/slice element type when C++ allows
    // implicit integer narrowing (e.g. `std::ranges::fill(span<uint8_t>, int_val)`).
    if (std.mem.eql(u8, op_name, "operator()") and inner.len >= 4) {
        const cpo_name = AstUtils.findCalleeName(inner[1]) orelse "";
        if (std.mem.eql(u8, cpo_name, "fill")) {
            const dst_qt = ClangAst.getDesugaredQualType(inner[2]);
            const dst_zig = try Types.translateType(self, if (dst_qt.len > 0) dst_qt else ClangAst.getQualType(inner[2]), false);
            const val_dqt = ClangAst.getDesugaredQualType(inner[3]);
            const val_zig = try Types.translateType(self, if (val_dqt.len > 0) val_dqt else ClangAst.getQualType(inner[3]), false);
            const dst_elem_zig: ?[]const u8 = if (std.mem.startsWith(u8, dst_zig, "[]const "))
                dst_zig["[]const ".len..]
            else if (std.mem.startsWith(u8, dst_zig, "[]"))
                dst_zig["[]".len..]
            else
                null;
            try self.write("@memset(");
            try Exprs.emitSliceOrArrayArg(self, inner[2]);
            try self.write(", ");
            if (dst_elem_zig) |de| {
                if (Types.zigIntInfo(de) != null and Types.zigIntInfo(val_zig) != null and !std.mem.eql(u8, de, val_zig) and !AstUtils.isComptimeIntExpr(inner[3])) {
                    try Exprs.emitIntConvert(self, inner[3], val_zig, de);
                } else {
                    try Exprs.emitExpr(self, inner[3]);
                }
            } else {
                try Exprs.emitExpr(self, inner[3]);
            }
            try self.write(")");
            return;
        }
    }

    // 2. STL `std::optional<T>` unary `*` -> `.?`
    if (std.mem.eql(u8, op_name, "operator*") and inner.len == 2 and AstUtils.isStlOptionalExpr(self, inner[1])) {
        try Exprs.emitExpr(self, inner[1]);
        try self.write(".?");
        return;
    }

    // 3. Lambda / functor invocation `operator()` -> `obj.<call_method>(args...)`!
    // Uses the resolved `decl_zig_names` entry so templated functor specializations
    // (`call_i32`, `call_f64`) dispatch to their exact mangled Zig method name.
    if (std.mem.eql(u8, op_name, "operator()")) {
        const cid = AstUtils.findCalleeRefId(inner[0]);
        var call_method = if (cid) |id| self.decl_zig_names.get(id) orelse "call" else "call";
        var ref_flags = if (cid) |id| self.param_is_ref.get(id) else null;
        var ptr_flags = if (cid) |id| self.fn_param_is_ptr.get(id) else null;
        const vt_flags = if (cid) |id| self.fn_param_is_vtable.get(id) else null;
        const op_call_ret_lval = ExternalDecls.isLvalueRefReturnCall(self, node, op_name);
        // Demand-synthesize `call(...)` on external functors & templates
        // (e.g. `stemming::english_stem`, `cv::Mat`, `std::ranges::__lower_bound`).
        var is_ext_functor = false;
        if (cid == null or !self.user_decl_ids.contains(cid.?)) {
            const lhs_u0 = AstUtils.unwrapCastsAndParens(inner[1]);
            const rk_opt = (try ExternalDecls.resolveExternalRecordKey(self, ClangAst.getQualType(lhs_u0), ClangAst.getDesugaredQualType(lhs_u0))) orelse
                try ExternalDecls.resolveExternalRecordKey(self, ClangAst.getQualType(inner[1]), ClangAst.getDesugaredQualType(inner[1]));
            if (rk_opt) |rk| {
                is_ext_functor = true;
                call_method = try ExternalDecls.recordDemandedExtMember(self, rk, .{
                    .name = call_method,
                    .kind = .method,
                    .qual_type = ClangAst.getQualType(node),
                    .desugared_qual_type = ClangAst.getDesugaredQualType(node),
                    .param_count = if (inner.len >= 2) inner.len - 2 else 0,
                    .returns_ref = op_call_ret_lval,
                });
            }
        }
        // For user class-template functor instantiations (`SumSqr_SIMD<u8,i32,i32>::operator()`),
        // Clang assigns the instantiated `CXXMethodDecl` a distinct ID not present in
        // `fn_param_is_ptr`/`param_is_ref` (which indexed the primary template). Recover
        // `ptr_flags` / `ref_flags` directly from the callee's function type so indexed
        // many-pointers (`[*]const u8`) `@ptrCast` cleanly to `?*const T`!
        if (!is_ext_functor and inner.len > 2 and (ptr_flags == null or ref_flags == null)) {
            const op_u = AstUtils.unwrapCastsAndParens(inner[0]);
            const op_sig = if (ClangAst.getDesugaredQualType(op_u).len > 0) ClangAst.getDesugaredQualType(op_u) else ClangAst.getQualType(op_u);
            const call_argc = inner.len - 2;
            if (std.mem.findScalar(u8, op_sig, '(') != null) {
                if (ref_flags == null) {
                    const rbuf = try self.arena.alloc(bool, call_argc);
                    for (0..call_argc) |i| rbuf[i] = Types.ctorParamIsRef(op_sig, i);
                    ref_flags = rbuf;
                }
                if (ptr_flags == null) {
                    const pbuf = try self.arena.alloc(bool, call_argc);
                    for (0..call_argc) |i| pbuf[i] = Types.ctorParamIsPtr(op_sig, i);
                    ptr_flags = pbuf;
                }
            }
        }
        const lhs_u = AstUtils.unwrapCastsAndParens(inner[1]);
        if (std.mem.eql(u8, ClangAst.getKind(lhs_u), "DeclRefExpr") and
            ClangAst.getRefDecl(lhs_u) != null and
            self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(lhs_u).?)))
        {
            try Exprs.emitDeclRef(self, lhs_u, false);
        } else {
            try Exprs.emitExpr(self, inner[1]);
        }
        try self.print(".{s}(", .{try Types.escapeZigIdent(self.arena, call_method)});
        try emitCallArgList(self, inner[2..], ref_flags, ptr_flags, vt_flags, null, false, cid);
        try self.write(")");
        if (op_call_ret_lval) {
            try self.write(".*");
        }
        return;
    }

    // 4. User-defined overloaded member or free operator (`operator+` -> `.add(&b)`, etc.)!
    if (AstUtils.findCalleeRefId(inner[0])) |cid| {
        if (self.decl_zig_names.get(cid)) |zig_name| {
            const ref_flags = self.param_is_ref.get(cid);
            const ptr_flags = self.fn_param_is_ptr.get(cid);
            const vt_flags = self.fn_param_is_vtable.get(cid);
            if (self.member_op_ids.contains(cid)) {
                const lhs_u = AstUtils.unwrapCastsAndParens(inner[1]);
                if (std.mem.eql(u8, ClangAst.getKind(lhs_u), "DeclRefExpr") and
                    ClangAst.getRefDecl(lhs_u) != null and
                    self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(lhs_u).?)))
                {
                    try Exprs.emitDeclRef(self, lhs_u, false);
                } else {
                    try Exprs.emitExpr(self, inner[1]);
                }
                try self.print(".{s}(", .{try Types.escapeZigIdent(self.arena, zig_name)});
                try emitCallArgList(self, inner[2..], ref_flags, ptr_flags, vt_flags, null, false, cid);
                try self.write(")");
                if (ExternalDecls.isLvalueRefReturnCall(self, node, op_name)) {
                    try self.write(".*");
                }
                return;
            } else {
                // Free overloaded operator function (e.g. `operator-(a, b)` -> `sub(&a, &b)`).
                const callee_expr = AstUtils.unwrapFunctionDecay(inner[0]);
                try Exprs.emitExpr(self, callee_expr);
                try self.write("(");
                try emitCallArgList(self, inner[1..], ref_flags, ptr_flags, vt_flags, null, false, cid);
                try self.write(")");
                return;
            }
        }
    }

    // Fallback for non-user operators (e.g. skipped-header member operators,
    // implicit copy assignment, or builtin/STL subscript/arithmetic).
    if (std.mem.eql(u8, op_name, "operator=") and inner.len >= 3) {
        if (try Stmts.tryEmitBareUnionFieldAssign(self, inner[1], inner[2])) {
            return;
        }
        if (Stmts.isExternalCrossTypeOrRvalueAssign(self, node)) {
            if (!Stmts.isZigAssignableLvalueExpr(inner[1])) {
                try Stmts.emitRvalueAssignBlock(self, node, false);
                return;
            }
            // Lvalue LHS with cross-type external `operator=` (e.g. `Mat = MatExpr`,
            // `ByteString = "lit"`, `std::variant<A,B> = A`): synthesize & call `.assign(rhs)`.
            const lhs_unw = AstUtils.unwrapCastsAndParens(inner[1]);
            const rk_opt = (try ExternalDecls.resolveExternalRecordKey(self, ClangAst.getQualType(lhs_unw), ClangAst.getDesugaredQualType(lhs_unw))) orelse
                try ExternalDecls.resolveExternalRecordKey(self, ClangAst.getQualType(inner[1]), ClangAst.getDesugaredQualType(inner[1]));
            if (rk_opt) |rk| {
                const op_ret_qt = ClangAst.getQualType(node);
                const op_ret_lval = !std.mem.eql(u8, op_ret_qt, "void") and ExternalDecls.isLvalueRefReturnCall(self, node, op_name);
                const assign_m = try ExternalDecls.recordDemandedExtMember(self, rk, .{
                    .name = "assign",
                    .kind = .method,
                    .qual_type = op_ret_qt,
                    .desugared_qual_type = ClangAst.getDesugaredQualType(node),
                    .param_count = 1,
                    .returns_ref = op_ret_lval,
                });
                if (std.mem.eql(u8, ClangAst.getKind(lhs_unw), "DeclRefExpr") and
                    ClangAst.getRefDecl(lhs_unw) != null and
                    self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(lhs_unw).?)))
                {
                    try Exprs.emitDeclRef(self, lhs_unw, false);
                } else {
                    try Exprs.emitExpr(self, inner[1]);
                }
                try self.print(".{s}(", .{try Types.escapeZigIdent(self.arena, assign_m)});
                try Exprs.emitExpr(self, inner[2]);
                try self.write(")");
                if (op_ret_lval) try self.write(".*");
                return;
            }
        }
        try Exprs.emitExpr(self, inner[1]);
        try self.write(" = ");
        try Exprs.emitExpr(self, inner[2]);
        return;
    }
    // Member operator declared in a skipped header (not in `decl_zig_names`):
    // route to the deterministic Zig method name (`.arrow()`, `.add(...)`,
    // `.deref()`, `.index(...)`, etc.) so ZERO raw `@"operator..."` leak!
    if (AstUtils.findCalleeRefKind(inner[0])) |ckind| {
        if (std.mem.eql(u8, ckind, "CXXMethodDecl") or std.mem.eql(u8, ckind, "CXXConversionDecl")) {
            const extra_arity = if (inner.len >= 2) inner.len - 2 else 0;
            if (try Types.mapCppOperatorNameEx(self.arena, op_name, true, extra_arity)) |mapped_m_raw| {
                var mapped_m = mapped_m_raw;
                const op_ret_lval = ExternalDecls.isLvalueRefReturnCall(self, node, op_name);
                var op_rec_on_derived = false;
                if (inner.len >= 2) {
                    const lhs_unw = AstUtils.unwrapCastsAndParens(inner[1]);
                    var rk_opt = try ExternalDecls.resolveExternalRecordKey(self, ClangAst.getQualType(lhs_unw), ClangAst.getDesugaredQualType(lhs_unw));
                    if (rk_opt != null) {
                        op_rec_on_derived = true;
                    } else {
                        rk_opt = try ExternalDecls.resolveExternalRecordKey(self, ClangAst.getQualType(inner[1]), ClangAst.getDesugaredQualType(inner[1]));
                    }
                    if (rk_opt) |rec_key| {
                        const recv_for_tpl_qt = if (op_rec_on_derived) ClangAst.getQualType(lhs_unw) else ClangAst.getQualType(inner[1]);
                        const recv_for_tpl_dqt = if (op_rec_on_derived) ClangAst.getDesugaredQualType(lhs_unw) else ClangAst.getDesugaredQualType(inner[1]);
                        const tpl_match = try ExternalDecls.inferTemplateReturnParam(self, rec_key, recv_for_tpl_qt, recv_for_tpl_dqt, ClangAst.getQualType(node), ClangAst.getDesugaredQualType(node));
                        mapped_m = try ExternalDecls.recordDemandedExtMember(self, rec_key, .{
                            .name = mapped_m,
                            .kind = .method,
                            .qual_type = ClangAst.getQualType(node),
                            .desugared_qual_type = ClangAst.getDesugaredQualType(node),
                            .param_count = extra_arity,
                            .returns_ref = op_ret_lval,
                            .template_ret_param_idx = tpl_match.param_idx,
                            .template_ret_is_ptr = tpl_match.is_ptr,
                            .template_ret_is_const = tpl_match.is_const,
                            .template_ret_is_cstr = tpl_match.is_cstr,
                            .template_ret_is_unsigned_of_param = tpl_match.is_unsigned_of_param,
                        });
                    }
                }
                const eff_op_lhs = if (op_rec_on_derived) blk_ol: {
                    if (AstUtils.unwrapToDerivedToBase(inner[1])) |d2b| {
                        const d2b_in = ClangAst.getInner(d2b);
                        if (d2b_in.len > 0) break :blk_ol d2b_in[0];
                    }
                    break :blk_ol inner[1];
                } else inner[1];
                const lhs_u = AstUtils.unwrapCastsAndParens(eff_op_lhs);
                if (AstUtils.unwrapToDerivedToBase(eff_op_lhs) == null and
                    std.mem.eql(u8, ClangAst.getKind(lhs_u), "DeclRefExpr") and
                    ClangAst.getRefDecl(lhs_u) != null and
                    self.ref_var_ids.contains(ClangAst.getId(ClangAst.getRefDecl(lhs_u).?)))
                {
                    try Exprs.emitDeclRef(self, lhs_u, false);
                } else {
                    try Exprs.emitExpr(self, eff_op_lhs);
                }
                try self.print(".{s}(", .{try Types.escapeZigIdent(self.arena, mapped_m)});
                // Pass `&arg` for non-const reference parameters on external member
                // operators (e.g. `istream::operator>>(unsigned int& properties)`)
                // so Zig sees mutation of the extracted target variable.
                var op_ref_flags: ?[]const bool = null;
                if (inner.len > 2) {
                    const op_args = inner[2..];
                    if (AstUtils.findCalleeRefId(inner[0])) |op_cid| {
                        if (self.ext_method_by_id.get(op_cid)) |em| {
                            const buf = try self.arena.alloc(bool, op_args.len);
                            for (0..op_args.len) |i| buf[i] = Types.fnParamIsNonConstRef(em.qual_type, i);
                            op_ref_flags = buf;
                        }
                    }
                    if (op_ref_flags == null and std.mem.eql(u8, op_name, "operator>>") and op_args.len == 1) {
                        const ru = AstUtils.unwrapCastsAndParens(op_args[0]);
                        const rk = ClangAst.getKind(ru);
                        if (std.mem.eql(u8, rk, "DeclRefExpr") or std.mem.eql(u8, rk, "MemberExpr") or std.mem.eql(u8, rk, "ArraySubscriptExpr")) {
                            const buf = try self.arena.alloc(bool, 1);
                            buf[0] = true;
                            op_ref_flags = buf;
                        }
                    }
                }
                try emitCallArgList(self, inner[2..], op_ref_flags, null, null, null, false, null);
                try self.write(")");
                if (op_ret_lval) {
                    try self.write(".*");
                }
                return;
            }
        }
    }
    if (std.mem.eql(u8, op_name, "operator[]") and inner.len >= 3) {
        try Exprs.emitExpr(self, inner[1]);
        try self.write("[");
        try Exprs.emitIndexExpr(self, inner[2]);
        try self.write("]");
        return;
    }
    if (std.mem.startsWith(u8, op_name, "operator") and inner.len >= 3) {
        // Zig forbids `==` / `!=` directly on string literals or byte slices
        // (`error: cannot compare strings with ==`). Lower overloaded string
        // equality against narrow or wide string literals to `std.mem.eql`.
        if ((std.mem.eql(u8, op_name, "operator==") or std.mem.eql(u8, op_name, "operator!=")) and
            (AstUtils.isStringLiteralExpr(inner[1]) or AstUtils.isStringLiteralExpr(inner[2])))
        {
            const is_wide = AstUtils.isWideStringLiteral(AstUtils.unwrapCastsAndParens(inner[1])) or
                AstUtils.isWideStringLiteral(AstUtils.unwrapCastsAndParens(inner[2])) or
                AstUtils.isStlWStringExpr(self, inner[1]) or AstUtils.isStlWStringExpr(self, inner[2]);
            self.uses_std = true;
            if (std.mem.eql(u8, op_name, "operator!=")) try self.write("!");
            if (is_wide) {
                self.uses_wstring_helpers = true;
                try self.print("{s}.mem.eql(i32, zest_wstr.asSlice(", .{self.std_alias});
                try Exprs.emitExpr(self, inner[1]);
                try self.write("), zest_wstr.asSlice(");
                try Exprs.emitExpr(self, inner[2]);
                try self.write("))");
            } else {
                self.uses_string_helpers = true;
                try self.print("{s}.mem.eql(u8, ", .{self.std_alias});
                try Exprs.emitStringArgAsBytes(self, inner[1]);
                try self.write(", ");
                try Exprs.emitStringArgAsBytes(self, inner[2]);
                try self.write(")");
            }
            return;
        }
        // Non-member overloaded operator on an external record/template
        // (e.g. `FCOORD * FCOORD`, `Scalar - Mat`, `istream >> c1`):
        // Zig forbids infix arithmetic/shifts on structs, so dispatch as a
        // synthesized method `lhs.<op>(rhs)` (passing `&rhs` for non-const
        // ref extraction such as `istream >> c1` so Zig sees mutation!).
        const op_lhs_unw = AstUtils.unwrapCastsAndParens(inner[1]);
        const op_rk_derived = try ExternalDecls.resolveExternalRecordKey(self, ClangAst.getQualType(op_lhs_unw), ClangAst.getDesugaredQualType(op_lhs_unw));
        const op_rk_opt = op_rk_derived orelse try ExternalDecls.resolveExternalRecordKey(self, ClangAst.getQualType(inner[1]), ClangAst.getDesugaredQualType(inner[1]));
        if (op_rk_opt) |rec_key| {
            if (try Types.mapCppOperatorNameEx(self.arena, op_name, true, 1)) |mapped_b_raw| {
                const op_ret_lval = ExternalDecls.isLvalueRefReturnCall(self, node, op_name);
                const mapped_b = try ExternalDecls.recordDemandedExtMember(self, rec_key, .{
                    .name = mapped_b_raw,
                    .kind = .method,
                    .qual_type = ClangAst.getQualType(node),
                    .desugared_qual_type = ClangAst.getDesugaredQualType(node),
                    .param_count = 1,
                    .returns_ref = op_ret_lval,
                });
                const eff_b_lhs = if (op_rk_derived != null) blk_bl: {
                    if (AstUtils.unwrapToDerivedToBase(inner[1])) |d2b| {
                        const d2b_in = ClangAst.getInner(d2b);
                        if (d2b_in.len > 0) break :blk_bl d2b_in[0];
                    }
                    break :blk_bl inner[1];
                } else inner[1];
                try Exprs.emitExpr(self, eff_b_lhs);
                try self.print(".{s}(", .{try Types.escapeZigIdent(self.arena, mapped_b)});
                const rhs_u = AstUtils.unwrapCastsAndParens(inner[2]);
                const rhs_k = ClangAst.getKind(rhs_u);
                const rhs_addressable = std.mem.eql(u8, rhs_k, "DeclRefExpr") or
                    std.mem.eql(u8, rhs_k, "MemberExpr") or
                    std.mem.eql(u8, rhs_k, "ArraySubscriptExpr");
                const rhs_is_mut_ref = blk: {
                    if (AstUtils.findCalleeRefId(inner[0])) |cid| {
                        if (self.ext_sym_by_id.get(cid)) |es| {
                            if (Types.fnParamIsNonConstRef(es.qual_type, 1)) break :blk true;
                        }
                    }
                    break :blk std.mem.eql(u8, op_name, "operator>>") and rhs_addressable;
                };
                if (rhs_is_mut_ref and rhs_addressable) {
                    try Exprs.emitArgForRef(self, inner[2]);
                } else {
                    try Exprs.emitExpr(self, inner[2]);
                }
                try self.write(")");
                if (op_ret_lval) try self.write(".*");
                return;
            }
        }
        const sym = op_name["operator".len..];
        const is_cmp_assign = AstUtils.isCompoundAssignOpName(op_name);
        const l_qt = Types.stripTypeQualifiers(ClangAst.getQualType(inner[1]));
        const r_qt = Types.stripTypeQualifiers(ClangAst.getQualType(inner[2]));
        const l_dqt = Types.stripTypeQualifiers(ClangAst.getDesugaredQualType(inner[1]));
        const r_dqt = Types.stripTypeQualifiers(ClangAst.getDesugaredQualType(inner[2]));
        const l_is_dep = Types.isDependentOrAutoType(l_qt) or self.known_template_param_names.contains(l_qt) or
            std.mem.startsWith(u8, l_qt, "type-parameter-") or std.mem.startsWith(u8, l_dqt, "type-parameter-");
        const r_is_dep = Types.isDependentOrAutoType(r_qt) or self.known_template_param_names.contains(r_qt) or
            std.mem.startsWith(u8, r_qt, "type-parameter-") or std.mem.startsWith(u8, r_dqt, "type-parameter-");
        const is_dep_binary = !is_cmp_assign and (l_is_dep or r_is_dep) and
            (std.mem.eql(u8, sym, "+") or std.mem.eql(u8, sym, "-") or
                std.mem.eql(u8, sym, "*") or std.mem.eql(u8, sym, "/") or
                std.mem.eql(u8, sym, "%") or std.mem.eql(u8, sym, "&&") or
                std.mem.eql(u8, sym, "||") or std.mem.eql(u8, sym, "==") or
                std.mem.eql(u8, sym, "!=") or std.mem.eql(u8, sym, "<") or
                std.mem.eql(u8, sym, "<=") or std.mem.eql(u8, sym, ">") or
                std.mem.eql(u8, sym, ">="));
        if (is_dep_binary) {
            try Exprs.emitDependentBinaryOp(self, sym, inner[1], inner[2]);
            return;
        }
        if (!is_cmp_assign) try self.write("(");
        const zig_sym: []const u8 = if (std.mem.eql(u8, sym, "&&"))
            "and"
        else if (std.mem.eql(u8, sym, "||"))
            "or"
        else
            sym;
        try Exprs.emitExpr(self, inner[1]);
        try self.print(" {s} ", .{zig_sym});
        try Exprs.emitExpr(self, inner[2]);
        if (!is_cmp_assign) try self.write(")");
        return;
    }
    // Unary non-user operator fallback (`operator->`, `operator*`, `operator-`, etc.) —
    // record demanded stub on external records so `-v` -> `v.neg()` compiles cleanly,
    // while using comptime-dispatched blocks for dependent unary operators (`-`, `~`, `!`, `+`)!
    if (std.mem.startsWith(u8, op_name, "operator") and inner.len == 2) {
        if (std.mem.eql(u8, op_name, "operator*")) {
            // Dereferencing a lifted `std::map` iterator as a value (`auto p = *it;`)
            // returns a fresh live `ZestPair(K, V)` via `.pair()` (never stale `cur_pair`).
            const it_qt = ClangAst.getQualType(inner[1]);
            const it_dqt = ClangAst.getDesugaredQualType(inner[1]);
            if (Types.extractStlMapIterKeyValueTypes(it_qt) != null or Types.extractStlMapIterKeyValueTypes(it_dqt) != null) {
                try Exprs.emitExpr(self, inner[1]);
                try self.write(".pair()");
                return;
            }
        }
        const u_unw = AstUtils.unwrapCastsAndParens(inner[1]);
        const u_qt_c = Types.stripTypeQualifiers(ClangAst.getQualType(inner[1]));
        const u_dqt_c = Types.stripTypeQualifiers(ClangAst.getDesugaredQualType(inner[1]));
        if (Types.isDependentOrAutoType(u_qt_c) or self.known_template_param_names.contains(u_qt_c) or
            std.mem.startsWith(u8, u_qt_c, "type-parameter-") or std.mem.startsWith(u8, u_dqt_c, "type-parameter-"))
        {
            if (std.mem.eql(u8, op_name, "operator-") or std.mem.eql(u8, op_name, "operator~") or
                std.mem.eql(u8, op_name, "operator!") or std.mem.eql(u8, op_name, "operator+"))
            {
                try Exprs.emitDependentUnaryOp(self, op_name["operator".len..], inner[1]);
                return;
            }
        }
        if (try Types.mapCppOperatorNameEx(self.arena, op_name, true, 0)) |mapped_u_raw| {
            var mapped_u = mapped_u_raw;
            const op_u_ret_lval = ExternalDecls.isLvalueRefReturnCall(self, node, op_name);
            const u_rk = (try ExternalDecls.resolveExternalRecordKey(self, ClangAst.getQualType(u_unw), ClangAst.getDesugaredQualType(u_unw))) orelse
                try ExternalDecls.resolveExternalRecordKey(self, ClangAst.getQualType(inner[1]), ClangAst.getDesugaredQualType(inner[1]));
            if (u_rk) |rec_key| {
                mapped_u = try ExternalDecls.recordDemandedExtMember(self, rec_key, .{
                    .name = mapped_u,
                    .kind = .method,
                    .qual_type = ClangAst.getQualType(node),
                    .desugared_qual_type = ClangAst.getDesugaredQualType(node),
                    .param_count = 0,
                    .returns_ref = op_u_ret_lval,
                });
            }
            try Exprs.emitExpr(self, inner[1]);
            try self.print(".{s}()", .{try Types.escapeZigIdent(self.arena, mapped_u)});
            if (op_u_ret_lval) try self.write(".*");
            return;
        }
    }

    try emitCallExpr(self, node);
}

pub fn emitCallExpr(self: *CppTranslator, node: std.json.Value) anyerror!void {
    const inner = ClangAst.getInner(node);
    if (inner.len == 0) return;

    const callee_id = AstUtils.findCalleeRefId(inner[0]);
    const args = inner[1..];
    const is_user_decl = callee_id != null and self.user_decl_ids.contains(callee_id.?);

    // 1. Lift C/C++ standard math, memory, PDFium vocabulary, and GTest calls!
    if (!is_user_decl) {
        if (AstUtils.findCalleeName(inner[0])) |cname| {
            if (try tryEmitLiftedStdCall(self, node, inner[0], cname, args)) return;
        }
    }

    var ref_flags = if (callee_id) |cid| self.param_is_ref.get(cid) else null;
    var ptr_flags = if (callee_id) |cid| self.fn_param_is_ptr.get(cid) else null;
    const vt_flags = if (callee_id) |cid| self.fn_param_is_vtable.get(cid) else null;
    const variadic_fixed = if (callee_id) |cid| self.variadic_fn_fixed_params.get(cid) else null;

    // Unwrap FunctionToPointerDecay on direct callee so `foo(x)` doesn't become `(&foo)(x)`.
    const callee_expr = AstUtils.unwrapFunctionDecay(inner[0]);

    // Uninstantiated dependent-scope call (`std::numeric_limits<_Tp>::epsilon()`)
    // whose Clang JSON node carries no `"name"` field: emit `undefined` rather
    // than invalid `@"undefined"()` so `ast-check` stays clean.
    if (std.mem.eql(u8, ClangAst.getKind(callee_expr), "DependentScopeDeclRefExpr") and
        ClangAst.getStr(callee_expr, "name") == null)
    {
        try self.write("undefined");
        return;
    }

    // Static member function called through an object (`unicharset.CleanupString(s)`):
    // Clang represents this as `CallExpr -> ImplicitCastExpr(FunctionToPointerDecay) -> MemberExpr`
    // rather than `CXXMemberCallExpr`. Route through `emitMemberCallExpr` so external
    // static methods synthesize `.method` (NEVER a bogus `.field: fn_type`!).
    if (std.mem.eql(u8, ClangAst.getKind(callee_expr), "MemberExpr")) {
        const m_name = ClangAst.getStr(callee_expr, "name") orelse "";
        const m_in = ClangAst.getInner(callee_expr);
        const mdecl_id = ClangAst.getReferencedMemberDeclId(callee_expr) orelse "";
        if (m_in.len > 0 and m_name.len > 0 and (mdecl_id.len == 0 or !self.user_decl_ids.contains(mdecl_id))) {
            const umr = AstUtils.unwrapCastsAndParens(m_in[0]);
            const rk_opt = (try ExternalDecls.resolveExternalRecordKey(self, ClangAst.getQualType(umr), ClangAst.getDesugaredQualType(umr))) orelse
                try ExternalDecls.resolveExternalRecordKey(self, ClangAst.getQualType(m_in[0]), ClangAst.getDesugaredQualType(m_in[0]));
            if (rk_opt) |rk| {
                const ret_is_lval = ExternalDecls.isLvalueRefReturnCall(self, node, m_name);
                const zmethod = try ExternalDecls.recordDemandedExtMember(self, rk, .{
                    .name = m_name,
                    .kind = .method,
                    .qual_type = ClangAst.getQualType(node),
                    .desugared_qual_type = ClangAst.getDesugaredQualType(node),
                    .param_count = args.len,
                    .returns_ref = ret_is_lval,
                });
                const is_arr = ClangAst.getBool(callee_expr, "isArrow");
                try Exprs.emitExpr(self, m_in[0]);
                if (is_arr and AstUtils.exprProducesOptionalPtr(self, m_in[0])) try self.write(".?");
                try self.print(".{s}(", .{try Types.escapeZigIdent(self.arena, zmethod)});
                try emitCallArgList(self, args, null, null, null, null, false, null);
                try self.write(")");
                if (ret_is_lval) {
                    _ = try ExternalDecls.resolveExternalRecordKey(self, ClangAst.getQualType(node), ClangAst.getDesugaredQualType(node));
                    try self.write(".*");
                }
                return;
            }
        }
    }

    // For true indirect calls through a function pointer (`(*fn)(v, "ok")`,
    // `cinfo->err->format_message(cinfo, buffer)`), recover parameter reference
    // and pointer flags from the callee's function-pointer signature. Do NOT
    // apply to direct external `anytype` C++ stubs (`ReverseN(_a0: anytype)`),
    // where bare `@ptrCast(...)` has no known result type!
    const callee_ref_kind_early = AstUtils.findCalleeRefKind(callee_expr);
    const is_direct_fn_early = callee_ref_kind_early != null and
        (std.mem.eql(u8, callee_ref_kind_early.?, "FunctionDecl") or std.mem.eql(u8, callee_ref_kind_early.?, "CXXMethodDecl"));
    if (!is_direct_fn_early and args.len > 0 and (ref_flags == null or ptr_flags == null)) {
        const c_dqt = ClangAst.getDesugaredQualType(inner[0]);
        const c_qt = ClangAst.getQualType(inner[0]);
        const sig = if (Types.findTopLevelFnPtrMarker(c_dqt) != null) c_dqt else c_qt;
        if (Types.findTopLevelFnPtrMarker(sig) != null and Types.fnPtrParamSlice(sig) != null) {
            if (ref_flags == null) {
                const rbuf = try self.arena.alloc(bool, args.len);
                for (0..args.len) |i| rbuf[i] = Types.fnPtrParamIsRef(sig, i);
                ref_flags = rbuf;
            }
            if (ptr_flags == null) {
                const pbuf = try self.arena.alloc(bool, args.len);
                for (0..args.len) |i| pbuf[i] = Types.fnPtrParamIsPtr(sig, i);
                ptr_flags = pbuf;
            }
        }
    }

    // Pointer-to-member-function call `(obj->*pmf)(args...)` or `(obj.*pmf)(args...)`:
    // Clang represents the callee as `ParenExpr` wrapping `BinaryOperator("->*" | ".*")`.
    // Lower cleanly to `pmf(obj_ptr, args...)` so invalid Zig `->*` syntax is never emitted.
    const callee_u = AstUtils.unwrapCastsAndParens(callee_expr);
    if (std.mem.eql(u8, ClangAst.getKind(callee_u), "BinaryOperator")) {
        const bop = ClangAst.getStr(callee_u, "opcode") orelse "";
        if (std.mem.eql(u8, bop, "->*") or std.mem.eql(u8, bop, ".*")) {
            const bin_in = ClangAst.getInner(callee_u);
            if (bin_in.len == 2) {
                const pmf_needs_unwrap = AstUtils.exprProducesOptionalPtr(self, bin_in[1]) or
                    Types.findTopLevelMemberFnPtrMarker(ClangAst.getQualType(bin_in[1])) != null or
                    Types.findTopLevelMemberFnPtrMarker(ClangAst.getDesugaredQualType(bin_in[1])) != null;
                if (pmf_needs_unwrap and !AstUtils.isTrivialExpr(bin_in[1])) try self.write("(");
                try Exprs.emitExpr(self, bin_in[1]);
                if (pmf_needs_unwrap and !AstUtils.isTrivialExpr(bin_in[1])) try self.write(")");
                if (pmf_needs_unwrap) try self.write(".?");
                try self.write("(");
                if (std.mem.eql(u8, bop, ".*")) {
                    try Exprs.emitRefPtr(self, bin_in[0]);
                } else {
                    const obj_needs_unwrap = AstUtils.exprProducesOptionalPtr(self, bin_in[0]);
                    if (obj_needs_unwrap and !AstUtils.isTrivialExpr(bin_in[0])) try self.write("(");
                    try Exprs.emitExpr(self, bin_in[0]);
                    if (obj_needs_unwrap and !AstUtils.isTrivialExpr(bin_in[0])) try self.write(")");
                    if (obj_needs_unwrap) try self.write(".?");
                }
                if (args.len > 0) {
                    // Recover parameter ref/ptr flags from the member-function-pointer
                    // signature (`R (Host::*)(const T&, ...)`) so C++ reference args
                    // pass `&arg` instead of by-value `arg.*`!
                    var pmf_ref_flags = ref_flags;
                    var pmf_ptr_flags = ptr_flags;
                    if (pmf_ref_flags == null or pmf_ptr_flags == null) {
                        const pmf_dqt = ClangAst.getDesugaredQualType(bin_in[1]);
                        const pmf_qt = ClangAst.getQualType(bin_in[1]);
                        const pmf_sig = if (Types.findTopLevelMemberFnPtrMarker(pmf_dqt) != null) pmf_dqt else pmf_qt;
                        if (Types.findTopLevelMemberFnPtrMarker(pmf_sig)) |marker| {
                            const param_part = pmf_sig[marker.close_paren + 1 ..];
                            if (std.mem.findScalar(u8, param_part, '(') != null) {
                                if (pmf_ref_flags == null) {
                                    const rbuf = try self.arena.alloc(bool, args.len);
                                    for (0..args.len) |i| rbuf[i] = Types.ctorParamIsRef(param_part, i);
                                    pmf_ref_flags = rbuf;
                                }
                                if (pmf_ptr_flags == null) {
                                    const pbuf = try self.arena.alloc(bool, args.len);
                                    for (0..args.len) |i| pbuf[i] = Types.ctorParamIsPtr(param_part, i);
                                    pmf_ptr_flags = pbuf;
                                }
                            }
                        }
                    }
                    try self.write(", ");
                    try emitCallArgList(self, args, pmf_ref_flags, pmf_ptr_flags, vt_flags, variadic_fixed, false, callee_id);
                }
                try self.write(")");
                return;
            }
        }
    }

    // External C++ function template called with an explicit type template argument
    // inside a template body (e.g. `saturate_cast<_Tp>(x)`, `clampCast<T>(x)`):
    // Clang represents the callee as `UnresolvedLookupExpr` with a `TemplateArgument`
    // child and `lookups[0].kind == "FunctionTemplateDecl"`. Lower to a generic Zig
    // comptime function `fn(comptime _T0: type, _a0: anytype, ...) _T0`!
    if (!is_user_decl and std.mem.eql(u8, ClangAst.getKind(callee_expr), "UnresolvedLookupExpr")) {
        const u_in = ClangAst.getInner(callee_expr);
        const lookups = ClangAst.getLookups(callee_expr);
        const is_fn_tpl_lookup = lookups.len > 0 and
            std.mem.eql(u8, ClangAst.getKind(lookups[0]), "FunctionTemplateDecl") and
            !self.user_decl_ids.contains(ClangAst.getId(lookups[0]));
        if (is_fn_tpl_lookup and u_in.len == 1 and std.mem.eql(u8, ClangAst.getKind(u_in[0]), "TemplateArgument")) {
            const targ_qt = ClangAst.getQualType(u_in[0]);
            const raw_uname = ClangAst.getStr(callee_expr, "name") orelse "";
            if (targ_qt.len > 0 and raw_uname.len > 0) {
                const zig_targ = try Types.translateType(self, targ_qt, false);
                const gen_name = try ExternalDecls.demandExternalGenericFn(self, raw_uname, args.len);
                try self.print("{s}({s}", .{ try Types.escapeZigIdent(self.arena, gen_name), zig_targ });
                for (args) |arg| {
                    try self.write(", ");
                    try Exprs.emitExpr(self, arg);
                }
                try self.write(")");
                return;
            }
        }
    }

    // Dependent member call inside a class template (`r.contains(*this)`):
    // recover `ref_flags` from the primary class template's indexed method signatures!
    var dep_ref_flags = ref_flags;
    if (dep_ref_flags == null and std.mem.eql(u8, ClangAst.getKind(callee_expr), "CXXDependentScopeMemberExpr")) {
        const dep_mname = ClangAst.getStr(callee_expr, "member") orelse ClangAst.getStr(callee_expr, "name") orelse "";
        const dep_in = ClangAst.getInner(callee_expr);
        if (dep_in.len > 0 and dep_mname.len > 0) {
            dep_ref_flags = try lookupMethodRefFlagsByRecv(
                self,
                ClangAst.getQualType(dep_in[0]),
                ClangAst.getDesugaredQualType(dep_in[0]),
                dep_mname,
                args.len,
            );
        }
    }

    const is_extern_call = !is_user_decl or (callee_id != null and !self.decl_zig_names.contains(callee_id.?));
    const callee_returns_err = callee_id != null and self.fn_returns_error.contains(callee_id.?);
    if (callee_returns_err and self.current_fn_can_try) try self.write("try ");
    // Thread concrete `CallExpr` return type & argument count into `emitDeclRef` ->
    // `demandExternalCppFunc` and `CXXDependentScopeMemberExpr` -> `recordDemandedExtMember`
    // so external function templates and inherited external base template methods get exact Zig stubs!
    const prev_call_ctx = self.active_call_ctx;
    const is_dep_member_callee = std.mem.eql(u8, ClangAst.getKind(callee_expr), "CXXDependentScopeMemberExpr");
    if ((!is_user_decl and std.mem.eql(u8, ClangAst.getKind(callee_expr), "DeclRefExpr")) or is_dep_member_callee) {
        self.active_call_ctx = .{
            .ret_qt = ClangAst.getQualType(node),
            .ret_dqt = ClangAst.getDesugaredQualType(node),
            .arg_count = args.len,
            .returns_ref = AstUtils.isCallReturningRef(node),
        };
    }
    defer self.active_call_ctx = prev_call_ctx;
    try Exprs.emitExpr(self, callee_expr);
    self.active_call_ctx = prev_call_ctx;
    // Indirect calls through optional Zig function pointers (`?*const fn (...) ...`)
    // require explicit `.?` unwrap before `(`.
    const callee_ref_kind = AstUtils.findCalleeRefKind(callee_expr);
    const is_direct_fn = callee_ref_kind != null and
        (std.mem.eql(u8, callee_ref_kind.?, "FunctionDecl") or std.mem.eql(u8, callee_ref_kind.?, "CXXMethodDecl"));
    const callee_fn_u = AstUtils.unwrapCastsAndParens(callee_expr);
    const callee_is_fn_ptr = Types.findTopLevelFnPtrMarker(ClangAst.getQualType(callee_expr)) != null or
        Types.findTopLevelFnPtrMarker(ClangAst.getDesugaredQualType(callee_expr)) != null or
        Types.findTopLevelFnPtrMarker(ClangAst.getQualType(callee_fn_u)) != null or
        Types.findTopLevelFnPtrMarker(ClangAst.getDesugaredQualType(callee_fn_u)) != null;
    if (!is_direct_fn and callee_is_fn_ptr and AstUtils.exprProducesOptionalPtr(self, callee_expr)) {
        try self.write(".?");
    }
    const c_variadic_fixed: ?usize = if (variadic_fixed == null) blk_cv: {
        const c_qt = ClangAst.getQualType(inner[0]);
        if (Types.countCVariadicFixedParams(c_qt)) |fc| break :blk_cv fc;
        const c_dqt = ClangAst.getDesugaredQualType(inner[0]);
        if (Types.countCVariadicFixedParams(c_dqt)) |fc| break :blk_cv fc;
        if (callee_id) |cid| {
            if (self.ext_sym_by_id.get(cid)) |es| {
                if (Types.countCVariadicFixedParams(es.qual_type)) |fc| break :blk_cv fc;
            }
        }
        break :blk_cv null;
    } else null;
    try self.write("(");
    try emitCallArgListEx(self, args, dep_ref_flags, ptr_flags, vt_flags, variadic_fixed, c_variadic_fixed, is_extern_call, callee_id);
    try self.write(")");
    if (callee_returns_err and !self.current_fn_can_try) try self.write(" catch unreachable");
    if (ExternalDecls.isLvalueRefReturnCall(self, node, AstUtils.findCalleeName(callee_expr) orelse "")) {
        // Upgrade any external opaque return type (`*std_ostream`) to a sized
        // `extern struct {}` so Zig allows dereferencing `.*`!
        _ = try ExternalDecls.resolveExternalRecordKey(self, ClangAst.getQualType(node), ClangAst.getDesugaredQualType(node));
        try self.write(".*");
    }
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
    try emitCallArgListEx(self, args, ref_flags, ptr_flags, vt_flags, variadic_fixed, null, is_extern_c_call, callee_id);
}

/// Emits a comma-separated call argument list, including fixed-size literal
/// casts (`@as(c_int, ...)`, `@as(f64, ...)`) for trailing C-ABI variadic
/// arguments (`idx >= c_variadic_fixed`) required by Zig's `...` calling convention.
fn emitCallArgListEx(
    self: *CppTranslator,
    args: []const std.json.Value,
    ref_flags: ?[]const bool,
    ptr_flags: ?[]const bool,
    vt_flags: ?[]const bool,
    variadic_fixed: ?usize,
    c_variadic_fixed: ?usize,
    is_extern_c_call: bool,
    callee_id: ?[]const u8,
) anyerror!void {
    const fixed_limit = variadic_fixed orelse args.len;
    const fixed_count = @min(fixed_limit, args.len);

    const param_ids = if (callee_id) |cid| self.fn_param_ids.get(cid) else null;
    const param_cstr_flags = if (callee_id) |cid| self.fn_param_is_cstr.get(cid) else null;

    for (args[0..fixed_count], 0..) |raw_arg, idx| {
        if (idx > 0) try self.write(", ");
        const arg = resolveDefaultArgExpr(self, raw_arg, callee_id, idx) orelse raw_arg;
        const is_vt = vt_flags != null and idx < vt_flags.?.len and vt_flags.?[idx];
        const is_ref = !is_vt and ref_flags != null and idx < ref_flags.?.len and ref_flags.?[idx];
        const is_ptr = !is_vt and ((ptr_flags != null and idx < ptr_flags.?.len and ptr_flags.?[idx]) or is_extern_c_call);
        const param_is_cstr = param_cstr_flags != null and idx < param_cstr_flags.?.len and param_cstr_flags.?[idx];
        const is_c_vararg_tail = c_variadic_fixed != null and idx >= c_variadic_fixed.?;
        const pid_opt: ?[]const u8 = if (param_ids != null and idx < param_ids.?.len) param_ids.?[idx] else null;
        const param_is_indexed_ptr = pid_opt != null and self.indexed_ptr_ids.contains(pid_opt.?);
        const param_is_nullable_ptr = pid_opt != null and self.nullable_ptr_ids.contains(pid_opt.?);

        if (is_ref) {
            // Passing an indexed many-pointer (`[*]T` / `?[*]T`) to a C++ `T*&`
            // reference-to-pointer parameter (`*?*T`, e.g. `clone(dst, src, n)`)
            // requires `@ptrCast(&dst)` in Zig.
            const arg_qt = ClangAst.getQualType(arg);
            const arg_dqt = ClangAst.getDesugaredQualType(arg);
            if (AstUtils.isExprIndexedPtr(self, arg) and (Types.isPointerType(arg_qt) or Types.isPointerType(arg_dqt))) {
                try self.write("@ptrCast(");
                try Exprs.emitArgForRef(self, arg);
                try self.write(")");
            } else {
                try Exprs.emitArgForRef(self, arg);
            }
        } else if (is_ptr and AstUtils.isNewArrayExpr(self, arg)) {
            try Exprs.emitExpr(self, arg);
            try self.write(".ptr");
        } else if (!is_extern_c_call and is_ptr and !param_is_indexed_ptr and AstUtils.isAddressOfExpr(arg) and
            (param_is_cstr or
                Types.isConstCharPtrType(ClangAst.getDesugaredQualType(arg)) or Types.isConstWCharPtrType(ClangAst.getDesugaredQualType(arg)) or
                Types.isConstCharPtrType(ClangAst.getQualType(arg)) or Types.isConstWCharPtrType(ClangAst.getQualType(arg))))
        {
            // Passing `&data[0]` (`*u8` / `*const u8`) directly to a `const char*`
            // (`?[*:0]const u8`) parameter (e.g. `Serialize<char>(&data[0], n)`)
            // when Clang elided a `NoOp` cast requires `@ptrCast(&data[0])`.
            try self.write("@ptrCast(");
            try Exprs.emitExpr(self, arg);
            try self.write(")");
        } else if (is_ptr and !param_is_indexed_ptr and AstUtils.isAddressOfExpr(arg) and blk_pp: {
            const au = AstUtils.unwrapCastsAndParens(arg);
            const a_in = ClangAst.getInner(au);
            break :blk_pp a_in.len == 1 and AstUtils.isExprIndexedPtr(self, a_in[0]);
        }) {
            // Passing `&indexed_ptr` (`*[*]T` / `*?[*]T`) to a `T**` out-parameter
            // (`?*?*T`, e.g. `group_classes(..., &label)`) requires `@ptrCast(&label)`.
            try self.write("@ptrCast(");
            try Exprs.emitExpr(self, arg);
            try self.write(")");
        } else if (!is_extern_c_call and param_is_indexed_ptr and !param_is_nullable_ptr and
            AstUtils.isExprIndexedPtr(self, arg) and AstUtils.exprProducesOptionalPtr(self, arg))
        {
            // Passing a nullable indexed many-pointer (`?[*]T`, e.g. `model_.?.w`)
            // to a non-nullable indexed parameter (`[*]T`) requires `.?` unwrap.
            try Exprs.emitExpr(self, arg);
            try self.write(".?");
        } else if (!is_extern_c_call and param_is_indexed_ptr and
            !AstUtils.isExprIndexedPtr(self, arg) and !AstUtils.isNewArrayExpr(self, arg) and
            !AstUtils.isNullLiteralExpr(arg) and !AstUtils.isFixedArrayDecayExpr(arg) and
            !AstUtils.isStringLiteralExpr(arg) and
            (Types.isPointerType(ClangAst.getQualType(arg)) or Types.isPointerType(ClangAst.getDesugaredQualType(arg))) and
            !Types.isConstCharPtrType(ClangAst.getDesugaredQualType(arg)) and
            !Types.isConstWCharPtrType(ClangAst.getDesugaredQualType(arg)))
        {
            // Passing a single-item pointer (`?*T` / `*T`) to a user function parameter
            // promoted to an indexed many-pointer (`[*]T` / `?[*]T`) requires `@ptrCast`.
            try self.write("@ptrCast(");
            try Exprs.emitExpr(self, arg);
            if (!param_is_nullable_ptr and AstUtils.exprProducesOptionalPtr(self, arg)) {
                try self.write(".?");
            }
            try self.write(")");
        } else if (is_ptr and !param_is_indexed_ptr and
            (AstUtils.isExprIndexedPtr(self, arg) or AstUtils.isPtrArithExpr(arg) or AstUtils.isFixedArrayDecayExpr(arg)) and
            !AstUtils.isNullLiteralExpr(arg) and
            !Types.isVaListType(ClangAst.getQualType(arg)) and
            !Types.isVaListType(ClangAst.getQualType(AstUtils.unwrapArrayToPointerDecay(arg))) and
            !Types.isConstCharPtrType(ClangAst.getDesugaredQualType(arg)) and
            !Types.isConstWCharPtrType(ClangAst.getDesugaredQualType(arg)) and
            (!is_extern_c_call or (ptr_flags != null and idx < ptr_flags.?.len and ptr_flags.?[idx])))
        {
            // Passing an indexed many-pointer (`[*]T` / `?[*]T`) or fixed-array
            // decay (`&arr` of type `*[N]T`) to a single-item `?*T` parameter
            // (including indirect C fn-ptr callbacks like `format_message(cinfo, &buf)`)
            // requires `@ptrCast`.
            try self.write("@ptrCast(");
            try Exprs.emitExpr(self, arg);
            try self.write(")");
        } else if (is_c_vararg_tail and (AstUtils.isComptimeIntExpr(arg) or AstUtils.isComptimeFloatExpr(arg))) {
            const a_dqt = ClangAst.getDesugaredQualType(arg);
            const a_zig = try Types.translateType(self, a_dqt, false);
            const cast_ty: []const u8 = if (AstUtils.isComptimeFloatExpr(arg))
                "f64"
            else if (Types.zigIntInfo(a_zig) != null)
                a_zig
            else
                "c_int";
            try self.print("@as({s}, ", .{cast_ty});
            try Exprs.emitExpr(self, arg);
            try self.write(")");
        } else if (is_c_vararg_tail and
            (Types.isConstCharPtrType(ClangAst.getDesugaredQualType(arg)) or Types.isConstWCharPtrType(ClangAst.getDesugaredQualType(arg))) and
            !AstUtils.isStringLiteralExpr(arg) and
            std.mem.eql(u8, ClangAst.getKind(AstUtils.unwrapCastsAndParens(arg)), "ConditionalOperator"))
        {
            // Ternary string-literal expression (`if (c) "R," else ""`) resolves to
            // `[:0]const u8` in Zig, which cannot be passed to C `...` varargs;
            // coerce cleanly to `?[*:0]const u8` / `?[*:0]const i32`.
            const cstr_ty: []const u8 = if (Types.isConstWCharPtrType(ClangAst.getDesugaredQualType(arg))) "?[*:0]const i32" else "?[*:0]const u8";
            try self.print("@as({s}, ", .{cstr_ty});
            try Exprs.emitExpr(self, arg);
            try self.write(")");
        } else {
            try Exprs.emitExpr(self, arg);
        }
    }

    // Bundle trailing variadic arguments into a Zig tuple `.{ ... }` for user variadic fns!
    if (variadic_fixed != null) {
        if (fixed_count > 0) try self.write(", ");
        if (args.len > fixed_count) {
            try self.write(".{ ");
            for (args[fixed_count..], 0..) |varg, vidx| {
                if (vidx > 0) try self.write(", ");
                try Exprs.emitExpr(self, varg);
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
    // Lift `std::sort(first, last[, comp])` and `std::stable_sort(...)` on lifted
    // `std::vector` containers onto `zest_vec.sort` / `sortDesc` / `sortWith` (full
    // range fast path when `[v.begin(), v.end())`) or `sortSlice` / `sortSliceDesc` /
    // `sortSliceWith` (subranges such as `std::sort(v.begin(), v.begin() + 3)`).
    if ((std.mem.eql(u8, raw_name, "sort") or std.mem.eql(u8, raw_name, "stable_sort")) and (args.len == 2 or args.len == 3)) {
        if (Exprs.extractVectorReceiverFromIterExpr(self, args[0])) |vec_recv| {
            self.uses_vec_iter_helpers = true;
            const is_full_range = (Exprs.extractVectorReceiverFromIterCall(self, args[0], "begin") != null or
                Exprs.extractVectorReceiverFromIterCall(self, args[0], "cbegin") != null) and
                (Exprs.extractVectorReceiverFromIterCall(self, args[1], "end") != null or
                    Exprs.extractVectorReceiverFromIterCall(self, args[1], "cend") != null);
            const cmp_qt = if (args.len == 3) ClangAst.getQualType(args[2]) else "";
            const cmp_dqt = if (args.len == 3) ClangAst.getDesugaredQualType(args[2]) else "";
            const is_desc = args.len == 3 and (std.mem.find(u8, cmp_qt, "greater<") != null or std.mem.find(u8, cmp_dqt, "greater<") != null);
            const is_asc = args.len == 2 or (std.mem.find(u8, cmp_qt, "less<") != null or std.mem.find(u8, cmp_dqt, "less<") != null);
            if (is_full_range) {
                if (is_asc) {
                    try self.write("zest_vec.sort(");
                    try Exprs.emitMapPtrExpr(self, vec_recv.expr, vec_recv.is_arrow);
                    try self.write(")");
                    return true;
                }
                if (is_desc) {
                    try self.write("zest_vec.sortDesc(");
                    try Exprs.emitMapPtrExpr(self, vec_recv.expr, vec_recv.is_arrow);
                    try self.write(")");
                    return true;
                }
                try self.write("zest_vec.sortWith(");
                try Exprs.emitMapPtrExpr(self, vec_recv.expr, vec_recv.is_arrow);
                try self.write(", ");
            } else {
                if (is_asc) {
                    try self.write("zest_vec.sortSlice(");
                } else if (is_desc) {
                    try self.write("zest_vec.sortSliceDesc(");
                } else {
                    try self.write("zest_vec.sortSliceWith(");
                }
                try Exprs.emitMapPtrExpr(self, vec_recv.expr, vec_recv.is_arrow);
                try self.write(", ");
                try Exprs.emitVectorIterOffset(self, args[0], vec_recv.expr, vec_recv.is_arrow);
                try self.write(", ");
                try Exprs.emitVectorIterOffset(self, args[1], vec_recv.expr, vec_recv.is_arrow);
                if (is_asc or is_desc) {
                    try self.write(")");
                    return true;
                }
                try self.write(", ");
            }
            // Preserve concrete functor type on empty 0-arg comparator temporaries
            // (`std::sort(v.begin(), v.end(), DescCmp())`) so `zest_vec.sortWith`
            // sees `DescCmp` rather than untyped `undefined`.
            const cmp_u = AstUtils.unwrapCastsAndParens(args[2]);
            const cmp_k = ClangAst.getKind(cmp_u);
            if ((std.mem.eql(u8, cmp_k, "CXXTemporaryObjectExpr") or std.mem.eql(u8, cmp_k, "CXXConstructExpr")) and
                ClangAst.getInner(cmp_u).len == 0 and cmp_qt.len > 0)
            {
                const cmp_zig = try Types.translateType(self, if (cmp_dqt.len > 0) cmp_dqt else cmp_qt, false);
                try self.print("@as({s}, undefined)", .{cmp_zig});
            } else {
                try Exprs.emitExpr(self, args[2]);
            }
            try self.write(")");
            return true;
        }
    }

    // Lift `std::make_unique<T>(args...)` and `std::make_unique<T[]>(n)` directly
    // to `std.heap.c_allocator.create(T)` / `.alloc(T, n)` with:
    // - value-initialized elements for `make_unique<T[]>(n)` (C++14 spec!)
    // - uniquely numbered `_p_N` locals so nested `make_unique` calls never shadow
    // - direct value init for primitives/pointers/enums and named struct literal
    //   initialization for ctor-less user aggregates (`make_unique<PlainPair>(3, 4)`).
    if (std.mem.eql(u8, raw_name, "make_unique")) {
        const ret_qt = ClangAst.getQualType(call_node);
        const ret_dqt = ClangAst.getDesugaredQualType(call_node);
        if (Types.extractSmartPtrInner(ret_qt) orelse Types.extractSmartPtrInner(ret_dqt)) |ptr_inner| {
            self.uses_std = true;
            var pit = Types.splitTopLevelCommas(ptr_inner);
            const first_arg = std.mem.trim(u8, pit.next() orelse ptr_inner, " \t");
            if (std.mem.endsWith(u8, first_arg, "[]")) {
                const elem_raw = std.mem.trim(u8, first_arg[0 .. first_arg.len - 2], " \t");
                const elem_ty = try Types.translateTypeEx(self, elem_raw, false, false);
                const seq = self.next_blk_id;
                const lbl = try self.allocBlkLabel();
                self.uses_default_init = true;
                try self.print("({s}: {{ const _s_{d} = {s}.heap.c_allocator.alloc({s}, ", .{ lbl, seq, self.std_alias, elem_ty });
                if (args.len >= 1) try Exprs.emitIndexExpr(self, args[0]) else try self.write("0");
                try self.print(") catch @panic(\"OOM\"); for (_s_{d}) |*_e_{d}| _e_{d}.* = zestDefaultInit({s}); break :{s} _s_{d}.ptr; }})", .{
                    seq,
                    seq,
                    seq,
                    elem_ty,
                    lbl,
                    seq,
                });
                return true;
            }
            const target_ty = try Types.translateTypeInternal(self, first_arg, false, false, false, false);
            const seq = self.next_blk_id;
            const lbl = try self.allocBlkLabel();
            try self.print("({s}: {{ const _p_{d} = {s}.heap.c_allocator.create({s}) catch @panic(\"OOM\"); _p_{d}.* = ", .{
                lbl,
                seq,
                self.std_alias,
                target_ty,
                seq,
            });
            const clean_t = Types.stripTypeQualifiers(first_arg);
            const ctor_key = blk: {
                const k1 = try self.arena.print("{s}|{d}", .{ clean_t, args.len });
                if (self.record_ctor_by_arity.contains(k1)) break :blk k1;
                const k2 = try self.arena.print("{s}|{d}", .{ Types.bareNameAfterColons(clean_t), args.len });
                if (self.record_ctor_by_arity.contains(k2)) break :blk k2;
                const k3 = try self.arena.print("{s}|{d}", .{ target_ty, args.len });
                if (self.record_ctor_by_arity.contains(k3)) break :blk k3;
                break :blk @as(?[]const u8, null);
            };
            const is_direct_scalar = Types.mapPrimitiveType(clean_t) != null or
                Types.isPointerType(first_arg) or
                Types.zigIntInfo(target_ty) != null or
                std.mem.eql(u8, target_ty, "f32") or
                std.mem.eql(u8, target_ty, "f64") or
                std.mem.eql(u8, target_ty, "bool") or
                std.mem.startsWith(u8, target_ty, "*") or
                std.mem.startsWith(u8, target_ty, "?*") or
                std.mem.startsWith(u8, target_ty, "[*]") or
                std.mem.startsWith(u8, target_ty, "?[*]") or
                self.enum_underlying_types.contains(clean_t) or
                self.enum_underlying_types.contains(Types.bareNameAfterColons(clean_t));
            const user_agg_fields = if (!self.records_with_ctor.contains(clean_t) and
                !self.records_with_ctor.contains(Types.bareNameAfterColons(clean_t)))
                (self.record_field_names.get(clean_t) orelse self.record_field_names.get(Types.bareNameAfterColons(clean_t)))
            else
                null;

            if (ctor_key) |ck| {
                const ctor_fn = self.record_ctor_by_arity.get(ck) orelse "init";
                const ctor_id = self.record_ctor_id_by_arity.get(ck);
                const ref_f = if (ctor_id) |cid| self.param_is_ref.get(cid) else null;
                const ptr_f = if (ctor_id) |cid| self.fn_param_is_ptr.get(cid) else null;
                const vt_f = if (ctor_id) |cid| self.fn_param_is_vtable.get(cid) else null;
                try self.print("{s}.{s}(", .{ target_ty, ctor_fn });
                try emitCallArgList(self, args, ref_f, ptr_f, vt_f, null, false, ctor_id);
                try self.write(")");
            } else if (args.len == 0) {
                self.uses_default_init = true;
                try self.print("zestDefaultInit({s})", .{target_ty});
            } else if (args.len == 1 and is_direct_scalar) {
                try Exprs.emitExpr(self, args[0]);
            } else if (user_agg_fields) |fields| {
                if (args.len == 1 and std.mem.eql(u8, Types.stripTypeQualifiers(ClangAst.getQualType(args[0])), clean_t)) {
                    try Exprs.emitExpr(self, args[0]);
                } else if (args.len <= fields.len) {
                    try self.write(".{ ");
                    for (args, 0..) |a, idx| {
                        if (idx > 0) try self.write(", ");
                        try self.print(".{s} = ", .{try Types.escapeZigIdent(self.arena, fields[idx])});
                        try Exprs.emitExpr(self, a);
                    }
                    try self.write(" }");
                } else {
                    try self.print("{s}.init(", .{target_ty});
                    try emitCallArgList(self, args, null, null, null, null, false, null);
                    try self.write(")");
                }
            } else {
                var ext_ctor_name: []const u8 = "init";
                if (try ExternalDecls.resolveExternalRecordKey(self, first_arg, "")) |rec_key| {
                    ext_ctor_name = try ExternalDecls.recordDemandedExtMember(self, rec_key, .{
                        .name = "init",
                        .kind = .ctor,
                        .param_count = args.len,
                    });
                }
                try self.print("{s}.{s}(", .{ target_ty, ext_ctor_name });
                try emitCallArgList(self, args, null, null, null, null, false, null);
                try self.write(")");
            }
            try self.print("; break :{s} _p_{d}; }})", .{ lbl, seq });
            return true;
        }
    }

    // Lift `std::to_string(val)` -> `zest_str.toString(val)` so numeric-to-string
    // formatting works seamlessly with `zest_str.concat` and `std.ArrayListUnmanaged(u8)`.
    if (std.mem.eql(u8, raw_name, "to_string") and args.len == 1) {
        self.uses_std = true;
        self.uses_string_helpers = true;
        try self.write("zest_str.toString(");
        try Exprs.emitExpr(self, args[0]);
        try self.write(")");
        return true;
    }

    // Lift C/C++ variadic builtins (`va_start`, `va_copy`, `va_end`):
    // Zig forbids `@cVaStart()` outside `callconv(.c)` variadic functions, while
    // C++ variadic functions lower to `_zest_varargs: anytype`. Initializing
    // `ap = undefined` mutates `ap` cleanly (preventing `local variable is never
    // mutated`) while `@cVaCopy`/`@cVaArg`/`@cVaEnd` work in all Zig functions.
    if ((std.mem.eql(u8, raw_name, "__builtin_va_start") or std.mem.eql(u8, raw_name, "va_start")) and args.len >= 1) {
        try Exprs.emitExpr(self, AstUtils.unwrapArrayToPointerDecay(args[0]));
        try self.write(" = undefined");
        return true;
    }
    if ((std.mem.eql(u8, raw_name, "__builtin_va_copy") or std.mem.eql(u8, raw_name, "va_copy")) and args.len >= 2) {
        try Exprs.emitExpr(self, AstUtils.unwrapArrayToPointerDecay(args[0]));
        try self.write(" = @cVaCopy(&");
        try Exprs.emitExpr(self, AstUtils.unwrapArrayToPointerDecay(args[1]));
        try self.write(")");
        return true;
    }
    if ((std.mem.eql(u8, raw_name, "__builtin_va_end") or std.mem.eql(u8, raw_name, "va_end")) and args.len >= 1) {
        try self.write("@cVaEnd(&");
        try Exprs.emitExpr(self, AstUtils.unwrapArrayToPointerDecay(args[0]));
        try self.write(")");
        return true;
    }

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
            const callee_u = AstUtils.unwrapCastsAndParens(callee_node);
            if (std.mem.eql(u8, ClangAst.getKind(callee_u), "DeclRefExpr")) {
                if (ClangAst.getRefDecl(callee_u)) |rd| {
                    if (std.mem.eql(u8, ClangAst.getKind(rd), "CXXMethodDecl")) {
                        const ret_zig = try Types.translateType(self, ClangAst.getDesugaredQualType(call_node), false);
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
                        if (is_num_limits and Types.isNumericZigType(ret_zig)) {
                            self.uses_std = true;
                            if (Types.isFloatZigType(ret_zig)) {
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
            try Exprs.emitExpr(self, args[0]);
            try self.write(", ");
            try Exprs.emitExpr(self, args[1]);
            try self.write(")");
            return true;
        }
        if (std.mem.eql(u8, raw_name, "__zest_expect_streq") and args.len == 2) {
            self.uses_gmock = true;
            try self.write("try zest_gmock.expectStrEq(");
            try Exprs.emitExpr(self, args[0]);
            try self.write(", ");
            try Exprs.emitExpr(self, args[1]);
            try self.write(")");
            return true;
        }
        if (std.mem.eql(u8, raw_name, "__zest_expect_strne") and args.len == 2) {
            self.uses_gmock = true;
            try self.write("try zest_gmock.expectStrNe(");
            try Exprs.emitExpr(self, args[0]);
            try self.write(", ");
            try Exprs.emitExpr(self, args[1]);
            try self.write(")");
            return true;
        }
        if (std.mem.eql(u8, raw_name, "__zest_expect_eq") and args.len == 2) {
            if (AstUtils.isStlWStringExpr(self, args[0]) or AstUtils.isStlWStringExpr(self, args[1]) or
                Types.isStlWStringViewType(ClangAst.getQualType(args[0])) or Types.isStlWStringViewType(ClangAst.getDesugaredQualType(args[0])) or
                Types.isStlWStringViewType(ClangAst.getQualType(args[1])) or Types.isStlWStringViewType(ClangAst.getDesugaredQualType(args[1])))
            {
                self.uses_wstring_helpers = true;
                try self.print("try {s}.testing.expectEqualSlices(i32, zest_wstr.asSlice(", .{self.std_alias});
                try Exprs.emitExpr(self, args[0]);
                try self.write("), zest_wstr.asSlice(");
                try Exprs.emitExpr(self, args[1]);
                try self.write("))");
                return true;
            }
            if (AstUtils.isStlStringExpr(self, args[0]) and AstUtils.isStlStringExpr(self, args[1])) {
                try self.print("try {s}.testing.expectEqualStrings((", .{self.std_alias});
                try Exprs.emitExpr(self, args[0]);
                try self.write(").items, (");
                try Exprs.emitExpr(self, args[1]);
                try self.write(").items)");
                return true;
            }
            if (AstUtils.isStlVectorExpr(self, args[0]) and AstUtils.isStlVectorExpr(self, args[1])) {
                try self.print("try {s}.testing.expectEqualSlices(@TypeOf((", .{self.std_alias});
                try Exprs.emitExpr(self, args[0]);
                try self.write(").items[0]), (");
                try Exprs.emitExpr(self, args[0]);
                try self.write(").items, (");
                try Exprs.emitExpr(self, args[1]);
                try self.write(").items)");
                return true;
            }
            if (AstUtils.isStlStringExpr(self, args[0]) or AstUtils.isStlStringExpr(self, args[1])) {
                self.uses_gmock = true;
                try self.write("try zest_gmock.expectStrEq(");
                try Exprs.emitExpr(self, args[0]);
                try self.write(", ");
                try Exprs.emitExpr(self, args[1]);
                try self.write(")");
                return true;
            }
            try self.print("try {s}.testing.expectEqual(", .{self.std_alias});
            try Exprs.emitExpr(self, args[0]);
            try self.write(", ");
            try Exprs.emitExpr(self, args[1]);
            try self.write(")");
            return true;
        }
        if (std.mem.eql(u8, raw_name, "__zest_expect_ne") and args.len == 2) {
            if (AstUtils.isStlWStringExpr(self, args[0]) or AstUtils.isStlWStringExpr(self, args[1]) or
                Types.isStlWStringViewType(ClangAst.getQualType(args[0])) or Types.isStlWStringViewType(ClangAst.getDesugaredQualType(args[0])) or
                Types.isStlWStringViewType(ClangAst.getQualType(args[1])) or Types.isStlWStringViewType(ClangAst.getDesugaredQualType(args[1])))
            {
                self.uses_wstring_helpers = true;
                try self.print("try {s}.testing.expect(!{s}.mem.eql(i32, zest_wstr.asSlice(", .{ self.std_alias, self.std_alias });
                try Exprs.emitExpr(self, args[0]);
                try self.write("), zest_wstr.asSlice(");
                try Exprs.emitExpr(self, args[1]);
                try self.write(")))");
                return true;
            }
            if (AstUtils.isStlVectorExpr(self, args[0]) and AstUtils.isStlVectorExpr(self, args[1])) {
                try self.print("try {s}.testing.expect(!{s}.mem.eql(@TypeOf((", .{ self.std_alias, self.std_alias });
                try Exprs.emitExpr(self, args[0]);
                try self.write(").items[0]), (");
                try Exprs.emitExpr(self, args[0]);
                try self.write(").items, (");
                try Exprs.emitExpr(self, args[1]);
                try self.write(").items))");
                return true;
            }
            if (AstUtils.isStlStringExpr(self, args[0]) or AstUtils.isStlStringExpr(self, args[1])) {
                self.uses_gmock = true;
                try self.write("try zest_gmock.expectStrNe(");
                try Exprs.emitExpr(self, args[0]);
                try self.write(", ");
                try Exprs.emitExpr(self, args[1]);
                try self.write(")");
                return true;
            }
        }
        if (std.mem.eql(u8, raw_name, "__zest_expect_true") and args.len == 1) {
            try self.print("try {s}.testing.expect(", .{self.std_alias});
            try Stmts.emitBoolExpr(self, args[0]);
            try self.write(")");
            return true;
        }
        if (std.mem.eql(u8, raw_name, "__zest_expect_false") and args.len == 1) {
            try self.print("try {s}.testing.expect(!(", .{self.std_alias});
            try Stmts.emitBoolExpr(self, args[0]);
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
                try Exprs.emitExpr(self, args[0]);
                try self.print(") {s} (", .{entry[1]});
                try Exprs.emitExpr(self, args[1]);
                try self.write("))");
                return true;
            }
        }
        if (std.mem.eql(u8, raw_name, "__zest_expect_near") and args.len == 3) {
            const a0_ty = try Types.translateType(self, ClangAst.getDesugaredQualType(args[0]), false);
            try self.print("try {s}.testing.expectApproxEqAbs(", .{self.std_alias});
            if (Types.isFloatZigType(a0_ty) and AstUtils.isNumericLiteral(AstUtils.unwrapCastsAndParens(args[0])) and AstUtils.isNumericLiteral(AstUtils.unwrapCastsAndParens(args[1]))) {
                try self.print("@as({s}, ", .{a0_ty});
                try Exprs.emitExpr(self, args[0]);
                try self.write(")");
            } else {
                try Exprs.emitExpr(self, args[0]);
            }
            try self.write(", ");
            try Exprs.emitExpr(self, args[1]);
            try self.write(", ");
            try Exprs.emitExpr(self, args[2]);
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
                try Exprs.emitExpr(self, arg);
            }
            try self.write(" })");
            return true;
        }
        if (std.mem.eql(u8, raw_name, "ElementsAreArray")) {
            if (args.len == 1) {
                try self.write("zest_gmock.ElementsAreArray(");
                try Exprs.emitExpr(self, args[0]);
                try self.write(")");
                return true;
            } else if (args.len == 2) {
                try self.write("zest_gmock.ElementsAreArray((");
                try Exprs.emitSliceTarget(self, args[0]);
                try self.write(")[0..");
                try Exprs.emitIndexExpr(self, args[1]);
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
                try Exprs.emitExpr(self, args[0]);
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
        if (Types.isStlTupleType(c_qt) or Types.isStlTupleType(c_dqt)) {
            const eff_qt = if (Types.shouldPreferDesugaredType(c_qt, c_dqt)) c_dqt else c_qt;
            const tup_ty = try Types.translateType(self, eff_qt, false);
            try self.print("@as({s}, .{{ ", .{tup_ty});
            for (args, 0..) |arg, idx| {
                if (idx > 0) try self.write(", ");
                try Exprs.emitExpr(self, arg);
            }
            try self.write(" })");
            return true;
        }
    }
    if (std.mem.eql(u8, raw_name, "make_pair") and args.len == 2) {
        const c_qt = ClangAst.getQualType(call_node);
        const c_dqt = ClangAst.getDesugaredQualType(call_node);
        if (Types.isStlPairType(c_qt) or Types.isStlPairType(c_dqt)) {
            const eff_qt = if (Types.shouldPreferDesugaredType(c_qt, c_dqt)) c_dqt else c_qt;
            const pair_ty = try Types.translateType(self, eff_qt, false);
            try self.print("@as({s}, .{{ .first = ", .{pair_ty});
            try Exprs.emitExpr(self, args[0]);
            try self.write(", .second = ");
            try Exprs.emitExpr(self, args[1]);
            try self.write(" })");
            return true;
        }
    }
    if (std.mem.eql(u8, raw_name, "get") and args.len == 1) {
        const a0 = AstUtils.unwrapCastsAndParens(args[0]);
        const a0_qt = ClangAst.getQualType(a0);
        const a0_dqt = ClangAst.getDesugaredQualType(a0);
        const is_pair_arg = Types.isStlPairType(a0_qt) or Types.isStlPairType(a0_dqt);
        const is_tuple_or_arr = Types.isStlTupleType(a0_qt) or Types.isStlTupleType(a0_dqt) or Types.isStdArrayType(a0_qt) or Types.isStdArrayType(a0_dqt);
        if (is_pair_arg or is_tuple_or_arr) {
            var idx_opt = Types.extractTupleGetIndex(ClangAst.getQualType(call_node)) orelse blk: {
                const c_in = ClangAst.getInner(call_node);
                if (c_in.len > 0) break :blk Types.extractTupleGetIndex(ClangAst.getQualType(c_in[0]));
                break :blk null;
            };
            if (idx_opt == null) {
                // C++14 `std::get<T>(tuple_or_pair)` get-by-type: match the call's
                // desugared return type against the unique element index.
                const ret_qt = ClangAst.getDesugaredQualType(call_node);
                const ret_clean = Types.stripTypeQualifiers(ret_qt);
                const ret_zig = try Types.translateType(self, ret_clean, false);
                const tpl_src = if (a0_dqt.len > 0) a0_dqt else a0_qt;
                const inner_opt = if (is_pair_arg) Types.extractPairTemplateInner(tpl_src) else Types.extractTupleTemplateInner(tpl_src);
                if (inner_opt) |tpl_inner| {
                    var it = Types.splitTopLevelCommas(tpl_inner);
                    var i: usize = 0;
                    var found: ?usize = null;
                    var matches: usize = 0;
                    while (it.next()) |raw_elem| : (i += 1) {
                        const etrim = std.mem.trim(u8, raw_elem, " \t");
                        if (etrim.len == 0) continue;
                        const ezig = try Types.translateType(self, Types.stripTypeQualifiers(etrim), false);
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
                try Exprs.emitExpr(self, args[0]);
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
        const a0 = AstUtils.unwrapArrayToPointerDecay(args[0]);
        const a0_qt = ClangAst.getQualType(a0);
        const a0_dqt = ClangAst.getDesugaredQualType(a0);
        const is_known_container = AstUtils.isStlVectorExpr(self, a0) or
            AstUtils.isStlLiftedExpr(self, a0) or
            Types.isFixedArrayType(a0_qt) or Types.isFixedArrayType(a0_dqt) or
            Types.isStdArrayType(a0_qt) or Types.isStdArrayType(a0_dqt) or
            Types.isSpanType(a0_qt) or Types.isSpanType(a0_dqt);
        if (is_known_container) {
            const is_end = std.mem.eql(u8, raw_name, "end") or std.mem.eql(u8, raw_name, "cend");
            try Exprs.emitContainerBeginEndPtr(self, a0, is_end);
            return true;
        }
    }

    // STL iterator-range algorithms: `std::copy`, `std::fill`, `std::equal`
    if (args.len == 3 and std.mem.eql(u8, raw_name, "copy")) {
        // Use `@memmove` so overlapping left-shifts (`std::copy(a + 2, a + 5, a)`) are sound.
        const lbl = try self.allocBlkLabel();
        try self.print("({s}: {{ const _src = ", .{lbl});
        try Exprs.emitPointerRangeSlice(self, args[0], args[1], false);
        try self.write("; const _dst = ");
        try Exprs.emitMutableDstPtr(self, args[2]);
        try self.print("; @memmove(_dst[0.._src.len], _src); break :{s} _dst + _src.len; }})", .{lbl});
        return true;
    }
    if (args.len == 3 and std.mem.eql(u8, raw_name, "fill")) {
        try self.write("@memset(");
        try Exprs.emitPointerRangeSlice(self, args[0], args[1], true);
        try self.write(", ");
        try Exprs.emitExpr(self, args[2]);
        try self.write(")");
        return true;
    }
    if ((args.len == 3 or args.len == 4) and std.mem.eql(u8, raw_name, "equal")) {
        self.uses_std = true;
        const lbl = try self.allocBlkLabel();
        try self.print("({s}: {{ const _a = ", .{lbl});
        try Exprs.emitPointerRangeSlice(self, args[0], args[1], false);
        if (args.len == 4 and AstUtils.isIteratorOrPtrExpr(args[3])) {
            try self.write("; const _b = ");
            try Exprs.emitPointerRangeSlice(self, args[2], args[3], false);
            try self.print("; break :{s} {s}.mem.eql(@TypeOf(_a[0]), _a, _b); }})", .{ lbl, self.std_alias });
        } else if (args.len == 4) {
            // 4-arg binary predicate overload: `std::equal(first1, last1, first2, pred)`
            try self.write("; const _b = ");
            try Exprs.emitSliceTarget(self, args[2]);
            try self.write("; const _pred = ");
            try Exprs.emitExpr(self, args[3]);
            try self.print("; var _ok = true; for (_a, 0..) |_ea, _i| {{ const _m = if (comptime @typeInfo(@TypeOf(_pred)) == .@\"struct\") _pred.call(_ea, _b[_i]) else _pred(_ea, _b[_i]); if (!_m) {{ _ok = false; break; }} }} break :{s} _ok; }})", .{lbl});
        } else {
            try self.write("; const _b = ");
            try Exprs.emitSliceTarget(self, args[2]);
            try self.print("; break :{s} {s}.mem.eql(@TypeOf(_a[0]), _a, _b[0.._a.len]); }})", .{ lbl, self.std_alias });
        }
        return true;
    }

    // 1-arg math builtins, `std::size`, `strlen`, `FxAlignToBoundary<N>`,
    // `fxcrt::GetUInt*`/`FromLE*`/`FromBE*`, `pdfium::byte_span_from_ref`,
    // `std::to_array`, and transparent `std::move`/`std::forward`.
    if (args.len == 1) {
        // Lift Chromium/PDFium `checked_cast<Dst>(src)`, `saturated_cast<Dst>(src)`,
        // and `strict_cast<Dst>(src)` directly into typed Zig numeric conversions
        // so distinct template instantiations (`checked_cast<u16>`, `checked_cast<i32>`,
        // `checked_cast<usize>`) never collide on one `extern "c" fn checked_cast`!
        if (std.mem.eql(u8, raw_name, "checked_cast") or
            std.mem.eql(u8, raw_name, "saturated_cast") or
            std.mem.eql(u8, raw_name, "strict_cast"))
        {
            const is_saturated = std.mem.eql(u8, raw_name, "saturated_cast");
            const dst_qt = ClangAst.getQualType(call_node);
            const dst_dqt = ClangAst.getDesugaredQualType(call_node);
            const dst_raw = try Types.translateType(self, dst_qt, false);
            const dst = if (Types.zigIntInfo(dst_raw) != null or std.mem.eql(u8, dst_raw, "f32") or std.mem.eql(u8, dst_raw, "f64"))
                dst_raw
            else
                try Types.translateType(self, dst_dqt, false);
            const src_qt = ClangAst.getQualType(args[0]);
            const src_dqt = ClangAst.getDesugaredQualType(args[0]);
            const src_raw = try Types.translateType(self, src_qt, false);
            const src = if (Types.zigIntInfo(src_raw) != null or std.mem.eql(u8, src_raw, "f32") or std.mem.eql(u8, src_raw, "f64") or std.mem.eql(u8, src_raw, "bool"))
                src_raw
            else
                try Types.translateType(self, src_dqt, false);
            const dst_is_float = std.mem.eql(u8, dst, "f32") or std.mem.eql(u8, dst, "f64");
            const src_is_float = std.mem.eql(u8, src, "f32") or std.mem.eql(u8, src, "f64");
            const src_is_cn = AstUtils.isCheckedNumericExpr(self, args[0]);

            // Resolve enum source underlying type when casting from a C++ enum.
            const clean_src_e = Types.stripTypeQualifiers(src_dqt);
            const clean_src_qe = Types.stripTypeQualifiers(src_qt);
            const src_enum_eu = if (!src_is_cn and Types.zigIntInfo(src) == null and !src_is_float and !std.mem.eql(u8, src, "bool"))
                self.enum_underlying_types.get(src) orelse
                    self.enum_underlying_types.get(clean_src_e) orelse
                    self.enum_underlying_types.get(Types.bareNameAfterColons(clean_src_e)) orelse
                    self.enum_underlying_types.get(clean_src_qe) orelse
                    self.enum_underlying_types.get(Types.bareNameAfterColons(clean_src_qe))
            else
                null;

            // Source is `bool`: lift via `@intFromBool` (or `@floatFromInt`).
            if (std.mem.eql(u8, src, "bool")) {
                if (Types.zigIntInfo(dst) != null) {
                    try self.print("@as({s}, @intFromBool(", .{dst});
                    try Exprs.emitExpr(self, args[0]);
                    try self.write("))");
                    return true;
                } else if (dst_is_float) {
                    try self.print("@as({s}, @floatFromInt(@as(u1, @intFromBool(", .{dst});
                    try Exprs.emitExpr(self, args[0]);
                    try self.write("))))");
                    return true;
                }
            }

            // Source is `CheckedNumeric<Inner>`: extract `.valueOrDie()` first, then convert/clamp.
            if (src_is_cn) {
                const cn_inner_ty = blk_cn: {
                    const t = Types.extractCheckedNumericElem(Types.stripTypeQualifiers(src_dqt)) orelse
                        Types.extractCheckedNumericElem(Types.stripTypeQualifiers(src_qt)) orelse "i32";
                    break :blk_cn try Types.translateType(self, t, false);
                };
                if (is_saturated) {
                    if (Types.zigIntInfo(dst)) |di| {
                        if (Types.zigIntInfo(cn_inner_ty)) |si| {
                            if (di.bits <= 64 and si.bits <= 64) {
                                self.uses_std = true;
                                const seq = self.next_blk_id;
                                const lbl = try self.allocBlkLabel();
                                try self.print("({s}: {{ const _sv_{d}: i128 = @intCast((", .{ lbl, seq });
                                try Exprs.emitExpr(self, args[0]);
                                try self.print(").valueOrDie()); break :{s} @as({s}, @intCast({s}.math.clamp(_sv_{d}, @as(i128, {s}.math.minInt({s})), @as(i128, {s}.math.maxInt({s}))))); }})", .{
                                    lbl, dst, self.std_alias, seq, self.std_alias, dst, self.std_alias, dst,
                                });
                                return true;
                            }
                        }
                    }
                }
                if (Types.zigIntInfo(dst) != null and Types.zigIntInfo(cn_inner_ty) != null) {
                    const wrap = try Types.computeIntConvertWrap(self.arena, cn_inner_ty, dst, false);
                    try self.write(wrap.prefix);
                    try self.write("(");
                    try Exprs.emitExpr(self, args[0]);
                    try self.write(").valueOrDie()");
                    try self.write(wrap.suffix);
                    return true;
                } else if (dst_is_float and Types.zigIntInfo(cn_inner_ty) != null) {
                    try self.print("@as({s}, @floatFromInt((", .{dst});
                    try Exprs.emitExpr(self, args[0]);
                    try self.write(").valueOrDie()))");
                    return true;
                }
            }

            // Source is a C++ enum: unwrap with `@intFromEnum` then convert/clamp.
            if (src_enum_eu) |eu| {
                if (is_saturated) {
                    if (Types.zigIntInfo(dst)) |di| {
                        if (Types.zigIntInfo(eu)) |si| {
                            if (di.bits <= 64 and si.bits <= 64) {
                                self.uses_std = true;
                                const seq = self.next_blk_id;
                                const lbl = try self.allocBlkLabel();
                                try self.print("({s}: {{ const _sv_{d}: i128 = @intCast(@intFromEnum(", .{ lbl, seq });
                                try Exprs.emitExpr(self, args[0]);
                                try self.print(")); break :{s} @as({s}, @intCast({s}.math.clamp(_sv_{d}, @as(i128, {s}.math.minInt({s})), @as(i128, {s}.math.maxInt({s}))))); }})", .{
                                    lbl, dst, self.std_alias, seq, self.std_alias, dst, self.std_alias, dst,
                                });
                                return true;
                            }
                        }
                    }
                }
                if (Types.zigIntInfo(dst) != null) {
                    try Exprs.emitIntFromEnumConvert(self, args[0], eu, dst);
                    return true;
                } else if (dst_is_float) {
                    try self.print("@as({s}, @floatFromInt(@intFromEnum(", .{dst});
                    try Exprs.emitExpr(self, args[0]);
                    try self.write(")))");
                    return true;
                }
            }

            // `saturated_cast<DstInt>(src)` actually clamps to `[minInt(Dst), maxInt(Dst)]`
            // instead of trapping on negative/out-of-range inputs!
            if (is_saturated) {
                if (Types.zigIntInfo(dst)) |di| {
                    if (Types.zigIntInfo(src)) |si| {
                        if (di.bits <= 64 and si.bits <= 64) {
                            self.uses_std = true;
                            const seq = self.next_blk_id;
                            const lbl = try self.allocBlkLabel();
                            try self.print("({s}: {{ const _sv_{d}: i128 = @intCast(", .{ lbl, seq });
                            try Exprs.emitExpr(self, args[0]);
                            try self.print("); break :{s} @as({s}, @intCast({s}.math.clamp(_sv_{d}, @as(i128, {s}.math.minInt({s})), @as(i128, {s}.math.maxInt({s}))))); }})", .{
                                lbl, dst, self.std_alias, seq, self.std_alias, dst, self.std_alias, dst,
                            });
                            return true;
                        }
                    } else if (src_is_float) {
                        self.uses_std = true;
                        const seq = self.next_blk_id;
                        const lbl = try self.allocBlkLabel();
                        try self.print("({s}: {{ const _fv_{d}: {s} = ", .{ lbl, seq, src });
                        try Exprs.emitExpr(self, args[0]);
                        try self.print("; if ({s}.math.isNan(_fv_{d})) break :{s} @as({s}, 0); const _lo_{d}: {s} = @floatFromInt({s}.math.minInt({s})); const _hi_{d}: {s} = @floatFromInt({s}.math.maxInt({s})); if (_fv_{d} <= _lo_{d}) break :{s} {s}.math.minInt({s}); if (_fv_{d} >= _hi_{d}) break :{s} {s}.math.maxInt({s}); break :{s} @as({s}, @intFromFloat(_fv_{d})); }})", .{
                            self.std_alias, seq, lbl,            dst,
                            seq,            src, self.std_alias, dst,
                            seq,            src, self.std_alias, dst,
                            seq,            seq, lbl,            self.std_alias,
                            dst,            seq, seq,            lbl,
                            self.std_alias, dst, lbl,            dst,
                            seq,
                        });
                        return true;
                    }
                }
            }

            if (Types.zigIntInfo(dst) != null and Types.zigIntInfo(src) != null) {
                try Exprs.emitIntConvert(self, args[0], src, dst);
                return true;
            } else if (Types.zigIntInfo(dst) != null and src_is_float) {
                try self.print("@as({s}, @intFromFloat(", .{dst});
                try Exprs.emitExpr(self, args[0]);
                try self.write("))");
                return true;
            } else if (dst_is_float and Types.zigIntInfo(src) != null) {
                try self.print("@as({s}, @floatFromInt(", .{dst});
                try Exprs.emitExpr(self, args[0]);
                try self.write("))");
                return true;
            } else if (dst_is_float and src_is_float) {
                try self.print("@as({s}, @floatCast(", .{dst});
                try Exprs.emitExpr(self, args[0]);
                try self.write("))");
                return true;
            } else if (Types.zigIntInfo(dst) != null) {
                try self.print("@as({s}, @intCast(", .{dst});
                try Exprs.emitExpr(self, args[0]);
                try self.write("))");
                return true;
            }
        }
        if (std.mem.eql(u8, raw_name, "size")) {
            const a0 = AstUtils.unwrapArrayToPointerDecay(args[0]);
            const a0_qt = ClangAst.getQualType(a0);
            const a0_dqt = ClangAst.getDesugaredQualType(a0);
            const is_known_container = AstUtils.isStlVectorExpr(self, a0) or
                AstUtils.isStlLiftedExpr(self, a0) or
                Types.isFixedArrayType(a0_qt) or Types.isFixedArrayType(a0_dqt) or
                Types.isStdArrayType(a0_qt) or Types.isStdArrayType(a0_dqt) or
                Types.isSpanType(a0_qt) or Types.isSpanType(a0_dqt);
            if (is_known_container) {
                if (AstUtils.isStlVectorExpr(self, a0)) {
                    try self.write("(");
                    try Exprs.emitExpr(self, a0);
                    try self.write(").items.len");
                } else {
                    try self.write("(");
                    try Exprs.emitExpr(self, a0);
                    try self.write(").len");
                }
                return true;
            }
        }
        if (std.mem.eql(u8, raw_name, "byte_span_from_ref")) {
            self.uses_std = true;
            try self.print("{s}.mem.asBytes(&", .{self.std_alias});
            try Exprs.emitExpr(self, args[0]);
            try self.write(")");
            return true;
        }
        if (std.mem.eql(u8, raw_name, "as_bytes") or std.mem.eql(u8, raw_name, "as_writable_bytes")) {
            self.uses_std = true;
            try self.print("{s}.mem.sliceAsBytes(", .{self.std_alias});
            try Exprs.emitSliceOrArrayArg(self, args[0]);
            try self.write(")");
            return true;
        }
        if (std.mem.eql(u8, raw_name, "__builtin_bswap16") or
            std.mem.eql(u8, raw_name, "__builtin_bswap32") or
            std.mem.eql(u8, raw_name, "__builtin_bswap64"))
        {
            try self.write("@byteSwap(");
            try Exprs.emitExpr(self, args[0]);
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
                try Exprs.emitExpr(self, args[0]);
                try self.write(")");
                return true;
            }
        }
        if (std.mem.eql(u8, raw_name, "move") or
            std.mem.eql(u8, raw_name, "forward") or
            std.mem.eql(u8, raw_name, "to_array") or
            std.mem.eql(u8, raw_name, "WrapUnique"))
        {
            try Exprs.emitExpr(self, args[0]);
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
            try Exprs.emitExpr(self, args[0]);
            try self.write(")");
            return true;
        }
        if (std.mem.eql(u8, raw_name, "isinf") or std.mem.eql(u8, raw_name, "__builtin_isinf")) {
            self.uses_std = true;
            try self.print("{s}.math.isInf(", .{self.std_alias});
            try Exprs.emitExpr(self, args[0]);
            try self.write(")");
            return true;
        }
        if (std.mem.eql(u8, raw_name, "isfinite") or std.mem.eql(u8, raw_name, "__builtin_isfinite")) {
            self.uses_std = true;
            try self.print("{s}.math.isFinite(", .{self.std_alias});
            try Exprs.emitExpr(self, args[0]);
            try self.write(")");
            return true;
        }
        if (std.mem.eql(u8, raw_name, "FxAlignToBoundary")) {
            self.uses_std = true;
            const targs = try Decls.extractTemplateArgsFromNode(self, AstUtils.unwrapFunctionDecay(callee_node));
            const align_s = if (targs.len >= 1) Types.stripCppIntSuffix(targs[0]) else "8";
            try self.print("{s}.mem.alignForward(usize, ", .{self.std_alias});
            try Exprs.emitIndexExpr(self, args[0]);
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
                try Exprs.emitExpr(self, args[0]);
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
                try Exprs.emitExpr(self, args[0]);
                try self.write(")");
                return true;
            }
        }
        if (std.mem.eql(u8, raw_name, "strlen")) {
            self.uses_std = true;
            try self.print("{s}.mem.len(", .{self.std_alias});
            if (AstUtils.isStringLiteralExpr(args[0])) {
                try self.write("@as([*:0]const u8, ");
                try Exprs.emitExpr(self, args[0]);
                try self.write(")");
            } else {
                const qt = std.mem.trim(u8, ClangAst.getQualType(args[0]), " ");
                const is_const_cstr = std.mem.eql(u8, qt, "const char *") and
                    !AstUtils.isFixedArrayDecayExpr(args[0]) and !AstUtils.isNewArrayExpr(self, args[0]) and !AstUtils.isExprIndexedPtr(self, args[0]);
                if (is_const_cstr) {
                    try Exprs.emitRawPtrNonNull(self, args[0]);
                } else {
                    try self.write("@as([*:0]const u8, @ptrCast(");
                    try Exprs.emitRawPtrNonNull(self, args[0]);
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
            try Exprs.emitExpr(self, args[0]);
            return true;
        }
        if (std.mem.eql(u8, raw_name, "Copy") and
            AstUtils.isCopyableContainerExpr(self, args[0]) and
            AstUtils.isCopyableContainerExpr(self, args[1]))
        {
            // `fxcrt::Copy(src, dst)` -> `@memcpy(dst[0..src.len], src)`
            // Only lifted when both arguments are span/array/vector containers
            // so unrelated `Copy(int, int)` functions are never hijacked.
            if (AstUtils.isTrivialExpr(args[0])) {
                try self.write("@memcpy((");
                try Exprs.emitSliceOrArrayArg(self, args[1]);
                try self.write(")[0..(");
                try Exprs.emitSliceOrArrayArg(self, args[0]);
                try self.write(").len], ");
                try Exprs.emitSliceOrArrayArg(self, args[0]);
                try self.write(")");
            } else {
                const lbl = try self.allocBlkLabel();
                try self.print("({s}: {{ const _src = ", .{lbl});
                try Exprs.emitSliceOrArrayArg(self, args[0]);
                try self.write("; @memcpy((");
                try Exprs.emitSliceOrArrayArg(self, args[1]);
                try self.print(")[0.._src.len], _src); break :{s}; }})", .{lbl});
            }
            return true;
        }
        if ((std.mem.eql(u8, raw_name, "Fill") or std.mem.eql(u8, raw_name, "fill")) and
            AstUtils.isCopyableContainerExpr(self, args[0]))
        {
            try self.write("@memset(");
            try Exprs.emitSliceOrArrayArg(self, args[0]);
            try self.write(", ");
            const dst_elem = try Types.translateElementOrPointeeType(self, ClangAst.getDesugaredQualType(args[0]));
            const val_zig = try Types.translateType(self, ClangAst.getDesugaredQualType(args[1]), false);
            if (Types.zigIntInfo(dst_elem) != null and Types.zigIntInfo(val_zig) != null and !std.mem.eql(u8, dst_elem, val_zig) and !AstUtils.isPlainNonNegIntLiteralExpr(args[1])) {
                try Exprs.emitIntConvert(self, args[1], val_zig, dst_elem);
            } else {
                try Exprs.emitExpr(self, args[1]);
            }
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
                try Exprs.emitExpr(self, args[1]);
                try self.print(")[0..{s}], ", .{entry[2]});
                try Exprs.emitExpr(self, args[0]);
                try self.print(", {s})", .{entry[3]});
                return true;
            }
        }
        if (std.mem.eql(u8, raw_name, "min")) {
            try self.write("@min(");
            try Exprs.emitExpr(self, args[0]);
            try self.write(", ");
            try Exprs.emitExpr(self, args[1]);
            try self.write(")");
            return true;
        }
        if (std.mem.eql(u8, raw_name, "max")) {
            try self.write("@max(");
            try Exprs.emitExpr(self, args[0]);
            try self.write(", ");
            try Exprs.emitExpr(self, args[1]);
            try self.write(")");
            return true;
        }
        if (std.mem.eql(u8, raw_name, "swap")) {
            self.uses_std = true;
            try self.print("{s}.mem.swap(@TypeOf(", .{self.std_alias});
            try Exprs.emitExpr(self, args[0]);
            try self.write("), ");
            try Exprs.emitArgForRef(self, args[0]);
            try self.write(", ");
            try Exprs.emitArgForRef(self, args[1]);
            try self.write(")");
            return true;
        }
    }

    // 3-arg std::clamp & memory operations: clamp / memcpy / memmove / memset
    if (args.len == 3) {
        if (std.mem.eql(u8, raw_name, "clamp")) {
            self.uses_std = true;
            try self.print("{s}.math.clamp(", .{self.std_alias});
            try Exprs.emitExpr(self, args[0]);
            try self.write(", ");
            try Exprs.emitExpr(self, args[1]);
            try self.write(", ");
            try Exprs.emitExpr(self, args[2]);
            try self.write(")");
            return true;
        }
        if (std.mem.eql(u8, raw_name, "memcpy") or std.mem.eql(u8, raw_name, "memmove")) {
            const builtin_name = if (std.mem.eql(u8, raw_name, "memcpy")) "@memcpy" else "@memmove";
            const dst = AstUtils.unwrapVoidBitCast(args[0]);
            const src = AstUtils.unwrapVoidBitCast(args[1]);
            const len_arg = args[2];

            // Typed `@memcpy`/`@memmove` is ONLY sound when dst, src, and `sizeof(T)`
            // all agree on the exact same non-void element type.
            if (AstUtils.extractTypedElementCount(len_arg)) |tc| {
                const dst_elem = try Types.translateElementOrPointeeType(self, ClangAst.getQualType(dst));
                const src_elem = try Types.translateElementOrPointeeType(self, ClangAst.getQualType(src));
                const sz_elem = try Types.translateType(self, tc.sizeof_qt, false);
                if (dst_elem.len > 0 and !std.mem.eql(u8, dst_elem, "void") and
                    !std.mem.eql(u8, dst_elem, "anyopaque") and
                    std.mem.eql(u8, dst_elem, src_elem) and
                    std.mem.eql(u8, dst_elem, sz_elem))
                {
                    if (AstUtils.isTrivialExpr(tc.count_expr)) {
                        try self.print("{s}(", .{builtin_name});
                        try Exprs.emitSliceTarget(self, dst);
                        try self.write("[0..");
                        try Exprs.emitIndexExpr(self, tc.count_expr);
                        try self.write("], ");
                        try Exprs.emitSliceTarget(self, src);
                        try self.write("[0..");
                        try Exprs.emitIndexExpr(self, tc.count_expr);
                        try self.write("])");
                    } else {
                        // Hoist non-trivial count expression once so side effects never double-evaluate.
                        const lbl = try self.allocBlkLabel();
                        try self.print("({s}: {{ const _n: usize = ", .{lbl});
                        try Exprs.emitIndexExpr(self, tc.count_expr);
                        try self.print("; {s}(", .{builtin_name});
                        try Exprs.emitSliceTarget(self, dst);
                        try self.write("[0.._n], ");
                        try Exprs.emitSliceTarget(self, src);
                        try self.print("[0.._n]); break :{s}; }})", .{lbl});
                    }
                    return true;
                }
            }

            // Raw byte-count fallback: cast both pointers to `[*]u8` / `[*]const u8`.
            if (AstUtils.isTrivialExpr(len_arg)) {
                try self.print("{s}(@as([*]u8, @ptrCast(", .{builtin_name});
                try Exprs.emitRawPtrNonNull(self, dst);
                try self.write("))[0..");
                try Exprs.emitIndexExpr(self, len_arg);
                try self.write("], @as([*]const u8, @ptrCast(");
                try Exprs.emitRawPtrNonNull(self, src);
                try self.write("))[0..");
                try Exprs.emitIndexExpr(self, len_arg);
                try self.write("])");
            } else {
                const lbl = try self.allocBlkLabel();
                try self.print("({s}: {{ const _n: usize = ", .{lbl});
                try Exprs.emitIndexExpr(self, len_arg);
                try self.print("; {s}(@as([*]u8, @ptrCast(", .{builtin_name});
                try Exprs.emitRawPtrNonNull(self, dst);
                try self.write("))[0.._n], @as([*]const u8, @ptrCast(");
                try Exprs.emitRawPtrNonNull(self, src);
                try self.print("))[0.._n]); break :{s}; }})", .{lbl});
            }
            return true;
        }

        if (std.mem.eql(u8, raw_name, "memset")) {
            const dst = AstUtils.unwrapVoidBitCast(args[0]);
            const val_arg = args[1];
            const len_arg = args[2];
            const val_u = AstUtils.unwrapCastsAndParens(val_arg);
            const is_zero = std.mem.eql(u8, ClangAst.getKind(val_u), "IntegerLiteral") and
                std.mem.eql(u8, ClangAst.getStr(val_u, "value") orelse "", "0");

            if (is_zero) {
                if (AstUtils.extractTypedElementCount(len_arg)) |tc| {
                    const dst_elem = try Types.translateElementOrPointeeType(self, ClangAst.getQualType(dst));
                    const sz_elem = try Types.translateType(self, tc.sizeof_qt, false);
                    if (dst_elem.len > 0 and std.mem.eql(u8, dst_elem, sz_elem) and
                        Types.isScalarZeroableZigType(dst_elem))
                    {
                        const zero_lit = if (std.mem.eql(u8, dst_elem, "bool")) "false" else "0";
                        try self.write("@memset(");
                        try Exprs.emitSliceTarget(self, dst);
                        try self.write("[0..");
                        try Exprs.emitIndexExpr(self, tc.count_expr);
                        try self.print("], {s})", .{zero_lit});
                        return true;
                    }
                }
            }
            try self.write("@memset(@as([*]u8, @ptrCast(");
            try Exprs.emitRawPtrNonNull(self, dst);
            try self.write("))[0..");
            try Exprs.emitIndexExpr(self, len_arg);
            if (is_zero) {
                try self.write("], 0)");
            } else {
                // C `memset` converts `int c` via `(unsigned char)c` (modulo 256),
                // so negative values like `-1` must truncate bits rather than panic in `@intCast`.
                try self.write("], @as(u8, @truncate(@as(u32, @bitCast(@as(i32, ");
                try Exprs.emitExpr(self, val_arg);
                try self.write("))))))");
            }
            return true;
        }
    }

    return false;
}
