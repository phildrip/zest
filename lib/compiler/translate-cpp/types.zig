//! C++ `qualType` parsing, type translation, identifier escaping, and paths.
//!
//! Provides both translator-context type lowering (`translateType*`, pointer/
//! reference/function-pointer/member-function-pointer lowering) and pure
//! stateless helpers for:
//! - C++ `qualType` qualifier stripping, template-argument/comma splitting,
//!   and STL/vocabulary/SIMD type recognition.
//! - Zig primitive/integer width metadata and checked cast wrap computation.
//! - Zig identifier/enum-tag escaping, operator naming, and POSIX / relative
//!   `.zig` import path computation.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Root = @import("CppTranslator.zig");
const CppTranslator = Root.CppTranslator;
const ExternalDecls = @import("external_decls.zig");
const Decls = @import("decls.zig");

/// Lowers a Clang `qualType` string into an idiomatic Zig type string.
/// Handles STL lifting (`std::span`, `std::string_view`, `std::array`,
/// `std::vector`, `std::optional`), VTable interfaces (`Base*` -> `?Base`,
/// `const Base&` -> `Base`), references (`const T&` -> `*const T`, `T&` -> `*T`),
/// raw pointers (`?*T` vs `[*]T`), function pointers, fixed arrays,
/// array references (`const int (&)[4]`), primitives, and template specs.
pub fn translateType(self: *CppTranslator, raw_qt: []const u8, is_indexed_ptr: bool) anyerror![]const u8 {
    return translateTypeFull(self, raw_qt, is_indexed_ptr, false, false);
}

/// Lowers a variable/parameter's type using both its indexed-pointer and
/// nullable-pointer usage flags (`[*]T` vs `?[*]T` vs `?*T`).
pub fn translateVarType(self: *CppTranslator, raw_qt: []const u8, var_id: []const u8) anyerror![]const u8 {
    return translateTypeFull(
        self,
        raw_qt,
        self.indexed_ptr_ids.contains(var_id),
        self.nullable_ptr_ids.contains(var_id),
        false,
    );
}

pub fn translateExternType(self: *CppTranslator, raw_qt: []const u8) anyerror![]const u8 {
    return translateTypeFull(self, raw_qt, false, false, true);
}

pub fn translatePointeeType(self: *CppTranslator, raw_qt: []const u8) anyerror![]const u8 {
    var s = stripTrailingPtrCvQuals(std.mem.trim(u8, raw_qt, " \t"));
    if (std.mem.endsWith(u8, s, "*")) {
        s = std.mem.trimEnd(u8, s[0 .. s.len - 1], " \t");
    }
    if (std.mem.startsWith(u8, s, "const ")) {
        s = std.mem.trimStart(u8, s["const ".len..], " ");
    }
    return translateType(self, s, false);
}

/// Translates the element type of either a pointer (`T *` / `const T *`) or
/// fixed-size array (`T[N]` / `const T[N]`).
pub fn translateElementOrPointeeType(self: *CppTranslator, raw_qt: []const u8) anyerror![]const u8 {
    var s = std.mem.trim(u8, raw_qt, " \t");
    const clean = stripTypeQualifiers(s);
    if (extractSpanTemplateInner(clean)) |span_inner| {
        var it = splitTopLevelCommas(span_inner);
        const elem_cpp = stripTypeQualifiers(std.mem.trim(u8, it.next() orelse span_inner, " "));
        return translateType(self, elem_cpp, false);
    }
    if (isStlVectorType(clean)) {
        return extractVectorElemZigType(self, clean);
    }
    if (isStdArrayType(clean) and std.mem.endsWith(u8, clean, ">")) {
        if (std.mem.findScalar(u8, clean, '<')) |lt| {
            const arr_inner = clean[lt + 1 .. clean.len - 1];
            var it = splitTopLevelCommas(arr_inner);
            const elem_cpp = stripTypeQualifiers(std.mem.trim(u8, it.next() orelse arr_inner, " "));
            return translateType(self, elem_cpp, false);
        }
    }
    if (std.mem.endsWith(u8, s, "]")) {
        if (std.mem.findScalarLast(u8, s, '[')) |lbrack| {
            s = std.mem.trim(u8, s[0..lbrack], " \t");
            if (std.mem.startsWith(u8, s, "const ")) {
                s = std.mem.trimStart(u8, s["const ".len..], " ");
            }
            return translateType(self, s, false);
        }
    }
    return translatePointeeType(self, s);
}

pub fn translateTypeEx(
    self: *CppTranslator,
    raw_qt: []const u8,
    is_indexed_ptr: bool,
    is_extern_c: bool,
) anyerror![]const u8 {
    return translateTypeFull(self, raw_qt, is_indexed_ptr, false, is_extern_c);
}

pub fn translateTypeFull(
    self: *CppTranslator,
    raw_qt: []const u8,
    is_indexed_ptr: bool,
    is_nullable_ptr: bool,
    is_extern_c: bool,
) anyerror![]const u8 {
    return translateTypeInternal(self, raw_qt, is_indexed_ptr, is_nullable_ptr, is_extern_c, false);
}

pub fn translateTypeInternal(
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
        return try translateMemberFnPtrType(self, s);
    }
    if (findTopLevelFnPtrMarker(s)) |star_pos| {
        return try translateFnPtrTypeAt(self, s, star_pos, is_extern_c);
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
            const elem_ty = try translateTypeEx(self, elem_raw, false, is_extern_c);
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
            const elem_ty = try translateTypeEx(self, elem_raw, false, is_extern_c);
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
            const elem_ty = try translateTypeEx(self, elem_raw, false, is_extern_c);
            return if (is_c)
                try self.arena.print("*const {s}{s}", .{ dims_part, elem_ty })
            else
                try self.arena.print("*{s}{s}", .{ dims_part, elem_ty });
        }
    }

    // 2. C++ Reference: `const T &` -> `*const T`, `T &` -> `*T`
    if (std.mem.endsWith(u8, s, "&&")) {
        const base = std.mem.trimEnd(u8, s[0 .. s.len - 2], " ");
        return try translatePointerOrRef(self, base, true, false, false, is_extern_c);
    }
    if (std.mem.endsWith(u8, s, "&")) {
        const base = std.mem.trimEnd(u8, s[0 .. s.len - 1], " ");
        return try translatePointerOrRef(self, base, true, false, false, is_extern_c);
    }

    // 3. C++ Pointer: `T *`, `T *const`, `T * const`
    if (std.mem.endsWith(u8, s, "*")) {
        const base = std.mem.trimEnd(u8, s[0 .. s.len - 1], " ");
        return try translatePointerOrRef(self, base, false, is_indexed_ptr, is_nullable_ptr, is_extern_c);
    }
    if (std.mem.endsWith(u8, s, "*const")) {
        const base = std.mem.trimEnd(u8, s[0 .. s.len - "*const".len], " ");
        return try translatePointerOrRef(self, base, false, is_indexed_ptr, is_nullable_ptr, is_extern_c);
    }
    if (std.mem.endsWith(u8, s, "* const")) {
        const base = std.mem.trimEnd(u8, s[0 .. s.len - "* const".len], " ");
        return try translatePointerOrRef(self, base, false, is_indexed_ptr, is_nullable_ptr, is_extern_c);
    }

    // 4. Fixed array (1D and multi-dimensional): `int[6][4]` -> `[6][4]i32`,
    // `const char *[2]` -> `[2]?[*:0]const u8`. Peel from `s` (NOT `stripped`)
    // so leading `const ` on pointer elements (`const char *`) is preserved!
    if (std.mem.endsWith(u8, s, "]")) {
        if (findTrailingArrayDimsStart(s)) |dims_start| {
            const elem_s = std.mem.trim(u8, s[0..dims_start], " ");
            const dims_s = s[dims_start..];
            if (elem_s.len > 0) {
                const elem_ty = try translateTypeEx(self, elem_s, false, is_extern_c);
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
        const elem_ty = try translateTypeEx(self, elem_raw, false, false);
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
        return try translateTypeEx(self, inner_t, false, false);
    }
    // 5c. `pdfium::CheckedNumeric<T>` / `FX_SAFE_*` -> `CheckedNumeric(T)` (lazy helper!)
    if (extractCheckedNumericElem(stripped)) |cn_elem| {
        self.uses_checked_numeric = true;
        const elem_ty = try translateTypeEx(self, cn_elem, false, false);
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
    if (std.mem.eql(u8, stripped, "std::ios_base::openmode") or
        std.mem.eql(u8, stripped, "ios_base::openmode") or
        std.mem.eql(u8, stripped, "openmode") or
        std.mem.eql(u8, stripped, "std::_Ios_Openmode"))
    {
        return "u32";
    }
    if (isStlU16StringType(stripped)) {
        self.uses_std = true;
        return try self.arena.print("{s}.ArrayListUnmanaged(u16)", .{self.std_alias});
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
            const elem_ty = try translateTypeEx(self, trimmed, false, false);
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
            const t1 = try translateTypeEx(self, first_raw, false, false);
            const t2 = try translateTypeEx(self, second_raw, false, false);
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
            const elem_ty = try translateTypeEx(self, elem_raw, false, false);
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
        const elem_ty = try translateTypeEx(self, first_arg, false, false);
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
        const elem_ty = try translateTypeEx(self, set_elem, false, false);
        return try self.arena.print("{s}.AutoHashMapUnmanaged({s}, void)", .{ self.std_alias, elem_ty });
    }
    if (extractStlVecIterElemType(stripped)) |vec_elem| {
        self.uses_vec_iter_helpers = true;
        const elem_ty = try translateTypeEx(self, vec_elem, false, false);
        return try self.arena.print("zest_vec.Iter({s})", .{elem_ty});
    }
    if (extractStlMapIterKeyValueTypes(stripped)) |mkv| {
        self.uses_map_helpers = true;
        const key_ty = if (isStlStringType(mkv.key)) "[]const u8" else try translateTypeEx(self, mkv.key, false, false);
        const val_ty = try translateTypeEx(self, mkv.val, false, false);
        return try self.arena.print("zest_map.Iter({s}, {s})", .{ key_ty, val_ty });
    }
    if (extractStlMapKeyValueTypes(stripped)) |kv| {
        self.uses_std = true;
        const val_ty = try translateTypeEx(self, kv.val, false, false);
        if (isStlStringType(kv.key)) {
            return try self.arena.print("{s}.StringHashMapUnmanaged({s})", .{ self.std_alias, val_ty });
        }
        const key_ty = try translateTypeEx(self, kv.key, false, false);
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
        const elem_ty = try translateTypeEx(self, first_arg, false, false);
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
            const elem_ty = try translateTypeEx(self, arr_elem_raw, false, false);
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
        const raw_elem_ty = try translateTypeInternal(self, elem_raw, false, false, false, true);
        const elem_ty = if (std.mem.eql(u8, raw_elem_ty, "void")) "anyopaque" else raw_elem_ty;
        // Smart pointer to a pure VTable interface (`std::unique_ptr<Extension>`,
        // `RetainPtr<IWrite>`) lowers directly to `?Extension` (optional fat pointer),
        // matching raw `Extension*` so `return extension_.get()` and `SetExtension` agree!
        const elem_clean_vt = stripTypeQualifiers(elem_raw);
        if (self.vtable_interfaces.contains(elem_clean_vt) or
            self.vtable_interfaces.contains(bareNameAfterColons(elem_clean_vt)))
        {
            return try self.arena.print("?{s}", .{elem_ty});
        }
        return if (is_c)
            try self.arena.print("?*const {s}", .{elem_ty})
        else
            try self.arena.print("?*{s}", .{elem_ty});
    }

    // 5a-prng. `std::mt19937` / `std::mt19937_64` / `std::mersenne_twister_engine<...>` -> `ZestMt19937`
    if (isStdMt19937Type(stripped)) {
        self.uses_mt19937 = true;
        return "ZestMt19937";
    }

    // 5a-init. `std::initializer_list<T>` -> `[]const T` (pairs with `CXXStdInitializerListExpr` -> `&.{ ... }`)
    if (extractTemplateArg1(stripped, &.{
        "std::initializer_list<",
        "initializer_list<",
    })) |il_elem| {
        var elem_raw = std.mem.trim(u8, il_elem, " \t");
        if (std.mem.startsWith(u8, elem_raw, "const ")) {
            elem_raw = std.mem.trimStart(u8, elem_raw["const ".len..], " ");
        }
        if (std.mem.endsWith(u8, elem_raw, " const")) {
            elem_raw = std.mem.trimEnd(u8, elem_raw[0 .. elem_raw.len - " const".len], " ");
        }
        const elem_ty = try translateTypeEx(self, elem_raw, false, false);
        return try self.arena.print("[]const {s}", .{elem_ty});
    }

    // 5d. Strip C++ `struct `/`class `/`enum `/`typename ` elaborators and leading
    // global-scope `::` early so ClassTemplateDecl and namespace lookups match uniformly.
    var clean = stripped;
    for ([_][]const u8{ "struct ", "union ", "class ", "enum ", "typename " }) |pfx| {
        if (std.mem.startsWith(u8, clean, pfx)) {
            clean = std.mem.trimStart(u8, clean[pfx.len..], " ");
        }
    }
    if (std.mem.startsWith(u8, clean, "::")) {
        clean = std.mem.trimStart(u8, clean[2..], " ");
    }
    // Any remaining non-lifted `std::*` type (e.g. `std::ostream`, `std::istream`,
    // `std::ostringstream`, `std::stringstream`) must NEVER turn `::` -> `.` into
    // `std.ostream` (which collides with Zig's `@import("std")`); sanitize to `std_*`.
    if (std.mem.startsWith(u8, clean, "std::")) {
        const sanitized = try sanitizeCppTypeToIdent(self.arena, clean);
        if (!self.options.auto_imports) {
            try ExternalDecls.demandExternalType(self, sanitized, clean, behind_ptr);
        }
        return sanitized;
    }

    // 6. Known `ClassTemplateDecl` instantiation -> idiomatic Zig comptime generic call!
    // e.g. `CFX_STemplate<int32_t>` -> `CFX_STemplate(i32)`,
    //      `pod_deque<point_type>` -> `pod_deque(point_type, 6)`.
    if (std.mem.endsWith(u8, clean, ">")) {
        if (findMatchingOpenAngle(clean)) |lt_idx| {
            const raw_base = std.mem.trim(u8, clean[0..lt_idx], " ");
            const args_inner = clean[lt_idx + 1 .. clean.len - 1];
            const stripped_base = self.stripCurrentNamespace(raw_base);
            const tpl_info = self.class_templates.get(raw_base) orelse
                self.class_templates.get(stripped_base);
            if (tpl_info) |info| {
                // Auto-import external template if it lives in a skipped local header.
                if (self.options.auto_imports and !self.user_type_names.contains(info.name)) {
                    if (try ExternalDecls.lookupExternalSymbol(self, raw_base)) |ext_sym| {
                        const use_ns_root = std.mem.find(u8, stripped_base, "::") != null;
                        try ExternalDecls.recordAutoImport(self, ext_sym, use_ns_root);
                    }
                }
                var call_buf: std.ArrayList(u8) = .empty;
                const emit_tpl_path = if (std.mem.find(u8, stripped_base, "::") != null)
                    try std.mem.replaceOwned(u8, self.arena, stripped_base, "::", ".")
                else if (self.in_auto_extern_emit and self.user_ns_symbol_owner.get(stripped_base) != null)
                    try self.arena.print("{s}.{s}", .{
                        try escapeZigIdent(self.arena, self.user_ns_symbol_owner.get(stripped_base).?),
                        try escapeZigIdent(self.arena, stripped_base),
                    })
                else
                    stripped_base;
                if (std.mem.findScalar(u8, emit_tpl_path, '.') != null) {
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
                        try call_buf.appendSlice(self.arena, try Decls.formatNonTypeTemplateArgText(self, trimmed, if (arg_count < info.params.len) info.params[arg_count].value_zig_type else ""));
                    } else {
                        const zig_arg = try translateTypeEx(self, trimmed, false, false);
                        try call_buf.appendSlice(self.arena, zig_arg);
                    }
                    arg_count += 1;
                }
                // Append trailing C++ default template arguments (e.g. `S = 6` on `pod_deque`).
                while (arg_count < info.params.len) : (arg_count += 1) {
                    const def_val = info.params[arg_count].default_arg orelse break;
                    if (arg_count > 0) try call_buf.appendSlice(self.arena, ", ");
                    if (!info.params[arg_count].is_type or isNumericOrBoolLiteralText(def_val)) {
                        try call_buf.appendSlice(self.arena, try Decls.formatNonTypeTemplateArgText(self, def_val, info.params[arg_count].value_zig_type));
                    } else {
                        const zig_def = try translateTypeEx(self, def_val, false, false);
                        try call_buf.appendSlice(self.arena, zig_def);
                    }
                }
                try call_buf.append(self.arena, ')');
                // In standalone demand-driven mode (`auto_imports == false`),
                // emit a clean generic stub `pub fn Name(...) type` when the
                // template lives in a skipped header (or was only forward-declared!).
                if (!self.options.auto_imports and !self.user_emitted_templates.contains(info.name)) {
                    try ExternalDecls.demandExternalTemplate(self, emit_tpl_path, raw_base, arg_count);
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
        if (try ExternalDecls.findAmbiguousNsPrefix(self, clean)) |ns_dot| {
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
        if (try ExternalDecls.lookupExternalSymbol(self, raw_clean_before_ns)) |ext_sym| {
            if (!ext_sym.is_system_header) {
                const use_ns_root = std.mem.find(u8, clean, "::") != null;
                try ExternalDecls.recordAutoImport(self, ext_sym, use_ns_root);
            }
        } else if (!std.mem.eql(u8, clean, raw_clean_before_ns)) {
            if (try ExternalDecls.lookupExternalSymbol(self, clean)) |ext_sym| {
                if (!ext_sym.is_system_header) {
                    const use_ns_root = std.mem.find(u8, clean, "::") != null;
                    try ExternalDecls.recordAutoImport(self, ext_sym, use_ns_root);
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
            try ExternalDecls.demandExternalType(self, sanitized, raw_clean_before_ns, behind_ptr);
        }
        return sanitized;
    }

    // When emitting root-scope declarations/types (`ns_stack.len == 0` or
    // auto-extern), qualify bare symbols owned by a top-level user namespace
    // as `<owner_ns>.<clean>` so root code (e.g. out-of-line `cv::mean` using
    // `Scalar`) references `cv.Scalar` cleanly without emitting colliding root aliases.
    if ((self.in_auto_extern_emit or self.ns_stack.items.len == 0) and
        std.mem.find(u8, clean, "::") == null and
        isSimpleIdent(clean) and
        !self.top_level_global_names.contains(clean))
    {
        if (self.user_ns_symbol_owner.get(clean)) |owner_ns| {
            return try self.arena.print("{s}.{s}", .{ try escapeZigIdent(self.arena, owner_ns), try escapeZigIdent(self.arena, clean) });
        }
        if (self.ns_stack.items.len == 0) {
            if (self.ext_sym_by_name.get(clean)) |sym| {
                if (sym.ns_prefix.len > 0 and self.user_ns_names.contains(sym.ns_prefix)) {
                    const qual_key = try self.arena.print("{s}.{s}", .{ sym.ns_prefix, clean });
                    try ExternalDecls.demandExternalType(self, qual_key, clean, behind_ptr);
                    return try self.arena.print("{s}.{s}", .{ try escapeZigIdent(self.arena, sym.ns_prefix), try escapeZigIdent(self.arena, clean) });
                }
            }
        }
    }

    // Resolve bare types brought into scope via `using namespace NS;` when
    // referenced outside `NS` (e.g. `SumSqrFunc` -> `cv.SumSqrFunc`, `Scalar` -> `cv.Scalar`).
    if (!self.in_auto_extern_emit and
        std.mem.find(u8, clean, "::") == null and
        isSimpleIdent(clean) and
        !self.top_level_global_names.contains(clean) and
        !ExternalDecls.isDeclaredInEnclosingContainer(self, clean))
    {
        if (self.user_ns_type_owner.get(clean)) |owner_ns| {
            const already_in_ns = self.ns_stack.items.len > 0 and std.mem.eql(u8, self.ns_stack.items[0], owner_ns);
            if (!already_in_ns and (self.using_namespaces.contains(owner_ns) or self.ns_stack.items.len == 0)) {
                return try self.arena.print("{s}.{s}", .{ try escapeZigIdent(self.arena, owner_ns), try escapeZigIdent(self.arena, clean) });
            }
        }
        var uns_it = self.using_namespaces.keyIterator();
        while (uns_it.next()) |uns| {
            const owner_ns = uns.*;
            const already_in_ns = self.ns_stack.items.len > 0 and std.mem.eql(u8, self.ns_stack.items[0], owner_ns);
            if (already_in_ns) continue;
            if (self.user_ns_names.contains(owner_ns)) {
                const qual_cpp = try self.arena.print("{s}::{s}", .{ owner_ns, clean });
                const matches_ext = self.ext_sym_by_qual.contains(qual_cpp) or blk: {
                    if (self.ext_sym_by_name.get(clean)) |es| {
                        break :blk std.mem.eql(u8, es.ns_prefix, owner_ns);
                    }
                    break :blk false;
                };
                if (matches_ext) {
                    const qual_dot = try self.arena.print("{s}.{s}", .{ try escapeZigIdent(self.arena, owner_ns), try escapeZigIdent(self.arena, clean) });
                    if (!self.options.auto_imports) {
                        try ExternalDecls.demandExternalType(self, qual_dot, qual_cpp, behind_ptr);
                    }
                    return qual_dot;
                }
            }
        }
    }

    // Replace `::` with `.` for cross-namespace references
    if (std.mem.find(u8, clean, "::") != null) {
        const no_lead = if (std.mem.startsWith(u8, clean, "::")) clean[2..] else clean;
        const dotted = try std.mem.replaceOwned(u8, self.arena, no_lead, "::", ".");
        if (!self.options.auto_imports) {
            try ExternalDecls.demandExternalType(self, dotted, raw_clean_before_ns, behind_ptr);
        }
        return dotted;
    }

    // Demand-emit unresolved external bare types (`uchar`, `IplImage`, `CPDF_Object`,
    // `ELIST`, `TFile`, `FILE`, etc.) when running in standalone mode (`!auto_imports`).
    if (!self.options.auto_imports and
        !self.active_template_params.contains(clean) and
        !self.user_type_names.contains(clean) and
        !ExternalDecls.isDeclaredInEnclosingContainer(self, clean) and
        isSimpleIdent(clean))
    {
        if (is_extern_c and behind_ptr and !self.ext_sym_by_name.contains(clean)) {
            try ExternalDecls.registerOpaqueCType(self, clean);
        } else {
            try ExternalDecls.demandExternalType(self, clean, raw_clean_before_ns, behind_ptr);
        }
    } else if (is_extern_c and !self.user_type_names.contains(clean) and
        std.mem.find(u8, clean, "::") == null and isSimpleIdent(clean))
    {
        try ExternalDecls.registerOpaqueCType(self, clean);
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
    // Only treat leading `const ` as outer constness when `base` is NOT itself
    // a pointer type (`const char *&` is a mutable reference `*?[*:0]const u8`
    // to a pointer-to-const, whereas `const char * const &` has trailing `const`
    // and lowers to `*const ?[*:0]const u8`).
    if (std.mem.endsWith(u8, base, " const")) {
        is_const = true;
        base = std.mem.trimEnd(u8, base[0 .. base.len - " const".len], " ");
    } else if (std.mem.endsWith(u8, base, "*const")) {
        is_const = true;
        base = std.mem.trimEnd(u8, base[0 .. base.len - "const".len], " ");
    } else if (std.mem.startsWith(u8, base, "const ") and !isPointerType(base)) {
        is_const = true;
        base = std.mem.trimStart(u8, base["const ".len..], " ");
    }
    // Preserve top-level `const` hidden behind a user type alias (`using ConstU32 = const uint32_t;`)
    // even when Clang omits `desugaredQualType` on `VarDecl` (`ConstU32 &` -> `*const ConstU32`).
    if (!is_const) {
        const alias_key = stripTypeQualifiers(base);
        if (self.user_type_alias_targets.get(alias_key)) |at| {
            const at_trim = std.mem.trim(u8, at, " \t");
            if (std.mem.endsWith(u8, at_trim, " const") or
                (std.mem.startsWith(u8, at_trim, "const ") and !isPointerType(at_trim)))
            {
                is_const = true;
            }
        }
    }

    // VTable Interface pointer/reference lowers directly to fat-pointer value
    // (`?Interface` for nullable pointers, `Interface` for non-null refs),
    // qualified relative to the active namespace stack!
    const clean_iface = stripTypeQualifiers(base);
    if (self.vtable_interfaces.get(clean_iface)) |iface| {
        const zig_iface = try Decls.formatQualifiedInterfaceName(self, iface);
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
        if (is_const) {
            // Unwrap 1-hop char/wchar_t typedefs (e.g. `using CharType = char;` -> `const CharType*` -> `?[*:0]const u8`).
            if (self.ext_sym_by_qual.get(base) orelse self.ext_sym_by_name.get(bareNameAfterColons(base))) |sym| {
                if (sym.kind == .typedef) {
                    const target = stripTypeQualifiers(if (sym.desugared_qual_type.len > 0) sym.desugared_qual_type else sym.qual_type);
                    if (std.mem.eql(u8, target, "char")) return "?[*:0]const u8";
                    if (std.mem.eql(u8, target, "wchar_t")) return "?[*:0]const i32";
                }
            }
        }
        if (std.mem.eql(u8, base, "void")) {
            return if (is_const) "?*const anyopaque" else "?*anyopaque";
        }
    }

    const inner_ty = try translateTypeInternal(self, base, false, false, is_extern_c, !is_indexed);
    if (is_ref) {
        return if (is_const)
            try self.arena.print("*const {s}", .{inner_ty})
        else
            try self.arena.print("*{s}", .{inner_ty});
    }
    // In `extern "c"` prototypes (like BLAS `dnrm2_(int *, double *, int *)`),
    // `[*c]T` accepts single pointers (`&n`), multi-pointers (`w`), slice `.ptr`,
    // and `null` seamlessly — except opaque types which must remain `?*T`.
    if (is_extern_c and !ExternalDecls.isOpaqueExternalType(self, inner_ty)) {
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

    const ret_ty = try translateTypeEx(self, ret_s, false, false);
    const class_ty = try translateTypeInternal(self, class_s, false, false, false, true);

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
                    const pty = try translateTypeEx(self, p, false, false);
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
    const close_star = std.mem.findScalarPos(u8, s, star_pos, ')') orelse (star_pos + 2);
    const rest = stripNoexcept(std.mem.trim(u8, s[close_star + 1 ..], " "));
    const ret_ty = try translateTypeEx(self, ret_s, false, is_extern_c);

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
                const pty = try translateTypeEx(self, p, false, is_extern_c);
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

/// Extracts the Zig element type for `std::vector<T>` / `DataVector<T>`.
pub fn extractVectorElemZigType(self: *CppTranslator, raw_qt: []const u8) ![]const u8 {
    var s = std.mem.trim(u8, raw_qt, " \t");
    if (std.mem.find(u8, s, "std::__1::") != null) {
        s = try std.mem.replaceOwned(u8, self.arena, s, "std::__1::", "std::");
    }
    const clean = stripTypeQualifiers(s);
    if (extractTemplateArg1(clean, &.{
        "std::vector<",
        "std::list<",
        "std::deque<",
        "vector<",
        "list<",
        "deque<",
        "DataVector<",
        "fxcrt::DataVector<",
        "pdfium::DataVector<",
    })) |first_arg| {
        return try translateTypeEx(self, first_arg, false, false);
    }
    return "u8";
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
pub fn mapCppOperatorNameEx(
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
        var target = std.mem.trim(u8, raw["operator ".len..], " \t");
        // For templated conversion operators (`operator cv::Vec<type-parameter-0-0, 2>`,
        // `operator Vec<float, 2>`), normalize to the bare template name (`Vec` -> `to_Vec`)
        // so class-template declarations and concrete call sites always match.
        if (std.mem.findScalar(u8, target, '<')) |lt| {
            var base = std.mem.trim(u8, target[0..lt], " \t");
            for ([_][]const u8{ "const ", "struct ", "class ", "typename " }) |pfx| {
                if (std.mem.startsWith(u8, base, pfx)) base = std.mem.trimStart(u8, base[pfx.len..], " \t");
            }
            base = bareNameAfterColons(base);
            if (base.len > 0) target = base;
        }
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
pub fn makeAsInterfaceMethodName(arena: Allocator, base_name: []const u8) ![]const u8 {
    if (base_name.len == 0) return "asInterface";
    var buf: std.ArrayList(u8) = .empty;
    try buf.appendSlice(arena, "as");
    try buf.append(arena, std.ascii.toUpper(base_name[0]));
    try buf.appendSlice(arena, base_name[1..]);
    return try buf.toOwnedSlice(arena);
}

/// Normalizes a C++ constructor signature (`void (const cv::Point_<float> &, const cv::Point_<float> &)`)
/// by stripping namespace prefixes (`cv::`) and collapsing `<...>` template argument lists to `<>`
/// (`void (const Point_<> &, const Point_<> &)`) so concrete template instantiations match the
/// exact overloaded constructor on the primary `ClassTemplateDecl` even when two overloads share
/// the same arity (e.g. `Rect_(Point_, Size_)` vs `Rect_(Point_, Point_)`).
pub fn normalizeTemplateCtorSig(arena: Allocator, sig: []const u8) ![]const u8 {
    var buf: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < sig.len) {
        if (sig[i] == '<') {
            var depth: usize = 1;
            var j = i + 1;
            while (j < sig.len and depth > 0) : (j += 1) {
                if (sig[j] == '<') depth += 1 else if (sig[j] == '>') depth -= 1;
            }
            try buf.appendSlice(arena, "<>");
            i = j;
            continue;
        }
        if (std.ascii.isAlphabetic(sig[i]) or sig[i] == '_') {
            var j = i + 1;
            while (j < sig.len and (std.ascii.isAlphanumeric(sig[j]) or sig[j] == '_')) : (j += 1) {}
            if (j + 1 < sig.len and sig[j] == ':' and sig[j + 1] == ':') {
                i = j + 2;
                continue;
            }
            try buf.appendSlice(arena, sig[i..j]);
            i = j;
            continue;
        }
        try buf.append(arena, sig[i]);
        i += 1;
    }
    return try buf.toOwnedSlice(arena);
}

pub fn stripTypeQualifiers(qt: []const u8) []const u8 {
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

pub fn stripNoexcept(s: []const u8) []const u8 {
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

pub fn isSimpleIdent(s: []const u8) bool {
    if (s.len == 0) return false;
    if (!std.ascii.isAlphabetic(s[0]) and s[0] != '_') return false;
    for (s[1..]) |c| {
        if (!std.ascii.isAlphanumeric(c) and c != '_') return false;
    }
    return true;
}

pub const CommaSplitter = struct {
    s: []const u8,
    pos: usize = 0,

    pub fn next(self: *CommaSplitter) ?[]const u8 {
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

pub fn splitTopLevelCommas(s: []const u8) CommaSplitter {
    return .{ .s = s };
}

pub fn isConstPointee(raw_qt: []const u8) bool {
    var s = std.mem.trim(u8, raw_qt, " \t");
    if (std.mem.find(u8, s, "&[")) |pos| {
        const before = std.mem.trimEnd(u8, s[0..pos], " ");
        return std.mem.startsWith(u8, before, "const ") or std.mem.endsWith(u8, before, " const");
    }
    // Strip top-level pointer CV-qualifiers (`int const *const`, `int * const`)
    // before stripping `*` so the pointee's `const` is inspected, not the pointer's.
    s = stripTrailingPtrCvQuals(s);
    if (std.mem.endsWith(u8, s, "&&")) {
        s = std.mem.trimEnd(u8, s[0 .. s.len - 2], " ");
    } else if (std.mem.endsWith(u8, s, "&") or std.mem.endsWith(u8, s, "*")) {
        s = std.mem.trimEnd(u8, s[0 .. s.len - 1], " ");
    }
    return std.mem.startsWith(u8, s, "const ") or std.mem.endsWith(u8, s, " const");
}

pub fn isScalarZeroableZigType(zig_ty: []const u8) bool {
    const scalars = .{
        "bool", "u8",  "i8",    "u16",   "i16", "u32", "i32",
        "u64",  "i64", "usize", "isize", "f32", "f64", "f80",
    };
    inline for (scalars) |ty| {
        if (std.mem.eql(u8, zig_ty, ty)) return true;
    }
    return false;
}

pub fn nextDisambiguatedName(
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

pub fn mapPrimitiveType(s: []const u8) ?[]const u8 {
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

pub fn isSignedIntZigType(zig_ty: []const u8) bool {
    return std.mem.eql(u8, zig_ty, "i8") or
        std.mem.eql(u8, zig_ty, "i16") or
        std.mem.eql(u8, zig_ty, "i32") or
        std.mem.eql(u8, zig_ty, "i64") or
        std.mem.eql(u8, zig_ty, "isize");
}

pub fn isUnsignedIntZigType(zig_ty: []const u8) bool {
    return std.mem.eql(u8, zig_ty, "u8") or
        std.mem.eql(u8, zig_ty, "u16") or
        std.mem.eql(u8, zig_ty, "u32") or
        std.mem.eql(u8, zig_ty, "u64") or
        std.mem.eql(u8, zig_ty, "usize");
}

pub fn isFloatZigType(zig_ty: []const u8) bool {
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

pub fn isReferenceType(qt: []const u8) bool {
    const t = std.mem.trimEnd(u8, qt, " ");
    return std.mem.endsWith(u8, t, "&") or std.mem.find(u8, t, "(&)[") != null or std.mem.find(u8, t, "&[") != null;
}

pub fn isStdMt19937Type(qt: []const u8) bool {
    const s = stripTypeQualifiers(qt);
    return std.mem.eql(u8, s, "std::mt19937") or
        std.mem.eql(u8, s, "std::mt19937_64") or
        std.mem.eql(u8, s, "std::__1::mt19937") or
        std.mem.eql(u8, s, "std::__1::mt19937_64") or
        std.mem.startsWith(u8, s, "std::mersenne_twister_engine<") or
        std.mem.startsWith(u8, s, "std::__1::mersenne_twister_engine<");
}

pub fn isStlSetType(raw: []const u8) bool {
    const s = stripPtrRefQuals(raw);
    return std.mem.startsWith(u8, s, "std::set<") or
        std.mem.startsWith(u8, s, "std::__1::set<") or
        std.mem.startsWith(u8, s, "std::unordered_set<") or
        std.mem.startsWith(u8, s, "std::__1::unordered_set<") or
        std.mem.startsWith(u8, s, "std::multiset<") or
        std.mem.startsWith(u8, s, "std::__1::multiset<");
}

/// Returns true when `raw` is a `std::set` / `std::unordered_set` / `std::multiset`
/// whose element key type is `std::string` (`std::basic_string<char, ...>`).
pub fn isStlStringKeySetType(raw: []const u8) bool {
    const s = stripPtrRefQuals(raw);
    const elem = extractTemplateArg1(s, &.{
        "std::set<",
        "std::__1::set<",
        "std::unordered_set<",
        "std::__1::unordered_set<",
        "std::multiset<",
        "std::__1::multiset<",
    }) orelse return false;
    return isStlStringType(elem);
}

/// Returns true when parameter `param_idx` in a Clang C++ function/method
/// `qualType` (e.g. `"int (int, int &)"`) is a non-const lvalue reference (`T &`),
/// enabling accurate `&arg` emission and mutability tracking on external calls.
pub fn fnParamIsNonConstRef(fn_qt: []const u8, param_idx: usize) bool {
    const lp = std.mem.findScalar(u8, fn_qt, '(') orelse return false;
    const rp = std.mem.findScalarLast(u8, fn_qt, ')') orelse return false;
    if (rp <= lp + 1) return false;
    var it = splitTopLevelCommas(fn_qt[lp + 1 .. rp]);
    var idx: usize = 0;
    while (it.next()) |raw_p| : (idx += 1) {
        if (idx == param_idx) {
            const p = std.mem.trim(u8, raw_p, " \t");
            return std.mem.endsWith(u8, p, "&") and
                !std.mem.endsWith(u8, p, "&&") and
                !isConstPointee(p);
        }
    }
    return false;
}

/// Extracts the parameter-list slice `P0, P1, ...` from a Clang function-pointer
/// or function `qualType` (`"int (*)(const std::vector<char> &, const char *)"`
/// or `"void (void *, char *)"`), skipping any `(*)` / `(*const)` declarator!
pub fn fnPtrParamSlice(fn_qt: []const u8) ?[]const u8 {
    var start: usize = 0;
    if (findTopLevelFnPtrMarker(fn_qt)) |mpos| {
        const close_star = std.mem.findScalarPos(u8, fn_qt, mpos, ')') orelse return null;
        start = close_star + 1;
    }
    const lp = std.mem.findScalarPos(u8, fn_qt, start, '(') orelse return null;
    var depth: usize = 0;
    var i = lp;
    while (i < fn_qt.len) : (i += 1) {
        if (fn_qt[i] == '(') {
            depth += 1;
        } else if (fn_qt[i] == ')') {
            depth -= 1;
            if (depth == 0) return fn_qt[lp + 1 .. i];
        }
    }
    return null;
}

/// Returns true when parameter `param_idx` of a function-pointer signature is a
/// C++ reference (`const T &` or `T &`).
pub fn fnPtrParamIsRef(fn_qt: []const u8, param_idx: usize) bool {
    const params = fnPtrParamSlice(fn_qt) orelse return false;
    var it = splitTopLevelCommas(params);
    var idx: usize = 0;
    while (it.next()) |raw_p| : (idx += 1) {
        if (idx == param_idx) {
            const p = std.mem.trim(u8, raw_p, " \t");
            return std.mem.endsWith(u8, p, "&") and !std.mem.endsWith(u8, p, "&&");
        }
    }
    return false;
}

/// Returns true when parameter `param_idx` of a function-pointer signature is a
/// raw pointer (`T *`).
pub fn fnPtrParamIsPtr(fn_qt: []const u8, param_idx: usize) bool {
    const params = fnPtrParamSlice(fn_qt) orelse return false;
    var it = splitTopLevelCommas(params);
    var idx: usize = 0;
    while (it.next()) |raw_p| : (idx += 1) {
        if (idx == param_idx) {
            return isPointerType(std.mem.trim(u8, raw_p, " \t"));
        }
    }
    return false;
}

/// Returns true when `zig_ty` is valid as a field inside a Zig `extern struct`
/// (stripping leading `[N]` array prefixes while preserving `[*]` / `[*:0]` / `[*c]`
/// many-pointers and rejecting slices, non-pointer optionals like `?i32`/`?Foo`,
/// `ArrayListUnmanaged`, `HashMapUnmanaged`, generic calls containing `(`, and `_P*`).
pub fn isExternCompatibleZigType(zig_ty: []const u8) bool {
    var t = std.mem.trim(u8, zig_ty, " \t");
    // Peel leading fixed-array prefixes `[N]` (`[2]?i32` -> `?i32`), stopping at
    // many/sentinel/C pointers (`[*]`, `[*:0]`, `[*c]`) and slices (`[]`).
    while (std.mem.startsWith(u8, t, "[") and !std.mem.startsWith(u8, t, "[*") and !std.mem.startsWith(u8, t, "[]")) {
        const rb = std.mem.findScalar(u8, t, ']') orelse break;
        t = std.mem.trimStart(u8, t[rb + 1 ..], " \t");
    }
    if (std.mem.startsWith(u8, t, "[]") or std.mem.startsWith(u8, t, "?[]")) return false;
    // Reject non-pointer optionals (`?i32`, `?Foo`, `?bool`); nullable pointers
    // (`?*T`, `?[*]T`, `?[*:0]const u8`, `?[*c]T`, `?fn(...)`) ARE extern-struct compatible.
    if (std.mem.startsWith(u8, t, "?") and
        !std.mem.startsWith(u8, t, "?*") and
        !std.mem.startsWith(u8, t, "?[*") and
        !std.mem.startsWith(u8, t, "?fn"))
    {
        return false;
    }
    if (std.mem.find(u8, t, "ArrayListUnmanaged") != null) return false;
    if (std.mem.find(u8, t, "HashMapUnmanaged") != null) return false;
    if (std.mem.find(u8, t, "ZestMt19937") != null) return false;
    if (std.mem.startsWith(u8, t, "struct {")) return false;
    if (std.mem.startsWith(u8, t, "_P")) return false;
    // Generic comptime-type calls (`ZestPair(...)`, `CheckedNumeric(...)`, `Foo(i32)`)
    // except function-pointer types (`?*const fn(...)`).
    if (std.mem.findScalar(u8, t, '(') != null and std.mem.find(u8, t, "fn(") == null and std.mem.find(u8, t, "fn (") == null) {
        return false;
    }
    return true;
}

/// Strips top-level trailing cv/restrict qualifiers from a pointer type string
/// (e.g. `ELIST_LINK *const` -> `ELIST_LINK *`, `const char *const` -> `const char *`)
/// without altering non-pointer types like `const int`.
pub fn stripTrailingPtrCvQuals(qt: []const u8) []const u8 {
    var t = std.mem.trimEnd(u8, qt, " \t");
    while (true) {
        const prev_len = t.len;
        inline for (&[_][]const u8{ "const", "volatile", "__restrict__", "__restrict", "restrict" }) |qual| {
            if (std.mem.endsWith(u8, t, qual) and t.len > qual.len) {
                const c = t[t.len - qual.len - 1];
                if (c == ' ' or c == '\t' or c == '*') {
                    t = std.mem.trimEnd(u8, t[0 .. t.len - qual.len], " \t");
                }
            }
        }
        if (t.len == prev_len) break;
    }
    return t;
}

/// Returns true when a Zig type string is directly usable in an `extern fn (..., ...)`
/// C-ABI signature (primitives, pointers, void, or simple C-ABI types).
pub fn isZigTypeCAbiCompatibleSimple(zig_ty: []const u8) bool {
    const t = std.mem.trim(u8, zig_ty, " \t");
    if (t.len == 0) return false;
    if (std.mem.eql(u8, t, "void") or std.mem.eql(u8, t, "bool") or
        std.mem.eql(u8, t, "f32") or std.mem.eql(u8, t, "f64") or
        std.mem.eql(u8, t, "f128") or zigIntInfo(t) != null)
    {
        return true;
    }
    if (std.mem.startsWith(u8, t, "*") or std.mem.startsWith(u8, t, "?*") or
        std.mem.startsWith(u8, t, "[*") or std.mem.startsWith(u8, t, "?[*"))
    {
        return true;
    }
    return false;
}

pub fn isPointerType(qt: []const u8) bool {
    const t = stripTrailingPtrCvQuals(qt);
    return std.mem.endsWith(u8, t, "*") or
        findTopLevelFnPtrMarker(t) != null;
}

pub fn isFixedArrayType(qt: []const u8) bool {
    const t = std.mem.trim(u8, qt, " \t");
    return std.mem.endsWith(u8, t, "]") and std.mem.find(u8, t, "(&)[") == null and std.mem.find(u8, t, "&[") == null;
}

pub fn isStdArrayType(qt: []const u8) bool {
    return std.mem.find(u8, qt, "std::array<") != null or
        std.mem.find(u8, qt, "std::__1::array<") != null;
}

pub fn isSpanType(qt: []const u8) bool {
    const clean = stripTypeQualifiers(stripPtrRefQuals(qt));
    return std.mem.startsWith(u8, clean, "std::span<") or
        std.mem.startsWith(u8, clean, "std::__1::span<") or
        std.mem.startsWith(u8, clean, "pdfium::span<") or
        std.mem.startsWith(u8, clean, "pdfium::raw_span<") or
        std.mem.startsWith(u8, clean, "fxcrt::span<") or
        std.mem.startsWith(u8, clean, "span<");
}

pub fn isStringViewType(qt: []const u8) bool {
    const clean = stripTypeQualifiers(qt);
    return std.mem.eql(u8, clean, "std::string_view") or
        std.mem.startsWith(u8, clean, "std::basic_string_view<char") or
        std.mem.startsWith(u8, clean, "std::__1::basic_string_view<char");
}

/// Returns true when `qt` is `std::wstring_view` (`std::basic_string_view<wchar_t, ...>`).
pub fn isStlWStringViewType(qt: []const u8) bool {
    const clean = stripTypeQualifiers(qt);
    return std.mem.eql(u8, clean, "std::wstring_view") or
        std.mem.eql(u8, clean, "std::__1::wstring_view") or
        std.mem.startsWith(u8, clean, "std::basic_string_view<wchar_t") or
        std.mem.startsWith(u8, clean, "std::__1::basic_string_view<wchar_t");
}

pub fn isConstSpanType(qt: []const u8) bool {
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

pub fn extractTemplateArg1(stripped: []const u8, prefixes: []const []const u8) ?[]const u8 {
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

pub fn isStrictNumericType(qt: []const u8) bool {
    return std.mem.find(u8, qt, "StrictNumeric<") != null;
}

pub fn isCheckedNumericType(qt: []const u8) bool {
    return std.mem.find(u8, qt, "CheckedNumeric<") != null or
        std.mem.eql(u8, stripTypeQualifiers(qt), "FX_SAFE_UINT32") or
        std.mem.eql(u8, stripTypeQualifiers(qt), "FX_SAFE_INT32") or
        std.mem.eql(u8, stripTypeQualifiers(qt), "FX_SAFE_SIZE_T") or
        std.mem.eql(u8, stripTypeQualifiers(qt), "FX_SAFE_UINT64") or
        std.mem.eql(u8, stripTypeQualifiers(qt), "FX_SAFE_INT64") or
        std.mem.eql(u8, stripTypeQualifiers(qt), "FX_SAFE_UINT8") or
        std.mem.eql(u8, stripTypeQualifiers(qt), "FX_SAFE_UINT16");
}

pub fn extractCheckedNumericElem(stripped: []const u8) ?[]const u8 {
    if (std.mem.endsWith(u8, stripped, ">")) {
        if (std.mem.findScalar(u8, stripped, '<')) |lt| {
            const bare_tpl = bareNameAfterColons(std.mem.trim(u8, stripped[0..lt], " \t"));
            if (std.mem.eql(u8, bare_tpl, "CheckedNumeric")) {
                return std.mem.trim(u8, stripped[lt + 1 .. stripped.len - 1], " \t");
            }
        }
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
pub fn extractSpanStaticExtent(qt: []const u8) ?[]const u8 {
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
pub fn stripCppIntSuffix(tok: []const u8) []const u8 {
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

pub fn hasInvalidZigTypePathChars(s: []const u8) bool {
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
pub fn sanitizeCppTypeToIdent(arena: Allocator, raw: []const u8) ![]const u8 {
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

pub fn isStlLiftedType(qt: []const u8) bool {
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
pub fn isGtestBaseType(clean_base: []const u8) bool {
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
pub fn qualifyBaseMemberZigType(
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
pub fn bareNameAfterColons(name: []const u8) []const u8 {
    if (std.mem.findLast(u8, name, "::")) |idx| {
        return name[idx + 2 ..];
    }
    return name;
}

/// Strips leading/trailing `const`, pointer `*`, reference `&`, and elaborators
/// (`class`, `struct`) from a Clang `qualType` to obtain the bare record type name.
pub fn stripPtrRefQuals(qt: []const u8) []const u8 {
    return stripTypeQualifiers(qt);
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

/// Returns true when `qt` is a C++ STL container iterator (`std::vector::iterator`,
/// `const_iterator`, `std::__wrap_iter<...>`, `std::__map_iterator<...>`,
/// `std::__tree_iterator<...>`, `std::_Rb_tree_iterator<...>`, `__gnu_cxx::__normal_iterator<...>`).
pub fn isStlIterType(qt: []const u8) bool {
    const clean = stripTypeQualifiers(qt);
    if (clean.len == 0) return false;
    return std.mem.endsWith(u8, clean, "::iterator") or
        std.mem.endsWith(u8, clean, "::const_iterator") or
        std.mem.eql(u8, clean, "iterator") or
        std.mem.eql(u8, clean, "const_iterator") or
        std.mem.find(u8, clean, "__wrap_iter<") != null or
        std.mem.find(u8, clean, "__normal_iterator<") != null or
        std.mem.find(u8, clean, "__map_iterator<") != null or
        std.mem.find(u8, clean, "__map_const_iterator<") != null or
        std.mem.find(u8, clean, "__tree_iterator<") != null or
        std.mem.find(u8, clean, "__tree_const_iterator<") != null or
        std.mem.find(u8, clean, "_Rb_tree_iterator<") != null or
        std.mem.find(u8, clean, "_Rb_tree_const_iterator<") != null or
        std.mem.find(u8, clean, "_Node_iterator<") != null or
        std.mem.find(u8, clean, "_Node_const_iterator<") != null;
}

/// Extracts the element C++ type string `T` when `qt` is a `std::vector<T>` iterator
/// or `const_iterator` (supporting libc++ `std::__wrap_iter<[const] T *>`, libstdc++
/// `__gnu_cxx::__normal_iterator<[const] T *, ...>`, and spelled
/// `std::vector<T>::[const_]iterator`).
fn extractStlVecIterElemType(qt: []const u8) ?[]const u8 {
    var clean = stripTypeQualifiers(qt);
    for ([_][]const u8{ "class ", "struct ", "typename " }) |pfx| {
        if (std.mem.startsWith(u8, clean, pfx)) clean = std.mem.trimStart(u8, clean[pfx.len..], " ");
    }
    if (std.mem.endsWith(u8, clean, "::const_iterator")) {
        const owner = clean[0 .. clean.len - "::const_iterator".len];
        if (extractTemplateArg1(owner, &.{ "std::vector<", "std::__1::vector<", "vector<" })) |el| {
            return stripTypeQualifiers(el);
        }
        return null;
    }
    if (std.mem.endsWith(u8, clean, "::iterator")) {
        const owner = clean[0 .. clean.len - "::iterator".len];
        if (extractTemplateArg1(owner, &.{ "std::vector<", "std::__1::vector<", "vector<" })) |el| {
            return stripTypeQualifiers(el);
        }
        return null;
    }
    // libc++ `std::__wrap_iter<int *>` / `std::__1::__wrap_iter<const int *>`
    if (std.mem.find(u8, clean, "__wrap_iter<")) |wp| {
        const start = wp + "__wrap_iter<".len;
        if (findMatchingAngle(clean, start - 1)) |end| {
            const inner = std.mem.trim(u8, clean[start..end], " \t");
            if (isPointerType(inner)) {
                const el = stripTypeQualifiers(stripPtrRefQuals(inner));
                if (el.len > 0) return el;
            }
        }
    }
    // libstdc++ `__gnu_cxx::__normal_iterator<int *, std::vector<int>>`
    if (std.mem.find(u8, clean, "__normal_iterator<")) |np| {
        const start = np + "__normal_iterator<".len;
        if (findMatchingAngle(clean, start - 1)) |end| {
            var it = splitTopLevelCommas(clean[start..end]);
            const first = std.mem.trim(u8, it.next() orelse return null, " \t");
            if (isPointerType(first)) {
                const el = stripTypeQualifiers(stripPtrRefQuals(first));
                if (el.len > 0) return el;
            }
        }
    }
    return null;
}

/// Extracts `{ key, val }` C++ type strings when `qt` is a `std::map` / `std::unordered_map`
/// iterator or `const_iterator` (supporting both libstdc++ `_Rb_tree_[const_]iterator<pair<const K, V>>`,
/// libc++ `__map_[const_]iterator<__tree_[const_]iterator<__value_type<K, V>, ...>>`,
/// and spelled `std::map<K, V>::[const_]iterator`).
pub fn extractStlMapIterKeyValueTypes(qt: []const u8) ?struct { key: []const u8, val: []const u8 } {
    var clean = stripTypeQualifiers(qt);
    for ([_][]const u8{ "class ", "struct ", "typename " }) |pfx| {
        if (std.mem.startsWith(u8, clean, pfx)) clean = std.mem.trimStart(u8, clean[pfx.len..], " ");
    }
    if (std.mem.endsWith(u8, clean, "::const_iterator")) {
        if (extractStlMapKeyValueTypes(clean[0 .. clean.len - "::const_iterator".len])) |kv| {
            return .{ .key = kv.key, .val = kv.val };
        }
        return null;
    }
    if (std.mem.endsWith(u8, clean, "::iterator")) {
        if (extractStlMapKeyValueTypes(clean[0 .. clean.len - "::iterator".len])) |kv| {
            return .{ .key = kv.key, .val = kv.val };
        }
        return null;
    }
    // libc++: `__value_type<K, V>` inside `__map_[const_]iterator` / `__tree_[const_]iterator`
    if (std.mem.find(u8, clean, "__value_type<")) |vp| {
        const start = vp + "__value_type<".len;
        if (findMatchingAngle(clean, start - 1)) |end| {
            var it = splitTopLevelCommas(clean[start..end]);
            const k = stripTypeQualifiers(std.mem.trim(u8, it.next() orelse return null, " \t"));
            const v = std.mem.trim(u8, it.next() orelse return null, " \t");
            if (k.len > 0 and v.len > 0) return .{ .key = k, .val = v };
        }
    }
    // libstdc++: `_Rb_tree_[const_]iterator<std::pair<const K, V>>` or `_Node_[const_]iterator<std::pair<const K, V>, ...>`
    if (std.mem.find(u8, clean, "_Rb_tree_iterator<") != null or
        std.mem.find(u8, clean, "_Rb_tree_const_iterator<") != null or
        std.mem.find(u8, clean, "_Node_iterator<") != null or
        std.mem.find(u8, clean, "_Node_const_iterator<") != null)
    {
        if (std.mem.find(u8, clean, "pair<")) |pp| {
            const start = pp + "pair<".len;
            if (findMatchingAngle(clean, start - 1)) |end| {
                var it = splitTopLevelCommas(clean[start..end]);
                const k = stripTypeQualifiers(std.mem.trim(u8, it.next() orelse return null, " \t"));
                const v = std.mem.trim(u8, it.next() orelse return null, " \t");
                if (k.len > 0 and v.len > 0) return .{ .key = k, .val = v };
            }
        }
    }
    return null;
}

/// Finds the index of the `<` matching the trailing `>` of `s` by walking
/// backwards with angle-bracket nesting depth (so `Outer<int>::Inner<float>`
/// returns the `<` of `Inner<float>`, NOT `Outer<int>`).
pub fn findMatchingOpenAngle(s: []const u8) ?usize {
    if (s.len < 2 or s[s.len - 1] != '>') return null;
    var depth: usize = 0;
    var i: usize = s.len;
    while (i > 0) {
        i -= 1;
        if (s[i] == '>') {
            depth += 1;
        } else if (s[i] == '<') {
            if (depth == 0) return null;
            depth -= 1;
            if (depth == 0) return i;
        }
    }
    return null;
}

/// Finds the index of the `>` matching the `<` at `open_idx` in `s`.
fn findMatchingAngle(s: []const u8, open_idx: usize) ?usize {
    var depth: usize = 0;
    var i = open_idx;
    while (i < s.len) : (i += 1) {
        if (s[i] == '<') {
            depth += 1;
        } else if (s[i] == '>') {
            depth -= 1;
            if (depth == 0) return i;
        }
    }
    return null;
}

/// Returns true when `qt` is a `std::map` / `std::unordered_map` whose key type
/// is `std::string` (`std::basic_string<char, ...>`).
pub fn isStlStringKeyMapType(qt: []const u8) bool {
    const kv = extractStlMapKeyValueTypes(qt) orelse return false;
    return isStlStringType(kv.key);
}

/// Returns true when `qt` is Clang's synthetic qualType for an unnamed/anonymous
/// struct or class (e.g. `(unnamed at file.cc:35:18)` or `(anonymous struct at ...)`),
/// excluding anonymous enums (which are handled by `isAnonymousEnumQualType`).
pub fn isAnonymousRecordQualType(qt: []const u8) bool {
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
pub fn makeAnonRecordTypeName(arena: Allocator, var_name: []const u8, has_call_op: bool) ![]const u8 {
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
pub fn isStlMapType(qt: []const u8) bool {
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
pub fn isStlVectorType(qt: []const u8) bool {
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
pub fn isStlStringType(qt: []const u8) bool {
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
pub fn isStlWStringType(qt: []const u8) bool {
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

/// Anchored check that the outer type is `std::u16string` (`std::basic_string<char16_t, ...>`).
pub fn isStlU16StringType(qt: []const u8) bool {
    if (std.mem.find(u8, qt, "string_view") != null) return false;
    var clean = stripTypeQualifiers(qt);
    for ([_][]const u8{ "class ", "struct ", "typename " }) |pfx| {
        if (std.mem.startsWith(u8, clean, pfx)) clean = std.mem.trimStart(u8, clean[pfx.len..], " ");
    }
    if (std.mem.eql(u8, clean, "std::u16string") or std.mem.eql(u8, clean, "std::__1::u16string")) {
        return true;
    }
    if (!std.mem.endsWith(u8, clean, ">")) return false;
    const prefixes = [_][]const u8{
        "std::basic_string<char16_t",
        "std::__1::basic_string<char16_t",
        "basic_string<char16_t",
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
pub fn isAnyStlStringType(qt: []const u8) bool {
    return isStlStringType(qt) or isStlWStringType(qt);
}

/// Extracts the inner template argument list of `std::tuple<...>` (or bare
/// libc++ `tuple<...>`) when `qt` is a tuple type.
pub fn extractTupleTemplateInner(raw_qt: []const u8) ?[]const u8 {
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

pub fn isStlTupleType(qt: []const u8) bool {
    return extractTupleTemplateInner(qt) != null;
}

/// Extracts the inner template argument list of `std::pair<T1, T2>` (or bare
/// libc++ `pair<T1, T2>`) when `qt` is a pair type.
pub fn extractPairTemplateInner(raw_qt: []const u8) ?[]const u8 {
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

pub fn isStlPairType(qt: []const u8) bool {
    return extractPairTemplateInner(qt) != null;
}

/// Decides whether `dqt` (desugaredQualType) should be translated instead of
/// `qt` so STL/vocabulary types and internal libc++ wrapper typedefs
/// (`tuple<__unwrap_ref_decay_t<...>>`, `tuple_element<...>::type`) lower cleanly
/// while preserving clean user type aliases like `using AESTestParams = std::tuple<...>;`.
pub fn shouldPreferDesugaredType(qt: []const u8, dqt: []const u8) bool {
    if (dqt.len == 0) return false;
    // Never desugar C `va_list` or x86 SIMD vector typedefs (`__m128*`/`__m256*`/`__m512*`)
    // away from their clean recognized names.
    const clean_qt = stripTypeQualifiers(qt);
    if (isVaListType(clean_qt) or isSimdVectorTypedef(clean_qt)) return false;
    if (isSpanType(dqt) or isCheckedNumericType(dqt) or isStdArrayType(dqt) or
        isStlVectorType(dqt) or isAnyStlStringType(dqt) or isStlWStringViewType(dqt) or isStrictNumericType(dqt) or
        (!isSmartPtrType(qt) and isSmartPtrType(dqt)))
    {
        return true;
    }
    if (std.mem.find(u8, qt, "__unwrap_ref_decay_t") != null or
        std.mem.find(u8, qt, "tuple_element<") != null or
        std.mem.find(u8, qt, "mapped_type") != null or
        (std.mem.find(u8, qt, "value_type") != null and std.mem.find(u8, dqt, "value_type") == null))
    {
        return true;
    }
    // Preserve hidden `const` pointee/referent qualifiers carried by typedef aliases
    // (`using ConstU32 = const uint32_t; ConstU32& r;` -> `*const u32`) and typedefs
    // expanding to references (`using CRef = const int&; CRef r_;` -> `*const i32`).
    if (((isReferenceType(qt) or isPointerType(qt)) and !isConstPointee(qt) and isConstPointee(dqt)) or
        (!isReferenceType(qt) and isReferenceType(dqt)))
    {
        return true;
    }
    // When `qt` is already a recognized smart pointer (`std::unique_ptr<T>`,
    // `UnownedPtr<std::list<Alias>>`), translate `qt` directly so typedefs inside
    // its pointee (e.g. `uint64_t` vs desugared `unsigned long`) are preserved —
    // UNLESS the pointee itself is an unqualified member typedef (e.g.
    // `RetainPtr<StringData>` -> `RetainPtr<ns::StringDataTemplate<wchar_t>>`).
    if (isSmartPtrType(qt)) {
        if (extractSmartPtrInner(qt)) |qi| {
            if (extractSmartPtrInner(dqt)) |di| {
                const qi_clean = stripTypeQualifiers(qi);
                const di_clean = stripTypeQualifiers(di);
                if (std.mem.findScalar(u8, qi_clean, '<') == null and
                    std.mem.find(u8, qi_clean, "::") == null and
                    (std.mem.findScalar(u8, di_clean, '<') != null or std.mem.find(u8, di_clean, "::") != null))
                {
                    return true;
                }
            }
        }
        return false;
    }
    if (isStlTupleType(dqt) or isStlPairType(dqt)) {
        const clean = stripTypeQualifiers(qt);
        if (std.mem.startsWith(u8, clean, "tuple<") or std.mem.startsWith(u8, clean, "pair<")) {
            return true;
        }
    }
    // External template aliases (`pdfium::ClampedNumeric<FT_Pos>` -> `pdfium::internal::ClampedNumeric<long>`,
    // `extmath::Clamped<long>` -> `extmath::detail::Clamped<long>`) whose outer template name
    // differs from the desugared template name must unify onto `dqt` so `VarDecl` types match
    // operators/methods deduced on the underlying class template!
    const clean_dqt = stripTypeQualifiers(dqt);
    if (std.mem.endsWith(u8, clean_qt, ">") and std.mem.endsWith(u8, clean_dqt, ">")) {
        if (std.mem.findScalar(u8, clean_qt, '<')) |lt_q| {
            if (std.mem.findScalar(u8, clean_dqt, '<')) |lt_d| {
                if (!std.mem.eql(u8, clean_qt[0..lt_q], clean_dqt[0..lt_d])) {
                    return true;
                }
            }
        }
    }
    return false;
}

/// Finds the matching `)` closing the parameter list of a Zig `fn (...)` type string.
pub fn findClosingFnParen(zig_fn_ty: []const u8) ?usize {
    const fn_pos = std.mem.find(u8, zig_fn_ty, "fn (") orelse return null;
    const start = fn_pos + "fn ".len;
    var depth: usize = 0;
    for (zig_fn_ty[start..], start..) |ch, idx| {
        if (ch == '(') {
            depth += 1;
        } else if (ch == ')') {
            depth -= 1;
            if (depth == 0) return idx;
        }
    }
    return null;
}

const FixedByteArrayInfo = struct {
    len: usize,
    is_signed: bool,
};

/// If `qt` is a fixed-size C byte array (`const char[N]`, `uint8_t[N]`,
/// `signed char[N]`, `int8_t[N]`), returns its compile-time length `N` and signedness.
pub fn extractFixedByteArrayInfo(qt: []const u8) ?FixedByteArrayInfo {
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
pub fn extractFixedWCharArrayLen(qt: []const u8) ?usize {
    if (isReferenceType(qt) or isPointerType(qt)) return null;
    const clean = stripTypeQualifiers(qt);
    if (!std.mem.endsWith(u8, clean, "]")) return null;
    const lbrack = std.mem.findScalarLast(u8, clean, '[') orelse return null;
    const elem_s = std.mem.trim(u8, clean[0..lbrack], " ");
    if (!std.mem.eql(u8, elem_s, "wchar_t")) return null;
    const len_s = std.mem.trim(u8, clean[lbrack + 1 .. clean.len - 1], " ");
    return std.fmt.parseInt(usize, len_s, 10) catch null;
}

/// Returns true when `qt` denotes an anonymous C/C++ enum type produced by
/// Clang (either file-scope `(unnamed enum at ...)` or namespace/record-scoped
/// `ns::(unnamed enum at ...)` / `(anonymous enum at ...)`).
pub fn isAnonymousEnumQualType(qt: []const u8) bool {
    return std.mem.find(u8, qt, "(unnamed enum") != null or
        std.mem.find(u8, qt, "(anonymous enum") != null;
}

/// Strips trailing C/C++ fixed-size array brackets (`T[N]`, `T[M][N]`) so
/// C-ABI and owned-field checks inspect the underlying element type `T`.
pub fn stripFixedArrayDims(qt: []const u8) []const u8 {
    var s = std.mem.trim(u8, qt, " \t");
    while (std.mem.endsWith(u8, s, "]")) {
        const lbrack = std.mem.findScalarLast(u8, s, '[') orelse break;
        s = std.mem.trimEnd(u8, s[0..lbrack], " \t");
    }
    return s;
}

pub fn isConstCharPtrType(qt: []const u8) bool {
    const t = std.mem.trim(u8, qt, " \t");
    return std.mem.eql(u8, t, "const char *") or std.mem.eql(u8, t, "const char *const") or std.mem.eql(u8, t, "const char * const");
}

/// Returns true when `qt` is `const wchar_t *` (which lowers to `?[*:0]const i32`).
pub fn isConstWCharPtrType(qt: []const u8) bool {
    const t = std.mem.trim(u8, qt, " \t");
    return std.mem.eql(u8, t, "const wchar_t *") or std.mem.eql(u8, t, "const wchar_t *const") or std.mem.eql(u8, t, "const wchar_t * const");
}

/// Extracts the compile-time tuple index `I` from Clang's `std::get<I>` type
/// string (e.g. `"typename tuple_element<1UL, tuple<int, int, int>>::type"`).
pub fn extractTupleGetIndex(qt: []const u8) ?usize {
    const marker = "tuple_element<";
    const pos = std.mem.find(u8, qt, marker) orelse return null;
    const rest = std.mem.trimStart(u8, qt[pos + marker.len ..], " ");
    var end_digits: usize = 0;
    while (end_digits < rest.len and std.ascii.isDigit(rest[end_digits])) : (end_digits += 1) {}
    if (end_digits == 0) return null;
    return std.fmt.parseInt(usize, rest[0..end_digits], 10) catch null;
}

pub fn isIntegralCppType(qt: []const u8) bool {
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

pub fn isStlOptionalType(qt: []const u8) bool {
    const clean = stripTypeQualifiers(qt);
    return std.mem.find(u8, qt, "std::optional<") != null or
        std.mem.find(u8, qt, "std::__1::optional<") != null or
        std.mem.find(u8, qt, "absl::optional<") != null or
        std.mem.startsWith(u8, clean, "optional<");
}

/// Returns true when `qt` is an unresolved STL container member typedef
/// (`value_type`, `mapped_type`, `reference`, `const_reference`, `iterator`,
/// `const_iterator`) that Clang didn't fully desugar on an `auto`/`auto&`
/// binding — omitting the annotation lets Zig infer the exact concrete type!
pub fn isUnresolvedStlTypedefType(qt: []const u8) bool {
    const clean = stripPtrRefQuals(qt);
    const bare = bareNameAfterColons(clean);
    return std.mem.eql(u8, bare, "value_type") or
        std.mem.eql(u8, bare, "mapped_type") or
        std.mem.eql(u8, bare, "reference") or
        std.mem.eql(u8, bare, "const_reference") or
        std.mem.eql(u8, bare, "iterator") or
        std.mem.eql(u8, bare, "const_iterator");
}

/// Counts fixed parameters before `...` in a C/C++ variadic function qualType
/// (e.g. `void (*)(const char *, ...)` -> `1`), returning `null` if non-variadic.
pub fn countCVariadicFixedParams(raw_qt: []const u8) ?usize {
    if (std.mem.find(u8, raw_qt, "...") == null) return null;
    const lp = std.mem.findScalarLast(u8, raw_qt, '(') orelse return null;
    const rp = std.mem.findScalarLast(u8, raw_qt, ')') orelse return null;
    if (rp <= lp) return null;
    const params_s = std.mem.trim(u8, raw_qt[lp + 1 .. rp], " \t");
    var fixed: usize = 0;
    var saw_dots = false;
    var it = splitTopLevelCommas(params_s);
    while (it.next()) |raw_p| {
        const p = std.mem.trim(u8, raw_p, " \t");
        if (p.len == 0) continue;
        if (std.mem.eql(u8, p, "...")) {
            saw_dots = true;
            break;
        }
        fixed += 1;
    }
    return if (saw_dots) fixed else null;
}

/// Extracts the return type from a Clang function `qualType`, e.g.:
/// `"float (const Vec2 &) const"` -> `"float"`
/// `"void (*)(const char *)"` -> handled cleanly by finding the top-level `(`.
pub fn extractReturnType(fn_qual_type: []const u8) []const u8 {
    const lparen = std.mem.findScalar(u8, fn_qual_type, '(') orelse return "void";
    return std.mem.trim(u8, fn_qual_type[0..lparen], " ");
}

pub fn isCopyOrMoveCtor(ctor_ty: []const u8, constructed_qt: []const u8) bool {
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

pub fn ctorParamIsRef(ctor_ty: []const u8, idx: usize) bool {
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

pub fn ctorParamIsPtr(ctor_ty: []const u8, idx: usize) bool {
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

/// Bit-width, signedness, and pointer-size metadata for Zig primitive integers.
/// Keeping `is_ptr_sized` distinct from fixed 64-bit prevents emitting invalid
/// `@bitCast` pairs between `i64`/`u64` and `isize`/`usize` on 32-bit targets.
const ZigIntInfo = struct {
    bits: u16,
    is_unsigned: bool,
    is_ptr_sized: bool = false,
};

pub fn zigIntInfo(zig_ty: []const u8) ?ZigIntInfo {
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

pub fn unsignedZigTypeForInfo(info: ZigIntInfo) []const u8 {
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

pub fn isNumericZigType(zig_ty: []const u8) bool {
    return zigIntInfo(zig_ty) != null or isFloatZigType(zig_ty);
}

/// Prefix/suffix pair emitted around an integer expression to convert it from
/// `src_zig` to `dst_zig` with exact C++20 two's-complement semantics.
pub const IntConvertWrap = struct {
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
pub fn computeIntConvertWrap(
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

const AngleBounds = struct {
    open: usize,
    close: usize,
};

/// Finds the balanced `<...>` template argument list belonging to `callee_name`
/// inside `raw_slice`, handling `<` inside parenthesized expressions (such as
/// `subspan<4, (1 < 2 ? 4 : 8)>`), nested templates, and chained calls.
pub fn findTemplateArgListBounds(raw_slice: []const u8, callee_name: []const u8) ?AngleBounds {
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

pub fn isIdentChar(ch: u8) bool {
    return std.ascii.isAlphanumeric(ch) or ch == '_';
}

/// Converts C++ PascalCase / UPPER_CASE enum enumerators (`Ok`, `InvalidArg`,
/// `ERR_TIMEOUT`) into idiomatic lowercase Zig `snake_case` tags.
pub fn toZigEnumTag(arena: Allocator, name: []const u8) ![]const u8 {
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

pub fn escapeZigIdent(arena: Allocator, name: []const u8) ![]const u8 {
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

/// Extracts the inner template argument text `<...>` from lifted smart pointer
/// templates (`unique_ptr`, `shared_ptr`, `weak_ptr`, `UnownedPtr`, `RetainPtr`,
/// `MaybeOwned`) across any C++ namespace without hardcoding library prefixes.
pub fn extractSmartPtrInner(stripped: []const u8) ?[]const u8 {
    if (!std.mem.endsWith(u8, stripped, ">")) return null;
    const lt = std.mem.findScalar(u8, stripped, '<') orelse return null;
    const bare_tpl = bareNameAfterColons(std.mem.trim(u8, stripped[0..lt], " \t"));
    const smart_names = [_][]const u8{
        "unique_ptr",
        "shared_ptr",
        "weak_ptr",
        "UnownedPtr",
        "RetainPtr",
        "MaybeOwned",
    };
    for (smart_names) |sn| {
        if (std.mem.eql(u8, bare_tpl, sn)) {
            return stripped[lt + 1 .. stripped.len - 1];
        }
    }
    return null;
}

/// Returns true if `qt` is a smart pointer type lifted to Zig `?*T` / `?*const T`.
pub fn isSmartPtrType(qt: []const u8) bool {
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

/// Returns true when `qt` is an unresolved C++ template-dependent or `auto` type
/// (e.g. `"auto"`, `"const auto"`, `"auto &"`, `"<dependent type>"`), where Zig
/// local declarations must omit `: Type` and rely on initializer type inference.
pub fn isDependentOrAutoType(qt: []const u8) bool {
    const clean = stripTypeQualifiers(qt);
    return std.mem.eql(u8, clean, "auto") or
        std.mem.eql(u8, clean, "decltype(auto)") or
        std.mem.find(u8, qt, "<dependent type>") != null;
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

/// Returns true if `s` looks like a C++ numeric or boolean literal token
/// (e.g. `"6"`, `"6U"`, `"-1"`, `"true"`, `"false"`, `"0x10"`).
pub fn isNumericOrBoolLiteralText(s: []const u8) bool {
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
pub fn isVaListType(raw_s: []const u8) bool {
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
pub fn isSimdVectorTypedef(clean: []const u8) bool {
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
pub fn findTopLevelFnPtrMarker(s: []const u8) ?usize {
    var angle_depth: usize = 0;
    var i: usize = 0;
    while (i + 2 < s.len) : (i += 1) {
        switch (s[i]) {
            '<' => angle_depth += 1,
            '>' => {
                if (angle_depth > 0) angle_depth -= 1;
            },
            '(' => {
                if (angle_depth == 0 and s[i + 1] == '*') {
                    // Match `(*)`, `(*const)`, `(* const)`, `(*volatile)` declarators
                    // immediately followed by a parameter list `(...)`.
                    var j = i + 2;
                    while (j < s.len and s[j] != ')' and s[j] != '(') : (j += 1) {}
                    if (j < s.len and s[j] == ')') {
                        const mid = std.mem.trim(u8, s[i + 2 .. j], " \t");
                        const valid_cv = mid.len == 0 or
                            std.mem.eql(u8, mid, "const") or
                            std.mem.eql(u8, mid, "volatile") or
                            std.mem.eql(u8, mid, "const volatile");
                        if (valid_cv) {
                            var after = j + 1;
                            while (after < s.len and (s[after] == ' ' or s[after] == '\t')) : (after += 1) {}
                            if (after < s.len and s[after] == '(') {
                                return i;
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
pub fn findTopLevelMemberFnPtrMarker(s: []const u8) ?MemberFnPtrMarker {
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
pub fn inferIntTypeForConstStr(val_str: []const u8) []const u8 {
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
pub fn isZigReservedOrBuiltinTypeName(name: []const u8) bool {
    const builtins = [_][]const u8{
        "void", "bool", "anyopaque", "type",  "noreturn", "comptime_int", "comptime_float",
        "u8",   "i8",   "u16",       "i16",   "u32",      "i32",          "u64",
        "i64",  "u128", "i128",      "usize", "isize",    "f16",          "f32",
        "f64",  "f80",  "f128",      "c_int", "c_uint",   "c_long",       "c_ulong",
    };
    for (builtins) |b| {
        if (std.mem.eql(u8, name, b)) return true;
    }
    return false;
}
