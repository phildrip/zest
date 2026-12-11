//! Lazy Zig runtime and STL shim emitters for `CppTranslator`.
//!
//! Emits self-contained Zig helper types and functions (`ZestPair`,
//! `CheckedNumeric`, `zestDefaultInit`, `zest_str` / `zest_wstr`, `zest_map`,
//! `zest_vec`, `ZestMt19937`, `zest_gmock`) on demand whenever Pass 2 sets the
//! corresponding `uses_*` flag on `CppTranslator`.
//!
//! Invariant: Every emitted helper references `self.std_alias` rather than a
//! hardcoded `std` identifier so user TUs defining their own `std` symbol never
//! collide with `@import("std")`.

const std = @import("std");
const Root = @import("CppTranslator.zig");
const CppTranslator = Root.CppTranslator;

/// Emits the lazy `ZestPair(First, Second)` helper struct.
pub fn emitPairHelper(self: *CppTranslator, dst: *std.ArrayList(u8)) !void {
    const pair_src = try self.arena.print(
        \\fn ZestPair(comptime First: type, comptime Second: type) type {{
        \\    return struct {{
        \\        first: First,
        \\        second: Second,
        \\
        \\        fn fieldEql(a: anytype, b: anytype) bool {{
        \\            const TA = @TypeOf(a);
        \\            const TB = @TypeOf(b);
        \\            if (comptime TA == TB) {{
        \\                if (comptime @typeInfo(TA) == .@"struct") {{
        \\                    if (comptime @hasDecl(TA, "eql")) {{
        \\                        const fn_info = @typeInfo(@TypeOf(TA.eql)).@"fn";
        \\                        const p1_is_ptr = fn_info.param_types.len >= 2 and (if (fn_info.param_types[1]) |pt| @typeInfo(pt) == .pointer else false);
        \\                        if (comptime p1_is_ptr) return a.eql(&b);
        \\                        return a.eql(b);
        \\                    }}
        \\                    if (comptime @hasField(TA, "items") and @hasField(TA, "capacity") and @typeInfo(@FieldType(TA, "items")) == .pointer) {{
        \\                        const Ch = @typeInfo(@FieldType(TA, "items")).pointer.child;
        \\                        return {0s}.mem.eql(Ch, a.items, b.items);
        \\                    }}
        \\                    return {0s}.meta.eql(a, b);
        \\                }}
        \\                if (comptime @typeInfo(TA) == .pointer and @typeInfo(TA).pointer.size == .slice) {{
        \\                    return {0s}.mem.eql(@typeInfo(TA).pointer.child, a, b);
        \\                }}
        \\                return a == b;
        \\            }}
        \\            const is_int_a = @typeInfo(TA) == .int or @typeInfo(TA) == .comptime_int;
        \\            const is_int_b = @typeInfo(TB) == .int or @typeInfo(TB) == .comptime_int;
        \\            if (comptime is_int_a and is_int_b) {{
        \\                const u_a = @typeInfo(TA) == .int and @typeInfo(TA).int.signedness == .unsigned;
        \\                const u_b = @typeInfo(TB) == .int and @typeInfo(TB).int.signedness == .unsigned;
        \\                if (comptime u_a and u_b) {{
        \\                    return @as(u128, a) == @as(u128, b);
        \\                }}
        \\                return @as(i128, @intCast(a)) == @as(i128, @intCast(b));
        \\            }}
        \\            const is_flt_a = @typeInfo(TA) == .float or @typeInfo(TA) == .comptime_float;
        \\            const is_flt_b = @typeInfo(TB) == .float or @typeInfo(TB) == .comptime_float;
        \\            if (comptime (is_flt_a or is_int_a) and (is_flt_b or is_int_b)) {{
        \\                const fa: f64 = if (comptime is_flt_a) @floatCast(a) else @floatFromInt(a);
        \\                const fb: f64 = if (comptime is_flt_b) @floatCast(b) else @floatFromInt(b);
        \\                return fa == fb;
        \\            }}
        \\            return false;
        \\        }}
        \\
        \\        pub fn eql(self: @This(), other: anytype) bool {{
        \\            return fieldEql(self.first, other.first) and fieldEql(self.second, other.second);
        \\        }}
        \\    }};
        \\}}
        \\
        \\
    , .{self.std_alias});
    try dst.appendSlice(self.arena, pair_src);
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
pub fn emitCheckedNumericHelper(self: *CppTranslator, dst: *std.ArrayList(u8)) !void {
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
        \\        pub fn neg(self: Self) Self {{
        \\            const a = self.value orelse return .{{ .value = null }};
        \\            const ai = {s}.math.cast(i128, a) orelse return .{{ .value = null }};
        \\            return .{{ .value = {s}.math.cast(T, -ai) }};
        \\        }}
        \\
        \\        pub fn add(self: Self, rhs: anytype) Self {{
        \\            var tmp = self;
        \\            tmp.addAssign(rhs);
        \\            return tmp;
        \\        }}
        \\
        \\        pub fn sub(self: Self, rhs: anytype) Self {{
        \\            var tmp = self;
        \\            tmp.subAssign(rhs);
        \\            return tmp;
        \\        }}
        \\
        \\        pub fn mul(self: Self, rhs: anytype) Self {{
        \\            var tmp = self;
        \\            tmp.mulAssign(rhs);
        \\            return tmp;
        \\        }}
        \\
        \\        pub fn div(self: Self, rhs: anytype) Self {{
        \\            var tmp = self;
        \\            tmp.divAssign(rhs);
        \\            return tmp;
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
        self.std_alias, self.std_alias,
    });
    try dst.appendSlice(self.arena, helper);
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
pub fn emitMapHelper(self: *CppTranslator, dst: *std.ArrayList(u8)) !void {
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
        \\    fn isOrderedKey(comptime K: type) bool {{
        \\        return @typeInfo(K) == .int or @typeInfo(K) == .float or @typeInfo(K) == .@"enum" or K == []const u8;
        \\    }}
        \\
        \\    fn keyOrder(comptime K: type, a: K, b: K) {0s}.math.Order {{
        \\        if (comptime @typeInfo(K) == .int or @typeInfo(K) == .float) {{
        \\            return {0s}.math.order(a, b);
        \\        }} else if (comptime @typeInfo(K) == .@"enum") {{
        \\            return {0s}.math.order(@intFromEnum(a), @intFromEnum(b));
        \\        }} else if (comptime K == []const u8) {{
        \\            return {0s}.mem.order(u8, a, b);
        \\        }}
        \\        return .eq;
        \\    }}
        \\
        \\    pub fn Iter(comptime K: type, comptime V: type) type {{
        \\        const Map = if (K == []const u8) {0s}.StringHashMapUnmanaged(V) else {0s}.AutoHashMapUnmanaged(K, V);
        \\        return struct {{
        \\            const Self = @This();
        \\            pub const Pair = ZestPair(K, V);
        \\            it: Map.Iterator = .{{ .hm = undefined, .index = 0 }},
        \\            has_iter: bool = false,
        \\            at_end: bool = true,
        \\            cur_key_ptr: ?*const K = null,
        \\            cur_val_ptr: ?*V = null,
        \\            cur_pair: Pair = undefined,
        \\            map: ?*const Map = null,
        \\            ordered: bool = false,
        \\            lower_bound_key: ?K = null,
        \\
        \\            pub fn fromMapBegin(m: *const Map) Self {{
        \\                var self: Self = .{{ .it = m.iterator(), .has_iter = true, .at_end = false, .map = m }};
        \\                self.stepNext();
        \\                return self;
        \\            }}
        \\
        \\            pub fn fromMapEnd(m: *const Map) Self {{
        \\                return .{{ .at_end = true, .map = m }};
        \\            }}
        \\
        \\            pub fn fromEntryPtrs(kp: *const K, vp: *V, m: ?*const Map, is_ordered: bool) Self {{
        \\                return .{{
        \\                    .at_end = false,
        \\                    .cur_key_ptr = kp,
        \\                    .cur_val_ptr = vp,
        \\                    .map = m,
        \\                    .ordered = is_ordered,
        \\                }};
        \\            }}
        \\
        \\            fn stepNext(self: *Self) void {{
        \\                if (!self.has_iter) {{
        \\                    self.at_end = true;
        \\                    return;
        \\                }}
        \\                if (self.it.next()) |entry| {{
        \\                    self.cur_key_ptr = entry.key_ptr;
        \\                    self.cur_val_ptr = entry.value_ptr;
        \\                    self.at_end = false;
        \\                }} else {{
        \\                    self.at_end = true;
        \\                }}
        \\            }}
        \\
        \\            pub fn inc(self: *Self) *Self {{
        \\                self.lower_bound_key = null;
        \\                if (self.at_end) return self;
        \\                if (self.ordered and self.map != null and self.cur_key_ptr != null) {{
        \\                    const cur_k = self.cur_key_ptr.?.*;
        \\                    var best_kp: ?*const K = null;
        \\                    var best_vp: ?*V = null;
        \\                    var scan = self.map.?.iterator();
        \\                    while (scan.next()) |entry| {{
        \\                        const k = entry.key_ptr.*;
        \\                        if (comptime isOrderedKey(K)) {{
        \\                            if (keyOrder(K, k, cur_k) == .gt) {{
        \\                                if (best_kp == null or keyOrder(K, k, best_kp.?.*) == .lt) {{
        \\                                    best_kp = entry.key_ptr;
        \\                                    best_vp = entry.value_ptr;
        \\                                }}
        \\                            }}
        \\                        }}
        \\                    }}
        \\                    if (best_kp) |kp| {{
        \\                        self.cur_key_ptr = kp;
        \\                        self.cur_val_ptr = best_vp;
        \\                    }} else {{
        \\                        self.at_end = true;
        \\                        self.cur_key_ptr = null;
        \\                        self.cur_val_ptr = null;
        \\                    }}
        \\                    return self;
        \\                }}
        \\                self.stepNext();
        \\                return self;
        \\            }}
        \\
        \\            pub fn eql(self: Self, other: Self) bool {{
        \\                if (self.at_end and other.at_end) return true;
        \\                if (self.at_end != other.at_end) return false;
        \\                return self.cur_key_ptr == other.cur_key_ptr;
        \\            }}
        \\
        \\            pub fn notEql(self: Self, other: Self) bool {{
        \\                return !self.eql(other);
        \\            }}
        \\
        \\            pub fn pair(self: Self) Pair {{
        \\                return .{{ .first = self.cur_key_ptr.?.*, .second = self.cur_val_ptr.?.* }};
        \\            }}
        \\
        \\            pub fn deref(self: *Self) *const Pair {{
        \\                self.cur_pair = .{{ .first = self.cur_key_ptr.?.*, .second = self.cur_val_ptr.?.* }};
        \\                return &self.cur_pair;
        \\            }}
        \\
        \\            pub fn arrow(self: *Self) ?*const Pair {{
        \\                if (self.at_end) return null;
        \\                self.cur_pair = .{{ .first = self.cur_key_ptr.?.*, .second = self.cur_val_ptr.?.* }};
        \\                return &self.cur_pair;
        \\            }}
        \\
        \\            pub fn keyPtr(self: Self) *const K {{
        \\                return self.cur_key_ptr.?;
        \\            }}
        \\
        \\            pub fn valPtr(self: Self) *V {{
        \\                return self.cur_val_ptr.?;
        \\            }}
        \\
        \\            pub fn currentKey(self: Self) K {{
        \\                return self.cur_key_ptr.?.*;
        \\            }}
        \\        }};
        \\    }}
        \\
        \\    pub fn begin(m: anytype) Iter(@FieldType(@TypeOf(m.*).KV, "key"), @FieldType(@TypeOf(m.*).KV, "value")) {{
        \\        const Map = @TypeOf(m.*);
        \\        return Iter(@FieldType(Map.KV, "key"), @FieldType(Map.KV, "value")).fromMapBegin(m);
        \\    }}
        \\
        \\    pub fn end(m: anytype) Iter(@FieldType(@TypeOf(m.*).KV, "key"), @FieldType(@TypeOf(m.*).KV, "value")) {{
        \\        const Map = @TypeOf(m.*);
        \\        return Iter(@FieldType(Map.KV, "key"), @FieldType(Map.KV, "value")).fromMapEnd(m);
        \\    }}
        \\
        \\    pub fn lowerBound(m: anytype, key: anytype) Iter(@FieldType(@TypeOf(m.*).KV, "key"), @FieldType(@TypeOf(m.*).KV, "value")) {{
        \\        const Map = @TypeOf(m.*);
        \\        const K = @FieldType(Map.KV, "key");
        \\        const V = @FieldType(Map.KV, "value");
        \\        const It = Iter(K, V);
        \\        var best_kp: ?*const K = null;
        \\        var best_vp: ?*V = null;
        \\        var scan = m.iterator();
        \\        while (scan.next()) |entry| {{
        \\            const k = entry.key_ptr.*;
        \\            const ge = if (comptime isOrderedKey(K))
        \\                keyOrder(K, k, key) != .lt
        \\            else
        \\                true;
        \\            if (ge) {{
        \\                const is_better = if (best_kp == null)
        \\                    true
        \\                else if (comptime isOrderedKey(K))
        \\                    keyOrder(K, k, best_kp.?.*) == .lt
        \\                else
        \\                    false;
        \\                if (is_better) {{
        \\                    best_kp = entry.key_ptr;
        \\                    best_vp = entry.value_ptr;
        \\                }}
        \\            }}
        \\        }}
        \\        if (best_kp) |kp| {{
        \\            var res = It.fromEntryPtrs(kp, best_vp.?, m, true);
        \\            res.lower_bound_key = key;
        \\            return res;
        \\        }}
        \\        var e = It.fromMapEnd(m);
        \\        e.ordered = true;
        \\        e.lower_bound_key = key;
        \\        return e;
        \\    }}
        \\
        \\    pub fn insert(m: anytype, key: anytype, val: @FieldType(@TypeOf(m.*).KV, "value")) ZestPair(Iter(@FieldType(@TypeOf(m.*).KV, "key"), @FieldType(@TypeOf(m.*).KV, "value")), bool) {{
        \\        const Map = @TypeOf(m.*);
        \\        const K = @FieldType(Map.KV, "key");
        \\        const V = @FieldType(Map.KV, "value");
        \\        const It = Iter(K, V);
        \\        const gop = m.getOrPut({0s}.heap.c_allocator, key) catch @panic("OOM");
        \\        if (!gop.found_existing) {{
        \\            if (K == []const u8) {{
        \\                gop.key_ptr.* = {0s}.heap.c_allocator.dupe(u8, key) catch @panic("OOM");
        \\            }}
        \\            gop.value_ptr.* = val;
        \\            return .{{ .first = It.fromEntryPtrs(gop.key_ptr, gop.value_ptr, m, false), .second = true }};
        \\        }}
        \\        var dropped: V = val;
        \\        deinitValue(&dropped);
        \\        return .{{ .first = It.fromEntryPtrs(gop.key_ptr, gop.value_ptr, m, false), .second = false }};
        \\    }}
        \\
        \\    pub fn insertPairResult(m: anytype, pair_val: anytype) ZestPair(Iter(@FieldType(@TypeOf(m.*).KV, "key"), @FieldType(@TypeOf(m.*).KV, "value")), bool) {{
        \\        const Map = @TypeOf(m.*);
        \\        const K = @FieldType(Map.KV, "key");
        \\        const F = @TypeOf(pair_val.first);
        \\        const key_arg = if (comptime K == []const u8 and @typeInfo(F) == .@"struct" and @hasField(F, "items"))
        \\            pair_val.first.items
        \\        else
        \\            pair_val.first;
        \\        return insert(m, key_arg, pair_val.second);
        \\    }}
        \\
        \\    pub fn insertPair(m: anytype, pair_val: anytype) Iter(@FieldType(@TypeOf(m.*).KV, "key"), @FieldType(@TypeOf(m.*).KV, "value")) {{
        \\        return insertPairResult(m, pair_val).first;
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
        \\    pub fn insertSet(m: anytype, key: anytype) struct {{ first: void, second: bool }} {{
        \\        const Map = @TypeOf(m.*);
        \\        const K = @FieldType(Map.KV, "key");
        \\        const gop = m.getOrPut({0s}.heap.c_allocator, key) catch @panic("OOM");
        \\        if (!gop.found_existing) {{
        \\            if (K == []const u8) {{
        \\                gop.key_ptr.* = {0s}.heap.c_allocator.dupe(u8, key) catch @panic("OOM");
        \\            }}
        \\            gop.value_ptr.* = {{}};
        \\        }}
        \\        return .{{ .first = {{}}, .second = !gop.found_existing }};
        \\    }}
        \\
        \\    pub fn erase(m: anytype, key_or_it: anytype) usize {{
        \\        const Map = @TypeOf(m.*);
        \\        const K = @FieldType(Map.KV, "key");
        \\        const A = @TypeOf(key_or_it);
        \\        const k_opt: ?K = if (comptime A == K)
        \\            key_or_it
        \\        else switch (@typeInfo(A)) {{
        \\            .optional => |opt| if (comptime @typeInfo(opt.child) == .@"struct" and @hasField(opt.child, "key_ptr"))
        \\                (if (key_or_it) |e| e.key_ptr.* else null)
        \\            else
        \\                key_or_it,
        \\            .@"struct" => if (@hasDecl(A, "currentKey"))
        \\                (if (!key_or_it.at_end) key_or_it.currentKey() else null)
        \\            else
        \\                key_or_it,
        \\            else => key_or_it,
        \\        }};
        \\        const key = k_opt orelse return 0;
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
        \\    pub fn eraseRange(m: anytype, lo: anytype, hi: anytype) @TypeOf(hi) {{
        \\        const Map = @TypeOf(m.*);
        \\        const K = @FieldType(Map.KV, "key");
        \\        if (lo.lower_bound_key) |min_k| {{
        \\            var to_del: {0s}.ArrayListUnmanaged(K) = .empty;
        \\            defer to_del.deinit({0s}.heap.c_allocator);
        \\            var it = m.iterator();
        \\            while (it.next()) |entry| {{
        \\                const k = entry.key_ptr.*;
        \\                const in_lo = if (comptime isOrderedKey(K))
        \\                    keyOrder(K, k, min_k) != .lt
        \\                else
        \\                    true;
        \\                const in_hi = if (hi.at_end)
        \\                    true
        \\                else if (comptime isOrderedKey(K))
        \\                    keyOrder(K, k, hi.currentKey()) == .lt
        \\                else
        \\                    false;
        \\                if (in_lo and in_hi) {{
        \\                    to_del.append({0s}.heap.c_allocator, k) catch @panic("OOM");
        \\                }}
        \\            }}
        \\            for (to_del.items) |dk| {{
        \\                _ = erase(m, dk);
        \\            }}
        \\            return hi;
        \\        }}
        \\        var cur = lo;
        \\        while (!cur.at_end and cur.notEql(hi)) {{
        \\            const dk = cur.currentKey();
        \\            _ = cur.inc();
        \\            _ = erase(m, dk);
        \\        }}
        \\        return hi;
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

/// Lazily emits the `zest_vec` helper namespace for lifted `std::vector` iterators
/// (`begin`, `end`, `iterIdx`) and `std::sort` / `std::stable_sort` (`sort`, `sortDesc`,
/// `sortWith`). Zero heap allocation; `ZestVecIter` is a tiny `(items, idx)` value.
pub fn emitVecHelper(self: *CppTranslator, dst: *std.ArrayList(u8)) !void {
    const s = try self.arena.print(
        \\const zest_vec = struct {{
        \\    pub fn Iter(comptime Elem: type) type {{
        \\        return struct {{
        \\            const Self = @This();
        \\            items: []Elem,
        \\            idx: usize,
        \\
        \\            pub fn eql(self: Self, other: Self) bool {{
        \\                return self.idx == other.idx;
        \\            }}
        \\
        \\            pub fn notEql(self: Self, other: Self) bool {{
        \\                return self.idx != other.idx;
        \\            }}
        \\
        \\            pub fn inc(self: *Self) *Self {{
        \\                self.idx += 1;
        \\                return self;
        \\            }}
        \\
        \\            pub fn dec(self: *Self) *Self {{
        \\                self.idx -= 1;
        \\                return self;
        \\            }}
        \\
        \\            pub fn add(self: Self, n: anytype) Self {{
        \\                const cur: isize = @intCast(self.idx);
        \\                const off: isize = @intCast(n);
        \\                return .{{ .items = self.items, .idx = @intCast(cur + off) }};
        \\            }}
        \\
        \\            pub fn sub(self: Self, other: anytype) if (@TypeOf(other) == Self) isize else Self {{
        \\                if (comptime @TypeOf(other) == Self) {{
        \\                    return @as(isize, @intCast(self.idx)) - @as(isize, @intCast(other.idx));
        \\                }}
        \\                const cur: isize = @intCast(self.idx);
        \\                const off: isize = @intCast(other);
        \\                return .{{ .items = self.items, .idx = @intCast(cur - off) }};
        \\            }}
        \\
        \\            pub fn deref(self: Self) *Elem {{
        \\                return &self.items[self.idx];
        \\            }}
        \\
        \\            pub fn arrow(self: Self) ?*Elem {{
        \\                if (self.idx >= self.items.len) return null;
        \\                return &self.items[self.idx];
        \\            }}
        \\        }};
        \\    }}
        \\
        \\    pub fn begin(v: anytype) Iter(@typeInfo(@TypeOf(v.items)).pointer.child) {{
        \\        return .{{ .items = v.items, .idx = 0 }};
        \\    }}
        \\
        \\    pub fn end(v: anytype) Iter(@typeInfo(@TypeOf(v.items)).pointer.child) {{
        \\        return .{{ .items = v.items, .idx = v.items.len }};
        \\    }}
        \\
        \\    pub fn iterIdx(it: anytype) usize {{
        \\        const T = @TypeOf(it);
        \\        if (comptime @typeInfo(T) == .@"struct" and @hasField(T, "idx")) {{
        \\            return it.idx;
        \\        }}
        \\        return @as(usize, @intCast(it));
        \\    }}
        \\
        \\    pub fn erase(v: anytype, idx: usize) Iter(@typeInfo(@TypeOf(v.items)).pointer.child) {{
        \\        _ = v.orderedRemove(idx);
        \\        return .{{ .items = v.items, .idx = idx }};
        \\    }}
        \\
        \\    fn defaultLessThan(comptime Elem: type, a: Elem, b: Elem) bool {{
        \\        if (comptime @typeInfo(Elem) == .@"struct") {{
        \\            if (@hasDecl(Elem, "lt")) {{
        \\                const fn_info = @typeInfo(@TypeOf(Elem.lt)).@"fn";
        \\                const p1_is_ptr = fn_info.param_types.len >= 2 and (if (fn_info.param_types[1]) |pt| @typeInfo(pt) == .pointer else false);
        \\                if (comptime p1_is_ptr) return a.lt(&b);
        \\                return a.lt(b);
        \\            }}
        \\            if (@hasField(Elem, "items") and @typeInfo(@FieldType(Elem, "items")) == .pointer) {{
        \\                const Ch = @typeInfo(@FieldType(Elem, "items")).pointer.child;
        \\                return {0s}.mem.order(Ch, a.items, b.items) == .lt;
        \\            }}
        \\            if (@hasField(Elem, "first") and @hasField(Elem, "second")) {{
        \\                if (defaultLessThan(@TypeOf(a.first), a.first, b.first)) return true;
        \\                if (defaultLessThan(@TypeOf(a.first), b.first, a.first)) return false;
        \\                return defaultLessThan(@TypeOf(a.second), a.second, b.second);
        \\            }}
        \\            return false;
        \\        }}
        \\        return a < b;
        \\    }}
        \\
        \\    pub fn sortSlice(v: anytype, lo: usize, hi: usize) void {{
        \\        const Elem = @typeInfo(@TypeOf(v.items)).pointer.child;
        \\        {0s}.mem.sort(Elem, v.items[lo..hi], {{}}, struct {{
        \\            fn lt(_: void, a: Elem, b: Elem) bool {{
        \\                return defaultLessThan(Elem, a, b);
        \\            }}
        \\        }}.lt);
        \\    }}
        \\
        \\    pub fn sort(v: anytype) void {{
        \\        sortSlice(v, 0, v.items.len);
        \\    }}
        \\
        \\    pub fn sortSliceDesc(v: anytype, lo: usize, hi: usize) void {{
        \\        const Elem = @typeInfo(@TypeOf(v.items)).pointer.child;
        \\        {0s}.mem.sort(Elem, v.items[lo..hi], {{}}, struct {{
        \\            fn lt(_: void, a: Elem, b: Elem) bool {{
        \\                return defaultLessThan(Elem, b, a);
        \\            }}
        \\        }}.lt);
        \\    }}
        \\
        \\    pub fn sortDesc(v: anytype) void {{
        \\        sortSliceDesc(v, 0, v.items.len);
        \\    }}
        \\
        \\    pub fn sortSliceWith(v: anytype, lo: usize, hi: usize, comp: anytype) void {{
        \\        const Elem = @typeInfo(@TypeOf(v.items)).pointer.child;
        \\        const C = @TypeOf(comp);
        \\        if (comptime C == @TypeOf(undefined) or C == @TypeOf(.{{}})) {{
        \\            sortSlice(v, lo, hi);
        \\            return;
        \\        }}
        \\        if (comptime @typeInfo(C) == .@"fn") {{
        \\            // Free function comparator (`fn(a, b) bool`, which has `@sizeOf == 0` in Zig):
        \\            // inspect `param_types[0]` so `const T&` (`*const T`) vs `T` by-value both work!
        \\            const fn_info = @typeInfo(C).@"fn";
        \\            const p0_is_ptr = fn_info.param_types.len >= 1 and (if (fn_info.param_types[0]) |pt| @typeInfo(pt) == .pointer and @typeInfo(pt).pointer.size == .one and @typeInfo(pt).pointer.child == Elem else false);
        \\            const p0_is_mut = fn_info.param_types.len >= 1 and (if (fn_info.param_types[0]) |pt| @typeInfo(pt) == .pointer and @typeInfo(pt).pointer.size == .one and @typeInfo(pt).pointer.child == Elem and !@typeInfo(pt).pointer.attrs.@"const" else false);
        \\            const fn_ptr: *const C = &comp;
        \\            {0s}.mem.sort(Elem, v.items[lo..hi], fn_ptr, struct {{
        \\                fn lt(f: *const C, a: Elem, b: Elem) bool {{
        \\                    if (comptime p0_is_mut) {{
        \\                        var am = a;
        \\                        var bm = b;
        \\                        return f(&am, &bm);
        \\                    }}
        \\                    if (comptime p0_is_ptr) return f(&a, &b);
        \\                    return f(a, b);
        \\                }}
        \\            }}.lt);
        \\            return;
        \\        }}
        \\        if (comptime @sizeOf(C) == 0) {{
        \\            // Zero-sized stateless functor (e.g. `struct DescCmp {{}}`): pass `void`
        \\            // context so Zig's `std.sort.insertion` never sees a comptime-only field.
        \\            {0s}.mem.sort(Elem, v.items[lo..hi], {{}}, struct {{
        \\                fn lt(_: void, a: Elem, b: Elem) bool {{
        \\                    if (comptime @typeInfo(C) == .@"struct" and @hasDecl(C, "call")) {{
        \\                        const fn_info = @typeInfo(@TypeOf(C.call)).@"fn";
        \\                        const self_is_mut = fn_info.param_types.len >= 1 and (if (fn_info.param_types[0]) |pt| @typeInfo(pt) == .pointer and !@typeInfo(pt).pointer.attrs.@"const" else false);
        \\                        const p1_is_ptr = fn_info.param_types.len >= 2 and (if (fn_info.param_types[1]) |pt| @typeInfo(pt) == .pointer and @typeInfo(pt).pointer.size == .one and @typeInfo(pt).pointer.child == Elem else false);
        \\                        const p1_is_mut = fn_info.param_types.len >= 2 and (if (fn_info.param_types[1]) |pt| @typeInfo(pt) == .pointer and @typeInfo(pt).pointer.size == .one and @typeInfo(pt).pointer.child == Elem and !@typeInfo(pt).pointer.attrs.@"const" else false);
        \\                        if (comptime self_is_mut) {{
        \\                            var c: C = undefined;
        \\                            if (comptime p1_is_mut) {{
        \\                                var am = a;
        \\                                var bm = b;
        \\                                return c.call(&am, &bm);
        \\                            }}
        \\                            if (comptime p1_is_ptr) return c.call(&a, &b);
        \\                            return c.call(a, b);
        \\                        }}
        \\                        const c: C = undefined;
        \\                        if (comptime p1_is_mut) {{
        \\                            var am = a;
        \\                            var bm = b;
        \\                            return c.call(&am, &bm);
        \\                        }}
        \\                        if (comptime p1_is_ptr) return c.call(&a, &b);
        \\                        return c.call(a, b);
        \\                    }}
        \\                    return defaultLessThan(Elem, a, b);
        \\                }}
        \\            }}.lt);
        \\            return;
        \\        }}
        \\        {0s}.mem.sort(Elem, v.items[lo..hi], &comp, struct {{
        \\            fn lt(cp: *const C, a: Elem, b: Elem) bool {{
        \\                if (comptime @typeInfo(C) == .@"struct" and @hasDecl(C, "call")) {{
        \\                    const fn_info = @typeInfo(@TypeOf(C.call)).@"fn";
        \\                    const self_is_mut = fn_info.param_types.len >= 1 and (if (fn_info.param_types[0]) |pt| @typeInfo(pt) == .pointer and !@typeInfo(pt).pointer.attrs.@"const" else false);
        \\                    const p1_is_ptr = fn_info.param_types.len >= 2 and (if (fn_info.param_types[1]) |pt| @typeInfo(pt) == .pointer and @typeInfo(pt).pointer.size == .one and @typeInfo(pt).pointer.child == Elem else false);
        \\                    const p1_is_mut = fn_info.param_types.len >= 2 and (if (fn_info.param_types[1]) |pt| @typeInfo(pt) == .pointer and @typeInfo(pt).pointer.size == .one and @typeInfo(pt).pointer.child == Elem and !@typeInfo(pt).pointer.attrs.@"const" else false);
        \\                    if (comptime self_is_mut) {{
        \\                        var c = cp.*;
        \\                        if (comptime p1_is_mut) {{
        \\                            var am = a;
        \\                            var bm = b;
        \\                            return c.call(&am, &bm);
        \\                        }}
        \\                        if (comptime p1_is_ptr) return c.call(&a, &b);
        \\                        return c.call(a, b);
        \\                    }}
        \\                    const c = cp.*;
        \\                    if (comptime p1_is_mut) {{
        \\                        var am = a;
        \\                        var bm = b;
        \\                        return c.call(&am, &bm);
        \\                    }}
        \\                    if (comptime p1_is_ptr) return c.call(&a, &b);
        \\                    return c.call(a, b);
        \\                }}
        \\                const c = cp.*;
        \\                if (comptime @typeInfo(C) == .pointer and @typeInfo(@typeInfo(C).pointer.child) == .@"fn") {{
        \\                    const fn_info = @typeInfo(@typeInfo(C).pointer.child).@"fn";
        \\                    const p0_is_ptr = fn_info.param_types.len >= 1 and (if (fn_info.param_types[0]) |pt| @typeInfo(pt) == .pointer and @typeInfo(pt).pointer.size == .one and @typeInfo(pt).pointer.child == Elem else false);
        \\                    const p0_is_mut = fn_info.param_types.len >= 1 and (if (fn_info.param_types[0]) |pt| @typeInfo(pt) == .pointer and @typeInfo(pt).pointer.size == .one and @typeInfo(pt).pointer.child == Elem and !@typeInfo(pt).pointer.attrs.@"const" else false);
        \\                    if (comptime p0_is_mut) {{
        \\                        var am = a;
        \\                        var bm = b;
        \\                        return c(&am, &bm);
        \\                    }}
        \\                    if (comptime p0_is_ptr) return c(&a, &b);
        \\                    return c(a, b);
        \\                }}
        \\                if (comptime @typeInfo(C) == .optional and @typeInfo(@typeInfo(C).optional.child) == .pointer and @typeInfo(@typeInfo(@typeInfo(C).optional.child).pointer.child) == .@"fn") {{
        \\                    const fn_info = @typeInfo(@typeInfo(@typeInfo(C).optional.child).pointer.child).@"fn";
        \\                    const p0_is_ptr = fn_info.param_types.len >= 1 and (if (fn_info.param_types[0]) |pt| @typeInfo(pt) == .pointer and @typeInfo(pt).pointer.size == .one and @typeInfo(pt).pointer.child == Elem else false);
        \\                    const p0_is_mut = fn_info.param_types.len >= 1 and (if (fn_info.param_types[0]) |pt| @typeInfo(pt) == .pointer and @typeInfo(pt).pointer.size == .one and @typeInfo(pt).pointer.child == Elem and !@typeInfo(pt).pointer.attrs.@"const" else false);
        \\                    if (comptime p0_is_mut) {{
        \\                        var am = a;
        \\                        var bm = b;
        \\                        return c.?(&am, &bm);
        \\                    }}
        \\                    if (comptime p0_is_ptr) return c.?(&a, &b);
        \\                    return c.?(a, b);
        \\                }}
        \\                return defaultLessThan(Elem, a, b);
        \\            }}
        \\        }}.lt);
        \\    }}
        \\
        \\    pub fn sortWith(v: anytype, comp: anytype) void {{
        \\        sortSliceWith(v, 0, v.items.len, comp);
        \\    }}
        \\}};
        \\
        \\
    , .{self.std_alias});
    try dst.appendSlice(self.arena, s);
}

/// Lazily emits `ZestMt19937`, lifting C++ `std::mt19937` / `std::mt19937_64`
/// onto Zig's `std.Random.DefaultPrng` with default-seed initialization (`5489`),
/// modulo-2^64 signed/unsigned seed conversion (`toSeed`), `seed(s)`, and `call() usize`.
pub fn emitMt19937Helper(self: *CppTranslator, dst: *std.ArrayList(u8)) !void {
    const s = self.std_alias;
    const helper = try self.arena.print(
        \\const ZestMt19937 = struct {{
        \\    prng: {s}.Random.DefaultPrng = {s}.Random.DefaultPrng.init(5489),
        \\
        \\    const Self = @This();
        \\
        \\    fn toSeed(seed_val: anytype) u64 {{
        \\        const T = @TypeOf(seed_val);
        \\        return switch (@typeInfo(T)) {{
        \\            .int => |ii| if (ii.signedness == .signed)
        \\                @as(u64, @bitCast(@as(i64, if (ii.bits <= 64) @intCast(seed_val) else @truncate(seed_val))))
        \\            else if (ii.bits <= 64)
        \\                @as(u64, @intCast(seed_val))
        \\            else
        \\                @as(u64, @truncate(seed_val)),
        \\            .comptime_int => if (seed_val < 0)
        \\                @as(u64, @bitCast(@as(i64, @intCast(seed_val))))
        \\            else
        \\                @as(u64, @truncate(@as(u128, seed_val))),
        \\            else => @as(u64, @intCast(seed_val)),
        \\        }};
        \\    }}
        \\
        \\    pub fn init(seed_val: anytype) Self {{
        \\        return .{{ .prng = {s}.Random.DefaultPrng.init(toSeed(seed_val)) }};
        \\    }}
        \\
        \\    pub fn seed(self: *Self, seed_val: anytype) void {{
        \\        self.prng = {s}.Random.DefaultPrng.init(toSeed(seed_val));
        \\    }}
        \\
        \\    pub fn call(self: *Self) usize {{
        \\        return @as(usize, self.prng.random().int(u32));
        \\    }}
        \\}};
        \\
        \\
    , .{ s, s, s, s });
    try dst.appendSlice(self.arena, helper);
}

/// Lazily emits `zestDefaultInit(comptime T: type) T`, safely value-initializing
/// any Zig type (including structs holding `std.ArrayListUnmanaged`, nested 0-arg
/// `init()` structs, non-zero enums, sentinel slices, arrays, and tuples) where
/// `std.mem.zeroes` would fail to compile.
pub fn emitDefaultInitHelper(self: *CppTranslator, dst: *std.ArrayList(u8)) !void {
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
pub fn emitStringHelper(self: *CppTranslator, dst: *std.ArrayList(u8)) !void {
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
        \\                        else => if (@typeInfo(p.child) == .@"struct" and @hasField(p.child, "items")) val.items else if (@typeInfo(p.child) == .@"struct" and @hasDecl(p.child, "c_str")) asSlice(val.c_str()) else if (@typeInfo(p.child) == .@"struct") &.{{}} else @compileError("expected string source"),
        \\                    }},
        \\                    .many, .c => blk: {{
        \\                        if (p.size == .c and val == null) break :blk &.{{}};
        \\                        break :blk if (p.sentinel_ptr != null) {s}.mem.span(val) else {s}.mem.sliceTo(val, 0);
        \\                    }},
        \\                }},
        \\                .@"struct" => if (@hasField(T, "items")) val.items else if (@hasDecl(T, "c_str")) asSlice(val.c_str()) else &.{{}},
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
        \\
        \\        pub fn find(buf: anytype, needle: anytype, start_pos: usize) usize {{
        \\            const hay = asSlice(buf);
        \\            if (start_pos > hay.len) return {s}.math.maxInt(usize);
        \\            const N = @TypeOf(needle);
        \\            if (comptime @typeInfo(N) == .int or @typeInfo(N) == .comptime_int) {{
        \\                // C++ `basic_string::find(CharT ch, ...)` converts signed/wider integer
        \\                // arguments modulo 2^N (e.g. `signed char(-1)` -> `u8(0xff)`).
        \\                const ch: Elem = if (comptime @typeInfo(N) == .comptime_int)
        \\                    @as(Elem, @truncate(@as(@Int(@typeInfo(Elem).int.signedness, 64), @bitCast(@as(i64, needle)))))
        \\                else if (comptime @bitSizeOf(N) <= @bitSizeOf(Elem))
        \\                    @bitCast(@as(@Int(@typeInfo(N).int.signedness, @bitSizeOf(Elem)), needle))
        \\                else
        \\                    @truncate(@as(@Int(@typeInfo(Elem).int.signedness, @bitSizeOf(N)), @bitCast(needle)));
        \\                return if ({s}.mem.findScalarPos(Elem, hay, start_pos, ch)) |idx| idx else {s}.math.maxInt(usize);
        \\            }}
        \\            const ndl = asSlice(needle);
        \\            return if ({s}.mem.findPos(Elem, hay, start_pos, ndl)) |idx| idx else {s}.math.maxInt(usize);
        \\        }}
        \\
        \\        pub fn toString(val: anytype) List {{
        \\            if (comptime Elem == u8) {{
        \\                var tmp: [64]u8 = undefined;
        \\                const formatted = {s}.fmt.bufPrint(&tmp, "{{d}}", .{{val}}) catch "";
        \\                return fromSlice(formatted);
        \\            }}
        \\            return .empty;
        \\        }}
        \\    }};
        \\}}
        \\
    , .{ s, s, s, s, s, s, s, s, s, s, s, s, s, s, s, s, s, s, s, s, s, s, s, s, s });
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
pub fn emitGmockHelper(self: *CppTranslator, dst: *std.ArrayList(u8)) !void {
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
