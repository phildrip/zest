//! Shared AIR, Type, stdlib, and diagnostic helpers for Zest safety passes.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Air = @import("Air.zig");
const InternPool = @import("InternPool.zig");
const Type = @import("Type.zig");
const Value = @import("Value.zig");
const Zcu = @import("Zcu.zig");

/// Secondary diagnostic note attached to a Zest safety error.
pub const Note = struct {
    src_loc: Zcu.LazySrcLoc,
    msg: []const u8,
};

/// Debug statement line/column captured during AIR traversal.
pub const DbgPos = struct {
    line: u32,
    column: u32,
};

/// Debug source location recorded during AIR traversal for lazy `LazySrcLoc` resolution.
pub const DbgLoc = struct {
    nav: InternPool.Nav.Index,
    line: u32,
    column: u32,
    has_dbg: bool,
};

/// Builds a `DbgLoc` from `nav` and an optional `DbgPos`.
pub fn makeDbgLoc(nav: InternPool.Nav.Index, dbg: ?DbgPos) DbgLoc {
    return if (dbg) |d| .{
        .nav = nav,
        .line = d.line,
        .column = d.column,
        .has_dbg = true,
    } else .{
        .nav = nav,
        .line = 0,
        .column = 0,
        .has_dbg = false,
    };
}

/// Resolves a `DbgLoc` to a `Zcu.LazySrcLoc`, falling back to `navSrcLoc` when unavailable.
pub fn resolveLoc(zcu: *Zcu, loc: DbgLoc) Zcu.LazySrcLoc {
    if (!loc.has_dbg) return zcu.navSrcLoc(loc.nav);
    const ip = &zcu.intern_pool;
    const nav_obj = ip.getNav(loc.nav);
    const tracked = nav_obj.srcInst(ip);
    const resolved = tracked.resolveFull(ip) orelse return zcu.navSrcLoc(loc.nav);
    const file = zcu.fileByIndex(resolved.file);
    const source = file.getSource(zcu) catch return zcu.navSrcLoc(loc.nav);
    const target_line = zcu.navSrcLine(loc.nav) + loc.line;
    var byte_off: usize = 0;
    var line_num: u32 = 0;
    while (line_num < target_line and byte_off < source.len) : (byte_off += 1) {
        if (source[byte_off] == '\n') line_num += 1;
    }
    byte_off += loc.column;
    if (byte_off >= source.len) return zcu.navSrcLoc(loc.nav);
    return .{
        .baseline = .{ .inst = tracked, .node = .main },
        .offset = .{ .byte_abs = @intCast(byte_off) },
    };
}

fn createErrorMsg(
    zcu: *Zcu,
    src_loc: Zcu.LazySrcLoc,
    note: ?Note,
    comptime format: []const u8,
    args: anytype,
) Allocator.Error!*Zcu.ErrorMsg {
    const gpa = zcu.gpa;
    const err_msg = try Zcu.ErrorMsg.create(gpa, src_loc, format, args);
    errdefer err_msg.destroy(gpa);

    if (note) |n| {
        try zcu.errNote(n.src_loc, err_msg, "{s}", .{n.msg});
    }
    return err_msg;
}

/// Emits a primary diagnostic (and optional secondary note) for `anal_unit` into
/// `zcu.failed_analysis` and returns `error.AlreadyReported`.
pub fn reportError(
    zcu: *Zcu,
    anal_unit: InternPool.AnalUnit,
    src_loc: Zcu.LazySrcLoc,
    note: ?Note,
    comptime format: []const u8,
    args: anytype,
) Zcu.SemaError {
    std.debug.assert(!zcu.transitive_failed_analysis.contains(anal_unit));

    const gpa = zcu.gpa;
    if (zcu.failed_analysis.contains(anal_unit)) return error.AlreadyReported;

    const err_msg = try createErrorMsg(zcu, src_loc, note, format, args);
    err_msg.reference_trace_root = anal_unit.toOptional();

    zcu.failed_analysis.putNoClobber(gpa, anal_unit, err_msg) catch |err| {
        err_msg.destroy(gpa);
        return err;
    };
    return error.AlreadyReported;
}

/// Returns true if `ty` is `.none`, `.generic_poison_type`, or `.undef`.
pub fn isPoisonOrNone(ty: Type) bool {
    const raw = ty.toIntern();
    return raw == .none or raw == .generic_poison_type or raw == .undef;
}

/// Unwraps nested optional and error union wrappers, stopping on poison/none types.
pub fn unwrapOptAndErr(ty: Type, zcu: *const Zcu) Type {
    var cur = ty;
    while (!isPoisonOrNone(cur)) {
        switch (cur.zigTypeTag(zcu)) {
            .optional => cur = cur.optionalChild(zcu),
            .error_union => cur = cur.errorUnionPayload(zcu),
            else => return cur,
        }
    }
    return cur;
}

/// Returns true if `st` is non-packed, has layout, and all field types are resolved.
pub fn structFieldsAreResolved(st: InternPool.LoadedStructType, ip: *const InternPool) bool {
    if (!st.want_layout or st.layout == .@"packed") return false;
    for (st.field_types.get(ip)) |fty_ip| {
        if (fty_ip == .none) return false;
    }
    return true;
}

/// Returns true if `un` is non-packed, has layout, and all field types are resolved.
pub fn unionFieldsAreResolved(un: InternPool.LoadedUnionType, ip: *const InternPool) bool {
    if (!un.want_layout or un.layout == .@"packed") return false;
    for (un.field_types.get(ip)) |fty_ip| {
        if (fty_ip == .none) return false;
    }
    return true;
}

/// Matches `fqn` against `prefix` at the start or immediately after a `.` separator.
pub fn fqnMatchesPrefix(fqn: []const u8, prefix: []const u8) bool {
    return std.mem.startsWith(u8, fqn, prefix) or
        (fqn.len > prefix.len and blk: {
            if (std.mem.indexOf(u8, fqn, prefix)) |idx| {
                break :blk idx > 0 and fqn[idx - 1] == '.';
            }
            break :blk false;
        });
}

/// Returns the fully-qualified name of `ty` if it is a concrete struct type.
pub fn structFqn(ty: Type, zcu: *const Zcu) ?[]const u8 {
    if (isPoisonOrNone(ty)) return null;
    const ip = &zcu.intern_pool;
    if (ip.indexToKey(ty.toIntern()) != .struct_type) return null;
    return ip.loadStructType(ty.toIntern()).fqn.toSlice(ip);
}

/// Returns true if `ty` is a struct whose FQN equals `suffix` or ends with `.{suffix}`.
pub fn isStructNamed(ty: Type, zcu: *const Zcu, suffix: []const u8) bool {
    const fqn = structFqn(ty, zcu) orelse return false;
    return std.mem.eql(u8, fqn, suffix) or
        (fqn.len > suffix.len and fqn[fqn.len - suffix.len - 1] == '.' and std.mem.endsWith(u8, fqn, suffix));
}

/// Returns true if `ty` is a struct type defined in the `std` module.
pub fn isTypeInStdMod(ty: Type, zcu: *const Zcu) bool {
    const u = unwrapOptAndErr(ty, zcu);
    if (isPoisonOrNone(u)) return false;
    const ip = &zcu.intern_pool;
    if (ip.indexToKey(u.toIntern()) != .struct_type) return false;
    const st = ip.loadStructType(u.toIntern());
    const ns = @constCast(zcu).namespacePtr(st.namespace);
    return zcu.fileByIndex(ns.file_scope).mod == zcu.std_mod;
}

/// Returns true if `ty` is `std.mem.Allocator`.
pub fn isMemAllocatorType(ty: Type, zcu: *const Zcu) bool {
    return isTypeInStdMod(ty, zcu) and isStructNamed(ty, zcu, "mem.Allocator");
}

/// Returns true if `ty` is `std.heap.ArenaAllocator`.
pub fn isArenaAllocatorType(ty: Type, zcu: *const Zcu) bool {
    return isTypeInStdMod(ty, zcu) and isStructNamed(ty, zcu, "heap.ArenaAllocator");
}

/// Returns true if `ty` is `std.heap.FixedBufferAllocator`.
pub fn isFixedBufferAllocatorType(ty: Type, zcu: *const Zcu) bool {
    return isTypeInStdMod(ty, zcu) and isStructNamed(ty, zcu, "heap.FixedBufferAllocator");
}

/// Returns true if `ty` is `std.builtin.StackTrace` or `std.debug.StackTrace`.
pub fn isStdStackTraceType(ty: Type, zcu: *const Zcu) bool {
    return isTypeInStdMod(ty, zcu) and isStructNamed(ty, zcu, "StackTrace");
}

/// Returns true if `ty` is `std.atomic.Value(...)`.
pub fn isStdAtomicValue(ty: Type, zcu: *const Zcu) bool {
    if (!isTypeInStdMod(ty, zcu)) return false;
    const fqn = structFqn(ty, zcu) orelse return false;
    return fqnMatchesPrefix(fqn, "atomic.Value(");
}

/// Returns true if `ty` is `std.zest.Scope`.
pub fn isStdZestScope(ty: Type, zcu: *const Zcu) bool {
    if (!isTypeInStdMod(ty, zcu)) return false;
    return isStructNamed(ty, zcu, "zest.Scope");
}

/// Returns true if `ty` (unwrapping optionals/error unions) is a non-fn, non-opaque pointer/slice.
pub fn isTypedPtrOrSlice(ty: Type, zcu: *const Zcu) bool {
    const u = unwrapOptAndErr(ty, zcu);
    if (isPoisonOrNone(u)) return false;
    if (u.zigTypeTag(zcu) != .pointer) return false;
    const child = u.childType(zcu);
    if (isPoisonOrNone(child)) return false;
    const ctag = child.zigTypeTag(zcu);
    return ctag != .@"fn" and ctag != .@"opaque";
}

/// Returns true if `ty` (unwrapping optionals/error unions) is a mutable pointer or slice.
pub fn isMutablePtrOrSlice(ty: Type, zcu: *const Zcu) bool {
    const u = unwrapOptAndErr(ty, zcu);
    if (isPoisonOrNone(u)) return false;
    if (u.zigTypeTag(zcu) != .pointer) return false;
    return u.ptrIsMutable(zcu);
}

/// Configuration for `typeCanContainPtrOrSlice`.
pub const PtrContainOptions = struct {
    allow_opaque: bool = false,
    max_depth: u8 = 8,
    unknown_fallback: bool = true,
};

/// Returns true if `ty` is or recursively contains a pointer or slice.
pub fn typeCanContainPtrOrSlice(ty: Type, zcu: *const Zcu, depth: u8, opts: PtrContainOptions) bool {
    if (depth >= opts.max_depth) return opts.unknown_fallback;
    const u = unwrapOptAndErr(ty, zcu);
    if (isPoisonOrNone(u)) return false;
    const ip = &zcu.intern_pool;
    switch (u.zigTypeTag(zcu)) {
        .pointer => {
            const child = u.childType(zcu);
            if (isPoisonOrNone(child)) return true;
            const ctag = child.zigTypeTag(zcu);
            return ctag != .@"fn" and (opts.allow_opaque or ctag != .@"opaque");
        },
        .array, .vector => return typeCanContainPtrOrSlice(u.childType(zcu), zcu, depth + 1, opts),
        .@"struct" => {
            if (u.isTuple(zcu)) {
                const tuple = ip.indexToKey(u.toIntern()).tuple_type;
                for (tuple.types.get(ip)) |fty_ip| {
                    if (typeCanContainPtrOrSlice(.fromInterned(fty_ip), zcu, depth + 1, opts)) return true;
                }
                return false;
            }
            const st = ip.loadStructType(u.toIntern());
            if (st.layout == .@"packed") return false;
            if (!structFieldsAreResolved(st, ip)) return opts.unknown_fallback;
            for (st.field_types.get(ip)) |fty_ip| {
                if (typeCanContainPtrOrSlice(.fromInterned(fty_ip), zcu, depth + 1, opts)) return true;
            }
            return false;
        },
        .@"union" => {
            const un = ip.loadUnionType(u.toIntern());
            if (un.layout == .@"packed") return false;
            if (!unionFieldsAreResolved(un, ip)) return opts.unknown_fallback;
            for (un.field_types.get(ip)) |fty_ip| {
                if (typeCanContainPtrOrSlice(.fromInterned(fty_ip), zcu, depth + 1, opts)) return true;
            }
            return false;
        },
        else => return false,
    }
}

/// Returns true if `ty` can reach a mutable pointer or slice (including through const pointers).
pub fn typeCanContainMutablePtrOrSlice(ty: Type, zcu: *const Zcu) bool {
    return typeCanContainMutablePtrOrSliceDepth(ty, zcu, 0);
}

/// Depth-bounded worker for `typeCanContainMutablePtrOrSlice`.
pub fn typeCanContainMutablePtrOrSliceDepth(ty: Type, zcu: *const Zcu, depth: u8) bool {
    const u = unwrapOptAndErr(ty, zcu);
    if (isPoisonOrNone(u)) return false;
    if (depth >= 32) return true;
    const ip = &zcu.intern_pool;
    return switch (u.zigTypeTag(zcu)) {
        .pointer => {
            const child = u.childType(zcu);
            if (isPoisonOrNone(child)) return u.ptrIsMutable(zcu);
            if (child.zigTypeTag(zcu) == .@"fn") return false;
            if (u.ptrIsMutable(zcu)) return true;
            return typeCanContainMutablePtrOrSliceDepth(child, zcu, depth + 1);
        },
        .array, .vector => typeCanContainMutablePtrOrSliceDepth(u.childType(zcu), zcu, depth + 1),
        .@"struct" => {
            if (u.isTuple(zcu)) {
                const tuple = ip.indexToKey(u.toIntern()).tuple_type;
                for (tuple.types.get(ip)) |fty_ip| {
                    if (typeCanContainMutablePtrOrSliceDepth(.fromInterned(fty_ip), zcu, depth + 1)) return true;
                }
                return false;
            }
            const st = ip.loadStructType(u.toIntern());
            if (st.layout == .@"packed") return false;
            if (!structFieldsAreResolved(st, ip)) return true;
            for (st.field_types.get(ip)) |fty_ip| {
                if (typeCanContainMutablePtrOrSliceDepth(.fromInterned(fty_ip), zcu, depth + 1)) return true;
            }
            return false;
        },
        .@"union" => {
            const un = ip.loadUnionType(u.toIntern());
            if (un.layout == .@"packed") return false;
            if (!unionFieldsAreResolved(un, ip)) return true;
            for (un.field_types.get(ip)) |fty_ip| {
                if (typeCanContainMutablePtrOrSliceDepth(.fromInterned(fty_ip), zcu, depth + 1)) return true;
            }
            return false;
        },
        else => false,
    };
}

/// Returns the aggregate field/element count of `ty` (unwrapping optionals/error unions),
/// or `fallback` when `ty` is poison/none, non-aggregate, or lacks resolved layout.
pub fn aggTypeArity(zcu: *const Zcu, ty: Type, fallback: usize) usize {
    const u = unwrapOptAndErr(ty, zcu);
    if (isPoisonOrNone(u)) return fallback;
    const ip = &zcu.intern_pool;
    return switch (u.zigTypeTag(zcu)) {
        .@"struct" => blk: {
            if (u.isTuple(zcu)) {
                break :blk ip.indexToKey(u.toIntern()).tuple_type.types.len;
            }
            const st = ip.loadStructType(u.toIntern());
            if (!st.want_layout) break :blk fallback;
            break :blk st.field_types.len;
        },
        .array, .vector => std.math.cast(usize, u.arrayLen(zcu)) orelse fallback,
        .@"union" => 1,
        else => fallback,
    };
}

/// Resolves an InternPool function index to its underlying `Nav.Index`, unwrapping generic owners.
pub fn resolveFuncOrigNav(zcu: *const Zcu, func_index: InternPool.Index) InternPool.Nav.Index {
    const ip = &zcu.intern_pool;
    const f = zcu.funcInfo(func_index);
    if (f.generic_owner != .none) return ip.funcDeclInfo(f.generic_owner).owner_nav;
    return f.owner_nav;
}

/// Resolves a direct AIR callee reference to its underlying `Nav.Index`, unwrapping generic owners.
pub fn resolveOrigCalleeNav(zcu: *const Zcu, callee: Air.Inst.Ref) ?InternPool.Nav.Index {
    const ip = &zcu.intern_pool;
    const ip_idx = callee.toInterned() orelse return null;
    const nav = Value.fromInterned(ip_idx).pointerNav(zcu) orelse return null;
    const nav_obj = ip.getNav(nav);
    if (nav_obj.resolved) |r| {
        if (r.value != .none and ip.indexToKey(r.value) == .func) {
            const f = ip.indexToKey(r.value).func;
            if (f.generic_owner != .none) return ip.funcDeclInfo(f.generic_owner).owner_nav;
        }
    }
    return nav;
}

/// Returns true if `nav` is declared inside the `std` module.
pub fn isStdModNav(zcu: *Zcu, nav: InternPool.Nav.Index) bool {
    return zcu.fileByIndex(zcu.navFileScopeIndex(nav)).mod == zcu.std_mod;
}

/// Configuration for `isStdZestStructType`.
pub const StdZestStructOptions = struct {
    unwrap_opt_err: bool = true,
    require_layout: bool = false,
};

/// Returns true if `ty` is a struct in `std` whose FQN matches `prefix`.
pub fn isStdZestStructType(ty: Type, zcu: *Zcu, prefix: []const u8, opts: StdZestStructOptions) bool {
    const u = if (opts.unwrap_opt_err) unwrapOptAndErr(ty, zcu) else ty;
    if (isPoisonOrNone(u)) return false;
    const ip = &zcu.intern_pool;
    if (ip.indexToKey(u.toIntern()) != .struct_type) return false;
    const st = ip.loadStructType(u.toIntern());
    if (opts.require_layout and !st.want_layout) return false;
    const ns = u.getNamespace(zcu).unwrap() orelse return false;
    if (zcu.namespacePtr(ns).fileScope(zcu).mod != zcu.std_mod) return false;
    return fqnMatchesPrefix(st.fqn.toSlice(ip), prefix);
}

/// Returns true if `ty` is `std.zest.OutSlice(...)`.
pub fn isOutSliceStructType(ty: Type, zcu: *Zcu, opts: StdZestStructOptions) bool {
    return isStdZestStructType(ty, zcu, "zest.OutSlice(", opts);
}

/// Returns true if `ty` is `std.zest.BoundedArray(...)`.
pub fn isBoundedArrayStructType(ty: Type, zcu: *Zcu, opts: StdZestStructOptions) bool {
    return isStdZestStructType(ty, zcu, "zest.BoundedArray(", opts);
}

/// Returns true if `ty` is `std.zest.Mutex(...)`.
pub fn isStdZestMutex(ty: Type, zcu: *Zcu, opts: StdZestStructOptions) bool {
    return isStdZestStructType(ty, zcu, "zest.Mutex(", opts);
}

/// Returns true iff `ty` (recursing through pointers, optionals, error unions,
/// arrays, vectors, structs, tuples, and unions) is or may contain `std.zest.Scope`.
///
/// Fails closed (`true`) on `opaque` types, unresolved layouts, or depth > 16, while
/// explicitly excluding `std.mem.Allocator` (whose internal `*anyopaque` context cannot
/// spawn scoped threads capturing caller borrows).
///
/// Why: A Core Zest callee receiving `*std.zest.Scope` (or an aggregate containing one)
/// may spawn a worker thread on the caller's scope that captures another pointer argument
/// past the callee's return until `scope.waitAll()` / `scope.deinit()`. Such calls MUST NOT
/// have their pointer arguments marked `nocapture`.
pub fn typeCanContainScope(ty: Type, zcu: *Zcu, depth: u8) bool {
    if (depth > 16) return true;
    if (isPoisonOrNone(ty)) return false;
    const ip = &zcu.intern_pool;
    switch (ty.zigTypeTag(zcu)) {
        .@"opaque" => return true,
        .int,
        .float,
        .bool,
        .@"enum",
        .error_set,
        .void,
        .noreturn,
        .null,
        .undefined,
        .comptime_int,
        .comptime_float,
        .enum_literal,
        .type,
        => return false,
        .pointer => {
            const child = ty.childType(zcu);
            if (isPoisonOrNone(child)) return true;
            if (child.zigTypeTag(zcu) == .@"fn") return false;
            return typeCanContainScope(child, zcu, depth + 1);
        },
        .optional => return typeCanContainScope(ty.optionalChild(zcu), zcu, depth + 1),
        .error_union => return typeCanContainScope(ty.errorUnionPayload(zcu), zcu, depth + 1),
        .array, .vector => return typeCanContainScope(ty.childType(zcu), zcu, depth + 1),
        .@"struct" => {
            if (isStdZestScope(ty, zcu)) return true;
            if (isMemAllocatorType(ty, zcu)) return false;
            if (ty.isTuple(zcu)) {
                const tuple = ip.indexToKey(ty.toIntern()).tuple_type;
                for (tuple.types.get(ip)) |fty_ip| {
                    if (typeCanContainScope(.fromInterned(fty_ip), zcu, depth + 1)) return true;
                }
                return false;
            }
            const st = ip.loadStructType(ty.toIntern());
            if (st.layout == .@"packed") {
                if (!st.want_layout) return true;
                for (st.field_types.get(ip)) |fty_ip| {
                    if (fty_ip == .none) return true;
                    if (typeCanContainScope(.fromInterned(fty_ip), zcu, depth + 1)) return true;
                }
                return false;
            }
            if (!structFieldsAreResolved(st, ip)) return true;
            for (st.field_types.get(ip)) |fty_ip| {
                if (typeCanContainScope(.fromInterned(fty_ip), zcu, depth + 1)) return true;
            }
            return false;
        },
        .@"union" => {
            const un = ip.loadUnionType(ty.toIntern());
            if (un.layout == .@"packed") {
                if (!un.want_layout) return true;
                for (un.field_types.get(ip)) |fty_ip| {
                    if (fty_ip == .none) return true;
                    if (typeCanContainScope(.fromInterned(fty_ip), zcu, depth + 1)) return true;
                }
                return false;
            }
            if (!unionFieldsAreResolved(un, ip)) return true;
            for (un.field_types.get(ip)) |fty_ip| {
                if (typeCanContainScope(.fromInterned(fty_ip), zcu, depth + 1)) return true;
            }
            return false;
        },
        else => return true,
    }
}

/// Returns true iff `ty` (and every value-embedded field/element up to depth 16) is free
/// of `opaque` types, unresolved container layouts, and Core Zest interior-mutable
/// synchronization primitives (`std.atomic.Value` and `std.zest.Mutex`).
///
/// Why: Core Zest forbids `@constCast`, raw casts, and mutable globals except for
/// `std.atomic.Value` and `std.zest.Mutex`. Proving `isDeeplyInteriorImmutable` for a
/// pointee type `T` therefore guarantees that:
/// - `*const T` / `[]const T` pointee bytes are invariant across all stores and calls;
/// - `*T` / `[]T` exclusive borrows cannot alias mutable globals or spawn-shared sync objects.
pub fn isDeeplyInteriorImmutable(zcu: *Zcu, ty: Type, depth: u8) bool {
    if (depth > 16) return false;
    if (isPoisonOrNone(ty)) return false;
    const ip = &zcu.intern_pool;
    switch (ty.zigTypeTag(zcu)) {
        .@"opaque" => return false,
        .int,
        .float,
        .bool,
        .@"enum",
        .error_set,
        .void,
        .noreturn,
        .null,
        .undefined,
        .comptime_int,
        .comptime_float,
        .enum_literal,
        .type,
        => return true,
        .pointer => {
            // A pointer field stored inside `T` has its own pointee (which becomes a fresh
            // `BaseObj.unknown` on load); the pointer value bytes inside `*const T` itself
            // cannot be mutated through `*const T`.
            return true;
        },
        .optional => return isDeeplyInteriorImmutable(zcu, ty.optionalChild(zcu), depth + 1),
        .error_union => return isDeeplyInteriorImmutable(zcu, ty.errorUnionPayload(zcu), depth + 1),
        .array, .vector => return isDeeplyInteriorImmutable(zcu, ty.childType(zcu), depth + 1),
        .@"struct" => {
            if (isStdAtomicValue(ty, zcu)) return false;
            if (isStdZestMutex(ty, zcu, .{ .unwrap_opt_err = false })) return false;
            if (ty.isTuple(zcu)) {
                const tuple = ip.indexToKey(ty.toIntern()).tuple_type;
                for (tuple.types.get(ip)) |fty_ip| {
                    if (!isDeeplyInteriorImmutable(zcu, .fromInterned(fty_ip), depth + 1)) return false;
                }
                return true;
            }
            const st = ip.loadStructType(ty.toIntern());
            if (st.layout == .@"packed") {
                if (!st.want_layout) return false;
                for (st.field_types.get(ip)) |fty_ip| {
                    if (fty_ip == .none) return false;
                    if (!isDeeplyInteriorImmutable(zcu, .fromInterned(fty_ip), depth + 1)) return false;
                }
                return true;
            }
            if (!structFieldsAreResolved(st, ip)) return false;
            for (st.field_types.get(ip)) |fty_ip| {
                if (!isDeeplyInteriorImmutable(zcu, .fromInterned(fty_ip), depth + 1)) return false;
            }
            return true;
        },
        .@"union" => {
            const un = ip.loadUnionType(ty.toIntern());
            if (un.layout == .@"packed") {
                if (!un.want_layout) return false;
                for (un.field_types.get(ip)) |fty_ip| {
                    if (fty_ip == .none) return false;
                    if (!isDeeplyInteriorImmutable(zcu, .fromInterned(fty_ip), depth + 1)) return false;
                }
                return true;
            }
            if (!unionFieldsAreResolved(un, ip)) return false;
            for (un.field_types.get(ip)) |fty_ip| {
                if (!isDeeplyInteriorImmutable(zcu, .fromInterned(fty_ip), depth + 1)) return false;
            }
            return true;
        },
        else => return false,
    }
}

/// Returns true if `ty` (unwrapping optionals/error unions) is `std.MultiArrayList(T)`.
pub fn isMultiArrayListStruct(ty: Type, zcu: *Zcu) bool {
    const u = unwrapOptAndErr(ty, zcu);
    if (!isStdZestStructType(u, zcu, "multi_array_list.MultiArrayList(", .{ .unwrap_opt_err = false })) return false;
    const ip = &zcu.intern_pool;
    const fqn = ip.loadStructType(u.toIntern()).fqn.toSlice(ip);
    return std.mem.endsWith(u8, fqn, ")");
}

/// Returns true if `ty` (unwrapping optionals/error unions) is `std.ArrayList(...)`
/// (`array_list.Aligned(...)` or `array_list.AlignedManaged(...)`).
pub fn isArrayListStruct(ty: Type, zcu: *Zcu) bool {
    const u = unwrapOptAndErr(ty, zcu);
    if (!isStdZestStructType(u, zcu, "array_list.Aligned(", .{ .unwrap_opt_err = false }) and
        !isStdZestStructType(u, zcu, "array_list.AlignedManaged(", .{ .unwrap_opt_err = false }))
    {
        return false;
    }
    const ip = &zcu.intern_pool;
    const fqn = ip.loadStructType(u.toIntern()).fqn.toSlice(ip);
    return std.mem.endsWith(u8, fqn, ")");
}

/// Returns true if `ty` is `std.MultiArrayList(T).Slice`.
pub fn isMultiArrayListSliceStruct(ty: Type, zcu: *Zcu) bool {
    if (!isStdZestStructType(ty, zcu, "multi_array_list.MultiArrayList(", .{ .unwrap_opt_err = false })) return false;
    const ip = &zcu.intern_pool;
    const fqn = ip.loadStructType(ty.toIntern()).fqn.toSlice(ip);
    return std.mem.endsWith(u8, fqn, ").Slice");
}

/// Returns true if `ty` (unwrapping optionals/error unions) is `std.zest.Pool(...)`.
pub fn isPoolStruct(ty: Type, zcu: *Zcu) bool {
    const u = unwrapOptAndErr(ty, zcu);
    if (!isStdZestStructType(u, zcu, "zest.Pool(", .{ .unwrap_opt_err = false })) return false;
    const ip = &zcu.intern_pool;
    const fqn = ip.loadStructType(u.toIntern()).fqn.toSlice(ip);
    return std.mem.endsWith(u8, fqn, ")");
}

/// Returns true if `ty` (unwrapping optionals/error unions) is `std.hash_map.HashMap(...)`,
/// `std.hash_map.HashMapUnmanaged(...)`, `std.hash_map.Custom(...)`, or
/// `std.array_hash_map.Custom(...)`.
pub fn isHashMapStruct(ty: Type, zcu: *Zcu) bool {
    const u = unwrapOptAndErr(ty, zcu);
    if (!isStdZestStructType(u, zcu, "hash_map.HashMap(", .{ .unwrap_opt_err = false }) and
        !isStdZestStructType(u, zcu, "hash_map.HashMapUnmanaged(", .{ .unwrap_opt_err = false }) and
        !isStdZestStructType(u, zcu, "hash_map.Custom(", .{ .unwrap_opt_err = false }) and
        !isStdZestStructType(u, zcu, "array_hash_map.Custom(", .{ .unwrap_opt_err = false }))
    {
        return false;
    }
    const ip = &zcu.intern_pool;
    const fqn = ip.loadStructType(u.toIntern()).fqn.toSlice(ip);
    return std.mem.endsWith(u8, fqn, ")");
}

/// Returns true if `callee` is `std.zest.splitAt` or `std.zest.splitAtConst`.
pub fn isZestSplitAt(zcu: *Zcu, callee: Air.Inst.Ref) bool {
    const nav = resolveOrigCalleeNav(zcu, callee) orelse return false;
    if (!isStdModNav(zcu, nav)) return false;
    const ip = &zcu.intern_pool;
    const fqn = ip.getNav(nav).fqn.toSlice(ip);
    return std.mem.eql(u8, fqn, "zest.splitAt") or
        std.mem.endsWith(u8, fqn, ".zest.splitAt") or
        std.mem.eql(u8, fqn, "zest.splitAtConst") or
        std.mem.endsWith(u8, fqn, ".zest.splitAtConst");
}

/// Returns true if `nav` is a method declared on a Zest-handled std container
/// (`ArrayList`, `MultiArrayList`, `BoundedArray`, `OutSlice`, or `Pool`).
pub fn isHandledStdContainerNav(zcu: *Zcu, nav: InternPool.Nav.Index) bool {
    if (!isStdModNav(zcu, nav)) return false;
    const ip = &zcu.intern_pool;
    const fqn = ip.getNav(nav).fqn.toSlice(ip);
    return fqnMatchesPrefix(fqn, "array_list.Aligned(") or
        fqnMatchesPrefix(fqn, "array_list.AlignedManaged(") or
        fqnMatchesPrefix(fqn, "multi_array_list.MultiArrayList(") or
        fqnMatchesPrefix(fqn, "zest.BoundedArray(") or
        fqnMatchesPrefix(fqn, "zest.OutSlice(") or
        fqnMatchesPrefix(fqn, "zest.Pool(");
}

/// Classification of `std.zest.OutSlice` calls.
pub const OutSliceCallKind = enum {
    none,
    init,
    written,
    written_mut,
    mut_method,
};

/// Classifies a call targeting `std.zest.OutSlice`.
pub fn classifyOutSliceCall(
    zcu: *Zcu,
    air: *const Air,
    callee: Air.Inst.Ref,
    args: []const Air.Inst.Ref,
    ret_ty: Type,
) OutSliceCallKind {
    const nav = resolveOrigCalleeNav(zcu, callee) orelse return .none;
    return classifyOutSliceNav(zcu, air, nav, args, ret_ty);
}

/// Classifies a `Nav.Index` call targeting `std.zest.OutSlice`.
pub fn classifyOutSliceNav(
    zcu: *Zcu,
    air: *const Air,
    nav: InternPool.Nav.Index,
    args: []const Air.Inst.Ref,
    ret_ty: Type,
) OutSliceCallKind {
    if (!isStdModNav(zcu, nav)) return .none;
    const ip = &zcu.intern_pool;
    const name = ip.getNav(nav).name.toSlice(ip);
    if (std.mem.eql(u8, name, "init") and args.len >= 1 and isOutSliceStructType(ret_ty, zcu, .{})) {
        return .init;
    }
    if (args.len >= 1) {
        const recv_ty = unwrapOptAndErr(air.typeOf(args[0], ip), zcu);
        if (!isPoisonOrNone(recv_ty) and recv_ty.zigTypeTag(zcu) == .pointer and
            isOutSliceStructType(recv_ty.childType(zcu), zcu, .{}))
        {
            if (std.mem.eql(u8, name, "written")) return .written;
            if (std.mem.eql(u8, name, "writtenMut")) return .written_mut;
            if (std.mem.eql(u8, name, "append") or
                std.mem.eql(u8, name, "appendSlice") or
                std.mem.eql(u8, name, "reset"))
            {
                return .mut_method;
            }
        }
    }
    return .none;
}

/// Classification of `std.zest.Pool` calls.
pub const PoolCallKind = enum {
    none,
    insert,
    get,
    get_mut,
    remove,
};

/// Classifies a call targeting `std.zest.Pool`.
pub fn classifyPoolCall(
    zcu: *Zcu,
    air: *const Air,
    callee: Air.Inst.Ref,
    args: []const Air.Inst.Ref,
) PoolCallKind {
    const nav = resolveOrigCalleeNav(zcu, callee) orelse return .none;
    return classifyPoolNav(zcu, air, nav, args);
}

/// Classifies a `Nav.Index` call targeting `std.zest.Pool`.
pub fn classifyPoolNav(
    zcu: *Zcu,
    air: *const Air,
    nav: InternPool.Nav.Index,
    args: []const Air.Inst.Ref,
) PoolCallKind {
    if (args.len < 2) return .none;
    if (!isStdModNav(zcu, nav)) return .none;
    const ip = &zcu.intern_pool;
    const recv_ty = unwrapOptAndErr(air.typeOf(args[0], ip), zcu);
    if (isPoisonOrNone(recv_ty) or recv_ty.zigTypeTag(zcu) != .pointer) return .none;
    if (!isPoolStruct(recv_ty.childType(zcu), zcu)) return .none;
    const name = ip.getNav(nav).name.toSlice(ip);
    if (std.mem.eql(u8, name, "insert")) return .insert;
    if (std.mem.eql(u8, name, "get")) return .get;
    if (std.mem.eql(u8, name, "getMut")) return .get_mut;
    if (std.mem.eql(u8, name, "remove")) return .remove;
    return .none;
}

/// Classification of `std.ArrayList` (`Aligned` / `AlignedManaged`) calls.
pub const ArrayListCallKind = enum {
    none,
    init_ret,
    init_from_slice,
    clone,
    mut_store_item,
    mut_store_ntimes,
    mut_store_slice,
    mut_clear,
    mut_other,
    read_val,
};

/// Classifies a call targeting `std.array_list.Aligned` or `std.array_list.AlignedManaged`.
pub fn classifyArrayListCall(
    zcu: *Zcu,
    air: *const Air,
    callee: Air.Inst.Ref,
    args: []const Air.Inst.Ref,
    ret_ty: Type,
) ArrayListCallKind {
    const nav = resolveOrigCalleeNav(zcu, callee) orelse return .none;
    return classifyArrayListNav(zcu, air, nav, args, ret_ty);
}

/// Classifies a `Nav.Index` call targeting `std.array_list.Aligned` or `std.array_list.AlignedManaged`.
pub fn classifyArrayListNav(
    zcu: *Zcu,
    air: *const Air,
    nav: InternPool.Nav.Index,
    args: []const Air.Inst.Ref,
    ret_ty: Type,
) ArrayListCallKind {
    if (!isStdModNav(zcu, nav)) return .none;
    const ip = &zcu.intern_pool;
    const name = ip.getNav(nav).name.toSlice(ip);

    if (args.len >= 1) {
        const recv_ty = unwrapOptAndErr(air.typeOf(args[0], ip), zcu);
        if (!isPoisonOrNone(recv_ty)) {
            if (recv_ty.zigTypeTag(zcu) == .pointer and
                recv_ty.ptrSize(zcu) == .one and
                isArrayListStruct(recv_ty.childType(zcu), zcu))
            {
                if (std.mem.eql(u8, name, "append") or
                    std.mem.eql(u8, name, "appendAssumeCapacity") or
                    std.mem.eql(u8, name, "appendBounded") or
                    std.mem.eql(u8, name, "insert") or
                    std.mem.eql(u8, name, "insertAssumeCapacity") or
                    std.mem.eql(u8, name, "insertBounded"))
                {
                    return .mut_store_item;
                }
                if (std.mem.eql(u8, name, "appendNTimes") or
                    std.mem.eql(u8, name, "appendNTimesAssumeCapacity") or
                    std.mem.eql(u8, name, "appendNTimesBounded"))
                {
                    return .mut_store_ntimes;
                }
                if (std.mem.eql(u8, name, "appendSlice") or
                    std.mem.eql(u8, name, "appendSliceAssumeCapacity") or
                    std.mem.eql(u8, name, "appendSliceBounded") or
                    std.mem.eql(u8, name, "appendUnalignedSlice") or
                    std.mem.eql(u8, name, "appendUnalignedSliceAssumeCapacity") or
                    std.mem.eql(u8, name, "appendUnalignedSliceBounded") or
                    std.mem.eql(u8, name, "insertSlice") or
                    std.mem.eql(u8, name, "insertSliceAssumeCapacity") or
                    std.mem.eql(u8, name, "insertSliceBounded") or
                    std.mem.eql(u8, name, "replaceRange") or
                    std.mem.eql(u8, name, "replaceRangeAssumeCapacity") or
                    std.mem.eql(u8, name, "replaceRangeBounded"))
                {
                    return .mut_store_slice;
                }
                if (std.mem.eql(u8, name, "deinit") or
                    std.mem.eql(u8, name, "clearRetainingCapacity") or
                    std.mem.eql(u8, name, "clearAndFree"))
                {
                    return .mut_clear;
                }
                if (std.mem.eql(u8, name, "lockPointers") or
                    std.mem.eql(u8, name, "unlockPointers"))
                {
                    return .none;
                }
                return .mut_other;
            }
            if (isArrayListStruct(recv_ty, zcu)) {
                if (std.mem.eql(u8, name, "clone")) return .clone;
                if (std.mem.eql(u8, name, "deinit")) return .mut_clear;
                if (std.mem.eql(u8, name, "allocatedSlice") or
                    std.mem.eql(u8, name, "unusedCapacitySlice") or
                    std.mem.eql(u8, name, "lastPtr") or
                    std.mem.eql(u8, name, "getLast") or
                    std.mem.eql(u8, name, "last"))
                {
                    return .read_val;
                }
            }
        }
    }

    if (isArrayListStruct(ret_ty, zcu)) {
        if (std.mem.eql(u8, name, "init") or std.mem.eql(u8, name, "initCapacity")) {
            return .init_ret;
        }
        if (std.mem.eql(u8, name, "initBuffer") or
            std.mem.eql(u8, name, "fromOwnedSlice") or
            std.mem.eql(u8, name, "fromOwnedSliceSentinel"))
        {
            return .init_from_slice;
        }
    }
    return .none;
}

/// Returns true when `callee` is `std.mem.Allocator.dupe` or `dupeZ` whose element type
/// cannot contain pointers or slices (making the returned slice an independent byte copy).
pub fn isStdMemAllocatorDupeScalar(
    zcu: *Zcu,
    air: *const Air,
    callee: Air.Inst.Ref,
    args: []const Air.Inst.Ref,
) bool {
    if (args.len < 2) return false;
    const ip = &zcu.intern_pool;
    if (!isMemAllocatorType(unwrapOptAndErr(air.typeOf(args[0], ip), zcu), zcu)) return false;
    const nav = resolveOrigCalleeNav(zcu, callee) orelse return false;
    if (!isStdModNav(zcu, nav)) return false;
    const obj = ip.getNav(nav);
    const fqn = obj.fqn.toSlice(ip);
    const name = obj.name.toSlice(ip);
    if (std.mem.indexOf(u8, fqn, "mem.Allocator.") == null) return false;
    if (!std.mem.eql(u8, name, "dupe") and !std.mem.eql(u8, name, "dupeZ")) return false;
    const slice_ty = unwrapOptAndErr(air.typeOf(args[args.len - 1], ip), zcu);
    if (isPoisonOrNone(slice_ty) or slice_ty.zigTypeTag(zcu) != .pointer) return false;
    return !typeCanContainPtrOrSlice(slice_ty.childType(zcu), zcu, 0, .{ .allow_opaque = true, .max_depth = 32 });
}

/// Classification of `std.zest.BoundedArray` method calls.
pub const BoundedArrayCallKind = enum {
    none,
    slice,
    const_slice,
    get,
    pop,
    ordered_remove,
    swap_remove,
    append,
    append_assume_capacity,
    append_slice,
    set,
    clear,
};

/// Classifies a call targeting `std.zest.BoundedArray`.
pub fn classifyBoundedArrayCall(
    zcu: *Zcu,
    air: *const Air,
    callee: Air.Inst.Ref,
    args: []const Air.Inst.Ref,
) BoundedArrayCallKind {
    const nav = resolveOrigCalleeNav(zcu, callee) orelse return .none;
    return classifyBoundedArrayNav(zcu, air, nav, args);
}

/// Classifies a `Nav.Index` call targeting `std.zest.BoundedArray`.
pub fn classifyBoundedArrayNav(
    zcu: *Zcu,
    air: *const Air,
    nav: InternPool.Nav.Index,
    args: []const Air.Inst.Ref,
) BoundedArrayCallKind {
    if (args.len < 1) return .none;
    if (!isStdModNav(zcu, nav)) return .none;
    const ip = &zcu.intern_pool;
    const recv_ty = unwrapOptAndErr(air.typeOf(args[0], ip), zcu);
    if (isPoisonOrNone(recv_ty) or recv_ty.zigTypeTag(zcu) != .pointer) return .none;
    if (!isBoundedArrayStructType(recv_ty.childType(zcu), zcu, .{})) return .none;
    const name = ip.getNav(nav).name.toSlice(ip);
    if (std.mem.eql(u8, name, "slice")) return .slice;
    if (std.mem.eql(u8, name, "constSlice")) return .const_slice;
    if (std.mem.eql(u8, name, "get")) return .get;
    if (std.mem.eql(u8, name, "pop")) return .pop;
    if (std.mem.eql(u8, name, "orderedRemove")) return .ordered_remove;
    if (std.mem.eql(u8, name, "swapRemove")) return .swap_remove;
    if (std.mem.eql(u8, name, "append")) return .append;
    if (std.mem.eql(u8, name, "appendAssumeCapacity")) return .append_assume_capacity;
    if (std.mem.eql(u8, name, "appendSlice")) return .append_slice;
    if (std.mem.eql(u8, name, "set")) return .set;
    if (std.mem.eql(u8, name, "clear")) return .clear;
    return .none;
}

/// Extracts a non-negative `u64` constant from an AIR instruction reference, if possible.
pub fn getConstU64(zcu: *const Zcu, ref: Air.Inst.Ref) ?u64 {
    const ip_idx = ref.toInterned() orelse return null;
    const ip = &zcu.intern_pool;
    if (ip.isUndef(ip_idx)) return null;
    return switch (ip.indexToKey(ip_idx)) {
        .int => |int_val| switch (int_val.storage) {
            .u64 => |v| v,
            .i64 => |v| if (v >= 0) @intCast(v) else null,
            .big_int => |bi| if (bi.positive) bi.toInt(u64) catch null else null,
        },
        else => null,
    };
}

/// Half-open slice index range `[start, end)` where `null` indicates an unknown bound.
pub const SliceRange = struct {
    start: ?u64,
    end: ?u64,
};

/// Returns true if two half-open slice ranges may overlap.
pub fn rangesOverlap(a: SliceRange, b: SliceRange) bool {
    if (a.start != null and a.end != null and a.start.? == a.end.?) return false;
    if (b.start != null and b.end != null and b.start.? == b.end.?) return false;
    if (a.start != null and a.end != null and a.start.? > a.end.?) return true;
    if (b.start != null and b.end != null and b.start.? > b.end.?) return true;
    if (a.end != null and b.start != null and a.end.? <= b.start.?) return false;
    if (b.end != null and a.start != null and b.end.? <= a.start.?) return false;
    return true;
}
