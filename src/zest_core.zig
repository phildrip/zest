//! Core Zest (`-fzest` / `.zest`) — fail-closed static safety pass.
//! Enforces:
//!   1. 3-universe Type Wall (`Value`, `Owner`, `Ref` / second-class `View`)
//!   2. Explicit closed AIR instruction allowlist (`else => error`)
//!   3. No stored/reassigned refs/views; single-source return borrow rule
//!   4. Local Exclusivity (`zest.core.alias_conflict`) with disjoint field/const-index paths
//!   5. Affine `Owner` state machine (`zest.core.double_free`, `use_after_move`, `leak`)
//!   6. No mutable globals except `std.atomic.Value` and `std.zest.Mutex` (`zest.core.global_mut`)

const std = @import("std");
const Air = @import("Air.zig");
const InternPool = @import("InternPool.zig");
const Type = @import("Type.zig");
const Value = @import("Value.zig");
const Zcu = @import("Zcu.zig");
const ZestCommon = @import("zest_common.zig");

const DbgPos = ZestCommon.DbgPos;

pub const TypeUniverse = enum {
    value,
    owner,
    ref,
    view,
    forbidden,
};

fn structFqn(ty: Type, zcu: *Zcu) ?[]const u8 {
    if (ty.zigTypeTag(zcu) != .@"struct") return null;
    if (ty.isTuple(zcu)) return null;
    const ip = &zcu.intern_pool;
    return ip.loadStructType(ty.toIntern()).fqn.toSlice(ip);
}

fn isStdAtomicValue(ty: Type, zcu: *Zcu) bool {
    return ZestCommon.isStdAtomicValue(ty, zcu);
}

fn isStdZestScope(ty: Type, zcu: *Zcu) bool {
    return ZestCommon.isStdZestScope(ty, zcu);
}

fn isKnownOwnerStruct(ty: Type, zcu: *Zcu) bool {
    if (ZestCommon.isArenaAllocatorType(ty, zcu)) return true;
    if (ZestCommon.isIoWriterAllocatingType(ty, zcu)) return true;
    if (isStdZestScope(ty, zcu)) return true;
    if (ZestCommon.isAnyTaskGroupType(ty, zcu)) return true;
    if (ZestCommon.isStdZestSimIo(ty, zcu)) return true;
    if (ZestCommon.isStdZestUring(ty, zcu)) return true;
    if (ZestCommon.isStdZestProvidedPacket(ty, zcu)) return true;
    if (ZestCommon.isStdZestArena(ty, zcu)) return true;
    return false;
}

/// Returns true if `ty` is a struct/array/union containing any scoped concurrency handle
/// (`std.zest.Scope`, `std.zest.TaskGroup`, `std.Io.Group`, `std.zest.Future`, or `std.Io.Future`)
/// that may hold borrowed stack references in `scope_borrows`.
fn typeContainsScope(ty: Type, zcu: *Zcu) bool {
    var stack: [32]InternPool.Index = undefined;
    return typeContainsScopeRec(ty, zcu, &stack, 0);
}

fn typeContainsScopeRec(ty: Type, zcu: *Zcu, stack: *[32]InternPool.Index, depth: usize) bool {
    const u = ZestCommon.unwrapOptAndErr(ty, zcu);
    if (ZestCommon.isPoisonOrNone(u) or depth >= 32) return false;
    const ip = &zcu.intern_pool;
    const key_ip = u.toIntern();
    for (stack[0..depth]) |prev| if (prev == key_ip) return false;
    stack[depth] = key_ip;
    switch (u.zigTypeTag(zcu)) {
        .array => return typeContainsScopeRec(u.childType(zcu), zcu, stack, depth + 1),
        .@"struct" => {
            if (zcu.isInterfaceType(u)) return false;
            if (isStdZestScope(u, zcu) or ZestCommon.isAnyTaskGroupType(u, zcu) or ZestCommon.isAnyFutureType(u, zcu)) return true;
            if (u.isTuple(zcu)) {
                for (ip.indexToKey(key_ip).tuple_type.types.get(ip)) |fty_ip| {
                    if (typeContainsScopeRec(.fromInterned(fty_ip), zcu, stack, depth + 1)) return true;
                }
                return false;
            }
            const st = ip.loadStructType(key_ip);
            if (!ZestCommon.structFieldsAreResolved(st, ip)) return false;
            for (st.field_types.get(ip)) |fty_ip| {
                if (typeContainsScopeRec(.fromInterned(fty_ip), zcu, stack, depth + 1)) return true;
            }
            return false;
        },
        .@"union" => {
            const un = ip.loadUnionType(key_ip);
            if (un.layout == .@"packed" or !ZestCommon.unionFieldsAreResolved(un, ip)) return false;
            for (un.field_types.get(ip)) |fty_ip| {
                if (typeContainsScopeRec(.fromInterned(fty_ip), zcu, stack, depth + 1)) return true;
            }
            return false;
        },
        else => return false,
    }
}

/// Returns true iff `ty` (recursively traversing value-embedded structs, tuples, arrays,
/// unions, optionals, and error unions) is or contains a pinned `std.zest.Uring` runtime.
///
/// Why: `Uring.init()` pins worker/idle context pointers to `&self.kernel`. Moving or
/// returning a live `Uring` by value invalidates those pointers and causes immediate stack UAF.
fn typeContainsUring(ty: Type, zcu: *Zcu) bool {
    var stack: [32]InternPool.Index = undefined;
    return typeContainsUringRec(ty, zcu, &stack, 0, false);
}

/// Returns true iff `ty` (also traversing `.pointer` edges, while skipping opaque stdlib
/// handle internals like `TaskHandle`, `ProvidedPacket`, `std.Io`, and `Allocator`) can
/// reach a `std.zest.Uring` directly or through pointers/views (`?*const Uring`,
/// `struct { r: *const Uring }`, `*const View`, etc.).
fn typeCanReachUring(ty: Type, zcu: *Zcu) bool {
    var stack: [32]InternPool.Index = undefined;
    return typeContainsUringRec(ty, zcu, &stack, 0, true);
}

fn typeContainsUringRec(ty: Type, zcu: *Zcu, stack: *[32]InternPool.Index, depth: usize, traverse_ptrs: bool) bool {
    const u = ZestCommon.unwrapOptAndErr(ty, zcu);
    if (ZestCommon.isPoisonOrNone(u) or depth >= 32) return false;
    const ip = &zcu.intern_pool;
    const key_ip = u.toIntern();
    for (stack[0..depth]) |prev| if (prev == key_ip) return false;
    stack[depth] = key_ip;
    switch (u.zigTypeTag(zcu)) {
        .pointer => {
            if (!traverse_ptrs) return false;
            const child = u.childType(zcu);
            if (ZestCommon.isPoisonOrNone(child) or child.zigTypeTag(zcu) == .@"fn") return false;
            return typeContainsUringRec(child, zcu, stack, depth + 1, true);
        },
        .array => return typeContainsUringRec(u.childType(zcu), zcu, stack, depth + 1, traverse_ptrs),
        .@"struct" => {
            if (zcu.isInterfaceType(u)) return false;
            if (ZestCommon.isStdZestUring(u, zcu)) return true;
            if (traverse_ptrs and (ZestCommon.isAnyFutureType(u, zcu) or
                ZestCommon.isStdZestProvidedPacket(u, zcu) or
                ZestCommon.isIoType(u, zcu) or
                ZestCommon.isMemAllocatorType(u, zcu)))
            {
                return false;
            }
            if (u.isTuple(zcu)) {
                for (ip.indexToKey(key_ip).tuple_type.types.get(ip)) |fty_ip| {
                    if (typeContainsUringRec(.fromInterned(fty_ip), zcu, stack, depth + 1, traverse_ptrs)) return true;
                }
                return false;
            }
            const st = ip.loadStructType(key_ip);
            if (!ZestCommon.structFieldsAreResolved(st, ip)) return false;
            for (st.field_types.get(ip)) |fty_ip| {
                if (typeContainsUringRec(.fromInterned(fty_ip), zcu, stack, depth + 1, traverse_ptrs)) return true;
            }
            return false;
        },
        .@"union" => {
            const un = ip.loadUnionType(key_ip);
            if (un.layout == .@"packed" or !ZestCommon.unionFieldsAreResolved(un, ip)) return false;
            for (un.field_types.get(ip)) |fty_ip| {
                if (typeContainsUringRec(.fromInterned(fty_ip), zcu, stack, depth + 1, traverse_ptrs)) return true;
            }
            return false;
        },
        else => return false,
    }
}

fn typeContainsMutex(ty: Type, zcu: *Zcu) bool {
    var stack: [32]InternPool.Index = undefined;
    return typeContainsMutexRec(ty, zcu, &stack, 0);
}

fn typeContainsMutexRec(ty: Type, zcu: *Zcu, stack: *[32]InternPool.Index, depth: usize) bool {
    const u = ZestCommon.unwrapOptAndErr(ty, zcu);
    if (ZestCommon.isPoisonOrNone(u) or depth >= 32) return false;
    const ip = &zcu.intern_pool;
    const key_ip = u.toIntern();
    for (stack[0..depth]) |prev| if (prev == key_ip) return false;
    stack[depth] = key_ip;
    switch (u.zigTypeTag(zcu)) {
        .array => return typeContainsMutexRec(u.childType(zcu), zcu, stack, depth + 1),
        .@"struct" => {
            if (zcu.isInterfaceType(u)) return false;
            if (ZestCommon.isStdZestMutex(u, zcu, .{ .unwrap_opt_err = false }) or
                ZestCommon.isStdZestAsyncMutex(u, zcu, .{ .unwrap_opt_err = false }) or
                ZestCommon.isStdZestChannel(u, zcu, .{ .unwrap_opt_err = false }))
            {
                return true;
            }
            if (u.isTuple(zcu)) {
                for (ip.indexToKey(key_ip).tuple_type.types.get(ip)) |fty_ip| {
                    if (typeContainsMutexRec(.fromInterned(fty_ip), zcu, stack, depth + 1)) return true;
                }
                return false;
            }
            const st = ip.loadStructType(key_ip);
            if (!ZestCommon.structFieldsAreResolved(st, ip)) return false;
            for (st.field_types.get(ip)) |fty_ip| {
                if (typeContainsMutexRec(.fromInterned(fty_ip), zcu, stack, depth + 1)) return true;
            }
            return false;
        },
        .@"union" => {
            const un = ip.loadUnionType(key_ip);
            if (un.layout == .@"packed" or !ZestCommon.unionFieldsAreResolved(un, ip)) return false;
            for (un.field_types.get(ip)) |fty_ip| {
                if (typeContainsMutexRec(.fromInterned(fty_ip), zcu, stack, depth + 1)) return true;
            }
            return false;
        },
        else => return false,
    }
}

fn isAllowedGlobalSyncType(ty: Type, zcu: *Zcu) bool {
    const u = ZestCommon.unwrapOptAndErr(ty, zcu);
    if (isStdAtomicValue(u, zcu)) return true;
    if (ZestCommon.isStdZestStructType(u, zcu, "zest.Mutex(", .{}) or
        ZestCommon.isStdZestAsyncMutex(u, zcu, .{}))
    {
        return classifyType(u, zcu) != .forbidden;
    }
    return false;
}

/// Returns true if `*ty` is a thread/fiber-safe synchronized mutable primitive that may
/// be shared across concurrent tasks (`std.atomic.Value`, `std.zest.Mutex`,
/// `std.zest.AsyncMutex`, or `std.zest.Channel`).
fn isSendSafeMutSyncType(ty: Type, zcu: *Zcu) bool {
    if (isAllowedGlobalSyncType(ty, zcu)) return true;
    const u = ZestCommon.unwrapOptAndErr(ty, zcu);
    if (ZestCommon.isStdZestChannel(u, zcu, .{})) {
        return classifyType(u, zcu) != .forbidden;
    }
    return false;
}

/// Returns true iff `nav` is Zig 0.17's `std.testing.allocator_instance` (`std.heap.SafeAllocator`),
/// the thread-safe stdlib test-runner backing allocator referenced by `std.testing.allocator`.
///
/// Why: Zig 0.17 replaced `GeneralPurposeAllocator` with `std.heap.SafeAllocator` for
/// `std.testing.allocator_instance`. Allowing this exact stdlib nav (while keeping
/// `isAllowedGlobalSyncType` strict and still forbidding direct loads/stores to mutable
/// globals and arbitrary user `SafeAllocator` globals) eliminates test-runner false positives
/// without weakening Core Zest's global-mutability boundary.
fn isAllowedStdTestingGlobal(nav: InternPool.Nav.Index, gty: Type, zcu: *Zcu) bool {
    if (!ZestCommon.isStdModNav(zcu, nav)) return false;
    if (!ZestCommon.isSafeAllocatorType(ZestCommon.unwrapOptAndErr(gty, zcu), zcu)) return false;
    const ip = &zcu.intern_pool;
    const fqn = ip.getNav(nav).fqn.toSlice(ip);
    return std.mem.eql(u8, fqn, "testing.allocator_instance") or
        std.mem.endsWith(u8, fqn, ".testing.allocator_instance");
}

fn isSendSafeSpawnArgType(ty: Type, zcu: *Zcu) bool {
    var stack: [32]InternPool.Index = undefined;
    return isSendSafeSpawnArgTypeRec(ty, zcu, &stack, 0);
}

fn isSendSafeSpawnArgTypeRec(ty: Type, zcu: *Zcu, stack: *[32]InternPool.Index, depth: usize) bool {
    const u = ZestCommon.unwrapOptAndErr(ty, zcu);
    if (ZestCommon.isPoisonOrNone(u)) return true;
    if (depth >= 32) return false;

    const ip = &zcu.intern_pool;
    const key_ip = u.toIntern();
    for (stack[0..depth]) |prev| if (prev == key_ip) return false;
    stack[depth] = key_ip;

    switch (u.zigTypeTag(zcu)) {
        .void, .noreturn, .bool, .int, .float, .comptime_int, .comptime_float, .@"enum", .error_set, .type, .undefined, .null, .enum_literal => return true,
        .array, .vector => return isSendSafeSpawnArgTypeRec(u.childType(zcu), zcu, stack, depth + 1),
        .pointer => {
            const info = u.ptrInfo(zcu);
            if (info.flags.is_allowzero or info.flags.size == .many or info.flags.size == .c) return false;
            const child: Type = .fromInterned(info.child);
            if (ZestCommon.isPoisonOrNone(child)) return false;
            const ctag = child.zigTypeTag(zcu);
            if (ctag == .@"opaque" or ctag == .@"fn") return false;
            if (info.flags.is_const) return isSendSafeSpawnArgTypeRec(child, zcu, stack, depth + 1);
            return isSendSafeMutSyncType(child, zcu);
        },
        .@"struct" => {
            if (zcu.isInterfaceType(u)) return false;
            // `Rc`, `Weak`, `Cell`, `RefCell`, and `RefCell.{Ref,RefMut}` use non-atomic
            // single-threaded state and are strictly non-Send: forbid passing or capturing
            // them across concurrent tasks/scopes.
            if (ZestCommon.isStdZestRc(u, zcu) or
                ZestCommon.isStdZestWeak(u, zcu) or
                ZestCommon.isStdZestCell(u, zcu) or
                ZestCommon.isStdZestRefCell(u, zcu) or
                ZestCommon.isStdZestRefCellGuard(u, zcu))
            {
                return false;
            }
            if (ZestCommon.isIoType(u, zcu)) return true;
            if (isSendSafeMutSyncType(u, zcu)) return true;
            if (u.isTuple(zcu)) {
                const tuple = ip.indexToKey(key_ip).tuple_type;
                const vals = tuple.values.get(ip);
                for (tuple.types.get(ip), 0..) |fty_ip, fi| {
                    const fty: Type = .fromInterned(fty_ip);
                    // Zero-bit comptime function values in task specs (e.g. `selectFirst`)
                    // have no runtime representation and cannot form indirect pointers.
                    if (fi < vals.len and vals[fi] != .none and fty.zigTypeTag(zcu) == .@"fn") continue;
                    if (!isSendSafeSpawnArgTypeRec(fty, zcu, stack, depth + 1)) return false;
                }
                return true;
            }
            const st = ip.loadStructType(key_ip);
            if (!ZestCommon.structFieldsAreResolved(st, ip)) return false;
            for (st.field_types.get(ip), 0..) |fty_ip, fi| {
                const fty: Type = .fromInterned(fty_ip);
                if (st.field_is_comptime_bits.get(ip, fi) and fty.zigTypeTag(zcu) == .@"fn") continue;
                if (!isSendSafeSpawnArgTypeRec(fty, zcu, stack, depth + 1)) return false;
            }
            return true;
        },
        .@"union" => {
            const un = ip.loadUnionType(key_ip);
            if (un.layout == .@"packed") {
                for (un.field_types.get(ip)) |fty_ip| {
                    if (fty_ip == .none) return false;
                    if (!isSendSafeSpawnArgTypeRec(.fromInterned(fty_ip), zcu, stack, depth + 1)) return false;
                    var cstack: [32]ClassifyFrame = undefined;
                    if (classifyTypeRec(.fromInterned(fty_ip), zcu, null, &cstack, 0) != .value) return false;
                }
                return true;
            }
            if (!ZestCommon.unionFieldsAreResolved(un, ip) or un.tag_usage != .tagged) return false;
            for (un.field_types.get(ip)) |fty_ip| {
                if (!isSendSafeSpawnArgTypeRec(.fromInterned(fty_ip), zcu, stack, depth + 1)) return false;
            }
            return true;
        },
        else => return false,
    }
}

/// Returns true iff `ty` (recursively traversing value-embedded aggregates, arrays,
/// vectors, optionals, error unions, and tagged unions) is or contains a strictly
/// single-threaded non-Send primitive (`Rc`, `Weak`, `Cell`, `RefCell`, `RefCell.Ref`,
/// `RefCell.RefMut`).
///
/// Why: `Cell(T)` is classified in the `.value` universe so it composes inside any struct,
/// yet it MUST NOT be smuggled across thread/fiber boundaries via `std.atomic.Value`,
/// `Mutex`, `AsyncMutex`, `Channel`, `Future`, or `selectFirst`.
fn typeContainsNonSend(ty: Type, zcu: *Zcu) bool {
    var stack: [32]InternPool.Index = undefined;
    return typeContainsNonSendRec(ty, zcu, &stack, 0);
}

fn typeContainsNonSendRec(ty: Type, zcu: *Zcu, stack: *[32]InternPool.Index, depth: usize) bool {
    const u = ZestCommon.unwrapOptAndErr(ty, zcu);
    if (ZestCommon.isPoisonOrNone(u) or depth >= 32) return false;
    const ip = &zcu.intern_pool;
    const key_ip = u.toIntern();
    for (stack[0..depth]) |prev| if (prev == key_ip) return false;
    stack[depth] = key_ip;
    switch (u.zigTypeTag(zcu)) {
        .array, .vector => return typeContainsNonSendRec(u.childType(zcu), zcu, stack, depth + 1),
        .@"struct" => {
            if (zcu.isInterfaceType(u)) return false;
            if (ZestCommon.isStdZestRc(u, zcu) or
                ZestCommon.isStdZestWeak(u, zcu) or
                ZestCommon.isStdZestCell(u, zcu) or
                ZestCommon.isStdZestRefCell(u, zcu) or
                ZestCommon.isStdZestRefCellGuard(u, zcu))
            {
                return true;
            }
            if (u.isTuple(zcu)) {
                for (ip.indexToKey(key_ip).tuple_type.types.get(ip)) |fty_ip| {
                    if (typeContainsNonSendRec(.fromInterned(fty_ip), zcu, stack, depth + 1)) return true;
                }
                return false;
            }
            const st = ip.loadStructType(key_ip);
            if (st.layout == .@"packed" or !ZestCommon.structFieldsAreResolved(st, ip)) return false;
            for (st.field_types.get(ip)) |fty_ip| {
                if (typeContainsNonSendRec(.fromInterned(fty_ip), zcu, stack, depth + 1)) return true;
            }
            return false;
        },
        .@"union" => {
            const un = ip.loadUnionType(key_ip);
            if (un.layout == .@"packed" or !ZestCommon.unionFieldsAreResolved(un, ip)) return false;
            for (un.field_types.get(ip)) |fty_ip| {
                if (typeContainsNonSendRec(.fromInterned(fty_ip), zcu, stack, depth + 1)) return true;
            }
            return false;
        },
        else => return false,
    }
}

/// Returns true iff `ty` (recursively traversing value-embedded aggregates/arrays/unions)
/// is or contains an interior-mutable `std.zest.Cell(T)` or `std.zest.RefCell(T)`.
///
/// Why: Taking a comptime `.ptr` to a `const` global or `.uav` containing `Cell`/`RefCell`
/// would point into `.rodata`, causing a runtime SIGSEGV when `.set()` or `.borrowMut()`
/// writes through `@constCast`.
pub fn typeContainsInteriorCell(ty: Type, zcu: *Zcu) bool {
    var stack: [32]InternPool.Index = undefined;
    return typeContainsInteriorCellRec(ty, zcu, &stack, 0);
}

fn typeContainsInteriorCellRec(ty: Type, zcu: *Zcu, stack: *[32]InternPool.Index, depth: usize) bool {
    const u = ZestCommon.unwrapOptAndErr(ty, zcu);
    if (ZestCommon.isPoisonOrNone(u) or depth >= 32) return false;
    const ip = &zcu.intern_pool;
    const key_ip = u.toIntern();
    for (stack[0..depth]) |prev| if (prev == key_ip) return false;
    stack[depth] = key_ip;
    switch (u.zigTypeTag(zcu)) {
        .array, .vector => return typeContainsInteriorCellRec(u.childType(zcu), zcu, stack, depth + 1),
        .@"struct" => {
            if (zcu.isInterfaceType(u)) return false;
            if (ZestCommon.isStdZestCell(u, zcu) or ZestCommon.isStdZestRefCell(u, zcu)) return true;
            if (u.isTuple(zcu)) {
                for (ip.indexToKey(key_ip).tuple_type.types.get(ip)) |fty_ip| {
                    if (typeContainsInteriorCellRec(.fromInterned(fty_ip), zcu, stack, depth + 1)) return true;
                }
                return false;
            }
            const st = ip.loadStructType(key_ip);
            if (st.layout == .@"packed" or !ZestCommon.structFieldsAreResolved(st, ip)) return false;
            for (st.field_types.get(ip)) |fty_ip| {
                if (typeContainsInteriorCellRec(.fromInterned(fty_ip), zcu, stack, depth + 1)) return true;
            }
            return false;
        },
        .@"union" => {
            const un = ip.loadUnionType(key_ip);
            if (un.layout == .@"packed" or !ZestCommon.unionFieldsAreResolved(un, ip)) return false;
            for (un.field_types.get(ip)) |fty_ip| {
                if (typeContainsInteriorCellRec(.fromInterned(fty_ip), zcu, stack, depth + 1)) return true;
            }
            return false;
        },
        else => return false,
    }
}

/// Returns true iff `ty` (recursively traversing value-embedded aggregates/arrays/unions)
/// is or contains a `std.zest.RefCell(T)`.
fn typeContainsRefCell(ty: Type, zcu: *Zcu) bool {
    var stack: [32]InternPool.Index = undefined;
    return typeContainsRefCellRec(ty, zcu, &stack, 0);
}

fn typeContainsRefCellRec(ty: Type, zcu: *Zcu, stack: *[32]InternPool.Index, depth: usize) bool {
    const u = ZestCommon.unwrapOptAndErr(ty, zcu);
    if (ZestCommon.isPoisonOrNone(u) or depth >= 32) return false;
    const ip = &zcu.intern_pool;
    const key_ip = u.toIntern();
    for (stack[0..depth]) |prev| if (prev == key_ip) return false;
    stack[depth] = key_ip;
    switch (u.zigTypeTag(zcu)) {
        .array, .vector => return typeContainsRefCellRec(u.childType(zcu), zcu, stack, depth + 1),
        .@"struct" => {
            if (zcu.isInterfaceType(u)) return false;
            if (ZestCommon.isStdZestRefCell(u, zcu)) return true;
            if (ZestCommon.isStdZestRefCellGuard(u, zcu) or
                ZestCommon.isStdZestBox(u, zcu) or
                ZestCommon.isStdZestRc(u, zcu) or
                ZestCommon.isStdZestWeak(u, zcu))
            {
                return false;
            }
            if (u.isTuple(zcu)) {
                for (ip.indexToKey(key_ip).tuple_type.types.get(ip)) |fty_ip| {
                    if (typeContainsRefCellRec(.fromInterned(fty_ip), zcu, stack, depth + 1)) return true;
                }
                return false;
            }
            const st = ip.loadStructType(key_ip);
            if (st.layout == .@"packed" or !ZestCommon.structFieldsAreResolved(st, ip)) return false;
            for (st.field_types.get(ip)) |fty_ip| {
                if (typeContainsRefCellRec(.fromInterned(fty_ip), zcu, stack, depth + 1)) return true;
            }
            return false;
        },
        .@"union" => {
            const un = ip.loadUnionType(key_ip);
            if (un.layout == .@"packed" or !ZestCommon.unionFieldsAreResolved(un, ip)) return false;
            for (un.field_types.get(ip)) |fty_ip| {
                if (typeContainsRefCellRec(.fromInterned(fty_ip), zcu, stack, depth + 1)) return true;
            }
            return false;
        },
        else => return false,
    }
}

/// Returns true iff `ty` (recursively traversing value-embedded aggregates/arrays/unions)
/// is or contains an affine `std.zest.RefCell(T).Ref` or `std.zest.RefCell(T).RefMut` guard.
fn typeContainsRefCellGuard(ty: Type, zcu: *Zcu) bool {
    var stack: [32]InternPool.Index = undefined;
    return typeContainsRefCellGuardRec(ty, zcu, &stack, 0);
}

fn typeContainsRefCellGuardRec(ty: Type, zcu: *Zcu, stack: *[32]InternPool.Index, depth: usize) bool {
    const u = ZestCommon.unwrapOptAndErr(ty, zcu);
    if (ZestCommon.isPoisonOrNone(u) or depth >= 32) return false;
    const ip = &zcu.intern_pool;
    const key_ip = u.toIntern();
    for (stack[0..depth]) |prev| if (prev == key_ip) return false;
    stack[depth] = key_ip;
    switch (u.zigTypeTag(zcu)) {
        .array, .vector => return typeContainsRefCellGuardRec(u.childType(zcu), zcu, stack, depth + 1),
        .@"struct" => {
            if (zcu.isInterfaceType(u)) return false;
            if (ZestCommon.isStdZestRefCellGuard(u, zcu)) return true;
            if (ZestCommon.isStdZestRefCell(u, zcu) or
                ZestCommon.isStdZestBox(u, zcu) or
                ZestCommon.isStdZestRc(u, zcu) or
                ZestCommon.isStdZestWeak(u, zcu))
            {
                return false;
            }
            if (u.isTuple(zcu)) {
                for (ip.indexToKey(key_ip).tuple_type.types.get(ip)) |fty_ip| {
                    if (typeContainsRefCellGuardRec(.fromInterned(fty_ip), zcu, stack, depth + 1)) return true;
                }
                return false;
            }
            const st = ip.loadStructType(key_ip);
            if (st.layout == .@"packed" or !ZestCommon.structFieldsAreResolved(st, ip)) return false;
            for (st.field_types.get(ip)) |fty_ip| {
                if (typeContainsRefCellGuardRec(.fromInterned(fty_ip), zcu, stack, depth + 1)) return true;
            }
            return false;
        },
        .@"union" => {
            const un = ip.loadUnionType(key_ip);
            if (un.layout == .@"packed" or !ZestCommon.unionFieldsAreResolved(un, ip)) return false;
            for (un.field_types.get(ip)) |fty_ip| {
                if (typeContainsRefCellGuardRec(.fromInterned(fty_ip), zcu, stack, depth + 1)) return true;
            }
            return false;
        },
        else => return false,
    }
}

fn isDirectHeapOwnerType(ty: Type, zcu: *Zcu) bool {
    const u = ZestCommon.unwrapOptAndErr(ty, zcu);
    if (ZestCommon.isPoisonOrNone(u) or u.zigTypeTag(zcu) != .@"struct") return false;
    return ZestCommon.isArenaAllocatorType(u, zcu) or
        ZestCommon.isIoWriterAllocatingType(u, zcu) or
        ZestCommon.isArrayListStruct(u, zcu) or
        ZestCommon.isMultiArrayListStruct(u, zcu) or
        ZestCommon.isStdZestBox(u, zcu) or
        ZestCommon.isStdZestRc(u, zcu) or
        ZestCommon.isStdZestWeak(u, zcu) or
        ZestCommon.isStdZestRefCellGuard(u, zcu) or
        ZestCommon.isStdZestOwnedSlice(u, zcu) or
        ZestCommon.isStdZestSlotMap(u, zcu) or
        isStdZestScope(u, zcu) or
        ZestCommon.isAnyFutureType(u, zcu) or
        ZestCommon.isAnyTaskGroupType(u, zcu) or
        ZestCommon.isStdZestSimIo(u, zcu) or
        ZestCommon.isStdZestUring(u, zcu) or
        ZestCommon.isStdZestProvidedPacket(u, zcu) or
        ZestCommon.isStdZestArena(u, zcu) or
        ZestCommon.isHashMapStruct(u, zcu);
}

/// Extracts the payload type `T` from `std.zest.Box(T)`.
///
/// How: Inspects the `ptr: ?*T` field when resolved, falling back to the struct's
/// comptime type capture so recursive structs (`const Node = struct { next: ?Box(Node) };`)
/// resolve cleanly even before all sibling fields finish layout.
fn extractBoxChildType(u: Type, zcu: *Zcu) ?Type {
    const ip = &zcu.intern_pool;
    if (u.zigTypeTag(zcu) != .@"struct" or u.isTuple(zcu)) return null;
    const st = ip.loadStructType(u.toIntern());
    if (ZestCommon.structFieldsAreResolved(st, ip)) {
        for (st.field_names.get(ip), st.field_types.get(ip)) |fname_ip, fty_ip| {
            if (std.mem.eql(u8, fname_ip.toSlice(ip), "ptr")) {
                const ptr_ty = ZestCommon.unwrapOptAndErr(.fromInterned(fty_ip), zcu);
                if (!ZestCommon.isPoisonOrNone(ptr_ty) and ptr_ty.zigTypeTag(zcu) == .pointer) {
                    const child = ptr_ty.childType(zcu);
                    // `Box(I)` for an interface stores `ptr: ?*anyopaque`; fall through to
                    // comptime captures to recover the interface type `I`.
                    if (child.toIntern() != .anyopaque_type) return child;
                }
                break;
            }
        }
    }
    for (st.captures.get(ip)) |cap| {
        switch (cap.unwrap()) {
            .@"comptime" => |ci| {
                if (ci != .none and ip.typeOf(ci) == .type_type) {
                    return .fromInterned(ci);
                }
            },
            else => {},
        }
    }
    return null;
}

/// Extracts the payload type `T` (concrete or interface `I`) from `std.zest.Rc(T)`.
///
/// How: Inspects the `ctrl: ?*Block` field's inner `value` field when resolved, falling
/// back to the struct's comptime type capture for interface `Rc(I)` (whose `ctrl` points
/// to `RcHeader`) and recursive structs (`const Node = struct { next: ?Rc(Node) };`).
fn extractRcChildType(u: Type, zcu: *Zcu) ?Type {
    const ip = &zcu.intern_pool;
    if (u.zigTypeTag(zcu) != .@"struct" or u.isTuple(zcu)) return null;
    const st = ip.loadStructType(u.toIntern());
    if (ZestCommon.structFieldsAreResolved(st, ip)) {
        for (st.field_names.get(ip), st.field_types.get(ip)) |fname_ip, fty_ip| {
            if (std.mem.eql(u8, fname_ip.toSlice(ip), "ctrl")) {
                const ptr_ty = ZestCommon.unwrapOptAndErr(.fromInterned(fty_ip), zcu);
                if (!ZestCommon.isPoisonOrNone(ptr_ty) and ptr_ty.zigTypeTag(zcu) == .pointer) {
                    const blk_ty = ptr_ty.childType(zcu);
                    if (!ZestCommon.isPoisonOrNone(blk_ty) and blk_ty.zigTypeTag(zcu) == .@"struct" and !blk_ty.isTuple(zcu)) {
                        const blk_st = ip.loadStructType(blk_ty.toIntern());
                        if (ZestCommon.structFieldsAreResolved(blk_st, ip)) {
                            for (blk_st.field_names.get(ip), blk_st.field_types.get(ip)) |bfname_ip, bfty_ip| {
                                if (std.mem.eql(u8, bfname_ip.toSlice(ip), "value")) {
                                    return .fromInterned(bfty_ip);
                                }
                            }
                        }
                    }
                }
                break;
            }
        }
    }
    for (st.captures.get(ip)) |cap| {
        switch (cap.unwrap()) {
            .@"comptime" => |ci| {
                if (ci != .none and ip.typeOf(ci) == .type_type) {
                    return .fromInterned(ci);
                }
            },
            else => {},
        }
    }
    return null;
}

/// Extracts the payload type `T` (concrete or interface `I`) from `std.zest.Weak(T)`.
///
/// How: Identical to `extractRcChildType` — inspects `ctrl: ?*RcBlock(T)`'s `value` field
/// when resolved, falling back to the struct's comptime type capture for interface `Weak(I)`
/// and recursive structs (`const Node = struct { parent: ?Weak(Node) };`).
fn extractWeakChildType(u: Type, zcu: *Zcu) ?Type {
    return extractRcChildType(u, zcu);
}

/// Extracts the payload type `T` from `std.zest.Cell(T)`.
fn extractCellChildType(u: Type, zcu: *Zcu) ?Type {
    const ip = &zcu.intern_pool;
    if (u.zigTypeTag(zcu) != .@"struct" or u.isTuple(zcu)) return null;
    const st = ip.loadStructType(u.toIntern());
    if (ZestCommon.structFieldsAreResolved(st, ip)) {
        for (st.field_names.get(ip), st.field_types.get(ip)) |fname_ip, fty_ip| {
            if (std.mem.eql(u8, fname_ip.toSlice(ip), "value")) {
                return .fromInterned(fty_ip);
            }
        }
    }
    for (st.captures.get(ip)) |cap| {
        switch (cap.unwrap()) {
            .@"comptime" => |ci| {
                if (ci != .none and ip.typeOf(ci) == .type_type) {
                    return .fromInterned(ci);
                }
            },
            else => {},
        }
    }
    return null;
}

/// Extracts the payload type `T` from `std.zest.RefCell(T)`.
fn extractRefCellChildType(u: Type, zcu: *Zcu) ?Type {
    return extractCellChildType(u, zcu);
}

/// Extracts the payload type `T` from `std.zest.RefCell(T).Ref` or `RefCell(T).RefMut`.
fn extractRefCellGuardChildType(u: Type, zcu: *Zcu) ?Type {
    const ip = &zcu.intern_pool;
    if (u.zigTypeTag(zcu) != .@"struct" or u.isTuple(zcu)) return null;
    const st = ip.loadStructType(u.toIntern());
    if (ZestCommon.structFieldsAreResolved(st, ip)) {
        for (st.field_names.get(ip), st.field_types.get(ip)) |fname_ip, fty_ip| {
            if (std.mem.eql(u8, fname_ip.toSlice(ip), "cell")) {
                const ptr_ty = ZestCommon.unwrapOptAndErr(.fromInterned(fty_ip), zcu);
                if (!ZestCommon.isPoisonOrNone(ptr_ty) and ptr_ty.zigTypeTag(zcu) == .pointer) {
                    const cell_ty = ptr_ty.childType(zcu);
                    if (extractRefCellChildType(cell_ty, zcu)) |child| return child;
                }
                break;
            }
        }
    }
    for (st.captures.get(ip)) |cap| {
        switch (cap.unwrap()) {
            .@"comptime" => |ci| {
                if (ci != .none and ip.typeOf(ci) == .type_type) {
                    return .fromInterned(ci);
                }
            },
            else => {},
        }
    }
    return null;
}

/// Extracts the element type `T` from `std.ArrayList(T)` / `Aligned(T, ...)` / `AlignedManaged(T, ...)`.
fn extractArrayListElemType(u: Type, zcu: *Zcu) ?Type {
    const ip = &zcu.intern_pool;
    if (u.zigTypeTag(zcu) != .@"struct" or u.isTuple(zcu)) return null;
    const st = ip.loadStructType(u.toIntern());
    if (!ZestCommon.structFieldsAreResolved(st, ip)) return null;
    for (st.field_names.get(ip), st.field_types.get(ip)) |fname_ip, fty_ip| {
        if (std.mem.eql(u8, fname_ip.toSlice(ip), "items")) {
            const slice_ty: Type = .fromInterned(fty_ip);
            if (slice_ty.isSlice(zcu) or slice_ty.zigTypeTag(zcu) == .pointer) {
                return slice_ty.childType(zcu);
            }
            break;
        }
    }
    return null;
}

/// Extracts the element type `T` from `std.zest.OwnedSlice(T)`.
fn extractOwnedSliceElemType(u: Type, zcu: *Zcu) ?Type {
    const ip = &zcu.intern_pool;
    if (u.zigTypeTag(zcu) != .@"struct" or u.isTuple(zcu)) return null;
    const st = ip.loadStructType(u.toIntern());
    if (!ZestCommon.structFieldsAreResolved(st, ip)) return null;
    for (st.field_names.get(ip), st.field_types.get(ip)) |fname_ip, fty_ip| {
        if (std.mem.eql(u8, fname_ip.toSlice(ip), "items")) {
            const slice_ty: Type = .fromInterned(fty_ip);
            if (slice_ty.isSlice(zcu) or slice_ty.zigTypeTag(zcu) == .pointer) {
                return slice_ty.childType(zcu);
            }
            break;
        }
    }
    return null;
}

/// Extracts the element type `T` from `std.zest.SlotMap(T)`.
///
/// How: Inspects the `values: ArrayListUnmanaged(?T)` field when resolved (unwrapping
/// exactly one optional layer so `SlotMap(?U)` preserves `?U`), falling back to the
/// struct's comptime type capture so cyclic/recursive structs resolve cleanly.
fn extractSlotMapElemType(u: Type, zcu: *Zcu) ?Type {
    const ip = &zcu.intern_pool;
    if (u.zigTypeTag(zcu) != .@"struct" or u.isTuple(zcu)) return null;
    const st = ip.loadStructType(u.toIntern());
    if (ZestCommon.structFieldsAreResolved(st, ip)) {
        for (st.field_names.get(ip), st.field_types.get(ip)) |fname_ip, fty_ip| {
            if (std.mem.eql(u8, fname_ip.toSlice(ip), "values")) {
                const list_ty: Type = .fromInterned(fty_ip);
                if (extractArrayListElemType(list_ty, zcu)) |opt_elem| {
                    if (!ZestCommon.isPoisonOrNone(opt_elem) and opt_elem.zigTypeTag(zcu) == .optional) {
                        return opt_elem.optionalChild(zcu);
                    }
                }
                break;
            }
        }
    }
    for (st.captures.get(ip)) |cap| {
        switch (cap.unwrap()) {
            .@"comptime" => |ci| {
                if (ci != .none and ip.typeOf(ci) == .type_type) {
                    return .fromInterned(ci);
                }
            },
            else => {},
        }
    }
    return null;
}

/// Returns true if `u` is a managed `std` container (`AlignedManaged` or `hash_map.HashMap`)
/// that embeds a `std.mem.Allocator` field internally.
fn isManagedStdContainer(u: Type, zcu: *Zcu) bool {
    return ZestCommon.isStdZestStructType(u, zcu, "array_list.AlignedManaged(", .{ .unwrap_opt_err = false }) or
        ZestCommon.isStdZestStructType(u, zcu, "hash_map.HashMap(", .{ .unwrap_opt_err = false });
}

/// Returns true iff `ty` (already classified as `.owner`) is safe to store inside an owning
/// heap container (`std.zest.Box`, `std.zest.OwnedSlice`, `std.ArrayList`, `std.HashMap`,
/// `std.ArrayHashMap`).
///
/// Why: Elements stored inside heap containers must be trivially relocatable in memory (for
/// `ArrayList`/`HashMap` resize and `Box.intoInner`) and destructible via `deinitOwned(T, ptr, alloc)`
/// using only an allocator. Non-movable locks (`Mutex`/`AsyncMutex`/`Channel`), scoped task
/// handles (`Scope`/`TaskGroup`/`Future` which require `std.Io` and may hold stack `ScopeBorrow`s),
/// and capability/allocator-embedding owners (`Allocator`/`std.Io`/`SimIo`/`ArenaAllocator`/
/// `Io.Writer.Allocating`/managed containers) are excluded so they can never be smuggled into
/// heap storage or relocated while borrowed.
///
/// How: Cycle-safe DFS over value-embedded fields/elements, terminating cleanly at heap
/// indirections (`Box`, `OwnedSlice`, unmanaged `ArrayList`, unmanaged `HashMap`/`ArrayHashMap`)
/// whose own element types are validated when classified.
fn isContainerSafeOwnerType(ty: Type, zcu: *Zcu) bool {
    var stack: [32]InternPool.Index = undefined;
    return isContainerSafeOwnerTypeRec(ty, zcu, &stack, 0, false);
}

/// Returns true iff `ty` is safe to box inside `std.zest.Box(I)`.
/// Permits `std.zest.Arena` (self-contained movable bump arena with 1-arg `deinit`)
/// and user structs wrapping it, while recursively rejecting capability handles
/// (`Allocator`, `std.Io`), async/sync primitives (`SimIo`, `Uring`, `ProvidedPacket`,
/// `Scope`, `TaskGroup`, `Future`, `Mutex`, `AsyncMutex`, `Channel`), and non-movable
/// allocator owners (`ArenaAllocator`, `FixedBufferAllocator`, `Io.Writer.Allocating`).
fn isBoxInterfaceSafeOwnerType(ty: Type, zcu: *Zcu) bool {
    var stack: [32]InternPool.Index = undefined;
    return isContainerSafeOwnerTypeRec(ty, zcu, &stack, 0, true);
}

fn isContainerSafeOwnerTypeRec(ty: Type, zcu: *Zcu, stack: *[32]InternPool.Index, depth: usize, allow_zest_arena: bool) bool {
    const u = ZestCommon.unwrapOptAndErr(ty, zcu);
    if (ZestCommon.isPoisonOrNone(u)) return false;
    if (depth >= 32) return false;
    const ip = &zcu.intern_pool;
    const key_ip = u.toIntern();
    for (stack[0..depth]) |prev| if (prev == key_ip) return true;
    stack[depth] = key_ip;
    return switch (u.zigTypeTag(zcu)) {
        .void, .noreturn, .bool, .int, .float, .comptime_int, .comptime_float, .@"enum", .error_set, .type, .undefined, .null, .enum_literal, .vector => true,
        .array => isContainerSafeOwnerTypeRec(u.childType(zcu), zcu, stack, depth + 1, allow_zest_arena),
        .@"struct" => blk: {
            if (allow_zest_arena and ZestCommon.isStdZestArena(u, zcu)) {
                break :blk true;
            }
            if (ZestCommon.isMemAllocatorType(u, zcu) or
                ZestCommon.isIoType(u, zcu) or
                ZestCommon.isStdZestSimIo(u, zcu) or
                ZestCommon.isStdZestUring(u, zcu) or
                ZestCommon.isStdZestProvidedPacket(u, zcu) or
                ZestCommon.isStdZestArena(u, zcu) or
                ZestCommon.isArenaAllocatorType(u, zcu) or
                ZestCommon.isFixedBufferAllocatorType(u, zcu) or
                ZestCommon.isIoWriterAllocatingType(u, zcu) or
                isStdZestScope(u, zcu) or
                ZestCommon.isAnyTaskGroupType(u, zcu) or
                ZestCommon.isAnyFutureType(u, zcu) or
                ZestCommon.isStdZestMutex(u, zcu, .{ .unwrap_opt_err = false }) or
                ZestCommon.isStdZestAsyncMutex(u, zcu, .{ .unwrap_opt_err = false }) or
                ZestCommon.isStdZestChannel(u, zcu, .{ .unwrap_opt_err = false }) or
                ZestCommon.isStdZestRefCellGuard(u, zcu) or
                isManagedStdContainer(u, zcu))
            {
                break :blk false;
            }
            if (ZestCommon.isStdZestRefCell(u, zcu)) {
                const elem = extractRefCellChildType(u, zcu) orelse break :blk false;
                break :blk isContainerSafeOwnerTypeRec(elem, zcu, stack, depth + 1, allow_zest_arena);
            }
            // Pure heap owners (Box, Rc, Weak, OwnedSlice, SlotMap, unmanaged ArrayList/HashMap/ArrayHashMap)
            // are trivially relocatable and uniformly destructible via `deinitOwned`.
            if (ZestCommon.isStdZestBox(u, zcu) or
                ZestCommon.isStdZestRc(u, zcu) or
                ZestCommon.isStdZestWeak(u, zcu) or
                ZestCommon.isStdZestOwnedSlice(u, zcu) or
                ZestCommon.isStdZestSlotMap(u, zcu) or
                ZestCommon.isArrayListStruct(u, zcu) or
                ZestCommon.isHashMapStruct(u, zcu))
            {
                break :blk true;
            }
            if (u.isTuple(zcu)) {
                const tuple = ip.indexToKey(key_ip).tuple_type;
                const vals = tuple.values.get(ip);
                for (tuple.types.get(ip), 0..) |fty_ip, fi| {
                    const fty: Type = .fromInterned(fty_ip);
                    if (fi < vals.len and vals[fi] != .none and fty.zigTypeTag(zcu) == .@"fn") continue;
                    if (!isContainerSafeOwnerTypeRec(fty, zcu, stack, depth + 1, allow_zest_arena)) break :blk false;
                }
                break :blk true;
            }
            const st = ip.loadStructType(key_ip);
            if (st.layout == .@"packed") break :blk true;
            if (!ZestCommon.structFieldsAreResolved(st, ip)) break :blk false;
            for (st.field_types.get(ip), 0..) |fty_ip, fi| {
                const fty: Type = .fromInterned(fty_ip);
                if (st.field_is_comptime_bits.get(ip, fi) and fty.zigTypeTag(zcu) == .@"fn") continue;
                if (!isContainerSafeOwnerTypeRec(fty, zcu, stack, depth + 1, allow_zest_arena)) break :blk false;
            }
            break :blk true;
        },
        .@"union" => blk: {
            const un = ip.loadUnionType(key_ip);
            if (un.layout == .@"packed") break :blk true;
            if (!ZestCommon.unionFieldsAreResolved(un, ip) or un.tag_usage != .tagged) break :blk false;
            for (un.field_types.get(ip)) |fty_ip| {
                if (!isContainerSafeOwnerTypeRec(.fromInterned(fty_ip), zcu, stack, depth + 1, allow_zest_arena)) break :blk false;
            }
            break :blk true;
        },
        else => false,
    };
}

/// Returns true iff `ty` (recursively traversing aggregates/optionals/error unions) is or
/// may contain a `std.Io` capability handle or a task handle (`Future`, `TaskGroup`,
/// `Io.Group`, `Io.Select`) that can retain a runtime reference to a `std.zest.SimIo`.
///
/// Why: `SimIo.io()` borrows the owning `SimIo` just like `ArenaAllocator.allocator()` borrows
/// its arena. Unlike an allocator (which backs arbitrary containers allocated from it), passing
/// `io: std.Io` to an operation on `*AsyncMutex` or `*OwnedSlice` does NOT retain a pointer to
/// `SimIo` after the call returns. Propagating `SimIo` borrow origins only onto types that can
/// actually hold `std.Io` or task handles prevents false-positive `dangling_return` / `alias_conflict`
/// while still catching every real `SimIo` use-after-deinit and escaping `io` handle.
fn typeCanContainIoOrTask(ty: Type, zcu: *Zcu) bool {
    var stack: [32]InternPool.Index = undefined;
    return typeCanContainIoOrTaskRec(ty, zcu, &stack, 0);
}

fn typeCanContainIoOrTaskRec(ty: Type, zcu: *Zcu, stack: *[32]InternPool.Index, depth: usize) bool {
    const u = ZestCommon.unwrapOptAndErr(ty, zcu);
    if (ZestCommon.isPoisonOrNone(u)) return false;
    if (depth >= 32) return true;
    const ip = &zcu.intern_pool;
    const key_ip = u.toIntern();
    for (stack[0..depth]) |prev| if (prev == key_ip) return false;
    stack[depth] = key_ip;
    return switch (u.zigTypeTag(zcu)) {
        .pointer => typeCanContainIoOrTaskRec(u.childType(zcu), zcu, stack, depth + 1),
        .array, .vector => typeCanContainIoOrTaskRec(u.childType(zcu), zcu, stack, depth + 1),
        .@"struct" => blk: {
            // `SimIo`, `Uring`, `Arena`, `Allocator`, `Box`, `Rc`, `Weak`, `Cell`, `RefCell`,
            // `RefCell.{Ref,RefMut}`, and interfaces are not borrowed `std.Io`/task handles.
            if (zcu.isInterfaceType(u)) break :blk false;
            if (ZestCommon.isStdZestSimIo(u, zcu) or
                ZestCommon.isStdZestUring(u, zcu) or
                ZestCommon.isStdZestArena(u, zcu) or
                ZestCommon.isStdZestBox(u, zcu) or
                ZestCommon.isStdZestRc(u, zcu) or
                ZestCommon.isStdZestWeak(u, zcu) or
                ZestCommon.isStdZestCell(u, zcu) or
                ZestCommon.isStdZestRefCell(u, zcu) or
                ZestCommon.isStdZestRefCellGuard(u, zcu) or
                ZestCommon.isMemAllocatorType(u, zcu))
            {
                break :blk false;
            }
            if (ZestCommon.isIoType(u, zcu) or
                ZestCommon.isAnyFutureType(u, zcu) or
                ZestCommon.isAnyTaskGroupType(u, zcu) or
                ZestCommon.isStdZestProvidedPacket(u, zcu) or
                ZestCommon.isIoSelectType(u, zcu))
            {
                break :blk true;
            }
            if (u.isTuple(zcu)) {
                for (ip.indexToKey(key_ip).tuple_type.types.get(ip)) |fty_ip| {
                    if (typeCanContainIoOrTaskRec(.fromInterned(fty_ip), zcu, stack, depth + 1)) break :blk true;
                }
                break :blk false;
            }
            const st = ip.loadStructType(key_ip);
            if (st.layout == .@"packed") break :blk false;
            if (!ZestCommon.structFieldsAreResolved(st, ip)) break :blk true;
            for (st.field_types.get(ip)) |fty_ip| {
                if (typeCanContainIoOrTaskRec(.fromInterned(fty_ip), zcu, stack, depth + 1)) break :blk true;
            }
            break :blk false;
        },
        .@"union" => blk: {
            const un = ip.loadUnionType(key_ip);
            if (un.layout == .@"packed") break :blk false;
            if (!ZestCommon.unionFieldsAreResolved(un, ip)) break :blk true;
            for (un.field_types.get(ip)) |fty_ip| {
                if (typeCanContainIoOrTaskRec(.fromInterned(fty_ip), zcu, stack, depth + 1)) break :blk true;
            }
            break :blk false;
        },
        else => false,
    };
}

/// Extracts the result payload type `T` from `std.Io.Future(T)`, `std.zest.Future(T)`,
/// or `std.zest.Uring.TaskHandle(T)`.
///
/// Why: Future handles wrap internal runtime pointers/IDs that must be blessed through the
/// Type Wall only when the user-visible result type `T` is a Send-safe `Value` (preventing
/// borrowed refs from escaping across tasks).
fn extractFutureResultType(u: Type, zcu: *Zcu) ?Type {
    const ip = &zcu.intern_pool;
    if (u.zigTypeTag(zcu) != .@"struct" or u.isTuple(zcu)) return null;
    const st = ip.loadStructType(u.toIntern());
    if (ZestCommon.isStdZestUringTaskHandle(u, zcu)) {
        for (st.captures.get(ip)) |cap| {
            switch (cap.unwrap()) {
                .@"comptime" => |ci| {
                    if (ci != .none and ip.typeOf(ci) == .type_type) {
                        return .fromInterned(ci);
                    }
                },
                else => {},
            }
        }
        return null;
    }
    if (!ZestCommon.structFieldsAreResolved(st, ip)) return null;
    const fnames = st.field_names.get(ip);
    const ftypes = st.field_types.get(ip);
    if (ZestCommon.isStdZestFuture(u, zcu)) {
        for (fnames, ftypes) |fname_ip, fty_ip| {
            if (std.mem.eql(u8, fname_ip.toSlice(ip), "raw")) {
                return extractFutureResultType(.fromInterned(fty_ip), zcu);
            }
        }
        return null;
    }
    if (ZestCommon.isIoFutureType(u, zcu)) {
        for (fnames, ftypes) |fname_ip, fty_ip| {
            if (std.mem.eql(u8, fname_ip.toSlice(ip), "result")) {
                return .fromInterned(fty_ip);
            }
        }
    }
    return null;
}

/// Extracts the element type `T` from `std.zest.Channel(T)`.
///
/// Why: `Channel(T)` wraps `std.Io.Queue(T)` whose backing ring buffer is type-erased to
/// `[]u8`. Reading `T` from the struct's comptime captures (with `Elem` decl fallback)
/// lets Core Zest validate that `T` is a Send-safe `Value` without needing extra runtime fields.
fn extractChannelElemType(u: Type, zcu: *Zcu, pt: ?Zcu.PerThread) ?Type {
    const ip = &zcu.intern_pool;
    if (u.zigTypeTag(zcu) != .@"struct" or u.isTuple(zcu)) return null;
    const st = ip.loadStructType(u.toIntern());
    for (st.captures.get(ip)) |cap| {
        switch (cap.unwrap()) {
            .@"comptime" => |ci| {
                if (ci != .none and ip.typeOf(ci) == .type_type) {
                    return .fromInterned(ci);
                }
            },
            else => {},
        }
    }
    const ns = zcu.namespacePtr(st.namespace);
    for (ns.pub_decls.keys()) |nav| {
        if (std.mem.eql(u8, ip.getNav(nav).name.toSlice(ip), "Elem")) {
            if (ip.getNav(nav).resolved == null) {
                if (pt) |p| {
                    const nav_au: InternPool.AnalUnit = .wrap(.{ .nav_val = nav });
                    if (!zcu.analysis_in_progress.contains(nav_au)) {
                        p.ensureNavValUpToDate(nav, null) catch {};
                    }
                }
            }
            if (ip.getNav(nav).resolved) |res| {
                if (res.value != .none) return .fromInterned(res.value);
            }
            break;
        }
    }
    return null;
}

/// Extracts the protected payload type `T` from `std.zest.AsyncMutex(T)`.
fn extractAsyncMutexPayloadType(u: Type, zcu: *Zcu) ?Type {
    const ip = &zcu.intern_pool;
    if (u.zigTypeTag(zcu) != .@"struct" or u.isTuple(zcu)) return null;
    const st = ip.loadStructType(u.toIntern());
    if (!ZestCommon.structFieldsAreResolved(st, ip)) return null;
    for (st.field_names.get(ip), st.field_types.get(ip)) |fname_ip, fty_ip| {
        if (std.mem.eql(u8, fname_ip.toSlice(ip), "value")) {
            return .fromInterned(fty_ip);
        }
    }
    return null;
}

fn isRawAllocatorMethodName(name: []const u8) bool {
    return std.mem.eql(u8, name, "alloc") or
        std.mem.eql(u8, name, "allocWithOptions") or
        std.mem.eql(u8, name, "allocSentinel") or
        std.mem.eql(u8, name, "alignedAlloc") or
        std.mem.eql(u8, name, "allocAdvancedWithRetAddr") or
        std.mem.eql(u8, name, "create") or
        std.mem.eql(u8, name, "createAdvancedWithRetAddr") or
        std.mem.eql(u8, name, "dupe") or
        std.mem.eql(u8, name, "dupeZ") or
        std.mem.eql(u8, name, "realloc") or
        std.mem.eql(u8, name, "remap") or
        std.mem.eql(u8, name, "resize") or
        std.mem.eql(u8, name, "free") or
        std.mem.eql(u8, name, "destroy") or
        std.mem.eql(u8, name, "rawAlloc") or
        std.mem.eql(u8, name, "rawFree") or
        std.mem.eql(u8, name, "rawResize") or
        std.mem.eql(u8, name, "rawRemap");
}

pub fn isHeapOwnerType(ty: Type, zcu: *Zcu) bool {
    var stack: [32]InternPool.Index = undefined;
    return isHeapOwnerTypeRec(ty, zcu, &stack, 0);
}

fn isHeapOwnerTypeRec(ty: Type, zcu: *Zcu, stack: *[32]InternPool.Index, depth: usize) bool {
    const u = ZestCommon.unwrapOptAndErr(ty, zcu);
    if (ZestCommon.isPoisonOrNone(u) or depth >= 32) return false;

    const ip = &zcu.intern_pool;
    const key_ip = u.toIntern();
    for (stack[0..depth]) |prev| if (prev == key_ip) return false;
    stack[depth] = key_ip;

    switch (u.zigTypeTag(zcu)) {
        .array => return isHeapOwnerTypeRec(u.childType(zcu), zcu, stack, depth + 1),
        .@"struct" => {
            if (isDirectHeapOwnerType(u, zcu)) {
                return true;
            }
            if (u.isTuple(zcu)) {
                const tuple = ip.indexToKey(key_ip).tuple_type;
                for (tuple.types.get(ip)) |fty_ip| {
                    if (isHeapOwnerTypeRec(.fromInterned(fty_ip), zcu, stack, depth + 1)) return true;
                }
                return false;
            }
            const st = ip.loadStructType(key_ip);
            if (!ZestCommon.structFieldsAreResolved(st, ip)) return false;
            for (st.field_types.get(ip)) |fty_ip| {
                if (isHeapOwnerTypeRec(.fromInterned(fty_ip), zcu, stack, depth + 1)) return true;
            }
            return false;
        },
        .@"union" => {
            const un = ip.loadUnionType(key_ip);
            if (un.layout == .@"packed" or !ZestCommon.unionFieldsAreResolved(un, ip)) return false;
            for (un.field_types.get(ip)) |fty_ip| {
                if (isHeapOwnerTypeRec(.fromInterned(fty_ip), zcu, stack, depth + 1)) return true;
            }
            return false;
        },
        else => return false,
    }
}

fn extractMultiArrayListElemType(ty: Type, zcu: *Zcu) ?Type {
    const ip = &zcu.intern_pool;
    const key_ip = ty.toIntern();
    const st = ip.loadStructType(key_ip);
    if (!ZestCommon.structFieldsAreResolved(st, ip)) return null;
    for (st.captures.get(ip)) |cap| {
        switch (cap.unwrap()) {
            .@"comptime" => |ci| {
                if (ci != .none and ip.typeOf(ci) == .type_type) {
                    const cty: Type = .fromInterned(ci);
                    if (!ZestCommon.isPoisonOrNone(cty)) {
                        const tag = cty.zigTypeTag(zcu);
                        if (tag == .@"struct" or tag == .@"union") return cty;
                    }
                }
            },
            else => {},
        }
    }
    var elem_ty: ?Type = null;
    const ns = zcu.namespacePtr(st.namespace);
    for (ns.priv_decls.keys()) |nav| {
        if (std.mem.eql(u8, ip.getNav(nav).name.toSlice(ip), "Elem")) {
            if (ip.getNav(nav).resolved) |res| {
                if (res.value != .none) {
                    elem_ty = Type.fromInterned(res.value);
                    break;
                }
            }
        }
    }
    if (elem_ty == null) {
        for (ns.pub_decls.keys()) |nav| {
            const name = ip.getNav(nav).name.toSlice(ip);
            if (std.mem.eql(u8, name, "get")) {
                if (ip.getNav(nav).resolved) |res| {
                    const fn_ty = res.type;
                    if (fn_ty != .none and ip.indexToKey(fn_ty) == .func_type) {
                        elem_ty = Type.fromInterned(ip.funcTypeReturnType(fn_ty));
                        break;
                    }
                }
            } else if (std.mem.eql(u8, name, "append") or std.mem.eql(u8, name, "set")) {
                if (ip.getNav(nav).resolved) |res| {
                    const fn_ty = res.type;
                    if (fn_ty != .none and ip.indexToKey(fn_ty) == .func_type) {
                        const params = ip.indexToKey(fn_ty).func_type.param_types.get(ip);
                        if (params.len >= 3) {
                            elem_ty = Type.fromInterned(params[2]);
                            break;
                        }
                    }
                }
            } else if (std.mem.eql(u8, name, "appendAssumeCapacity")) {
                if (ip.getNav(nav).resolved) |res| {
                    const fn_ty = res.type;
                    if (fn_ty != .none and ip.indexToKey(fn_ty) == .func_type) {
                        const params = ip.indexToKey(fn_ty).func_type.param_types.get(ip);
                        if (params.len >= 2) {
                            elem_ty = Type.fromInterned(params[1]);
                            break;
                        }
                    }
                }
            }
        }
    }
    const elem = elem_ty orelse return null;
    var resolved_elem = elem;
    if (elem.zigTypeTag(zcu) == .@"struct") {
        const elem_st = ip.loadStructType(elem.toIntern());
        const elem_ns = zcu.namespacePtr(elem_st.namespace);
        for (elem_ns.pub_decls.keys()) |enav| {
            if (std.mem.eql(u8, ip.getNav(enav).name.toSlice(ip), "toT")) {
                if (ip.getNav(enav).resolved) |res| {
                    const fn_ty = res.type;
                    if (fn_ty != .none and ip.indexToKey(fn_ty) == .func_type) {
                        resolved_elem = Type.fromInterned(ip.funcTypeReturnType(fn_ty));
                        break;
                    }
                }
            }
        }
    }
    return resolved_elem;
}

const HashMapKV = struct {
    key: ?Type = null,
    val: ?Type = null,
};

/// Extracts the `K` and `V` types of a `std` HashMap / ArrayHashMap struct.
/// When `pt` is available and no methods referencing `K`/`V` have been lazily
/// analyzed yet (e.g., a map only initialized to `.empty` and `deinit`ed),
/// resolves the container's `KV` struct declaration on demand so classification
/// does not spuriously fail with `zest.core.type_wall`.
fn extractHashMapKV(u: Type, zcu: *Zcu, pt: ?Zcu.PerThread) HashMapKV {
    const ip = &zcu.intern_pool;
    const key_ip = u.toIntern();
    var st = ip.loadStructType(key_ip);
    if (!ZestCommon.structFieldsAreResolved(st, ip)) {
        if (pt) |p| {
            const au: InternPool.AnalUnit = .wrap(.{ .type_layout = key_ip });
            if (!zcu.analysis_in_progress.contains(au)) {
                p.ensureTypeLayoutUpToDate(u, null) catch {};
                st = ip.loadStructType(key_ip);
            }
        }
    }
    if (!ZestCommon.structFieldsAreResolved(st, ip)) return .{};
    var key_ty: ?Type = null;
    var val_ty: ?Type = null;
    const ns = zcu.namespacePtr(st.namespace);
    for (ns.pub_decls.keys()) |nav| {
        if (std.mem.eql(u8, ip.getNav(nav).name.toSlice(ip), "KV")) {
            if (ip.getNav(nav).resolved == null) {
                if (pt) |p| {
                    const nav_au: InternPool.AnalUnit = .wrap(.{ .nav_val = nav });
                    if (!zcu.analysis_in_progress.contains(nav_au)) {
                        p.ensureNavValUpToDate(nav, null) catch {};
                    }
                }
            }
            if (ip.getNav(nav).resolved) |res| {
                if (res.value != .none and ip.indexToKey(res.value) == .struct_type) {
                    var kv_st = ip.loadStructType(res.value);
                    if (!ZestCommon.structFieldsAreResolved(kv_st, ip)) {
                        if (pt) |p| {
                            const kv_au: InternPool.AnalUnit = .wrap(.{ .type_layout = res.value });
                            if (!zcu.analysis_in_progress.contains(kv_au)) {
                                p.ensureTypeLayoutUpToDate(.fromInterned(res.value), null) catch {};
                                kv_st = ip.loadStructType(res.value);
                            }
                        }
                    }
                    if (ZestCommon.structFieldsAreResolved(kv_st, ip)) {
                        const fnames = kv_st.field_names.get(ip);
                        const ftypes = kv_st.field_types.get(ip);
                        for (fnames, ftypes) |fn_ip, ft_ip| {
                            if (std.mem.eql(u8, fn_ip.toSlice(ip), "key")) {
                                key_ty = Type.fromInterned(ft_ip);
                            } else if (std.mem.eql(u8, fn_ip.toSlice(ip), "value")) {
                                val_ty = Type.fromInterned(ft_ip);
                            }
                        }
                    }
                }
            }
            break;
        }
    }
    if (key_ty == null or val_ty == null) {
        for (ns.pub_decls.keys()) |nav| {
            if (std.mem.eql(u8, ip.getNav(nav).name.toSlice(ip), "Entry")) {
                if (ip.getNav(nav).resolved) |res| {
                    if (res.value != .none and ip.indexToKey(res.value) == .struct_type) {
                        const ent_st = ip.loadStructType(res.value);
                        if (ZestCommon.structFieldsAreResolved(ent_st, ip)) {
                            const fnames = ent_st.field_names.get(ip);
                            const ftypes = ent_st.field_types.get(ip);
                            for (fnames, ftypes) |fn_ip, ft_ip| {
                                const f_ty = Type.fromInterned(ft_ip);
                                if (std.mem.eql(u8, fn_ip.toSlice(ip), "key_ptr")) {
                                    if (f_ty.zigTypeTag(zcu) == .pointer) key_ty = f_ty.childType(zcu);
                                } else if (std.mem.eql(u8, fn_ip.toSlice(ip), "value_ptr")) {
                                    if (f_ty.zigTypeTag(zcu) == .pointer) val_ty = f_ty.childType(zcu);
                                }
                            }
                        }
                    }
                }
                break;
            }
        }
    }
    if (key_ty == null or val_ty == null) {
        for (ns.pub_decls.keys()) |nav| {
            const name = ip.getNav(nav).name.toSlice(ip);
            if (std.mem.eql(u8, name, "put") or std.mem.eql(u8, name, "putNoClobber") or std.mem.eql(u8, name, "putAssumeCapacity")) {
                if (ip.getNav(nav).resolved) |res| {
                    const fn_ty = res.type;
                    if (fn_ty != .none and ip.indexToKey(fn_ty) == .func_type) {
                        const fn_info = ip.indexToKey(fn_ty).func_type;
                        const params = fn_info.param_types.get(ip);
                        if (params.len >= 4 and ZestCommon.isMemAllocatorType(Type.fromInterned(params[1]), zcu)) {
                            if (key_ty == null) key_ty = Type.fromInterned(params[2]);
                            if (val_ty == null) val_ty = Type.fromInterned(params[3]);
                            break;
                        } else if (params.len >= 3) {
                            if (key_ty == null) key_ty = Type.fromInterned(params[1]);
                            if (val_ty == null) val_ty = Type.fromInterned(params[2]);
                            break;
                        }
                    }
                }
            }
        }
    }
    if (key_ty == null or val_ty == null) {
        for (ns.pub_decls.keys()) |nav| {
            const name = ip.getNav(nav).name.toSlice(ip);
            if (std.mem.eql(u8, name, "get")) {
                if (ip.getNav(nav).resolved) |res| {
                    const fn_ty = res.type;
                    if (fn_ty != .none and ip.indexToKey(fn_ty) == .func_type) {
                        const fn_info = ip.indexToKey(fn_ty).func_type;
                        const params = fn_info.param_types.get(ip);
                        if (params.len >= 2) {
                            if (key_ty == null) key_ty = Type.fromInterned(params[1]);
                            const ret_ty = Type.fromInterned(fn_info.return_type);
                            if (val_ty == null and ret_ty.zigTypeTag(zcu) == .optional) {
                                val_ty = ret_ty.optionalChild(zcu);
                            }
                        }
                    }
                }
            } else if (std.mem.eql(u8, name, "getPtr")) {
                if (ip.getNav(nav).resolved) |res| {
                    const fn_ty = res.type;
                    if (fn_ty != .none and ip.indexToKey(fn_ty) == .func_type) {
                        const fn_info = ip.indexToKey(fn_ty).func_type;
                        const params = fn_info.param_types.get(ip);
                        if (params.len >= 2) {
                            if (key_ty == null) key_ty = Type.fromInterned(params[1]);
                            const ret_ty = Type.fromInterned(fn_info.return_type);
                            if (val_ty == null and ret_ty.zigTypeTag(zcu) == .optional) {
                                const ptr_c = ret_ty.optionalChild(zcu);
                                if (ptr_c.zigTypeTag(zcu) == .pointer) val_ty = ptr_c.childType(zcu);
                            }
                        }
                    }
                }
            }
        }
    }
    if (key_ty == null or val_ty == null) {
        const fnames = st.field_names.get(ip);
        const ftypes = st.field_types.get(ip);
        for (fnames, ftypes) |fn_ip, ft_ip| {
            if (std.mem.eql(u8, fn_ip.toSlice(ip), "unmanaged")) {
                const unm_ty = Type.fromInterned(ft_ip);
                if (unm_ty.zigTypeTag(zcu) == .@"struct") {
                    const unm_st = ip.loadStructType(unm_ty.toIntern());
                    const unm_ns = zcu.namespacePtr(unm_st.namespace);
                    for (unm_ns.pub_decls.keys()) |nav| {
                        if (std.mem.eql(u8, ip.getNav(nav).name.toSlice(ip), "KV")) {
                            if (ip.getNav(nav).resolved) |res| {
                                if (res.value != .none and ip.indexToKey(res.value) == .struct_type) {
                                    const kv_st = ip.loadStructType(res.value);
                                    if (ZestCommon.structFieldsAreResolved(kv_st, ip)) {
                                        const kfnames = kv_st.field_names.get(ip);
                                        const kftypes = kv_st.field_types.get(ip);
                                        for (kfnames, kftypes) |kfn_ip, kft_ip| {
                                            if (std.mem.eql(u8, kfn_ip.toSlice(ip), "key")) {
                                                key_ty = Type.fromInterned(kft_ip);
                                            } else if (std.mem.eql(u8, kfn_ip.toSlice(ip), "value")) {
                                                val_ty = Type.fromInterned(kft_ip);
                                            }
                                        }
                                    }
                                }
                            }
                            break;
                        }
                    }
                }
                break;
            }
        }
    }
    if (key_ty == null or val_ty == null) {
        const fnames = st.field_names.get(ip);
        const ftypes = st.field_types.get(ip);
        for (fnames, ftypes) |fn_ip, ft_ip| {
            if (std.mem.eql(u8, fn_ip.toSlice(ip), "entries")) {
                const entries_ty = Type.fromInterned(ft_ip);
                if (ZestCommon.isMultiArrayListStruct(entries_ty, zcu)) {
                    if (extractMultiArrayListElemType(entries_ty, zcu)) |data_ty| {
                        if (data_ty.zigTypeTag(zcu) == .@"struct") {
                            const data_st = ip.loadStructType(data_ty.toIntern());
                            if (ZestCommon.structFieldsAreResolved(data_st, ip)) {
                                const dfnames = data_st.field_names.get(ip);
                                const dftypes = data_st.field_types.get(ip);
                                for (dfnames, dftypes) |dfn_ip, dft_ip| {
                                    if (std.mem.eql(u8, dfn_ip.toSlice(ip), "key")) {
                                        key_ty = Type.fromInterned(dft_ip);
                                    } else if (std.mem.eql(u8, dfn_ip.toSlice(ip), "value")) {
                                        val_ty = Type.fromInterned(dft_ip);
                                    }
                                }
                            }
                        }
                    }
                }
                break;
            }
        }
    }
    return .{ .key = key_ty, .val = val_ty };
}

/// Active DFS frame for `classifyTypeRec` and `explainForbiddenTypeRec`.
///
/// Why: Distinguishes sound inductive owning recursion (cycles passing through heap-owning
/// indirections like `std.zest.Box(Self)`, `std.ArrayList(Self)`, `std.zest.OwnedSlice(Self)`,
/// or `std.HashMap(K, Self)`) from unsound raw-pointer self-reference cycles (`?*Self`).
const ClassifyFrame = struct {
    key: InternPool.Index,
    is_owning_indirection: bool = false,
};

pub fn classifyType(ty: Type, zcu: *Zcu) TypeUniverse {
    var stack: [32]ClassifyFrame = undefined;
    return classifyTypeRec(ty, zcu, null, &stack, 0);
}

fn classifyTypePt(ty: Type, pt: Zcu.PerThread) TypeUniverse {
    var stack: [32]ClassifyFrame = undefined;
    return classifyTypeRec(ty, pt.zcu, pt, &stack, 0);
}

fn classifyTypeRec(ty: Type, zcu: *Zcu, pt: ?Zcu.PerThread, stack: *[32]ClassifyFrame, depth: usize) TypeUniverse {
    const u = ZestCommon.unwrapOptAndErr(ty, zcu);
    if (ZestCommon.isPoisonOrNone(u)) return .value;
    if (depth >= 32) return .forbidden;

    const ip = &zcu.intern_pool;
    const key_ip = u.toIntern();
    for (stack[0..depth], 0..) |prev, prev_idx| {
        if (prev.key == key_ip) {
            // A type cycle is valid iff it passes through an owning heap indirection
            // (`Box`, `OwnedSlice`, `ArrayList`, `HashMap`) so memory forms an owned tree.
            // Any non-cyclic forbidden/Ref field on the enclosing struct will still fail
            // classification as the outer frame finishes walking its remaining fields.
            for (stack[prev_idx..depth]) |frame| {
                if (frame.is_owning_indirection) return .owner;
            }
            return .forbidden;
        }
    }
    stack[depth] = .{ .key = key_ip, .is_owning_indirection = false };

    switch (u.zigTypeTag(zcu)) {
        .void, .noreturn, .bool, .int, .float, .comptime_int, .comptime_float, .@"enum", .error_set, .type, .undefined, .null, .enum_literal => return .value,
        .vector, .array => return classifyTypeRec(u.childType(zcu), zcu, pt, stack, depth + 1),
        .pointer => {
            const info = u.ptrInfo(zcu);
            if (info.flags.is_allowzero) return .forbidden;
            if (info.flags.size == .many or info.flags.size == .c) return .forbidden;
            const child: Type = .fromInterned(info.child);
            if (ZestCommon.isPoisonOrNone(child)) return .forbidden;
            const ctag = child.zigTypeTag(zcu);
            if (ctag == .@"opaque" or ctag == .@"fn") return .forbidden;
            const child_u = classifyTypeRec(child, zcu, pt, stack, depth + 1);
            if (child_u == .view) {
                if (info.flags.size == .one and
                    (ZestCommon.isOutSliceStructType(child, zcu, .{ .unwrap_opt_err = false }) or
                        ZestCommon.isMultiArrayListSliceStruct(child, zcu) or
                        ZestCommon.isIoWriterType(child, zcu) or
                        ZestCommon.isIoReaderType(child, zcu) or
                        ZestCommon.isStdZestChannel(child, zcu, .{ .unwrap_opt_err = false })))
                {
                    return .ref;
                }
                if (info.flags.size == .one and !ZestCommon.typeCanContainMutablePtrOrSlice(child, zcu)) {
                    if (info.flags.is_const) return .ref;
                    // Mutable pointer `*V` to a read-only-borrowed View cursor struct
                    // (e.g. `struct { span: []const u8, pos: usize }`) is safe because:
                    // 1. `V`'s borrowed fields are read-only (cannot mutate backing memory).
                    // 2. Non-local `.store` rejects storing any non-static/external ref/view
                    //    into `*V` fields (allowing Value cursor updates and self-derived
                    //    re-slices `self.span = self.span[n..]`).
                    // 3. Call-site borrow checking keeps `V`'s backing borrows shared while
                    //    enforcing exclusive mutable access on `V` itself.
                    if (child.zigTypeTag(zcu) == .@"struct" and !zcu.isInterfaceType(child)) {
                        return .ref;
                    }
                }
                return .forbidden;
            }
            if (child_u == .ref or child_u == .forbidden) return .forbidden;
            return .ref;
        },
        .@"struct" => {
            // Trusted Zig 0.17 stdlib capability / IO interface structs (exact std_mod FQN allowlist):
            // - `std.mem.Allocator` and `std.Io`: non-heap-owning capability handles (`.owner`,
            //   so they compose freely in owner structs without requiring `.deinit()`).
            // - `std.Io.Writer.Allocating`: heap-owning writer (`.owner` + `isDirectHeapOwnerType`,
            //   affine-tracked for `.deinit()`).
            // - `std.Io.Writer` / `std.Io.Reader`: second-class buffered views (`.view`, borrowing
            //   their backing slice; `*std.Io.Writer` / `*std.Io.Reader` allowed as `.ref`).
            if (ZestCommon.isMemAllocatorType(u, zcu) or ZestCommon.isIoType(u, zcu)) return .owner;
            if (ZestCommon.isIoWriterAllocatingType(u, zcu)) return .owner;
            if (ZestCommon.isIoWriterType(u, zcu) or ZestCommon.isIoReaderType(u, zcu)) return .view;
            // Core `.zest` Go-style structural interfaces are strictly View-universe fat pointers
            // (borrowed: pass down into functions, never stored in non-View structs or returned
            // from locals). Checked before walking fields so internal `*anyopaque` is not `.forbidden`.
            if (zcu.isInterfaceType(u)) return .view;
            if (isStdAtomicValue(u, zcu)) {
                const st = ip.loadStructType(key_ip);
                if (!ZestCommon.structFieldsAreResolved(st, ip)) return .forbidden;
                for (st.field_types.get(ip)) |fty_ip| {
                    const fty: Type = .fromInterned(fty_ip);
                    const fu = classifyTypeRec(fty, zcu, pt, stack, depth + 1);
                    if (fu != .value or typeContainsNonSend(fty, zcu)) return .forbidden;
                }
                return .value;
            }
            if (ZestCommon.isStdZestStructType(u, zcu, "zest.Mutex(", .{})) {
                const st = ip.loadStructType(key_ip);
                if (!ZestCommon.structFieldsAreResolved(st, ip)) return .forbidden;
                for (st.field_types.get(ip)) |fty_ip| {
                    const fty: Type = .fromInterned(fty_ip);
                    const fu = classifyTypeRec(fty, zcu, pt, stack, depth + 1);
                    if (fu != .value or typeContainsNonSend(fty, zcu)) return .forbidden;
                }
                return .owner;
            }
            if (ZestCommon.isStdZestAsyncMutex(u, zcu, .{ .unwrap_opt_err = false })) {
                const val_ty = extractAsyncMutexPayloadType(u, zcu) orelse return .forbidden;
                if (classifyTypeRec(val_ty, zcu, pt, stack, depth + 1) != .value or typeContainsNonSend(val_ty, zcu)) return .forbidden;
                return .owner;
            }
            if (ZestCommon.isStdZestChannel(u, zcu, .{ .unwrap_opt_err = false })) {
                const elem_ty = extractChannelElemType(u, zcu, pt) orelse return .forbidden;
                if (classifyTypeRec(elem_ty, zcu, pt, stack, depth + 1) != .value or typeContainsNonSend(elem_ty, zcu)) return .forbidden;
                return .view;
            }
            if (ZestCommon.isAnyFutureType(u, zcu)) {
                const res_ty = extractFutureResultType(u, zcu) orelse return .forbidden;
                if (classifyTypeRec(res_ty, zcu, pt, stack, depth + 1) != .value or typeContainsNonSend(res_ty, zcu)) return .forbidden;
                return .owner;
            }
            if (ZestCommon.isStdZestCell(u, zcu)) {
                const elem = extractCellChildType(u, zcu) orelse return .forbidden;
                if (classifyTypeRec(elem, zcu, pt, stack, depth + 1) != .value) return .forbidden;
                return .value;
            }
            if (ZestCommon.isStdZestRefCell(u, zcu)) {
                const elem = extractRefCellChildType(u, zcu) orelse return .forbidden;
                if (zcu.isInterfaceType(elem)) return .forbidden;
                const eu = classifyTypeRec(elem, zcu, pt, stack, depth + 1);
                if (eu == .value) return .owner;
                if (eu == .owner and isContainerSafeOwnerType(elem, zcu)) return .owner;
                return .forbidden;
            }
            if (ZestCommon.isStdZestRefCellGuard(u, zcu)) {
                const elem = extractRefCellGuardChildType(u, zcu) orelse return .forbidden;
                if (zcu.isInterfaceType(elem)) return .forbidden;
                const eu = classifyTypeRec(elem, zcu, pt, stack, depth + 1);
                if (eu == .value) return .owner;
                if (eu == .owner and isContainerSafeOwnerType(elem, zcu)) return .owner;
                return .forbidden;
            }
            if (ZestCommon.isStdZestBox(u, zcu)) {
                stack[depth].is_owning_indirection = true;
                const elem = extractBoxChildType(u, zcu) orelse return .forbidden;
                if (zcu.isInterfaceType(elem)) return .owner;
                const eu = classifyTypeRec(elem, zcu, pt, stack, depth + 1);
                if (eu == .value) return .owner;
                // Permit `std.zest.Arena`-owning concrete structs inside `Box(Concrete)`
                // (destructible via `deinitOwned` -> `arena.deinit()`) so polymorphic
                // factories can allocate `Box(Concrete)` and convert via `Box(I).fromBox`.
                if (eu == .owner and isBoxInterfaceSafeOwnerType(elem, zcu)) return .owner;
                return .forbidden;
            }
            if (ZestCommon.isStdZestRc(u, zcu)) {
                stack[depth].is_owning_indirection = true;
                const elem = extractRcChildType(u, zcu) orelse return .forbidden;
                if (zcu.isInterfaceType(elem)) return .owner;
                const eu = classifyTypeRec(elem, zcu, pt, stack, depth + 1);
                if (eu == .value) return .owner;
                // Permit `std.zest.Arena`-owning concrete structs inside `Rc(Concrete)`
                // (destructible via `destroyRcPayload`) so polymorphic factories can
                // allocate `Rc(Concrete)` and convert zero-copy via `Rc(I).fromRc`.
                if (eu == .owner and isBoxInterfaceSafeOwnerType(elem, zcu)) return .owner;
                return .forbidden;
            }
            if (ZestCommon.isStdZestWeak(u, zcu)) {
                stack[depth].is_owning_indirection = true;
                const elem = extractWeakChildType(u, zcu) orelse return .forbidden;
                if (zcu.isInterfaceType(elem)) return .owner;
                const eu = classifyTypeRec(elem, zcu, pt, stack, depth + 1);
                if (eu == .value) return .owner;
                if (eu == .owner and isBoxInterfaceSafeOwnerType(elem, zcu)) return .owner;
                return .forbidden;
            }
            if (ZestCommon.isArrayListStruct(u, zcu)) {
                stack[depth].is_owning_indirection = true;
                const elem = extractArrayListElemType(u, zcu) orelse return .forbidden;
                const eu = classifyTypeRec(elem, zcu, pt, stack, depth + 1);
                if (eu == .value) return .owner;
                if (eu == .owner and isContainerSafeOwnerType(elem, zcu)) return .owner;
                return .forbidden;
            }
            if (ZestCommon.isBoundedArrayStructType(u, zcu, .{})) {
                const st = ip.loadStructType(key_ip);
                if (!ZestCommon.structFieldsAreResolved(st, ip)) return .forbidden;
                const fnames = st.field_names.get(ip);
                const ftypes = st.field_types.get(ip);
                var elem_ty: ?Type = null;
                for (fnames, ftypes) |fname_ip, fty_ip| {
                    if (std.mem.eql(u8, fname_ip.toSlice(ip), "buffer")) {
                        const arr_ty: Type = .fromInterned(fty_ip);
                        if (arr_ty.zigTypeTag(zcu) == .array) {
                            elem_ty = arr_ty.childType(zcu);
                        }
                        break;
                    }
                }
                const elem = elem_ty orelse return .forbidden;
                const eu = classifyTypeRec(elem, zcu, pt, stack, depth + 1);
                if (eu != .value) return .forbidden;
                return .owner;
            }
            if (ZestCommon.isStdZestOwnedSlice(u, zcu)) {
                stack[depth].is_owning_indirection = true;
                const elem = extractOwnedSliceElemType(u, zcu) orelse return .forbidden;
                const eu = classifyTypeRec(elem, zcu, pt, stack, depth + 1);
                if (eu == .value) return .owner;
                if (eu == .owner and isContainerSafeOwnerType(elem, zcu)) return .owner;
                return .forbidden;
            }
            if (ZestCommon.isStdZestSlotMap(u, zcu)) {
                stack[depth].is_owning_indirection = true;
                const elem = extractSlotMapElemType(u, zcu) orelse return .forbidden;
                const eu = classifyTypeRec(elem, zcu, pt, stack, depth + 1);
                if (eu == .value) return .owner;
                if (eu == .owner and isContainerSafeOwnerType(elem, zcu)) return .owner;
                return .forbidden;
            }
            if (ZestCommon.isPoolStruct(u, zcu) or
                ZestCommon.isStdZestStructType(u, zcu, "zest.Pool(", .{}))
            {
                const st = ip.loadStructType(key_ip);
                if (!ZestCommon.structFieldsAreResolved(st, ip)) return .forbidden;
                const fnames = st.field_names.get(ip);
                const ftypes = st.field_types.get(ip);
                var elem_ty: ?Type = null;
                for (fnames, ftypes) |fname_ip, fty_ip| {
                    if (std.mem.eql(u8, fname_ip.toSlice(ip), "slots")) {
                        const slots_ty: Type = .fromInterned(fty_ip);
                        if (slots_ty.zigTypeTag(zcu) == .array) {
                            const slot_ty = slots_ty.childType(zcu);
                            if (slot_ty.zigTypeTag(zcu) == .@"struct") {
                                const slot_st = ip.loadStructType(slot_ty.toIntern());
                                if (ZestCommon.structFieldsAreResolved(slot_st, ip)) {
                                    const s_fnames = slot_st.field_names.get(ip);
                                    const s_ftypes = slot_st.field_types.get(ip);
                                    for (s_fnames, s_ftypes) |s_name_ip, s_ty_ip| {
                                        if (std.mem.eql(u8, s_name_ip.toSlice(ip), "value")) {
                                            elem_ty = ZestCommon.unwrapOptAndErr(.fromInterned(s_ty_ip), zcu);
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        break;
                    }
                }
                const elem = elem_ty orelse return .forbidden;
                const eu = classifyTypeRec(elem, zcu, pt, stack, depth + 1);
                if (eu != .value) return .forbidden;
                return .owner;
            }
            if (ZestCommon.isOutSliceStructType(u, zcu, .{ .unwrap_opt_err = false })) {
                const st = ip.loadStructType(key_ip);
                if (!ZestCommon.structFieldsAreResolved(st, ip)) return .forbidden;
                const fnames = st.field_names.get(ip);
                const ftypes = st.field_types.get(ip);
                var elem_ty: ?Type = null;
                for (fnames, ftypes) |fname_ip, fty_ip| {
                    if (std.mem.eql(u8, fname_ip.toSlice(ip), "buf")) {
                        const slice_ty: Type = .fromInterned(fty_ip);
                        if (slice_ty.isSlice(zcu) or slice_ty.zigTypeTag(zcu) == .pointer) {
                            elem_ty = slice_ty.childType(zcu);
                        }
                        break;
                    }
                }
                const elem = elem_ty orelse return .forbidden;
                if (classifyTypeRec(elem, zcu, pt, stack, depth + 1) != .value) return .forbidden;
                return .view;
            }
            if (ZestCommon.isMultiArrayListStruct(u, zcu)) {
                const elem = extractMultiArrayListElemType(u, zcu) orelse return .forbidden;
                const eu = classifyTypeRec(elem, zcu, pt, stack, depth + 1);
                if (eu != .value) return .forbidden;
                return .owner;
            }
            if (ZestCommon.isMultiArrayListSliceStruct(u, zcu)) {
                const st = ip.loadStructType(key_ip);
                if (!ZestCommon.structFieldsAreResolved(st, ip)) return .forbidden;
                var elem_ty: ?Type = extractMultiArrayListElemType(u, zcu);
                if (elem_ty == null) {
                    const ns = zcu.namespacePtr(st.namespace);
                    if (ns.parent.unwrap()) |pns_idx| {
                        const parent_ty: Type = .fromInterned(zcu.namespacePtr(pns_idx).owner_type);
                        if (ZestCommon.isMultiArrayListStruct(parent_ty, zcu)) {
                            elem_ty = extractMultiArrayListElemType(parent_ty, zcu);
                        }
                    }
                }
                const elem = elem_ty orelse return .forbidden;
                const eu = classifyTypeRec(elem, zcu, pt, stack, depth + 1);
                if (eu != .value) return .forbidden;
                return .view;
            }
            if (ZestCommon.isHashMapStruct(u, zcu)) {
                stack[depth].is_owning_indirection = true;
                const kv = extractHashMapKV(u, zcu, pt);
                const k_ty = kv.key orelse return .forbidden;
                const v_ty = kv.val orelse return .forbidden;
                const ku = classifyTypeRec(k_ty, zcu, pt, stack, depth + 1);
                if (ku != .value) return .forbidden;
                const vu = classifyTypeRec(v_ty, zcu, pt, stack, depth + 1);
                if (vu == .value) return .owner;
                if (vu == .owner and isContainerSafeOwnerType(v_ty, zcu)) return .owner;
                return .forbidden;
            }
            if (isKnownOwnerStruct(u, zcu)) return .owner;
            if (u.isTuple(zcu)) {
                const tuple = ip.indexToKey(key_ip).tuple_type;
                const vals = tuple.values.get(ip);
                var has_real_owner = false;
                var has_io_cap = false;
                var has_ref = false;
                for (tuple.types.get(ip), 0..) |fty_ip, fi| {
                    const fty: Type = .fromInterned(fty_ip);
                    if (fi < vals.len and vals[fi] != .none and fty.zigTypeTag(zcu) == .@"fn") continue;
                    switch (classifyTypeRec(fty, zcu, pt, stack, depth + 1)) {
                        .value => {},
                        .owner => {
                            if (ZestCommon.isIoType(ZestCommon.unwrapOptAndErr(fty, zcu), zcu)) {
                                has_io_cap = true;
                            } else {
                                has_real_owner = true;
                            }
                        },
                        .ref, .view => has_ref = true,
                        .forbidden => return .forbidden,
                    }
                }
                if (has_real_owner and has_ref) return .forbidden;
                if (has_ref) return .view;
                if (has_real_owner or has_io_cap) return .owner;
                return .value;
            }
            var st = ip.loadStructType(key_ip);
            var st_ftypes = st.field_types.get(ip);
            var needs_resolve = !st.want_layout;
            for (st_ftypes) |fty_ip| if (fty_ip == .none) {
                needs_resolve = true;
                break;
            };
            if (needs_resolve) {
                if (pt) |p| {
                    const au: InternPool.AnalUnit = .wrap(.{ .type_layout = key_ip });
                    if (!zcu.analysis_in_progress.contains(au)) {
                        p.ensureTypeLayoutUpToDate(u, null) catch return .forbidden;
                        st = ip.loadStructType(key_ip);
                        st_ftypes = st.field_types.get(ip);
                    }
                }
            }
            if (st.layout == .@"packed") {
                for (st_ftypes) |fty_ip| {
                    if (fty_ip == .none) return .forbidden;
                    if (classifyTypeRec(.fromInterned(fty_ip), zcu, pt, stack, depth + 1) != .value) return .forbidden;
                }
                return .value;
            }
            if (!ZestCommon.structFieldsAreResolved(st, ip)) return .forbidden;
            var has_real_owner = false;
            var has_io_cap = false;
            var has_ref = false;
            for (st_ftypes, 0..) |fty_ip, fi| {
                const fty: Type = .fromInterned(fty_ip);
                if (st.field_is_comptime_bits.get(ip, fi) and fty.zigTypeTag(zcu) == .@"fn") continue;
                switch (classifyTypeRec(fty, zcu, pt, stack, depth + 1)) {
                    .value => {},
                    .owner => {
                        if (ZestCommon.isIoType(ZestCommon.unwrapOptAndErr(fty, zcu), zcu)) {
                            has_io_cap = true;
                        } else {
                            has_real_owner = true;
                        }
                    },
                    .ref, .view => has_ref = true,
                    .forbidden => return .forbidden,
                }
            }
            if (has_real_owner and has_ref) return .forbidden;
            if (has_ref) return .view;
            if (has_real_owner or has_io_cap) return .owner;
            return .value;
        },
        .@"union" => {
            const un = ip.loadUnionType(key_ip);
            if (un.layout == .@"packed") {
                for (un.field_types.get(ip)) |fty_ip| {
                    if (fty_ip == .none) return .forbidden;
                    const fu = classifyTypeRec(.fromInterned(fty_ip), zcu, pt, stack, depth + 1);
                    if (fu != .value) return .forbidden;
                }
                return .value;
            }
            if (!ZestCommon.unionFieldsAreResolved(un, ip)) return .forbidden;
            if (un.tag_usage != .tagged) return .forbidden;
            var has_owner = false;
            var has_ref = false;
            for (un.field_types.get(ip)) |fty_ip| {
                switch (classifyTypeRec(.fromInterned(fty_ip), zcu, pt, stack, depth + 1)) {
                    .value => {},
                    .owner => has_owner = true,
                    .ref, .view => has_ref = true,
                    .forbidden => return .forbidden,
                }
            }
            if (has_owner and has_ref) return .forbidden;
            if (has_ref) return .view;
            if (has_owner) return .owner;
            return .value;
        },
        else => return .forbidden,
    }
}

fn universeDisplayName(u: TypeUniverse) []const u8 {
    return switch (u) {
        .value => "Value",
        .owner => "Owner",
        .ref => "Ref",
        .view => "View",
        .forbidden => "forbidden",
    };
}

fn formatForbiddenReason(
    buf: []u8,
    path: []const []const u8,
    comptime fmt: []const u8,
    args: anytype,
) []const u8 {
    var pos: usize = 0;
    if (path.len > 0) {
        const pfx = std.fmt.bufPrint(buf[pos..], "field '", .{}) catch return "forbidden type";
        pos += pfx.len;
        for (path, 0..) |seg, i| {
            if (i > 0) {
                const dot = std.fmt.bufPrint(buf[pos..], ".", .{}) catch return buf[0..pos];
                pos += dot.len;
            }
            const s = std.fmt.bufPrint(buf[pos..], "{s}", .{seg}) catch return buf[0..pos];
            pos += s.len;
        }
        const sfx = std.fmt.bufPrint(buf[pos..], "': ", .{}) catch return buf[0..pos];
        pos += sfx.len;
    }
    const msg = std.fmt.bufPrint(buf[pos..], fmt, args) catch return buf[0..pos];
    return buf[0 .. pos + msg.len];
}

const ViewFieldInfo = struct {
    name: []const u8,
    ty: Type,
};

/// Inspects a `.view` struct to find the first field that classifies it as a View
/// (`.ref` or `.view`, or specifically a mutable ref/view when `require_mut` is true).
///
/// Why: Naming the exact offending field (e.g. `field 'buf' of type '[]const u8'`) in
/// `zest.core.type_wall` diagnostics immediately shows why a struct is classified as a
/// View and which field to separate from mutable cursor state.
fn findViewTriggerField(
    ty: Type,
    zcu: *Zcu,
    stack: *[32]ClassifyFrame,
    depth: usize,
    require_mut: bool,
) ?ViewFieldInfo {
    const u = ZestCommon.unwrapOptAndErr(ty, zcu);
    if (ZestCommon.isPoisonOrNone(u) or depth >= 32) return null;
    if (u.zigTypeTag(zcu) != .@"struct" or u.isTuple(zcu)) return null;
    const ip = &zcu.intern_pool;
    const key_ip = u.toIntern();
    for (stack[0..depth]) |prev| {
        if (prev.key == key_ip) return null;
    }
    const st = ip.loadStructType(key_ip);
    if (!ZestCommon.structFieldsAreResolved(st, ip)) return null;
    const ftypes = st.field_types.get(ip);
    const fnames = st.field_names.get(ip);
    for (ftypes, 0..) |fty_ip, fi| {
        if (fi >= fnames.len) continue;
        const fty: Type = .fromInterned(fty_ip);
        var cstack = stack.*;
        cstack[depth] = .{ .key = key_ip, .is_owning_indirection = false };
        const fu = classifyTypeRec(fty, zcu, null, &cstack, depth + 1);
        if (fu == .ref or fu == .view) {
            if (!require_mut or ZestCommon.typeCanContainMutablePtrOrSlice(fty, zcu)) {
                return .{ .name = fnames[fi].toSlice(ip), .ty = fty };
            }
        }
    }
    return null;
}

/// Returns concise remediation guidance when a container's element type is a borrowed Ref/View.
fn containerElemHint(u: TypeUniverse) []const u8 {
    return switch (u) {
        .view, .ref => " (store index ranges or owned values like std.zest.Box / std.zest.OwnedSlice instead of borrowed views)",
        else => "",
    };
}

fn explainForbiddenType(ty: Type, zcu: *Zcu, buf: []u8) []const u8 {
    var stack: [32]ClassifyFrame = undefined;
    var path: [8][]const u8 = undefined;
    return explainForbiddenTypeRec(ty, zcu, &stack, 0, &path, 0, buf);
}

fn explainForbiddenTypeRec(
    ty: Type,
    zcu: *Zcu,
    stack: *[32]ClassifyFrame,
    depth: usize,
    path: *[8][]const u8,
    path_len: usize,
    buf: []u8,
) []const u8 {
    const p = path[0..path_len];
    const u = ZestCommon.unwrapOptAndErr(ty, zcu);
    if (ZestCommon.isPoisonOrNone(u)) return formatForbiddenReason(buf, p, "unresolved type", .{});
    if (depth >= 32) return formatForbiddenReason(buf, p, "recursive type cycle (use std.zest.Box, std.zest.Pool, or integer index handles instead of raw self-referential pointers)", .{});

    const ip = &zcu.intern_pool;
    const key_ip = u.toIntern();
    for (stack[0..depth]) |prev| {
        if (prev.key == key_ip) return formatForbiddenReason(buf, p, "recursive type cycle (use std.zest.Box, std.zest.Pool, or integer index handles instead of raw self-referential pointers)", .{});
    }
    stack[depth] = .{ .key = key_ip, .is_owning_indirection = false };

    switch (u.zigTypeTag(zcu)) {
        .vector, .array => return explainForbiddenTypeRec(u.childType(zcu), zcu, stack, depth + 1, path, path_len, buf),
        .pointer => {
            const info = u.ptrInfo(zcu);
            if (info.flags.is_allowzero) return formatForbiddenReason(buf, p, "allowzero pointer", .{});
            if (info.flags.size == .many) return formatForbiddenReason(buf, p, "unbounded many-pointer '[*]T'", .{});
            if (info.flags.size == .c) return formatForbiddenReason(buf, p, "C pointer '[*c]T'", .{});
            const child: Type = .fromInterned(info.child);
            if (ZestCommon.isPoisonOrNone(child)) return formatForbiddenReason(buf, p, "unresolved pointer child type", .{});
            const ctag = child.zigTypeTag(zcu);
            if (ctag == .@"opaque") return formatForbiddenReason(buf, p, "opaque pointee '*anyopaque'", .{});
            if (ctag == .@"fn") return formatForbiddenReason(buf, p, "function pointer", .{});
            var cstack = stack.*;
            const child_u = classifyTypeRec(child, zcu, null, &cstack, depth + 1);
            if (child_u == .view) {
                if (info.flags.size != .one) {
                    return formatForbiddenReason(buf, p, "slice of View struct (only '*const View' is allowed; store index ranges or owned values instead)", .{});
                }
                if (!info.flags.is_const) {
                    if (zcu.isInterfaceType(child)) {
                        return formatForbiddenReason(buf, p, "mutable pointer to interface '{f}' (pass interface by value instead)", .{child.fmt(zcu)});
                    }
                    const trigger_field = findViewTriggerField(child, zcu, stack, depth + 1, true) orelse
                        findViewTriggerField(child, zcu, stack, depth + 1, false);
                    if (trigger_field) |vf| {
                        return formatForbiddenReason(
                            buf,
                            p,
                            "mutable pointer to View struct (field '{s}' of type '{f}'; separate borrowed views from mutable cursor state, or pass '*const View')",
                            .{ vf.name, vf.ty.fmt(zcu) },
                        );
                    }
                    return formatForbiddenReason(buf, p, "mutable pointer to View struct (separate borrowed views from mutable cursor state, or pass '*const View')", .{});
                }
                if (findViewTriggerField(child, zcu, stack, depth + 1, true)) |vf| {
                    return formatForbiddenReason(
                        buf,
                        p,
                        "pointer to View struct with mutable interior (field '{s}' of type '{f}'; only '*const View' without mutable fields is allowed)",
                        .{ vf.name, vf.ty.fmt(zcu) },
                    );
                }
                return formatForbiddenReason(buf, p, "pointer to View struct with mutable interior (only '*const View' without mutable fields is allowed)", .{});
            }
            if (child_u == .ref) {
                return formatForbiddenReason(buf, p, "pointer-to-pointer ('**T' / '[]*T')", .{});
            }
            if (child_u == .forbidden) {
                return explainForbiddenTypeRec(child, zcu, stack, depth + 1, path, path_len, buf);
            }
            return formatForbiddenReason(buf, p, "forbidden pointer type", .{});
        },
        .@"struct" => {
            if (isStdAtomicValue(u, zcu)) {
                const st = ip.loadStructType(key_ip);
                if (!ZestCommon.structFieldsAreResolved(st, ip)) return formatForbiddenReason(buf, p, "unresolved std.atomic.Value layout", .{});
                for (st.field_types.get(ip)) |fty_ip| {
                    const fty: Type = .fromInterned(fty_ip);
                    var cstack = stack.*;
                    const fu = classifyTypeRec(fty, zcu, null, &cstack, depth + 1);
                    if (fu == .forbidden) return explainForbiddenTypeRec(fty, zcu, stack, depth + 1, path, path_len, buf);
                    if (typeContainsNonSend(fty, zcu)) return formatForbiddenReason(buf, p, "std.atomic.Value cannot wrap non-Send type '{f}'", .{fty.fmt(zcu)});
                    if (fu != .value) return formatForbiddenReason(buf, p, "std.atomic.Value requires a Value payload (got {s})", .{universeDisplayName(fu)});
                }
            }
            if (ZestCommon.isStdZestStructType(u, zcu, "zest.Mutex(", .{})) {
                const st = ip.loadStructType(key_ip);
                if (!ZestCommon.structFieldsAreResolved(st, ip)) return formatForbiddenReason(buf, p, "unresolved zest.Mutex layout", .{});
                for (st.field_types.get(ip)) |fty_ip| {
                    const fty: Type = .fromInterned(fty_ip);
                    var cstack = stack.*;
                    const fu = classifyTypeRec(fty, zcu, null, &cstack, depth + 1);
                    if (fu == .forbidden) return explainForbiddenTypeRec(fty, zcu, stack, depth + 1, path, path_len, buf);
                    if (typeContainsNonSend(fty, zcu)) return formatForbiddenReason(buf, p, "zest.Mutex cannot wrap non-Send type '{f}'", .{fty.fmt(zcu)});
                    if (fu != .value) return formatForbiddenReason(buf, p, "zest.Mutex requires a Value payload (got {s})", .{universeDisplayName(fu)});
                }
            }
            if (ZestCommon.isStdZestAsyncMutex(u, zcu, .{ .unwrap_opt_err = false })) {
                if (extractAsyncMutexPayloadType(u, zcu)) |val_ty| {
                    var cstack = stack.*;
                    const vu = classifyTypeRec(val_ty, zcu, null, &cstack, depth + 1);
                    if (vu == .forbidden) return explainForbiddenTypeRec(val_ty, zcu, stack, depth + 1, path, path_len, buf);
                    if (typeContainsNonSend(val_ty, zcu)) return formatForbiddenReason(buf, p, "zest.AsyncMutex cannot wrap non-Send type '{f}'", .{val_ty.fmt(zcu)});
                    if (vu != .value) return formatForbiddenReason(buf, p, "zest.AsyncMutex requires a Send-safe Value payload (got {s})", .{universeDisplayName(vu)});
                }
                return formatForbiddenReason(buf, p, "zest.AsyncMutex requires a Send-safe Value payload", .{});
            }
            if (ZestCommon.isStdZestChannel(u, zcu, .{ .unwrap_opt_err = false })) {
                if (extractChannelElemType(u, zcu, null)) |elem_ty| {
                    var cstack = stack.*;
                    const eu = classifyTypeRec(elem_ty, zcu, null, &cstack, depth + 1);
                    if (eu == .forbidden) return explainForbiddenTypeRec(elem_ty, zcu, stack, depth + 1, path, path_len, buf);
                    if (typeContainsNonSend(elem_ty, zcu)) return formatForbiddenReason(buf, p, "zest.Channel cannot carry non-Send type '{f}'", .{elem_ty.fmt(zcu)});
                    if (eu != .value) return formatForbiddenReason(buf, p, "zest.Channel requires a Send-safe Value element type (got {s})", .{universeDisplayName(eu)});
                }
                return formatForbiddenReason(buf, p, "zest.Channel requires a Send-safe Value element type", .{});
            }
            if (ZestCommon.isAnyFutureType(u, zcu)) {
                if (extractFutureResultType(u, zcu)) |res_ty| {
                    var cstack = stack.*;
                    const ru = classifyTypeRec(res_ty, zcu, null, &cstack, depth + 1);
                    if (ru == .forbidden) return explainForbiddenTypeRec(res_ty, zcu, stack, depth + 1, path, path_len, buf);
                    if (typeContainsNonSend(res_ty, zcu)) return formatForbiddenReason(buf, p, "Future cannot return non-Send type '{f}'", .{res_ty.fmt(zcu)});
                    if (ru != .value) return formatForbiddenReason(buf, p, "Future requires a Send-safe Value result type (got {s})", .{universeDisplayName(ru)});
                }
                return formatForbiddenReason(buf, p, "Future requires a Send-safe Value result type", .{});
            }
            if (ZestCommon.isStdZestCell(u, zcu)) {
                if (extractCellChildType(u, zcu)) |elem| {
                    var cstack = stack.*;
                    const eu = classifyTypeRec(elem, zcu, null, &cstack, depth + 1);
                    if (eu == .forbidden) return explainForbiddenTypeRec(elem, zcu, stack, depth + 1, path, path_len, buf);
                    if (eu != .value) return formatForbiddenReason(buf, p, "std.zest.Cell requires a copyable pure Value payload (got {s})", .{universeDisplayName(eu)});
                }
                return formatForbiddenReason(buf, p, "std.zest.Cell requires a copyable pure Value payload", .{});
            }
            if (ZestCommon.isStdZestRefCell(u, zcu) or ZestCommon.isStdZestRefCellGuard(u, zcu)) {
                const elem_opt = if (ZestCommon.isStdZestRefCell(u, zcu)) extractRefCellChildType(u, zcu) else extractRefCellGuardChildType(u, zcu);
                if (elem_opt) |elem| {
                    if (zcu.isInterfaceType(elem)) {
                        return formatForbiddenReason(buf, p, "std.zest.RefCell cannot store borrowed View interface '{f}' (use Value or movable Owner)", .{elem.fmt(zcu)});
                    }
                    var cstack = stack.*;
                    const eu = classifyTypeRec(elem, zcu, null, &cstack, depth + 1);
                    if (eu == .forbidden) return explainForbiddenTypeRec(elem, zcu, stack, depth + 1, path, path_len, buf);
                    if (eu == .owner and !isContainerSafeOwnerType(elem, zcu)) {
                        return formatForbiddenReason(buf, p, "std.zest.RefCell cannot store non-movable lock/scope/allocator owner '{f}'", .{elem.fmt(zcu)});
                    }
                    if (eu != .value and eu != .owner) return formatForbiddenReason(buf, p, "std.zest.RefCell requires Value or movable Owner payload (got {s}){s}", .{ universeDisplayName(eu), containerElemHint(eu) });
                }
                return formatForbiddenReason(buf, p, "std.zest.RefCell requires Value or movable Owner payload", .{});
            }
            if (ZestCommon.isStdZestBox(u, zcu)) {
                stack[depth].is_owning_indirection = true;
                if (extractBoxChildType(u, zcu)) |elem| {
                    if (zcu.isInterfaceType(elem)) {
                        return formatForbiddenReason(buf, p, "interface Box requires a valid interface type", .{});
                    }
                    var cstack = stack.*;
                    const eu = classifyTypeRec(elem, zcu, null, &cstack, depth + 1);
                    if (eu == .forbidden) return explainForbiddenTypeRec(elem, zcu, stack, depth + 1, path, path_len, buf);
                    if (eu == .owner and !isBoxInterfaceSafeOwnerType(elem, zcu)) {
                        return formatForbiddenReason(buf, p, "container 'Box' cannot store non-movable lock/scope/allocator owner '{f}'", .{elem.fmt(zcu)});
                    }
                    if (eu != .value and eu != .owner) return formatForbiddenReason(buf, p, "container 'Box' requires Value or movable Owner payload (got {s}){s}", .{ universeDisplayName(eu), containerElemHint(eu) });
                }
                return formatForbiddenReason(buf, p, "container 'Box' requires Value or movable Owner payload", .{});
            }
            if (ZestCommon.isStdZestRc(u, zcu)) {
                stack[depth].is_owning_indirection = true;
                if (extractRcChildType(u, zcu)) |elem| {
                    if (zcu.isInterfaceType(elem)) {
                        return formatForbiddenReason(buf, p, "interface Rc requires a valid interface type", .{});
                    }
                    var cstack = stack.*;
                    const eu = classifyTypeRec(elem, zcu, null, &cstack, depth + 1);
                    if (eu == .forbidden) return explainForbiddenTypeRec(elem, zcu, stack, depth + 1, path, path_len, buf);
                    if (eu == .owner and !isBoxInterfaceSafeOwnerType(elem, zcu)) {
                        return formatForbiddenReason(buf, p, "container 'Rc' cannot store non-movable lock/scope/allocator owner '{f}'", .{elem.fmt(zcu)});
                    }
                    if (eu != .value and eu != .owner) return formatForbiddenReason(buf, p, "container 'Rc' requires Value or movable Owner payload (got {s}){s}", .{ universeDisplayName(eu), containerElemHint(eu) });
                }
                return formatForbiddenReason(buf, p, "container 'Rc' requires Value or movable Owner payload", .{});
            }
            if (ZestCommon.isStdZestWeak(u, zcu)) {
                stack[depth].is_owning_indirection = true;
                if (extractWeakChildType(u, zcu)) |elem| {
                    if (zcu.isInterfaceType(elem)) {
                        return formatForbiddenReason(buf, p, "interface Weak requires a valid interface type", .{});
                    }
                    var cstack = stack.*;
                    const eu = classifyTypeRec(elem, zcu, null, &cstack, depth + 1);
                    if (eu == .forbidden) return explainForbiddenTypeRec(elem, zcu, stack, depth + 1, path, path_len, buf);
                    if (eu == .owner and !isBoxInterfaceSafeOwnerType(elem, zcu)) {
                        return formatForbiddenReason(buf, p, "container 'Weak' cannot store non-movable lock/scope/allocator owner '{f}'", .{elem.fmt(zcu)});
                    }
                    if (eu != .value and eu != .owner) return formatForbiddenReason(buf, p, "container 'Weak' requires Value or movable Owner payload (got {s}){s}", .{ universeDisplayName(eu), containerElemHint(eu) });
                }
                return formatForbiddenReason(buf, p, "container 'Weak' requires Value or movable Owner payload", .{});
            }
            if (ZestCommon.isArrayListStruct(u, zcu)) {
                stack[depth].is_owning_indirection = true;
                if (extractArrayListElemType(u, zcu)) |elem| {
                    var cstack = stack.*;
                    const eu = classifyTypeRec(elem, zcu, null, &cstack, depth + 1);
                    if (eu == .forbidden) return explainForbiddenTypeRec(elem, zcu, stack, depth + 1, path, path_len, buf);
                    if (eu == .owner and !isContainerSafeOwnerType(elem, zcu)) {
                        return formatForbiddenReason(buf, p, "container 'ArrayList' cannot store non-movable lock/scope/allocator owner '{f}'", .{elem.fmt(zcu)});
                    }
                    if (eu != .value and eu != .owner) return formatForbiddenReason(buf, p, "container 'ArrayList' requires Value or movable Owner elements (got {s}){s}", .{ universeDisplayName(eu), containerElemHint(eu) });
                }
                return formatForbiddenReason(buf, p, "container 'ArrayList' requires Value or movable Owner elements", .{});
            }
            if (ZestCommon.isBoundedArrayStructType(u, zcu, .{})) {
                const st = ip.loadStructType(key_ip);
                if (!ZestCommon.structFieldsAreResolved(st, ip)) return formatForbiddenReason(buf, p, "unresolved BoundedArray layout", .{});
                for (st.field_names.get(ip), st.field_types.get(ip)) |fname_ip, fty_ip| {
                    if (std.mem.eql(u8, fname_ip.toSlice(ip), "buffer")) {
                        const arr_ty: Type = .fromInterned(fty_ip);
                        if (arr_ty.zigTypeTag(zcu) == .array) {
                            const elem = arr_ty.childType(zcu);
                            var cstack = stack.*;
                            const eu = classifyTypeRec(elem, zcu, null, &cstack, depth + 1);
                            if (eu == .forbidden) return explainForbiddenTypeRec(elem, zcu, stack, depth + 1, path, path_len, buf);
                            if (eu != .value) return formatForbiddenReason(buf, p, "container 'BoundedArray' requires Value elements (got {s}){s}", .{ universeDisplayName(eu), containerElemHint(eu) });
                        }
                        break;
                    }
                }
                return formatForbiddenReason(buf, p, "container 'BoundedArray' requires Value elements", .{});
            }
            if (ZestCommon.isStdZestOwnedSlice(u, zcu)) {
                stack[depth].is_owning_indirection = true;
                if (extractOwnedSliceElemType(u, zcu)) |elem| {
                    var cstack = stack.*;
                    const eu = classifyTypeRec(elem, zcu, null, &cstack, depth + 1);
                    if (eu == .forbidden) return explainForbiddenTypeRec(elem, zcu, stack, depth + 1, path, path_len, buf);
                    if (eu == .owner and !isContainerSafeOwnerType(elem, zcu)) {
                        return formatForbiddenReason(buf, p, "container 'OwnedSlice' cannot store non-movable lock/scope/allocator owner '{f}'", .{elem.fmt(zcu)});
                    }
                    if (eu != .value and eu != .owner) return formatForbiddenReason(buf, p, "container 'OwnedSlice' requires Value or movable Owner elements (got {s}){s}", .{ universeDisplayName(eu), containerElemHint(eu) });
                }
                return formatForbiddenReason(buf, p, "container 'OwnedSlice' requires Value or movable Owner elements", .{});
            }
            if (ZestCommon.isStdZestSlotMap(u, zcu)) {
                stack[depth].is_owning_indirection = true;
                if (extractSlotMapElemType(u, zcu)) |elem| {
                    var cstack = stack.*;
                    const eu = classifyTypeRec(elem, zcu, null, &cstack, depth + 1);
                    if (eu == .forbidden) return explainForbiddenTypeRec(elem, zcu, stack, depth + 1, path, path_len, buf);
                    if (eu == .owner and !isContainerSafeOwnerType(elem, zcu)) {
                        return formatForbiddenReason(buf, p, "container 'SlotMap' cannot store non-movable lock/scope/allocator owner '{f}'", .{elem.fmt(zcu)});
                    }
                    if (eu != .value and eu != .owner) return formatForbiddenReason(buf, p, "container 'SlotMap' requires Value or movable Owner elements (got {s}){s}", .{ universeDisplayName(eu), containerElemHint(eu) });
                }
                return formatForbiddenReason(buf, p, "container 'SlotMap' requires Value or movable Owner elements", .{});
            }
            if (ZestCommon.isPoolStruct(u, zcu) or ZestCommon.isStdZestStructType(u, zcu, "zest.Pool(", .{})) {
                const st = ip.loadStructType(key_ip);
                if (ZestCommon.structFieldsAreResolved(st, ip)) {
                    for (st.field_names.get(ip), st.field_types.get(ip)) |fname_ip, fty_ip| {
                        if (std.mem.eql(u8, fname_ip.toSlice(ip), "slots")) {
                            const slots_ty: Type = .fromInterned(fty_ip);
                            if (slots_ty.zigTypeTag(zcu) == .array) {
                                const slot_ty = slots_ty.childType(zcu);
                                if (slot_ty.zigTypeTag(zcu) == .@"struct") {
                                    const slot_st = ip.loadStructType(slot_ty.toIntern());
                                    if (ZestCommon.structFieldsAreResolved(slot_st, ip)) {
                                        for (slot_st.field_names.get(ip), slot_st.field_types.get(ip)) |s_name_ip, s_ty_ip| {
                                            if (std.mem.eql(u8, s_name_ip.toSlice(ip), "value")) {
                                                const elem = ZestCommon.unwrapOptAndErr(.fromInterned(s_ty_ip), zcu);
                                                var cstack = stack.*;
                                                const eu = classifyTypeRec(elem, zcu, null, &cstack, depth + 1);
                                                if (eu == .forbidden) return explainForbiddenTypeRec(elem, zcu, stack, depth + 1, path, path_len, buf);
                                                if (eu != .value) return formatForbiddenReason(buf, p, "container 'Pool' requires Value elements (got {s}){s}", .{ universeDisplayName(eu), containerElemHint(eu) });
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                            break;
                        }
                    }
                }
                return formatForbiddenReason(buf, p, "container 'Pool' requires Value elements", .{});
            }
            if (ZestCommon.isOutSliceStructType(u, zcu, .{ .unwrap_opt_err = false })) {
                const st = ip.loadStructType(key_ip);
                if (ZestCommon.structFieldsAreResolved(st, ip)) {
                    for (st.field_names.get(ip), st.field_types.get(ip)) |fname_ip, fty_ip| {
                        if (std.mem.eql(u8, fname_ip.toSlice(ip), "buf")) {
                            const slice_ty: Type = .fromInterned(fty_ip);
                            if (slice_ty.isSlice(zcu) or slice_ty.zigTypeTag(zcu) == .pointer) {
                                const elem = slice_ty.childType(zcu);
                                var cstack = stack.*;
                                const eu = classifyTypeRec(elem, zcu, null, &cstack, depth + 1);
                                if (eu == .forbidden) return explainForbiddenTypeRec(elem, zcu, stack, depth + 1, path, path_len, buf);
                                if (eu != .value) return formatForbiddenReason(buf, p, "container 'OutSlice' requires Value elements (got {s}){s}", .{ universeDisplayName(eu), containerElemHint(eu) });
                            }
                            break;
                        }
                    }
                }
                return formatForbiddenReason(buf, p, "container 'OutSlice' requires Value elements", .{});
            }
            if (ZestCommon.isMultiArrayListStruct(u, zcu)) {
                if (extractMultiArrayListElemType(u, zcu)) |elem| {
                    var cstack = stack.*;
                    const eu = classifyTypeRec(elem, zcu, null, &cstack, depth + 1);
                    if (eu == .forbidden) return explainForbiddenTypeRec(elem, zcu, stack, depth + 1, path, path_len, buf);
                    if (eu != .value) return formatForbiddenReason(buf, p, "container 'MultiArrayList' requires Value elements (got {s}){s}", .{ universeDisplayName(eu), containerElemHint(eu) });
                }
                return formatForbiddenReason(buf, p, "container 'MultiArrayList' requires Value elements", .{});
            }
            if (ZestCommon.isMultiArrayListSliceStruct(u, zcu)) {
                const st = ip.loadStructType(key_ip);
                var elem_ty: ?Type = extractMultiArrayListElemType(u, zcu);
                if (elem_ty == null and ZestCommon.structFieldsAreResolved(st, ip)) {
                    const ns = zcu.namespacePtr(st.namespace);
                    if (ns.parent.unwrap()) |pns_idx| {
                        const parent_ty: Type = .fromInterned(zcu.namespacePtr(pns_idx).owner_type);
                        if (ZestCommon.isMultiArrayListStruct(parent_ty, zcu)) {
                            elem_ty = extractMultiArrayListElemType(parent_ty, zcu);
                        }
                    }
                }
                if (elem_ty) |elem| {
                    var cstack = stack.*;
                    const eu = classifyTypeRec(elem, zcu, null, &cstack, depth + 1);
                    if (eu == .forbidden) return explainForbiddenTypeRec(elem, zcu, stack, depth + 1, path, path_len, buf);
                    if (eu != .value) return formatForbiddenReason(buf, p, "container 'MultiArrayList.Slice' requires Value elements (got {s}){s}", .{ universeDisplayName(eu), containerElemHint(eu) });
                }
                return formatForbiddenReason(buf, p, "container 'MultiArrayList.Slice' requires Value elements", .{});
            }
            if (ZestCommon.isHashMapStruct(u, zcu)) {
                stack[depth].is_owning_indirection = true;
                const kv = extractHashMapKV(u, zcu, null);
                if (kv.key) |k_ty| {
                    var cstack = stack.*;
                    const ku = classifyTypeRec(k_ty, zcu, null, &cstack, depth + 1);
                    if (ku == .forbidden) return explainForbiddenTypeRec(k_ty, zcu, stack, depth + 1, path, path_len, buf);
                    if (ku != .value) return formatForbiddenReason(buf, p, "container 'HashMap' requires Value keys (got {s} key){s}", .{ universeDisplayName(ku), containerElemHint(ku) });
                }
                if (kv.val) |v_ty| {
                    var cstack = stack.*;
                    const vu = classifyTypeRec(v_ty, zcu, null, &cstack, depth + 1);
                    if (vu == .forbidden) return explainForbiddenTypeRec(v_ty, zcu, stack, depth + 1, path, path_len, buf);
                    if (vu == .owner and !isContainerSafeOwnerType(v_ty, zcu)) {
                        return formatForbiddenReason(buf, p, "container 'HashMap' cannot store non-movable lock/scope/allocator owner '{f}'", .{v_ty.fmt(zcu)});
                    }
                    if (vu != .value and vu != .owner) return formatForbiddenReason(buf, p, "container 'HashMap' requires Value or movable Owner values (got {s}){s}", .{ universeDisplayName(vu), containerElemHint(vu) });
                }
                return formatForbiddenReason(buf, p, "container 'HashMap' requires Value keys and Value or movable Owner values", .{});
            }
            if (u.isTuple(zcu)) {
                const tuple = ip.indexToKey(key_ip).tuple_type;
                var owner_idx: ?usize = null;
                var ref_idx: ?usize = null;
                for (tuple.types.get(ip), 0..) |fty_ip, fi| {
                    const fty: Type = .fromInterned(fty_ip);
                    var cstack = stack.*;
                    switch (classifyTypeRec(fty, zcu, null, &cstack, depth + 1)) {
                        .value => {},
                        .owner => if (owner_idx == null) {
                            owner_idx = fi;
                        },
                        .ref, .view => if (ref_idx == null) {
                            ref_idx = fi;
                        },
                        .forbidden => {
                            var idx_buf: [16]u8 = undefined;
                            const idx_str = std.fmt.bufPrint(&idx_buf, "{d}", .{fi}) catch "?";
                            if (path_len < path.len) {
                                path[path_len] = idx_str;
                                return explainForbiddenTypeRec(fty, zcu, stack, depth + 1, path, path_len + 1, buf);
                            }
                            return explainForbiddenTypeRec(fty, zcu, stack, depth + 1, path, path_len, buf);
                        },
                    }
                }
                if (owner_idx != null and ref_idx != null) {
                    return formatForbiddenReason(buf, p, "tuple mixes Owner field '{d}' with Ref/View field '{d}'", .{ owner_idx.?, ref_idx.? });
                }
                return formatForbiddenReason(buf, p, "forbidden tuple type", .{});
            }
            const st = ip.loadStructType(key_ip);
            const ftypes = st.field_types.get(ip);
            const fnames = st.field_names.get(ip);
            if (st.layout == .@"packed") {
                for (ftypes, 0..) |fty_ip, fi| {
                    const fname = if (fi < fnames.len) fnames[fi].toSlice(ip) else "?";
                    if (fty_ip == .none) return formatForbiddenReason(buf, p, "unresolved packed struct field '{s}'", .{fname});
                    const fty: Type = .fromInterned(fty_ip);
                    var cstack = stack.*;
                    const fu = classifyTypeRec(fty, zcu, null, &cstack, depth + 1);
                    if (fu == .forbidden) {
                        if (path_len < path.len) {
                            path[path_len] = fname;
                            return explainForbiddenTypeRec(fty, zcu, stack, depth + 1, path, path_len + 1, buf);
                        }
                        return explainForbiddenTypeRec(fty, zcu, stack, depth + 1, path, path_len, buf);
                    }
                    if (fu != .value) {
                        return formatForbiddenReason(buf, p, "packed struct field '{s}' requires Value type (got {s})", .{ fname, universeDisplayName(fu) });
                    }
                }
                return formatForbiddenReason(buf, p, "forbidden packed struct", .{});
            }
            if (!ZestCommon.structFieldsAreResolved(st, ip)) {
                return formatForbiddenReason(buf, p, "unresolved struct layout", .{});
            }
            var owner_field: ?[]const u8 = null;
            var ref_field: ?[]const u8 = null;
            for (ftypes, 0..) |fty_ip, fi| {
                const fname = if (fi < fnames.len) fnames[fi].toSlice(ip) else "?";
                const fty: Type = .fromInterned(fty_ip);
                var cstack = stack.*;
                switch (classifyTypeRec(fty, zcu, null, &cstack, depth + 1)) {
                    .value => {},
                    .owner => if (owner_field == null) {
                        owner_field = fname;
                    },
                    .ref, .view => if (ref_field == null) {
                        ref_field = fname;
                    },
                    .forbidden => {
                        if (path_len < path.len) {
                            path[path_len] = fname;
                            return explainForbiddenTypeRec(fty, zcu, stack, depth + 1, path, path_len + 1, buf);
                        }
                        return explainForbiddenTypeRec(fty, zcu, stack, depth + 1, path, path_len, buf);
                    },
                }
            }
            if (owner_field != null and ref_field != null) {
                return formatForbiddenReason(buf, p, "struct mixes Owner field '{s}' with Ref/View field '{s}'", .{ owner_field.?, ref_field.? });
            }
            return formatForbiddenReason(buf, p, "forbidden struct type", .{});
        },
        .@"union" => {
            const un = ip.loadUnionType(key_ip);
            const ftypes = un.field_types.get(ip);
            if (un.layout == .@"packed") {
                for (ftypes, 0..) |fty_ip, fi| {
                    if (fty_ip == .none) return formatForbiddenReason(buf, p, "unresolved packed union field", .{});
                    const fty: Type = .fromInterned(fty_ip);
                    var cstack = stack.*;
                    const fu = classifyTypeRec(fty, zcu, null, &cstack, depth + 1);
                    if (fu == .forbidden) return explainForbiddenTypeRec(fty, zcu, stack, depth + 1, path, path_len, buf);
                    if (fu != .value) return formatForbiddenReason(buf, p, "packed union field {d} requires Value type (got {s})", .{ fi, universeDisplayName(fu) });
                }
                return formatForbiddenReason(buf, p, "forbidden packed union", .{});
            }
            if (!ZestCommon.unionFieldsAreResolved(un, ip)) {
                return formatForbiddenReason(buf, p, "unresolved union layout", .{});
            }
            if (un.tag_usage != .tagged) {
                return formatForbiddenReason(buf, p, "untagged bare union", .{});
            }
            var owner_idx: ?usize = null;
            var ref_idx: ?usize = null;
            for (ftypes, 0..) |fty_ip, fi| {
                const fty: Type = .fromInterned(fty_ip);
                var cstack = stack.*;
                switch (classifyTypeRec(fty, zcu, null, &cstack, depth + 1)) {
                    .value => {},
                    .owner => if (owner_idx == null) {
                        owner_idx = fi;
                    },
                    .ref, .view => if (ref_idx == null) {
                        ref_idx = fi;
                    },
                    .forbidden => return explainForbiddenTypeRec(fty, zcu, stack, depth + 1, path, path_len, buf),
                }
            }
            if (owner_idx != null and ref_idx != null) {
                return formatForbiddenReason(buf, p, "union mixes Owner payload with Ref/View payload", .{});
            }
            return formatForbiddenReason(buf, p, "forbidden union type", .{});
        },
        .@"fn" => return formatForbiddenReason(buf, p, "function pointer", .{}),
        .@"opaque" => return formatForbiddenReason(buf, p, "opaque pointee '*anyopaque'", .{}),
        else => return formatForbiddenReason(buf, p, "unsupported type kind '{s}'", .{@tagName(u.zigTypeTag(zcu))}),
    }
}

const PlaceRoot = union(enum) {
    alloc: Air.Inst.Index,
    param: u32,

    fn eql(a: PlaceRoot, b: PlaceRoot) bool {
        return switch (a) {
            .alloc => |ia| switch (b) {
                .alloc => |ib| ia == ib,
                .param => false,
            },
            .param => |pa| switch (b) {
                .param => |pb| pa == pb,
                .alloc => false,
            },
        };
    }
};

const PlaceStep = union(enum) {
    field: u32,
    mal_col: u32,
    elem_const: u64,
    elem_dyn,
    slice_range: struct { start: u64, end: ?u64 },
    slice_len,
    slice_ptr,
    opt_payload,
    err_payload,
    /// Crossing from an owning heap container/Box header (`Box`, `OwnedSlice`, `ArrayList`,
    /// `HashMap`) into its heap-allocated element storage (e.g. `Box.get`/`getMut`,
    /// `HashMap.getPtr`/`getEntry`/`values`, `ArrayList.lastPtr`, `OwnedSlice.slice`).
    /// Still overlaps the whole container for borrow/deinit exclusivity, while distinguishing
    /// heap-interior elements from directly-tracked local stack `OwnerKey` slots.
    heap_deref,
    /// Disjoint bump-allocated region minted by a single `std.zest.Arena` allocation
    /// call (`create`/`alloc`/`dupe`/`dupeZ`/`allocBytes`), keyed by the AIR call
    /// instruction index. Distinct allocation calls do not overlap each other, while
    /// every allocation overlaps the whole `Arena` (so `reset()`/`deinit()` conflict
    /// with any live arena borrow) and overlaps itself (catching `swap(a, a)` aliasing).
    arena_alloc: u32,
    /// Read-only metadata query on `std.zest.Arena` (`bytesUsed`/`capacity`/
    /// `chunkCount`/`stats`). Disjoint from `.arena_alloc(_)`, while still overlapping
    /// whole-place `Arena` borrows (`reset`/`deinit`/`*Arena`).
    arena_meta,

    const Range = struct { start: u64, end: ?u64 };

    fn asRange(self: PlaceStep) ?Range {
        return switch (self) {
            .elem_const => |c| .{ .start = c, .end = if (c < std.math.maxInt(u64)) c + 1 else null },
            .elem_dyn => .{ .start = 0, .end = null },
            .slice_range => |r| .{ .start = r.start, .end = r.end },
            else => null,
        };
    }
};

const Place = struct {
    root: PlaceRoot,
    steps: [16]PlaceStep = undefined,
    len: u8 = 0,
    is_mut: bool = false,
    readonly_view: bool = false,
    /// True when this place is a transitive read-only backing borrow carried by a mutable
    /// cursor or interface over a read-only-borrowed View (e.g. `backing` behind
    /// `SpanReader { span: []const u8, pos: usize }` or `iface: Reader = &span_reader`).
    /// Keeps `backing` immutable while live without falsely marking `backing` as mutated
    /// when the cursor's own mutable methods are invoked.
    transitive_ro_backing: bool = false,
    truncated: bool = false,
    holder: ?Air.Inst.Index = null,

    fn push(self: *Place, step: PlaceStep) bool {
        if (self.len >= self.steps.len) return false;
        self.steps[self.len] = step;
        self.len += 1;
        return true;
    }

    fn eql(a: Place, b: Place) bool {
        if (!PlaceRoot.eql(a.root, b.root) or
            a.len != b.len or
            a.truncated != b.truncated or
            a.is_mut != b.is_mut or
            a.readonly_view != b.readonly_view or
            a.transitive_ro_backing != b.transitive_ro_backing)
        {
            return false;
        }
        for (a.steps[0..a.len], b.steps[0..b.len]) |sa, sb| {
            if (!std.meta.eql(sa, sb)) return false;
        }
        return true;
    }

    fn overlaps(a: Place, b: Place) bool {
        if (!a.root.eql(b.root)) return false;
        const n = @min(a.len, b.len);
        for (0..n) |i| {
            const sa = a.steps[i];
            const sb = b.steps[i];
            if (sa.asRange()) |ra| {
                if (sb.asRange()) |rb| {
                    if (ra.end) |ea| if (ea <= rb.start) return false;
                    if (rb.end) |eb| if (eb <= ra.start) return false;
                    continue;
                }
            }
            switch (sa) {
                .field => |fa| switch (sb) {
                    .field => |fb| if (fa != fb) return false,
                    else => {},
                },
                .mal_col => |ca| switch (sb) {
                    .mal_col => |cb| if (ca != cb) return false,
                    else => {},
                },
                .slice_len => switch (sb) {
                    .slice_ptr => return false,
                    else => {},
                },
                .slice_ptr => switch (sb) {
                    .slice_len => return false,
                    else => {},
                },
                .arena_alloc => |ia| switch (sb) {
                    .arena_alloc => |ib| if (ia != ib) return false,
                    .arena_meta => return false,
                    else => {},
                },
                .arena_meta => switch (sb) {
                    .arena_alloc => return false,
                    else => {},
                },
                else => {},
            }
        }
        return true;
    }
};

const ActiveBorrow = struct {
    place: Place,
    holder: Air.Inst.Index,
    /// Optional secondary instruction whose uses also govern this borrow's
    /// lifetime (e.g. when a borrow is held by a spill slot or reused holder
    /// via `recordBorrowExp` while direct SSA uses remain live).
    exp_inst: ?Air.Inst.Index = null,
    expires_at: u32,
    is_reservation: bool = false,
    named_borrow: ?[]const u8 = null,
    origin_loc: ?ZestCommon.DbgLoc = null,
};

const DbgStmtEntry = struct {
    pos: u32,
    nav: InternPool.Nav.Index,
    dbg: DbgPos,
};

const LoopRange = struct {
    start: u32,
    end: u32,
};

/// Affine ownership lattice for local heap/task owners.
///
/// Why: Structured concurrency handles (`Future`, `TaskGroup`, `Io.Group`) support the
/// canonical Zig 0.17 pattern `defer x.cancel(io); ... try x.await(io);` where `await`
/// joins all tasks on the happy path and `defer cancel` runs as an idempotent no-op
/// afterward. Modeling `.awaited` and `.live_or_awaited` separately from `.moved` lets
/// `defer cancel` after `await` succeed while still rejecting double `await`, double
/// `cancel`, `await` after `cancel`, spawning after `await`, and leaking on any branch.
const OwnerState = enum(u8) {
    uninit,
    live,
    moved,
    maybe_live,
    uninit_or_moved,
    awaited,
    live_or_awaited,

    fn isDead(s: OwnerState) bool {
        return s == .uninit or s == .moved or s == .uninit_or_moved;
    }

    fn join(a: OwnerState, b: OwnerState) OwnerState {
        if (a == b) return a;
        if ((a == .live or a == .awaited or a == .live_or_awaited) and
            (b == .live or b == .awaited or b == .live_or_awaited))
        {
            return .live_or_awaited;
        }
        if ((isDead(a) or a == .awaited) and (isDead(b) or b == .awaited)) {
            return .uninit_or_moved;
        }
        return .maybe_live;
    }

    fn needsDeinit(s: OwnerState) bool {
        return s == .live or s == .maybe_live or s == .live_or_awaited;
    }
};

const OwnerSubKind = enum(u8) {
    field,
    elem,
};

const OwnerSubStep = struct {
    kind: OwnerSubKind,
    idx: u32,
};

const max_owner_depth = 4;
const max_field_write_depth = 8;

const AggElemKey = struct {
    inst: Air.Inst.Index,
    idx: u32,
};

const FieldWriteKey = struct {
    alloc: Air.Inst.Index,
    steps: [max_field_write_depth]OwnerSubStep = @splat(.{ .kind = .field, .idx = 0 }),
    len: u8 = 0,

    fn matchesPrefix(self: FieldWriteKey, prefix: []const OwnerSubStep) bool {
        if (self.len < prefix.len) return false;
        for (prefix, 0..) |ps, i| {
            if (self.steps[i].kind != ps.kind or self.steps[i].idx != ps.idx) return false;
        }
        return true;
    }

    fn isStrictAncestorOf(self: FieldWriteKey, prefix: []const OwnerSubStep) bool {
        if (self.len >= prefix.len) return false;
        for (0..self.len) |i| {
            if (self.steps[i].kind != prefix[i].kind or self.steps[i].idx != prefix[i].idx) return false;
        }
        return true;
    }

    fn eql(a: FieldWriteKey, b: FieldWriteKey) bool {
        if (a.alloc != b.alloc or a.len != b.len) return false;
        for (0..a.len) |i| {
            if (a.steps[i].kind != b.steps[i].kind or a.steps[i].idx != b.steps[i].idx) return false;
        }
        return true;
    }
};

const FieldPlaceEntry = struct {
    key: FieldWriteKey,
    place: Place,
    is_mut_ref: bool,

    fn eql(a: FieldPlaceEntry, b: FieldPlaceEntry) bool {
        if (!FieldWriteKey.eql(a.key, b.key) or
            !PlaceRoot.eql(a.place.root, b.place.root) or
            a.place.len != b.place.len or
            a.is_mut_ref != b.is_mut_ref)
        {
            return false;
        }
        for (a.place.steps[0..a.place.len], b.place.steps[0..b.place.len]) |as, bs| {
            if (!std.meta.eql(as, bs)) return false;
        }
        return true;
    }
};

const UseEvent = struct {
    inst: Air.Inst.Index,
    pos: u32,
};

const OwnerKey = struct {
    alloc: Air.Inst.Index,
    steps: [max_owner_depth]OwnerSubStep = @splat(.{ .kind = .field, .idx = 0 }),
    len: u8 = 0,

    fn matchesPrefix(self: OwnerKey, prefix: []const OwnerSubStep) bool {
        if (self.len < prefix.len) return false;
        for (prefix, 0..) |ps, i| {
            if (self.steps[i].kind != ps.kind or self.steps[i].idx != ps.idx) return false;
        }
        return true;
    }

    fn isStrictAncestorOf(self: OwnerKey, prefix: []const OwnerSubStep) bool {
        if (self.len >= prefix.len) return false;
        for (0..self.len) |i| {
            if (self.steps[i].kind != prefix[i].kind or self.steps[i].idx != prefix[i].idx) return false;
        }
        return true;
    }

    fn eql(a: OwnerKey, b: OwnerKey) bool {
        if (a.alloc != b.alloc or a.len != b.len) return false;
        for (0..a.len) |i| {
            if (a.steps[i].kind != b.steps[i].kind or a.steps[i].idx != b.steps[i].idx) return false;
        }
        return true;
    }
};

const OwnerMap = std.AutoArrayHashMapUnmanaged(OwnerKey, OwnerState);

const ScopeBorrow = struct {
    scope_key: OwnerKey,
    place: Place,
    is_sync: bool,
    origin_loc: ?ZestCommon.DbgLoc = null,

    fn eql(a: ScopeBorrow, b: ScopeBorrow) bool {
        return OwnerKey.eql(a.scope_key, b.scope_key) and
            a.is_sync == b.is_sync and
            Place.eql(a.place, b.place);
    }
};

/// Borrowed place captured by an in-flight `Future` SSA value before it is stored into
/// a local `alloc` slot (where it becomes a `ScopeBorrow` anchored to that slot's `OwnerKey`).
///
/// Why: `io.async`/`zest.async`/`io.concurrent`/`zest.concurrent` return `Future(T)` by value
/// (often wrapped in `ConcurrentError!Future(T)` and unwrapped via `try` before `store`).
/// Tracking pending borrows on the SSA instruction lets us both attach them cleanly on `store`
/// and reject `return zest.async(io, work, .{&local});` before any local slot even exists.
const PendingScopeBorrow = struct {
    place: Place,
    is_sync: bool,
    origin_loc: ZestCommon.DbgLoc,

    fn eql(a: PendingScopeBorrow, b: PendingScopeBorrow) bool {
        return a.is_sync == b.is_sync and Place.eql(a.place, b.place);
    }
};

const LoopMutPlace = struct {
    place: Place,
    allow_sync: bool,
};

const LoopEntry = struct {
    loop_inst: Air.Inst.Index,
    entry_owners: OwnerMap,
    entry_consumed_ssa: std.AutoHashMapUnmanaged(Air.Inst.Index, void) = .empty,
    stored_owners: std.ArrayListUnmanaged(OwnerKey) = .empty,
    entry_scope_borrows: std.ArrayListUnmanaged(ScopeBorrow) = .empty,
    loop_mut_places: std.ArrayListUnmanaged(LoopMutPlace) = .empty,

    fn deinit(self: *LoopEntry, gpa: std.mem.Allocator) void {
        self.entry_owners.deinit(gpa);
        self.entry_consumed_ssa.deinit(gpa);
        self.stored_owners.deinit(gpa);
        self.entry_scope_borrows.deinit(gpa);
        self.loop_mut_places.deinit(gpa);
    }
};

const StoreLhsInfo = struct {
    store_pos: u32,
    count: u32,
};

/// Records a `.memmove(lhs, rhs)` instruction discovered during `prescanBody` so
/// exclusivity checking can exempt the paired `lhs`/`rhs` slices from conflicting with
/// each other (Zig `@memmove` is explicitly defined on overlapping memory regions) while
/// still rejecting unrelated live borrows, `Scope` borrows, and overlapping `@memcpy`.
const MemmovePair = struct {
    pos: u32,
    lhs: Air.Inst.Ref,
    rhs: Air.Inst.Ref,
};

/// Records an affine heap owner consumed by a fallible `std` container/Box insertion
/// (`Box.init`, `ArrayList.append`/`insert`, `HashMap.putNoClobber`/`fetchPut`,
/// `OwnedSlice.fromArrayList`) so the error branch of `try` / `catch` restores ownership
/// back to the caller (enforcing `errdefer x.deinit(alloc)` and catching OOM leaks).
const ErrRestoredOwner = struct {
    /// Exact `OwnerKey`s that transitioned out of a `needsDeinit()` state during a
    /// fallible `std` owner-consuming call, so restoring on error never spuriously
    /// revives already-null or `.empty` sibling fields/containers.
    keys: [8]OwnerKey = undefined,
    key_len: u8 = 0,
    /// Overflow fallback when > 8 keys transitioned simultaneously.
    place: ?Place = null,
    ssa_inst: ?Air.Inst.Index = null,
    ssa_loc: ?ZestCommon.DbgLoc = null,

    fn isEmpty(self: ErrRestoredOwner) bool {
        return self.key_len == 0 and self.place == null and self.ssa_inst == null;
    }
};

/// Verified compiler-synthesized interface vtable method call (`iface.method(args...)`).
const InterfaceDispatchInfo = struct {
    iface_ptr: Air.Inst.Ref,
    iface_ty: Type,
    method_idx: u32,
};

const CoreChecker = struct {
    pt: Zcu.PerThread,
    zcu: *Zcu,
    air: *const Air,
    anal_unit: InternPool.AnalUnit,
    owner_nav: InternPool.Nav.Index,
    cur_nav: InternPool.Nav.Index,
    cur_dbg: ?DbgPos = null,
    cur_is_core: bool = true,
    borrow_src_param: ?u32 = null,
    param_idx: u32 = 0,
    ret_checked: bool = false,

    // Liveness pre-scan positions & last-use tracking.
    cur_pos: u32 = 0,
    def_pos: std.AutoHashMapUnmanaged(Air.Inst.Index, u32) = .empty,
    last_use: std.AutoHashMapUnmanaged(Air.Inst.Index, u32) = .empty,
    use_events: std.ArrayListUnmanaged(UseEvent) = .empty,
    body_ranges: std.AutoHashMapUnmanaged(usize, LoopRange) = .empty,
    dbg_stmts: std.ArrayListUnmanaged(DbgStmtEntry) = .empty,
    loop_ranges: std.ArrayListUnmanaged(LoopRange) = .empty,
    store_lhs_insts: std.AutoHashMapUnmanaged(Air.Inst.Index, StoreLhsInfo) = .empty,
    memmove_pairs: std.ArrayListUnmanaged(MemmovePair) = .empty,
    /// Tracks `.load` SSA values whose direct runtime uses are exclusively
    /// const-widening `ptr_cast`s (`[]T -> []const T`, `*T -> *const T`) plus
    /// read-only metadata (`slice_len`, `dbg_var_val`), so `.load` can downgrade
    /// its active borrow from mutable to shared (`is_mut = false`).
    load_has_const_cast: std.AutoHashMapUnmanaged(Air.Inst.Index, void) = .empty,
    load_has_other_use: std.AutoHashMapUnmanaged(Air.Inst.Index, void) = .empty,
    /// Tracks `.load` SSA values of heap-owner types whose direct runtime uses are
    /// exclusively `arg[0]` of a verified non-consuming or mut-borrow `std` container
    /// method (e.g. `list.items[i].count()`, `box.get().len()`), so legitimate header
    /// reads on indirect container elements succeed while true by-value copies fail.
    owner_load_std_method_use: std.AutoHashMapUnmanaged(Air.Inst.Index, void) = .empty,
    owner_load_other_use: std.AutoHashMapUnmanaged(Air.Inst.Index, void) = .empty,
    /// Exact receiver instruction (`arg[0]`) for an inlined non-consuming/mut-borrow
    /// `std` container method during `prescanBody`, so only that receiver gets
    /// `.std_owner_method_recv` rather than unrelated loads inside the inlined body.
    prescan_std_owner_recv: ?Air.Inst.Index = null,
    /// Tracks pointer instructions consumed by anything other than a direct read
    /// (`.load`, `.ptr_slice_len_ptr`, const-widening `.ptr_cast`, or debug meta),
    /// preventing mutations or mutable-pointer escapes of container header fields.
    ptr_non_read_use: std.AutoHashMapUnmanaged(Air.Inst.Index, void) = .empty,
    container_header_ptrs: std.AutoHashMapUnmanaged(Air.Inst.Index, Type) = .empty,
    /// Exact direct operand use count per AIR instruction recorded during `prescanBody`
    /// (excluding transitive liveness walks), used to verify interface dispatch chains.
    direct_use_counts: std.AutoHashMapUnmanaged(Air.Inst.Index, u32) = .empty,
    /// Compiler-synthesized interface vtable dispatch calls (`iface.method(args...)`)
    /// verified by `prescanInterfaceDispatches`.
    iface_dispatch_calls: std.AutoHashMapUnmanaged(Air.Inst.Index, InterfaceDispatchInfo) = .empty,
    /// Intermediate AIR instructions belonging exclusively to a verified interface vtable
    /// dispatch chain (`struct_field_ptr` on `ptr`/`vtable`, loads, optional const ptr_cast).
    iface_dispatch_insts: std.AutoHashMapUnmanaged(Air.Inst.Index, void) = .empty,

    // Local exclusivity & second-class ref tracking.
    alloc_writes: std.AutoHashMapUnmanaged(Air.Inst.Index, u32) = .empty,
    field_writes: std.AutoHashMapUnmanaged(FieldWriteKey, u32) = .empty,
    field_places: std.ArrayListUnmanaged(FieldPlaceEntry) = .empty,
    param_insts: std.AutoHashMapUnmanaged(Air.Inst.Index, u32) = .empty,
    param_is_mut: std.AutoHashMapUnmanaged(u32, bool) = .empty,
    /// True when checking a synthetic `__zest_default_<name>` body whose interface
    /// method was declared `self: *const Self`: treats param 0 (`self: Self`) as a
    /// `readonly_view` so mutating calls, mutable escapes, and mutable downcasts fail.
    param0_is_ro_iface_default: bool = false,
    named_allocs: std.AutoHashMapUnmanaged(Air.Inst.Index, void) = .empty,
    alloc_names: std.AutoHashMapUnmanaged(Air.Inst.Index, []const u8) = .empty,
    spilled_ssas: std.AutoHashMapUnmanaged(Air.Inst.Index, Air.Inst.Index) = .empty,
    const_spill_cands: std.AutoHashMapUnmanaged(Air.Inst.Index, ConstOwnerSpillCand) = .empty,
    const_spill_casts: std.AutoHashMapUnmanaged(Air.Inst.Index, Air.Inst.Index) = .empty,
    const_owner_spills: std.AutoHashMapUnmanaged(Air.Inst.Index, Air.Inst.Index) = .empty,
    ssa_const_spills: std.AutoHashMapUnmanaged(Air.Inst.Index, std.ArrayListUnmanaged(Air.Inst.Index)) = .empty,
    slot_places: std.AutoHashMapUnmanaged(Air.Inst.Index, Place) = .empty,
    ssa_places: std.AutoHashMapUnmanaged(Air.Inst.Index, Place) = .empty,
    alt_places: std.AutoHashMapUnmanaged(Air.Inst.Index, std.ArrayListUnmanaged(Place)) = .empty,
    agg_elem_places: std.AutoHashMapUnmanaged(AggElemKey, Place) = .empty,
    unknown_origin_insts: std.AutoHashMapUnmanaged(Air.Inst.Index, void) = .empty,
    allocator_origins: std.AutoHashMapUnmanaged(Air.Inst.Index, Place) = .empty,
    allocator_alt_origins: std.AutoHashMapUnmanaged(Air.Inst.Index, std.ArrayListUnmanaged(Place)) = .empty,
    borrow_parent: std.AutoHashMapUnmanaged(Air.Inst.Index, Air.Inst.Index) = .empty,
    active_borrows: std.ArrayListUnmanaged(ActiveBorrow) = .empty,
    scope_borrows: std.ArrayListUnmanaged(ScopeBorrow) = .empty,
    pending_future_borrows: std.AutoHashMapUnmanaged(Air.Inst.Index, std.ArrayListUnmanaged(PendingScopeBorrow)) = .empty,
    blk_pending_future_borrows: std.AutoHashMapUnmanaged(Air.Inst.Index, std.ArrayListUnmanaged(PendingScopeBorrow)) = .empty,

    // Affine heap owner tracking + block break & loop entry join states.
    owners: OwnerMap = .empty,
    owner_locs: std.AutoHashMapUnmanaged(OwnerKey, ZestCommon.DbgLoc) = .empty,
    ssa_owners: std.AutoHashMapUnmanaged(Air.Inst.Index, void) = .empty,
    ssa_owner_locs: std.AutoHashMapUnmanaged(Air.Inst.Index, ZestCommon.DbgLoc) = .empty,
    consumed_ssa_owners: std.AutoHashMapUnmanaged(Air.Inst.Index, ZestCommon.DbgLoc) = .empty,
    err_uninit_owners: std.AutoHashMapUnmanaged(Air.Inst.Index, Place) = .empty,
    err_restored_owners: std.AutoHashMapUnmanaged(Air.Inst.Index, ErrRestoredOwner) = .empty,
    ret_ptr_moved: std.ArrayListUnmanaged(Place) = .empty,
    ret_ptr_err_restored: std.ArrayListUnmanaged(ErrRestoredOwner) = .empty,
    ret_ptr_ref_places: std.ArrayListUnmanaged(Place) = .empty,
    ret_ptr_unknown_origin: bool = false,
    ret_ptr_alloc_origins: std.ArrayListUnmanaged(Place) = .empty,
    ret_ptr_has_static_store: bool = false,
    ssa_static_refs: std.AutoHashMapUnmanaged(Air.Inst.Index, void) = .empty,
    slot_all_static: std.AutoHashMapUnmanaged(Air.Inst.Index, bool) = .empty,
    blk_all_static: std.AutoHashMapUnmanaged(Air.Inst.Index, bool) = .empty,
    blk_joins: std.AutoHashMapUnmanaged(Air.Inst.Index, OwnerMap) = .empty,
    blk_ssa_owners: std.AutoHashMapUnmanaged(Air.Inst.Index, void) = .empty,
    blk_live_ssa_joins: std.AutoHashMapUnmanaged(Air.Inst.Index, std.AutoHashMapUnmanaged(Air.Inst.Index, void)) = .empty,
    blk_consumed_ssa_joins: std.AutoHashMapUnmanaged(Air.Inst.Index, std.AutoHashMapUnmanaged(Air.Inst.Index, ZestCommon.DbgLoc)) = .empty,
    blk_err_uninit: std.AutoHashMapUnmanaged(Air.Inst.Index, Place) = .empty,
    blk_err_restored: std.AutoHashMapUnmanaged(Air.Inst.Index, ErrRestoredOwner) = .empty,
    blk_scope_joins: std.AutoHashMapUnmanaged(Air.Inst.Index, std.ArrayListUnmanaged(ScopeBorrow)) = .empty,
    blk_places: std.AutoHashMapUnmanaged(Air.Inst.Index, ?Place) = .empty,
    blk_alt_places: std.AutoHashMapUnmanaged(Air.Inst.Index, std.ArrayListUnmanaged(Place)) = .empty,
    blk_unknown_origins: std.AutoHashMapUnmanaged(Air.Inst.Index, void) = .empty,
    blk_alloc_origins: std.AutoHashMapUnmanaged(Air.Inst.Index, std.ArrayListUnmanaged(Place)) = .empty,
    /// Per-block join of local write & `slot_all_static` state across `.br` edges so
    /// RLS `if`/`switch` blocks that branch into a local slot never drop a non-static
    /// arm's write state when a sibling arm stores a static/error value.
    blk_write_joins: std.AutoHashMapUnmanaged(Air.Inst.Index, WriteState) = .empty,
    /// Per-block join of `ret_ptr` borrow/static provenance across `.br` edges so
    /// sret `if`/`switch` expressions preserve every branch's origins without letting
    /// early-return branches leak into sibling paths.
    blk_ret_ptr_joins: std.AutoHashMapUnmanaged(Air.Inst.Index, RetPtrOriginState) = .empty,
    loop_snapshots: std.ArrayListUnmanaged(LoopEntry) = .empty,

    fn deinit(self: *CoreChecker) void {
        const gpa = self.zcu.gpa;
        self.def_pos.deinit(gpa);
        self.last_use.deinit(gpa);
        self.use_events.deinit(gpa);
        self.body_ranges.deinit(gpa);
        self.dbg_stmts.deinit(gpa);
        self.loop_ranges.deinit(gpa);
        self.store_lhs_insts.deinit(gpa);
        self.memmove_pairs.deinit(gpa);
        self.load_has_const_cast.deinit(gpa);
        self.load_has_other_use.deinit(gpa);
        self.owner_load_std_method_use.deinit(gpa);
        self.owner_load_other_use.deinit(gpa);
        self.ptr_non_read_use.deinit(gpa);
        self.container_header_ptrs.deinit(gpa);
        self.direct_use_counts.deinit(gpa);
        self.iface_dispatch_calls.deinit(gpa);
        self.iface_dispatch_insts.deinit(gpa);
        self.alloc_writes.deinit(gpa);
        self.field_writes.deinit(gpa);
        self.field_places.deinit(gpa);
        self.param_insts.deinit(gpa);
        self.param_is_mut.deinit(gpa);
        self.named_allocs.deinit(gpa);
        self.alloc_names.deinit(gpa);
        self.spilled_ssas.deinit(gpa);
        self.const_spill_cands.deinit(gpa);
        self.const_spill_casts.deinit(gpa);
        self.const_owner_spills.deinit(gpa);
        var scsit = self.ssa_const_spills.valueIterator();
        while (scsit.next()) |l| l.deinit(gpa);
        self.ssa_const_spills.deinit(gpa);
        self.slot_places.deinit(gpa);
        self.ssa_places.deinit(gpa);
        var apit = self.alt_places.valueIterator();
        while (apit.next()) |l| l.deinit(gpa);
        self.alt_places.deinit(gpa);
        self.agg_elem_places.deinit(gpa);
        self.unknown_origin_insts.deinit(gpa);
        self.allocator_origins.deinit(gpa);
        var aoit = self.allocator_alt_origins.valueIterator();
        while (aoit.next()) |l| l.deinit(gpa);
        self.allocator_alt_origins.deinit(gpa);
        self.borrow_parent.deinit(gpa);
        self.active_borrows.deinit(gpa);
        self.scope_borrows.deinit(gpa);
        var pfbit = self.pending_future_borrows.valueIterator();
        while (pfbit.next()) |l| l.deinit(gpa);
        self.pending_future_borrows.deinit(gpa);
        var bpfbit = self.blk_pending_future_borrows.valueIterator();
        while (bpfbit.next()) |l| l.deinit(gpa);
        self.blk_pending_future_borrows.deinit(gpa);
        self.owners.deinit(gpa);
        self.owner_locs.deinit(gpa);
        self.ssa_owners.deinit(gpa);
        self.ssa_owner_locs.deinit(gpa);
        self.consumed_ssa_owners.deinit(gpa);
        self.err_uninit_owners.deinit(gpa);
        self.err_restored_owners.deinit(gpa);
        self.ret_ptr_moved.deinit(gpa);
        self.ret_ptr_err_restored.deinit(gpa);
        self.ret_ptr_ref_places.deinit(gpa);
        self.ret_ptr_alloc_origins.deinit(gpa);
        self.ssa_static_refs.deinit(gpa);
        self.slot_all_static.deinit(gpa);
        self.blk_all_static.deinit(gpa);
        var it = self.blk_joins.valueIterator();
        while (it.next()) |m| m.deinit(gpa);
        self.blk_joins.deinit(gpa);
        self.blk_ssa_owners.deinit(gpa);
        var blit = self.blk_live_ssa_joins.valueIterator();
        while (blit.next()) |m| m.deinit(gpa);
        self.blk_live_ssa_joins.deinit(gpa);
        var bcit = self.blk_consumed_ssa_joins.valueIterator();
        while (bcit.next()) |m| m.deinit(gpa);
        self.blk_consumed_ssa_joins.deinit(gpa);
        self.blk_err_uninit.deinit(gpa);
        self.blk_err_restored.deinit(gpa);
        var bsit = self.blk_scope_joins.valueIterator();
        while (bsit.next()) |l| l.deinit(gpa);
        self.blk_scope_joins.deinit(gpa);
        self.blk_places.deinit(gpa);
        var ait = self.blk_alt_places.valueIterator();
        while (ait.next()) |l| l.deinit(gpa);
        self.blk_alt_places.deinit(gpa);
        self.blk_unknown_origins.deinit(gpa);
        var baoit = self.blk_alloc_origins.valueIterator();
        while (baoit.next()) |l| l.deinit(gpa);
        self.blk_alloc_origins.deinit(gpa);
        var bwit = self.blk_write_joins.valueIterator();
        while (bwit.next()) |w| w.deinit(gpa);
        self.blk_write_joins.deinit(gpa);
        var brpit = self.blk_ret_ptr_joins.valueIterator();
        while (brpit.next()) |r| r.deinit(gpa);
        self.blk_ret_ptr_joins.deinit(gpa);
        for (self.loop_snapshots.items) |*e| e.deinit(gpa);
        self.loop_snapshots.deinit(gpa);
    }

    fn tokenMatchesIdent(slice: []const u8, ident: []const u8) bool {
        if (std.mem.eql(u8, slice, ident)) return true;
        return slice.len == ident.len + 3 and
            std.mem.startsWith(u8, slice, "@\"") and
            slice[slice.len - 1] == '"' and
            std.mem.eql(u8, slice[2 .. slice.len - 1], ident);
    }

    fn locSourceSlice(self: *const CoreChecker, nav: InternPool.Nav.Index, dbg: ?DbgPos) ?[:0]const u8 {
        const d = dbg orelse return null;
        const ip = &self.zcu.intern_pool;
        const tracked = ip.getNav(nav).srcInst(ip);
        const resolved = tracked.resolveFull(ip) orelse return null;
        const file = self.zcu.fileByIndex(resolved.file);
        const source = file.getSource(self.zcu) catch return null;
        const target_line = self.zcu.navSrcLine(nav) + d.line;
        var byte_off: usize = 0;
        var line_num: u32 = 0;
        while (line_num < target_line and byte_off < source.len) : (byte_off += 1) {
            if (source[byte_off] == '\n') line_num += 1;
        }
        byte_off += d.column;
        if (byte_off >= source.len) return null;
        return source[byte_off..];
    }

    fn locStartsWithIdent(self: *const CoreChecker, ident: []const u8) bool {
        const rest = self.locSourceSlice(self.cur_nav, self.cur_dbg) orelse return false;
        var tok: std.zig.Tokenizer = .{ .buffer = rest, .index = 0 };
        const t = tok.next();
        if (t.tag != .identifier) return false;
        return tokenMatchesIdent(rest[t.loc.start..t.loc.end], ident);
    }

    fn locExprMentionsIdent(self: *const CoreChecker, nav: InternPool.Nav.Index, dbg: DbgPos, ident: []const u8) bool {
        const rest = self.locSourceSlice(nav, dbg) orelse return false;
        var tok: std.zig.Tokenizer = .{ .buffer = rest, .index = 0 };
        var depth: usize = 0;
        var count: usize = 0;
        while (count < 4096) : (count += 1) {
            const t = tok.next();
            switch (t.tag) {
                .eof => break,
                .l_paren, .l_brace, .l_bracket => depth += 1,
                .r_paren, .r_bracket, .r_brace => {
                    if (depth > 0) depth -= 1 else break;
                },
                .semicolon => {
                    if (depth == 0) break;
                },
                .identifier => {
                    if (tokenMatchesIdent(rest[t.loc.start..t.loc.end], ident)) return true;
                },
                else => {},
            }
        }
        return false;
    }

    fn lastMentionPos(self: *const CoreChecker, after_pos: u32, ident: []const u8) ?u32 {
        var found: ?u32 = null;
        var i: usize = self.dbg_stmts.items.len;
        while (i > 0) {
            i -= 1;
            const e = self.dbg_stmts.items[i];
            if (e.pos <= after_pos) break;
            if (e.nav != self.cur_nav) continue;
            if (self.locExprMentionsIdent(e.nav, e.dbg, ident)) {
                found = if (i + 1 < self.dbg_stmts.items.len)
                    self.dbg_stmts.items[i + 1].pos - 1
                else
                    std.math.maxInt(u32);
                break;
            }
        }
        var exp = found orelse return null;
        for (self.loop_ranges.items) |lr| {
            if (after_pos < lr.start and exp >= lr.start and exp <= lr.end and lr.end > exp) {
                exp = lr.end;
            }
        }
        return exp;
    }

    fn curDbgLoc(self: *const CoreChecker) ZestCommon.DbgLoc {
        return ZestCommon.makeDbgLoc(self.cur_nav, self.cur_dbg);
    }

    fn diagLoc(self: *const CoreChecker) Zcu.LazySrcLoc {
        return ZestCommon.resolveLoc(self.zcu, self.curDbgLoc());
    }

    fn fail(self: *const CoreChecker, comptime fmt: []const u8, args: anytype) Zcu.SemaError {
        return ZestCommon.reportError(self.zcu, self.anal_unit, self.diagLoc(), null, fmt, args);
    }

    fn failWithNote(
        self: *const CoreChecker,
        note_loc: ?ZestCommon.DbgLoc,
        note_msg: []const u8,
        comptime fmt: []const u8,
        args: anytype,
    ) Zcu.SemaError {
        const note: ?ZestCommon.Note = if (note_loc) |nl| .{
            .src_loc = ZestCommon.resolveLoc(self.zcu, nl),
            .msg = note_msg,
        } else null;
        return ZestCommon.reportError(self.zcu, self.anal_unit, self.diagLoc(), note, fmt, args);
    }

    fn checkTypeAllowed(self: *const CoreChecker, ty: Type, what: []const u8) Zcu.SemaError!TypeUniverse {
        const u = classifyTypePt(ty, self.pt);
        if (u == .forbidden) {
            var reason_buf: [768]u8 = undefined;
            const reason = explainForbiddenType(ty, self.zcu, &reason_buf);
            return self.fail("zest.core.type_wall: {s} has forbidden non-Core-Zest type '{f}': {s}", .{ what, ty.fmt(self.zcu), reason });
        }
        return u;
    }

    // --- Liveness pre-scan ---

    fn recordUseAt(self: *CoreChecker, inst: Air.Inst.Index, pos: u32) !void {
        const prev = self.last_use.get(inst) orelse 0;
        if (pos > prev) try self.last_use.put(self.zcu.gpa, inst, pos);
        try self.use_events.append(self.zcu.gpa, .{ .inst = inst, .pos = pos });
    }

    fn storeLhsChainParent(self: *const CoreChecker, inst: Air.Inst.Index) ?Air.Inst.Ref {
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        const idx = @backingInt(inst);
        return switch (tags[idx]) {
            .struct_field_ptr_index_0, .struct_field_ptr_index_1, .struct_field_ptr_index_2, .struct_field_ptr_index_3, .optional_payload_ptr, .optional_payload_ptr_set, .unwrap_errunion_payload_ptr, .errunion_payload_ptr_set, .ptr_cast => datas[idx].ty_op.operand,
            .struct_field_ptr => self.air.extraData(Air.StructField, datas[idx].ty_pl.payload).data.struct_operand,
            .slice_elem_ptr, .ptr_elem_ptr, .ptr_add, .ptr_sub => self.air.extraData(Air.Bin, datas[idx].ty_pl.payload).data.lhs,
            else => null,
        };
    }

    fn markStoreLhsChain(self: *CoreChecker, ref: Air.Inst.Ref, pos: u32) !void {
        var cur_opt = ref.toIndex();
        for (0..64) |_| {
            const cur = cur_opt orelse break;
            const gop = try self.store_lhs_insts.getOrPut(self.zcu.gpa, cur);
            if (gop.found_existing) {
                gop.value_ptr.count += 1;
                if (pos < gop.value_ptr.store_pos) gop.value_ptr.store_pos = pos;
            } else {
                gop.value_ptr.* = .{ .store_pos = pos, .count = 1 };
            }
            const prev = self.last_use.get(cur) orelse 0;
            if (pos > prev) try self.last_use.put(self.zcu.gpa, cur, pos);
            cur_opt = (self.storeLhsChainParent(cur) orelse break).toIndex();
        }
    }

    /// Classifies how an AIR instruction uses an operand during `prescanBody`, so
    /// `.load` can detect mutable slice/pointer loads consumed exclusively by
    /// const-widening `ptr_cast`s (`[]T -> []const T`, `*T -> *const T`).
    const ConstOwnerSpillCand = struct {
        rhs: ?Air.Inst.Index = null,
        store_count: u32 = 0,
        bad_use: bool = false,
    };

    const RefUseKind = enum {
        normal,
        ptr_read,
        const_widening_cast,
        readonly_meta,
        std_owner_method_recv,
        const_spill_store_lhs,
        const_spill_ptr_cast,
        const_spill_call_arg,
    };

    fn touchRef(self: *CoreChecker, ref: Air.Inst.Ref, pos: u32) !void {
        const is_std_recv = if (ref.toIndex()) |ri| self.prescan_std_owner_recv == ri else false;
        try self.touchRefWithUseKind(ref, pos, if (is_std_recv) .std_owner_method_recv else .normal);
    }

    /// Records use liveness for `ref` (walking projection/unwrap chains back to the
    /// holding borrow/alloc) and tracks whether `.load` operands have any non-const use
    /// and whether pointer instructions have any non-read use.
    fn touchRefWithUseKind(self: *CoreChecker, ref: Air.Inst.Ref, pos: u32, use_kind: RefUseKind) !void {
        const inst = ref.toIndex() orelse return;
        if (use_kind != .const_spill_store_lhs and use_kind != .const_spill_ptr_cast and use_kind != .const_widening_cast) {
            if (self.const_spill_cands.getPtr(inst)) |cand| {
                cand.bad_use = true;
            }
        }
        if (use_kind != .const_spill_call_arg and use_kind != .readonly_meta) {
            if (self.const_spill_casts.get(inst)) |parent_alloc| {
                if (self.const_spill_cands.getPtr(parent_alloc)) |cand| {
                    cand.bad_use = true;
                }
            }
        }
        switch (use_kind) {
            .const_widening_cast => {
                try self.load_has_const_cast.put(self.zcu.gpa, inst, {});
                try self.owner_load_other_use.put(self.zcu.gpa, inst, {});
            },
            .readonly_meta => {},
            .ptr_read => {
                try self.load_has_other_use.put(self.zcu.gpa, inst, {});
                try self.owner_load_other_use.put(self.zcu.gpa, inst, {});
            },
            .std_owner_method_recv => {
                try self.load_has_other_use.put(self.zcu.gpa, inst, {});
                try self.owner_load_std_method_use.put(self.zcu.gpa, inst, {});
                try self.ptr_non_read_use.put(self.zcu.gpa, inst, {});
            },
            .normal, .const_spill_store_lhs, .const_spill_ptr_cast, .const_spill_call_arg => {
                try self.load_has_other_use.put(self.zcu.gpa, inst, {});
                try self.owner_load_other_use.put(self.zcu.gpa, inst, {});
                try self.ptr_non_read_use.put(self.zcu.gpa, inst, {});
            },
        }
        try self.recordUseAt(inst, pos);
        const dup_gop = try self.direct_use_counts.getOrPutValue(self.zcu.gpa, inst, 0);
        dup_gop.value_ptr.* +|= 1;
        // Propagate liveness through projections/unwraps/loads/casts back to holding alloc/source so borrows live until last use.
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        var cur_opt: ?Air.Inst.Index = inst;
        for (0..16) |_| {
            const cur = cur_opt orelse break;
            const idx = @backingInt(cur);
            switch (tags[idx]) {
                .optional_payload_ptr, .optional_payload_ptr_set, .unwrap_errunion_payload_ptr, .errunion_payload_ptr_set, .optional_payload, .unwrap_errunion_payload, .wrap_optional, .wrap_errunion_payload, .array_to_slice, .slice_ptr, .struct_field_ptr_index_0, .struct_field_ptr_index_1, .struct_field_ptr_index_2, .struct_field_ptr_index_3 => {
                    const next = datas[idx].ty_op.operand.toIndex() orelse break;
                    try self.recordUseAt(next, pos);
                    cur_opt = next;
                },
                .array_elem_val, .slice_elem_val, .ptr_elem_val => {
                    const next = datas[idx].bin_op.lhs.toIndex() orelse break;
                    try self.recordUseAt(next, pos);
                    cur_opt = next;
                },
                .struct_field_ptr, .agg_field_val => {
                    const sf = self.air.extraData(Air.StructField, datas[idx].ty_pl.payload).data;
                    const next = sf.struct_operand.toIndex() orelse break;
                    try self.recordUseAt(next, pos);
                    cur_opt = next;
                },
                .@"try", .try_cold => {
                    const next = self.air.unwrapTry(cur).error_union.toIndex() orelse break;
                    try self.recordUseAt(next, pos);
                    cur_opt = next;
                },
                .try_ptr, .try_ptr_cold => {
                    const next = self.air.unwrapTryPtr(cur).error_union_ptr.toIndex() orelse break;
                    try self.recordUseAt(next, pos);
                    cur_opt = next;
                },
                .slice_elem_ptr, .ptr_elem_ptr, .slice, .ptr_add, .ptr_sub => {
                    const b = self.air.extraData(Air.Bin, datas[idx].ty_pl.payload).data;
                    const next = b.lhs.toIndex() orelse break;
                    try self.recordUseAt(next, pos);
                    cur_opt = next;
                },
                .load, .ptr_cast, .slice_len => {
                    if (datas[idx].ty_op.operand.toIndex()) |op_inst| {
                        var target = op_inst;
                        var target_tag = tags[@backingInt(target)];
                        if (tags[idx] == .load and target_tag == .ptr_cast) {
                            if (datas[@backingInt(target)].ty_op.operand.toIndex()) |inner| {
                                target = inner;
                                target_tag = tags[@backingInt(target)];
                            }
                        }
                        const is_const_widening_call_cast = blk_cw: {
                            if (tags[idx] != .ptr_cast) break :blk_cw false;
                            if (target_tag != .call and target_tag != .call_always_tail and target_tag != .call_never_tail and target_tag != .call_never_inline) break :blk_cw false;
                            const ip = &self.zcu.intern_pool;
                            const dst_ty = self.air.typeOfIndex(cur, ip);
                            const src_ty = self.air.typeOfIndex(target, ip);
                            break :blk_cw dst_ty.zigTypeTag(self.zcu) == .pointer and src_ty.zigTypeTag(self.zcu) == .pointer and
                                dst_ty.ptrInfo(self.zcu).flags.is_const and !src_ty.ptrInfo(self.zcu).flags.is_const;
                        };
                        if (!is_const_widening_call_cast and (target_tag == .alloc or tags[idx] != .load)) {
                            try self.recordUseAt(target, pos);
                        }
                    }
                    break;
                },
                else => break,
            }
        }
    }

    fn recordLoopSpan(self: *CoreChecker, loop_start: u32, loop_end: u32) !void {
        try self.loop_ranges.append(self.zcu.gpa, .{ .start = loop_start, .end = loop_end });
        var it = self.last_use.iterator();
        while (it.next()) |kv| {
            const d = self.def_pos.get(kv.key_ptr.*) orelse continue;
            if (d < loop_start and kv.value_ptr.* >= loop_start and loop_end > kv.value_ptr.*) {
                kv.value_ptr.* = loop_end;
            }
        }
    }

    fn prescanBody(self: *CoreChecker, body: []const Air.Inst.Index) !void {
        const body_start = self.cur_pos;
        defer if (body.len > 0) {
            self.body_ranges.put(self.zcu.gpa, @intFromPtr(body.ptr), .{ .start = body_start, .end = self.cur_pos }) catch {};
        };
        const ip = &self.zcu.intern_pool;
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        for (body) |inst| {
            const pos = self.cur_pos;
            self.cur_pos += 1;
            try self.def_pos.put(self.zcu.gpa, inst, pos);

            const idx = @backingInt(inst);
            const tag = tags[idx];
            const data = datas[idx];
            switch (tag) {
                .dbg_stmt => {
                    try self.dbg_stmts.append(self.zcu.gpa, .{
                        .pos = pos,
                        .nav = self.cur_nav,
                        .dbg = .{ .line = data.dbg_stmt.line, .column = data.dbg_stmt.column },
                    });
                },
                .dbg_empty_stmt, .arg, .unreach, .trap, .breakpoint, .inferred_alloc, .inferred_alloc_comptime, .ret_addr, .frame_addr, .err_return_trace, .ret_ptr => {},
                .alloc => {
                    const elem_ty = self.air.typeOfIndex(inst, ip).childType(self.zcu);
                    if (isHeapOwnerType(elem_ty, self.zcu) and !typeContainsInteriorCell(elem_ty, self.zcu)) {
                        try self.const_spill_cands.put(self.zcu.gpa, inst, .{});
                    }
                },

                .store, .store_safe => {
                    try self.markStoreLhsChain(data.bin_op.lhs, pos);
                    var is_cand_store_lhs = false;
                    if (data.bin_op.lhs.toIndex()) |lhs_inst| {
                        if (self.const_spill_cands.getPtr(lhs_inst)) |cand| {
                            is_cand_store_lhs = true;
                            if (data.bin_op.rhs.toIndex()) |rhs_inst| {
                                const rtag = tags[@backingInt(rhs_inst)];
                                const lhs_elem = self.air.typeOfIndex(lhs_inst, ip).childType(self.zcu);
                                const rhs_ty = self.air.typeOfIndex(rhs_inst, ip);
                                if (rtag != .load and rtag != .alloc and !self.isUndefRef(data.bin_op.rhs) and rhs_ty.eql(lhs_elem)) {
                                    cand.store_count +|= 1;
                                    cand.rhs = rhs_inst;
                                } else {
                                    cand.bad_use = true;
                                }
                            } else {
                                cand.bad_use = true;
                            }
                        }
                    }
                    try self.touchRefWithUseKind(data.bin_op.lhs, pos, if (is_cand_store_lhs) .const_spill_store_lhs else .normal);
                    try self.touchRef(data.bin_op.rhs, pos);
                },
                .memmove => {
                    try self.memmove_pairs.append(self.zcu.gpa, .{
                        .pos = pos,
                        .lhs = data.bin_op.lhs,
                        .rhs = data.bin_op.rhs,
                    });
                    try self.touchRef(data.bin_op.lhs, pos);
                    try self.touchRef(data.bin_op.rhs, pos);
                },
                .set_union_tag, .memcpy, .memset, .memset_safe, .array_elem_val, .slice_elem_val, .ptr_elem_val, .add, .add_safe, .add_optimized, .add_wrap, .add_sat, .sub, .sub_safe, .sub_optimized, .sub_wrap, .sub_sat, .mul, .mul_safe, .mul_optimized, .mul_wrap, .mul_sat, .div_float, .div_float_optimized, .div_trunc, .div_floor, .div_exact, .rem, .mod, .shl, .shl_exact, .shl_sat, .shr, .shr_exact, .bit_and, .bit_or, .xor, .cmp_lt, .cmp_lt_optimized, .cmp_lte, .cmp_lte_optimized, .cmp_eq, .cmp_eq_optimized, .cmp_gte, .cmp_gte_optimized, .cmp_gt, .cmp_gt_optimized, .cmp_neq, .cmp_neq_optimized => {
                    try self.touchRef(data.bin_op.lhs, pos);
                    try self.touchRef(data.bin_op.rhs, pos);
                },

                .ret, .ret_safe, .ret_load, .is_null, .is_non_null, .is_null_ptr, .is_non_null_ptr, .is_err, .is_non_err, .is_err_ptr, .is_non_err_ptr, .is_named_enum_value, .tag_name, .error_name, .neg, .neg_optimized, .sqrt, .sin, .cos, .tan, .exp, .exp2, .log, .log2, .log10, .floor, .ceil, .round, .trunc_float => {
                    try self.touchRef(data.un_op, pos);
                },

                .ptr_cast => {
                    const is_ro_owner_cast = blk_roc: {
                        const dst_ty = self.air.typeOfIndex(inst, ip);
                        break :blk_roc dst_ty.zigTypeTag(self.zcu) == .pointer and
                            dst_ty.ptrSize(self.zcu) == .one and
                            dst_ty.ptrInfo(self.zcu).flags.is_const;
                    };
                    if (data.ty_op.operand.toIndex()) |op_inst| {
                        if (self.const_spill_cands.getPtr(op_inst)) |cand| {
                            if (is_ro_owner_cast) {
                                try self.const_spill_casts.put(self.zcu.gpa, inst, op_inst);
                            } else {
                                cand.bad_use = true;
                            }
                        }
                    }
                    try self.touchRefWithUseKind(
                        data.ty_op.operand,
                        pos,
                        if (self.isConstWideningPtrCast(inst))
                            .const_widening_cast
                        else if (is_ro_owner_cast)
                            .const_spill_ptr_cast
                        else
                            .normal,
                    );
                },
                .slice_len => {
                    try self.touchRefWithUseKind(data.ty_op.operand, pos, .readonly_meta);
                },
                .load, .ptr_slice_len_ptr => {
                    try self.touchRefWithUseKind(data.ty_op.operand, pos, .ptr_read);
                },
                .bit_cast, .bit_cast_safe, .slice_ptr, .ptr_slice_ptr_ptr, .array_to_slice, .array_to_vector, .splat, .get_union_tag, .struct_field_ptr_index_0, .struct_field_ptr_index_1, .struct_field_ptr_index_2, .struct_field_ptr_index_3, .optional_payload, .optional_payload_ptr, .optional_payload_ptr_set, .unwrap_errunion_payload, .unwrap_errunion_payload_ptr, .errunion_payload_ptr_set, .unwrap_errunion_err, .unwrap_errunion_err_ptr, .wrap_optional, .wrap_errunion_payload, .wrap_errunion_err, .int_cast, .int_cast_safe, .error_cast, .int_from_float, .int_from_float_safe, .float_from_int, .fpext, .fptrunc, .trunc, .clz, .ctz, .popcount, .byte_swap, .bit_reverse, .not, .abs => {
                    try self.touchRef(data.ty_op.operand, pos);
                },

                .struct_field_ptr, .agg_field_val => {
                    const sf = self.air.extraData(Air.StructField, data.ty_pl.payload).data;
                    try self.touchRef(sf.struct_operand, pos);
                },
                .slice, .slice_elem_ptr, .ptr_elem_ptr, .ptr_add, .ptr_sub, .add_with_overflow, .sub_with_overflow, .mul_with_overflow, .shl_with_overflow => {
                    const b = self.air.extraData(Air.Bin, data.ty_pl.payload).data;
                    try self.touchRef(b.lhs, pos);
                    try self.touchRef(b.rhs, pos);
                },
                .aggregate_init => {
                    const len: usize = @intCast(data.ty_pl.ty.arrayLen(self.zcu));
                    const elems: []const Air.Inst.Ref = @ptrCast(self.air.extra.items[data.ty_pl.payload..][0..len]);
                    for (elems) |el| try self.touchRef(el, pos);
                },
                .union_init => {
                    const ui = self.air.extraData(Air.UnionInit, data.ty_pl.payload).data;
                    try self.touchRef(ui.init, pos);
                },
                .call, .call_always_tail, .call_never_tail, .call_never_inline => {
                    const call = self.air.unwrapCall(inst);
                    try self.touchRef(call.callee, pos);
                    const recv_is_std_owner_method = blk_sm: {
                        if (call.args.len < 1) break :blk_sm false;
                        const cnav = ZestCommon.resolveOrigCalleeNav(self.zcu, call.callee) orelse break :blk_sm false;
                        if (!ZestCommon.isStdModNav(self.zcu, cnav)) break :blk_sm false;
                        const cobj = ip.getNav(cnav);
                        const cname = cobj.name.toSlice(ip);
                        const cfqn = cobj.fqn.toSlice(ip);
                        const a0_ty = self.air.typeOf(call.args[0], ip);
                        if (ZestCommon.isPoisonOrNone(a0_ty) or a0_ty.zigTypeTag(self.zcu) == .pointer) break :blk_sm false;
                        break :blk_sm isNonConsumingStdOwnerMethod(true, cfqn, a0_ty, self.zcu, cname) or
                            isMutBorrowStdOwnerMethod(true, cfqn, a0_ty, self.zcu, cname);
                    };
                    for (call.args, 0..) |a, ai| {
                        if (ai == 0 and recv_is_std_owner_method) {
                            try self.touchRefWithUseKind(a, pos, .std_owner_method_recv);
                        } else if (a.toIndex() != null and self.const_spill_casts.contains(a.toIndex().?)) {
                            try self.touchRefWithUseKind(a, pos, .const_spill_call_arg);
                        } else {
                            try self.touchRef(a, pos);
                        }
                    }
                },
                .dbg_var_ptr => {
                    try self.touchRef(data.pl_op.operand, pos);
                    if (data.pl_op.operand.toIndex()) |vi| {
                        try self.named_allocs.put(self.zcu.gpa, vi, {});
                        const nts: Air.NullTerminatedString = @fromBackingInt(@intCast(data.pl_op.payload));
                        try self.alloc_names.put(self.zcu.gpa, vi, nts.toSlice(self.air.*));
                    }
                },
                .dbg_var_val, .dbg_arg_inline => try self.touchRefWithUseKind(data.pl_op.operand, pos, .readonly_meta),
                .select => {
                    const b = self.air.extraData(Air.Bin, data.pl_op.payload).data;
                    try self.touchRef(data.pl_op.operand, pos);
                    try self.touchRef(b.lhs, pos);
                    try self.touchRef(b.rhs, pos);
                },
                .br, .switch_dispatch => try self.touchRef(data.br.operand, pos),
                .block => try self.prescanBody(self.air.unwrapBlock(inst).body),
                .dbg_inline_block => {
                    const dbg_blk = self.air.unwrapDbgBlock(inst);
                    const saved_nav = self.cur_nav;
                    const saved_std_recv = self.prescan_std_owner_recv;
                    self.prescan_std_owner_recv = null;
                    const orig_inline_nav = ZestCommon.resolveFuncOrigNav(self.zcu, dbg_blk.func);
                    if (ZestCommon.isStdModNav(self.zcu, orig_inline_nav)) {
                        const cobj = ip.getNav(orig_inline_nav);
                        const cname = cobj.name.toSlice(ip);
                        const cfqn = cobj.fqn.toSlice(ip);
                        for (dbg_blk.body) |binst| {
                            if (tags[@backingInt(binst)] == .dbg_arg_inline) {
                                const a0 = datas[@backingInt(binst)].pl_op.operand;
                                const a0_ty = self.air.typeOf(a0, ip);
                                if (!ZestCommon.isPoisonOrNone(a0_ty) and a0_ty.zigTypeTag(self.zcu) != .pointer and
                                    (isNonConsumingStdOwnerMethod(true, cfqn, a0_ty, self.zcu, cname) or
                                        isMutBorrowStdOwnerMethod(true, cfqn, a0_ty, self.zcu, cname)))
                                {
                                    self.prescan_std_owner_recv = a0.toIndex();
                                }
                                break;
                            }
                        }
                    }
                    self.cur_nav = self.zcu.funcInfo(dbg_blk.func).owner_nav;
                    defer {
                        self.cur_nav = saved_nav;
                        self.prescan_std_owner_recv = saved_std_recv;
                    }
                    try self.prescanBody(dbg_blk.body);
                },
                .loop => {
                    const loop_start = pos;
                    try self.prescanBody(self.air.unwrapBlock(inst).body);
                    try self.recordLoopSpan(loop_start, self.cur_pos);
                },
                .@"try", .try_cold => {
                    const tr = self.air.unwrapTry(inst);
                    try self.touchRef(tr.error_union, pos);
                    try self.prescanBody(tr.else_body);
                },
                .try_ptr, .try_ptr_cold => {
                    const tp = self.air.unwrapTryPtr(inst);
                    try self.touchRef(tp.error_union_ptr, pos);
                    try self.prescanBody(tp.else_body);
                },
                .cond_br => {
                    const cb = self.air.unwrapCondBr(inst);
                    try self.touchRef(data.pl_op.operand, pos);
                    try self.prescanBody(cb.then_body);
                    try self.prescanBody(cb.else_body);
                },
                .switch_br => {
                    const sw = self.air.unwrapSwitch(inst);
                    try self.touchRef(data.pl_op.operand, pos);
                    var it = sw.iterateCases();
                    while (it.next()) |c| try self.prescanBody(c.body);
                    const eb = it.elseBody();
                    if (eb.len > 0) try self.prescanBody(eb);
                },
                .loop_switch_br => {
                    const loop_start = pos;
                    const sw = self.air.unwrapSwitch(inst);
                    try self.touchRef(data.pl_op.operand, pos);
                    var it = sw.iterateCases();
                    while (it.next()) |c| try self.prescanBody(c.body);
                    const eb = it.elseBody();
                    if (eb.len > 0) try self.prescanBody(eb);
                    try self.recordLoopSpan(loop_start, self.cur_pos);
                },
                else => {},
            }
        }
    }

    /// Identifies compiler-generated unnamed `*const` borrow spills of `const` SSA
    /// owners (e.g. `b.get()` on `const b = try Box(T).init(...)`), where an unnamed
    /// stack `.alloc` is written once with a non-load SSA owner and ONLY read through
    /// single-item `*const` `ptr_cast`s.
    ///
    /// Why: Zig requires `const` for bindings that are never mutated, and calling any
    /// `*const Self` method (`Box.get`, `Rc.strongCount`, `Rc.identity`) spills the SSA
    /// value into a temporary stack slot. Treating that spill as a read-only borrow proxy
    /// instead of a consuming move lets callers inspect a `const` owner before moving it
    /// (e.g. `Box(I).fromBox(b)`) while `consumeSsaOwner` still checks active borrows on
    /// every spill slot (`alias_conflict`), rejects post-move reads (`use_after_move`),
    /// and catches unconsumed SSA owners (`leak`).
    fn finalizeConstOwnerSpills(self: *CoreChecker) !void {
        const gpa = self.zcu.gpa;
        var it = self.const_spill_cands.iterator();
        while (it.next()) |kv| {
            const alloc_inst = kv.key_ptr.*;
            const cand = kv.value_ptr.*;
            if (cand.bad_use or cand.store_count != 1 or cand.rhs == null) continue;
            if (self.named_allocs.contains(alloc_inst)) continue;
            const rhs_inst = cand.rhs.?;
            try self.const_owner_spills.put(gpa, alloc_inst, rhs_inst);
            const gop = try self.ssa_const_spills.getOrPut(gpa, rhs_inst);
            if (!gop.found_existing) gop.value_ptr.* = .empty;
            try gop.value_ptr.append(gpa, alloc_inst);
        }
        self.const_spill_cands.clearRetainingCapacity();
        self.const_spill_casts.clearRetainingCapacity();
    }

    // --- Global & Place resolution ---

    fn unwrapGlobalAirStep(self: *const CoreChecker, cur: Air.Inst.Ref) ?Air.Inst.Ref {
        const inst = cur.toIndex() orelse return null;
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        const idx = @backingInt(inst);
        return switch (tags[idx]) {
            .struct_field_ptr_index_0, .struct_field_ptr_index_1, .struct_field_ptr_index_2, .struct_field_ptr_index_3, .ptr_cast, .ptr_slice_len_ptr, .ptr_slice_ptr_ptr, .optional_payload_ptr, .optional_payload_ptr_set, .unwrap_errunion_payload_ptr, .errunion_payload_ptr_set, .unwrap_errunion_err_ptr, .optional_payload, .unwrap_errunion_payload, .array_to_slice, .slice_ptr, .wrap_optional, .wrap_errunion_payload => datas[idx].ty_op.operand,
            .struct_field_ptr => self.air.extraData(Air.StructField, datas[idx].ty_pl.payload).data.struct_operand,
            .slice, .slice_elem_ptr, .ptr_elem_ptr => self.air.extraData(Air.Bin, datas[idx].ty_pl.payload).data.lhs,
            else => null,
        };
    }

    fn resolveGlobalNav(self: *const CoreChecker, ref: Air.Inst.Ref) ?InternPool.Nav.Index {
        const ip = &self.zcu.intern_pool;
        var cur = ref;
        for (0..16) |_| {
            if (cur.toInterned()) |ip_idx| {
                var cur_ip = ip_idx;
                for (0..16) |_| {
                    switch (ip.indexToKey(cur_ip)) {
                        .ptr => |p| switch (p.base_addr) {
                            .nav => |nav| return nav,
                            .field => |f| cur_ip = f.base,
                            .arr_elem => |e| cur_ip = e.base,
                            .opt_payload, .eu_payload => |base| cur_ip = base,
                            else => return null,
                        },
                        .slice => |s| cur_ip = s.ptr,
                        .opt => |o| cur_ip = if (o.val != .none) o.val else return null,
                        .error_union => |eu| switch (eu.val) {
                            .payload => |p| cur_ip = p,
                            else => return null,
                        },
                        else => return null,
                    }
                }
                return null;
            }
            cur = self.unwrapGlobalAirStep(cur) orelse return null;
        }
        return null;
    }

    fn checkGlobalNav(
        self: *const CoreChecker,
        nav: InternPool.Nav.Index,
        visited_navs: *[32]InternPool.Nav.Index,
        n_visited: *usize,
        steps: *usize,
        depth: usize,
        via_std_allocator: bool,
    ) Zcu.SemaError!void {
        for (visited_navs[0..n_visited.*]) |seen| {
            if (seen == nav) return;
        }
        if (n_visited.* < visited_navs.len) {
            visited_navs[n_visited.*] = nav;
            n_visited.* += 1;
        }
        const ip = &self.zcu.intern_pool;
        const nav_obj = ip.getNav(nav);
        const r = nav_obj.resolved orelse return;
        if (!r.@"const") {
            const gty: Type = .fromInterned(r.type);
            if (isAllowedGlobalSyncType(gty, self.zcu) or
                (via_std_allocator and isAllowedStdTestingGlobal(nav, gty, self.zcu)))
            {
                return;
            }
            return self.fail("zest.core.global_mut: mutable global '{s}' of type '{f}' is forbidden in Core Zest (use const, std.atomic.Value, or std.zest.Mutex)", .{
                nav_obj.name.toSlice(ip),
                gty.fmt(self.zcu),
            });
        }
        if (r.value != .none) {
            try self.checkGlobalIpAccess(r.value, visited_navs, n_visited, steps, depth + 1, false);
        }
    }

    /// Resolves an InternPool pointer `base_addr` chain to a `const` global `Nav.Index`, if any.
    /// Used to reject `@constCast` mutable pointers to `.rodata` globals (e.g. `std.Io.Reader.ending`).
    fn resolveIpConstNav(self: *const CoreChecker, base: InternPool.Key.Ptr.BaseAddr) ?InternPool.Nav.Index {
        const ip = &self.zcu.intern_pool;
        var cur = base;
        for (0..8) |_| {
            switch (cur) {
                .nav => |nav| {
                    const r = ip.getNav(nav).resolved orelse return null;
                    return if (r.@"const") nav else null;
                },
                .field => |f| {
                    if (ip.indexToKey(f.base) != .ptr) return null;
                    cur = ip.indexToKey(f.base).ptr.base_addr;
                },
                .arr_elem => |e| {
                    if (ip.indexToKey(e.base) != .ptr) return null;
                    cur = ip.indexToKey(e.base).ptr.base_addr;
                },
                .opt_payload, .eu_payload => |b| {
                    if (ip.indexToKey(b) != .ptr) return null;
                    cur = ip.indexToKey(b).ptr.base_addr;
                },
                else => return null,
            }
        }
        return null;
    }

    /// Resolves the root InternPool `BaseAddr` (unwrapping `.field`, `.arr_elem`,
    /// `.opt_payload`, and `.eu_payload` derivations).
    fn resolveIpRootBaseAddr(self: *const CoreChecker, base: InternPool.Key.Ptr.BaseAddr) InternPool.Key.Ptr.BaseAddr {
        const ip = &self.zcu.intern_pool;
        var cur = base;
        for (0..8) |_| {
            switch (cur) {
                .field => |f| {
                    if (ip.indexToKey(f.base) != .ptr) return cur;
                    cur = ip.indexToKey(f.base).ptr.base_addr;
                },
                .arr_elem => |e| {
                    if (ip.indexToKey(e.base) != .ptr) return cur;
                    cur = ip.indexToKey(e.base).ptr.base_addr;
                },
                .opt_payload, .eu_payload => |b| {
                    if (ip.indexToKey(b) != .ptr) return cur;
                    cur = ip.indexToKey(b).ptr.base_addr;
                },
                else => return cur,
            }
        }
        return cur;
    }

    /// Recovers the concrete target `Type` behind a type-erased `*const anyopaque`
    /// InternPool pointer (such as a devirtualized interface receiver pointing into a
    /// `const` global `.nav`, `.uav`, or `.comptime_field` in `.rodata`).
    fn resolveIpPtrBaseTargetType(self: *const CoreChecker, base: InternPool.Key.Ptr.BaseAddr) ?Type {
        const ip = &self.zcu.intern_pool;
        return switch (base) {
            .nav => |nav| if (ip.getNav(nav).resolved) |r| .fromInterned(r.type) else null,
            .uav => |uav| .fromInterned(ip.typeOf(uav.val)),
            .comptime_field => |cf| .fromInterned(ip.typeOf(cf)),
            .field => |f| blk: {
                const base_ptr_ty: Type = .fromInterned(ip.typeOf(f.base));
                if (!ZestCommon.isPoisonOrNone(base_ptr_ty) and base_ptr_ty.zigTypeTag(self.zcu) == .pointer) {
                    const parent_ty = base_ptr_ty.childType(self.zcu);
                    if (!ZestCommon.isPoisonOrNone(parent_ty) and parent_ty.zigTypeTag(self.zcu) == .@"struct" and
                        f.index < parent_ty.structFieldCount(self.zcu))
                    {
                        break :blk parent_ty.fieldType(f.index, self.zcu);
                    }
                }
                if (ip.indexToKey(f.base) == .ptr) {
                    break :blk self.resolveIpPtrBaseTargetType(ip.indexToKey(f.base).ptr.base_addr);
                }
                break :blk null;
            },
            .arr_elem => |e| blk: {
                const base_ptr_ty: Type = .fromInterned(ip.typeOf(e.base));
                if (!ZestCommon.isPoisonOrNone(base_ptr_ty) and base_ptr_ty.zigTypeTag(self.zcu) == .pointer) {
                    const parent_ty = base_ptr_ty.childType(self.zcu);
                    if (!ZestCommon.isPoisonOrNone(parent_ty) and parent_ty.zigTypeTag(self.zcu) == .array) {
                        break :blk parent_ty.childType(self.zcu);
                    }
                }
                if (ip.indexToKey(e.base) == .ptr) {
                    break :blk self.resolveIpPtrBaseTargetType(ip.indexToKey(e.base).ptr.base_addr);
                }
                break :blk null;
            },
            .opt_payload => |b| blk: {
                if (ip.indexToKey(b) == .ptr) {
                    if (self.resolveIpPtrBaseTargetType(ip.indexToKey(b).ptr.base_addr)) |t| {
                        break :blk if (t.zigTypeTag(self.zcu) == .optional) t.optionalChild(self.zcu) else t;
                    }
                }
                break :blk null;
            },
            .eu_payload => |b| blk: {
                if (ip.indexToKey(b) == .ptr) {
                    if (self.resolveIpPtrBaseTargetType(ip.indexToKey(b).ptr.base_addr)) |t| {
                        break :blk if (t.zigTypeTag(self.zcu) == .error_union) t.errorUnionPayload(self.zcu) else t;
                    }
                }
                break :blk null;
            },
            else => null,
        };
    }

    fn checkGlobalIpAccess(
        self: *const CoreChecker,
        ip_idx: InternPool.Index,
        visited_navs: *[32]InternPool.Nav.Index,
        n_visited: *usize,
        steps: *usize,
        depth: usize,
        via_std_allocator: bool,
    ) Zcu.SemaError!void {
        if (depth >= 16 or steps.* >= 1024) return;
        steps.* += 1;
        const ip = &self.zcu.intern_pool;
        switch (ip.indexToKey(ip_idx)) {
            .ptr => |p| {
                // Reject mutable non-opaque pointers targeting a `const` global (e.g.
                // `std.Io.Reader.ending = @constCast(&ending_instance)`), which would
                // segfault on write to `.rodata`.
                const ptr_ty: Type = .fromInterned(p.ty);
                if (!ZestCommon.isPoisonOrNone(ptr_ty) and ptr_ty.zigTypeTag(self.zcu) == .pointer) {
                    const pinfo = ptr_ty.ptrInfo(self.zcu);
                    const child: Type = .fromInterned(pinfo.child);
                    if (!pinfo.flags.is_const and !ZestCommon.isPoisonOrNone(child) and
                        child.zigTypeTag(self.zcu) != .@"opaque" and child.hasRuntimeBits(self.zcu))
                    {
                        if (self.resolveIpConstNav(p.base_addr)) |cnav| {
                            return self.fail("zest.core.global_mut: mutable pointer to const global '{s}' is forbidden in Core Zest", .{
                                ip.getNav(cnav).name.toSlice(ip),
                            });
                        }
                    }
                    const effective_child: Type = if (!ZestCommon.isPoisonOrNone(child) and child.zigTypeTag(self.zcu) == .@"opaque")
                        (self.resolveIpPtrBaseTargetType(p.base_addr) orelse child)
                    else
                        child;
                    if (!ZestCommon.isPoisonOrNone(effective_child) and typeContainsInteriorCell(effective_child, self.zcu)) {
                        if (self.resolveIpConstNav(p.base_addr)) |cnav| {
                            return self.fail("zest.core.global_mut: cannot take pointer to const global '{s}' containing interior-mutable Cell/RefCell '{f}'", .{
                                ip.getNav(cnav).name.toSlice(ip),
                                effective_child.fmt(self.zcu),
                            });
                        }
                        switch (self.resolveIpRootBaseAddr(p.base_addr)) {
                            .uav, .comptime_field => return self.fail("zest.core.const_interior_mut: cannot take pointer to comptime constant containing interior-mutable Cell/RefCell '{f}' (store in a runtime 'var' or heap allocation instead)", .{
                                effective_child.fmt(self.zcu),
                            }),
                            else => {},
                        }
                    }
                }
                switch (p.base_addr) {
                    .nav => |nav| try self.checkGlobalNav(nav, visited_navs, n_visited, steps, depth, via_std_allocator),
                    .uav => |uav| try self.checkGlobalIpAccess(uav.val, visited_navs, n_visited, steps, depth + 1, false),
                    .comptime_field => |cf| try self.checkGlobalIpAccess(cf, visited_navs, n_visited, steps, depth + 1, false),
                    .field => |f| try self.checkGlobalIpAccess(f.base, visited_navs, n_visited, steps, depth + 1, false),
                    .arr_elem => |e| try self.checkGlobalIpAccess(e.base, visited_navs, n_visited, steps, depth + 1, false),
                    .opt_payload, .eu_payload => |base| try self.checkGlobalIpAccess(base, visited_navs, n_visited, steps, depth + 1, false),
                    else => {},
                }
            },
            .slice => |s| {
                // Zero-length comptime slices (e.g. `&.{}` in `Writer.failing` / `ArrayList.empty`)
                // cannot dereference memory; skip mutable-ptr-to-const check on empty slices.
                const is_empty_slice = switch (ip.indexToKey(s.len)) {
                    .int => |iv| switch (iv.storage) {
                        .u64 => |u| u == 0,
                        .i64 => |si| si == 0,
                        else => false,
                    },
                    else => false,
                };
                if (!is_empty_slice) {
                    try self.checkGlobalIpAccess(s.ptr, visited_navs, n_visited, steps, depth + 1, false);
                }
            },
            .aggregate => |agg| {
                // Only a direct pointer field inside a `std.mem.Allocator` aggregate (such as
                // `std.testing.allocator`) may reference `std.testing.allocator_instance`.
                const agg_is_alloc = ZestCommon.isMemAllocatorType(.fromInterned(agg.ty), self.zcu);
                switch (agg.storage) {
                    .bytes => {},
                    .repeated_elem => |elem| try self.checkGlobalIpAccess(elem, visited_navs, n_visited, steps, depth + 1, agg_is_alloc),
                    .elems => |elems| {
                        for (elems) |el| {
                            try self.checkGlobalIpAccess(el, visited_navs, n_visited, steps, depth + 1, agg_is_alloc);
                        }
                    },
                }
            },
            .un => |u| if (u.val != .none) try self.checkGlobalIpAccess(u.val, visited_navs, n_visited, steps, depth + 1, false),
            .opt => |o| if (o.val != .none) try self.checkGlobalIpAccess(o.val, visited_navs, n_visited, steps, depth + 1, false),
            .error_union => |eu| switch (eu.val) {
                .payload => |p| try self.checkGlobalIpAccess(p, visited_navs, n_visited, steps, depth + 1, false),
                else => {},
            },
            else => {},
        }
    }

    fn checkGlobalAccess(self: *const CoreChecker, ref: Air.Inst.Ref) Zcu.SemaError!void {
        var cur = ref;
        for (0..16) |_| {
            if (cur.toInterned()) |ip_idx| {
                var visited_navs: [32]InternPool.Nav.Index = undefined;
                var n_visited: usize = 0;
                var steps: usize = 0;
                return self.checkGlobalIpAccess(ip_idx, &visited_navs, &n_visited, &steps, 0, false);
            }
            cur = self.unwrapGlobalAirStep(cur) orelse return;
        }
    }

    fn constU64(ref: Air.Inst.Ref, ip: *const InternPool) ?u64 {
        const ci = ref.toInterned() orelse return null;
        return switch (ip.indexToKey(ci)) {
            .int => |iv| switch (iv.storage) {
                .u64 => |u| u,
                .i64 => |si| if (si >= 0) @intCast(si) else null,
                else => null,
            },
            else => null,
        };
    }

    /// Returns true if `inst` is a `.ptr_cast` that coerces a mutable single/slice
    /// pointer (`*T`, `[]T`, `*[N]T`) into a read-only const pointer/slice (`*const T`,
    /// `[]const T`, `?*const T`) whose target type cannot smuggle interior mutability.
    ///
    /// Many-pointers (`[*]T -> [*]const T`) are excluded because they are compiler
    /// intermediates inside slicing (`buf[a..b]`) whose narrower `slice_range` is not
    /// yet attached until the enclosing `.slice` instruction.
    fn isConstWideningPtrCast(self: *const CoreChecker, inst: Air.Inst.Index) bool {
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        const idx = @backingInt(inst);
        if (tags[idx] != .ptr_cast) return false;
        const ip = &self.zcu.intern_pool;
        const dst_ty = self.air.typeOfIndex(inst, ip);
        const src_ty = self.air.typeOf(datas[idx].ty_op.operand, ip);
        const dst_u = if (dst_ty.zigTypeTag(self.zcu) == .optional) dst_ty.childType(self.zcu) else dst_ty;
        if (dst_u.zigTypeTag(self.zcu) != .pointer or src_ty.zigTypeTag(self.zcu) != .pointer) return false;
        const si = src_ty.ptrInfo(self.zcu);
        const di = dst_u.ptrInfo(self.zcu);
        if (si.flags.size == .many or di.flags.size == .many) return false;
        if (!di.flags.is_const or si.flags.is_const) return false;
        return !ZestCommon.typeCanContainMutablePtrOrSlice(dst_ty, self.zcu);
    }

    /// Returns true iff `ty` (unwrapping optionals/error unions) contains ONLY
    /// read-only views and/or `*const Owner` single pointers (no mutable pointers/slices,
    /// no mutable interfaces, no `[]const Owner` slices, and no `*const MutView`).
    ///
    /// Why: Any `*const Owner` / `?*const Owner` field or parameter is statically marked
    /// `readonly_view = true` on load/deref by `isConstPtrToViewOrOwner`, blocking all
    /// mutating methods and interior writes. Treating `*const Owner` edges as read-only
    /// stops recursive `?*const ListNode` parameters and read-only iterator structs like
    /// `struct { map: *const Map, idx: usize }` from falsely triggering `const_interior_mut`.
    fn isReadOnlyViewOrConstOwnerPtrType(ty: Type, zcu: *Zcu) bool {
        const root = ZestCommon.unwrapOptAndErr(ty, zcu);
        if (ZestCommon.isPoisonOrNone(root)) return true;
        switch (root.zigTypeTag(zcu)) {
            .pointer, .array, .vector, .@"struct", .@"union" => {},
            else => return true,
        }
        const ip = &zcu.intern_pool;
        const gpa = zcu.gpa;
        var walker: ZestCommon.TypeGraphWalker = .{};
        defer walker.deinit(gpa);
        walker.push(gpa, root.toIntern()) catch return false;

        while (walker.pop()) |cur_ip| {
            const u = ZestCommon.unwrapOptAndErr(.fromInterned(cur_ip), zcu);
            if (ZestCommon.isPoisonOrNone(u)) continue;
            switch (u.zigTypeTag(zcu)) {
                .pointer => {
                    const child = u.childType(zcu);
                    if (ZestCommon.isPoisonOrNone(child)) {
                        if (u.ptrIsMutable(zcu)) return false;
                        continue;
                    }
                    if (child.zigTypeTag(zcu) == .@"fn") continue;
                    if (u.ptrIsMutable(zcu)) return false;
                    // A single `*const Owner` pointer is always tracked as `readonly_view = true`
                    // on load/deref (`isConstPtrToViewOrOwner`), preventing interior mutation.
                    if (u.ptrInfo(zcu).flags.size == .one and isHeapOwnerType(child, zcu)) {
                        continue;
                    }
                    const cu = ZestCommon.unwrapOptAndErr(child, zcu);
                    if (!ZestCommon.isPoisonOrNone(cu)) {
                        switch (cu.zigTypeTag(zcu)) {
                            .pointer, .array, .vector, .@"struct", .@"union" => walker.push(gpa, cu.toIntern()) catch return false,
                            else => {},
                        }
                    }
                },
                .array, .vector => {
                    const cu = ZestCommon.unwrapOptAndErr(u.childType(zcu), zcu);
                    if (!ZestCommon.isPoisonOrNone(cu)) {
                        switch (cu.zigTypeTag(zcu)) {
                            .pointer, .array, .vector, .@"struct", .@"union" => walker.push(gpa, cu.toIntern()) catch return false,
                            else => {},
                        }
                    }
                },
                .@"struct" => {
                    if (ZestCommon.isIoType(u, zcu)) continue;
                    if (zcu.interface_types.get(u.toIntern())) |iface_info| {
                        if (iface_info.is_mut) return false;
                        continue;
                    }
                    if (zcu.isInterfaceType(u)) return false;
                    if (u.isTuple(zcu)) {
                        const tuple = ip.indexToKey(u.toIntern()).tuple_type;
                        for (tuple.types.get(ip)) |fty_ip| {
                            const fu = ZestCommon.unwrapOptAndErr(.fromInterned(fty_ip), zcu);
                            if (ZestCommon.isPoisonOrNone(fu)) continue;
                            switch (fu.zigTypeTag(zcu)) {
                                .pointer, .array, .vector, .@"struct", .@"union" => walker.push(gpa, fu.toIntern()) catch return false,
                                else => {},
                            }
                        }
                        continue;
                    }
                    const st = ip.loadStructType(u.toIntern());
                    if (st.layout == .@"packed") continue;
                    if (!ZestCommon.structFieldsAreResolved(st, ip)) return false;
                    for (st.field_types.get(ip)) |fty_ip| {
                        const fu = ZestCommon.unwrapOptAndErr(.fromInterned(fty_ip), zcu);
                        if (ZestCommon.isPoisonOrNone(fu)) continue;
                        switch (fu.zigTypeTag(zcu)) {
                            .pointer, .array, .vector, .@"struct", .@"union" => walker.push(gpa, fu.toIntern()) catch return false,
                            else => {},
                        }
                    }
                },
                .@"union" => {
                    const un = ip.loadUnionType(u.toIntern());
                    if (un.layout == .@"packed") continue;
                    if (!ZestCommon.unionFieldsAreResolved(un, ip)) return false;
                    for (un.field_types.get(ip)) |fty_ip| {
                        const fu = ZestCommon.unwrapOptAndErr(.fromInterned(fty_ip), zcu);
                        if (ZestCommon.isPoisonOrNone(fu)) continue;
                        switch (fu.zigTypeTag(zcu)) {
                            .pointer, .array, .vector, .@"struct", .@"union" => walker.push(gpa, fu.toIntern()) catch return false,
                            else => {},
                        }
                    }
                },
                else => {},
            }
        }
        return true;
    }

    /// Returns true iff `ty` is a non-owner type whose read-only view wraps a `*const Owner`
    /// (e.g. `*const List`, `?*const List`, `struct { list: *const List }`, `[1]*const List`,
    /// `union(enum) { list: *const List, none: void }`). Values of such types MUST carry
    /// `readonly_view = true` and `is_mut = false` so dereferencing `*const Owner` can never
    /// escape into a mutable slice/write while concurrent read-only views coexist.
    fn isReadOnlyConstOwnerContainerType(self: *const CoreChecker, ty: Type) bool {
        if (ZestCommon.isPoisonOrNone(ty)) return false;
        if (isHeapOwnerType(ty, self.zcu)) return false;
        return isReadOnlyViewOrConstOwnerPtrType(ty, self.zcu) and
            ZestCommon.typeCanContainMutablePtrOrSlice(ty, self.zcu);
    }

    fn isConstPtrToOwner(self: *const CoreChecker, ty: Type) bool {
        const u = ZestCommon.unwrapOptAndErr(ty, self.zcu);
        if (ZestCommon.isPoisonOrNone(u) or u.zigTypeTag(self.zcu) != .pointer) return false;
        const info = u.ptrInfo(self.zcu);
        if (!info.flags.is_const or info.flags.size != .one) return false;
        return isHeapOwnerType(.fromInterned(info.child), self.zcu);
    }

    fn isConstPtrToViewOrOwner(self: *const CoreChecker, ty: Type) bool {
        const u = ZestCommon.unwrapOptAndErr(ty, self.zcu);
        if (ZestCommon.isPoisonOrNone(u) or u.zigTypeTag(self.zcu) != .pointer) return false;
        const info = u.ptrInfo(self.zcu);
        if (!info.flags.is_const or info.flags.size != .one) return false;
        const child = Type.fromInterned(info.child);
        return classifyType(child, self.zcu) == .view or isHeapOwnerType(child, self.zcu);
    }

    fn isLocalAllocPtrCast(self: *const CoreChecker, ref: Air.Inst.Ref) bool {
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        var cur = ref.toIndex() orelse return false;
        if (tags[@backingInt(cur)] != .ptr_cast) return false;
        for (0..8) |_| {
            const idx = @backingInt(cur);
            switch (tags[idx]) {
                .ptr_cast => cur = datas[idx].ty_op.operand.toIndex() orelse return false,
                .alloc => {
                    if (self.slot_places.get(cur)) |sp| {
                        if (sp.readonly_view) return false;
                    }
                    return true;
                },
                else => return false,
            }
        }
        return false;
    }

    fn pushRevPlaceStep(rev_steps: *[64]PlaceStep, rev_len: *u8, dropped_leaf: *bool, step: PlaceStep) void {
        if (rev_len.* < rev_steps.len) {
            rev_steps[rev_len.*] = step;
            rev_len.* += 1;
        } else {
            for (0..rev_steps.len - 1) |i| {
                rev_steps[i] = rev_steps[i + 1];
            }
            rev_steps[rev_steps.len - 1] = step;
            dropped_leaf.* = true;
        }
    }

    fn resolvePlace(self: *const CoreChecker, ref: Air.Inst.Ref) ?Place {
        const ip = &self.zcu.intern_pool;
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);

        const ref_ty = self.air.typeOf(ref, ip);
        const ref_is_mut = if (ref_ty.zigTypeTag(self.zcu) == .pointer) !ref_ty.ptrInfo(self.zcu).flags.is_const else false;

        var rev_steps: [64]PlaceStep = undefined;
        var rev_len: u8 = 0;
        var dropped_leaf = false;
        var cur = ref.toIndex() orelse return null;
        var found: ?Place = null;
        var holder: ?Air.Inst.Index = null;
        var readonly_view: bool = false;

        for (0..256) |_| {
            // If this SSA value was spilled to an unnamed stack slot, resolve directly
            // to that spill slot's Place so we preserve its borrow holder instead of
            // walking past it into an ancestor borrow's `ssa_places` entry.
            if (self.spilled_ssas.get(cur)) |spill_slot| {
                if (self.slot_places.get(spill_slot)) |sp| {
                    found = sp;
                    holder = sp.holder orelse spill_slot;
                    break;
                }
                holder = spill_slot;
            }
            if (self.ssa_places.get(cur)) |sp| {
                found = sp;
                holder = sp.holder orelse cur;
                break;
            }
            const idx = @backingInt(cur);
            const tag = tags[idx];
            switch (tag) {
                .alloc => {
                    found = .{ .root = .{ .alloc = cur } };
                    break;
                },
                .arg => {
                    const pid = self.param_insts.get(cur) orelse return null;
                    const arg_ty = self.air.typeOfIndex(cur, ip);
                    if (self.isConstPtrToViewOrOwner(arg_ty) or
                        self.isReadOnlyConstOwnerContainerType(arg_ty) or
                        (pid == 0 and self.param0_is_ro_iface_default))
                    {
                        readonly_view = true;
                    }
                    found = .{ .root = .{ .param = pid } };
                    break;
                },
                .load => {
                    const load_res_ty = self.air.typeOfIndex(cur, ip);
                    const load_op_ref = datas[idx].ty_op.operand;
                    const load_op_ty = self.air.typeOf(load_op_ref, ip);
                    if (self.isConstPtrToViewOrOwner(load_res_ty) or
                        self.isReadOnlyConstOwnerContainerType(load_res_ty) or
                        ((self.isConstPtrToViewOrOwner(load_op_ty) or self.isReadOnlyConstOwnerContainerType(load_op_ty)) and
                            !self.isLocalAllocPtrCast(load_op_ref)))
                    {
                        readonly_view = true;
                    }
                    var slot = load_op_ref.toIndex() orelse return null;
                    const load_steps_start = rev_len;
                    const load_dropped_start = dropped_leaf;
                    for (0..64) |_| {
                        const sidx = @backingInt(slot);
                        switch (tags[sidx]) {
                            .ptr_cast => {
                                if (self.isConstPtrToViewOrOwner(self.air.typeOfIndex(slot, ip)) and
                                    !self.isLocalAllocPtrCast(slot.toRef()))
                                {
                                    readonly_view = true;
                                }
                                slot = datas[sidx].ty_op.operand.toIndex() orelse return null;
                            },
                            .struct_field_ptr_index_0, .struct_field_ptr_index_1, .struct_field_ptr_index_2, .struct_field_ptr_index_3 => |ft| {
                                const fi: u32 = switch (ft) {
                                    .struct_field_ptr_index_0 => 0,
                                    .struct_field_ptr_index_1 => 1,
                                    .struct_field_ptr_index_2 => 2,
                                    .struct_field_ptr_index_3 => 3,
                                    else => unreachable,
                                };
                                const base_ref = datas[sidx].ty_op.operand;
                                if ((self.isConstPtrToOwner(self.air.typeOfIndex(slot, ip)) and !self.isLocalAllocPtrCast(slot.toRef())) or
                                    (self.isConstPtrToOwner(self.air.typeOf(base_ref, ip)) and !self.isLocalAllocPtrCast(base_ref)))
                                {
                                    readonly_view = true;
                                }
                                pushRevPlaceStep(&rev_steps, &rev_len, &dropped_leaf, .{ .field = fi });
                                slot = base_ref.toIndex() orelse return null;
                            },
                            .struct_field_ptr => {
                                const sf = self.air.extraData(Air.StructField, datas[sidx].ty_pl.payload).data;
                                if ((self.isConstPtrToOwner(self.air.typeOfIndex(slot, ip)) and !self.isLocalAllocPtrCast(slot.toRef())) or
                                    (self.isConstPtrToOwner(self.air.typeOf(sf.struct_operand, ip)) and !self.isLocalAllocPtrCast(sf.struct_operand)))
                                {
                                    readonly_view = true;
                                }
                                pushRevPlaceStep(&rev_steps, &rev_len, &dropped_leaf, .{ .field = sf.field_index });
                                slot = sf.struct_operand.toIndex() orelse return null;
                            },
                            else => break,
                        }
                    }
                    if (!load_dropped_start and !dropped_leaf and rev_len == load_steps_start + 1 and rev_steps[load_steps_start] == .field) {
                        if (self.agg_elem_places.get(.{ .inst = slot, .idx = rev_steps[load_steps_start].field })) |fp| {
                            rev_len = load_steps_start;
                            found = fp;
                            holder = fp.holder orelse cur;
                            break;
                        }
                    }
                    if (self.slot_places.get(slot)) |sp| {
                        found = sp;
                        holder = sp.holder orelse slot;
                        break;
                    }
                    const loaded_ty = self.air.typeOfIndex(cur, ip);
                    const lu = classifyType(loaded_ty, self.zcu);
                    if (lu == .ref or lu == .view or lu == .owner) {
                        if (holder == null) holder = cur;
                        cur = slot;
                        continue;
                    }
                    return null;
                },
                .agg_field_val => {
                    const sf = self.air.extraData(Air.StructField, datas[idx].ty_pl.payload).data;
                    const cur_ty = self.air.typeOfIndex(cur, ip);
                    if (self.isConstPtrToViewOrOwner(cur_ty) or
                        self.isReadOnlyConstOwnerContainerType(cur_ty) or
                        self.isReadOnlyConstOwnerContainerType(self.air.typeOf(sf.struct_operand, ip)))
                    {
                        readonly_view = true;
                    }
                    if (sf.struct_operand.toIndex()) |si| {
                        if (self.agg_elem_places.get(.{ .inst = si, .idx = sf.field_index })) |fp| {
                            found = fp;
                            holder = fp.holder orelse cur;
                            break;
                        }
                    }
                    pushRevPlaceStep(&rev_steps, &rev_len, &dropped_leaf, .{ .field = sf.field_index });
                    if (holder == null) holder = cur;
                    cur = sf.struct_operand.toIndex() orelse return null;
                },
                .struct_field_ptr_index_0, .struct_field_ptr_index_1, .struct_field_ptr_index_2, .struct_field_ptr_index_3 => |ft| {
                    const fi: u32 = switch (ft) {
                        .struct_field_ptr_index_0 => 0,
                        .struct_field_ptr_index_1 => 1,
                        .struct_field_ptr_index_2 => 2,
                        .struct_field_ptr_index_3 => 3,
                        else => unreachable,
                    };
                    const base_ref = datas[idx].ty_op.operand;
                    if ((self.isConstPtrToOwner(self.air.typeOfIndex(cur, ip)) and !self.isLocalAllocPtrCast(cur.toRef())) or
                        (self.isConstPtrToOwner(self.air.typeOf(base_ref, ip)) and !self.isLocalAllocPtrCast(base_ref)))
                    {
                        readonly_view = true;
                    }
                    pushRevPlaceStep(&rev_steps, &rev_len, &dropped_leaf, .{ .field = fi });
                    if (holder == null) holder = cur;
                    cur = base_ref.toIndex() orelse return null;
                },
                .struct_field_ptr => {
                    const sf = self.air.extraData(Air.StructField, datas[idx].ty_pl.payload).data;
                    if ((self.isConstPtrToOwner(self.air.typeOfIndex(cur, ip)) and !self.isLocalAllocPtrCast(cur.toRef())) or
                        (self.isConstPtrToOwner(self.air.typeOf(sf.struct_operand, ip)) and !self.isLocalAllocPtrCast(sf.struct_operand)))
                    {
                        readonly_view = true;
                    }
                    pushRevPlaceStep(&rev_steps, &rev_len, &dropped_leaf, .{ .field = sf.field_index });
                    if (holder == null) holder = cur;
                    cur = sf.struct_operand.toIndex() orelse return null;
                },
                .ptr_elem_ptr, .slice_elem_ptr => {
                    const b = self.air.extraData(Air.Bin, datas[idx].ty_pl.payload).data;
                    if ((self.isConstPtrToOwner(self.air.typeOfIndex(cur, ip)) and !self.isLocalAllocPtrCast(cur.toRef())) or
                        (self.isConstPtrToOwner(self.air.typeOf(b.lhs, ip)) and !self.isLocalAllocPtrCast(b.lhs)))
                    {
                        readonly_view = true;
                    }
                    const step: PlaceStep = if (constU64(b.rhs, ip)) |u| .{ .elem_const = u } else .elem_dyn;
                    pushRevPlaceStep(&rev_steps, &rev_len, &dropped_leaf, step);
                    if (holder == null) holder = cur;
                    cur = b.lhs.toIndex() orelse return null;
                },
                .array_elem_val => {
                    const cur_ty = self.air.typeOfIndex(cur, ip);
                    if (self.isConstPtrToOwner(cur_ty) or
                        self.isReadOnlyConstOwnerContainerType(cur_ty) or
                        self.isReadOnlyConstOwnerContainerType(self.air.typeOf(datas[idx].bin_op.lhs, ip)))
                    {
                        readonly_view = true;
                    }
                    if (constU64(datas[idx].bin_op.rhs, ip)) |u| {
                        if (datas[idx].bin_op.lhs.toIndex()) |li| {
                            if (u <= std.math.maxInt(u32)) {
                                if (self.agg_elem_places.get(.{ .inst = li, .idx = @intCast(u) })) |ep| {
                                    found = ep;
                                    holder = ep.holder orelse cur;
                                    break;
                                }
                            }
                        }
                    }
                    const step: PlaceStep = if (constU64(datas[idx].bin_op.rhs, ip)) |u| .{ .elem_const = u } else .elem_dyn;
                    pushRevPlaceStep(&rev_steps, &rev_len, &dropped_leaf, step);
                    if (holder == null) holder = cur;
                    cur = datas[idx].bin_op.lhs.toIndex() orelse return null;
                },
                .ptr_slice_len_ptr => {
                    pushRevPlaceStep(&rev_steps, &rev_len, &dropped_leaf, .slice_len);
                    cur = datas[idx].ty_op.operand.toIndex() orelse return null;
                },
                .ptr_slice_ptr_ptr => {
                    pushRevPlaceStep(&rev_steps, &rev_len, &dropped_leaf, .slice_ptr);
                    cur = datas[idx].ty_op.operand.toIndex() orelse return null;
                },
                .optional_payload_ptr, .optional_payload_ptr_set, .optional_payload => {
                    const op_ref = datas[idx].ty_op.operand;
                    const cur_ty = self.air.typeOfIndex(cur, ip);
                    const op_ty = self.air.typeOf(op_ref, ip);
                    if (self.isConstPtrToOwner(cur_ty) or
                        self.isReadOnlyConstOwnerContainerType(cur_ty) or
                        (self.isConstPtrToOwner(op_ty) and !self.isLocalAllocPtrCast(op_ref)) or
                        self.isReadOnlyConstOwnerContainerType(op_ty))
                    {
                        readonly_view = true;
                    }
                    pushRevPlaceStep(&rev_steps, &rev_len, &dropped_leaf, .opt_payload);
                    cur = op_ref.toIndex() orelse return null;
                },
                .unwrap_errunion_payload_ptr, .errunion_payload_ptr_set, .unwrap_errunion_payload => {
                    const op_ref = datas[idx].ty_op.operand;
                    const cur_ty = self.air.typeOfIndex(cur, ip);
                    const op_ty = self.air.typeOf(op_ref, ip);
                    if (self.isConstPtrToOwner(cur_ty) or
                        self.isReadOnlyConstOwnerContainerType(cur_ty) or
                        (self.isConstPtrToOwner(op_ty) and !self.isLocalAllocPtrCast(op_ref)) or
                        self.isReadOnlyConstOwnerContainerType(op_ty))
                    {
                        readonly_view = true;
                    }
                    pushRevPlaceStep(&rev_steps, &rev_len, &dropped_leaf, .err_payload);
                    cur = op_ref.toIndex() orelse return null;
                },
                .array_to_slice => {
                    if (holder == null) holder = cur;
                    const op_ref = datas[idx].ty_op.operand;
                    const op_ty = self.air.typeOf(op_ref, ip);
                    const arr_len: ?u64 = if (op_ty.zigTypeTag(self.zcu) == .pointer and
                        op_ty.childType(self.zcu).zigTypeTag(self.zcu) == .array)
                        @intCast(op_ty.childType(self.zcu).arrayLen(self.zcu))
                    else
                        null;
                    var base_ref = op_ref;
                    while (base_ref.toIndex()) |bi| {
                        if (tags[@backingInt(bi)] == .ptr_cast) {
                            base_ref = datas[@backingInt(bi)].ty_op.operand;
                        } else break;
                    }
                    if (base_ref.toIndex()) |bi| {
                        if (tags[@backingInt(bi)] == .ptr_add) {
                            const pb = self.air.extraData(Air.Bin, datas[@backingInt(bi)].ty_pl.payload).data;
                            const step: PlaceStep = if (constU64(pb.rhs, ip)) |start|
                                .{ .slice_range = .{
                                    .start = start,
                                    .end = if (arr_len) |l| start +| l else null,
                                } }
                            else
                                .elem_dyn;
                            pushRevPlaceStep(&rev_steps, &rev_len, &dropped_leaf, step);
                            cur = pb.lhs.toIndex() orelse return null;
                            continue;
                        }
                        if (arr_len) |l| {
                            const bty = self.air.typeOf(base_ref, ip);
                            const is_narrowed = if (bty.zigTypeTag(self.zcu) == .pointer) blk: {
                                const binfo = bty.ptrInfo(self.zcu);
                                if (binfo.flags.size == .many) break :blk true;
                                const bchild: Type = .fromInterned(binfo.child);
                                break :blk bchild.zigTypeTag(self.zcu) == .array and @as(u64, @intCast(bchild.arrayLen(self.zcu))) != l;
                            } else false;
                            if (is_narrowed) {
                                pushRevPlaceStep(&rev_steps, &rev_len, &dropped_leaf, .{ .slice_range = .{ .start = 0, .end = l } });
                            }
                        }
                    }
                    cur = op_ref.toIndex() orelse return null;
                },
                .ptr_cast, .bit_cast, .bit_cast_safe, .slice_ptr, .wrap_optional, .wrap_errunion_payload, .error_cast => {
                    const op_ref = datas[idx].ty_op.operand;
                    const cur_ty = self.air.typeOfIndex(cur, ip);
                    const op_ty = self.air.typeOf(op_ref, ip);
                    if (((tag == .ptr_cast and self.isConstPtrToViewOrOwner(cur_ty)) or
                        self.isConstPtrToOwner(cur_ty) or
                        self.isReadOnlyConstOwnerContainerType(cur_ty)) and !self.isLocalAllocPtrCast(cur.toRef()))
                    {
                        readonly_view = true;
                    }
                    if ((self.isConstPtrToOwner(op_ty) or self.isReadOnlyConstOwnerContainerType(op_ty)) and
                        !self.isLocalAllocPtrCast(op_ref))
                    {
                        readonly_view = true;
                    }
                    if (holder == null) holder = cur;
                    cur = op_ref.toIndex() orelse return null;
                },
                .slice => {
                    const b = self.air.extraData(Air.Bin, datas[idx].ty_pl.payload).data;
                    const const_len = constU64(b.rhs, ip);
                    if (holder == null) holder = cur;
                    var next_ref = b.lhs;
                    while (next_ref.toIndex()) |ni| {
                        if (tags[@backingInt(ni)] == .ptr_cast) {
                            next_ref = datas[@backingInt(ni)].ty_op.operand;
                        } else break;
                    }
                    if (next_ref.toIndex()) |ni| {
                        if (tags[@backingInt(ni)] == .ptr_add) {
                            const pb = self.air.extraData(Air.Bin, datas[@backingInt(ni)].ty_pl.payload).data;
                            const step: PlaceStep = if (constU64(pb.rhs, ip)) |start|
                                .{ .slice_range = .{
                                    .start = start,
                                    .end = if (const_len) |l| start +| l else null,
                                } }
                            else
                                .elem_dyn;
                            pushRevPlaceStep(&rev_steps, &rev_len, &dropped_leaf, step);
                            cur = pb.lhs.toIndex() orelse return null;
                            continue;
                        }
                    }
                    const step: PlaceStep = if (const_len) |l|
                        .{ .slice_range = .{ .start = 0, .end = l } }
                    else
                        .elem_dyn;
                    pushRevPlaceStep(&rev_steps, &rev_len, &dropped_leaf, step);
                    cur = b.lhs.toIndex() orelse return null;
                },
                .ptr_add => {
                    const b = self.air.extraData(Air.Bin, datas[idx].ty_pl.payload).data;
                    const step: PlaceStep = if (constU64(b.rhs, ip)) |start|
                        .{ .slice_range = .{ .start = start, .end = null } }
                    else
                        .elem_dyn;
                    pushRevPlaceStep(&rev_steps, &rev_len, &dropped_leaf, step);
                    if (holder == null) holder = cur;
                    cur = b.lhs.toIndex() orelse return null;
                },
                .ptr_sub => {
                    pushRevPlaceStep(&rev_steps, &rev_len, &dropped_leaf, .elem_dyn);
                    if (holder == null) holder = cur;
                    cur = self.air.extraData(Air.Bin, datas[idx].ty_pl.payload).data.lhs.toIndex() orelse return null;
                },
                .@"try", .try_cold => {
                    if (holder == null) holder = cur;
                    cur = self.air.unwrapTry(cur).error_union.toIndex() orelse return null;
                },
                .try_ptr, .try_ptr_cold => {
                    if (holder == null) holder = cur;
                    cur = self.air.unwrapTryPtr(cur).error_union_ptr.toIndex() orelse return null;
                },
                else => return null,
            }
        }

        var out = found orelse return null;
        var i: usize = rev_len;
        while (i > 0) {
            i -= 1;
            if (!out.push(rev_steps[i])) {
                out.truncated = true;
                break;
            }
        }
        if (dropped_leaf) out.truncated = true;
        out.is_mut = if (ref_ty.zigTypeTag(self.zcu) == .pointer and !ref_is_mut and
            !(classifyType(ref_ty.childType(self.zcu), self.zcu) == .view and found.?.holder != null and out.is_mut))
            false
        else if (found.?.holder != null and rev_len == 0 and !dropped_leaf)
            found.?.is_mut
        else if (ref_ty.zigTypeTag(self.zcu) == .pointer)
            ref_is_mut or (classifyType(ref_ty.childType(self.zcu), self.zcu) == .view and found.?.holder != null and out.is_mut)
        else
            (found.?.holder != null and out.is_mut);
        out.holder = holder orelse out.holder;
        out.readonly_view = out.readonly_view or readonly_view;
        return out;
    }

    fn resolveAllocRoot(self: *const CoreChecker, ref: Air.Inst.Ref) ?Air.Inst.Index {
        const p = self.resolvePlace(ref) orelse return null;
        return switch (p.root) {
            .alloc => |a| a,
            .param => null,
        };
    }

    fn isBorrowDescendant(self: *const CoreChecker, child: Air.Inst.Index, ancestor: Air.Inst.Index) bool {
        var cur = child;
        for (0..64) |_| {
            if (cur == ancestor) return true;
            cur = self.borrow_parent.get(cur) orelse return false;
        }
        return false;
    }

    fn countBorrowsForHolder(self: *const CoreChecker, holder: Air.Inst.Index) usize {
        var count: usize = 0;
        for (self.active_borrows.items) |b| {
            if (b.holder == holder and b.named_borrow == null and !b.is_reservation) count += 1;
        }
        return count;
    }

    fn resolveRetPtrFieldKey(self: *const CoreChecker, ref: Air.Inst.Ref) ?FieldWriteKey {
        const ip = &self.zcu.intern_pool;
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        var rev: [max_field_write_depth]OwnerSubStep = undefined;
        var rev_len: u8 = 0;
        var cur = ref.toIndex() orelse return null;
        for (0..16) |_| {
            const idx = @backingInt(cur);
            switch (tags[idx]) {
                .ret_ptr => {
                    var out: FieldWriteKey = .{ .alloc = cur, .len = rev_len };
                    var i: usize = 0;
                    while (i < rev_len) : (i += 1) {
                        out.steps[i] = rev[rev_len - 1 - i];
                    }
                    return out;
                },
                .struct_field_ptr_index_0, .struct_field_ptr_index_1, .struct_field_ptr_index_2, .struct_field_ptr_index_3 => |ft| {
                    if (rev_len >= max_field_write_depth) return null;
                    const fi: u32 = switch (ft) {
                        .struct_field_ptr_index_0 => 0,
                        .struct_field_ptr_index_1 => 1,
                        .struct_field_ptr_index_2 => 2,
                        .struct_field_ptr_index_3 => 3,
                        else => unreachable,
                    };
                    rev[rev_len] = .{ .kind = .field, .idx = fi };
                    rev_len += 1;
                    cur = datas[idx].ty_op.operand.toIndex() orelse return null;
                },
                .struct_field_ptr => {
                    if (rev_len >= max_field_write_depth) return null;
                    const sf = self.air.extraData(Air.StructField, datas[idx].ty_pl.payload).data;
                    rev[rev_len] = .{ .kind = .field, .idx = sf.field_index };
                    rev_len += 1;
                    cur = sf.struct_operand.toIndex() orelse return null;
                },
                .ptr_elem_ptr, .slice_elem_ptr => {
                    if (rev_len >= max_field_write_depth) return null;
                    const b = self.air.extraData(Air.Bin, datas[idx].ty_pl.payload).data;
                    const u = constU64(b.rhs, ip) orelse return null;
                    if (u > std.math.maxInt(u32)) return null;
                    rev[rev_len] = .{ .kind = .elem, .idx = @intCast(u) };
                    rev_len += 1;
                    cur = b.lhs.toIndex() orelse return null;
                },
                .ptr_cast, .optional_payload_ptr, .optional_payload_ptr_set, .unwrap_errunion_payload_ptr, .errunion_payload_ptr_set => {
                    cur = datas[idx].ty_op.operand.toIndex() orelse return null;
                },
                else => return null,
            }
        }
        return null;
    }

    fn isRetPtrRooted(self: *const CoreChecker, ref: Air.Inst.Ref) bool {
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        var cur = ref.toIndex() orelse return false;
        for (0..16) |_| {
            const idx = @backingInt(cur);
            switch (tags[idx]) {
                .ret_ptr => return true,
                .struct_field_ptr_index_0, .struct_field_ptr_index_1, .struct_field_ptr_index_2, .struct_field_ptr_index_3, .ptr_cast, .optional_payload_ptr, .optional_payload_ptr_set, .unwrap_errunion_payload_ptr, .errunion_payload_ptr_set => {
                    cur = datas[idx].ty_op.operand.toIndex() orelse return false;
                },
                .struct_field_ptr => {
                    cur = self.air.extraData(Air.StructField, datas[idx].ty_pl.payload).data.struct_operand.toIndex() orelse return false;
                },
                .ptr_elem_ptr, .slice_elem_ptr => {
                    cur = self.air.extraData(Air.Bin, datas[idx].ty_pl.payload).data.lhs.toIndex() orelse return false;
                },
                else => return false,
            }
        }
        return false;
    }

    /// Walks slice/view derivation ops (`slice_ptr`, `slice`, `ptr_add`, `ptr_sub`,
    /// `ptr_cast`, `bit_cast`, `array_to_slice`, `load`) on `ref` to test whether `target`
    /// is part of the view-derivation chain feeding a `.memmove` operand.
    /// Deliberately does NOT walk element/field dereference or store/call ops so
    /// intermediate element reads/writes cannot impersonate a `@memmove` operand.
    fn memmoveRefMatchesHolder(self: *const CoreChecker, ref: Air.Inst.Ref, target: Air.Inst.Index) bool {
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        var cur = ref;
        for (0..12) |_| {
            const ci = cur.toIndex() orelse return false;
            if (ci == target) return true;
            if (self.spilled_ssas.get(ci)) |slot| {
                if (slot == target) return true;
            }
            const cidx = @backingInt(ci);
            cur = switch (tags[cidx]) {
                .ptr_cast, .bit_cast, .bit_cast_safe, .array_to_slice, .slice_ptr, .load => datas[cidx].ty_op.operand,
                .slice, .ptr_add, .ptr_sub => self.air.extraData(Air.Bin, datas[cidx].ty_pl.payload).data.lhs,
                else => return false,
            };
        }
        return false;
    }

    /// Returns true iff `access_inst` and `b` belong to opposite `lhs`/`rhs` operands of a
    /// Value-element `.memmove` instruction AND neither outlives that `.memmove`.
    fn isMemmoveSiblingBorrow(self: *const CoreChecker, access_inst: ?Air.Inst.Index, b: ActiveBorrow) bool {
        const ah = access_inst orelse return false;
        if (b.named_borrow != null or b.is_reservation) return false;
        const ah_exp = self.last_use.get(ah) orelse return false;
        const ip = &self.zcu.intern_pool;
        for (self.memmove_pairs.items) |pair| {
            if (b.expires_at > pair.pos or ah_exp > pair.pos) continue;
            const dst_ty = self.air.typeOf(pair.lhs, ip);
            if (ZestCommon.isPoisonOrNone(dst_ty) or dst_ty.zigTypeTag(self.zcu) != .pointer) continue;
            if (classifyType(dst_ty.childType(self.zcu), self.zcu) != .value) continue;
            const ah_lhs = self.memmoveRefMatchesHolder(pair.lhs, ah);
            const ah_rhs = self.memmoveRefMatchesHolder(pair.rhs, ah);
            const bh_lhs = self.memmoveRefMatchesHolder(pair.lhs, b.holder);
            const bh_rhs = self.memmoveRefMatchesHolder(pair.rhs, b.holder);
            if ((ah_lhs and bh_rhs) or (ah_rhs and bh_lhs)) return true;
        }
        return false;
    }

    fn checkAccessAgainstBorrows(self: *const CoreChecker, access: Place, pos: u32) Zcu.SemaError!void {
        return self.checkAccessAgainstBorrowsEx(access, pos, null);
    }

    /// Resolves an AIR instruction position `target_pos` to the nearest governing source
    /// `DbgLoc` from `self.dbg_stmts` (which is sorted ascending by `.pos`).
    ///
    /// Why: Prefers a `dbg_stmt` in `self.cur_nav` or `self.owner_nav` so a borrow
    /// consumed inside an inlined helper points to the user's statement rather than
    /// internal stdlib code.
    fn dbgLocAtPos(self: *const CoreChecker, target_pos: u32) ?ZestCommon.DbgLoc {
        const stmts = self.dbg_stmts.items;
        if (stmts.len == 0) return null;
        var lo: usize = 0;
        var hi: usize = stmts.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (stmts[mid].pos <= target_pos) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (lo == 0) return null;
        const exact_idx = lo - 1;
        const exact = stmts[exact_idx];
        if (exact.nav == self.cur_nav or exact.nav == self.owner_nav) {
            return ZestCommon.makeDbgLoc(exact.nav, exact.dbg);
        }
        var i = exact_idx;
        while (i > 0) {
            i -= 1;
            const e = stmts[i];
            if (e.nav == self.cur_nav or e.nav == self.owner_nav) {
                return ZestCommon.makeDbgLoc(e.nav, e.dbg);
            }
        }
        return ZestCommon.makeDbgLoc(exact.nav, exact.dbg);
    }

    /// Finds the source location of the last runtime use keeping `b` live, reusing the
    /// liveness `use_events` and `dbg_stmts` already collected during `prescanBody`.
    ///
    /// Why: Using `use_events` capped at `b.expires_at` pinpoints the actual runtime use
    /// even when `recordLoopSpan` extended `b.expires_at` to a loop end or `cond_br`
    /// narrowed `b.expires_at` to a branch-local use.
    fn findBorrowLastUseLoc(self: *const CoreChecker, b: ActiveBorrow) ?ZestCommon.DbgLoc {
        if (b.named_borrow) |bname| {
            var i: usize = self.dbg_stmts.items.len;
            while (i > 0) {
                i -= 1;
                const e = self.dbg_stmts.items[i];
                if (e.pos > b.expires_at) continue;
                if (e.nav != self.cur_nav and e.nav != self.owner_nav) continue;
                if (self.locExprMentionsIdent(e.nav, e.dbg, bname)) {
                    return ZestCommon.makeDbgLoc(e.nav, e.dbg);
                }
            }
            return null;
        }
        if (b.is_reservation) {
            if (b.expires_at < std.math.maxInt(u32)) {
                return self.dbgLocAtPos(b.expires_at);
            }
            return null;
        }
        var max_ev_pos: ?u32 = null;
        for (self.use_events.items) |ev| {
            if (ev.pos > b.expires_at) continue;
            if (ev.inst == b.holder or (b.exp_inst != null and ev.inst == b.exp_inst.?)) {
                if (max_ev_pos == null or ev.pos > max_ev_pos.?) {
                    max_ev_pos = ev.pos;
                }
            }
        }
        const target_pos = max_ev_pos orelse (if (b.expires_at < std.math.maxInt(u32)) b.expires_at else return null);
        return self.dbgLocAtPos(target_pos);
    }

    /// Emits a 2- or 3-span `zest.core.alias_conflict` diagnostic:
    /// - Primary error at the conflicting access with actionable fix guidance
    /// - Note 1: `active mutable/shared borrow created here`
    /// - Note 2: `active borrow later used here` when borrow liveness has a valid last-use
    ///   location distinct from the creation location
    fn reportAliasConflict(self: *const CoreChecker, b: ActiveBorrow, access_is_mut: bool) Zcu.SemaError {
        var notes_buf: [2]ZestCommon.Note = undefined;
        var n_notes: usize = 0;
        if (b.origin_loc) |ol| {
            notes_buf[n_notes] = .{
                .src_loc = ZestCommon.resolveLoc(self.zcu, ol),
                .msg = if (b.place.is_mut) "active mutable borrow created here" else "active shared borrow created here",
            };
            n_notes += 1;
        }
        if (self.findBorrowLastUseLoc(b)) |ul| {
            const distinct_from_origin = if (b.origin_loc) |ol| !ZestCommon.DbgLoc.eql(ul, ol) else true;
            const distinct_from_conflict = !ZestCommon.DbgLoc.eql(ul, self.curDbgLoc());
            if (ul.has_dbg and distinct_from_origin and distinct_from_conflict) {
                notes_buf[n_notes] = .{
                    .src_loc = ZestCommon.resolveLoc(self.zcu, ul),
                    .msg = "active borrow later used here",
                };
                n_notes += 1;
            }
        }
        return ZestCommon.reportErrorWithNotes(
            self.zcu,
            self.anal_unit,
            self.diagLoc(),
            notes_buf[0..n_notes],
            "zest.core.alias_conflict: conflicting {s} access while active {s} borrow is still live (finish using the borrow before mutating, or copy needed scalar values first)",
            .{
                if (access_is_mut) "mutable" else "shared",
                if (b.place.is_mut) "mutable" else "shared",
            },
        );
    }

    fn checkAccessAgainstBorrowsEx(self: *const CoreChecker, access: Place, pos: u32, memmove_inst: ?Air.Inst.Index) Zcu.SemaError!void {
        for (self.active_borrows.items) |b| {
            if (pos > b.expires_at) continue;
            if (b.named_borrow) |bname| {
                const is_arena_sub_access = access.len == 1 and
                    (access.steps[0] == .arena_alloc or access.steps[0] == .arena_meta);
                if (access.root.eql(b.place.root) and (access.len == 0 or is_arena_sub_access) and b.place.len == 0 and
                    self.locStartsWithIdent(bname))
                {
                    const mentions_orig = if (b.place.root == .alloc and self.cur_dbg != null) blk_m: {
                        const vname = self.alloc_names.get(b.place.root.alloc) orelse break :blk_m false;
                        break :blk_m self.locExprMentionsIdent(self.cur_nav, self.cur_dbg.?, vname);
                    } else false;
                    if (!mentions_orig) continue;
                }
            } else {
                if (access.holder) |ah| {
                    if (ah == b.holder or self.isBorrowDescendant(ah, b.holder)) continue;
                }
            }
            if (memmove_inst != null and self.isMemmoveSiblingBorrow(memmove_inst, b)) continue;
            if (b.is_reservation and !access.is_mut) continue;
            // Shared read of MultiArrayList.len/capacity (struct field 1/2) does not conflict with SoA column slices.
            if (!access.is_mut and !access.truncated and !b.place.truncated and access.len > 0 and b.place.len > 0 and
                b.place.steps[b.place.len - 1] == .mal_col and
                access.steps[access.len - 1] == .field and
                access.steps[access.len - 1].field >= 1)
            {
                continue;
            }
            if (!(access.is_mut or b.place.is_mut)) continue;
            if (Place.overlaps(access, b.place)) {
                return self.reportAliasConflict(b, access.is_mut);
            }
        }
    }

    fn recordBorrow(self: *CoreChecker, holder: Air.Inst.Index, place: Place) !void {
        try self.recordBorrowExp(holder, holder, place);
    }

    fn appendAllocOriginBorrow(self: *CoreChecker, holder: Air.Inst.Index, exp_inst: Air.Inst.Index, exp: u32, ao: Place) !void {
        var ap = ao;
        ap.holder = holder;
        ap.is_mut = false;
        for (self.active_borrows.items) |*b| {
            if (b.holder == holder and b.named_borrow == null and !b.is_reservation and !b.place.is_mut and Place.overlaps(b.place, ap) and PlaceRoot.eql(b.place.root, ap.root)) {
                if (exp > b.expires_at) {
                    b.expires_at = exp;
                    b.exp_inst = if (exp_inst != holder) exp_inst else null;
                }
                return;
            }
        }
        try self.active_borrows.append(self.zcu.gpa, .{
            .place = ap,
            .holder = holder,
            .exp_inst = if (exp_inst != holder) exp_inst else null,
            .expires_at = exp,
            .origin_loc = self.curDbgLoc(),
        });
    }

    fn recordAllocatorOriginForInst(self: *CoreChecker, holder: Air.Inst.Index, exp_inst: Air.Inst.Index, ao: Place) !void {
        const gpa = self.zcu.gpa;
        if (self.allocator_origins.get(holder)) |existing| {
            if (!PlaceRoot.eql(existing.root, ao.root)) {
                const gop = try self.allocator_alt_origins.getOrPut(gpa, holder);
                if (!gop.found_existing) gop.value_ptr.* = .empty;
                var dup = false;
                for (gop.value_ptr.items) |p| {
                    if (PlaceRoot.eql(p.root, ao.root)) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) try gop.value_ptr.append(gpa, ao);
            }
        } else {
            try self.allocator_origins.put(gpa, holder, ao);
        }
        const exp = self.last_use.get(exp_inst) orelse return;
        if (exp >= self.cur_pos) {
            try self.appendAllocOriginBorrow(holder, exp_inst, exp, ao);
        }
    }

    fn recordBorrowExp(self: *CoreChecker, holder: Air.Inst.Index, exp_inst: Air.Inst.Index, place: Place) !void {
        const exp = self.last_use.get(exp_inst) orelse return;
        if (exp < self.cur_pos) return;
        try self.active_borrows.append(self.zcu.gpa, .{
            .place = place,
            .holder = holder,
            .exp_inst = if (exp_inst != holder) exp_inst else null,
            .expires_at = exp,
            .origin_loc = self.curDbgLoc(),
        });
        if (place.root == .alloc) {
            if (self.allocator_origins.get(place.root.alloc)) |ao| {
                try self.recordAllocatorOriginForInst(holder, exp_inst, ao);
            }
            if (self.allocator_alt_origins.get(place.root.alloc)) |alts| {
                for (alts.items) |ao| {
                    try self.recordAllocatorOriginForInst(holder, exp_inst, ao);
                }
            }
        }
    }

    fn recordBorrowReservation(self: *CoreChecker, holder: Air.Inst.Index, place: Place, expires_at: u32) !void {
        try self.active_borrows.append(self.zcu.gpa, .{
            .place = place,
            .holder = holder,
            .expires_at = expires_at,
            .is_reservation = true,
            .origin_loc = self.curDbgLoc(),
        });
    }

    fn recordNamedBorrow(self: *CoreChecker, holder: Air.Inst.Index, place: Place, var_name: []const u8) !void {
        const exp = self.lastMentionPos(self.cur_pos, var_name) orelse return;
        if (exp <= self.cur_pos) return;
        try self.active_borrows.append(self.zcu.gpa, .{
            .place = place,
            .holder = holder,
            .expires_at = exp,
            .named_borrow = var_name,
            .origin_loc = self.curDbgLoc(),
        });
    }

    fn transferBorrowsToSlot(self: *CoreChecker, rhs_inst: Air.Inst.Index, slot_inst: Air.Inst.Index) bool {
        const slot_exp = self.last_use.get(slot_inst) orelse 0;
        var transferred = false;
        for (self.active_borrows.items) |*b| {
            if (b.holder == rhs_inst and b.named_borrow == null and !b.is_reservation) {
                b.holder = slot_inst;
                if (slot_exp > b.expires_at) {
                    b.expires_at = slot_exp;
                    b.exp_inst = null;
                } else if (rhs_inst != slot_inst and b.exp_inst == null) {
                    b.exp_inst = rhs_inst;
                }
                transferred = true;
            }
        }
        return transferred;
    }

    fn copyBorrowsToHolder(self: *CoreChecker, src_holder: Air.Inst.Index, dst_holder: Air.Inst.Index) !void {
        const dst_exp = self.last_use.get(dst_holder) orelse return;
        if (dst_exp < self.cur_pos) return;
        var copied = false;
        const n = self.active_borrows.items.len;
        for (0..n) |i| {
            const b = self.active_borrows.items[i];
            if (b.holder == src_holder and b.named_borrow == null and !b.is_reservation) {
                var nb = b;
                nb.holder = dst_holder;
                nb.exp_inst = null;
                nb.expires_at = dst_exp;
                try self.active_borrows.append(self.zcu.gpa, nb);
                copied = true;
            }
        }
        if (copied and dst_holder != src_holder and !self.borrow_parent.contains(dst_holder)) {
            try self.borrow_parent.put(self.zcu.gpa, dst_holder, src_holder);
        }
    }

    // --- Affine Owner helpers ---

    fn addSsaOwner(self: *CoreChecker, inst: Air.Inst.Index) !void {
        try self.ssa_owners.put(self.zcu.gpa, inst, {});
        try self.ssa_owner_locs.put(self.zcu.gpa, inst, self.curDbgLoc());
        _ = self.consumed_ssa_owners.remove(inst);
    }

    /// Removes `ref` from `ssa_owners` without marking it consumed (used when a branch
    /// proves an error union is an error or an optional is `null`).
    fn discardSsaOwner(self: *CoreChecker, ref: Air.Inst.Ref) void {
        const inst = ref.toIndex() orelse return;
        _ = self.ssa_owners.remove(inst);
    }

    /// Consumes an affine SSA owner (or by-value `Owner` parameter) once and records it in
    /// `consumed_ssa_owners` so a second move of the same SSA value (e.g. `if (map.fetchRemove(1)) |kv| {
    /// var c1 = kv.value; var c2 = kv; }` or `const b = try Box(u32).init(...); var c1 = b; var c2 = b;`)
    /// is rejected as `zest.core.use_after_move` instead of silently duplicating heap ownership.
    fn consumeSsaOwner(self: *CoreChecker, ref: Air.Inst.Ref) Zcu.SemaError!void {
        const inst = ref.toIndex() orelse return;
        const ip = &self.zcu.intern_pool;
        if (self.consumed_ssa_owners.get(inst)) |prev_loc| {
            const ty = self.air.typeOfIndex(inst, ip);
            return self.failWithNote(
                prev_loc,
                "owner previously moved/consumed here",
                "zest.core.use_after_move: affine owner '{f}' was already moved/consumed",
                .{ty.fmt(self.zcu)},
            );
        }
        if (self.ssa_const_spills.get(inst)) |spills| {
            const access_pos = self.cur_pos -| 1;
            for (spills.items) |spill_alloc| {
                try self.checkAccessAgainstAllBorrows(.{
                    .root = .{ .alloc = spill_alloc },
                    .is_mut = true,
                }, access_pos, false);
            }
        }
        const tags = self.air.instructions.items(.tag);
        const was_live = self.ssa_owners.remove(inst);
        const is_owner_param = tags[@backingInt(inst)] == .arg and
            isHeapOwnerType(self.air.typeOfIndex(inst, ip), self.zcu);
        if (was_live or is_owner_param) {
            try self.consumed_ssa_owners.put(self.zcu.gpa, inst, self.curDbgLoc());
        }
    }

    /// Returns true if `name` is a `std.Io.Reader` method that returns a slice or pointer
    /// into `Reader.buffer`. Because `std.Io.Reader.fixed` `@constCast`s read-only / `.rodata`
    /// slices into `Reader.buffer`, Core Zest treats all slices/pointers returned by these
    /// methods as `readonly_view = true` so callers can read freely without mutating `.rodata`.
    fn isIoReaderBufferViewMethod(name: []const u8) bool {
        return std.mem.eql(u8, name, "buffered") or
            std.mem.eql(u8, name, "peek") or
            std.mem.eql(u8, name, "peekGreedy") or
            std.mem.eql(u8, name, "peekArray") or
            std.mem.eql(u8, name, "peekSentinel") or
            std.mem.eql(u8, name, "peekDelimiterExclusive") or
            std.mem.eql(u8, name, "peekDelimiterInclusive") or
            std.mem.eql(u8, name, "take") or
            std.mem.eql(u8, name, "takeArray") or
            std.mem.eql(u8, name, "takeSentinel") or
            std.mem.eql(u8, name, "takeDelimiterExclusive") or
            std.mem.eql(u8, name, "takeDelimiterInclusive") or
            std.mem.eql(u8, name, "takeDelimiter");
    }

    fn isIoWriterUnsafeMethod(name: []const u8) bool {
        return std.mem.eql(u8, name, "unusedCapacitySlice") or
            std.mem.eql(u8, name, "advance") or
            std.mem.eql(u8, name, "writableSlice") or
            std.mem.eql(u8, name, "writableArray") or
            std.mem.eql(u8, name, "writableSliceGreedy") or
            std.mem.eql(u8, name, "writableSliceGreedyPreserve") or
            std.mem.eql(u8, name, "writableSlicePreserve") or
            std.mem.eql(u8, name, "toArrayList") or
            std.mem.eql(u8, name, "fromArrayList");
    }

    fn isIoWriterAllocatingUnsafeMethod(name: []const u8) bool {
        return std.mem.eql(u8, name, "shrinkRetainingCapacity") or
            std.mem.eql(u8, name, "toArrayList") or
            std.mem.eql(u8, name, "toArrayListAligned") or
            std.mem.eql(u8, name, "fromArrayList") or
            std.mem.eql(u8, name, "fromArrayListAligned");
    }

    fn isDestroyMethod(name: []const u8) bool {
        return std.mem.eql(u8, name, "deinit") or
            std.mem.eql(u8, name, "deinitAlloc") or
            std.mem.eql(u8, name, "free") or
            std.mem.eql(u8, name, "destroy") or
            std.mem.eql(u8, name, "close");
    }

    /// Returns true if `fqn` belongs to one of the known direct `std` heap-owner
    /// container namespaces. Shared by `isNonConsumingStdOwnerMethod` and
    /// `isMutBorrowStdOwnerMethod` so user-defined structs cannot spoof method names
    /// like `count` or `getPtr` to bypass affine move checking.
    fn isStdOwnerNamespace(fqn: []const u8) bool {
        return ZestCommon.fqnMatchesPrefix(fqn, "array_list.Aligned(") or
            ZestCommon.fqnMatchesPrefix(fqn, "array_list.AlignedManaged(") or
            ZestCommon.fqnMatchesPrefix(fqn, "multi_array_list.MultiArrayList(") or
            ZestCommon.fqnMatchesPrefix(fqn, "hash_map.HashMap(") or
            ZestCommon.fqnMatchesPrefix(fqn, "hash_map.HashMapUnmanaged(") or
            ZestCommon.fqnMatchesPrefix(fqn, "hash_map.Custom(") or
            ZestCommon.fqnMatchesPrefix(fqn, "array_hash_map.Custom(") or
            ZestCommon.fqnMatchesPrefix(fqn, "heap.ArenaAllocator.") or
            ZestCommon.fqnMatchesPrefix(fqn, "Io.Writer.Allocating.") or
            ZestCommon.fqnOuterMatchesPrefix(fqn, "zest.Box(") or
            ZestCommon.fqnOuterMatchesPrefix(fqn, "zest.Rc(") or
            ZestCommon.fqnOuterMatchesPrefix(fqn, "zest.Weak(") or
            ZestCommon.fqnOuterMatchesPrefix(fqn, "zest.RefCell(") or
            ZestCommon.fqnOuterMatchesPrefix(fqn, "zest.OwnedSlice(") or
            isSlotMapMethodFqn(fqn) or
            isStdZestArenaMethodFqn(fqn);
    }

    /// Returns true if `fqn` is a method declared inside `std.zest.Arena`.
    fn isStdZestArenaMethodFqn(fqn: []const u8) bool {
        return ZestCommon.fqnMatchesPrefix(fqn, "zest.arena.Arena.") or
            ZestCommon.fqnMatchesPrefix(fqn, "zest.Arena.");
    }

    /// Returns true if `fqn`/`name` is a bump-allocation method on `std.zest.Arena`
    /// returning a disjoint scope-bound borrow tied to `self`.
    fn isStdZestArenaAllocCall(is_std: bool, fqn: []const u8, name: []const u8) bool {
        if (!is_std or !isStdZestArenaMethodFqn(fqn)) return false;
        return std.mem.eql(u8, name, "create") or
            std.mem.eql(u8, name, "alloc") or
            std.mem.eql(u8, name, "dupe") or
            std.mem.eql(u8, name, "dupeZ") or
            std.mem.eql(u8, name, "allocBytes");
    }

    /// Returns true if `fqn`/`name` is a read-only metadata query on `std.zest.Arena`.
    fn isStdZestArenaMetaCall(is_std: bool, fqn: []const u8, name: []const u8) bool {
        if (!is_std or !isStdZestArenaMethodFqn(fqn)) return false;
        return std.mem.eql(u8, name, "bytesUsed") or
            std.mem.eql(u8, name, "capacity") or
            std.mem.eql(u8, name, "chunkCount") or
            std.mem.eql(u8, name, "stats");
    }

    /// Returns true if `fqn` is a method declared inside `std.zest.SlotMap(T)`.
    fn isSlotMapMethodFqn(fqn: []const u8) bool {
        return ZestCommon.fqnMatchesPrefix(fqn, "zest.slot_map_arena.SlotMap(") or
            ZestCommon.fqnMatchesPrefix(fqn, "zest.slot_map.SlotMap(") or
            ZestCommon.fqnMatchesPrefix(fqn, "zest.SlotMap(");
    }

    /// Returns true if `fqn`/`name` is `std.zest.Box(T).intoInner` (consumes the `Box`
    /// shell and moves out `T`).
    fn isBoxConsumingCall(is_std: bool, fqn: []const u8, name: []const u8) bool {
        return is_std and ZestCommon.fqnMatchesPrefix(fqn, "zest.Box(") and std.mem.eql(u8, name, "intoInner");
    }

    /// Returns true if `fqn`/`name` is a `std.zest` owner-container teardown helper
    /// (`deinitOwnedList`, `deinitOwnedMap`, `deinitOwned`) that destroys `arg[0]` and
    /// all owned elements inside it.
    fn isZestOwnedDestroyHelper(is_std: bool, fqn: []const u8, name: []const u8) bool {
        if (!is_std) return false;
        if (!ZestCommon.fqnMatchesPrefix(fqn, "zest.")) return false;
        return std.mem.eql(u8, name, "deinitOwnedList") or
            std.mem.eql(u8, name, "deinitOwnedMap") or
            std.mem.eql(u8, name, "deinitOwned");
    }

    /// Returns true if `fqn`/`name` is top-level `std.zest.replace` (excluding container
    /// methods such as `std.zest.Cell(T).replace` and `std.zest.Box(T).replace`).
    fn isZestReplaceCall(is_std: bool, fqn: []const u8, name: []const u8) bool {
        return is_std and std.mem.eql(u8, name, "replace") and
            (std.mem.eql(u8, fqn, "zest.replace") or std.mem.endsWith(u8, fqn, ".zest.replace"));
    }

    /// Returns true if `fqn`/`name` is `std.zest.OwnedSlice(T).fromArrayList`.
    fn isOwnedSliceFromArrayListCall(is_std: bool, fqn: []const u8, name: []const u8) bool {
        return is_std and ZestCommon.fqnMatchesPrefix(fqn, "zest.OwnedSlice(") and std.mem.eql(u8, name, "fromArrayList");
    }

    /// Returns true if a `std` container/Box method returns a borrowed pointer/slice/entry/
    /// iterator targeting the heap-allocated interior of `arg[0]` (so `PlaceStep.heap_deref`
    /// is appended to the returned borrow origin).
    fn isHeapDerefBorrowCall(is_std: bool, fqn: []const u8, name: []const u8) bool {
        if (!is_std) return false;
        if (ZestCommon.fqnOuterMatchesPrefix(fqn, "zest.Box(")) {
            return std.mem.eql(u8, name, "get") or
                std.mem.eql(u8, name, "getMut") or
                std.mem.eql(u8, name, "view") or
                std.mem.eql(u8, name, "viewConst") or
                std.mem.eql(u8, name, "as");
        }
        if (ZestCommon.fqnOuterMatchesPrefix(fqn, "zest.Rc(")) {
            return std.mem.eql(u8, name, "get") or
                std.mem.eql(u8, name, "getMut") or
                std.mem.eql(u8, name, "view") or
                std.mem.eql(u8, name, "viewConst") or
                std.mem.eql(u8, name, "viewMut") or
                std.mem.eql(u8, name, "as") or
                std.mem.eql(u8, name, "asMut");
        }
        if (ZestCommon.fqnOuterMatchesPrefix(fqn, "zest.RefCell(")) {
            return std.mem.eql(u8, name, "get") or
                std.mem.eql(u8, name, "getConst");
        }
        if (ZestCommon.fqnMatchesPrefix(fqn, "zest.OwnedSlice(")) {
            return std.mem.eql(u8, name, "slice") or std.mem.eql(u8, name, "constSlice");
        }
        if (isSlotMapMethodFqn(fqn)) {
            return std.mem.eql(u8, name, "get") or
                std.mem.eql(u8, name, "getMut") or
                std.mem.eql(u8, name, "getTwoMut");
        }
        if (ZestCommon.fqnMatchesPrefix(fqn, "array_list.Aligned(") or
            ZestCommon.fqnMatchesPrefix(fqn, "array_list.AlignedManaged("))
        {
            return std.mem.eql(u8, name, "lastPtr");
        }
        if (ZestCommon.fqnMatchesPrefix(fqn, "hash_map.HashMap(") or
            ZestCommon.fqnMatchesPrefix(fqn, "hash_map.HashMapUnmanaged(") or
            ZestCommon.fqnMatchesPrefix(fqn, "hash_map.Custom(") or
            ZestCommon.fqnMatchesPrefix(fqn, "array_hash_map.Custom("))
        {
            return std.mem.eql(u8, name, "iterator") or
                std.mem.eql(u8, name, "next") or
                std.mem.eql(u8, name, "getPtr") or
                std.mem.eql(u8, name, "getPtrContext") or
                std.mem.eql(u8, name, "getPtrAdapted") or
                std.mem.eql(u8, name, "getEntry") or
                std.mem.eql(u8, name, "getEntryContext") or
                std.mem.eql(u8, name, "getEntryAdapted") or
                std.mem.eql(u8, name, "getKeyPtr") or
                std.mem.eql(u8, name, "getKeyPtrContext") or
                std.mem.eql(u8, name, "getKeyPtrAdapted") or
                std.mem.eql(u8, name, "keys") or
                std.mem.eql(u8, name, "keyIterator") or
                std.mem.eql(u8, name, "values") or
                std.mem.eql(u8, name, "valueIterator");
        }
        return false;
    }

    /// Returns true if `ty` is an owning heap container (`ArrayList`, `OwnedSlice`, `HashMap`,
    /// `ArrayHashMap`) whose element/value type is a heap `Owner`.
    fn containerHasOwnerElements(ty: Type, zcu: *Zcu) bool {
        const u = ZestCommon.unwrapOptAndErr(ty, zcu);
        if (ZestCommon.isPoisonOrNone(u)) return false;
        if (ZestCommon.isArrayListStruct(u, zcu)) {
            const elem = extractArrayListElemType(u, zcu) orelse return false;
            return isHeapOwnerType(elem, zcu);
        }
        if (ZestCommon.isStdZestOwnedSlice(u, zcu)) {
            const elem = extractOwnedSliceElemType(u, zcu) orelse return false;
            return isHeapOwnerType(elem, zcu);
        }
        if (ZestCommon.isHashMapStruct(u, zcu)) {
            const kv = extractHashMapKV(u, zcu, null);
            const val = kv.val orelse return false;
            return isHeapOwnerType(val, zcu);
        }
        if (ZestCommon.isStdZestBox(u, zcu)) {
            const child = extractBoxChildType(u, zcu) orelse return false;
            return isHeapOwnerType(child, zcu);
        }
        if (ZestCommon.isStdZestRc(u, zcu)) {
            const child = extractRcChildType(u, zcu) orelse return false;
            return isHeapOwnerType(child, zcu);
        }
        if (ZestCommon.isStdZestWeak(u, zcu)) {
            const child = extractWeakChildType(u, zcu) orelse return false;
            return isHeapOwnerType(child, zcu);
        }
        if (ZestCommon.isStdZestRefCell(u, zcu)) {
            const child = extractRefCellChildType(u, zcu) orelse return false;
            return isHeapOwnerType(child, zcu);
        }
        if (ZestCommon.isStdZestRefCellGuard(u, zcu)) {
            const child = extractRefCellGuardChildType(u, zcu) orelse return false;
            return isHeapOwnerType(child, zcu);
        }
        if (ZestCommon.isStdZestSlotMap(u, zcu)) {
            const elem = extractSlotMapElemType(u, zcu) orelse return false;
            return isHeapOwnerType(elem, zcu);
        }
        return false;
    }

    /// Returns true if `name` is a known non-consuming by-value method declared on a
    /// direct `std` heap-owner container (`ArrayList`, `MultiArrayList`, `HashMap`,
    /// `ArrayHashMap`, `ArenaAllocator`, `std.zest.OwnedSlice`) that is safe to call
    /// even through a `*const` receiver (read-only queries, clones, and `readonly_view`-
    /// preserving `MultiArrayList.{slice,items}`).
    ///
    /// Methods that return mutable pointers/slices or mutate elements in place from a
    /// by-value `self` live in `isMutBorrowStdOwnerMethod` instead so `*const` receivers
    /// are rejected with `zest.core.const_interior_mut`.
    fn isNonConsumingStdOwnerMethod(is_std: bool, fqn: []const u8, arg_ty: Type, zcu: *Zcu, name: []const u8) bool {
        if (!is_std or !isDirectHeapOwnerType(arg_ty, zcu) or !isStdOwnerNamespace(fqn)) return false;
        return std.mem.eql(u8, name, "clone") or
            std.mem.eql(u8, name, "cloneWithAllocator") or
            std.mem.eql(u8, name, "cloneContext") or
            std.mem.eql(u8, name, "cloneWithContext") or
            std.mem.eql(u8, name, "cloneWithAllocatorAndContext") or
            std.mem.eql(u8, name, "slice") or
            std.mem.eql(u8, name, "constSlice") or
            std.mem.eql(u8, name, "items") or
            std.mem.eql(u8, name, "count") or
            std.mem.eql(u8, name, "len") or
            std.mem.eql(u8, name, "nextHandle") or
            std.mem.eql(u8, name, "capacity") or
            std.mem.eql(u8, name, "queryCapacity") or
            std.mem.eql(u8, name, "contains") or
            std.mem.eql(u8, name, "containsAdapted") or
            std.mem.eql(u8, name, "containsContext") or
            std.mem.eql(u8, name, "get") or
            std.mem.eql(u8, name, "getAdapted") or
            std.mem.eql(u8, name, "getContext") or
            std.mem.eql(u8, name, "getKey") or
            std.mem.eql(u8, name, "getKeyAdapted") or
            std.mem.eql(u8, name, "getKeyContext") or
            std.mem.eql(u8, name, "getIndex") or
            std.mem.eql(u8, name, "getIndexAdapted") or
            std.mem.eql(u8, name, "getIndexContext") or
            std.mem.eql(u8, name, "getLast") or
            std.mem.eql(u8, name, "getLastOrNull") or
            std.mem.eql(u8, name, "last");
    }

    /// Returns true if `name` is an audited by-value `self: Self` method on a direct
    /// `std` heap-owner container that borrows the container mutably (returning mutable
    /// element pointers/slices/entries/iterators or mutating elements in place) without
    /// consuming or freeing ownership.
    ///
    /// Callers MUST:
    /// 1. Reject `readonly_view` receivers with `zest.core.const_interior_mut`.
    /// 2. Check the receiver as an exclusive mutable access (`is_mut = true`) against
    ///    all active borrows and check `checkOwnerNotMovedByPlace` (instead of moving).
    /// 3. Propagate a mutable active borrow onto any returned pointer/slice/entry/view.
    ///
    /// Consuming methods (`deinit`, `promote`, `promoteContext`) are deliberately
    /// excluded so they still consume/move ownership.
    fn isMutBorrowStdOwnerMethod(is_std: bool, fqn: []const u8, arg_ty: Type, zcu: *Zcu, name: []const u8) bool {
        if (!is_std or !isDirectHeapOwnerType(arg_ty, zcu) or !isStdOwnerNamespace(fqn)) return false;
        return std.mem.eql(u8, name, "getPtr") or
            std.mem.eql(u8, name, "getPtrContext") or
            std.mem.eql(u8, name, "getPtrAdapted") or
            std.mem.eql(u8, name, "getKeyPtr") or
            std.mem.eql(u8, name, "getKeyPtrContext") or
            std.mem.eql(u8, name, "getKeyPtrAdapted") or
            std.mem.eql(u8, name, "getEntry") or
            std.mem.eql(u8, name, "getEntryContext") or
            std.mem.eql(u8, name, "getEntryAdapted") or
            std.mem.eql(u8, name, "keys") or
            std.mem.eql(u8, name, "values") or
            std.mem.eql(u8, name, "iterator") or
            std.mem.eql(u8, name, "keyIterator") or
            std.mem.eql(u8, name, "valueIterator") or
            std.mem.eql(u8, name, "lastPtr") or
            std.mem.eql(u8, name, "swap") or
            std.mem.eql(u8, name, "sort") or
            std.mem.eql(u8, name, "sortSpan") or
            std.mem.eql(u8, name, "sortUnstable") or
            std.mem.eql(u8, name, "sortSpanUnstable");
    }

    /// Returns true if a non-consuming `std` owner method is strictly read-only
    /// (does not return a mutable view into the container, unlike `slice`/`items`).
    fn isReadOnlyStdOwnerMethod(is_std: bool, fqn: []const u8, arg_ty: Type, zcu: *Zcu, name: []const u8) bool {
        return isNonConsumingStdOwnerMethod(is_std, fqn, arg_ty, zcu, name) and
            !std.mem.eql(u8, name, "slice") and
            !std.mem.eql(u8, name, "items");
    }

    fn isUndefRef(self: *const CoreChecker, ref: Air.Inst.Ref) bool {
        const ip = &self.zcu.intern_pool;
        const idx = ref.toInterned() orelse return false;
        return ip.indexToKey(idx) == .undef;
    }

    fn isNullRef(self: *const CoreChecker, ref: Air.Inst.Ref) bool {
        const ip = &self.zcu.intern_pool;
        const idx = ref.toInterned() orelse return false;
        return switch (ip.indexToKey(idx)) {
            .simple_value => |sv| sv == .null,
            .undef => true,
            .opt => |o| o.val == .none,
            else => false,
        };
    }

    /// Returns true iff `ref` is a comptime-known `null` optional literal (explicitly
    /// excluding `undefined`), used for safe null-termination of same-parameter cursors.
    fn isNullOptionalRef(self: *const CoreChecker, ref: Air.Inst.Ref) bool {
        const ip = &self.zcu.intern_pool;
        const idx = ref.toInterned() orelse return false;
        return switch (ip.indexToKey(idx)) {
            .simple_value => |sv| sv == .null,
            .opt => |o| o.val == .none,
            else => false,
        };
    }

    /// Returns true iff `super` represents the same memory region or a strict ancestor
    /// of `sub` (so every borrow/alias check anchored on `super` strictly covers every
    /// access through `sub`, including across loop backedges).
    fn placeSubsumes(super: Place, sub: Place) bool {
        if (!PlaceRoot.eql(super.root, sub.root)) return false;
        if (super.truncated) return false;
        if (super.len == 0) return true;
        if (sub.len < super.len) return false;
        for (super.steps[0..super.len], sub.steps[0..super.len]) |sa, sb| {
            if (!std.meta.eql(sa, sb)) return false;
        }
        return true;
    }

    /// Returns true iff `agg_elem_places` records any per-field/per-element origin for
    /// `inst` (such as `std.zest.splitAt` disjoint slice pairs or multi-origin structs).
    fn hasAggElemPlacesForInst(self: *const CoreChecker, inst: Air.Inst.Index) bool {
        var it = self.agg_elem_places.keyIterator();
        while (it.next()) |k| {
            if (k.inst == inst) return true;
        }
        return false;
    }

    /// Applies reversed projection steps (`rev_steps`, outermost-first) onto `base`,
    /// preserving `base.root` and `base.readonly_view` while marking `.truncated` on
    /// overflow or `dropped_leaf`.
    fn applyTrailingPlaceSteps(base: Place, rev_steps: []const PlaceStep, dropped_leaf: bool) Place {
        var out = base;
        var i: usize = rev_steps.len;
        while (i > 0) {
            i -= 1;
            if (!out.push(rev_steps[i])) {
                out.truncated = true;
                break;
            }
        }
        if (dropped_leaf) out.truncated = true;
        return out;
    }

    /// Recursively verifies EVERY provenance origin reachable through `ref` (with
    /// accumulated reversed projection steps `in_rev_steps`) is strictly subsumed by
    /// `existing_p` (`.param(k)`), failing closed on depth cap, `unknown_origin_insts`,
    /// `agg_elem_places`, local `.alloc` addresses (never unwrapping `.alloc` without
    /// a `.load`), non-null static literals, or any unrecognized AIR instruction.
    ///
    /// Why: Prevents both `&local_ref` use-after-return and origin smuggling where
    /// `resolvePlace(rhs)` resolves to `param(k)` while an intermediate AIR node
    /// (`struct_field_ptr*`, `slice_elem_ptr`, `wrap_optional`, `load`, `select`,
    /// `aggregate_init`, `union_init`, or a multi-origin call/block) carries
    /// `alt_places`, `unknown_origin_insts`, or `agg_elem_places` referencing another
    /// parameter, a local variable, or an unknown origin.
    fn validateCursorRhsOriginsRec(
        self: *const CoreChecker,
        ref: Air.Inst.Ref,
        existing_p: Place,
        in_rev_steps: []const PlaceStep,
        in_dropped_leaf: bool,
        depth: usize,
        combined_ro: *bool,
        checked_any: *bool,
        saw_null_ref: *bool,
    ) bool {
        if (depth >= 32) return false;
        if (self.isUndefRef(ref)) return false;
        if (self.isNullOptionalRef(ref)) {
            saw_null_ref.* = true;
            return true;
        }

        const ip = &self.zcu.intern_pool;
        const ref_ty = self.air.typeOf(ref, ip);
        const inst = ref.toIndex() orelse {
            return classifyType(ref_ty, self.zcu) == .value;
        };

        if (self.unknown_origin_insts.contains(inst)) return false;
        if (self.hasAggElemPlacesForInst(inst)) return false;

        if (self.spilled_ssas.get(inst)) |spill_slot| {
            if (self.unknown_origin_insts.contains(spill_slot)) return false;
            if (self.hasAggElemPlacesForInst(spill_slot)) return false;
            if (self.alt_places.get(spill_slot)) |alts| {
                for (alts.items) |ap| {
                    const projected = applyTrailingPlaceSteps(ap, in_rev_steps, in_dropped_leaf);
                    if (!placeSubsumes(existing_p, projected)) return false;
                    if (projected.readonly_view) combined_ro.* = true;
                    checked_any.* = true;
                }
            }
        }
        if (self.alt_places.get(inst)) |alts| {
            for (alts.items) |ap| {
                const projected = applyTrailingPlaceSteps(ap, in_rev_steps, in_dropped_leaf);
                if (!placeSubsumes(existing_p, projected)) return false;
                if (projected.readonly_view) combined_ro.* = true;
                checked_any.* = true;
            }
        }
        var has_direct_place = false;
        if (self.ssa_places.get(inst)) |sp| {
            const projected = applyTrailingPlaceSteps(sp, in_rev_steps, in_dropped_leaf);
            if (!placeSubsumes(existing_p, projected)) return false;
            if (projected.readonly_view) combined_ro.* = true;
            checked_any.* = true;
            has_direct_place = true;
        }
        if (self.spilled_ssas.get(inst)) |spill_slot| {
            if (self.slot_places.get(spill_slot)) |sp| {
                const projected = applyTrailingPlaceSteps(sp, in_rev_steps, in_dropped_leaf);
                if (!placeSubsumes(existing_p, projected)) return false;
                if (projected.readonly_view) combined_ro.* = true;
                checked_any.* = true;
                has_direct_place = true;
            }
        }

        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        const idx = @backingInt(inst);
        const tag = tags[idx];

        var next_steps: [64]PlaceStep = undefined;
        var next_len: u8 = @intCast(@min(in_rev_steps.len, next_steps.len));
        @memcpy(next_steps[0..next_len], in_rev_steps[0..next_len]);
        var next_dropped = in_dropped_leaf or (in_rev_steps.len > next_steps.len);

        switch (tag) {
            .alloc => {
                // Reached a local `.alloc` without passing through `.load` (e.g. `&local_p`,
                // `&local_t`, `&local_mv`): a stack address is never `.param(k)`-rooted.
                return false;
            },
            .arg => {
                const pid = self.param_insts.get(inst) orelse return false;
                var base: Place = .{ .root = .{ .param = pid } };
                if (self.isConstPtrToViewOrOwner(self.air.typeOfIndex(inst, ip)) or
                    (pid == 0 and self.param0_is_ro_iface_default))
                {
                    base.readonly_view = true;
                }
                const projected = applyTrailingPlaceSteps(base, next_steps[0..next_len], next_dropped);
                if (!placeSubsumes(existing_p, projected)) return false;
                if (projected.readonly_view) combined_ro.* = true;
                checked_any.* = true;
                return true;
            },
            .load => {
                const op = datas[idx].ty_op.operand;
                if (self.isConstPtrToViewOrOwner(self.air.typeOfIndex(inst, ip)) or
                    (self.isConstPtrToViewOrOwner(self.air.typeOf(op, ip)) and !self.isLocalAllocPtrCast(op)))
                {
                    combined_ro.* = true;
                }
                // Check whether `op` directly addresses a local `.alloc` slot (via pointer
                // casts or field/element/payload projections). If so, validate `slot_places[slot]`
                // and `alt_places[slot]` (plus any peeled intermediate `alt_places`) with all
                // peeled + trailing steps applied; otherwise recurse into `op`.
                var peel_steps: [64]PlaceStep = next_steps;
                var peel_len: u8 = next_len;
                var peel_dropped: bool = next_dropped;
                var cur_op_opt = op.toIndex();
                var local_slot: ?Air.Inst.Index = null;
                var peel_ro = false;
                for (0..32) |_| {
                    const cur_op = cur_op_opt orelse break;
                    if (self.unknown_origin_insts.contains(cur_op)) return false;
                    if (self.hasAggElemPlacesForInst(cur_op)) return false;
                    if (self.alt_places.get(cur_op)) |alts| {
                        for (alts.items) |ap| {
                            var projected = applyTrailingPlaceSteps(ap, peel_steps[0..peel_len], peel_dropped);
                            if (peel_ro) projected.readonly_view = true;
                            if (!placeSubsumes(existing_p, projected)) return false;
                            if (projected.readonly_view) combined_ro.* = true;
                            checked_any.* = true;
                        }
                    }
                    const cidx = @backingInt(cur_op);
                    switch (tags[cidx]) {
                        .alloc => {
                            local_slot = cur_op;
                            break;
                        },
                        .ptr_cast => {
                            if (self.isConstPtrToViewOrOwner(self.air.typeOfIndex(cur_op, ip)) and
                                !self.isLocalAllocPtrCast(cur_op.toRef()))
                            {
                                peel_ro = true;
                            }
                            cur_op_opt = datas[cidx].ty_op.operand.toIndex();
                        },
                        .struct_field_ptr_index_0, .struct_field_ptr_index_1, .struct_field_ptr_index_2, .struct_field_ptr_index_3 => |ft| {
                            const fi: u32 = switch (ft) {
                                .struct_field_ptr_index_0 => 0,
                                .struct_field_ptr_index_1 => 1,
                                .struct_field_ptr_index_2 => 2,
                                .struct_field_ptr_index_3 => 3,
                                else => unreachable,
                            };
                            pushRevPlaceStep(&peel_steps, &peel_len, &peel_dropped, .{ .field = fi });
                            cur_op_opt = datas[cidx].ty_op.operand.toIndex();
                        },
                        .struct_field_ptr => {
                            const sf = self.air.extraData(Air.StructField, datas[cidx].ty_pl.payload).data;
                            pushRevPlaceStep(&peel_steps, &peel_len, &peel_dropped, .{ .field = sf.field_index });
                            cur_op_opt = sf.struct_operand.toIndex();
                        },
                        .optional_payload_ptr, .optional_payload_ptr_set => {
                            pushRevPlaceStep(&peel_steps, &peel_len, &peel_dropped, .opt_payload);
                            cur_op_opt = datas[cidx].ty_op.operand.toIndex();
                        },
                        .unwrap_errunion_payload_ptr, .errunion_payload_ptr_set => {
                            pushRevPlaceStep(&peel_steps, &peel_len, &peel_dropped, .err_payload);
                            cur_op_opt = datas[cidx].ty_op.operand.toIndex();
                        },
                        .slice_elem_ptr, .ptr_elem_ptr => {
                            const b = self.air.extraData(Air.Bin, datas[cidx].ty_pl.payload).data;
                            const step: PlaceStep = if (constU64(b.rhs, ip)) |u| .{ .elem_const = u } else .elem_dyn;
                            pushRevPlaceStep(&peel_steps, &peel_len, &peel_dropped, step);
                            cur_op_opt = b.lhs.toIndex();
                        },
                        .try_ptr, .try_ptr_cold => {
                            cur_op_opt = self.air.unwrapTryPtr(cur_op).error_union_ptr.toIndex();
                        },
                        else => break,
                    }
                } else {
                    return false;
                }
                if (local_slot) |slot| {
                    var slot_had_origin = false;
                    if (self.slot_places.get(slot)) |sp| {
                        var projected = applyTrailingPlaceSteps(sp, peel_steps[0..peel_len], peel_dropped);
                        if (peel_ro) projected.readonly_view = true;
                        if (!placeSubsumes(existing_p, projected)) return false;
                        if (projected.readonly_view) combined_ro.* = true;
                        checked_any.* = true;
                        slot_had_origin = true;
                    }
                    if (self.alt_places.get(slot)) |alts| {
                        for (alts.items) |ap| {
                            var projected = applyTrailingPlaceSteps(ap, peel_steps[0..peel_len], peel_dropped);
                            if (peel_ro) projected.readonly_view = true;
                            if (!placeSubsumes(existing_p, projected)) return false;
                            if (projected.readonly_view) combined_ro.* = true;
                            checked_any.* = true;
                            slot_had_origin = true;
                        }
                    }
                    return slot_had_origin;
                }
                return self.validateCursorRhsOriginsRec(op, existing_p, next_steps[0..next_len], next_dropped, depth + 1, combined_ro, checked_any, saw_null_ref);
            },
            .struct_field_ptr_index_0, .struct_field_ptr_index_1, .struct_field_ptr_index_2, .struct_field_ptr_index_3 => |ft| {
                const fi: u32 = switch (ft) {
                    .struct_field_ptr_index_0 => 0,
                    .struct_field_ptr_index_1 => 1,
                    .struct_field_ptr_index_2 => 2,
                    .struct_field_ptr_index_3 => 3,
                    else => unreachable,
                };
                pushRevPlaceStep(&next_steps, &next_len, &next_dropped, .{ .field = fi });
                return self.validateCursorRhsOriginsRec(datas[idx].ty_op.operand, existing_p, next_steps[0..next_len], next_dropped, depth + 1, combined_ro, checked_any, saw_null_ref);
            },
            .struct_field_ptr, .agg_field_val => {
                const sf = self.air.extraData(Air.StructField, datas[idx].ty_pl.payload).data;
                pushRevPlaceStep(&next_steps, &next_len, &next_dropped, .{ .field = sf.field_index });
                return self.validateCursorRhsOriginsRec(sf.struct_operand, existing_p, next_steps[0..next_len], next_dropped, depth + 1, combined_ro, checked_any, saw_null_ref);
            },
            .slice_elem_ptr, .ptr_elem_ptr => {
                const b = self.air.extraData(Air.Bin, datas[idx].ty_pl.payload).data;
                const step: PlaceStep = if (constU64(b.rhs, ip)) |u| .{ .elem_const = u } else .elem_dyn;
                pushRevPlaceStep(&next_steps, &next_len, &next_dropped, step);
                return self.validateCursorRhsOriginsRec(b.lhs, existing_p, next_steps[0..next_len], next_dropped, depth + 1, combined_ro, checked_any, saw_null_ref);
            },
            .array_elem_val, .slice_elem_val, .ptr_elem_val => {
                const step: PlaceStep = if (constU64(datas[idx].bin_op.rhs, ip)) |u| .{ .elem_const = u } else .elem_dyn;
                pushRevPlaceStep(&next_steps, &next_len, &next_dropped, step);
                return self.validateCursorRhsOriginsRec(datas[idx].bin_op.lhs, existing_p, next_steps[0..next_len], next_dropped, depth + 1, combined_ro, checked_any, saw_null_ref);
            },
            .optional_payload_ptr, .optional_payload_ptr_set, .optional_payload => {
                pushRevPlaceStep(&next_steps, &next_len, &next_dropped, .opt_payload);
                return self.validateCursorRhsOriginsRec(datas[idx].ty_op.operand, existing_p, next_steps[0..next_len], next_dropped, depth + 1, combined_ro, checked_any, saw_null_ref);
            },
            .unwrap_errunion_payload_ptr, .errunion_payload_ptr_set, .unwrap_errunion_payload => {
                pushRevPlaceStep(&next_steps, &next_len, &next_dropped, .err_payload);
                return self.validateCursorRhsOriginsRec(datas[idx].ty_op.operand, existing_p, next_steps[0..next_len], next_dropped, depth + 1, combined_ro, checked_any, saw_null_ref);
            },
            .ptr_cast, .slice_ptr, .array_to_slice, .wrap_optional, .wrap_errunion_payload, .error_cast, .splat => {
                if (tag == .ptr_cast and self.isConstPtrToViewOrOwner(self.air.typeOfIndex(inst, ip)) and
                    !self.isLocalAllocPtrCast(inst.toRef()))
                {
                    combined_ro.* = true;
                }
                return self.validateCursorRhsOriginsRec(datas[idx].ty_op.operand, existing_p, next_steps[0..next_len], next_dropped, depth + 1, combined_ro, checked_any, saw_null_ref);
            },
            .slice => {
                const b = self.air.extraData(Air.Bin, datas[idx].ty_pl.payload).data;
                const step: PlaceStep = if (constU64(b.rhs, ip)) |l|
                    .{ .slice_range = .{ .start = 0, .end = l } }
                else
                    .elem_dyn;
                pushRevPlaceStep(&next_steps, &next_len, &next_dropped, step);
                return self.validateCursorRhsOriginsRec(b.lhs, existing_p, next_steps[0..next_len], next_dropped, depth + 1, combined_ro, checked_any, saw_null_ref);
            },
            .ptr_add => {
                const b = self.air.extraData(Air.Bin, datas[idx].ty_pl.payload).data;
                const step: PlaceStep = if (constU64(b.rhs, ip)) |start|
                    .{ .slice_range = .{ .start = start, .end = null } }
                else
                    .elem_dyn;
                pushRevPlaceStep(&next_steps, &next_len, &next_dropped, step);
                return self.validateCursorRhsOriginsRec(b.lhs, existing_p, next_steps[0..next_len], next_dropped, depth + 1, combined_ro, checked_any, saw_null_ref);
            },
            .ptr_sub => {
                const b = self.air.extraData(Air.Bin, datas[idx].ty_pl.payload).data;
                pushRevPlaceStep(&next_steps, &next_len, &next_dropped, .elem_dyn);
                return self.validateCursorRhsOriginsRec(b.lhs, existing_p, next_steps[0..next_len], next_dropped, depth + 1, combined_ro, checked_any, saw_null_ref);
            },
            .@"try", .try_cold => {
                return self.validateCursorRhsOriginsRec(self.air.unwrapTry(inst).error_union, existing_p, next_steps[0..next_len], next_dropped, depth + 1, combined_ro, checked_any, saw_null_ref);
            },
            .try_ptr, .try_ptr_cold => {
                return self.validateCursorRhsOriginsRec(self.air.unwrapTryPtr(inst).error_union_ptr, existing_p, next_steps[0..next_len], next_dropped, depth + 1, combined_ro, checked_any, saw_null_ref);
            },
            .select => {
                const b = self.air.extraData(Air.Bin, datas[idx].pl_op.payload).data;
                if (!self.validateCursorRhsOriginsRec(b.lhs, existing_p, next_steps[0..next_len], next_dropped, depth + 1, combined_ro, checked_any, saw_null_ref)) return false;
                if (!self.validateCursorRhsOriginsRec(b.rhs, existing_p, next_steps[0..next_len], next_dropped, depth + 1, combined_ro, checked_any, saw_null_ref)) return false;
                return true;
            },
            .aggregate_init => {
                const ty = self.air.typeOfIndex(inst, ip);
                const len: usize = @intCast(ty.arrayLen(self.zcu));
                const elems: []const Air.Inst.Ref = @ptrCast(self.air.extra.items[datas[idx].ty_pl.payload..][0..len]);
                for (elems) |el| {
                    const el_ty = self.air.typeOf(el, ip);
                    if (classifyType(el_ty, self.zcu) == .value) continue;
                    var el_checked = false;
                    var el_null = false;
                    if (!self.validateCursorRhsOriginsRec(el, existing_p, &.{}, false, depth + 1, combined_ro, &el_checked, &el_null)) return false;
                    if (!el_checked and !el_null) return false;
                    if (el_checked) checked_any.* = true;
                    if (el_null) saw_null_ref.* = true;
                }
                return true;
            },
            .union_init => {
                const ui = self.air.extraData(Air.UnionInit, datas[idx].ty_pl.payload).data;
                const init_ty = self.air.typeOf(ui.init, ip);
                if (classifyType(init_ty, self.zcu) == .value) return true;
                var init_checked = false;
                var init_null = false;
                if (!self.validateCursorRhsOriginsRec(ui.init, existing_p, &.{}, false, depth + 1, combined_ro, &init_checked, &init_null)) return false;
                if (!init_checked and !init_null) return false;
                if (init_checked) checked_any.* = true;
                if (init_null) saw_null_ref.* = true;
                return true;
            },
            .call, .call_always_tail, .call_never_tail, .call_never_inline, .block, .dbg_inline_block, .loop, .cond_br, .switch_br, .loop_switch_br => {
                const has_alt = if (self.alt_places.get(inst)) |alts| alts.items.len > 0 else false;
                return has_direct_place or has_alt;
            },
            else => return false,
        }
    }

    /// Validates whether a whole-slot reassignment of an already-initialized ref/view
    /// variable `alloc_inst` to `rhs` is a sound same-parameter cursor advance (e.g.
    /// linked-list / tree traversal `while (cur.?.parent()) |p| { cur = p; }` or
    /// `cur = null;`).
    ///
    /// Why: Cursor loops over a single borrowed parameter never mix lifetimes, never
    /// introduce stack-local escapes, and never escape `alloc_inst`'s existing borrow
    /// footprint on `param(k)` as long as `existing_p` strictly subsumes every origin of
    /// `rhs` (preventing loop-carried field-retargeting alias bypasses) and `readonly_view`
    /// remains invariant across loop iterations.
    ///
    /// How: Requires `!has_partial_write`, no unknown/split-aggregate origins on either
    /// side, an existing non-truncated `.param(k)` `slot_places[alloc_inst]` subsuming
    /// all `alt_places[alloc_inst]` and allocator origins, and `rhs` being either a
    /// comptime `null` optional literal or recursively verified by
    /// `validateCursorRhsOriginsRec` without flipping `readonly_view` from `false` to `true`.
    fn trySameParamCursorReassign(
        self: *CoreChecker,
        alloc_inst: Air.Inst.Index,
        alloc_elem: Type,
        rhs: Air.Inst.Ref,
        has_partial_write: bool,
    ) Zcu.SemaError!bool {
        if (has_partial_write) return false;
        if (self.unknown_origin_insts.contains(alloc_inst)) return false;
        if (self.hasAggElemPlacesForInst(alloc_inst)) return false;

        const existing_p = self.slot_places.get(alloc_inst) orelse return false;
        if (existing_p.root != .param or existing_p.truncated) return false;
        const param_id = existing_p.root.param;

        if (self.alt_places.get(alloc_inst)) |alts| {
            for (alts.items) |ap| {
                if (!placeSubsumes(existing_p, ap)) return false;
            }
        }
        if (self.allocator_origins.get(alloc_inst)) |ao| {
            if (ao.root != .param or ao.root.param != param_id) return false;
        }
        if (self.allocator_alt_origins.get(alloc_inst)) |aos| {
            for (aos.items) |ao| {
                if (ao.root != .param or ao.root.param != param_id) return false;
            }
        }

        if (self.isUndefRef(rhs)) return false;

        var rhs_aos: std.ArrayListUnmanaged(Place) = .empty;
        defer rhs_aos.deinit(self.zcu.gpa);
        try self.collectAllocatorOriginsRec(rhs, &rhs_aos, 0);
        for (rhs_aos.items) |ao| {
            if (ao.root != .param or ao.root.param != param_id) return false;
        }

        // Comptime `null` terminates the cursor without losing its `.param(k)` provenance.
        if (self.isNullOptionalRef(rhs)) {
            try self.slot_all_static.put(self.zcu.gpa, alloc_inst, false);
            return true;
        }

        var combined_ro = existing_p.readonly_view or self.isConstPtrToViewOrOwner(alloc_elem);
        var checked_any = false;
        var saw_null_ref = false;
        if (!self.validateCursorRhsOriginsRec(rhs, existing_p, &.{}, false, 0, &combined_ro, &checked_any, &saw_null_ref)) {
            return false;
        }
        if (!checked_any and !saw_null_ref) return false;
        // Reject any transition that would flip `readonly_view` from `false` to `true`
        // so `slot_places[alloc_inst].readonly_view` stays invariant across single-pass loops.
        if (combined_ro and !existing_p.readonly_view) return false;

        try self.slot_all_static.put(self.zcu.gpa, alloc_inst, false);
        return true;
    }

    /// Returns true iff `agg` is `std.zest.Uring.uninit` (`initialized == false`),
    /// allowing `var rt: std.zest.Uring = .uninit; try rt.init(...);` to start `.uninit`
    /// and avoid false leak diagnostics when `init` returns an error.
    fn isUninitUringAggregate(self: *const CoreChecker, ty: Type, agg: InternPool.Key.Aggregate) bool {
        if (!ZestCommon.isStdZestUring(ty, self.zcu)) return false;
        const ip = &self.zcu.intern_pool;
        const st = ip.loadStructType(ty.toIntern());
        if (!ZestCommon.structFieldsAreResolved(st, ip)) return false;
        const fnames = st.field_names.get(ip);
        for (fnames, 0..) |fname_ip, fi| {
            if (std.mem.eql(u8, fname_ip.toSlice(ip), "initialized")) {
                const elem_ip: InternPool.Index = switch (agg.storage) {
                    .elems => |es| if (fi < es.len) es[fi] else return false,
                    else => return false,
                };
                return elem_ip == .bool_false;
            }
        }
        return false;
    }

    /// Rejects interned comptime struct-literal forgeries of `std.zest.Uring` (anything
    /// other than direct `Uring.uninit` with `initialized == false`, or ANY `Uring`
    /// accessed through a comptime `.ptr`/`.slice`), `std.zest.Uring.ProvidedPacket`,
    /// or any future handle (`std.Io.Future`, `std.zest.Future`, `std.zest.Uring.TaskHandle`).
    ///
    /// Why: Zig constant-folds comptime-known struct literals (and `&const_rt` pointers
    /// to them) directly into interned `.aggregate`/`.ptr` values instead of emitting
    /// runtime `.aggregate_init` instructions.
    fn checkNoForgedHandleConstRef(self: *const CoreChecker, ref: Air.Inst.Ref) Zcu.SemaError!void {
        const ip_idx = ref.toInterned() orelse return;
        try self.checkNoForgedHandleIpValue(ip_idx, 0, false);
    }

    /// Checks an interned constant value iteratively (cycle-safe, no fixed depth cap)
    /// to reject forged comptime handle literals or comptime pointers to opaque handles
    /// (`Uring`, `SlotMap`, `ProvidedPacket`, `Future`, `Arena`, `GlobalSlice`).
    ///
    /// Fast-paths scalar constants with zero allocations; allocates a visited set and
    /// explicit worklist only for compound or pointer-bearing values.
    fn checkNoForgedHandleIpValue(self: *const CoreChecker, root_ip: InternPool.Index, depth: usize, root_under_ptr: bool) Zcu.SemaError!void {
        _ = depth;
        const ip = &self.zcu.intern_pool;
        switch (ip.indexToKey(root_ip)) {
            .ptr, .undef, .slice, .opt, .error_union, .un, .aggregate => {},
            else => return,
        }
        const VisitKey = struct { ip_idx: InternPool.Index, under_ptr: bool };
        const gpa = self.zcu.gpa;
        var visited: std.AutoHashMapUnmanaged(VisitKey, void) = .empty;
        defer visited.deinit(gpa);
        var stack: std.ArrayListUnmanaged(VisitKey) = .empty;
        defer stack.deinit(gpa);
        try visited.put(gpa, .{ .ip_idx = root_ip, .under_ptr = root_under_ptr }, {});
        try stack.append(gpa, .{ .ip_idx = root_ip, .under_ptr = root_under_ptr });

        while (stack.pop()) |cur| {
            const ip_idx = cur.ip_idx;
            const under_ptr = cur.under_ptr;
            switch (ip.indexToKey(ip_idx)) {
                .ptr => |p| {
                    const ptr_ty: Type = .fromInterned(p.ty);
                    if (!ZestCommon.isPoisonOrNone(ptr_ty) and ptr_ty.zigTypeTag(self.zcu) == .pointer) {
                        const child = ptr_ty.childType(self.zcu);
                        if (typeCanReachUring(child, self.zcu) or
                            ZestCommon.isStdZestProvidedPacket(child, self.zcu) or
                            ZestCommon.isStdZestGpuGlobalSlice(child, self.zcu) or
                            ZestCommon.isAnyFutureType(child, self.zcu) or
                            ZestCommon.isStdZestRefCellGuard(child, self.zcu))
                        {
                            return self.fail("zest.core.type_wall: comptime pointer to '{f}' is forbidden in Core Zest (runtime handles must live in a local initialized 'var')", .{child.fmt(self.zcu)});
                        }
                    }
                    const next_ip: ?InternPool.Index = switch (p.base_addr) {
                        .uav => |uav| uav.val,
                        .comptime_field => |cf| cf,
                        .field => |f| f.base,
                        .arr_elem => |e| e.base,
                        .opt_payload, .eu_payload => |base| base,
                        .nav => |nav| if (ip.getNav(nav).resolved) |res|
                            (if (res.value != .none) res.value else null)
                        else
                            null,
                        else => null,
                    };
                    if (next_ip) |ni| {
                        const nk: VisitKey = .{ .ip_idx = ni, .under_ptr = true };
                        if ((try visited.getOrPut(gpa, nk)).found_existing == false) {
                            try stack.append(gpa, nk);
                        }
                    }
                },
                .undef => |undef_ty_ip| {
                    if (under_ptr) {
                        const uty: Type = .fromInterned(undef_ty_ip);
                        if (typeCanReachUring(uty, self.zcu) or
                            ZestCommon.isStdZestProvidedPacket(uty, self.zcu) or
                            ZestCommon.isStdZestGpuGlobalSlice(uty, self.zcu) or
                            ZestCommon.isAnyFutureType(uty, self.zcu))
                        {
                            return self.fail("zest.core.type_wall: comptime pointer to undefined '{f}' is forbidden in Core Zest", .{uty.fmt(self.zcu)});
                        }
                    }
                },
                .slice => |s| {
                    const nk: VisitKey = .{ .ip_idx = s.ptr, .under_ptr = true };
                    if (!(try visited.getOrPut(gpa, nk)).found_existing) try stack.append(gpa, nk);
                },
                .opt => |o| if (o.val != .none) {
                    const nk: VisitKey = .{ .ip_idx = o.val, .under_ptr = under_ptr };
                    if (!(try visited.getOrPut(gpa, nk)).found_existing) try stack.append(gpa, nk);
                },
                .error_union => |eu| switch (eu.val) {
                    .payload => |p| {
                        const nk: VisitKey = .{ .ip_idx = p, .under_ptr = under_ptr };
                        if (!(try visited.getOrPut(gpa, nk)).found_existing) try stack.append(gpa, nk);
                    },
                    else => {},
                },
                .un => |u| if (u.val != .none) {
                    const nk: VisitKey = .{ .ip_idx = u.val, .under_ptr = under_ptr };
                    if (!(try visited.getOrPut(gpa, nk)).found_existing) try stack.append(gpa, nk);
                },
                .aggregate => |agg| {
                    const ty: Type = .fromInterned(agg.ty);
                    if (ZestCommon.isStdZestUring(ty, self.zcu)) {
                        if (under_ptr or !self.isUninitUringAggregate(ty, agg)) {
                            return self.fail("zest.core.type_wall: direct struct-literal construction or comptime pointer to std.zest.Uring is forbidden in Core Zest (use 'var rt: std.zest.Uring = .uninit;' and 'try rt.init(...)')", .{});
                        }
                        continue;
                    }
                    if (ZestCommon.isStdZestSlotMap(ty, self.zcu)) {
                        if (under_ptr or !self.isEmptySlotMapAggregate(ty, agg, 0)) {
                            return self.fail("zest.core.type_wall: forged non-empty struct-literal construction of '{f}' is forbidden in Core Zest (use '.empty' or 'init()')", .{ty.fmt(self.zcu)});
                        }
                        continue;
                    }
                    if (ZestCommon.isStdZestRefCell(ty, self.zcu)) {
                        if (under_ptr or !self.isInitialRefCellAggregate(ty, agg)) {
                            return self.fail("zest.core.type_wall: forged struct-literal construction or comptime pointer to '{f}' is forbidden in Core Zest (use 'init(...)')", .{ty.fmt(self.zcu)});
                        }
                    }
                    if (ZestCommon.isStdZestCell(ty, self.zcu) and under_ptr) {
                        return self.fail("zest.core.const_interior_mut: comptime pointer to interior-mutable '{f}' is forbidden in Core Zest (store in a runtime 'var' or heap allocation)", .{ty.fmt(self.zcu)});
                    }
                    if (ZestCommon.isStdZestProvidedPacket(ty, self.zcu) or
                        ZestCommon.isStdZestGpuGlobalSlice(ty, self.zcu) or
                        ZestCommon.isAnyFutureType(ty, self.zcu) or
                        ZestCommon.isStdZestSlotMapTwoMut(ty, self.zcu) or
                        ZestCommon.isStdZestRc(ty, self.zcu) or
                        ZestCommon.isStdZestWeak(ty, self.zcu) or
                        ZestCommon.isStdZestRefCellGuard(ty, self.zcu) or
                        (ZestCommon.isStdZestArena(ty, self.zcu) and !ZestCommon.isStdModNav(self.zcu, self.owner_nav)))
                    {
                        return self.fail("zest.core.type_wall: direct struct-literal construction of '{f}' is forbidden in Core Zest", .{ty.fmt(self.zcu)});
                    }
                    switch (agg.storage) {
                        .bytes => {},
                        .repeated_elem => |el| {
                            const nk: VisitKey = .{ .ip_idx = el, .under_ptr = under_ptr };
                            if (!(try visited.getOrPut(gpa, nk)).found_existing) try stack.append(gpa, nk);
                        },
                        .elems => |es| {
                            for (es) |el| {
                                const nk: VisitKey = .{ .ip_idx = el, .under_ptr = under_ptr };
                                if (!(try visited.getOrPut(gpa, nk)).found_existing) try stack.append(gpa, nk);
                            }
                        },
                    }
                },
                else => {},
            }
        }
    }

    /// Returns true iff `agg` is a clean unborrowed `std.zest.RefCell(T)` aggregate
    /// (`borrow_state == 0`), allowing default field initializers (`RefCell(T).init(...)`)
    /// while rejecting forged non-zero `borrow_state` literals.
    fn isInitialRefCellAggregate(self: *const CoreChecker, ty: Type, agg: InternPool.Key.Aggregate) bool {
        if (!ZestCommon.isStdZestRefCell(ty, self.zcu)) return false;
        const ip = &self.zcu.intern_pool;
        const st = ip.loadStructType(ty.toIntern());
        if (!ZestCommon.structFieldsAreResolved(st, ip)) return false;
        const fnames = st.field_names.get(ip);
        const elems = switch (agg.storage) {
            .elems => |es| es,
            else => return false,
        };
        if (elems.len != fnames.len) return false;
        for (fnames, elems) |fname_ip, elem_ip| {
            if (std.mem.eql(u8, fname_ip.toSlice(ip), "borrow_state")) {
                return switch (ip.indexToKey(elem_ip)) {
                    .int => |iv| switch (iv.storage) {
                        .u64 => |u| u == 0,
                        .i64 => |si| si == 0,
                        else => false,
                    },
                    else => false,
                };
            }
        }
        return false;
    }

    /// Returns true iff `agg` is an empty `std.zest.SlotMap(T)` aggregate (`.empty`:
    /// all internal SoA `ArrayListUnmanaged` buffers have `capacity == 0` and
    /// `live_count == 0`).
    fn isEmptySlotMapAggregate(self: *const CoreChecker, ty: Type, agg: InternPool.Key.Aggregate, depth: usize) bool {
        if (!ZestCommon.isStdZestSlotMap(ty, self.zcu)) return false;
        const ip = &self.zcu.intern_pool;
        const st = ip.loadStructType(ty.toIntern());
        if (!ZestCommon.structFieldsAreResolved(st, ip)) return false;
        const fnames = st.field_names.get(ip);
        const elems = switch (agg.storage) {
            .elems => |es| es,
            else => return false,
        };
        if (elems.len != fnames.len) return false;
        for (fnames, elems) |fname_ip, elem_ip| {
            if (std.mem.eql(u8, fname_ip.toSlice(ip), "live_count")) {
                const is_zero = switch (ip.indexToKey(elem_ip)) {
                    .int => |iv| switch (iv.storage) {
                        .u64 => |u| u == 0,
                        .i64 => |si| si == 0,
                        else => false,
                    },
                    else => false,
                };
                if (!is_zero) return false;
            } else if (!self.isNonOwningIpValue(elem_ip, depth + 1)) {
                return false;
            }
        }
        return true;
    }

    fn isEmptyContainerRef(self: *const CoreChecker, ref: Air.Inst.Ref) bool {
        const ip = &self.zcu.intern_pool;
        const idx = ref.toInterned() orelse return false;
        const agg = switch (ip.indexToKey(idx)) {
            .aggregate => |a| a,
            else => return false,
        };
        const ty: Type = .fromInterned(agg.ty);
        if (self.isUninitUringAggregate(ty, agg)) return true;
        if (!ZestCommon.isArrayListStruct(ty, self.zcu) and !ZestCommon.isMultiArrayListStruct(ty, self.zcu)) {
            return false;
        }
        const st = ip.loadStructType(ty.toIntern());
        if (!ZestCommon.structFieldsAreResolved(st, ip)) return false;
        const fnames = st.field_names.get(ip);
        for (fnames, 0..) |fname_ip, fi| {
            if (std.mem.eql(u8, fname_ip.toSlice(ip), "capacity")) {
                const elem_ip: InternPool.Index = switch (agg.storage) {
                    .elems => |es| if (fi < es.len) es[fi] else return false,
                    else => return false,
                };
                return switch (ip.indexToKey(elem_ip)) {
                    .int => |iv| switch (iv.storage) {
                        .u64 => |u| u == 0,
                        .i64 => |si| si == 0,
                        else => false,
                    },
                    else => false,
                };
            }
        }
        return false;
    }

    fn isNonOwningOwnerValue(self: *const CoreChecker, ref: Air.Inst.Ref) bool {
        if (self.isUndefRef(ref) or self.isNullRef(ref) or self.isEmptyContainerRef(ref)) return true;
        const ip_idx = ref.toInterned() orelse return false;
        return self.isNonOwningIpValue(ip_idx, 0);
    }

    fn isNonOwningIpValue(self: *const CoreChecker, ip_idx: InternPool.Index, depth: usize) bool {
        if (depth >= 8) return false;
        const ip = &self.zcu.intern_pool;
        switch (ip.indexToKey(ip_idx)) {
            .undef => return true,
            .simple_value => |sv| return sv == .null,
            .opt => |o| return if (o.val == .none) true else self.isNonOwningIpValue(o.val, depth + 1),
            .error_union => |eu| return switch (eu.val) {
                .payload => |p| self.isNonOwningIpValue(p, depth + 1),
                else => true,
            },
            .un => |u| return if (u.val == .none) true else self.isNonOwningIpValue(u.val, depth + 1),
            .aggregate => |agg| {
                const ty: Type = .fromInterned(agg.ty);
                if (!isHeapOwnerType(ty, self.zcu)) return true;
                if (ZestCommon.isArrayListStruct(ty, self.zcu) or ZestCommon.isMultiArrayListStruct(ty, self.zcu)) {
                    const st = ip.loadStructType(ty.toIntern());
                    if (!ZestCommon.structFieldsAreResolved(st, ip)) return false;
                    const fnames = st.field_names.get(ip);
                    for (fnames, 0..) |fname_ip, fi| {
                        if (std.mem.eql(u8, fname_ip.toSlice(ip), "capacity")) {
                            const elem_ip: InternPool.Index = switch (agg.storage) {
                                .elems => |es| if (fi < es.len) es[fi] else return false,
                                else => return false,
                            };
                            return switch (ip.indexToKey(elem_ip)) {
                                .int => |iv| switch (iv.storage) {
                                    .u64 => |u| u == 0,
                                    .i64 => |si| si == 0,
                                    else => false,
                                },
                                else => false,
                            };
                        }
                    }
                    return false;
                }
                if (ZestCommon.isStdZestStructType(ty, self.zcu, "zest.OwnedSlice(", .{})) {
                    const st = ip.loadStructType(ty.toIntern());
                    if (!ZestCommon.structFieldsAreResolved(st, ip)) return false;
                    const fnames = st.field_names.get(ip);
                    for (fnames, 0..) |fname_ip, fi| {
                        if (std.mem.eql(u8, fname_ip.toSlice(ip), "items")) {
                            const elem_ip: InternPool.Index = switch (agg.storage) {
                                .elems => |es| if (fi < es.len) es[fi] else return false,
                                else => return false,
                            };
                            return switch (ip.indexToKey(elem_ip)) {
                                .slice => |sl| switch (ip.indexToKey(sl.len)) {
                                    .int => |iv| switch (iv.storage) {
                                        .u64 => |u| u == 0,
                                        .i64 => |si| si == 0,
                                        else => false,
                                    },
                                    else => false,
                                },
                                else => false,
                            };
                        }
                    }
                    return false;
                }
                if (self.isUninitUringAggregate(ty, agg)) return true;
                if (self.isEmptySlotMapAggregate(ty, agg, depth)) return true;
                if (ZestCommon.isHashMapStruct(ty, self.zcu)) return false;
                if (isKnownOwnerStruct(ty, self.zcu)) return false;
                return switch (agg.storage) {
                    .bytes => true,
                    .repeated_elem => |el| self.isNonOwningIpValue(el, depth + 1),
                    .elems => |es| blk: {
                        for (es) |el| {
                            if (!self.isNonOwningIpValue(el, depth + 1)) break :blk false;
                        }
                        break :blk true;
                    },
                };
            },
            else => return !isHeapOwnerType(.fromInterned(ip.typeOf(ip_idx)), self.zcu),
        }
    }

    fn registerOwnerAlloc(self: *CoreChecker, alloc_inst: Air.Inst.Index, elem_ty: Type) Zcu.SemaError!void {
        var prefix: [max_owner_depth]OwnerSubStep = @splat(.{ .kind = .field, .idx = 0 });
        try self.registerOwnerAllocRec(alloc_inst, elem_ty, elem_ty, &prefix, 0);
    }

    fn registerOwnerAllocRec(
        self: *CoreChecker,
        alloc_inst: Air.Inst.Index,
        root_ty: Type,
        ty: Type,
        prefix: *[max_owner_depth]OwnerSubStep,
        depth: u8,
    ) Zcu.SemaError!void {
        const gpa = self.zcu.gpa;
        const ip = &self.zcu.intern_pool;
        const u = ZestCommon.unwrapOptAndErr(ty, self.zcu);
        if (isDirectHeapOwnerType(u, self.zcu)) {
            var key: OwnerKey = .{ .alloc = alloc_inst, .len = depth };
            for (0..depth) |i| key.steps[i] = prefix[i];
            try self.owners.put(gpa, key, .uninit);
            return;
        }
        if (depth >= max_owner_depth) {
            return self.fail("zest.core.unsupported_op: nested affine owner exceeds max tracking depth ({d}) in type '{f}'", .{ max_owner_depth, root_ty.fmt(self.zcu) });
        }
        switch (u.zigTypeTag(self.zcu)) {
            .@"struct" => {
                if (u.isTuple(self.zcu)) {
                    const tuple = ip.indexToKey(u.toIntern()).tuple_type;
                    var added = false;
                    for (tuple.types.get(ip), 0..) |fty_ip, fi| {
                        const fty: Type = .fromInterned(fty_ip);
                        if (isHeapOwnerType(fty, self.zcu)) {
                            prefix[depth] = .{ .kind = .field, .idx = @intCast(fi) };
                            try self.registerOwnerAllocRec(alloc_inst, root_ty, fty, prefix, depth + 1);
                            added = true;
                        }
                    }
                    if (!added) {
                        var key: OwnerKey = .{ .alloc = alloc_inst, .len = depth };
                        for (0..depth) |i| key.steps[i] = prefix[i];
                        try self.owners.put(gpa, key, .uninit);
                    }
                    return;
                }
                const st = ip.loadStructType(u.toIntern());
                if (ZestCommon.structFieldsAreResolved(st, ip)) {
                    var added = false;
                    for (st.field_types.get(ip), 0..) |fty_ip, fi| {
                        const fty: Type = .fromInterned(fty_ip);
                        if (isHeapOwnerType(fty, self.zcu)) {
                            prefix[depth] = .{ .kind = .field, .idx = @intCast(fi) };
                            try self.registerOwnerAllocRec(alloc_inst, root_ty, fty, prefix, depth + 1);
                            added = true;
                        }
                    }
                    if (added) return;
                }
                var key: OwnerKey = .{ .alloc = alloc_inst, .len = depth };
                for (0..depth) |i| key.steps[i] = prefix[i];
                try self.owners.put(gpa, key, .uninit);
            },
            .array => {
                const len = u.arrayLen(self.zcu);
                if (len > 0 and len <= 64) {
                    const elem_child = u.childType(self.zcu);
                    for (0..@intCast(len)) |ei| {
                        prefix[depth] = .{ .kind = .elem, .idx = @intCast(ei) };
                        try self.registerOwnerAllocRec(alloc_inst, root_ty, elem_child, prefix, depth + 1);
                    }
                    return;
                }
                var key: OwnerKey = .{ .alloc = alloc_inst, .len = depth };
                for (0..depth) |i| key.steps[i] = prefix[i];
                try self.owners.put(gpa, key, .uninit);
            },
            else => {
                var key: OwnerKey = .{ .alloc = alloc_inst, .len = depth };
                for (0..depth) |i| key.steps[i] = prefix[i];
                try self.owners.put(gpa, key, .uninit);
            },
        }
    }

    fn hasOwnerEntries(self: *const CoreChecker, alloc_inst: Air.Inst.Index) bool {
        if (self.owners.contains(.{ .alloc = alloc_inst })) return true;
        var it = self.owners.iterator();
        while (it.next()) |kv| {
            if (kv.key_ptr.alloc == alloc_inst) return true;
        }
        return false;
    }

    const ExtractedOwnerPath = struct {
        steps: [max_owner_depth]OwnerSubStep = @splat(.{ .kind = .field, .idx = 0 }),
        len: u8 = 0,
        has_dyn_elem: bool = false,
        truncated: bool = false,
        is_indirect: bool = false,

        fn slice(self: *const ExtractedOwnerPath) []const OwnerSubStep {
            return self.steps[0..self.len];
        }
    };

    fn extractOwnerPath(place: Place) ExtractedOwnerPath {
        var out: ExtractedOwnerPath = .{};
        for (place.steps[0..place.len]) |step| {
            switch (step) {
                .field => |fi| {
                    if (out.len < max_owner_depth) {
                        out.steps[out.len] = .{ .kind = .field, .idx = fi };
                        out.len += 1;
                    } else {
                        out.truncated = true;
                        break;
                    }
                },
                .elem_const => |ei| {
                    if (ei <= std.math.maxInt(u32) and out.len < max_owner_depth) {
                        out.steps[out.len] = .{ .kind = .elem, .idx = @intCast(ei) };
                        out.len += 1;
                    } else {
                        out.has_dyn_elem = true;
                        break;
                    }
                },
                .elem_dyn, .slice_range => {
                    out.has_dyn_elem = true;
                    break;
                },
                .opt_payload, .err_payload => {},
                .heap_deref, .arena_alloc, .arena_meta => {
                    out.is_indirect = true;
                    break;
                },
                .slice_len, .slice_ptr, .mal_col => {
                    out.truncated = true;
                    break;
                },
            }
        }
        return out;
    }

    /// Returns true if `pl` does not map cleanly onto a single directly tracked local
    /// `OwnerKey` slot (e.g. borrowed param, heap-interior deref, slice/dynamic element,
    /// truncated path, or sub-path strictly below a tracked container / large-array key).
    fn placeIsIndirectOwnerTarget(self: *const CoreChecker, pl: Place) bool {
        if (pl.root == .param or pl.truncated) return true;
        for (pl.steps[0..pl.len]) |step| {
            switch (step) {
                .heap_deref, .arena_alloc, .arena_meta, .slice_ptr, .slice_range, .elem_dyn => return true,
                else => {},
            }
        }
        if (pl.len > 0) {
            const alloc_inst = pl.root.alloc;
            const path = extractOwnerPath(pl);
            if (path.has_dyn_elem or path.truncated or path.is_indirect) return true;
            const prefix = path.slice();
            const ip = &self.zcu.intern_pool;
            const root_elem = ZestCommon.unwrapOptAndErr(self.air.typeOfIndex(alloc_inst, ip).childType(self.zcu), self.zcu);
            var it = self.owners.iterator();
            while (it.next()) |kv| {
                if (kv.key_ptr.alloc != alloc_inst) continue;
                if (kv.key_ptr.isStrictAncestorOf(prefix)) {
                    // Tagged unions are tracked at the union root key, so Zig's whole-variant
                    // payload access (`prefix.len == 1`, e.g. `u.arena`) is direct, whereas any
                    // deeper sub-path (`prefix.len > 1`, e.g. `u.list.items[0]` or `u.pair.a`)
                    // targets an interior element/field that is NOT tracked individually.
                    if (kv.key_ptr.len == 0 and prefix.len == 1 and root_elem.zigTypeTag(self.zcu) == .@"union") continue;
                    return true;
                }
            }
        }
        return false;
    }

    /// Returns true iff `ptr` targets heap-interior container/Box storage, a slice element,
    /// a large-array (> 64) element, or a borrowed parameter rather than a directly tracked
    /// local stack `OwnerKey` slot.
    ///
    /// Why: Only directly tracked local slots have per-slot `OwnerKey` entries in `self.owners`.
    /// Copying out, overwriting, or destroying an affine `Owner` through an indirect pointer
    /// (`Box.get`/`getMut`, `HashMap.getPtr`, `&list.items[i]`, `&owned_slice.items[i]`,
    /// spilled `const p = &list.items[i]`, `for (list.items) |*item|`, or `*Owner` parameter)
    /// would silently double-free or leak.
    fn isIndirectOwnerPtr(self: *const CoreChecker, ptr: Air.Inst.Ref) bool {
        const ip = &self.zcu.intern_pool;
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        if (self.resolvePlace(ptr)) |pl| {
            if (self.placeIsIndirectOwnerTarget(pl)) return true;
        } else {
            return true;
        }
        var cur_ref = ptr;
        for (0..24) |_| {
            const cur = cur_ref.toIndex() orelse return true;
            const idx = @backingInt(cur);
            switch (tags[idx]) {
                .alloc => return false,
                .arg => return true,
                .struct_field_ptr_index_0,
                .struct_field_ptr_index_1,
                .struct_field_ptr_index_2,
                .struct_field_ptr_index_3,
                .ptr_cast,
                .optional_payload_ptr,
                .optional_payload_ptr_set,
                .unwrap_errunion_payload_ptr,
                .errunion_payload_ptr_set,
                => {
                    cur_ref = datas[idx].ty_op.operand;
                },
                .struct_field_ptr => {
                    cur_ref = self.air.extraData(Air.StructField, datas[idx].ty_pl.payload).data.struct_operand;
                },
                .ptr_elem_ptr => {
                    const b = self.air.extraData(Air.Bin, datas[idx].ty_pl.payload).data;
                    const base_ty = self.air.typeOf(b.lhs, ip);
                    if (ZestCommon.isPoisonOrNone(base_ty) or base_ty.zigTypeTag(self.zcu) != .pointer) return true;
                    if (base_ty.childType(self.zcu).zigTypeTag(self.zcu) != .array) return true;
                    cur_ref = b.lhs;
                },
                .slice_elem_ptr => return true,
                .call, .call_always_tail, .call_never_tail, .call_never_inline, .dbg_inline_block => return true,
                .load => {
                    const loaded_ty = self.air.typeOfIndex(cur, ip);
                    if (ZestCommon.isPoisonOrNone(loaded_ty) or
                        loaded_ty.zigTypeTag(self.zcu) != .pointer or
                        loaded_ty.ptrSize(self.zcu) != .one)
                    {
                        return true;
                    }
                    const load_slot = self.resolveAllocRoot(datas[idx].ty_op.operand) orelse return true;
                    const sp = self.slot_places.get(load_slot) orelse return true;
                    return self.placeIsIndirectOwnerTarget(sp);
                },
                else => return true,
            }
        }
        return true;
    }

    fn unwrapOwnerLoadOperand(self: *const CoreChecker, ref: Air.Inst.Ref) ?Air.Inst.Ref {
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        var cur = ref;
        for (0..6) |_| {
            const inst = cur.toIndex() orelse return null;
            const idx = @backingInt(inst);
            switch (tags[idx]) {
                .load => return datas[idx].ty_op.operand,
                .wrap_optional, .wrap_errunion_payload, .optional_payload, .unwrap_errunion_payload => {
                    cur = datas[idx].ty_op.operand;
                },
                else => return null,
            }
        }
        return null;
    }

    /// Projects `place.steps[0..place.len]` starting from the root allocation or
    /// parameter pointee type, returning the type at the projected path.
    /// Returns `null` if any projection step cannot be resolved statically so callers
    /// fail closed rather than misclassifying a sibling field as its enclosing struct.
    fn placeProjectedType(self: *const CoreChecker, place: Place) ?Type {
        const ip = &self.zcu.intern_pool;
        var cur_ty: Type = switch (place.root) {
            .alloc => |a| self.air.typeOfIndex(a, ip).childType(self.zcu),
            .param => |pid| blk_pt: {
                var it = self.param_insts.iterator();
                while (it.next()) |kv| {
                    if (kv.value_ptr.* == pid) {
                        const pt_ty = self.air.typeOfIndex(kv.key_ptr.*, ip);
                        break :blk_pt if (!ZestCommon.isPoisonOrNone(pt_ty) and pt_ty.zigTypeTag(self.zcu) == .pointer)
                            pt_ty.childType(self.zcu)
                        else
                            pt_ty;
                    }
                }
                return null;
            },
        };
        for (place.steps[0..place.len]) |step| {
            cur_ty = ZestCommon.unwrapOptAndErr(cur_ty, self.zcu);
            if (ZestCommon.isPoisonOrNone(cur_ty)) return null;
            if (cur_ty.zigTypeTag(self.zcu) == .pointer and
                (step == .field or step == .elem_const or step == .elem_dyn or step == .slice_range))
            {
                cur_ty = cur_ty.childType(self.zcu);
                if (step == .elem_const or step == .elem_dyn or step == .slice_range) continue;
            }
            switch (step) {
                .opt_payload, .err_payload => {},
                .field => |fi| {
                    if (cur_ty.zigTypeTag(self.zcu) != .@"struct") return null;
                    if (cur_ty.isTuple(self.zcu)) {
                        const t = ip.indexToKey(cur_ty.toIntern()).tuple_type;
                        const types = t.types.get(ip);
                        if (fi >= types.len) return null;
                        cur_ty = .fromInterned(types[fi]);
                    } else {
                        const st = ip.loadStructType(cur_ty.toIntern());
                        if (!ZestCommon.structFieldsAreResolved(st, ip)) return null;
                        const ftypes = st.field_types.get(ip);
                        if (fi >= ftypes.len) return null;
                        cur_ty = .fromInterned(ftypes[fi]);
                    }
                },
                .elem_const, .elem_dyn, .slice_range => {
                    switch (cur_ty.zigTypeTag(self.zcu)) {
                        .array, .vector, .pointer => cur_ty = cur_ty.childType(self.zcu),
                        else => return null,
                    }
                },
                .heap_deref => {
                    if (ZestCommon.isStdZestBox(cur_ty, self.zcu)) {
                        cur_ty = extractBoxChildType(cur_ty, self.zcu) orelse return null;
                    } else if (ZestCommon.isStdZestRc(cur_ty, self.zcu)) {
                        cur_ty = extractRcChildType(cur_ty, self.zcu) orelse return null;
                    } else if (ZestCommon.isStdZestRefCellGuard(cur_ty, self.zcu)) {
                        cur_ty = extractRefCellGuardChildType(cur_ty, self.zcu) orelse return null;
                    } else if (ZestCommon.isStdZestOwnedSlice(cur_ty, self.zcu)) {
                        cur_ty = extractOwnedSliceElemType(cur_ty, self.zcu) orelse return null;
                    } else if (ZestCommon.isStdZestSlotMap(cur_ty, self.zcu)) {
                        cur_ty = extractSlotMapElemType(cur_ty, self.zcu) orelse return null;
                    } else if (ZestCommon.isArrayListStruct(cur_ty, self.zcu)) {
                        cur_ty = extractArrayListElemType(cur_ty, self.zcu) orelse return null;
                    } else if (ZestCommon.isHashMapStruct(cur_ty, self.zcu)) {
                        cur_ty = extractHashMapKV(cur_ty, self.zcu, null).val orelse return null;
                    } else {
                        return null;
                    }
                },
                .mal_col, .slice_len, .slice_ptr, .arena_alloc, .arena_meta => return null,
            }
        }
        return cur_ty;
    }

    fn isSyncTargetPlace(self: *const CoreChecker, place: Place) bool {
        const cur_ty = self.placeProjectedType(place) orelse return false;
        return isSendSafeMutSyncType(cur_ty, self.zcu);
    }

    fn appendPendingFutureBorrow(
        self: *CoreChecker,
        dst_inst: Air.Inst.Index,
        pb: PendingScopeBorrow,
    ) !void {
        const gop = try self.pending_future_borrows.getOrPut(self.zcu.gpa, dst_inst);
        if (!gop.found_existing) gop.value_ptr.* = .empty;
        for (gop.value_ptr.items) |existing| {
            if (PendingScopeBorrow.eql(existing, pb)) return;
        }
        try gop.value_ptr.append(self.zcu.gpa, pb);
    }

    fn copyPendingFutureBorrows(self: *CoreChecker, src_ref: Air.Inst.Ref, dst_inst: Air.Inst.Index) !void {
        const src_inst = src_ref.toIndex() orelse return;
        if (src_inst == dst_inst) return;
        const list = self.pending_future_borrows.get(src_inst) orelse return;
        // Clone slice via index loop because appending to `pending_future_borrows` may rehash.
        const snapshot = try self.zcu.gpa.dupe(PendingScopeBorrow, list.items);
        defer self.zcu.gpa.free(snapshot);
        for (snapshot) |pb| {
            try self.appendPendingFutureBorrow(dst_inst, pb);
        }
    }

    fn hasPendingFutureBorrows(self: *const CoreChecker, ref: Air.Inst.Ref) bool {
        const inst = ref.toIndex() orelse return false;
        const list = self.pending_future_borrows.get(inst) orelse return false;
        return list.items.len > 0;
    }

    /// Attaches any pending spawned borrows from an SSA `Future` result `rhs` onto the
    /// destination `OwnerKey` of `dp` in `scope_borrows`.
    fn attachPendingFutureBorrows(self: *CoreChecker, rhs: Air.Inst.Ref, dp: Place) !void {
        const rhs_inst = rhs.toIndex() orelse return;
        const list = self.pending_future_borrows.get(rhs_inst) orelse return;
        if (list.items.len == 0) return;
        const scope_key = ownerKeyFromPlace(dp) orelse return;
        for (list.items) |pb| {
            const sb: ScopeBorrow = .{
                .scope_key = scope_key,
                .place = pb.place,
                .is_sync = pb.is_sync,
                .origin_loc = pb.origin_loc,
            };
            var dup = false;
            for (self.scope_borrows.items) |existing| {
                if (ScopeBorrow.eql(existing, sb)) {
                    dup = true;
                    break;
                }
            }
            if (!dup) try self.scope_borrows.append(self.zcu.gpa, sb);
        }
    }

    fn ownerKeyFromPlace(place: Place) ?OwnerKey {
        const alloc_inst = switch (place.root) {
            .alloc => |a| a,
            .param => return null,
        };
        const path = extractOwnerPath(place);
        var key: OwnerKey = .{ .alloc = alloc_inst, .len = path.len };
        for (0..path.len) |i| key.steps[i] = path.steps[i];
        return key;
    }

    fn addScopeBorrow(self: *CoreChecker, scope_key: OwnerKey, place: Place, is_sync: bool) !void {
        const sb: ScopeBorrow = .{
            .scope_key = scope_key,
            .place = place,
            .is_sync = is_sync,
            .origin_loc = self.curDbgLoc(),
        };
        for (self.scope_borrows.items) |existing| {
            if (ScopeBorrow.eql(existing, sb)) return;
        }
        try self.scope_borrows.append(self.zcu.gpa, sb);
    }

    fn clearScopeBorrows(self: *CoreChecker, recv_p: Place) void {
        const alloc_inst = switch (recv_p.root) {
            .alloc => |a| a,
            .param => return,
        };
        const path = extractOwnerPath(recv_p);
        if (path.has_dyn_elem or path.truncated) return;
        const prefix = path.slice();
        var i: usize = self.scope_borrows.items.len;
        while (i > 0) {
            i -= 1;
            const sb = self.scope_borrows.items[i];
            if (sb.scope_key.alloc == alloc_inst and sb.scope_key.matchesPrefix(prefix)) {
                _ = self.scope_borrows.swapRemove(i);
            }
        }
    }

    fn checkAccessAgainstScopeBorrows(self: *const CoreChecker, access: Place, allow_sync: bool) Zcu.SemaError!void {
        if (!access.is_mut) return;
        for (self.scope_borrows.items) |sb| {
            if (allow_sync and sb.is_sync) continue;
            if (Place.overlaps(access, sb.place)) {
                return self.failWithNote(
                    sb.origin_loc,
                    "borrow spawned onto active concurrent task/scope here",
                    "zest.core.alias_conflict: mutating place borrowed by active concurrent task/scope before await/cancel/waitAll",
                    .{},
                );
            }
        }
    }

    fn recordLoopMutPlace(self: *CoreChecker, place: Place, allow_sync: bool) !void {
        if (!place.is_mut or self.loop_snapshots.items.len == 0) return;
        const gpa = self.zcu.gpa;
        for (self.loop_snapshots.items) |*e| {
            try e.loop_mut_places.append(gpa, .{ .place = place, .allow_sync = allow_sync });
        }
    }

    fn checkAccessAgainstAllBorrows(self: *CoreChecker, access: Place, pos: u32, allow_sync_scope: bool) Zcu.SemaError!void {
        try self.checkAccessAgainstBorrows(access, pos);
        try self.checkAccessAgainstScopeBorrows(access, allow_sync_scope);
        try self.recordLoopMutPlace(access, allow_sync_scope);
    }

    fn checkScopeBorrowOnMoveOrReturn(self: *const CoreChecker, place: Place, ty: Type) Zcu.SemaError!void {
        if (!typeContainsScope(ty, self.zcu)) return;
        const alloc_inst = switch (place.root) {
            .alloc => |a| a,
            .param => return,
        };
        const path = extractOwnerPath(place);
        const prefix = path.slice();
        var place_key: OwnerKey = .{ .alloc = alloc_inst, .len = path.len };
        for (0..path.len) |i| place_key.steps[i] = path.steps[i];
        for (self.scope_borrows.items) |sb| {
            if (sb.scope_key.alloc != alloc_inst) continue;
            if (path.has_dyn_elem or path.truncated or
                sb.scope_key.matchesPrefix(prefix) or
                place_key.matchesPrefix(sb.scope_key.steps[0..sb.scope_key.len]))
            {
                return self.fail("zest.core.dangling_return: cannot move or return '{f}' while it holds active spawned borrows (await/cancel/waitAll first)", .{ty.fmt(self.zcu)});
            }
        }
    }

    fn cloneScopeBorrows(self: *const CoreChecker) !std.ArrayListUnmanaged(ScopeBorrow) {
        return try self.scope_borrows.clone(self.zcu.gpa);
    }

    fn restoreScopeBorrows(self: *CoreChecker, src: *const std.ArrayListUnmanaged(ScopeBorrow)) !void {
        const next = try src.clone(self.zcu.gpa);
        self.scope_borrows.deinit(self.zcu.gpa);
        self.scope_borrows = next;
    }

    fn joinScopeBorrowsInto(gpa: std.mem.Allocator, dst: *std.ArrayListUnmanaged(ScopeBorrow), other: *const std.ArrayListUnmanaged(ScopeBorrow)) !void {
        for (other.items) |sb| {
            var dup = false;
            for (dst.items) |existing| {
                if (ScopeBorrow.eql(existing, sb)) {
                    dup = true;
                    break;
                }
            }
            if (!dup) try dst.append(gpa, sb);
        }
    }

    fn recordLoopStoredOwner(self: *CoreChecker, key: OwnerKey) !void {
        if (self.loop_snapshots.items.len == 0) return;
        const gpa = self.zcu.gpa;
        for (self.loop_snapshots.items) |*e| {
            var dup = false;
            for (e.stored_owners.items) |existing| {
                if (OwnerKey.eql(existing, key)) {
                    dup = true;
                    break;
                }
            }
            if (!dup) try e.stored_owners.append(gpa, key);
        }
    }

    /// Returns true if `state` represents an already-consumed or conditionally-consumed
    /// affine owner that cannot be used or moved again.
    ///
    /// Why: Joined states after branches (`.uninit_or_moved` from `cancel`+`await`,
    /// `.live_or_awaited` from partial `await`, and `.maybe_live` for scoped/async handles
    /// from partial `cancel`/`deinit`) must not allow further spawns, loads, or moves,
    /// which would otherwise permit use-after-free, task leaks, or double-await.
    fn isConsumedOrInvalidOwnerState(state: OwnerState, ty: Type, zcu: *Zcu) bool {
        return switch (state) {
            .moved, .awaited, .uninit_or_moved, .live_or_awaited => true,
            .maybe_live => typeContainsScope(ty, zcu),
            .uninit, .live => false,
        };
    }

    /// Transitively expands every local `.alloc` place in `places` through `slot_places`,
    /// `alt_places`, `active_borrows`, `unknown_origin_insts`, and `allocator_origins`
    /// up to a bounded worklist cap.
    ///
    /// Why: When a spawned task or scope helper receives `&v` where `v` is a local
    /// `.ref`/`.view` (e.g. `[]const u8`, `struct { a: *const u32 }`, `Box{ .ch = Channel }`,
    /// or a conditionally initialized `Channel`), `collectRefOriginPlaces` only surfaces
    /// `Place(v)`. Once `v`'s own `active_borrow` expires after the spawn call, mutating
    /// the underlying buffer/variable would race with the live task unless all transitive
    /// backing places are anchored in `scope_borrows` / `pending_future_borrows`.
    ///
    /// How: Flat in-place worklist over `places` (zero extra allocations), failing closed
    /// (`has_unknown.* = true`) on any unknown-origin slot or cap overflow.
    fn expandTransitiveSpawnBorrows(
        self: *const CoreChecker,
        places: *std.ArrayListUnmanaged(Place),
        aos: *std.ArrayListUnmanaged(Place),
        has_unknown: *bool,
    ) !void {
        const max_places = 64;
        var wi: usize = 0;
        while (wi < places.items.len) : (wi += 1) {
            if (places.items.len >= max_places) {
                has_unknown.* = true;
                return;
            }
            const sp = places.items[wi];
            const slot = switch (sp.root) {
                .alloc => |a| a,
                .param => continue,
            };
            if (self.unknown_origin_insts.contains(slot)) {
                has_unknown.* = true;
                return;
            }
            if (self.slot_places.get(slot)) |bp| {
                try self.appendUniquePlace(places, bp);
            }
            if (self.alt_places.get(slot)) |alts| {
                for (alts.items) |ap| {
                    try self.appendUniquePlace(places, ap);
                }
            }
            for (self.active_borrows.items) |b| {
                if (b.is_reservation) continue;
                if (b.holder == slot or (b.exp_inst != null and b.exp_inst.? == slot)) {
                    try self.appendUniquePlace(places, b.place);
                }
            }
            if (self.allocator_origins.get(slot)) |ao| {
                try self.appendUniquePlace(aos, ao);
            }
            if (self.allocator_alt_origins.get(slot)) |ao_list| {
                for (ao_list.items) |ao| {
                    try self.appendUniquePlace(aos, ao);
                }
            }
        }
    }

    /// Checks that any `std.zest.Uring` reachable through `cand` (or transitively
    /// through `slot_places` / `alt_places` for pointer-holding views) is strictly
    /// `.live` before escaping into a call, rejecting both uninitialized and
    /// already-deinitialized/moved runtimes.
    fn checkPlaceUringInitialized(self: *const CoreChecker, cand: Place, callee_name: []const u8, depth: usize) Zcu.SemaError!void {
        if (depth >= 8) {
            return self.fail("zest.core.use_after_move: cannot statically verify initialization state of deeply nested std.zest.Uring in call to '{s}'", .{callee_name});
        }
        if (cand.root != .alloc) return;
        const alloc_inst = cand.root.alloc;
        if (self.hasOwnerEntries(alloc_inst)) {
            const path = extractOwnerPath(cand);
            const prefix = path.slice();
            var oit = self.owners.iterator();
            while (oit.next()) |kv| {
                if (kv.key_ptr.alloc != alloc_inst) continue;
                if (!(kv.key_ptr.matchesPrefix(prefix) or kv.key_ptr.isStrictAncestorOf(prefix))) continue;
                if (!self.ownerKeyContainsUring(kv.key_ptr.*)) continue;
                if (kv.value_ptr.* != .live) {
                    if (kv.value_ptr.* == .moved or kv.value_ptr.* == .awaited or kv.value_ptr.* == .live_or_awaited) {
                        return self.failWithNote(
                            self.owner_locs.get(kv.key_ptr.*),
                            "owner previously moved/freed here",
                            "zest.core.use_after_move: passing deinitialized or moved std.zest.Uring in call to '{s}'",
                            .{callee_name},
                        );
                    }
                    return self.fail("zest.core.use_after_move: passing uninitialized std.zest.Uring in call to '{s}' (call try rt.init(...) first)", .{callee_name});
                }
            }
        }
        if (self.unknown_origin_insts.contains(alloc_inst)) {
            return self.fail("zest.core.use_after_move: cannot statically verify initialization state of std.zest.Uring in call to '{s}'", .{callee_name});
        }
        if (self.slot_places.get(alloc_inst)) |sp| {
            try self.checkPlaceUringInitialized(sp, callee_name, depth + 1);
        }
        if (self.alt_places.get(alloc_inst)) |alts| {
            for (alts.items) |ap| {
                try self.checkPlaceUringInitialized(ap, callee_name, depth + 1);
            }
        }
    }

    /// Resolves the type projected by `key` inside its local `alloc` and returns true iff
    /// that slot is or contains a pinned `std.zest.Uring` runtime.
    fn ownerKeyContainsUring(self: *const CoreChecker, key: OwnerKey) bool {
        const ip = &self.zcu.intern_pool;
        var cur = ZestCommon.unwrapOptAndErr(self.air.typeOfIndex(key.alloc, ip).childType(self.zcu), self.zcu);
        for (key.steps[0..key.len]) |step| {
            cur = ZestCommon.unwrapOptAndErr(cur, self.zcu);
            if (ZestCommon.isPoisonOrNone(cur)) return false;
            switch (step.kind) {
                .field => {
                    if (cur.zigTypeTag(self.zcu) != .@"struct") return false;
                    if (step.idx >= cur.structFieldCount(self.zcu)) return false;
                    cur = cur.fieldType(step.idx, self.zcu);
                },
                .elem => {
                    if (cur.zigTypeTag(self.zcu) != .array) return false;
                    cur = cur.childType(self.zcu);
                },
            }
        }
        return typeContainsUring(cur, self.zcu);
    }

    fn markOwnerMovedByPlace(self: *CoreChecker, place: Place, ty: Type, comptime msg: []const u8) Zcu.SemaError!void {
        const alloc_inst = switch (place.root) {
            .alloc => |a| a,
            .param => {
                if (isHeapOwnerType(ty, self.zcu)) {
                    return self.fail("zest.core.use_after_move: cannot move affine owner '{f}' out of borrowed parameter pointer", .{ty.fmt(self.zcu)});
                }
                return;
            },
        };
        try self.checkScopeBorrowOnMoveOrReturn(place, ty);
        // Moving an affine owner (e.g. `var sim2 = sim;` while `io = sim.io()` is live)
        // invalidates its address/backing storage and therefore conflicts with any active borrow.
        var move_p = place;
        move_p.is_mut = true;
        try self.checkAccessAgainstAllBorrows(move_p, self.cur_pos, false);
        if (!self.hasOwnerEntries(alloc_inst)) return;
        const path = extractOwnerPath(place);
        if (path.is_indirect) {
            return self.fail("zest.core.use_after_move: cannot move affine owner '{f}' out of Box or container storage (use 'intoInner', 'replace', 'pop', 'swapRemove', or 'fetchRemove')", .{ty.fmt(self.zcu)});
        }
        if (path.has_dyn_elem) {
            return self.fail("zest.core.use_after_move: cannot statically verify dynamic-index move from owner array '{f}'", .{ty.fmt(self.zcu)});
        }
        const prefix = path.slice();
        var matched = false;
        var it = self.owners.iterator();
        while (it.next()) |kv| {
            if (kv.key_ptr.alloc != alloc_inst) continue;
            if (!kv.key_ptr.matchesPrefix(prefix)) continue;
            matched = true;
            if (isConsumedOrInvalidOwnerState(kv.value_ptr.*, ty, self.zcu)) {
                return self.failWithNote(self.owner_locs.get(kv.key_ptr.*), "owner previously moved/freed here", msg, .{ty.fmt(self.zcu)});
            }
            if ((kv.value_ptr.* == .live or kv.value_ptr.* == .maybe_live) and self.ownerKeyContainsUring(kv.key_ptr.*)) {
                return self.fail("zest.core.use_after_move: cannot move or return live std.zest.Uring by value (runtime pins worker/idle pointers to its stack address)", .{});
            }
        }
        if (matched) {
            var it2 = self.owners.iterator();
            while (it2.next()) |kv| {
                if (kv.key_ptr.alloc != alloc_inst) continue;
                if (!kv.key_ptr.matchesPrefix(prefix)) continue;
                kv.value_ptr.* = .moved;
                try self.owner_locs.put(self.zcu.gpa, kv.key_ptr.*, self.curDbgLoc());
            }
            return;
        }
        // Fail closed when moving an untracked sub-element inside a direct heap owner
        // (e.g. `list.items[0]` or a partial element of an unexpanded large [N]Owner array).
        var ait = self.owners.iterator();
        while (ait.next()) |kv| {
            if (kv.key_ptr.alloc != alloc_inst) continue;
            if (kv.key_ptr.isStrictAncestorOf(prefix)) {
                if (prefix[kv.key_ptr.len].kind == .elem) {
                    return self.fail("zest.core.use_after_move: cannot track partial move from large owner array '{f}' (> 64 elements)", .{ty.fmt(self.zcu)});
                }
                return self.fail("zest.core.use_after_move: cannot move affine owner '{f}' out of container storage (use 'intoInner', 'replace', 'pop', 'swapRemove', or 'fetchRemove')", .{ty.fmt(self.zcu)});
            }
        }
    }

    fn markOwnerDestroyedByPlace(self: *CoreChecker, place: Place, ty: Type, callee_name: []const u8) Zcu.SemaError!void {
        const alloc_inst = switch (place.root) {
            .alloc => |a| a,
            .param => {
                if (isHeapOwnerType(ty, self.zcu) or ZestCommon.isMultiArrayListSliceStruct(ty, self.zcu)) {
                    return self.fail("zest.core.double_free: cannot call destroying method '{s}' on borrowed parameter owner '{f}' (pass owner by value to consume)", .{ callee_name, ty.fmt(self.zcu) });
                }
                return;
            },
        };
        const path = extractOwnerPath(place);
        if (path.is_indirect) {
            return self.fail("zest.core.double_free: cannot call '{s}' on owner '{f}' borrowed from Box or container storage (remove via 'intoInner'/'pop'/'swapRemove'/'fetchRemove'/'std.zest.replace' first, or destroy the outer container)", .{ callee_name, ty.fmt(self.zcu) });
        }
        if (!self.hasOwnerEntries(alloc_inst)) {
            if (isHeapOwnerType(ty, self.zcu)) {
                return self.fail("zest.core.double_free: cannot call '{s}' on owner '{f}' borrowed through non-owning view/iterator (remove via 'intoInner'/'pop'/'swapRemove'/'fetchRemove'/'std.zest.replace' first, or destroy the outer container)", .{ callee_name, ty.fmt(self.zcu) });
            }
            return;
        }
        if (path.has_dyn_elem) {
            return self.fail("zest.core.double_free: cannot statically verify dynamic-index '{s}' on owner array '{f}'", .{ callee_name, ty.fmt(self.zcu) });
        }
        const prefix = path.slice();
        var matched = false;
        var it = self.owners.iterator();
        while (it.next()) |kv| {
            if (kv.key_ptr.alloc != alloc_inst) continue;
            if (!kv.key_ptr.matchesPrefix(prefix)) continue;
            matched = true;
            if (kv.value_ptr.* == .moved or kv.value_ptr.* == .maybe_live or
                kv.value_ptr.* == .awaited or kv.value_ptr.* == .live_or_awaited or
                kv.value_ptr.* == .uninit_or_moved)
            {
                return self.failWithNote(
                    self.owner_locs.get(kv.key_ptr.*),
                    "owner previously moved/freed here",
                    "zest.core.double_free: '{s}' called on already moved/freed owner '{f}' (pass '*const T' to borrow without moving ownership)",
                    .{ callee_name, ty.fmt(self.zcu) },
                );
            }
            if (kv.value_ptr.* == .uninit and (ZestCommon.isStdZestUring(ty, self.zcu) or self.ownerKeyContainsUring(kv.key_ptr.*))) {
                return self.fail("zest.core.double_free: '{s}' called on uninitialized std.zest.Uring (call try rt.init(...) first)", .{callee_name});
            }
        }
        if (matched) {
            var it2 = self.owners.iterator();
            while (it2.next()) |kv| {
                if (kv.key_ptr.alloc != alloc_inst) continue;
                if (!kv.key_ptr.matchesPrefix(prefix)) continue;
                kv.value_ptr.* = .moved;
                try self.owner_locs.put(self.zcu.gpa, kv.key_ptr.*, self.curDbgLoc());
            }
            return;
        }
        // Fail closed when destroying an element inside an outer heap container (e.g. `list.items[0].deinit`)
        // or an unexpanded large [N]Owner array, while allowing destroying the active payload
        // of a tagged union tracked at its root key (e.g. `u.arena.deinit()`).
        const ip = &self.zcu.intern_pool;
        const root_elem = ZestCommon.unwrapOptAndErr(self.air.typeOfIndex(alloc_inst, ip).childType(self.zcu), self.zcu);
        var ait = self.owners.iterator();
        while (ait.next()) |kv| {
            if (kv.key_ptr.alloc != alloc_inst) continue;
            if (kv.key_ptr.isStrictAncestorOf(prefix)) {
                if (kv.key_ptr.len == 0 and prefix.len == 1 and root_elem.zigTypeTag(self.zcu) == .@"union") {
                    if (kv.value_ptr.* == .moved or kv.value_ptr.* == .maybe_live or
                        kv.value_ptr.* == .awaited or kv.value_ptr.* == .live_or_awaited or
                        kv.value_ptr.* == .uninit_or_moved)
                    {
                        return self.failWithNote(
                            self.owner_locs.get(kv.key_ptr.*),
                            "owner previously moved/freed here",
                            "zest.core.double_free: '{s}' called on already moved/freed owner '{f}' (pass '*const T' to borrow without moving ownership)",
                            .{ callee_name, ty.fmt(self.zcu) },
                        );
                    }
                    if (kv.value_ptr.* == .uninit and ZestCommon.isStdZestUring(ty, self.zcu)) {
                        return self.fail("zest.core.double_free: '{s}' called on uninitialized std.zest.Uring (call try rt.init(...) first)", .{callee_name});
                    }
                    kv.value_ptr.* = .moved;
                    try self.owner_locs.put(self.zcu.gpa, kv.key_ptr.*, self.curDbgLoc());
                    return;
                }
                if (prefix[kv.key_ptr.len].kind == .elem) {
                    return self.fail("zest.core.leak: cannot track partial '{s}' on large owner array '{f}' (> 64 elements)", .{ callee_name, ty.fmt(self.zcu) });
                }
                return self.fail("zest.core.double_free: cannot call '{s}' on owner '{f}' borrowed from container storage (remove via 'pop'/'swapRemove'/'fetchRemove'/'std.zest.replace' first, or destroy the outer container)", .{ callee_name, ty.fmt(self.zcu) });
            }
        }
    }

    /// Transitions an affine async handle (`Future`, `TaskGroup`, `Io.Group`) to `.awaited`
    /// on `.await(io)`. Rejects double-await and await-after-cancel/move while allowing a
    /// subsequent idempotent `defer x.cancel(io)` cleanup to transition `.awaited -> .moved`.
    fn markOwnerAwaitedByPlace(self: *CoreChecker, place: Place, ty: Type) Zcu.SemaError!void {
        const alloc_inst = switch (place.root) {
            .alloc => |a| a,
            .param => {
                if (isHeapOwnerType(ty, self.zcu)) {
                    return self.fail("zest.core.double_free: cannot call 'await' on borrowed parameter owner '{f}' (pass owner by value to consume)", .{ty.fmt(self.zcu)});
                }
                return;
            },
        };
        if (!self.hasOwnerEntries(alloc_inst)) return;
        const path = extractOwnerPath(place);
        if (path.has_dyn_elem) {
            return self.fail("zest.core.double_free: cannot statically verify dynamic-index 'await' on owner array '{f}'", .{ty.fmt(self.zcu)});
        }
        const prefix = path.slice();
        var matched = false;
        var it = self.owners.iterator();
        while (it.next()) |kv| {
            if (kv.key_ptr.alloc != alloc_inst) continue;
            if (!kv.key_ptr.matchesPrefix(prefix)) continue;
            matched = true;
            if (kv.value_ptr.* == .moved or kv.value_ptr.* == .awaited or
                kv.value_ptr.* == .maybe_live or kv.value_ptr.* == .live_or_awaited or
                kv.value_ptr.* == .uninit_or_moved)
            {
                return self.failWithNote(
                    self.owner_locs.get(kv.key_ptr.*),
                    "async handle previously awaited/canceled here",
                    "zest.core.double_free: 'await' called on already awaited/canceled/moved '{f}'",
                    .{ty.fmt(self.zcu)},
                );
            }
        }
        if (matched) {
            var it2 = self.owners.iterator();
            while (it2.next()) |kv| {
                if (kv.key_ptr.alloc != alloc_inst) continue;
                if (!kv.key_ptr.matchesPrefix(prefix)) continue;
                kv.value_ptr.* = .awaited;
                try self.owner_locs.put(self.zcu.gpa, kv.key_ptr.*, self.curDbgLoc());
            }
            return;
        }
        var ait = self.owners.iterator();
        while (ait.next()) |kv| {
            if (kv.key_ptr.alloc != alloc_inst) continue;
            if (kv.key_ptr.isStrictAncestorOf(prefix) and prefix[kv.key_ptr.len].kind == .elem) {
                return self.fail("zest.core.leak: cannot track partial 'await' on large owner array '{f}' (> 64 elements)", .{ty.fmt(self.zcu)});
            }
        }
    }

    /// Transitions an affine async handle (`Future`, `TaskGroup`, `Io.Group`) to `.moved`
    /// on `.cancel(io)`. Permits `.live`, `.awaited`, and `.live_or_awaited` (so canonical
    /// `defer x.cancel(io); ... try x.await(io);` compiles cleanly), while rejecting
    /// double-cancel and cancel-after-move.
    fn markOwnerCanceledByPlace(self: *CoreChecker, place: Place, ty: Type) Zcu.SemaError!void {
        const alloc_inst = switch (place.root) {
            .alloc => |a| a,
            .param => {
                if (isHeapOwnerType(ty, self.zcu)) {
                    return self.fail("zest.core.double_free: cannot call 'cancel' on borrowed parameter owner '{f}' (pass owner by value to consume)", .{ty.fmt(self.zcu)});
                }
                return;
            },
        };
        if (!self.hasOwnerEntries(alloc_inst)) return;
        const path = extractOwnerPath(place);
        if (path.has_dyn_elem) {
            return self.fail("zest.core.double_free: cannot statically verify dynamic-index 'cancel' on owner array '{f}'", .{ty.fmt(self.zcu)});
        }
        const prefix = path.slice();
        var matched = false;
        var it = self.owners.iterator();
        while (it.next()) |kv| {
            if (kv.key_ptr.alloc != alloc_inst) continue;
            if (!kv.key_ptr.matchesPrefix(prefix)) continue;
            matched = true;
            if (kv.value_ptr.* == .moved or kv.value_ptr.* == .maybe_live or kv.value_ptr.* == .uninit_or_moved) {
                return self.failWithNote(
                    self.owner_locs.get(kv.key_ptr.*),
                    "async handle previously canceled/moved here",
                    "zest.core.double_free: 'cancel' called on already canceled/moved '{f}'",
                    .{ty.fmt(self.zcu)},
                );
            }
        }
        if (matched) {
            var it2 = self.owners.iterator();
            while (it2.next()) |kv| {
                if (kv.key_ptr.alloc != alloc_inst) continue;
                if (!kv.key_ptr.matchesPrefix(prefix)) continue;
                kv.value_ptr.* = .moved;
                try self.owner_locs.put(self.zcu.gpa, kv.key_ptr.*, self.curDbgLoc());
            }
            return;
        }
        var ait = self.owners.iterator();
        while (ait.next()) |kv| {
            if (kv.key_ptr.alloc != alloc_inst) continue;
            if (kv.key_ptr.isStrictAncestorOf(prefix) and prefix[kv.key_ptr.len].kind == .elem) {
                return self.fail("zest.core.leak: cannot track partial 'cancel' on large owner array '{f}' (> 64 elements)", .{ty.fmt(self.zcu)});
            }
        }
    }

    fn checkOwnerNotMovedByPlace(self: *const CoreChecker, place: Place, ty: Type, callee_name: []const u8) Zcu.SemaError!void {
        const alloc_inst = switch (place.root) {
            .alloc => |a| a,
            .param => return,
        };
        if (self.const_owner_spills.get(alloc_inst)) |src_ssa| {
            if (self.consumed_ssa_owners.get(src_ssa)) |prev_loc| {
                return self.failWithNote(
                    prev_loc,
                    "owner previously moved/consumed here",
                    "zest.core.use_after_move: using moved owner '{f}' in call to '{s}' (pass '*const T' to borrow without moving ownership)",
                    .{ ty.fmt(self.zcu), callee_name },
                );
            }
        }
        if (!self.hasOwnerEntries(alloc_inst)) return;
        const path = extractOwnerPath(place);
        const prefix = path.slice();
        var matched = false;
        var it = self.owners.iterator();
        while (it.next()) |kv| {
            if (kv.key_ptr.alloc != alloc_inst) continue;
            if (!kv.key_ptr.matchesPrefix(prefix)) continue;
            matched = true;
            if (isConsumedOrInvalidOwnerState(kv.value_ptr.*, ty, self.zcu)) {
                return self.failWithNote(
                    self.owner_locs.get(kv.key_ptr.*),
                    "owner previously moved/freed here",
                    "zest.core.use_after_move: using moved owner '{f}' in call to '{s}' (pass '*const T' to borrow without moving ownership)",
                    .{ ty.fmt(self.zcu), callee_name },
                );
            }
        }
        if (matched) return;
        var ait = self.owners.iterator();
        while (ait.next()) |kv| {
            if (kv.key_ptr.alloc != alloc_inst) continue;
            if (kv.key_ptr.isStrictAncestorOf(prefix) and isConsumedOrInvalidOwnerState(kv.value_ptr.*, ty, self.zcu)) {
                return self.failWithNote(
                    self.owner_locs.get(kv.key_ptr.*),
                    "owner previously moved/freed here",
                    "zest.core.use_after_move: using moved owner '{f}' in call to '{s}' (pass '*const T' to borrow without moving ownership)",
                    .{ ty.fmt(self.zcu), callee_name },
                );
            }
        }
    }

    /// Resolves the initial `OwnerState` for sub-key `sub_steps` inside an aggregate `rhs`
    /// being stored into a local struct/array owner slot.
    ///
    /// Why: Initializing `var n: Node = .{ .val = x, .next = null };` or
    /// `var p: Pair = .{ .a = live_box, .b = null };` stores a whole struct where some
    /// sub-owner fields are `null` or `.empty` and do not need `deinit`. Inspecting each
    /// sub-key's corresponding field in `.aggregate_init` or interned `.aggregate` avoids
    /// false-positive leaks on null/empty fields while still marking live fields `.live`.
    fn ownerStateForAggregateSubpath(
        self: *const CoreChecker,
        rhs: Air.Inst.Ref,
        sub_steps: []const OwnerSubStep,
    ) OwnerState {
        const ip = &self.zcu.intern_pool;
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        var cur = rhs;
        for (sub_steps) |step| {
            if (cur.toInterned()) |ip_idx| {
                var unwrapped_ip = ip_idx;
                while (true) {
                    switch (ip.indexToKey(unwrapped_ip)) {
                        .opt => |o| {
                            if (o.val == .none) return .moved;
                            unwrapped_ip = o.val;
                        },
                        .error_union => |eu| switch (eu.val) {
                            .payload => |p| unwrapped_ip = p,
                            else => return .moved,
                        },
                        else => break,
                    }
                }
                switch (ip.indexToKey(unwrapped_ip)) {
                    .undef => return .uninit,
                    .simple_value => |sv| if (sv == .null) return .moved else return .live,
                    .aggregate => |agg| {
                        const child_ip: InternPool.Index = switch (agg.storage) {
                            .elems => |es| if (step.idx < es.len) es[step.idx] else return .live,
                            .repeated_elem => |el| el,
                            .bytes => return .uninit,
                        };
                        cur = Air.internedToRef(child_ip);
                        continue;
                    },
                    else => return .live,
                }
            }
            var cur_inst = cur.toIndex() orelse return .live;
            while (true) {
                const cidx = @backingInt(cur_inst);
                switch (tags[cidx]) {
                    .wrap_optional, .wrap_errunion_payload => {
                        cur = datas[cidx].ty_op.operand;
                        cur_inst = cur.toIndex() orelse break;
                    },
                    else => break,
                }
            }
            if (cur.toInterned() != null) {
                return if (self.isUndefRef(cur) or self.isEmptyContainerRef(cur))
                    .uninit
                else if (self.isNullRef(cur))
                    .moved
                else if (self.isNonOwningOwnerValue(cur))
                    .uninit
                else
                    .live;
            }
            const cidx = @backingInt(cur_inst);
            if (tags[cidx] == .aggregate_init) {
                const ty = self.air.typeOfIndex(cur_inst, ip);
                const len: usize = @intCast(ty.arrayLen(self.zcu));
                const elems: []const Air.Inst.Ref = @ptrCast(self.air.extra.items[datas[cidx].ty_pl.payload..][0..len]);
                if (step.idx < elems.len) {
                    cur = elems[step.idx];
                    continue;
                }
            }
            return .live;
        }
        return if (self.isUndefRef(cur) or self.isEmptyContainerRef(cur))
            .uninit
        else if (self.isNullRef(cur))
            .moved
        else if (self.isNonOwningOwnerValue(cur))
            .uninit
        else
            .live;
    }

    fn markOwnerStoredByPlace(self: *CoreChecker, place: Place, rhs: Air.Inst.Ref, alloc_elem: Type) Zcu.SemaError!void {
        const alloc_inst = switch (place.root) {
            .alloc => |a| a,
            .param => return,
        };
        if (!self.hasOwnerEntries(alloc_inst)) return;
        const new_state: OwnerState = if (self.isUndefRef(rhs) or self.isEmptyContainerRef(rhs))
            .uninit
        else if (self.isNullRef(rhs))
            .moved
        else if (self.isNonOwningOwnerValue(rhs))
            .uninit
        else
            .live;

        const path = extractOwnerPath(place);
        const prefix = path.slice();

        if (path.has_dyn_elem) {
            var it = self.owners.iterator();
            while (it.next()) |kv| {
                if (kv.key_ptr.alloc != alloc_inst) continue;
                if (!kv.key_ptr.matchesPrefix(prefix)) continue;
                if (kv.value_ptr.*.needsDeinit()) {
                    return self.failWithNote(
                        self.owner_locs.get(kv.key_ptr.*),
                        "owner initialized here",
                        "zest.core.leak: overwriting live owner '{f}' without deinit",
                        .{alloc_elem.fmt(self.zcu)},
                    );
                }
            }
            var it2 = self.owners.iterator();
            while (it2.next()) |kv| {
                if (kv.key_ptr.alloc != alloc_inst) continue;
                if (!kv.key_ptr.matchesPrefix(prefix)) continue;
                kv.value_ptr.* = OwnerState.join(kv.value_ptr.*, new_state);
                if (new_state == .live or new_state == .moved) {
                    try self.owner_locs.put(self.zcu.gpa, kv.key_ptr.*, self.curDbgLoc());
                }
                if (kv.value_ptr.*.needsDeinit()) {
                    try self.recordLoopStoredOwner(kv.key_ptr.*);
                }
            }
            return;
        }

        if (!path.truncated and !path.is_indirect) {
            var matched = false;
            var it = self.owners.iterator();
            while (it.next()) |kv| {
                if (kv.key_ptr.alloc != alloc_inst) continue;
                if (!kv.key_ptr.matchesPrefix(prefix)) continue;
                matched = true;
                if (kv.value_ptr.*.needsDeinit()) {
                    return self.failWithNote(
                        self.owner_locs.get(kv.key_ptr.*),
                        "owner initialized here",
                        "zest.core.leak: overwriting live owner '{f}' without deinit",
                        .{alloc_elem.fmt(self.zcu)},
                    );
                }
            }
            if (matched) {
                var it2 = self.owners.iterator();
                while (it2.next()) |kv| {
                    if (kv.key_ptr.alloc != alloc_inst) continue;
                    if (!kv.key_ptr.matchesPrefix(prefix)) continue;
                    const sub_steps = kv.key_ptr.steps[prefix.len..kv.key_ptr.len];
                    const elem_state = if (sub_steps.len > 0)
                        self.ownerStateForAggregateSubpath(rhs, sub_steps)
                    else
                        new_state;
                    kv.value_ptr.* = elem_state;
                    if (elem_state == .live or elem_state == .moved) {
                        try self.owner_locs.put(self.zcu.gpa, kv.key_ptr.*, self.curDbgLoc());
                    }
                    if (elem_state.needsDeinit()) {
                        try self.recordLoopStoredOwner(kv.key_ptr.*);
                    }
                }
                return;
            }
        }

        var ait = self.owners.iterator();
        while (ait.next()) |kv| {
            if (kv.key_ptr.alloc != alloc_inst) continue;
            if (kv.key_ptr.isStrictAncestorOf(prefix)) {
                if (isConsumedOrInvalidOwnerState(kv.value_ptr.*, alloc_elem, self.zcu)) {
                    return self.failWithNote(
                        self.owner_locs.get(kv.key_ptr.*),
                        "owner previously moved/freed here",
                        "zest.core.use_after_move: mutating field of moved owner '{f}'",
                        .{alloc_elem.fmt(self.zcu)},
                    );
                }
                const root_u = ZestCommon.unwrapOptAndErr(alloc_elem, self.zcu);
                if (kv.key_ptr.len == 0 and prefix.len == 1 and root_u.zigTypeTag(self.zcu) == .@"union") {
                    if (kv.value_ptr.*.needsDeinit()) {
                        return self.failWithNote(
                            self.owner_locs.get(kv.key_ptr.*),
                            "owner initialized here",
                            "zest.core.leak: overwriting live owner '{f}' without deinit",
                            .{alloc_elem.fmt(self.zcu)},
                        );
                    }
                    kv.value_ptr.* = new_state;
                    if (new_state == .live or new_state == .moved) {
                        try self.owner_locs.put(self.zcu.gpa, kv.key_ptr.*, self.curDbgLoc());
                    }
                    if (new_state.needsDeinit()) {
                        try self.recordLoopStoredOwner(kv.key_ptr.*);
                    }
                    return;
                }
                const rhs_ty = self.air.typeOf(rhs, &self.zcu.intern_pool);
                if (isHeapOwnerType(rhs_ty, self.zcu)) {
                    return self.fail("zest.core.leak: cannot overwrite affine owner '{f}' inside container or large array (> 64 elements) directly (use 'std.zest.replace', 'OwnedSlice.swap', or a smaller fixed array)", .{rhs_ty.fmt(self.zcu)});
                }
            }
        }
    }

    /// Updates local `OwnerKey` sub-states when `std.zest.replace(&dest, new_val)` replaces a
    /// directly tracked local variable or struct/array field in place.
    ///
    /// Why: Unlike `.store`, `std.zest.replace` returns the old value as a tracked `ssa_owner`,
    /// so overwriting a live old owner is NOT a leak — but installing a live owner into a
    /// previously `.uninit` or `.moved` local slot (e.g. `var h: Holder = .{}; std.zest.replace(&h, .{ .list = live })`)
    /// MUST transition those sub-keys to `.live` so `h` cannot subsequently leak.
    fn markOwnerReplacedByPlace(self: *CoreChecker, place: Place, new_val: Air.Inst.Ref) Zcu.SemaError!void {
        const alloc_inst = switch (place.root) {
            .alloc => |a| a,
            .param => return,
        };
        if (!self.hasOwnerEntries(alloc_inst)) return;
        const path = extractOwnerPath(place);
        if (path.has_dyn_elem or path.truncated or path.is_indirect) return;
        const new_state: OwnerState = if (self.isUndefRef(new_val) or self.isEmptyContainerRef(new_val))
            .uninit
        else if (self.isNullRef(new_val))
            .moved
        else if (self.isNonOwningOwnerValue(new_val))
            .uninit
        else
            .live;
        const prefix = path.slice();
        var it = self.owners.iterator();
        while (it.next()) |kv| {
            if (kv.key_ptr.alloc != alloc_inst) continue;
            if (!kv.key_ptr.matchesPrefix(prefix)) continue;
            const sub_steps = kv.key_ptr.steps[prefix.len..kv.key_ptr.len];
            const elem_state = if (sub_steps.len > 0)
                self.ownerStateForAggregateSubpath(new_val, sub_steps)
            else
                new_state;
            kv.value_ptr.* = elem_state;
            if (elem_state == .live or elem_state == .moved) {
                try self.owner_locs.put(self.zcu.gpa, kv.key_ptr.*, self.curDbgLoc());
            }
            if (elem_state.needsDeinit()) {
                try self.recordLoopStoredOwner(kv.key_ptr.*);
            }
        }
    }

    fn checkNoLiveOwners(self: *const CoreChecker, reason: []const u8) Zcu.SemaError!void {
        const ip = &self.zcu.intern_pool;
        var it = self.owners.iterator();
        while (it.next()) |kv| {
            if (kv.value_ptr.*.needsDeinit()) {
                const ty = self.air.typeOfIndex(kv.key_ptr.alloc, ip).childType(self.zcu);
                return self.failWithNote(
                    self.owner_locs.get(kv.key_ptr.*),
                    "owner initialized here",
                    "zest.core.leak: affine owner '{f}' is still live at {s} (add 'defer x.deinit(...)' or pass '*const T' to borrow)",
                    .{ ty.fmt(self.zcu), reason },
                );
            }
        }
        var sit = self.ssa_owners.keyIterator();
        if (sit.next()) |k| {
            const ty = ZestCommon.unwrapOptAndErr(self.air.typeOfIndex(k.*, ip), self.zcu);
            return self.failWithNote(
                self.ssa_owner_locs.get(k.*),
                "owner initialized here",
                "zest.core.leak: unconsumed heap owner result '{f}' at {s} (assign to a variable and add 'defer x.deinit(...)')",
                .{ ty.fmt(self.zcu), reason },
            );
        }
    }

    /// Branch-scoped write and static-provenance state snapshotted across
    /// `cond_br`, `switch_br`, and `try` so mutations or static-ref assignments
    /// in one branch cannot leak into sibling branches.
    const WriteState = struct {
        alloc_writes: std.AutoHashMapUnmanaged(Air.Inst.Index, u32),
        field_writes: std.AutoHashMapUnmanaged(FieldWriteKey, u32),
        field_places: std.ArrayListUnmanaged(FieldPlaceEntry),
        slot_all_static: std.AutoHashMapUnmanaged(Air.Inst.Index, bool),

        fn deinit(self: *WriteState, gpa: std.mem.Allocator) void {
            self.alloc_writes.deinit(gpa);
            self.field_writes.deinit(gpa);
            self.field_places.deinit(gpa);
            self.slot_all_static.deinit(gpa);
        }
    };

    fn cloneWriteState(self: *const CoreChecker) !WriteState {
        const gpa = self.zcu.gpa;
        var aw = try self.alloc_writes.clone(gpa);
        errdefer aw.deinit(gpa);
        var fw = try self.field_writes.clone(gpa);
        errdefer fw.deinit(gpa);
        var fp = try self.field_places.clone(gpa);
        errdefer fp.deinit(gpa);
        const sas = try self.slot_all_static.clone(gpa);
        return .{ .alloc_writes = aw, .field_writes = fw, .field_places = fp, .slot_all_static = sas };
    }

    fn restoreWriteState(self: *CoreChecker, src: *const WriteState) !void {
        const gpa = self.zcu.gpa;
        var next_aw = try src.alloc_writes.clone(gpa);
        errdefer next_aw.deinit(gpa);
        var next_fw = try src.field_writes.clone(gpa);
        errdefer next_fw.deinit(gpa);
        var next_fp = try src.field_places.clone(gpa);
        errdefer next_fp.deinit(gpa);
        const next_sas = try src.slot_all_static.clone(gpa);
        self.alloc_writes.deinit(gpa);
        self.field_writes.deinit(gpa);
        self.field_places.deinit(gpa);
        self.slot_all_static.deinit(gpa);
        self.alloc_writes = next_aw;
        self.field_writes = next_fw;
        self.field_places = next_fp;
        self.slot_all_static = next_sas;
    }

    fn adoptWriteState(self: *CoreChecker, src: WriteState) void {
        const gpa = self.zcu.gpa;
        self.alloc_writes.deinit(gpa);
        self.field_writes.deinit(gpa);
        self.field_places.deinit(gpa);
        self.slot_all_static.deinit(gpa);
        self.alloc_writes = src.alloc_writes;
        self.field_writes = src.field_writes;
        self.field_places = src.field_places;
        self.slot_all_static = src.slot_all_static;
    }

    fn currentWriteStateView(self: *const CoreChecker) WriteState {
        return .{
            .alloc_writes = self.alloc_writes,
            .field_writes = self.field_writes,
            .field_places = self.field_places,
            .slot_all_static = self.slot_all_static,
        };
    }

    fn joinCurrentWriteState(self: *CoreChecker, other: *const WriteState) !void {
        var cur = self.currentWriteStateView();
        joinWriteStateInto(self.zcu.gpa, &cur, other) catch |err| {
            self.alloc_writes = cur.alloc_writes;
            self.field_writes = cur.field_writes;
            self.field_places = cur.field_places;
            self.slot_all_static = cur.slot_all_static;
            return err;
        };
        self.alloc_writes = cur.alloc_writes;
        self.field_writes = cur.field_writes;
        self.field_places = cur.field_places;
        self.slot_all_static = cur.slot_all_static;
    }

    fn joinWriteStateInto(gpa: std.mem.Allocator, dst: *WriteState, other: *const WriteState) !void {
        var ait = other.alloc_writes.iterator();
        while (ait.next()) |kv| {
            const gop = try dst.alloc_writes.getOrPut(gpa, kv.key_ptr.*);
            if (!gop.found_existing or kv.value_ptr.* > gop.value_ptr.*) {
                gop.value_ptr.* = kv.value_ptr.*;
            }
        }
        var fit = other.field_writes.iterator();
        while (fit.next()) |kv| {
            const gop = try dst.field_writes.getOrPut(gpa, kv.key_ptr.*);
            if (!gop.found_existing or kv.value_ptr.* > gop.value_ptr.*) {
                gop.value_ptr.* = kv.value_ptr.*;
            }
        }
        for (other.field_places.items) |ep| {
            var dup = false;
            for (dst.field_places.items) |prev| {
                if (FieldPlaceEntry.eql(prev, ep)) {
                    dup = true;
                    break;
                }
            }
            if (!dup) try dst.field_places.append(gpa, ep);
        }
        // Conservative intersection for `slot_all_static`: a slot remains guaranteed
        // static only if it is `true` in both incoming branches; missing or `false`
        // in either branch joins to `false`.
        var sit = dst.slot_all_static.iterator();
        while (sit.next()) |kv| {
            if (!(other.slot_all_static.get(kv.key_ptr.*) orelse false)) {
                kv.value_ptr.* = false;
            }
        }
        var oit = other.slot_all_static.iterator();
        while (oit.next()) |kv| {
            if (!dst.slot_all_static.contains(kv.key_ptr.*)) {
                try dst.slot_all_static.put(gpa, kv.key_ptr.*, false);
            }
        }
    }

    /// Branch-scoped snapshot of sret (`ret_ptr`) borrow and static provenance.
    ///
    /// Why: functions returning `Error!StructWithSlice` or `?StructWithSlice` via
    /// sret (`ret_ptr`) write error/null tags on early-exit branches and struct
    /// fields on payload branches (or merge both via `.br` into a shared `.block`
    /// before `ret_load`). Snapshotting across `cond_br`/`switch_br`/`try` prevents
    /// terminating branches from polluting sibling paths, while joining on `.br`
    /// merges every incoming path conservatively (union of borrowed places and
    /// allocator origins, OR of `unknown_origin`, AND of `has_static_store`).
    const RetPtrOriginState = struct {
        ref_places: std.ArrayListUnmanaged(Place) = .empty,
        alloc_origins: std.ArrayListUnmanaged(Place) = .empty,
        unknown_origin: bool = false,
        has_static_store: bool = false,

        fn deinit(self: *RetPtrOriginState, gpa: std.mem.Allocator) void {
            self.ref_places.deinit(gpa);
            self.alloc_origins.deinit(gpa);
        }
    };

    fn cloneRetPtrOriginState(self: *const CoreChecker) !RetPtrOriginState {
        const gpa = self.zcu.gpa;
        var refs = try self.ret_ptr_ref_places.clone(gpa);
        errdefer refs.deinit(gpa);
        const aos = try self.ret_ptr_alloc_origins.clone(gpa);
        return .{
            .ref_places = refs,
            .alloc_origins = aos,
            .unknown_origin = self.ret_ptr_unknown_origin,
            .has_static_store = self.ret_ptr_has_static_store,
        };
    }

    fn restoreRetPtrOriginState(self: *CoreChecker, src: *const RetPtrOriginState) !void {
        const gpa = self.zcu.gpa;
        var next_refs = try src.ref_places.clone(gpa);
        errdefer next_refs.deinit(gpa);
        const next_aos = try src.alloc_origins.clone(gpa);
        self.ret_ptr_ref_places.deinit(gpa);
        self.ret_ptr_alloc_origins.deinit(gpa);
        self.ret_ptr_ref_places = next_refs;
        self.ret_ptr_alloc_origins = next_aos;
        self.ret_ptr_unknown_origin = src.unknown_origin;
        self.ret_ptr_has_static_store = src.has_static_store;
    }

    fn adoptRetPtrOriginState(self: *CoreChecker, src: RetPtrOriginState) void {
        const gpa = self.zcu.gpa;
        self.ret_ptr_ref_places.deinit(gpa);
        self.ret_ptr_alloc_origins.deinit(gpa);
        self.ret_ptr_ref_places = src.ref_places;
        self.ret_ptr_alloc_origins = src.alloc_origins;
        self.ret_ptr_unknown_origin = src.unknown_origin;
        self.ret_ptr_has_static_store = src.has_static_store;
    }

    fn currentRetPtrOriginStateView(self: *const CoreChecker) RetPtrOriginState {
        return .{
            .ref_places = self.ret_ptr_ref_places,
            .alloc_origins = self.ret_ptr_alloc_origins,
            .unknown_origin = self.ret_ptr_unknown_origin,
            .has_static_store = self.ret_ptr_has_static_store,
        };
    }

    fn joinRetPtrOriginStateInto(
        gpa: std.mem.Allocator,
        dst: *RetPtrOriginState,
        other: *const RetPtrOriginState,
    ) !void {
        for (other.ref_places.items) |p| {
            var dup = false;
            for (dst.ref_places.items) |ex| {
                if (Place.eql(ex, p)) {
                    dup = true;
                    break;
                }
            }
            if (!dup) try dst.ref_places.append(gpa, p);
        }
        for (other.alloc_origins.items) |ao| {
            var dup = false;
            for (dst.alloc_origins.items) |ex| {
                if (Place.eql(ex, ao)) {
                    dup = true;
                    break;
                }
            }
            if (!dup) try dst.alloc_origins.append(gpa, ao);
        }
        dst.unknown_origin = dst.unknown_origin or other.unknown_origin;
        dst.has_static_store = dst.has_static_store and other.has_static_store;
    }

    fn joinCurrentRetPtrOriginState(self: *CoreChecker, other: *const RetPtrOriginState) !void {
        var cur = self.currentRetPtrOriginStateView();
        joinRetPtrOriginStateInto(self.zcu.gpa, &cur, other) catch |err| {
            self.ret_ptr_ref_places = cur.ref_places;
            self.ret_ptr_alloc_origins = cur.alloc_origins;
            self.ret_ptr_unknown_origin = cur.unknown_origin;
            self.ret_ptr_has_static_store = cur.has_static_store;
            return err;
        };
        self.ret_ptr_ref_places = cur.ref_places;
        self.ret_ptr_alloc_origins = cur.alloc_origins;
        self.ret_ptr_unknown_origin = cur.unknown_origin;
        self.ret_ptr_has_static_store = cur.has_static_store;
    }

    fn checkAndRecordFieldPlace(
        self: *CoreChecker,
        fw_key: FieldWriteKey,
        src_place: Place,
        rhs_ty: Type,
    ) Zcu.SemaError!void {
        const is_mut_ref = src_place.is_mut or (!src_place.readonly_view and ZestCommon.typeCanContainMutablePtrOrSlice(rhs_ty, self.zcu));
        const prefix = fw_key.steps[0..fw_key.len];
        for (self.field_places.items) |prev| {
            if (prev.key.alloc != fw_key.alloc) continue;
            if (prev.key.matchesPrefix(prefix) or prev.key.isStrictAncestorOf(prefix)) continue;
            if ((is_mut_ref or prev.is_mut_ref) and Place.overlaps(src_place, prev.place)) {
                return self.fail("zest.core.alias_conflict: composite field store initializes overlapping mutable references", .{});
            }
        }
        try self.field_places.append(self.zcu.gpa, .{
            .key = fw_key,
            .place = src_place,
            .is_mut_ref = is_mut_ref,
        });
    }

    fn cloneOwners(self: *const CoreChecker) !OwnerMap {
        return try self.owners.clone(self.zcu.gpa);
    }

    const SsaOwnerState = struct {
        live: std.AutoHashMapUnmanaged(Air.Inst.Index, void),
        consumed: std.AutoHashMapUnmanaged(Air.Inst.Index, ZestCommon.DbgLoc),

        fn deinit(self: *SsaOwnerState, gpa: std.mem.Allocator) void {
            self.live.deinit(gpa);
            self.consumed.deinit(gpa);
        }
    };

    fn cloneSsaOwners(self: *const CoreChecker) !SsaOwnerState {
        var live = try self.ssa_owners.clone(self.zcu.gpa);
        errdefer live.deinit(self.zcu.gpa);
        const consumed = try self.consumed_ssa_owners.clone(self.zcu.gpa);
        return .{ .live = live, .consumed = consumed };
    }

    fn restoreSsaOwners(self: *CoreChecker, src: *const SsaOwnerState) !void {
        var live = try src.live.clone(self.zcu.gpa);
        errdefer live.deinit(self.zcu.gpa);
        const consumed = try src.consumed.clone(self.zcu.gpa);
        self.ssa_owners.deinit(self.zcu.gpa);
        self.ssa_owners = live;
        self.consumed_ssa_owners.deinit(self.zcu.gpa);
        self.consumed_ssa_owners = consumed;
    }

    fn joinSsaOwnersInto(
        self: *const CoreChecker,
        dst: *SsaOwnerState,
        other: *const SsaOwnerState,
    ) !void {
        var oit = other.live.keyIterator();
        while (oit.next()) |k| {
            try dst.live.put(self.zcu.gpa, k.*, {});
        }
        var cit = other.consumed.iterator();
        while (cit.next()) |kv| {
            if (!dst.consumed.contains(kv.key_ptr.*)) {
                try dst.consumed.put(self.zcu.gpa, kv.key_ptr.*, kv.value_ptr.*);
            }
        }
    }

    fn joinCurrentSsaOwners(self: *CoreChecker, other: *const SsaOwnerState) !void {
        var oit = other.live.keyIterator();
        while (oit.next()) |k| {
            try self.ssa_owners.put(self.zcu.gpa, k.*, {});
        }
        var cit = other.consumed.iterator();
        while (cit.next()) |kv| {
            if (!self.consumed_ssa_owners.contains(kv.key_ptr.*)) {
                try self.consumed_ssa_owners.put(self.zcu.gpa, kv.key_ptr.*, kv.value_ptr.*);
            }
        }
    }

    fn joinOwnersInto(self: *const CoreChecker, dst: *OwnerMap, other: *const OwnerMap) !void {
        const gpa = self.zcu.gpa;
        var it = dst.iterator();
        while (it.next()) |kv| {
            if (other.get(kv.key_ptr.*)) |os| {
                kv.value_ptr.* = OwnerState.join(kv.value_ptr.*, os);
            }
        }
        var oit = other.iterator();
        while (oit.next()) |kv| {
            if (!dst.contains(kv.key_ptr.*)) {
                try dst.put(gpa, kv.key_ptr.*, kv.value_ptr.*);
            }
        }
    }

    fn promoteUninitOwnerToLive(self: *CoreChecker, place: Place) bool {
        const alloc_inst = switch (place.root) {
            .alloc => |a| a,
            .param => return false,
        };
        if (!self.hasOwnerEntries(alloc_inst)) return false;
        const path = extractOwnerPath(place);
        if (path.has_dyn_elem or path.truncated) return false;
        const prefix = path.slice();
        var promoted = false;
        var it = self.owners.iterator();
        while (it.next()) |kv| {
            if (kv.key_ptr.alloc != alloc_inst) continue;
            if (!kv.key_ptr.matchesPrefix(prefix)) continue;
            if (kv.value_ptr.* == .uninit) {
                kv.value_ptr.* = .live;
                self.owner_locs.put(self.zcu.gpa, kv.key_ptr.*, self.curDbgLoc()) catch {};
                promoted = true;
            }
        }
        return promoted;
    }

    /// Captures the exact set of `OwnerKey`s under `place` that are currently in a
    /// `needsDeinit()` state before a fallible `std` owner-consuming call, so the error
    /// path only restores keys that actually owned live resources.
    fn snapshotLiveOwnerKeysForPlace(self: *const CoreChecker, place: Place) ErrRestoredOwner {
        var out: ErrRestoredOwner = .{};
        const alloc_inst = switch (place.root) {
            .alloc => |a| a,
            .param => return out,
        };
        const path = extractOwnerPath(place);
        if (path.has_dyn_elem or path.truncated or path.is_indirect) return out;
        const prefix = path.slice();
        var it = self.owners.iterator();
        while (it.next()) |kv| {
            if (kv.key_ptr.alloc != alloc_inst) continue;
            if (!kv.key_ptr.matchesPrefix(prefix)) continue;
            if (kv.value_ptr.*.needsDeinit()) {
                if (out.key_len < out.keys.len) {
                    out.keys[out.key_len] = kv.key_ptr.*;
                    out.key_len += 1;
                } else {
                    out.place = place;
                }
            }
        }
        return out;
    }

    fn revertOwnerToUninit(self: *CoreChecker, place: Place) void {
        const alloc_inst = switch (place.root) {
            .alloc => |a| a,
            .param => return,
        };
        const path = extractOwnerPath(place);
        if (path.has_dyn_elem or path.truncated or path.is_indirect) return;
        const prefix = path.slice();
        var it = self.owners.iterator();
        while (it.next()) |kv| {
            if (kv.key_ptr.alloc != alloc_inst) continue;
            if (!kv.key_ptr.matchesPrefix(prefix)) continue;
            if (kv.value_ptr.*.needsDeinit()) kv.value_ptr.* = .uninit;
        }
    }

    /// Restores an affine owner that was speculatively consumed by a fallible `std`
    /// container/Box insert (`Box.init`, `ArrayList.append`/`insert`, `HashMap.putNoClobber`/
    /// `fetchPut`, `OwnedSlice.fromArrayList`) when control enters its error branch.
    fn restoreOwnerOnError(self: *CoreChecker, restored: ErrRestoredOwner) void {
        for (restored.keys[0..restored.key_len]) |key| {
            if (self.owners.getPtr(key)) |st| {
                if (st.* == .moved or st.* == .uninit) {
                    st.* = .live;
                }
            }
        }
        if (restored.place) |place| {
            const alloc_inst = switch (place.root) {
                .alloc => |a| a,
                .param => return,
            };
            const path = extractOwnerPath(place);
            if (path.has_dyn_elem or path.truncated or path.is_indirect) return;
            const prefix = path.slice();
            var it = self.owners.iterator();
            while (it.next()) |kv| {
                if (kv.key_ptr.alloc != alloc_inst) continue;
                if (!kv.key_ptr.matchesPrefix(prefix)) continue;
                if (kv.value_ptr.* == .moved or kv.value_ptr.* == .uninit) {
                    kv.value_ptr.* = .live;
                }
            }
        }
        if (restored.ssa_inst) |si| {
            self.ssa_owners.put(self.zcu.gpa, si, {}) catch {};
            _ = self.consumed_ssa_owners.remove(si);
            if (restored.ssa_loc) |loc| {
                self.ssa_owner_locs.put(self.zcu.gpa, si, loc) catch {};
            }
        }
    }

    fn dischargeErrOwnerRef(self: *CoreChecker, op_ref: Air.Inst.Ref, is_err_branch: bool) void {
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        var uninit_entry: ?Place = null;
        var restored_entry: ?ErrRestoredOwner = null;
        if (op_ref.toIndex()) |oi| {
            if (self.err_uninit_owners.fetchRemove(oi)) |kv| uninit_entry = kv.value;
            if (self.err_restored_owners.fetchRemove(oi)) |kv| restored_entry = kv.value;
            // Also discharge an underlying local stack slot if `op_ref` was loaded from
            // or pointed directly to a spilled error-union variable.
            const slot_opt: ?Air.Inst.Index = if (tags[@backingInt(oi)] == .load)
                self.resolveAllocRoot(datas[@backingInt(oi)].ty_op.operand)
            else
                self.resolveAllocRoot(op_ref);
            if (slot_opt) |slot| {
                if (self.err_uninit_owners.fetchRemove(slot)) |kv| {
                    if (uninit_entry == null) uninit_entry = kv.value;
                }
                if (self.err_restored_owners.fetchRemove(slot)) |kv| {
                    if (restored_entry == null) restored_entry = kv.value;
                }
            }
        }
        if (self.isRetPtrRooted(op_ref) and self.ret_ptr_err_restored.items.len > 0) {
            if (is_err_branch) {
                for (self.ret_ptr_err_restored.items) |r| {
                    self.restoreOwnerOnError(r);
                }
            }
            self.ret_ptr_err_restored.clearRetainingCapacity();
        }
        if (is_err_branch) {
            if (uninit_entry) |pl| self.revertOwnerToUninit(pl);
            if (restored_entry) |r| self.restoreOwnerOnError(r);
        }
    }

    fn applyCondOwnerRefinement(self: *CoreChecker, cond_ref: Air.Inst.Ref, on_then: bool) void {
        const ci = cond_ref.toIndex() orelse return;
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        const tag = tags[@backingInt(ci)];
        if (tag == .is_err or tag == .is_non_err or tag == .is_err_ptr or tag == .is_non_err_ptr) {
            const is_err_branch = (tag == .is_err or tag == .is_err_ptr) == on_then;
            const op_ref = datas[@backingInt(ci)].un_op;
            if (is_err_branch) {
                self.discardSsaOwner(op_ref);
            }
            // Once an error-union condition is branched on, consume any pending
            // `err_uninit_owners` / `err_restored_owners` entry for `op_ref` on BOTH
            // branches so nested synthetic `error_cast` + `is_non_err` return-trace
            // checks cannot re-trigger a restore on an already-discharged branch.
            self.dischargeErrOwnerRef(op_ref, is_err_branch);
            return;
        }
        const op_ref: Air.Inst.Ref = switch (tag) {
            .is_non_null, .is_null, .is_non_null_ptr, .is_null_ptr => datas[@backingInt(ci)].un_op,
            else => return,
        };
        const ip = &self.zcu.intern_pool;
        const op_ty = self.air.typeOf(op_ref, ip);
        const eff_ty = if (!ZestCommon.isPoisonOrNone(op_ty) and op_ty.zigTypeTag(self.zcu) == .pointer)
            op_ty.childType(self.zcu)
        else
            op_ty;
        if (!isHeapOwnerType(eff_ty, self.zcu)) return;
        const is_non_null_branch = (tag == .is_non_null or tag == .is_non_null_ptr) == on_then;
        if (!is_non_null_branch) {
            self.discardSsaOwner(op_ref);
        }
        const op_place: Place = blk: {
            if (self.resolvePlace(op_ref)) |p| break :blk p;
            if (op_ref.toIndex()) |li| {
                if (tags[@backingInt(li)] == .load) {
                    if (self.resolvePlace(datas[@backingInt(li)].ty_op.operand)) |p| break :blk p;
                }
            }
            return;
        };
        const alloc_inst = switch (op_place.root) {
            .alloc => |a| a,
            .param => return,
        };
        const path = extractOwnerPath(op_place);
        if (path.has_dyn_elem or path.truncated or path.is_indirect) return;
        if (op_ty.zigTypeTag(self.zcu) == .pointer and self.isIndirectOwnerPtr(op_ref)) return;
        const prefix = path.slice();
        if (!is_non_null_branch) {
            var it = self.owners.iterator();
            while (it.next()) |kv| {
                if (kv.key_ptr.alloc != alloc_inst) continue;
                if (!kv.key_ptr.matchesPrefix(prefix)) continue;
                if (kv.value_ptr.* == .live or kv.value_ptr.* == .maybe_live) {
                    kv.value_ptr.* = .moved;
                }
            }
        }
    }

    /// Returns true iff an interned pointer `base_addr` points strictly to
    /// immutable static storage (a non-extern `const` global nav, unnamed
    /// constant `uav`, or `comptime_field`) whose pointed-to value recursively
    /// contains only valid static const data (never `undefined` pointers,
    /// mutable globals, or forged `@ptrFromInt` addresses).
    fn isConstStaticPtrBase(self: *const CoreChecker, base_addr: InternPool.Key.Ptr.BaseAddr, depth: usize) bool {
        if (depth >= 8) return false;
        const ip = &self.zcu.intern_pool;
        return switch (base_addr) {
            .nav => |nav| if (ip.getNav(nav).resolved) |r|
                r.@"const" and !r.is_extern_decl and r.value != .none and self.isStaticIpValue(r.value, depth + 1)
            else
                false,
            .uav => |uav| self.isStaticIpValue(uav.val, depth + 1),
            .comptime_field => |cf| self.isStaticIpValue(cf, depth + 1),
            .field => |f| switch (ip.indexToKey(f.base)) {
                .ptr => |bp| self.isConstStaticPtrBase(bp.base_addr, depth + 1),
                else => false,
            },
            .arr_elem => |e| switch (ip.indexToKey(e.base)) {
                .ptr => |bp| self.isConstStaticPtrBase(bp.base_addr, depth + 1),
                else => false,
            },
            .opt_payload, .eu_payload => |base| switch (ip.indexToKey(base)) {
                .ptr => |bp| self.isConstStaticPtrBase(bp.base_addr, depth + 1),
                else => false,
            },
            else => false,
        };
    }

    /// Returns true iff an interned compile-time constant `ip_idx` contains no
    /// runtime-borrowed or mutable pointers/slices: every contained pointer/slice
    /// is an immutable static `const` pointer/slice (or a zero-length const slice),
    /// or the value carries no pointer (`null`, `.error_union` `.err_name`, pure
    /// `.value` data, or an aggregate/union whose ref/view fields are all static).
    fn isStaticIpValue(self: *const CoreChecker, ip_idx: InternPool.Index, depth: usize) bool {
        if (depth >= 8) return false;
        const ip = &self.zcu.intern_pool;
        return switch (ip.indexToKey(ip_idx)) {
            .@"extern" => false,
            .simple_value => |sv| sv == .null or blk: {
                const ty: Type = .fromInterned(ip.typeOf(ip_idx));
                break :blk !ZestCommon.isPoisonOrNone(ty) and classifyType(ty, self.zcu) == .value;
            },
            .undef => |undef_ty_ip| blk: {
                const uty: Type = .fromInterned(undef_ty_ip);
                break :blk !ZestCommon.isPoisonOrNone(uty) and classifyType(uty, self.zcu) == .value;
            },
            .opt => |o| if (o.val == .none) true else self.isStaticIpValue(o.val, depth + 1),
            .error_union => |eu| switch (eu.val) {
                .err_name => true,
                .payload => |p| self.isStaticIpValue(p, depth + 1),
            },
            .ptr => |p| blk: {
                const ty: Type = .fromInterned(p.ty);
                break :blk !ZestCommon.isPoisonOrNone(ty) and
                    ty.zigTypeTag(self.zcu) == .pointer and
                    ty.ptrInfo(self.zcu).flags.is_const and
                    !ZestCommon.typeCanContainMutablePtrOrSlice(ty, self.zcu) and
                    self.isConstStaticPtrBase(p.base_addr, depth + 1);
            },
            .slice => |s| blk: {
                const ty: Type = .fromInterned(s.ty);
                if (ZestCommon.isPoisonOrNone(ty) or
                    ty.zigTypeTag(self.zcu) != .pointer or
                    !ty.ptrInfo(self.zcu).flags.is_const or
                    ZestCommon.typeCanContainMutablePtrOrSlice(ty, self.zcu))
                {
                    break :blk false;
                }
                if (ty.sentinel(self.zcu) == null and
                    (s.len == .zero_usize or (constU64(Air.internedToRef(s.len), ip) orelse 1) == 0))
                {
                    break :blk true;
                }
                break :blk self.isStaticIpValue(s.ptr, depth + 1);
            },
            .un => |u| blk: {
                const ty: Type = .fromInterned(u.ty);
                if (ZestCommon.isPoisonOrNone(ty) or ZestCommon.typeCanContainMutablePtrOrSlice(ty, self.zcu)) break :blk false;
                break :blk if (u.val == .none) true else self.isStaticIpValue(u.val, depth + 1);
            },
            .aggregate => |agg| blk: {
                const ty: Type = .fromInterned(agg.ty);
                if (ZestCommon.isPoisonOrNone(ty)) break :blk false;
                if (classifyType(ty, self.zcu) == .value) break :blk true;
                if (ZestCommon.typeCanContainMutablePtrOrSlice(ty, self.zcu)) break :blk false;
                switch (agg.storage) {
                    .bytes => break :blk true,
                    .repeated_elem => |el| break :blk self.isStaticIpValue(el, depth + 1),
                    .elems => |es| {
                        for (es) |el| {
                            if (!self.isStaticIpValue(el, depth + 1)) break :blk false;
                        }
                        break :blk true;
                    },
                }
            },
            else => blk: {
                const ty: Type = .fromInterned(ip.typeOf(ip_idx));
                break :blk !ZestCommon.isPoisonOrNone(ty) and classifyType(ty, self.zcu) == .value;
            },
        };
    }

    /// Returns true iff `ref` is proven to contain no runtime-borrowed or mutable
    /// pointers/slices (only `null`, error tags, or immutable static const data).
    fn isStaticRefValue(self: *const CoreChecker, ref: Air.Inst.Ref, depth: usize) bool {
        if (depth >= 8) return false;
        if (ref.toInterned()) |ip_idx| return self.isStaticIpValue(ip_idx, depth);
        const inst = ref.toIndex() orelse return false;
        if (self.ssa_static_refs.contains(inst)) return true;
        const ip = &self.zcu.intern_pool;
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        const idx = @backingInt(inst);
        return switch (tags[idx]) {
            .wrap_errunion_err, .tag_name, .error_name => true,
            .wrap_optional, .wrap_errunion_payload => self.isStaticRefValue(datas[idx].ty_op.operand, depth + 1),
            .ptr_cast, .array_to_slice, .slice_ptr => !ZestCommon.typeCanContainMutablePtrOrSlice(self.air.typeOfIndex(inst, ip), self.zcu) and
                self.isStaticRefValue(datas[idx].ty_op.operand, depth + 1),
            .slice, .ptr_add => !ZestCommon.typeCanContainMutablePtrOrSlice(self.air.typeOfIndex(inst, ip), self.zcu) and
                self.isStaticRefValue(self.air.extraData(Air.Bin, datas[idx].ty_pl.payload).data.lhs, depth + 1),
            .select => blk_s: {
                const b = self.air.extraData(Air.Bin, datas[idx].pl_op.payload).data;
                break :blk_s self.isStaticRefValue(b.lhs, depth + 1) and self.isStaticRefValue(b.rhs, depth + 1);
            },
            .aggregate_init => {
                const ty = self.air.typeOfIndex(inst, ip);
                if (ZestCommon.typeCanContainMutablePtrOrSlice(ty, self.zcu)) return false;
                const len: usize = @intCast(ty.arrayLen(self.zcu));
                const elems: []const Air.Inst.Ref = @ptrCast(self.air.extra.items[datas[idx].ty_pl.payload..][0..len]);
                for (elems) |el| {
                    const eu = classifyType(self.air.typeOf(el, ip), self.zcu);
                    if (eu == .value) continue;
                    if (!self.isStaticRefValue(el, depth + 1)) return false;
                }
                return true;
            },
            .union_init => blk_u: {
                const ty = self.air.typeOfIndex(inst, ip);
                if (ZestCommon.typeCanContainMutablePtrOrSlice(ty, self.zcu)) break :blk_u false;
                const ui = self.air.extraData(Air.UnionInit, datas[idx].ty_pl.payload).data;
                if (classifyType(self.air.typeOf(ui.init, ip), self.zcu) == .value) break :blk_u true;
                break :blk_u self.isStaticRefValue(ui.init, depth + 1);
            },
            .splat => blk_sp: {
                const op = datas[idx].ty_op.operand;
                if (classifyType(self.air.typeOf(op, ip), self.zcu) == .value) break :blk_sp true;
                break :blk_sp self.isStaticRefValue(op, depth + 1);
            },
            else => false,
        };
    }

    fn appendUniquePlace(self: *const CoreChecker, out: *std.ArrayListUnmanaged(Place), p: Place) !void {
        const gpa = self.zcu.gpa;
        for (out.items) |existing| {
            if (Place.eql(existing, p)) return;
        }
        try out.append(gpa, p);
    }

    fn collectAltPlacesFromInst(self: *const CoreChecker, src_inst: Air.Inst.Index, out: *std.ArrayListUnmanaged(Place)) !void {
        if (self.alt_places.get(src_inst)) |list| {
            for (list.items) |p| try self.appendUniquePlace(out, p);
        }
    }

    /// Records `new_bp` into `self.slot_places` for `alloc_inst` while preserving any
    /// previously recorded backing place from another control-flow branch (e.g. an RLS
    /// `if/else` merging a non-fixed `Reader` with `Reader.fixed`):
    /// - If `prev` shares the same root/path, joins `is_mut` (`prev.is_mut or bp.is_mut`)
    ///   and `readonly_view` so a mutable branch can never be silently downgraded to shared.
    /// - Otherwise preserves `prev` in `self.alt_places` before updating `slot_places`.
    fn putSlotPlacePreservingPrev(self: *CoreChecker, alloc_inst: Air.Inst.Index, new_bp: Place) !void {
        var bp = new_bp;
        if (self.slot_places.get(alloc_inst)) |prev| {
            const same_path = PlaceRoot.eql(prev.root, bp.root) and
                prev.len == bp.len and
                prev.truncated == bp.truncated and blk_sp: {
                for (prev.steps[0..prev.len], bp.steps[0..bp.len]) |sa, sb| {
                    if (!std.meta.eql(sa, sb)) break :blk_sp false;
                }
                break :blk_sp true;
            };
            if (same_path) {
                bp.is_mut = prev.is_mut or bp.is_mut;
                bp.readonly_view = prev.readonly_view or bp.readonly_view;
                // Only preserve `transitive_ro_backing` when BOTH branches are transitive
                // so a genuine `readonly_view` branch can never be silently downgraded.
                bp.transitive_ro_backing = prev.transitive_ro_backing and bp.transitive_ro_backing;
            } else {
                try self.addAltPlaceForInst(alloc_inst, prev);
            }
        }
        try self.slot_places.put(self.zcu.gpa, alloc_inst, bp);
    }

    /// Returns true when `ty` is a read-only-borrowed View cursor struct
    /// (e.g. `SpanReader { span: []const u8, pos: usize }`), which permits `*V`
    /// pointers whose backing borrows remain shared read-only.
    fn isReadOnlyViewCursorType(self: *const CoreChecker, ty: Type) bool {
        return classifyType(ty, self.zcu) == .view and
            !self.zcu.isInterfaceType(ty) and
            !ZestCommon.typeCanContainMutablePtrOrSlice(ty, self.zcu);
    }

    /// When `orig_alloc` is a local read-only-borrowed View cursor struct holding backing
    /// places in `slot_places`/`alt_places`, attaches those backing places onto `dst_inst`
    /// as transitive read-only backing borrows (`is_mut = false, readonly_view = true,
    /// transitive_ro_backing = true`) and optionally records active borrows for them.
    ///
    /// Why: Keeping `Place(orig_alloc)` as the primary target prevents UAF returns and
    /// cursor aliasing (`?*SpanReader`, `?*usize = &sr.pos`, `Holder{ .p = &sr }`), while
    /// propagating `orig_alloc`'s backing borrows ensures the underlying slice/container
    /// stays immutable and cannot be freed while any derived handle/wrapper is still live.
    fn attachTransitiveRoCursorBackings(
        self: *CoreChecker,
        orig_alloc: Air.Inst.Index,
        dst_inst: Air.Inst.Index,
        record_borrows: bool,
    ) !void {
        const ip = &self.zcu.intern_pool;
        const orig_ty = self.air.typeOfIndex(orig_alloc, ip).childType(self.zcu);
        if (!self.isReadOnlyViewCursorType(orig_ty)) return;
        if (self.unknown_origin_insts.contains(orig_alloc)) {
            try self.unknown_origin_insts.put(self.zcu.gpa, dst_inst, {});
        }
        if (self.slot_places.get(orig_alloc)) |underlying| {
            var trob = underlying;
            trob.is_mut = false;
            trob.readonly_view = true;
            trob.transitive_ro_backing = true;
            trob.holder = dst_inst;
            try self.addAltPlaceForInst(dst_inst, trob);
            if (record_borrows) try self.recordBorrow(dst_inst, trob);
        }
        if (self.alt_places.get(orig_alloc)) |orig_alts| {
            const snapshot = try self.zcu.gpa.dupe(Place, orig_alts.items);
            defer self.zcu.gpa.free(snapshot);
            for (snapshot) |oa| {
                var oa_trob = oa;
                oa_trob.is_mut = false;
                oa_trob.readonly_view = true;
                oa_trob.transitive_ro_backing = true;
                oa_trob.holder = dst_inst;
                try self.addAltPlaceForInst(dst_inst, oa_trob);
                if (record_borrows) try self.recordBorrow(dst_inst, oa_trob);
            }
        }
    }

    /// Scans any `alt_places` already attached to `src_inst` and propagates transitive
    /// read-only cursor backings for every `.alloc` cursor root onto `dst_inst`.
    fn attachTransitiveRoCursorBackingsFromAltPlaces(
        self: *CoreChecker,
        src_inst: Air.Inst.Index,
        dst_inst: Air.Inst.Index,
        record_borrows: bool,
    ) !void {
        const alts = self.alt_places.get(src_inst) orelse return;
        const snapshot = try self.zcu.gpa.dupe(Place, alts.items);
        defer self.zcu.gpa.free(snapshot);
        for (snapshot) |ap| {
            if (ap.root == .alloc and !ap.transitive_ro_backing) {
                try self.attachTransitiveRoCursorBackings(ap.root.alloc, dst_inst, record_borrows);
            }
        }
    }

    fn addAltPlaceForInst(self: *CoreChecker, inst: Air.Inst.Index, p: Place) !void {
        const gpa = self.zcu.gpa;
        const gop = try self.alt_places.getOrPut(gpa, inst);
        if (!gop.found_existing) gop.value_ptr.* = .empty;
        try self.appendUniquePlace(gop.value_ptr, p);
    }

    /// Returns true when `p` is a local pointer-spill `alloc` slot (e.g. `**SimIo`)
    /// whose actual pointed-to origins are tracked in `alt_places[p.root.alloc]`.
    /// Used when recording allocator/Io origins so the temporary pointer-spill slot
    /// itself is not mistaken for a local stack allocator (which would misreport
    /// `dangling_return` instead of checking the real parameter/owner origins).
    fn isRefSpillSlotWithAltPlaces(self: *const CoreChecker, p: Place) bool {
        if (p.root != .alloc or p.len != 0) return false;
        const alloc_inst = p.root.alloc;
        if (!self.alt_places.contains(alloc_inst)) return false;
        const ip = &self.zcu.intern_pool;
        const slot_ty = self.air.typeOfIndex(alloc_inst, ip);
        if (ZestCommon.isPoisonOrNone(slot_ty) or slot_ty.zigTypeTag(self.zcu) != .pointer) return false;
        const elem_ty = slot_ty.childType(self.zcu);
        return !ZestCommon.isPoisonOrNone(elem_ty) and elem_ty.zigTypeTag(self.zcu) == .pointer;
    }

    fn copyAltPlacesToInst(self: *CoreChecker, src_inst: Air.Inst.Index, dst_inst: Air.Inst.Index) !void {
        if (src_inst == dst_inst) return;
        if (self.alt_places.get(src_inst)) |list| {
            for (list.items) |p| {
                var np = p;
                np.holder = dst_inst;
                try self.addAltPlaceForInst(dst_inst, np);
            }
        }
        if (self.unknown_origin_insts.contains(src_inst)) {
            try self.unknown_origin_insts.put(self.zcu.gpa, dst_inst, {});
        }
    }

    fn copyAggElemPlaces(self: *CoreChecker, src_inst: Air.Inst.Index, dst_inst: Air.Inst.Index) !void {
        if (src_inst == dst_inst) return;
        const gpa = self.zcu.gpa;
        var to_add: std.ArrayListUnmanaged(struct { idx: u32, p: Place }) = .empty;
        defer to_add.deinit(gpa);
        var it = self.agg_elem_places.iterator();
        while (it.next()) |kv| {
            if (kv.key_ptr.inst == src_inst) {
                var np = kv.value_ptr.*;
                np.holder = dst_inst;
                try to_add.append(gpa, .{ .idx = kv.key_ptr.idx, .p = np });
            }
        }
        for (to_add.items) |item| {
            try self.agg_elem_places.put(gpa, .{ .inst = dst_inst, .idx = item.idx }, item.p);
        }
    }

    fn collectRefOriginPlaces(
        self: *const CoreChecker,
        ref: Air.Inst.Ref,
        is_ret_load: bool,
        out: *std.ArrayListUnmanaged(Place),
        has_unknown: *bool,
    ) !void {
        const ip = &self.zcu.intern_pool;
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        const start_len = out.items.len;
        if (is_ret_load) {
            for (self.ret_ptr_ref_places.items) |p| try self.appendUniquePlace(out, p);
            if (self.ret_ptr_unknown_origin) has_unknown.* = true;
            if (val: {
                const vi = ref.toIndex() orelse break :val null;
                break :val self.slot_places.get(vi);
            }) |sp| {
                try self.appendUniquePlace(out, sp);
            }
        }
        if (self.resolvePlace(ref)) |p| {
            try self.appendUniquePlace(out, p);
        }
        var ro_seen = false;
        var cur_opt = ref.toIndex();
        for (0..12) |_| {
            const cur = cur_opt orelse break;
            const cur_ty = self.air.typeOfIndex(cur, ip);
            if ((self.isConstPtrToOwner(cur_ty) or self.isReadOnlyConstOwnerContainerType(cur_ty)) and
                !self.isLocalAllocPtrCast(cur.toRef()))
            {
                ro_seen = true;
            }
            if (self.alt_places.get(cur)) |list| {
                for (list.items) |p| {
                    var np = p;
                    if (ro_seen) np.readonly_view = true;
                    try self.appendUniquePlace(out, np);
                }
            }
            if (self.unknown_origin_insts.contains(cur)) has_unknown.* = true;
            if (self.spilled_ssas.get(cur)) |spill_slot| {
                if (self.alt_places.get(spill_slot)) |list| {
                    for (list.items) |p| {
                        var np = p;
                        if (ro_seen) np.readonly_view = true;
                        try self.appendUniquePlace(out, np);
                    }
                }
                if (self.unknown_origin_insts.contains(spill_slot)) has_unknown.* = true;
            }
            const idx = @backingInt(cur);
            switch (tags[idx]) {
                .arg => {
                    const pid = self.param_insts.get(cur);
                    if (self.isConstPtrToViewOrOwner(cur_ty) or
                        (pid != null and pid.? == 0 and self.param0_is_ro_iface_default))
                    {
                        ro_seen = true;
                    }
                    break;
                },
                .load => {
                    const op = datas[idx].ty_op.operand;
                    const op_ty = self.air.typeOf(op, ip);
                    if ((self.isConstPtrToOwner(op_ty) or self.isReadOnlyConstOwnerContainerType(op_ty)) and
                        !self.isLocalAllocPtrCast(op))
                    {
                        ro_seen = true;
                    }
                    if (self.resolvePlace(op)) |op_place| {
                        if (op_place.readonly_view) ro_seen = true;
                        if (op_place.root == .alloc) {
                            const slot = op_place.root.alloc;
                            if (op_place.len == 0 and !op_place.truncated) {
                                if (self.alt_places.get(slot)) |list| {
                                    for (list.items) |p| {
                                        var np = p;
                                        if (ro_seen) np.readonly_view = true;
                                        try self.appendUniquePlace(out, np);
                                    }
                                }
                            } else if (self.alt_places.get(slot)) |list| {
                                for (list.items) |ap| {
                                    var np = ap;
                                    if (ro_seen) np.readonly_view = true;
                                    for (op_place.steps[0..op_place.len]) |step| {
                                        if (!np.push(step)) {
                                            np.truncated = true;
                                            break;
                                        }
                                    }
                                    if (op_place.truncated) np.truncated = true;
                                    try self.appendUniquePlace(out, np);
                                }
                            }
                            if (self.unknown_origin_insts.contains(slot)) has_unknown.* = true;
                        }
                    }
                    cur_opt = op.toIndex();
                },
                .ptr_cast, .bit_cast, .bit_cast_safe, .slice_ptr, .array_to_slice, .wrap_optional, .wrap_errunion_payload, .optional_payload, .unwrap_errunion_payload => {
                    const op = datas[idx].ty_op.operand;
                    const op_ty = self.air.typeOf(op, ip);
                    if ((self.isConstPtrToOwner(op_ty) or self.isReadOnlyConstOwnerContainerType(op_ty)) and
                        !self.isLocalAllocPtrCast(op))
                    {
                        ro_seen = true;
                    }
                    cur_opt = op.toIndex();
                },
                .@"try", .try_cold => {
                    cur_opt = self.air.unwrapTry(cur).error_union.toIndex();
                },
                .try_ptr, .try_ptr_cold => {
                    cur_opt = self.air.unwrapTryPtr(cur).error_union_ptr.toIndex();
                },
                else => break,
            }
        }
        if (ro_seen) {
            for (out.items[start_len..]) |*p| p.readonly_view = true;
        }
    }

    fn collectAllocatorOriginsRec(
        self: *const CoreChecker,
        ref: Air.Inst.Ref,
        out: *std.ArrayListUnmanaged(Place),
        depth: usize,
    ) !void {
        if (depth >= 12) return;
        const inst = ref.toIndex() orelse return;
        if (self.allocator_origins.get(inst)) |ao| try self.appendUniquePlace(out, ao);
        if (self.allocator_alt_origins.get(inst)) |list| {
            for (list.items) |ao| try self.appendUniquePlace(out, ao);
        }
        if (self.spilled_ssas.get(inst)) |spill| {
            if (self.allocator_origins.get(spill)) |ao| try self.appendUniquePlace(out, ao);
            if (self.allocator_alt_origins.get(spill)) |list| {
                for (list.items) |ao| try self.appendUniquePlace(out, ao);
            }
        }
        const ip = &self.zcu.intern_pool;
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        const idx = @backingInt(inst);
        switch (tags[idx]) {
            .load, .ptr_cast, .wrap_optional, .wrap_errunion_payload, .optional_payload, .unwrap_errunion_payload, .optional_payload_ptr, .optional_payload_ptr_set, .unwrap_errunion_payload_ptr, .errunion_payload_ptr_set, .slice_ptr, .array_to_slice, .splat => {
                try self.collectAllocatorOriginsRec(datas[idx].ty_op.operand, out, depth + 1);
                if (tags[idx] == .load) {
                    if (self.resolveAllocRoot(datas[idx].ty_op.operand)) |slot| {
                        if (self.allocator_origins.get(slot)) |ao| try self.appendUniquePlace(out, ao);
                        if (self.allocator_alt_origins.get(slot)) |list| {
                            for (list.items) |ao| try self.appendUniquePlace(out, ao);
                        }
                    }
                }
            },
            .array_elem_val, .slice_elem_val, .ptr_elem_val => {
                try self.collectAllocatorOriginsRec(datas[idx].bin_op.lhs, out, depth + 1);
            },
            .slice_elem_ptr, .ptr_elem_ptr, .slice, .ptr_add, .ptr_sub => {
                const b = self.air.extraData(Air.Bin, datas[idx].ty_pl.payload).data;
                try self.collectAllocatorOriginsRec(b.lhs, out, depth + 1);
            },
            .struct_field_ptr_index_0, .struct_field_ptr_index_1, .struct_field_ptr_index_2, .struct_field_ptr_index_3 => {
                try self.collectAllocatorOriginsRec(datas[idx].ty_op.operand, out, depth + 1);
            },
            .struct_field_ptr, .agg_field_val => {
                const sf = self.air.extraData(Air.StructField, datas[idx].ty_pl.payload).data;
                try self.collectAllocatorOriginsRec(sf.struct_operand, out, depth + 1);
            },
            .aggregate_init => {
                const ty = self.air.typeOfIndex(inst, ip);
                const len: usize = @intCast(ty.arrayLen(self.zcu));
                const elems: []const Air.Inst.Ref = @ptrCast(self.air.extra.items[datas[idx].ty_pl.payload..][0..len]);
                for (elems) |el| try self.collectAllocatorOriginsRec(el, out, depth + 1);
            },
            .union_init => {
                const ui = self.air.extraData(Air.UnionInit, datas[idx].ty_pl.payload).data;
                try self.collectAllocatorOriginsRec(ui.init, out, depth + 1);
            },
            .@"try", .try_cold => {
                try self.collectAllocatorOriginsRec(self.air.unwrapTry(inst).error_union, out, depth + 1);
            },
            .try_ptr, .try_ptr_cold => {
                try self.collectAllocatorOriginsRec(self.air.unwrapTryPtr(inst).error_union_ptr, out, depth + 1);
            },
            .select => {
                const b = self.air.extraData(Air.Bin, datas[idx].pl_op.payload).data;
                try self.collectAllocatorOriginsRec(b.lhs, out, depth + 1);
                try self.collectAllocatorOriginsRec(b.rhs, out, depth + 1);
            },
            else => {},
        }
    }

    fn checkReturnBorrowOrigin(
        self: *const CoreChecker,
        val_ref: Air.Inst.Ref,
        ret_ty: Type,
        is_ret_load: bool,
    ) Zcu.SemaError!void {
        // Check Allocator / heap-owner backing allocator escape (RT-2).
        var alloc_origins: std.ArrayListUnmanaged(Place) = .empty;
        defer alloc_origins.deinit(self.zcu.gpa);
        try self.collectAllocatorOriginsRec(val_ref, &alloc_origins, 0);
        if (is_ret_load) {
            for (self.ret_ptr_alloc_origins.items) |ao| {
                try self.appendUniquePlace(&alloc_origins, ao);
            }
        }
        const ret_unwrapped = ZestCommon.unwrapOptAndErr(ret_ty, self.zcu);
        const ret_tracks_cap_origin = ZestCommon.isMemAllocatorType(ret_unwrapped, self.zcu) or
            typeCanContainIoOrTask(ret_ty, self.zcu);
        for (alloc_origins.items) |ao| {
            switch (ao.root) {
                .alloc => return self.fail("zest.core.dangling_return: cannot return value/allocator '{f}' backed by local stack allocator", .{ret_ty.fmt(self.zcu)}),
                .param => |pid| if (ret_tracks_cap_origin and
                    (self.borrow_src_param == null or pid != self.borrow_src_param.?))
                {
                    if (self.borrow_src_param) |sp| {
                        return self.fail("zest.core.return_borrow: returned Allocator/Io '{f}' must originate from param {d}, not param {d} (make the borrowed source parameter 0, or return an index/range instead)", .{ ret_ty.fmt(self.zcu), sp, pid });
                    }
                    return self.fail("zest.core.return_borrow: returned Allocator/Io '{f}' requires a Ref/View/Owner parameter (make the borrowed source parameter 0, or return an index/range instead)", .{ret_ty.fmt(self.zcu)});
                },
            }
        }
        if (ret_tracks_cap_origin) {
            if (self.resolvePlace(val_ref)) |ap| {
                switch (ap.root) {
                    .alloc => return self.fail("zest.core.dangling_return: cannot return Allocator/Io '{f}' pointing to local stack variable", .{ret_ty.fmt(self.zcu)}),
                    .param => |pid| if (self.borrow_src_param == null or pid != self.borrow_src_param.?) {
                        if (self.borrow_src_param) |sp| {
                            return self.fail("zest.core.return_borrow: returned Allocator/Io '{f}' must originate from param {d}, not param {d} (make the borrowed source parameter 0, or return an index/range instead)", .{ ret_ty.fmt(self.zcu), sp, pid });
                        }
                        return self.fail("zest.core.return_borrow: returned Allocator/Io '{f}' requires a Ref/View/Owner parameter (make the borrowed source parameter 0, or return an index/range instead)", .{ret_ty.fmt(self.zcu)});
                    },
                }
            }
        }

        const u = classifyType(ret_ty, self.zcu);
        const ret_has_refcell_guard = typeContainsRefCellGuard(ret_ty, self.zcu);
        if (u != .ref and u != .view and !ret_has_refcell_guard) return;
        if (ret_has_refcell_guard and self.isNullRef(val_ref)) return;
        if (!ret_has_refcell_guard) {
            if (self.isStaticRefValue(val_ref, 0)) return;
            if (is_ret_load and self.ret_ptr_has_static_store and !self.ret_ptr_unknown_origin and self.ret_ptr_ref_places.items.len == 0) return;
        }

        var origins: std.ArrayListUnmanaged(Place) = .empty;
        defer origins.deinit(self.zcu.gpa);
        var has_unknown = false;
        try self.collectRefOriginPlaces(val_ref, is_ret_load, &origins, &has_unknown);

        if (origins.items.len == 0) {
            if (ret_has_refcell_guard) {
                return self.fail("zest.core.dangling_return: cannot return RefCell borrow guard '{f}' whose borrowed cell lifetime cannot be proven", .{ret_ty.fmt(self.zcu)});
            }
            if (self.borrow_src_param) |expected_param| {
                return self.fail(
                    "zest.core.return_borrow: cannot prove returned ref/view '{f}' originates solely from param {d} (make the borrowed source parameter 0, or return an index/range instead)",
                    .{ ret_ty.fmt(self.zcu), expected_param },
                );
            }
            return self.fail(
                "zest.core.return_borrow: returning ref/view '{f}' requires a Ref/View/Owner parameter or a static literal (make the borrowed source parameter 0, or return an index/range instead)",
                .{ret_ty.fmt(self.zcu)},
            );
        }
        for (origins.items) |p| {
            switch (p.root) {
                .alloc => return self.fail("zest.core.dangling_return: cannot return ref/view '{f}' pointing to local stack variable", .{ret_ty.fmt(self.zcu)}),
                .param => |pid| {
                    const expected_param = self.borrow_src_param orelse {
                        if (ret_has_refcell_guard) {
                            return self.fail("zest.core.dangling_return: returning RefCell borrow guard '{f}' requires a Ref/View/Owner parameter", .{ret_ty.fmt(self.zcu)});
                        }
                        return self.fail("zest.core.return_borrow: returning ref/view '{f}' requires a Ref/View/Owner parameter or a static literal (make the borrowed source parameter 0, or return an index/range instead)", .{ret_ty.fmt(self.zcu)});
                    };
                    if (pid != expected_param) {
                        return self.fail("zest.core.return_borrow: returned ref/view '{f}' must borrow from param {d}, not param {d} (make the borrowed source parameter 0, or return an index/range instead)", .{ ret_ty.fmt(self.zcu), expected_param, pid });
                    }
                },
            }
            if (!ret_has_refcell_guard and p.readonly_view and !isReadOnlyViewOrConstOwnerPtrType(ret_ty, self.zcu)) {
                return self.fail("zest.core.const_interior_mut: cannot return mutable ref/view '{f}' from *const view/owner", .{ret_ty.fmt(self.zcu)});
            }
        }
        if (has_unknown) {
            if (self.borrow_src_param) |expected_param| {
                return self.fail(
                    "zest.core.return_borrow: cannot prove all fields of returned ref/view '{f}' originate solely from param {d} (make the borrowed source parameter 0, or return an index/range instead)",
                    .{ ret_ty.fmt(self.zcu), expected_param },
                );
            }
            return self.fail(
                "zest.core.return_borrow: returning ref/view '{f}' requires a Ref/View/Owner parameter or a static literal (make the borrowed source parameter 0, or return an index/range instead)",
                .{ret_ty.fmt(self.zcu)},
            );
        }
    }

    fn isSafeStdHeapCall(fqn: []const u8, name: []const u8) bool {
        if (!ZestCommon.fqnMatchesPrefix(fqn, "heap.")) return true;
        if (ZestCommon.fqnMatchesPrefix(fqn, "heap.ArenaAllocator.")) {
            return std.mem.eql(u8, name, "init") or
                std.mem.eql(u8, name, "deinit") or
                std.mem.eql(u8, name, "reset") or
                std.mem.eql(u8, name, "allocator") or
                std.mem.eql(u8, name, "queryCapacity") or
                std.mem.eql(u8, name, "promote");
        }
        if (ZestCommon.fqnMatchesPrefix(fqn, "heap.FixedBufferAllocator.")) {
            return std.mem.eql(u8, name, "init") or
                std.mem.eql(u8, name, "allocator") or
                std.mem.eql(u8, name, "threadSafeAllocator") or
                std.mem.eql(u8, name, "reset");
        }
        return std.mem.eql(u8, name, "pageSize") or
            std.mem.eql(u8, name, "defaultQueryPageSize");
    }

    fn isSafeStdFbaMethod(fqn: []const u8, name: []const u8) bool {
        return ZestCommon.fqnMatchesPrefix(fqn, "heap.FixedBufferAllocator.") and
            (std.mem.eql(u8, name, "allocator") or
                std.mem.eql(u8, name, "threadSafeAllocator") or
                std.mem.eql(u8, name, "reset"));
    }

    fn isSimIoMethod(fqn: []const u8, name: []const u8, expected: []const u8) bool {
        return (ZestCommon.fqnMatchesPrefix(fqn, "zest.sim_io.SimIo.") or
            ZestCommon.fqnMatchesPrefix(fqn, "zest.SimIo.")) and
            std.mem.eql(u8, name, expected);
    }

    fn isUringMethod(fqn: []const u8, name: []const u8, expected: []const u8) bool {
        return (ZestCommon.fqnMatchesPrefix(fqn, "zest.uring.Uring.") or
            ZestCommon.fqnMatchesPrefix(fqn, "zest.Uring.")) and
            std.mem.eql(u8, name, expected);
    }

    /// Returns true for non-lifecycle methods on `std.zest.Uring` (`spawn*`, `net*`,
    /// `sleep`, `yield`, `futex*`, `io`, etc.) that share the initialized runtime
    /// safely alongside live `ProvidedPacket`, `TaskHandle`, or `std.Io` handles.
    /// Lifecycle transitions (`init`, `deinit`) are excluded so they enforce exclusive access.
    fn isUringRuntimeOp(is_std: bool, fqn: []const u8, name: []const u8) bool {
        if (!is_std) return false;
        if (!ZestCommon.fqnMatchesPrefix(fqn, "zest.uring.Uring.") and
            !ZestCommon.fqnMatchesPrefix(fqn, "zest.Uring."))
        {
            return false;
        }
        return !std.mem.eql(u8, name, "init") and !std.mem.eql(u8, name, "deinit");
    }

    fn isAllocatorGetter(fqn: []const u8, name: []const u8) bool {
        if (ZestCommon.fqnMatchesPrefix(fqn, "heap.ArenaAllocator.") and std.mem.eql(u8, name, "allocator")) return true;
        if (ZestCommon.fqnMatchesPrefix(fqn, "heap.FixedBufferAllocator.") and
            (std.mem.eql(u8, name, "allocator") or std.mem.eql(u8, name, "threadSafeAllocator")))
        {
            return true;
        }
        if (isSimIoMethod(fqn, name, "io")) return true;
        if (isUringMethod(fqn, name, "io")) return true;
        return false;
    }

    fn isArenaOrFbaResetOrDeinit(fqn: []const u8, name: []const u8) bool {
        if (ZestCommon.fqnMatchesPrefix(fqn, "heap.ArenaAllocator.") and
            (std.mem.eql(u8, name, "deinit") or std.mem.eql(u8, name, "reset")))
        {
            return true;
        }
        if (ZestCommon.fqnMatchesPrefix(fqn, "heap.FixedBufferAllocator.") and std.mem.eql(u8, name, "reset")) {
            return true;
        }
        if (isSimIoMethod(fqn, name, "deinit")) return true;
        if (isUringMethod(fqn, name, "deinit")) return true;
        if (isStdZestArenaMethodFqn(fqn) and
            (std.mem.eql(u8, name, "deinit") or std.mem.eql(u8, name, "reset")))
        {
            return true;
        }
        return false;
    }

    fn isSimIoOriginPlace(self: *const CoreChecker, p: Place) bool {
        const ty = self.placeProjectedType(p) orelse return false;
        const base = if (!ZestCommon.isPoisonOrNone(ty) and ty.zigTypeTag(self.zcu) == .pointer)
            ty.childType(self.zcu)
        else
            ty;
        return ZestCommon.isStdZestSimIo(base, self.zcu) or ZestCommon.isStdZestUring(base, self.zcu);
    }

    fn isReadonlyViewViolatingStdCall(fqn: []const u8, name: []const u8) bool {
        if (ZestCommon.fqnMatchesPrefix(fqn, "multi_array_list.MultiArrayList(")) {
            return std.mem.eql(u8, name, "swap") or
                std.mem.eql(u8, name, "set") or
                std.mem.eql(u8, name, "deinit");
        }
        if (ZestCommon.fqnMatchesPrefix(fqn, "zest.OutSlice(")) {
            return std.mem.eql(u8, name, "append") or
                std.mem.eql(u8, name, "appendSlice") or
                std.mem.eql(u8, name, "writtenMut") or
                std.mem.eql(u8, name, "reset");
        }
        return false;
    }

    fn checkCallPolicyAndTypes(
        self: *const CoreChecker,
        orig_nav: InternPool.Nav.Index,
        arg_refs: []const Air.Inst.Ref,
        ret_ty: Type,
    ) Zcu.SemaError!void {
        const ip = &self.zcu.intern_pool;
        const nav_obj = ip.getNav(orig_nav);
        const callee_name = nav_obj.name.toSlice(ip);
        const fqn = nav_obj.fqn.toSlice(ip);

        if (nav_obj.resolved) |r| {
            if (r.is_extern_decl or nav_obj.getExtern(ip) != null) {
                return self.fail("zest.core.untrusted_call: extern/FFI call '{s}' is forbidden in Core Zest", .{callee_name});
            }
        }
        const callee_file = self.zcu.fileByIndex(self.zcu.navFileScopeIndex(orig_nav));
        const is_std = callee_file.mod == self.zcu.std_mod;
        if (!callee_file.isZest()) {
            if (callee_file.mod != null and !is_std) {
                return self.fail("zest.core.untrusted_call: cannot call non-Core-Zest function '{s}' from Core Zest module", .{callee_name});
            }
            if (is_std) {
                if (std.mem.startsWith(u8, fqn, "posix.") or
                    std.mem.startsWith(u8, fqn, "os.") or
                    std.mem.startsWith(u8, fqn, "c."))
                {
                    return self.fail("zest.core.untrusted_call: low-level std call '{s}' is forbidden in Core Zest", .{fqn});
                }

                if (isUringMethod(fqn, callee_name, "spawnDetached")) {
                    return self.fail("zest.core.untrusted_call: std.zest.Uring.spawnDetached is forbidden in Core Zest (use structured spawn, spawnSized, spawnBudgeted, or spawnGroupSized)", .{});
                }

                // Prevent Core Zest code from forging arbitrary PhysicalStorageBuffer64
                // pointers or stripping constness via `GlobalSlice.init` / `ConstGlobalSlice.init`.
                if ((ZestCommon.fqnMatchesPrefix(fqn, "zest.gpu.kernel.GlobalSlice(") or
                    ZestCommon.fqnMatchesPrefix(fqn, "zest.gpu.kernel.ConstGlobalSlice(") or
                    ZestCommon.fqnMatchesPrefix(fqn, "zest.gpu.GlobalSlice(") or
                    ZestCommon.fqnMatchesPrefix(fqn, "zest.gpu.ConstGlobalSlice(")) and
                    std.mem.eql(u8, callee_name, "init"))
                {
                    return self.fail("zest.core.untrusted_call: '{s}' is forbidden in Core Zest (obtain GPU global slices from PushRoot.field)", .{fqn});
                }

                // Prevent `std.zest.pod.readStruct` / `writeStruct` from synthesizing or
                // inspecting `GlobalSlice` / `ConstGlobalSlice` bytes inside Core Zest.
                // Check both unwrapped `ret_ty` and every runtime argument type so comptime
                // parameter erasure cannot shift indices.
                if (ZestCommon.fqnMatchesPrefix(fqn, "zest.pod.") and
                    (std.mem.eql(u8, callee_name, "readStruct") or
                        std.mem.eql(u8, callee_name, "writeStruct")))
                {
                    if (try ZestCommon.typeContainsGpuGlobalSlice(ret_ty, self.zcu)) {
                        return self.fail("zest.core.untrusted_call: '{s}' cannot construct GPU GlobalSlice capabilities", .{fqn});
                    }
                    for (arg_refs) |aref| {
                        const aty = self.air.typeOf(aref, ip);
                        if (try ZestCommon.typeContainsGpuGlobalSlice(aty, self.zcu)) {
                            return self.fail("zest.core.untrusted_call: '{s}' cannot inspect GPU GlobalSlice capabilities", .{fqn});
                        }
                    }
                }

                if (isZestReplaceCall(true, fqn, callee_name) and arg_refs.len >= 2) {
                    const a0_ty = self.air.typeOf(arg_refs[0], ip);
                    if (ZestCommon.isPoisonOrNone(a0_ty) or a0_ty.zigTypeTag(self.zcu) != .pointer or a0_ty.ptrInfo(self.zcu).flags.is_const) {
                        return self.fail("zest.core.const_interior_mut: std.zest.replace requires a mutable pointer '*T'", .{});
                    }
                    const elem_ty = a0_ty.childType(self.zcu);
                    const eu = classifyType(elem_ty, self.zcu);
                    if (eu != .value and !(eu == .owner and isContainerSafeOwnerType(elem_ty, self.zcu))) {
                        return self.fail("zest.core.unsupported_op: std.zest.replace is only allowed on Value or movable Owner types, got '{f}'", .{elem_ty.fmt(self.zcu)});
                    }
                }

                // `std.zest.deinitOwned` only destroys movable heap-owner containers/Boxes
                // and aggregates thereof; calling it on non-container-safe owners (`Future`,
                // `TaskGroup`, `Io.Group`, `Mutex`, `Channel`, `SimIo`) would compile to a
                // no-op while Core Zest marked the handle destroyed.
                if (ZestCommon.fqnMatchesPrefix(fqn, "zest.") and std.mem.eql(u8, callee_name, "deinitOwned") and arg_refs.len >= 1) {
                    const a0_ty = self.air.typeOf(arg_refs[0], ip);
                    if (ZestCommon.isPoisonOrNone(a0_ty) or a0_ty.zigTypeTag(self.zcu) != .pointer or a0_ty.ptrInfo(self.zcu).flags.is_const) {
                        return self.fail("zest.core.const_interior_mut: std.zest.deinitOwned requires a mutable pointer '*T'", .{});
                    }
                    const elem_ty = a0_ty.childType(self.zcu);
                    const eu = classifyType(elem_ty, self.zcu);
                    if (eu != .value and !(eu == .owner and isContainerSafeOwnerType(elem_ty, self.zcu))) {
                        return self.fail("zest.core.unsupported_op: std.zest.deinitOwned is only allowed on Value or movable heap Owner types, got '{f}'", .{elem_ty.fmt(self.zcu)});
                    }
                }

                if (!isSafeStdHeapCall(fqn, callee_name)) {
                    return self.fail("zest.core.raw_alloc: raw heap call '{s}' is forbidden in Core Zest (use std.zest.Box, std.zest.OwnedSlice, std.ArrayList, std.zest.Pool, or ArenaAllocator)", .{fqn});
                }

                if (isStdZestArenaMethodFqn(fqn)) {
                    if (std.mem.eql(u8, callee_name, "allocator")) {
                        return self.fail("zest.core.raw_alloc: std.zest.Arena.allocator() is forbidden in Core Zest (use create/alloc/dupe/dupeZ/allocBytes for scope-bound borrows)", .{});
                    }
                    if (isStdZestArenaAllocCall(is_std, fqn, callee_name)) {
                        const ret_u_ptr = ZestCommon.unwrapOptAndErr(ret_ty, self.zcu);
                        if (!ZestCommon.isPoisonOrNone(ret_u_ptr) and ret_u_ptr.zigTypeTag(self.zcu) == .pointer) {
                            const elem_ty = ret_u_ptr.childType(self.zcu);
                            if (classifyType(elem_ty, self.zcu) != .value) {
                                return self.fail("zest.core.type_wall: std.zest.Arena.{s} requires a Value element type, got '{f}'", .{ callee_name, elem_ty.fmt(self.zcu) });
                            }
                        }
                    }
                }

                const is_safe_zest_owner_alloc_fn =
                    (ZestCommon.fqnMatchesPrefix(fqn, "zest.OwnedSlice(") and
                        (std.mem.eql(u8, callee_name, "dupe") or
                            std.mem.eql(u8, callee_name, "dupeZ") or
                            std.mem.eql(u8, callee_name, "fromArrayList"))) or
                    (ZestCommon.fqnMatchesPrefix(fqn, "zest.Box(") and
                        (std.mem.eql(u8, callee_name, "init") or std.mem.eql(u8, callee_name, "clone"))) or
                    (ZestCommon.fqnMatchesPrefix(fqn, "zest.Rc(") and
                        (std.mem.eql(u8, callee_name, "init") or std.mem.eql(u8, callee_name, "clone")));

                // Enforce strict method allowlists on Owner-element OwnedSlice / ArrayList /
                // HashMap / ArrayHashMap / Box / Rc constructors and methods (fail closed on any
                // unrecognized stdlib method so future/obscure helpers cannot bypass affinity).
                const ret_unwrapped_for_policy = ZestCommon.unwrapOptAndErr(ret_ty, self.zcu);
                if (ZestCommon.isStdZestBox(ret_unwrapped_for_policy, self.zcu) and
                    ZestCommon.fqnMatchesPrefix(fqn, "zest.Box(") and
                    std.mem.eql(u8, callee_name, "init") and
                    arg_refs.len >= 2)
                {
                    if (extractBoxChildType(ret_unwrapped_for_policy, self.zcu)) |box_child| {
                        if (self.zcu.isInterfaceType(box_child)) {
                            const val_ty = self.air.typeOf(arg_refs[1], ip);
                            const vu = classifyType(val_ty, self.zcu);
                            const ok = (vu == .value or (vu == .owner and isBoxInterfaceSafeOwnerType(val_ty, self.zcu))) and
                                !ZestCommon.typeCanContainScope(val_ty, self.zcu, 0);
                            if (!ok) {
                                return self.fail("zest.core.type_wall: std.zest.Box({f}).init cannot box borrowed/non-movable type '{f}' ({s})", .{
                                    box_child.fmt(self.zcu),
                                    val_ty.fmt(self.zcu),
                                    universeDisplayName(vu),
                                });
                            }
                        }
                    }
                }
                if (ZestCommon.isStdZestBox(ret_unwrapped_for_policy, self.zcu) and
                    ZestCommon.fqnMatchesPrefix(fqn, "zest.Box(") and
                    std.mem.eql(u8, callee_name, "fromBox") and
                    arg_refs.len >= 1)
                {
                    if (extractBoxChildType(ret_unwrapped_for_policy, self.zcu)) |box_child| {
                        if (self.zcu.isInterfaceType(box_child)) {
                            const src_box_ty = self.air.typeOf(arg_refs[0], ip);
                            const concrete_ty = extractBoxChildType(src_box_ty, self.zcu) orelse src_box_ty;
                            const vu = classifyType(concrete_ty, self.zcu);
                            const ok = (vu == .value or (vu == .owner and isBoxInterfaceSafeOwnerType(concrete_ty, self.zcu))) and
                                !ZestCommon.typeCanContainScope(concrete_ty, self.zcu, 0);
                            if (!ok) {
                                return self.fail("zest.core.type_wall: std.zest.Box({f}).fromBox cannot box borrowed/non-movable type '{f}' ({s})", .{
                                    box_child.fmt(self.zcu),
                                    concrete_ty.fmt(self.zcu),
                                    universeDisplayName(vu),
                                });
                            }
                        }
                    }
                }
                if (ZestCommon.isStdZestRc(ret_unwrapped_for_policy, self.zcu) and
                    ZestCommon.fqnMatchesPrefix(fqn, "zest.Rc(") and
                    std.mem.eql(u8, callee_name, "init") and
                    arg_refs.len >= 2)
                {
                    if (extractRcChildType(ret_unwrapped_for_policy, self.zcu)) |rc_child| {
                        if (self.zcu.isInterfaceType(rc_child)) {
                            const val_ty = self.air.typeOf(arg_refs[1], ip);
                            const vu = classifyType(val_ty, self.zcu);
                            const ok = (vu == .value or (vu == .owner and isBoxInterfaceSafeOwnerType(val_ty, self.zcu))) and
                                !ZestCommon.typeCanContainScope(val_ty, self.zcu, 0);
                            if (!ok) {
                                return self.fail("zest.core.type_wall: std.zest.Rc({f}).init cannot wrap borrowed/non-movable type '{f}' ({s})", .{
                                    rc_child.fmt(self.zcu),
                                    val_ty.fmt(self.zcu),
                                    universeDisplayName(vu),
                                });
                            }
                        }
                    }
                }
                if (ZestCommon.isStdZestRc(ret_unwrapped_for_policy, self.zcu) and
                    ZestCommon.fqnOuterMatchesPrefix(fqn, "zest.Rc(") and
                    std.mem.eql(u8, callee_name, "fromRc") and
                    arg_refs.len >= 1)
                {
                    if (extractRcChildType(ret_unwrapped_for_policy, self.zcu)) |rc_child| {
                        if (self.zcu.isInterfaceType(rc_child)) {
                            const src_rc_ty = self.air.typeOf(arg_refs[0], ip);
                            const concrete_ty = extractRcChildType(src_rc_ty, self.zcu) orelse src_rc_ty;
                            const vu = classifyType(concrete_ty, self.zcu);
                            const ok = (vu == .value or (vu == .owner and isBoxInterfaceSafeOwnerType(concrete_ty, self.zcu))) and
                                !ZestCommon.typeCanContainScope(concrete_ty, self.zcu, 0);
                            if (!ok) {
                                return self.fail("zest.core.type_wall: std.zest.Rc({f}).fromRc cannot wrap borrowed/non-movable type '{f}' ({s})", .{
                                    rc_child.fmt(self.zcu),
                                    concrete_ty.fmt(self.zcu),
                                    universeDisplayName(vu),
                                });
                            }
                        }
                    }
                }
                if (ZestCommon.isStdZestWeak(ret_unwrapped_for_policy, self.zcu) and
                    ZestCommon.fqnOuterMatchesPrefix(fqn, "zest.Weak(") and
                    std.mem.eql(u8, callee_name, "fromWeak") and
                    arg_refs.len >= 1)
                {
                    if (extractWeakChildType(ret_unwrapped_for_policy, self.zcu)) |weak_child| {
                        if (self.zcu.isInterfaceType(weak_child)) {
                            const src_weak_ty = self.air.typeOf(arg_refs[0], ip);
                            const concrete_ty = extractWeakChildType(src_weak_ty, self.zcu) orelse src_weak_ty;
                            const vu = classifyType(concrete_ty, self.zcu);
                            const ok = (vu == .value or (vu == .owner and isBoxInterfaceSafeOwnerType(concrete_ty, self.zcu))) and
                                !ZestCommon.typeCanContainScope(concrete_ty, self.zcu, 0);
                            if (!ok) {
                                return self.fail("zest.core.type_wall: std.zest.Weak({f}).fromWeak cannot wrap borrowed/non-movable type '{f}' ({s})", .{
                                    weak_child.fmt(self.zcu),
                                    concrete_ty.fmt(self.zcu),
                                    universeDisplayName(vu),
                                });
                            }
                        }
                    }
                }
                if (ZestCommon.isStdZestOwnedSlice(ret_unwrapped_for_policy, self.zcu) and
                    containerHasOwnerElements(ret_unwrapped_for_policy, self.zcu) and
                    ZestCommon.fqnMatchesPrefix(fqn, "zest.OwnedSlice("))
                {
                    if (std.mem.eql(u8, callee_name, "dupe") or std.mem.eql(u8, callee_name, "dupeZ")) {
                        return self.fail("zest.core.use_after_move: OwnedSlice.{s} cannot shallow-copy affine Owner elements in '{f}'", .{ callee_name, ret_unwrapped_for_policy.fmt(self.zcu) });
                    }
                    if (std.mem.eql(u8, callee_name, "init")) {
                        const elem = extractOwnedSliceElemType(ret_unwrapped_for_policy, self.zcu);
                        if (elem == null or elem.?.zigTypeTag(self.zcu) != .optional) {
                            return self.fail("zest.core.unsupported_op: OwnedSlice.init cannot allocate uninitialized Owner slots in '{f}' (use OwnedSlice(?T).init or OwnedSlice(T).fromArrayList)", .{ret_unwrapped_for_policy.fmt(self.zcu)});
                        }
                    } else if (!std.mem.eql(u8, callee_name, "fromArrayList")) {
                        return self.fail("zest.core.unsupported_op: OwnedSlice.{s} is not allowed on Owner-element OwnedSlice '{f}'", .{ callee_name, ret_unwrapped_for_policy.fmt(self.zcu) });
                    }
                }
                if (ZestCommon.isStdZestSlotMap(ret_unwrapped_for_policy, self.zcu) and
                    containerHasOwnerElements(ret_unwrapped_for_policy, self.zcu) and
                    isSlotMapMethodFqn(fqn))
                {
                    if (!std.mem.eql(u8, callee_name, "init")) {
                        return self.fail("zest.core.unsupported_op: SlotMap.{s} is not allowed on Owner-element SlotMap '{f}'", .{ callee_name, ret_unwrapped_for_policy.fmt(self.zcu) });
                    }
                }
                if (ZestCommon.isArrayListStruct(ret_unwrapped_for_policy, self.zcu) and
                    containerHasOwnerElements(ret_unwrapped_for_policy, self.zcu) and
                    (ZestCommon.fqnMatchesPrefix(fqn, "array_list.Aligned(") or ZestCommon.fqnMatchesPrefix(fqn, "array_list.AlignedManaged(")))
                {
                    if (std.mem.eql(u8, callee_name, "clone")) {
                        return self.fail("zest.core.use_after_move: ArrayList.clone cannot shallow-copy affine Owner elements in '{f}'", .{ret_unwrapped_for_policy.fmt(self.zcu)});
                    }
                    if (!std.mem.eql(u8, callee_name, "initCapacity")) {
                        return self.fail("zest.core.unsupported_op: ArrayList.{s} is forbidden on Owner-element ArrayList '{f}'", .{ callee_name, ret_unwrapped_for_policy.fmt(self.zcu) });
                    }
                }
                if (ZestCommon.isHashMapStruct(ret_unwrapped_for_policy, self.zcu) and
                    containerHasOwnerElements(ret_unwrapped_for_policy, self.zcu) and
                    (ZestCommon.fqnMatchesPrefix(fqn, "hash_map.") or ZestCommon.fqnMatchesPrefix(fqn, "array_hash_map.")))
                {
                    if (std.mem.eql(u8, callee_name, "init") or
                        std.mem.eql(u8, callee_name, "clone") or
                        std.mem.eql(u8, callee_name, "cloneWithAllocator") or
                        std.mem.eql(u8, callee_name, "cloneContext") or
                        std.mem.eql(u8, callee_name, "cloneWithContext") or
                        std.mem.eql(u8, callee_name, "cloneWithAllocatorAndContext"))
                    {
                        return self.fail("zest.core.use_after_move: HashMap.{s} cannot shallow-copy affine Owner values in '{f}'", .{ callee_name, ret_unwrapped_for_policy.fmt(self.zcu) });
                    }
                    return self.fail("zest.core.unsupported_op: HashMap.{s} is forbidden on Owner-value HashMap '{f}' (initialize with '.empty')", .{ callee_name, ret_unwrapped_for_policy.fmt(self.zcu) });
                }

                var is_raw_alloc = false;
                var recv_is_direct_owner = false;
                if (arg_refs.len >= 1) {
                    const recv_ty = ZestCommon.unwrapOptAndErr(self.air.typeOf(arg_refs[0], ip), self.zcu);
                    const recv_base = if (!ZestCommon.isPoisonOrNone(recv_ty) and recv_ty.zigTypeTag(self.zcu) == .pointer)
                        recv_ty.childType(self.zcu)
                    else
                        recv_ty;
                    recv_is_direct_owner = isDirectHeapOwnerType(recv_base, self.zcu);
                    if (ZestCommon.isStdZestBox(recv_base, self.zcu) and
                        containerHasOwnerElements(recv_base, self.zcu) and
                        ZestCommon.fqnMatchesPrefix(fqn, "zest.Box("))
                    {
                        if (std.mem.eql(u8, callee_name, "clone")) {
                            return self.fail("zest.core.use_after_move: Box.clone cannot shallow-copy affine Owner payload in '{f}'", .{recv_base.fmt(self.zcu)});
                        }
                        if (!std.mem.eql(u8, callee_name, "deinit") and
                            !std.mem.eql(u8, callee_name, "get") and
                            !std.mem.eql(u8, callee_name, "getMut") and
                            !std.mem.eql(u8, callee_name, "intoInner") and
                            !std.mem.eql(u8, callee_name, "replace") and
                            !std.mem.eql(u8, callee_name, "fromBox"))
                        {
                            return self.fail("zest.core.unsupported_op: Box.{s} is not allowed on Owner-payload Box '{f}'", .{ callee_name, recv_base.fmt(self.zcu) });
                        }
                    }
                    if (ZestCommon.isStdZestRc(recv_base, self.zcu) and
                        containerHasOwnerElements(recv_base, self.zcu) and
                        ZestCommon.fqnOuterMatchesPrefix(fqn, "zest.Rc("))
                    {
                        if (!std.mem.eql(u8, callee_name, "deinit") and
                            !std.mem.eql(u8, callee_name, "clone") and
                            !std.mem.eql(u8, callee_name, "downgrade") and
                            !std.mem.eql(u8, callee_name, "get") and
                            !std.mem.eql(u8, callee_name, "getMut") and
                            !std.mem.eql(u8, callee_name, "strongCount") and
                            !std.mem.eql(u8, callee_name, "weakCount") and
                            !std.mem.eql(u8, callee_name, "identity") and
                            !std.mem.eql(u8, callee_name, "fromRc") and
                            !std.mem.eql(u8, callee_name, "upcast"))
                        {
                            return self.fail("zest.core.unsupported_op: Rc.{s} is not allowed on Owner-payload Rc '{f}'", .{ callee_name, recv_base.fmt(self.zcu) });
                        }
                    }
                    if (ZestCommon.isStdZestWeak(recv_base, self.zcu) and
                        containerHasOwnerElements(recv_base, self.zcu) and
                        ZestCommon.fqnOuterMatchesPrefix(fqn, "zest.Weak("))
                    {
                        if (!std.mem.eql(u8, callee_name, "deinit") and
                            !std.mem.eql(u8, callee_name, "clone") and
                            !std.mem.eql(u8, callee_name, "upgrade") and
                            !std.mem.eql(u8, callee_name, "isAlive") and
                            !std.mem.eql(u8, callee_name, "strongCount") and
                            !std.mem.eql(u8, callee_name, "weakCount") and
                            !std.mem.eql(u8, callee_name, "identity") and
                            !std.mem.eql(u8, callee_name, "fromWeak") and
                            !std.mem.eql(u8, callee_name, "upcast"))
                        {
                            return self.fail("zest.core.unsupported_op: Weak.{s} is not allowed on Owner-payload Weak '{f}'", .{ callee_name, recv_base.fmt(self.zcu) });
                        }
                    }
                    if (ZestCommon.isStdZestRefCell(recv_base, self.zcu) and
                        containerHasOwnerElements(recv_base, self.zcu) and
                        ZestCommon.fqnOuterMatchesPrefix(fqn, "zest.RefCell("))
                    {
                        if (!std.mem.eql(u8, callee_name, "deinit") and
                            !std.mem.eql(u8, callee_name, "borrow") and
                            !std.mem.eql(u8, callee_name, "tryBorrow") and
                            !std.mem.eql(u8, callee_name, "borrowMut") and
                            !std.mem.eql(u8, callee_name, "tryBorrowMut"))
                        {
                            return self.fail("zest.core.unsupported_op: RefCell.{s} is not allowed on Owner-payload RefCell '{f}'", .{ callee_name, recv_base.fmt(self.zcu) });
                        }
                    }
                    if (ZestCommon.isStdZestRefCellGuard(recv_base, self.zcu) and
                        containerHasOwnerElements(recv_base, self.zcu) and
                        ZestCommon.fqnOuterMatchesPrefix(fqn, "zest.RefCell("))
                    {
                        if (!std.mem.eql(u8, callee_name, "deinit") and
                            !std.mem.eql(u8, callee_name, "get") and
                            !std.mem.eql(u8, callee_name, "getConst"))
                        {
                            return self.fail("zest.core.unsupported_op: RefCell guard '{s}' is not allowed on Owner-payload '{f}'", .{ callee_name, recv_base.fmt(self.zcu) });
                        }
                    }
                    if (ZestCommon.isStdZestOwnedSlice(recv_base, self.zcu) and
                        containerHasOwnerElements(recv_base, self.zcu) and
                        ZestCommon.fqnMatchesPrefix(fqn, "zest.OwnedSlice("))
                    {
                        if (!std.mem.eql(u8, callee_name, "deinit") and
                            !std.mem.eql(u8, callee_name, "slice") and
                            !std.mem.eql(u8, callee_name, "constSlice") and
                            !std.mem.eql(u8, callee_name, "len") and
                            !std.mem.eql(u8, callee_name, "isEmpty") and
                            !std.mem.eql(u8, callee_name, "swap"))
                        {
                            return self.fail("zest.core.unsupported_op: OwnedSlice.{s} is not allowed on Owner-element OwnedSlice '{f}'", .{ callee_name, recv_base.fmt(self.zcu) });
                        }
                    }
                    if (ZestCommon.isStdZestSlotMap(recv_base, self.zcu) and
                        containerHasOwnerElements(recv_base, self.zcu) and
                        isSlotMapMethodFqn(fqn))
                    {
                        const is_allowed_owner_slot_map_method =
                            std.mem.eql(u8, callee_name, "deinit") or
                            std.mem.eql(u8, callee_name, "insert") or
                            std.mem.eql(u8, callee_name, "remove") or
                            std.mem.eql(u8, callee_name, "contains") or
                            std.mem.eql(u8, callee_name, "count") or
                            std.mem.eql(u8, callee_name, "get") or
                            std.mem.eql(u8, callee_name, "getMut") or
                            std.mem.eql(u8, callee_name, "getTwoMut") or
                            std.mem.eql(u8, callee_name, "swap") or
                            std.mem.eql(u8, callee_name, "clearRetainingCapacity") or
                            std.mem.eql(u8, callee_name, "nextHandle");
                        if (!is_allowed_owner_slot_map_method) {
                            return self.fail("zest.core.unsupported_op: SlotMap.{s} is not allowed on Owner-element SlotMap '{f}'", .{ callee_name, recv_base.fmt(self.zcu) });
                        }
                    }
                    if (ZestCommon.isArrayListStruct(recv_base, self.zcu) and
                        containerHasOwnerElements(recv_base, self.zcu) and
                        (ZestCommon.fqnMatchesPrefix(fqn, "array_list.Aligned(") or ZestCommon.fqnMatchesPrefix(fqn, "array_list.AlignedManaged(")))
                    {
                        const is_allowed_owner_list_method =
                            std.mem.eql(u8, callee_name, "ensureTotalCapacity") or
                            std.mem.eql(u8, callee_name, "ensureTotalCapacityPrecise") or
                            std.mem.eql(u8, callee_name, "ensureUnusedCapacity") or
                            std.mem.eql(u8, callee_name, "append") or
                            std.mem.eql(u8, callee_name, "appendAssumeCapacity") or
                            std.mem.eql(u8, callee_name, "appendBounded") or
                            std.mem.eql(u8, callee_name, "insert") or
                            std.mem.eql(u8, callee_name, "insertAssumeCapacity") or
                            std.mem.eql(u8, callee_name, "insertBounded") or
                            std.mem.eql(u8, callee_name, "pop") or
                            std.mem.eql(u8, callee_name, "swapRemove") or
                            std.mem.eql(u8, callee_name, "orderedRemove") or
                            std.mem.eql(u8, callee_name, "lastPtr");
                        if (!is_allowed_owner_list_method) {
                            if (std.mem.eql(u8, callee_name, "deinit") or
                                std.mem.eql(u8, callee_name, "clearAndFree") or
                                std.mem.eql(u8, callee_name, "clearRetainingCapacity") or
                                std.mem.eql(u8, callee_name, "shrinkAndFree") or
                                std.mem.eql(u8, callee_name, "shrinkAndFreePrecise") or
                                std.mem.eql(u8, callee_name, "shrinkRetainingCapacity") or
                                std.mem.eql(u8, callee_name, "orderedRemoveMany"))
                            {
                                return self.fail("zest.core.leak: '{s}' on Owner-element ArrayList '{f}' would leak owned elements (use std.zest.deinitOwnedList / std.zest.clearOwnedList)", .{ callee_name, recv_base.fmt(self.zcu) });
                            }
                            if (std.mem.eql(u8, callee_name, "clone") or
                                std.mem.eql(u8, callee_name, "appendSlice") or
                                std.mem.eql(u8, callee_name, "appendSliceAssumeCapacity") or
                                std.mem.eql(u8, callee_name, "appendSliceBounded") or
                                std.mem.eql(u8, callee_name, "appendUnalignedSlice") or
                                std.mem.eql(u8, callee_name, "appendUnalignedSliceAssumeCapacity") or
                                std.mem.eql(u8, callee_name, "appendUnalignedSliceBounded") or
                                std.mem.eql(u8, callee_name, "appendNTimes") or
                                std.mem.eql(u8, callee_name, "appendNTimesAssumeCapacity") or
                                std.mem.eql(u8, callee_name, "appendNTimesBounded") or
                                std.mem.eql(u8, callee_name, "insertSlice") or
                                std.mem.eql(u8, callee_name, "insertSliceAssumeCapacity") or
                                std.mem.eql(u8, callee_name, "insertSliceBounded") or
                                std.mem.eql(u8, callee_name, "replaceRange") or
                                std.mem.eql(u8, callee_name, "replaceRangeAssumeCapacity") or
                                std.mem.eql(u8, callee_name, "replaceRangeBounded") or
                                std.mem.eql(u8, callee_name, "getLast") or
                                std.mem.eql(u8, callee_name, "getLastOrNull") or
                                std.mem.eql(u8, callee_name, "last"))
                            {
                                return self.fail("zest.core.use_after_move: '{s}' on Owner-element ArrayList '{f}' would shallow-copy or clobber affine Owners (use 'lastPtr' to borrow or 'pop'/'swapRemove'/'orderedRemove' to move out)", .{ callee_name, recv_base.fmt(self.zcu) });
                            }
                            return self.fail("zest.core.unsupported_op: '{s}' is forbidden on Owner-element ArrayList '{f}' (may expose uninitialized slots or bypass affine ownership)", .{ callee_name, recv_base.fmt(self.zcu) });
                        }
                    }
                    if (ZestCommon.isHashMapStruct(recv_base, self.zcu) and
                        containerHasOwnerElements(recv_base, self.zcu) and
                        (ZestCommon.fqnMatchesPrefix(fqn, "hash_map.") or ZestCommon.fqnMatchesPrefix(fqn, "array_hash_map.")))
                    {
                        const is_allowed_owner_map_method =
                            std.mem.eql(u8, callee_name, "count") or
                            std.mem.eql(u8, callee_name, "capacity") or
                            std.mem.eql(u8, callee_name, "contains") or
                            std.mem.eql(u8, callee_name, "containsContext") or
                            std.mem.eql(u8, callee_name, "containsAdapted") or
                            std.mem.eql(u8, callee_name, "getIndex") or
                            std.mem.eql(u8, callee_name, "getIndexContext") or
                            std.mem.eql(u8, callee_name, "getIndexAdapted") or
                            std.mem.eql(u8, callee_name, "getKey") or
                            std.mem.eql(u8, callee_name, "getKeyContext") or
                            std.mem.eql(u8, callee_name, "getKeyAdapted") or
                            std.mem.eql(u8, callee_name, "keys") or
                            std.mem.eql(u8, callee_name, "keyIterator") or
                            std.mem.eql(u8, callee_name, "getKeyPtr") or
                            std.mem.eql(u8, callee_name, "getKeyPtrContext") or
                            std.mem.eql(u8, callee_name, "getKeyPtrAdapted") or
                            std.mem.eql(u8, callee_name, "ensureTotalCapacity") or
                            std.mem.eql(u8, callee_name, "ensureTotalCapacityContext") or
                            std.mem.eql(u8, callee_name, "ensureUnusedCapacity") or
                            std.mem.eql(u8, callee_name, "ensureUnusedCapacityContext") or
                            std.mem.eql(u8, callee_name, "lockPointers") or
                            std.mem.eql(u8, callee_name, "unlockPointers") or
                            std.mem.eql(u8, callee_name, "getPtr") or
                            std.mem.eql(u8, callee_name, "getPtrContext") or
                            std.mem.eql(u8, callee_name, "getPtrAdapted") or
                            std.mem.eql(u8, callee_name, "getEntry") or
                            std.mem.eql(u8, callee_name, "getEntryContext") or
                            std.mem.eql(u8, callee_name, "getEntryAdapted") or
                            std.mem.eql(u8, callee_name, "values") or
                            std.mem.eql(u8, callee_name, "valueIterator") or
                            std.mem.eql(u8, callee_name, "iterator") or
                            std.mem.eql(u8, callee_name, "putNoClobber") or
                            std.mem.eql(u8, callee_name, "putNoClobberContext") or
                            std.mem.eql(u8, callee_name, "putNoClobberAssumeCapacity") or
                            std.mem.eql(u8, callee_name, "putNoClobberAssumeCapacityContext") or
                            std.mem.eql(u8, callee_name, "fetchPut") or
                            std.mem.eql(u8, callee_name, "fetchPutContext") or
                            std.mem.eql(u8, callee_name, "fetchPutAssumeCapacity") or
                            std.mem.eql(u8, callee_name, "fetchPutAssumeCapacityContext") or
                            std.mem.eql(u8, callee_name, "fetchPutAdapted") or
                            std.mem.eql(u8, callee_name, "fetchRemove") or
                            std.mem.eql(u8, callee_name, "fetchRemoveContext") or
                            std.mem.eql(u8, callee_name, "fetchRemoveAdapted") or
                            std.mem.eql(u8, callee_name, "fetchSwapRemove") or
                            std.mem.eql(u8, callee_name, "fetchSwapRemoveContext") or
                            std.mem.eql(u8, callee_name, "fetchSwapRemoveAdapted") or
                            std.mem.eql(u8, callee_name, "fetchSwapRemoveAt") or
                            std.mem.eql(u8, callee_name, "fetchOrderedRemove") or
                            std.mem.eql(u8, callee_name, "fetchOrderedRemoveContext") or
                            std.mem.eql(u8, callee_name, "fetchOrderedRemoveAdapted") or
                            std.mem.eql(u8, callee_name, "fetchOrderedRemoveAt") or
                            std.mem.eql(u8, callee_name, "pop");
                        if (!is_allowed_owner_map_method) {
                            if (std.mem.eql(u8, callee_name, "deinit") or
                                std.mem.eql(u8, callee_name, "clearAndFree") or
                                std.mem.eql(u8, callee_name, "clearRetainingCapacity") or
                                std.mem.eql(u8, callee_name, "reinit") or
                                std.mem.eql(u8, callee_name, "shrinkAndFree") or
                                std.mem.eql(u8, callee_name, "shrinkAndFreeContext") or
                                std.mem.eql(u8, callee_name, "shrinkRetainingCapacity") or
                                std.mem.eql(u8, callee_name, "shrinkRetainingCapacityContext") or
                                std.mem.eql(u8, callee_name, "remove") or
                                std.mem.eql(u8, callee_name, "removeContext") or
                                std.mem.eql(u8, callee_name, "removeAdapted") or
                                std.mem.eql(u8, callee_name, "removeByPtr") or
                                std.mem.eql(u8, callee_name, "swapRemove") or
                                std.mem.eql(u8, callee_name, "swapRemoveContext") or
                                std.mem.eql(u8, callee_name, "swapRemoveAdapted") or
                                std.mem.eql(u8, callee_name, "swapRemoveContextAdapted") or
                                std.mem.eql(u8, callee_name, "swapRemoveAt") or
                                std.mem.eql(u8, callee_name, "swapRemoveAtContext") or
                                std.mem.eql(u8, callee_name, "orderedRemove") or
                                std.mem.eql(u8, callee_name, "orderedRemoveContext") or
                                std.mem.eql(u8, callee_name, "orderedRemoveAdapted") or
                                std.mem.eql(u8, callee_name, "orderedRemoveContextAdapted") or
                                std.mem.eql(u8, callee_name, "orderedRemoveAt") or
                                std.mem.eql(u8, callee_name, "orderedRemoveAtContext") or
                                std.mem.eql(u8, callee_name, "orderedRemoveAtMany") or
                                std.mem.eql(u8, callee_name, "orderedRemoveAtManyContext") or
                                std.mem.eql(u8, callee_name, "put") or
                                std.mem.eql(u8, callee_name, "putContext") or
                                std.mem.eql(u8, callee_name, "putAssumeCapacity") or
                                std.mem.eql(u8, callee_name, "putAssumeCapacityContext") or
                                std.mem.eql(u8, callee_name, "getOrPutValue") or
                                std.mem.eql(u8, callee_name, "getOrPutValueContext"))
                            {
                                return self.fail("zest.core.leak: '{s}' on Owner-value HashMap '{f}' would leak owned values (use std.zest.deinitOwnedMap, 'putNoClobber', 'fetchPut', 'fetchRemove', 'fetchSwapRemove', or 'fetchOrderedRemove')", .{ callee_name, recv_base.fmt(self.zcu) });
                            }
                            if (std.mem.eql(u8, callee_name, "clone") or
                                std.mem.eql(u8, callee_name, "cloneWithAllocator") or
                                std.mem.eql(u8, callee_name, "cloneContext") or
                                std.mem.eql(u8, callee_name, "cloneWithContext") or
                                std.mem.eql(u8, callee_name, "cloneWithAllocatorAndContext") or
                                std.mem.eql(u8, callee_name, "get") or
                                std.mem.eql(u8, callee_name, "getContext") or
                                std.mem.eql(u8, callee_name, "getAdapted"))
                            {
                                return self.fail("zest.core.use_after_move: '{s}' on Owner-value HashMap '{f}' would shallow-copy affine Owner values (use 'getPtr'/'getEntry' to borrow or 'fetchRemove' to move out)", .{ callee_name, recv_base.fmt(self.zcu) });
                            }
                            return self.fail("zest.core.unsupported_op: '{s}' is forbidden on Owner-value HashMap '{f}' (may expose uninitialized slots or bypass affine ownership)", .{ callee_name, recv_base.fmt(self.zcu) });
                        }
                    }
                    if ((ZestCommon.isStdZestMutex(recv_base, self.zcu, .{ .unwrap_opt_err = false }) and
                        std.mem.eql(u8, callee_name, "withLock")) or
                        (ZestCommon.isStdZestAsyncMutex(recv_base, self.zcu, .{ .unwrap_opt_err = false }) and
                            (std.mem.eql(u8, callee_name, "withLock") or std.mem.eql(u8, callee_name, "withLockUncancelable"))))
                    {
                        const ret_u = classifyType(ret_ty, self.zcu);
                        if (ret_u == .ref or ret_u == .view) {
                            return self.fail("zest.core.mutex_bypass: '{s}' cannot return borrowed reference/view '{f}' that escapes the lock guard", .{ callee_name, ret_ty.fmt(self.zcu) });
                        }
                        for (arg_refs[1..]) |ctx_arg| {
                            const ctx_ty = self.air.typeOf(ctx_arg, ip);
                            if (ZestCommon.typeCanContainScope(ctx_ty, self.zcu, 0)) {
                                return self.fail("zest.core.mutex_bypass: '{s}' context argument '{f}' cannot contain Scope/TaskGroup/Future (would allow spawning lock-guarded data past unlock)", .{ callee_name, ctx_ty.fmt(self.zcu) });
                            }
                        }
                    }
                    if (!is_safe_zest_owner_alloc_fn and ZestCommon.isMemAllocatorType(recv_base, self.zcu) and isRawAllocatorMethodName(callee_name)) {
                        is_raw_alloc = true;
                    } else if ((ZestCommon.isArrayListStruct(recv_base, self.zcu) or ZestCommon.fqnMatchesPrefix(fqn, "array_list.Aligned")) and
                        (std.mem.eql(u8, callee_name, "toOwnedSlice") or
                            std.mem.eql(u8, callee_name, "toOwnedSliceSentinel") or
                            std.mem.eql(u8, callee_name, "toOwnedSliceAssert") or
                            std.mem.eql(u8, callee_name, "toOwnedSliceSentinelAssert")))
                    {
                        is_raw_alloc = true;
                    } else if ((ZestCommon.isMultiArrayListStruct(recv_base, self.zcu) or ZestCommon.fqnMatchesPrefix(fqn, "multi_array_list.MultiArrayList(")) and
                        (std.mem.eql(u8, callee_name, "toOwnedSlice") or
                            std.mem.eql(u8, callee_name, "toOwnedSliceSentinel")))
                    {
                        is_raw_alloc = true;
                    } else if ((ZestCommon.isIoWriterAllocatingType(recv_base, self.zcu) or ZestCommon.fqnMatchesPrefix(fqn, "Io.Writer.Allocating.")) and
                        (std.mem.eql(u8, callee_name, "toOwnedSlice") or
                            std.mem.eql(u8, callee_name, "toOwnedSliceSentinel")))
                    {
                        is_raw_alloc = true;
                    } else if (((ZestCommon.isArrayListStruct(recv_base, self.zcu) or ZestCommon.fqnMatchesPrefix(fqn, "array_list.Aligned")) and
                        (std.mem.eql(u8, callee_name, "toManaged") or std.mem.eql(u8, callee_name, "moveToUnmanaged"))) or
                        ((ZestCommon.isMultiArrayListSliceStruct(recv_base, self.zcu) or ZestCommon.fqnMatchesPrefix(fqn, "multi_array_list.MultiArrayList(")) and
                            std.mem.eql(u8, callee_name, "toMultiArrayList")))
                    {
                        return self.fail("zest.core.unsupported_op: container ownership conversion '{s}' is forbidden in Core Zest", .{callee_name});
                    } else if ((ZestCommon.isArrayListStruct(recv_base, self.zcu) or ZestCommon.fqnMatchesPrefix(fqn, "array_list.Aligned")) and
                        (std.mem.eql(u8, callee_name, "allocatedSlice") or std.mem.eql(u8, callee_name, "unusedCapacitySlice")))
                    {
                        return self.fail("zest.core.unsupported_op: ArrayList '{s}' exposes uninitialized capacity memory and is forbidden in Core Zest", .{callee_name});
                    } else if ((ZestCommon.isIoWriterAllocatingType(recv_base, self.zcu) or ZestCommon.fqnMatchesPrefix(fqn, "Io.Writer.Allocating.")) and
                        isIoWriterAllocatingUnsafeMethod(callee_name))
                    {
                        return self.fail("zest.core.unsupported_op: std.Io.Writer.Allocating '{s}' breaks initialized-prefix or ownership invariants and is forbidden in Core Zest", .{callee_name});
                    } else if ((ZestCommon.isIoWriterType(recv_base, self.zcu) or (ZestCommon.fqnMatchesPrefix(fqn, "Io.Writer.") and !ZestCommon.fqnMatchesPrefix(fqn, "Io.Writer.Allocating."))) and
                        isIoWriterUnsafeMethod(callee_name))
                    {
                        return self.fail("zest.core.unsupported_op: std.Io.Writer '{s}' exposes uninitialized capacity memory or escapes ownership and is forbidden in Core Zest", .{callee_name});
                    } else if ((ZestCommon.isIoReaderType(recv_base, self.zcu) or ZestCommon.fqnMatchesPrefix(fqn, "Io.Reader.")) and
                        (std.mem.eql(u8, callee_name, "takeStructPointer") or std.mem.eql(u8, callee_name, "peekStructPointer")))
                    {
                        return self.fail("zest.core.unsupported_op: std.Io.Reader '{s}' performs raw struct pointer reinterpretation and is forbidden in Core Zest", .{callee_name});
                    } else if ((ZestCommon.isIoReaderType(recv_base, self.zcu) or ZestCommon.fqnMatchesPrefix(fqn, "Io.Reader.")) and
                        std.mem.eql(u8, callee_name, "defaultRebase"))
                    {
                        return self.fail("zest.core.unsupported_op: std.Io.Reader 'defaultRebase' directly mutates backing buffer memory and is forbidden in Core Zest", .{});
                    }
                }
                if (ZestCommon.isIoWriterAllocatingType(ZestCommon.unwrapOptAndErr(ret_ty, self.zcu), self.zcu) and
                    isIoWriterAllocatingUnsafeMethod(callee_name))
                {
                    return self.fail("zest.core.unsupported_op: std.Io.Writer.Allocating '{s}' breaks ownership invariants and is forbidden in Core Zest", .{callee_name});
                }
                if (!is_raw_alloc and ZestCommon.isArrayListStruct(ret_ty, self.zcu) and
                    (std.mem.eql(u8, callee_name, "fromOwnedSlice") or std.mem.eql(u8, callee_name, "fromOwnedSliceSentinel")))
                {
                    is_raw_alloc = true;
                }
                if (!is_raw_alloc and ZestCommon.isIoWriterAllocatingType(ZestCommon.unwrapOptAndErr(ret_ty, self.zcu), self.zcu) and
                    (std.mem.eql(u8, callee_name, "initOwnedSlice") or std.mem.eql(u8, callee_name, "initOwnedSliceAligned")))
                {
                    is_raw_alloc = true;
                }
                if (!is_raw_alloc and
                    (std.mem.startsWith(u8, fqn, "fmt.") or std.mem.indexOf(u8, fqn, ".fmt.") != null) and
                    (std.mem.eql(u8, callee_name, "allocPrint") or
                        std.mem.eql(u8, callee_name, "allocPrintZ") or
                        std.mem.eql(u8, callee_name, "allocPrintSentinel")))
                {
                    is_raw_alloc = true;
                }
                if (!is_raw_alloc and !recv_is_direct_owner) {
                    const is_zest_or_arena = std.mem.startsWith(u8, fqn, "zest.") or
                        std.mem.indexOf(u8, fqn, ".zest.") != null or
                        std.mem.indexOf(u8, fqn, "ArenaAllocator.") != null;
                    if (!is_zest_or_arena) {
                        const ret_u = classifyType(ret_ty, self.zcu);
                        if (ret_u == .ref or ret_u == .view) {
                            for (arg_refs) |a| {
                                const aty = ZestCommon.unwrapOptAndErr(self.air.typeOf(a, ip), self.zcu);
                                const abase = if (!ZestCommon.isPoisonOrNone(aty) and aty.zigTypeTag(self.zcu) == .pointer)
                                    aty.childType(self.zcu)
                                else
                                    aty;
                                if (ZestCommon.isMemAllocatorType(abase, self.zcu)) {
                                    is_raw_alloc = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                if (is_raw_alloc) {
                    return self.fail("zest.core.raw_alloc: raw heap call '{s}' is forbidden in Core Zest (use std.zest.OwnedSlice, std.ArrayList, std.zest.Pool, or ArenaAllocator)", .{callee_name});
                }
            }
        }

        _ = try self.checkTypeAllowed(ret_ty, "call return");
        const exempt_fba_recv = is_std and isSafeStdFbaMethod(fqn, callee_name);
        const is_do_not_opt = is_std and std.mem.eql(u8, callee_name, "doNotOptimizeAway");
        for (arg_refs, 0..) |arg, ai| {
            const arg_ty = self.air.typeOf(arg, ip);
            if (exempt_fba_recv and ai == 0 and !ZestCommon.isPoisonOrNone(arg_ty) and arg_ty.zigTypeTag(self.zcu) == .pointer and
                ZestCommon.isFixedBufferAllocatorType(arg_ty.childType(self.zcu), self.zcu))
            {
                continue;
            }
            if (is_do_not_opt and !ZestCommon.isPoisonOrNone(arg_ty) and arg_ty.zigTypeTag(self.zcu) == .pointer) {
                const pinfo = arg_ty.ptrInfo(self.zcu);
                if (!pinfo.flags.is_allowzero and pinfo.flags.size != .many and pinfo.flags.size != .c) {
                    const child: Type = .fromInterned(pinfo.child);
                    if (!ZestCommon.isPoisonOrNone(child)) {
                        const cu = classifyType(child, self.zcu);
                        if (cu == .owner or cu == .view or cu == .value) continue;
                    }
                }
            }
            _ = try self.checkTypeAllowed(arg_ty, "call argument");
        }

        // Guard `std.mem.*` and `std.sort.*` slice/byte/zero/copy/sort utilities against
        // bypassing affine `Owner` rules (run after `checkTypeAllowed` so forbidden types
        // still report `type_wall`).
        const is_mem_util = is_std and std.mem.startsWith(u8, fqn, "mem.") and
            !std.mem.startsWith(u8, fqn, "mem.Allocator.") and
            !std.mem.startsWith(u8, fqn, "mem.Alignment.") and
            !std.mem.eql(u8, callee_name, "doNotOptimizeAway");
        const is_sort_util = is_std and std.mem.startsWith(u8, fqn, "sort.");
        if (is_mem_util or is_sort_util) {
            const is_strict_value_mem_fn = is_mem_util and
                (std.mem.eql(u8, callee_name, "swap") or
                    std.mem.eql(u8, callee_name, "copyForwards") or
                    std.mem.eql(u8, callee_name, "copyBackwards") or
                    std.mem.eql(u8, callee_name, "copySentinel") or
                    std.mem.eql(u8, callee_name, "copySentinelInclusive") or
                    std.mem.eql(u8, callee_name, "replace") or
                    std.mem.eql(u8, callee_name, "replaceScalar") or
                    std.mem.eql(u8, callee_name, "collapseRepeats") or
                    std.mem.eql(u8, callee_name, "collapseRepeatsLen") or
                    std.mem.eql(u8, callee_name, "zeroes") or
                    std.mem.eql(u8, callee_name, "zeroInit") or
                    std.mem.eql(u8, callee_name, "asBytes") or
                    std.mem.eql(u8, callee_name, "toBytes") or
                    std.mem.eql(u8, callee_name, "sliceAsBytes") or
                    std.mem.eql(u8, callee_name, "bytesAsValue") or
                    std.mem.eql(u8, callee_name, "bytesToValue") or
                    std.mem.eql(u8, callee_name, "bytesAsSlice") or
                    std.mem.eql(u8, callee_name, "reverse") or
                    std.mem.eql(u8, callee_name, "rotate") or
                    std.mem.eql(u8, callee_name, "min") or
                    std.mem.eql(u8, callee_name, "max") or
                    std.mem.eql(u8, callee_name, "minMax") or
                    std.mem.eql(u8, callee_name, "indexOfMin") or
                    std.mem.eql(u8, callee_name, "indexOfMax") or
                    std.mem.eql(u8, callee_name, "indexOfMinMax"));
            const is_sort_mem_fn = is_mem_util and
                (std.mem.eql(u8, callee_name, "sort") or
                    std.mem.eql(u8, callee_name, "sortUnstable") or
                    std.mem.eql(u8, callee_name, "sortContext") or
                    std.mem.eql(u8, callee_name, "sortUnstableContext"));

            const ret_u_mem = ZestCommon.unwrapOptAndErr(ret_ty, self.zcu);
            if (!ZestCommon.isPoisonOrNone(ret_u_mem)) {
                const ret_elem = if (ret_u_mem.zigTypeTag(self.zcu) == .pointer)
                    ret_u_mem.childType(self.zcu)
                else
                    ret_u_mem;
                if (isHeapOwnerType(ret_elem, self.zcu) or
                    ((is_strict_value_mem_fn or is_sort_util) and classifyType(ret_elem, self.zcu) != .value))
                {
                    return self.fail("zest.core.unsupported_op: std.{s} is only allowed on Value types, got '{f}'", .{ fqn, ret_elem.fmt(self.zcu) });
                }
            }
            for (arg_refs, 0..) |m_arg, m_ai| {
                const m_ty = ZestCommon.unwrapOptAndErr(self.air.typeOf(m_arg, ip), self.zcu);
                if (ZestCommon.isPoisonOrNone(m_ty)) continue;
                const is_slice_arg = m_ty.zigTypeTag(self.zcu) == .pointer and m_ty.ptrSize(self.zcu) == .slice;
                const m_elem = if (m_ty.zigTypeTag(self.zcu) == .pointer)
                    m_ty.childType(self.zcu)
                else
                    m_ty;
                if (isHeapOwnerType(m_elem, self.zcu) or
                    ((is_strict_value_mem_fn or (is_sort_mem_fn and m_ai == 0) or (is_sort_util and is_slice_arg)) and
                        classifyType(m_elem, self.zcu) != .value))
                {
                    return self.fail("zest.core.unsupported_op: std.{s} is only allowed on Value types, got '{f}'", .{ fqn, m_elem.fmt(self.zcu) });
                }
            }
        }
    }

    fn bodyTerminatesReturn(self: *const CoreChecker, body: []const Air.Inst.Index) bool {
        if (body.len == 0) return false;
        const tags = self.air.instructions.items(.tag);
        const last = body[body.len - 1];
        const tag = tags[@backingInt(last)];
        return switch (tag) {
            .ret, .ret_safe, .ret_load, .unreach, .trap => true,
            .cond_br => blk: {
                const cb = self.air.unwrapCondBr(last);
                break :blk self.bodyTerminatesReturn(cb.then_body) and self.bodyTerminatesReturn(cb.else_body);
            },
            .switch_br, .loop_switch_br => blk: {
                const sw = self.air.unwrapSwitch(last);
                var it = sw.iterateCases();
                while (it.next()) |c| {
                    if (!self.bodyTerminatesReturn(c.body)) break :blk false;
                }
                const eb = it.elseBody();
                if (eb.len > 0 and !self.bodyTerminatesReturn(eb)) break :blk false;
                break :blk true;
            },
            else => false,
        };
    }

    fn checkTerminatingBranchBody(self: *CoreChecker, body: []const Air.Inst.Index) Zcu.SemaError!bool {
        return self.checkBranchBody(body, null);
    }

    fn checkBranchBody(self: *CoreChecker, body: []const Air.Inst.Index, branch_set_end: ?u32) Zcu.SemaError!bool {
        if (!self.cur_is_core) {
            return self.checkBody(body);
        }
        const terminates = self.bodyTerminatesReturn(body);
        if (!terminates and branch_set_end == null) {
            return self.checkBody(body);
        }
        const range = self.body_ranges.get(@intFromPtr(body.ptr)) orelse {
            return self.checkBody(body);
        };
        const gpa = self.zcu.gpa;
        const saved_len = self.active_borrows.items.len;
        const saved_exp = try gpa.alloc(u32, saved_len);
        defer gpa.free(saved_exp);
        for (self.active_borrows.items[0..saved_len], 0..) |*b, i| {
            saved_exp[i] = b.expires_at;
            if (b.named_borrow != null or b.is_reservation) continue;
            if (!terminates) {
                const bse = branch_set_end.?;
                var used_after = false;
                for (self.use_events.items) |ev| {
                    if ((ev.inst == b.holder or (b.exp_inst != null and ev.inst == b.exp_inst.?)) and
                        ev.pos >= bse and ev.pos <= b.expires_at)
                    {
                        used_after = true;
                        break;
                    }
                }
                if (used_after) continue;
                var def_p = self.def_pos.get(b.holder) orelse 0;
                if (b.exp_inst) |ei| {
                    if (self.def_pos.get(ei)) |ep| {
                        if (ep < def_p) def_p = ep;
                    }
                }
                var live_across_loop = false;
                for (self.loop_ranges.items) |lr| {
                    if (def_p < lr.start and lr.start <= range.start and range.end <= lr.end) {
                        for (self.use_events.items) |ev| {
                            if ((ev.inst == b.holder or (b.exp_inst != null and ev.inst == b.exp_inst.?)) and
                                ev.pos >= lr.start and ev.pos < lr.end)
                            {
                                live_across_loop = true;
                                break;
                            }
                        }
                        if (live_across_loop) break;
                    }
                }
                if (live_across_loop) continue;
            }
            var max_use_in_branch: u32 = 0;
            for (self.use_events.items) |ev| {
                if ((ev.inst == b.holder or (b.exp_inst != null and ev.inst == b.exp_inst.?)) and
                    ev.pos >= range.start and ev.pos < range.end)
                {
                    if (ev.pos > max_use_in_branch) max_use_in_branch = ev.pos;
                }
            }
            if (max_use_in_branch < b.expires_at) {
                b.expires_at = max_use_in_branch;
            }
        }
        defer {
            for (0..saved_len) |i| {
                self.active_borrows.items[i].expires_at = saved_exp[i];
            }
            if (terminates) {
                self.active_borrows.shrinkRetainingCapacity(saved_len);
            }
        }
        return self.checkBody(body);
    }

    fn extractMalItemsCol(self: *const CoreChecker, callee: Air.Inst.Ref, args: []const Air.Inst.Ref) ?u32 {
        if (args.len < 1) return null;
        const zcu = self.zcu;
        const ip = &zcu.intern_pool;
        const callee_ip = callee.toInterned() orelse return null;
        const nav = Value.fromInterned(callee_ip).pointerNav(zcu) orelse return null;
        const resolved = ip.getNav(nav).resolved orelse return null;
        if (resolved.value == .none or ip.indexToKey(resolved.value) != .func) return null;
        const func = ip.indexToKey(resolved.value).func;
        if (func.generic_owner == .none) return null;
        const orig_nav = ip.funcDeclInfo(func.generic_owner).owner_nav;
        if (!ZestCommon.isStdModNav(zcu, orig_nav)) return null;
        const orig_name = ip.getNav(orig_nav).name.toSlice(ip);
        if (!std.mem.eql(u8, orig_name, "items")) return null;
        const recv_ty = ZestCommon.unwrapOptAndErr(self.air.typeOf(args[0], ip), zcu);
        if (!ZestCommon.isStdZestStructType(recv_ty, zcu, "multi_array_list.MultiArrayList(", .{})) return null;
        const comptime_args = func.comptime_args.get(ip);
        if (comptime_args.len < 2) return null;
        const field_ip = comptime_args[1];
        if (field_ip == .none or ip.isUndef(field_ip)) return null;
        const field_val = Value.fromInterned(field_ip).getUnsignedInt(zcu) orelse return null;
        return std.math.cast(u32, field_val);
    }

    fn processCallArgsAndReturn(
        self: *CoreChecker,
        inst: Air.Inst.Index,
        pos: u32,
        orig_nav: InternPool.Nav.Index,
        arg_refs: []const Air.Inst.Ref,
        ret_ty: Type,
        callee_param_types: []const InternPool.Index,
        mal_col: ?u32,
    ) Zcu.SemaError!void {
        const ip = &self.zcu.intern_pool;
        const nav_obj = ip.getNav(orig_nav);
        const callee_name = nav_obj.name.toSlice(ip);
        const callee_file = self.zcu.fileByIndex(self.zcu.navFileScopeIndex(orig_nav));
        const is_std = callee_file.mod == self.zcu.std_mod;
        const fqn = nav_obj.fqn.toSlice(ip);

        try self.checkCallPolicyAndTypes(orig_nav, arg_refs, ret_ty);

        // Structured concurrency spawn safety & borrowed-arg lifetime tracking:
        // Covers `std.zest.Scope.spawn`, `std.Io.Group.{async,concurrent}`,
        // `std.zest.TaskGroup.{async,concurrent}`, `std.Io.{async,concurrent}`,
        // `std.zest.{async,concurrent}`, `std.zest.Uring.{spawn,spawnSized,spawnBudgeted,spawnGroupSized}`,
        // and `std.zest.selectFirst`.
        const is_scope_spawn = std.mem.eql(u8, callee_name, "spawn") and arg_refs.len >= 2 and blk_sc: {
            const recv_ty = self.air.typeOf(arg_refs[0], ip);
            break :blk_sc recv_ty.zigTypeTag(self.zcu) == .pointer and isStdZestScope(recv_ty.childType(self.zcu), self.zcu);
        };
        const is_uring_group_spawn = is_std and isUringMethod(fqn, callee_name, "spawnGroupSized") and
            arg_refs.len >= 4 and blk_ugs: {
            const grp_ty = self.air.typeOf(arg_refs[1], ip);
            break :blk_ugs grp_ty.zigTypeTag(self.zcu) == .pointer and ZestCommon.isAnyTaskGroupType(grp_ty.childType(self.zcu), self.zcu);
        };
        const is_group_spawn = is_uring_group_spawn or (is_std and (std.mem.eql(u8, callee_name, "async") or std.mem.eql(u8, callee_name, "concurrent")) and
            arg_refs.len >= 2 and blk_gs: {
            const recv_ty = self.air.typeOf(arg_refs[0], ip);
            break :blk_gs recv_ty.zigTypeTag(self.zcu) == .pointer and ZestCommon.isAnyTaskGroupType(recv_ty.childType(self.zcu), self.zcu);
        });
        const is_uring_future_spawn = is_std and
            (isUringMethod(fqn, callee_name, "spawn") or
                isUringMethod(fqn, callee_name, "spawnSized") or
                isUringMethod(fqn, callee_name, "spawnBudgeted")) and
            arg_refs.len >= 2 and ZestCommon.isAnyFutureType(ret_ty, self.zcu);
        const is_future_spawn = is_uring_future_spawn or (is_std and (std.mem.eql(u8, callee_name, "async") or std.mem.eql(u8, callee_name, "concurrent")) and
            arg_refs.len >= 1 and ZestCommon.isAnyFutureType(ret_ty, self.zcu) and
            ZestCommon.isIoType(self.air.typeOf(arg_refs[0], ip), self.zcu));
        const is_select_first = is_std and std.mem.eql(u8, callee_name, "selectFirst") and
            (std.mem.eql(u8, fqn, "zest.selectFirst") or std.mem.endsWith(u8, fqn, ".zest.selectFirst")) and
            arg_refs.len >= 1 and ZestCommon.isIoType(self.air.typeOf(arg_refs[0], ip), self.zcu);

        const spawn_args_ref: ?Air.Inst.Ref = if (is_scope_spawn)
            arg_refs[1]
        else if (is_uring_group_spawn)
            arg_refs[3]
        else if (is_group_spawn)
            (if (arg_refs.len >= 3) arg_refs[2] else null)
        else if (is_uring_future_spawn)
            (if (isUringMethod(fqn, callee_name, "spawnSized"))
                (if (arg_refs.len >= 3) arg_refs[2] else null)
            else
                arg_refs[1])
        else if (is_future_spawn or is_select_first)
            (if (arg_refs.len >= 2) arg_refs[1] else null)
        else
            null;

        if (is_select_first and (classifyType(ret_ty, self.zcu) != .value or typeContainsNonSend(ret_ty, self.zcu))) {
            return self.fail("zest.core.type_wall: std.zest.selectFirst branch return types must be Send-safe Value types, got '{f}'", .{ret_ty.fmt(self.zcu)});
        }

        if (spawn_args_ref) |sargs| {
            const spawn_args_ty = self.air.typeOf(sargs, ip);
            if (!isSendSafeSpawnArgType(spawn_args_ty, self.zcu)) {
                return self.fail("zest.core.spawn_unsync: spawned args '{f}' contain unsynchronized mutable reference or non-Send type (use Value, std.Io, *const T, []const T, *std.atomic.Value, *std.zest.Mutex, *std.zest.AsyncMutex, or *std.zest.Channel)", .{spawn_args_ty.fmt(self.zcu)});
            }
            if (is_scope_spawn or is_group_spawn or is_future_spawn) {
                var spawn_places: std.ArrayListUnmanaged(Place) = .empty;
                defer spawn_places.deinit(self.zcu.gpa);
                var spawn_has_unknown = false;
                try self.collectRefOriginPlaces(sargs, false, &spawn_places, &spawn_has_unknown);
                var spawn_aos: std.ArrayListUnmanaged(Place) = .empty;
                defer spawn_aos.deinit(self.zcu.gpa);
                try self.collectAllocatorOriginsRec(sargs, &spawn_aos, 0);
                try self.expandTransitiveSpawnBorrows(&spawn_places, &spawn_aos, &spawn_has_unknown);
                if (spawn_has_unknown) {
                    return self.fail("zest.core.spawn_unsync: cannot statically verify lifetime of references spawned onto concurrent task/scope", .{});
                }

                if (is_scope_spawn or is_group_spawn) {
                    // Collect ALL receiver origins (including `alt_places` from conditional
                    // expressions like `const gp = if (cond) &g1 else &g2` or `if (cond) &g1 else g_param`).
                    // Enforce parameter/unknown-scope escape rules if ANY origin is `.param`/unknown,
                    // AND anchor `scope_borrows` onto EVERY local `.alloc` origin so awaiting one
                    // branch cannot prematurely unlock stack variables still borrowed by the other.
                    var recv_origins: std.ArrayListUnmanaged(Place) = .empty;
                    defer recv_origins.deinit(self.zcu.gpa);
                    var recv_unk = false;
                    const group_or_scope_ref = if (is_uring_group_spawn) arg_refs[1] else arg_refs[0];
                    try self.collectRefOriginPlaces(group_or_scope_ref, false, &recv_origins, &recv_unk);
                    var has_param_or_unk_recv = recv_unk or recv_origins.items.len == 0;
                    for (recv_origins.items) |rp| {
                        if (rp.root == .param) has_param_or_unk_recv = true;
                    }
                    if (has_param_or_unk_recv) {
                        for (spawn_places.items) |sp| {
                            if (sp.root == .alloc) {
                                return self.fail("zest.core.dangling_return: cannot spawn borrow of local variable onto borrowed Scope/TaskGroup parameter", .{});
                            }
                            if (sp.root == .param and !self.isSyncTargetPlace(sp)) {
                                var pin_p = sp;
                                pin_p.holder = inst;
                                pin_p.is_mut = false;
                                try self.active_borrows.append(self.zcu.gpa, .{
                                    .place = pin_p,
                                    .holder = inst,
                                    .expires_at = std.math.maxInt(u32),
                                    .origin_loc = self.curDbgLoc(),
                                });
                            }
                        }
                        for (spawn_aos.items) |ao| {
                            if (ao.root == .alloc) {
                                return self.fail("zest.core.dangling_return: cannot spawn borrow backed by local allocator onto borrowed Scope/TaskGroup parameter", .{});
                            }
                        }
                    }
                    for (recv_origins.items) |rp| {
                        if (ownerKeyFromPlace(rp)) |scope_key| {
                            for (spawn_places.items) |sp| {
                                try self.addScopeBorrow(scope_key, sp, self.isSyncTargetPlace(sp));
                            }
                            for (spawn_aos.items) |ao| {
                                try self.addScopeBorrow(scope_key, ao, false);
                            }
                        }
                    }
                } else if (is_future_spawn) {
                    const origin_loc = self.curDbgLoc();
                    for (spawn_places.items) |sp| {
                        try self.appendPendingFutureBorrow(inst, .{
                            .place = sp,
                            .is_sync = self.isSyncTargetPlace(sp),
                            .origin_loc = origin_loc,
                        });
                    }
                    for (spawn_aos.items) |ao| {
                        try self.appendPendingFutureBorrow(inst, .{
                            .place = ao,
                            .is_sync = false,
                            .origin_loc = origin_loc,
                        });
                    }
                }
            }
        }
        const is_sync_std_call = is_std and arg_refs.len >= 1 and blk_sy: {
            const recv_ty = ZestCommon.unwrapOptAndErr(self.air.typeOf(arg_refs[0], ip), self.zcu);
            const recv_base = if (!ZestCommon.isPoisonOrNone(recv_ty) and recv_ty.zigTypeTag(self.zcu) == .pointer)
                recv_ty.childType(self.zcu)
            else
                recv_ty;
            break :blk_sy isSendSafeMutSyncType(recv_base, self.zcu);
        };
        const is_async_await = is_std and std.mem.eql(u8, callee_name, "await") and arg_refs.len >= 1 and blk_aw: {
            const recv_ty = self.air.typeOf(arg_refs[0], ip);
            break :blk_aw recv_ty.zigTypeTag(self.zcu) == .pointer and
                (ZestCommon.isAnyFutureType(recv_ty.childType(self.zcu), self.zcu) or
                    ZestCommon.isAnyTaskGroupType(recv_ty.childType(self.zcu), self.zcu));
        };
        const is_async_cancel = is_std and std.mem.eql(u8, callee_name, "cancel") and arg_refs.len >= 1 and blk_cn: {
            const recv_ty = self.air.typeOf(arg_refs[0], ip);
            break :blk_cn recv_ty.zigTypeTag(self.zcu) == .pointer and
                (ZestCommon.isAnyFutureType(recv_ty.childType(self.zcu), self.zcu) or
                    ZestCommon.isAnyTaskGroupType(recv_ty.childType(self.zcu), self.zcu));
        };

        const is_provided_packet_release = is_std and std.mem.eql(u8, callee_name, "release") and arg_refs.len >= 1 and blk_ppr: {
            const recv_ty = self.air.typeOf(arg_refs[0], ip);
            break :blk_ppr recv_ty.zigTypeTag(self.zcu) == .pointer and
                ZestCommon.isStdZestProvidedPacket(recv_ty.childType(self.zcu), self.zcu);
        };
        const is_box_consuming = isBoxConsumingCall(is_std, fqn, callee_name);
        const is_zest_destroy_helper = isZestOwnedDestroyHelper(is_std, fqn, callee_name);
        const is_destroy_call = isDestroyMethod(callee_name) or is_box_consuming or is_zest_destroy_helper or is_provided_packet_release;
        const is_from_array_list = isOwnedSliceFromArrayListCall(is_std, fqn, callee_name);
        const is_zest_replace = isZestReplaceCall(is_std, fqn, callee_name);
        const is_heap_deref_borrow = isHeapDerefBorrowCall(is_std, fqn, callee_name);
        const is_zest_arena_alloc = isStdZestArenaAllocCall(is_std, fqn, callee_name);
        const is_zest_arena_meta = isStdZestArenaMetaCall(is_std, fqn, callee_name);

        // Interprocedural scope/group capture tracking: any non-spawning, non-joining call
        // receiving a Scope/TaskGroup/Io.Group/Future (directly or inside a composite arg)
        // may spawn tasks capturing sibling ref/view/allocator args across return. Anchor
        // those borrows onto local scopes/groups, and reject local borrows passed alongside
        // a borrowed parameter scope/group (`dangling_return`).
        var is_scope_helper_with_sync = false;
        const is_scope_helper_call = !is_scope_spawn and !is_group_spawn and !is_future_spawn and
            !is_select_first and !is_async_await and !is_async_cancel and
            !is_destroy_call and
            !(is_std and (std.mem.eql(u8, callee_name, "waitAll") or std.mem.eql(u8, callee_name, "doNotOptimizeAway")));
        if (is_scope_helper_call) {
            var scope_arg_indices: [16]usize = undefined;
            var n_scope_args: usize = 0;
            for (arg_refs, 0..) |arg, ai| {
                const aty = self.air.typeOf(arg, ip);
                if (ZestCommon.typeCanContainScope(aty, self.zcu, 0)) {
                    if (n_scope_args < scope_arg_indices.len) {
                        scope_arg_indices[n_scope_args] = ai;
                        n_scope_args += 1;
                    }
                }
            }
            if (n_scope_args > 0) {
                is_scope_helper_with_sync = true;
                var scope_places: std.ArrayListUnmanaged(Place) = .empty;
                defer scope_places.deinit(self.zcu.gpa);
                var captured_places: std.ArrayListUnmanaged(Place) = .empty;
                defer captured_places.deinit(self.zcu.gpa);
                var captured_aos: std.ArrayListUnmanaged(Place) = .empty;
                defer captured_aos.deinit(self.zcu.gpa);
                var has_param_or_unk_scope = false;
                var captured_has_unknown = false;

                for (arg_refs, 0..) |arg, ai| {
                    var is_sc_arg = false;
                    for (scope_arg_indices[0..n_scope_args]) |si| {
                        if (si == ai) {
                            is_sc_arg = true;
                            break;
                        }
                    }
                    const aty = self.air.typeOf(arg, ip);
                    if (is_sc_arg) {
                        const direct_scope_ty = if (!ZestCommon.isPoisonOrNone(aty) and aty.zigTypeTag(self.zcu) == .pointer)
                            aty.childType(self.zcu)
                        else
                            aty;
                        const is_direct_scope = isStdZestScope(direct_scope_ty, self.zcu) or
                            ZestCommon.isAnyTaskGroupType(direct_scope_ty, self.zcu) or
                            ZestCommon.isAnyFutureType(direct_scope_ty, self.zcu);
                        if (is_direct_scope) {
                            var recv_origins: std.ArrayListUnmanaged(Place) = .empty;
                            defer recv_origins.deinit(self.zcu.gpa);
                            var recv_unk = false;
                            try self.collectRefOriginPlaces(arg, false, &recv_origins, &recv_unk);
                            if (recv_unk or recv_origins.items.len == 0) {
                                has_param_or_unk_scope = true;
                            }
                            for (recv_origins.items) |rp| {
                                if (rp.root == .param) {
                                    has_param_or_unk_scope = true;
                                } else {
                                    try self.appendUniquePlace(&scope_places, rp);
                                }
                            }
                        } else {
                            var comp_origins: std.ArrayListUnmanaged(Place) = .empty;
                            defer comp_origins.deinit(self.zcu.gpa);
                            var comp_unk = false;
                            try self.collectRefOriginPlaces(arg, false, &comp_origins, &comp_unk);
                            try self.collectAllocatorOriginsRec(arg, &captured_aos, 0);
                            try self.expandTransitiveSpawnBorrows(&comp_origins, &captured_aos, &comp_unk);
                            if (comp_unk) {
                                has_param_or_unk_scope = true;
                                captured_has_unknown = true;
                            }
                            for (comp_origins.items) |cp| {
                                // Inspect the PROJECTED field/element type (not the root alloc/param type)
                                // so sibling fields of a struct containing a Scope/TaskGroup (e.g.
                                // `Bundle{ g: TaskGroup, cfg: u32 }` via `Pair{ .g = &b.g, .cfg = &b.cfg }`)
                                // are properly classified as captured data rather than skipped as scopes.
                                if (self.placeProjectedType(cp)) |proj_ty| {
                                    const base_ty = if (!ZestCommon.isPoisonOrNone(proj_ty) and proj_ty.zigTypeTag(self.zcu) == .pointer)
                                        proj_ty.childType(self.zcu)
                                    else
                                        proj_ty;
                                    const is_direct_scope_proj = isStdZestScope(base_ty, self.zcu) or
                                        ZestCommon.isAnyTaskGroupType(base_ty, self.zcu) or
                                        ZestCommon.isAnyFutureType(base_ty, self.zcu);
                                    if (is_direct_scope_proj) {
                                        if (cp.root == .alloc) {
                                            try self.appendUniquePlace(&scope_places, cp);
                                        } else {
                                            has_param_or_unk_scope = true;
                                        }
                                        continue;
                                    }
                                    if (typeContainsScope(base_ty, self.zcu)) {
                                        if (cp.root == .alloc) {
                                            try self.appendUniquePlace(&scope_places, cp);
                                        } else {
                                            has_param_or_unk_scope = true;
                                        }
                                    }
                                } else {
                                    if (cp.root == .param) has_param_or_unk_scope = true;
                                }
                                try self.appendUniquePlace(&captured_places, cp);
                            }
                        }
                    } else {
                        const au = classifyType(aty, self.zcu);
                        if (aty.zigTypeTag(self.zcu) == .pointer or au == .ref or au == .view) {
                            try self.collectRefOriginPlaces(arg, false, &captured_places, &captured_has_unknown);
                        }
                        try self.collectAllocatorOriginsRec(arg, &captured_aos, 0);
                    }
                }

                try self.expandTransitiveSpawnBorrows(&captured_places, &captured_aos, &captured_has_unknown);

                if (captured_places.items.len > 0 or captured_aos.items.len > 0 or captured_has_unknown) {
                    if (has_param_or_unk_scope) {
                        if (captured_has_unknown) {
                            return self.fail("zest.core.dangling_return: cannot pass unknown-origin reference alongside borrowed Scope/TaskGroup parameter", .{});
                        }
                        for (captured_places.items) |cp| {
                            if (cp.root == .alloc) {
                                return self.fail("zest.core.dangling_return: cannot pass borrow of local variable alongside borrowed Scope/TaskGroup parameter", .{});
                            }
                            if (cp.root == .param and !self.isSyncTargetPlace(cp)) {
                                var pin_p = cp;
                                pin_p.holder = inst;
                                pin_p.is_mut = false;
                                try self.active_borrows.append(self.zcu.gpa, .{
                                    .place = pin_p,
                                    .holder = inst,
                                    .expires_at = std.math.maxInt(u32),
                                    .origin_loc = self.curDbgLoc(),
                                });
                            }
                        }
                        for (captured_aos.items) |ao| {
                            if (ao.root == .alloc) {
                                return self.fail("zest.core.dangling_return: cannot pass borrow backed by local allocator alongside borrowed Scope/TaskGroup parameter", .{});
                            }
                        }
                    }
                    if (scope_places.items.len > 0) {
                        if (captured_has_unknown) {
                            return self.fail("zest.core.spawn_unsync: cannot statically verify lifetime of references passed alongside Scope/TaskGroup", .{});
                        }
                        for (scope_places.items) |sp| {
                            if (ownerKeyFromPlace(sp)) |scope_key| {
                                for (captured_places.items) |cp| {
                                    try self.addScopeBorrow(scope_key, cp, self.isSyncTargetPlace(cp));
                                }
                                for (captured_aos.items) |ao| {
                                    try self.addScopeBorrow(scope_key, ao, false);
                                }
                            }
                        }
                    }
                }
            }
        }
        const allow_sync_scope = is_scope_spawn or is_group_spawn or is_future_spawn or is_select_first or is_sync_std_call or is_scope_helper_with_sync;

        // std.mem.copyForwards/copyBackwards explicitly allow overlapping dest and source
        // slices when copying Value elements, while still forbidding unrelated live borrows.
        const is_copy_overlap_safe = blk_copy: {
            if (!is_std or arg_refs.len < 2) break :blk_copy false;
            const is_copy = std.mem.eql(u8, fqn, "mem.copyForwards") or
                std.mem.endsWith(u8, fqn, ".mem.copyForwards") or
                std.mem.eql(u8, fqn, "mem.copyBackwards") or
                std.mem.endsWith(u8, fqn, ".mem.copyBackwards");
            if (!is_copy) break :blk_copy false;
            const dst_ty = ZestCommon.unwrapOptAndErr(self.air.typeOf(arg_refs[0], ip), self.zcu);
            if (ZestCommon.isPoisonOrNone(dst_ty) or dst_ty.zigTypeTag(self.zcu) != .pointer) break :blk_copy false;
            break :blk_copy classifyType(dst_ty.childType(self.zcu), self.zcu) == .value;
        };

        const is_alloc_getter = is_std and isAllocatorGetter(fqn, callee_name);
        const is_uring_runtime_op = isUringRuntimeOp(is_std, fqn, callee_name);
        const is_arena_or_fba_reset_deinit = is_std and isArenaOrFbaResetOrDeinit(fqn, callee_name);
        const is_ro_violating_std = is_std and isReadonlyViewViolatingStdCall(fqn, callee_name);

        const ArgPlace = struct { place: Place, arg_idx: usize };
        var arg_places: [32]ArgPlace = undefined;
        var n_places: usize = 0;

        var call_alloc_origins: std.ArrayListUnmanaged(Place) = .empty;
        defer call_alloc_origins.deinit(self.zcu.gpa);

        for (arg_refs, 0..) |arg, ai| {
            try self.checkGlobalAccess(arg);
            try self.checkNoForgedHandleConstRef(arg);
            try self.collectAllocatorOriginsRec(arg, &call_alloc_origins, 0);

            const arg_ty = self.air.typeOf(arg, ip);
            const pty_opt: ?Type = if (ai < callee_param_types.len) blk_pt: {
                const pty: Type = .fromInterned(callee_param_types[ai]);
                break :blk_pt if (!ZestCommon.isPoisonOrNone(pty)) pty else null;
            } else null;
            // Read-only-preserving `std` by-value receivers propagate `readonly_view`
            // onto any returned view (`slice`, `items`, `subslice`), whereas passing a
            // by-value non-owner view containing mutable pointers/slices (e.g.
            // `MultiArrayList.Slice` or `struct { buf: []u8 }`) to any other callee
            // would drop `readonly_view` inside the callee.
            const is_non_consuming_std_recv = ai == 0 and arg_ty.zigTypeTag(self.zcu) != .pointer and
                isNonConsumingStdOwnerMethod(is_std, fqn, arg_ty, self.zcu, callee_name);
            const is_mut_borrow_std_recv = ai == 0 and arg_ty.zigTypeTag(self.zcu) != .pointer and
                isMutBorrowStdOwnerMethod(is_std, fqn, arg_ty, self.zcu, callee_name);
            const arg_was_ssa_owner = if (arg.toIndex()) |arg_i| self.ssa_owners.contains(arg_i) else false;
            const arg_ssa_loc = if (arg.toIndex()) |arg_i| self.ssa_owner_locs.get(arg_i) else null;
            // Non-consuming and mutable-borrowing `std` by-value methods do NOT take
            // ownership of an unplaced SSA owner, so keep it live in `ssa_owners`
            // (preserving leak detection if the caller never stores/deinits it).
            if (!is_non_consuming_std_recv and !is_mut_borrow_std_recv) {
                try self.consumeSsaOwner(arg);
            } else if (arg.toIndex()) |arg_i| {
                if (self.consumed_ssa_owners.get(arg_i)) |prev_loc| {
                    return self.failWithNote(
                        prev_loc,
                        "owner previously moved/consumed here",
                        "zest.core.use_after_move: using moved owner '{f}' in call to '{s}'",
                        .{ arg_ty.fmt(self.zcu), callee_name },
                    );
                }
            }
            const is_identity_of = is_std and ZestCommon.fqnMatchesPrefix(fqn, "zest.identityOf");
            const is_ro_safe_iface_arg = is_identity_of or (is_std and (ZestCommon.fqnMatchesPrefix(fqn, "zest.interface.eql") or
                ZestCommon.fqnMatchesPrefix(fqn, "zest.interface.neq") or
                ZestCommon.fqnMatchesPrefix(fqn, "zest.interfaceEql") or
                (ai == 1 and ZestCommon.fqnMatchesPrefix(fqn, "zest.interfaceHash"))));
            const is_ro_safe_std_recv = is_non_consuming_std_recv or
                is_ro_safe_iface_arg or
                (ai == 0 and arg_ty.zigTypeTag(self.zcu) != .pointer and
                    is_std and ZestCommon.isMultiArrayListSliceStruct(arg_ty, self.zcu) and
                    (std.mem.eql(u8, callee_name, "get") or
                        std.mem.eql(u8, callee_name, "items") or
                        std.mem.eql(u8, callee_name, "subslice")));
            const param_requires_mut = if (is_identity_of)
                false
            else if (pty_opt) |pty| blk_pm: {
                const pty_u = ZestCommon.unwrapOptAndErr(pty, self.zcu);
                if (!ZestCommon.isPoisonOrNone(pty_u) and pty_u.zigTypeTag(self.zcu) == .pointer) {
                    const pinfo = pty_u.ptrInfo(self.zcu);
                    if (!pinfo.flags.is_const) break :blk_pm true;
                    // Single `*const T` pointers and read-only slices (`[]const Value`) are
                    // read-only; `[]const Owner` / `?[]const Owner` must NOT short-circuit.
                    break :blk_pm !(pinfo.flags.size == .one or isReadOnlyViewOrConstOwnerPtrType(pty_u, self.zcu));
                }
                if (is_mut_borrow_std_recv) break :blk_pm true;
                if (is_ro_safe_std_recv or isHeapOwnerType(pty, self.zcu)) break :blk_pm false;
                break :blk_pm !isReadOnlyViewOrConstOwnerPtrType(pty, self.zcu);
            } else is_mut_borrow_std_recv;

            var arg_origins: std.ArrayListUnmanaged(Place) = .empty;
            defer arg_origins.deinit(self.zcu.gpa);
            var arg_has_unknown = false;
            const arg_u = classifyType(arg_ty, self.zcu);
            if (arg_ty.zigTypeTag(self.zcu) == .pointer or arg_u == .ref or arg_u == .view) {
                try self.collectRefOriginPlaces(arg, false, &arg_origins, &arg_has_unknown);
            } else {
                if (self.resolvePlace(arg)) |ap_raw| {
                    try arg_origins.append(self.zcu.gpa, ap_raw);
                }
                // Include every read-only const spill slot of a consumed SSA owner so
                // intra-call aliasing like `takeBoth(alloc, &b, b)` is caught by the
                // pairwise `arg_places` overlap check and `checkAccessAgainstAllBorrows`.
                if (!is_non_consuming_std_recv and !is_mut_borrow_std_recv) {
                    if (arg.toIndex()) |arg_i| {
                        if (self.ssa_const_spills.get(arg_i)) |spills| {
                            for (spills.items) |spill_alloc| {
                                try self.appendUniquePlace(&arg_origins, .{
                                    .root = .{ .alloc = spill_alloc },
                                    .is_mut = true,
                                });
                            }
                        }
                    }
                }
            }
            if (ai == 0 and arg_ty.zigTypeTag(self.zcu) == .pointer and (is_destroy_call or is_async_await or is_async_cancel)) {
                const child_ty = arg_ty.childType(self.zcu);
                if ((isHeapOwnerType(child_ty, self.zcu) or ZestCommon.isMultiArrayListSliceStruct(child_ty, self.zcu)) and
                    (arg_origins.items.len > 1 or arg_has_unknown))
                {
                    return self.fail("zest.core.double_free: cannot call '{s}' on multi-origin or unknown-origin owner pointer '{f}'", .{ callee_name, child_ty.fmt(self.zcu) });
                }
            }

            for (arg_origins.items) |ap_raw| {
                if (ap_raw.readonly_view and !ap_raw.transitive_ro_backing and ((ai == 0 and is_ro_violating_std) or param_requires_mut)) {
                    return self.fail("zest.core.const_interior_mut: cannot pass *const view/owner to mutating call '{s}'", .{callee_name});
                }
                var ap = ap_raw;
                if (ai < callee_param_types.len) {
                    const pty: Type = .fromInterned(callee_param_types[ai]);
                    const pty_u = ZestCommon.unwrapOptAndErr(pty, self.zcu);
                    if (!ZestCommon.isPoisonOrNone(pty_u)) {
                        if (pty_u.zigTypeTag(self.zcu) == .pointer and pty_u.ptrInfo(self.zcu).flags.is_const and
                            (pty_u.ptrInfo(self.zcu).flags.size == .one or isReadOnlyViewOrConstOwnerPtrType(pty_u, self.zcu)))
                        {
                            ap.is_mut = false;
                        } else if (self.zcu.interface_types.get(pty_u.toIntern())) |ii| {
                            if (!ii.is_mut) ap.is_mut = false;
                        } else if (!isHeapOwnerType(pty, self.zcu) and isReadOnlyViewOrConstOwnerPtrType(pty, self.zcu)) {
                            ap.is_mut = false;
                        }
                    }
                }
                if (ai == 0 and is_zest_arena_alloc) {
                    _ = ap.push(.{ .arena_alloc = @backingInt(inst) });
                    ap.is_mut = true;
                } else if (ai == 0 and is_zest_arena_meta) {
                    _ = ap.push(.arena_meta);
                    ap.is_mut = false;
                } else if (ai == 0 and mal_col != null) {
                    _ = ap.push(.{ .mal_col = mal_col.? });
                    const param_readonly = ap.root == .param and !(self.param_is_mut.get(ap.root.param) orelse true);
                    if (ret_ty.zigTypeTag(self.zcu) == .pointer and !ret_ty.ptrInfo(self.zcu).flags.is_const and !param_readonly) {
                        ap.is_mut = true;
                    }
                } else if (is_ro_safe_iface_arg) {
                    ap.is_mut = false;
                } else if (ai == 0 and arg_ty.zigTypeTag(self.zcu) != .pointer and
                    (isReadOnlyStdOwnerMethod(is_std, fqn, arg_ty, self.zcu, callee_name) or
                        (is_std and ZestCommon.isMultiArrayListSliceStruct(arg_ty, self.zcu) and std.mem.eql(u8, callee_name, "get"))))
                {
                    ap.is_mut = false;
                }
                if (ai == 0 and (is_alloc_getter or is_uring_runtime_op)) {
                    ap.is_mut = false;
                } else if ((ai == 0 and (is_destroy_call or is_async_await or is_async_cancel or is_arena_or_fba_reset_deinit)) or
                    (arg_ty.zigTypeTag(self.zcu) != .pointer and isHeapOwnerType(arg_ty, self.zcu) and !(ai == 0 and isNonConsumingStdOwnerMethod(is_std, fqn, arg_ty, self.zcu, callee_name))))
                {
                    ap.is_mut = true;
                }
                if (ap_raw.transitive_ro_backing) {
                    ap.is_mut = false;
                }
                if (n_places < arg_places.len) {
                    for (arg_places[0..n_places]) |prev| {
                        if (prev.arg_idx == ai) continue;
                        if (is_copy_overlap_safe and ai == 1 and prev.arg_idx == 0) continue;
                        if ((ap.is_mut or prev.place.is_mut) and Place.overlaps(ap, prev.place)) {
                            return self.fail("zest.core.alias_conflict: call passes overlapping places (mutable aliasing)", .{});
                        }
                    }
                    arg_places[n_places] = .{ .place = ap, .arg_idx = ai };
                    n_places += 1;
                }
                try self.checkAccessAgainstAllBorrows(ap, pos, allow_sync_scope);
            }
            // Passing a mutable pointer (including conditional multi-origin or
            // struct-wrapped mutable pointers) to a local slot lets the callee
            // overwrite it with a non-static reference, so invalidate any
            // `slot_all_static` proof for every local `.alloc` origin.
            if (!is_identity_of and ((arg_ty.zigTypeTag(self.zcu) == .pointer and arg_ty.ptrIsMutable(self.zcu)) or param_requires_mut)) {
                for (arg_origins.items) |ap_raw| {
                    if (ap_raw.root == .alloc and !ap_raw.transitive_ro_backing) {
                        try self.slot_all_static.put(self.zcu.gpa, ap_raw.root.alloc, false);
                    }
                }
            }
            if (arg_ty.zigTypeTag(self.zcu) == .pointer) {
                if (self.resolveAllocRoot(arg)) |arg_slot| {
                    // A `std.Io.Reader` constructed via `Reader.fixed(slice)` holds a
                    // shared (`is_mut == false`) borrow over its backing slice; methods
                    // taking `*std.Io.Reader` mutate only the cursor state (`seek`/`end`),
                    // never the backing bytes (whose `.buffer` field is sealed by the Type
                    // Wall, `defaultRebase` is blocked, and buffer views are
                    // `readonly_view = true`). Only downgrade to shared when NO backing
                    // place for `arg_slot` (`slot_places`, `alt_places`, or active borrows)
                    // is mutable and no unknown origin exists.
                    const is_shared_io_reader = ZestCommon.isIoReaderType(arg_ty.childType(self.zcu), self.zcu) and
                        !self.unknown_origin_insts.contains(arg_slot) and blk_sr: {
                        if (self.slot_places.get(arg_slot)) |sp| {
                            if (sp.is_mut) break :blk_sr false;
                        }
                        if (self.alt_places.get(arg_slot)) |alts| {
                            for (alts.items) |ap| {
                                if (ap.is_mut) break :blk_sr false;
                            }
                        }
                        for (self.active_borrows.items) |b| {
                            if (pos <= b.expires_at and b.holder == arg_slot and b.place.is_mut) {
                                break :blk_sr false;
                            }
                        }
                        break :blk_sr true;
                    };
                    // A mutable pointer `*V` to a read-only-borrowed View cursor struct
                    // (e.g. `SpanReader { span: []const u8, pos: usize }`) can mutate only
                    // `V`'s cursor state, never its read-only backing borrows. Keep `V`'s
                    // own slot exclusively checked above while checking `V`'s backing places
                    // as shared (`is_mut = false`).
                    const is_ro_view_cursor_ptr = blk_rvc: {
                        const child_ty = arg_ty.childType(self.zcu);
                        break :blk_rvc classifyType(child_ty, self.zcu) == .view and
                            !self.zcu.isInterfaceType(child_ty) and
                            !ZestCommon.typeCanContainMutablePtrOrSlice(child_ty, self.zcu);
                    };
                    const is_sync_channel_recv = ai == 0 and is_sync_std_call and
                        ZestCommon.isStdZestChannel(arg_ty.childType(self.zcu), self.zcu, .{ .unwrap_opt_err = false });
                    // A `RefCell(T).Ref` or `RefCell(T).RefMut` guard holds only a SHARED
                    // borrow on its backing `RefCell`/`Rc`; calling `get`, `getConst`, or
                    // `deinit` on the guard mutates only the guard or dynamically-checked
                    // interior and must never trigger a false mutable conflict against
                    // sibling guards sharing the same `RefCell`/`Rc`.
                    const is_refcell_guard_recv = ZestCommon.isStdZestRefCellGuard(arg_ty.childType(self.zcu), self.zcu);
                    if (self.slot_places.get(arg_slot)) |sp| {
                        if (sp.readonly_view and !sp.transitive_ro_backing and !is_ro_view_cursor_ptr and !is_refcell_guard_recv and ((ai == 0 and is_ro_violating_std) or param_requires_mut)) {
                            return self.fail("zest.core.const_interior_mut: cannot pass *const view/owner to mutating call '{s}'", .{callee_name});
                        }
                        var backing = sp;
                        if (ai == 0 and is_zest_arena_alloc) {
                            _ = backing.push(.{ .arena_alloc = @backingInt(inst) });
                        } else if (ai == 0 and is_zest_arena_meta) {
                            _ = backing.push(.arena_meta);
                        }
                        const orig_holder = sp.holder orelse arg_slot;
                        // If `arg` was loaded/cast out of `arg_slot`, it is a borrow
                        // descendant of `orig_holder`; use `arg` as the access holder so
                        // it does not self-conflict with derived borrows copied onto `arg`.
                        backing.holder = if (arg.toIndex()) |ai_inst|
                            (if (self.isBorrowDescendant(ai_inst, orig_holder)) ai_inst else orig_holder)
                        else
                            orig_holder;
                        backing.is_mut = if ((ai == 0 and (is_alloc_getter or is_uring_runtime_op)) or is_shared_io_reader or is_ro_view_cursor_ptr or is_refcell_guard_recv or is_identity_of or sp.transitive_ro_backing)
                            false
                        else
                            arg_ty.ptrIsMutable(self.zcu);
                        if (is_sync_channel_recv) {
                            // Synchronized `Channel` methods protect the backing buffer internally;
                            // still enforce local borrow exclusivity while allowing concurrent tasks
                            // holding a `ScopeBorrow` on the same channel.
                            try self.checkAccessAgainstBorrows(backing, pos);
                        } else {
                            try self.checkAccessAgainstAllBorrows(backing, pos, allow_sync_scope);
                        }
                    }
                    if (self.alt_places.get(arg_slot)) |alts| {
                        for (alts.items) |ap| {
                            if (ap.readonly_view and !ap.transitive_ro_backing and !is_ro_view_cursor_ptr and !is_refcell_guard_recv and ((ai == 0 and is_ro_violating_std) or param_requires_mut)) {
                                return self.fail("zest.core.const_interior_mut: cannot pass *const view/owner to mutating call '{s}'", .{callee_name});
                            }
                            var backing = ap;
                            if (ai == 0 and is_zest_arena_alloc) {
                                _ = backing.push(.{ .arena_alloc = @backingInt(inst) });
                            } else if (ai == 0 and is_zest_arena_meta) {
                                _ = backing.push(.arena_meta);
                            }
                            const orig_holder = ap.holder orelse arg_slot;
                            backing.holder = if (arg.toIndex()) |ai_inst|
                                (if (self.isBorrowDescendant(ai_inst, orig_holder)) ai_inst else orig_holder)
                            else
                                orig_holder;
                            backing.is_mut = if ((ai == 0 and (is_alloc_getter or is_uring_runtime_op)) or is_shared_io_reader or is_ro_view_cursor_ptr or is_refcell_guard_recv or is_identity_of or ap.transitive_ro_backing)
                                false
                            else
                                arg_ty.ptrIsMutable(self.zcu);
                            if (is_sync_channel_recv) {
                                try self.checkAccessAgainstBorrows(backing, pos);
                            } else {
                                try self.checkAccessAgainstAllBorrows(backing, pos, allow_sync_scope);
                            }
                        }
                    }
                }
            }

            // Owner transitions on receiver/args.
            if (arg_ty.zigTypeTag(self.zcu) == .pointer) {
                const child_ty = arg_ty.childType(self.zcu);
                if (ai == 0 and is_async_await) {
                    if (self.resolvePlace(arg)) |ap| {
                        try self.markOwnerAwaitedByPlace(ap, child_ty);
                    }
                } else if (ai == 0 and is_async_cancel) {
                    if (self.resolvePlace(arg)) |ap| {
                        try self.markOwnerCanceledByPlace(ap, child_ty);
                    }
                } else if (ai == 0 and is_destroy_call) {
                    if (self.resolvePlace(arg)) |ap| {
                        if (ZestCommon.isMultiArrayListSliceStruct(child_ty, self.zcu)) {
                            if (self.resolveAllocRoot(arg)) |slice_slot| {
                                if (self.slot_places.get(slice_slot)) |list_p| {
                                    try self.markOwnerDestroyedByPlace(list_p, child_ty, callee_name);
                                }
                            } else if (ap.root == .param) {
                                try self.markOwnerDestroyedByPlace(ap, child_ty, callee_name);
                            }
                        } else {
                            try self.markOwnerDestroyedByPlace(ap, child_ty, callee_name);
                        }
                    } else if (isHeapOwnerType(child_ty, self.zcu)) {
                        return self.fail("zest.core.double_free: cannot call '{s}' on owner '{f}' borrowed from parameter, Box, or container storage (remove via 'intoInner'/'pop'/'swapRemove'/'fetchRemove'/'std.zest.replace' first, or destroy the outer container)", .{ callee_name, child_ty.fmt(self.zcu) });
                    }
                } else if (is_from_array_list and ai == 1 and ZestCommon.isArrayListStruct(child_ty, self.zcu)) {
                    for (arg_origins.items) |cand| {
                        try self.checkOwnerNotMovedByPlace(cand, child_ty, callee_name);
                    }
                    if (arg_origins.items.len > 1 or arg_has_unknown) {
                        var has_local_owner = arg_has_unknown;
                        for (arg_origins.items) |cand| {
                            if (cand.root == .alloc and !self.placeIsIndirectOwnerTarget(cand)) {
                                has_local_owner = true;
                                break;
                            }
                        }
                        if (has_local_owner) {
                            return self.fail("zest.core.unsupported_op: cannot pass multi-origin pointer to 'OwnedSlice.fromArrayList' on local ArrayList '{f}' (would leave unselected list in an indeterminate ownership state)", .{child_ty.fmt(self.zcu)});
                        }
                    }
                    // `OwnedSlice.fromArrayList` drains `list` into `.empty` on success while
                    // leaving `list` intact on OOM: revert a local `list` to `.uninit` on the
                    // happy path and restore ONLY keys that were actually live on the error branch.
                    if (self.resolvePlace(arg)) |ap| {
                        if (ap.root == .alloc and !self.isIndirectOwnerPtr(arg)) {
                            const restored = self.snapshotLiveOwnerKeysForPlace(ap);
                            self.revertOwnerToUninit(ap);
                            if (ret_ty.zigTypeTag(self.zcu) == .error_union and !restored.isEmpty()) {
                                try self.err_restored_owners.put(self.zcu.gpa, inst, restored);
                            }
                        }
                    }
                } else if (is_zest_replace and ai == 0 and arg_refs.len >= 2) {
                    if (child_ty.zigTypeTag(self.zcu) != .optional) {
                        for (arg_origins.items) |cand| {
                            try self.checkOwnerNotMovedByPlace(cand, child_ty, callee_name);
                        }
                    }
                    if (isHeapOwnerType(child_ty, self.zcu) and (arg_origins.items.len > 1 or arg_has_unknown)) {
                        var has_local_owner = arg_has_unknown;
                        for (arg_origins.items) |cand| {
                            if (cand.root == .alloc and !self.placeIsIndirectOwnerTarget(cand)) {
                                has_local_owner = true;
                                break;
                            }
                        }
                        if (has_local_owner) {
                            return self.fail("zest.core.unsupported_op: cannot pass multi-origin pointer to 'std.zest.replace' on local affine owner '{f}' (would leave unselected owner in an indeterminate state)", .{child_ty.fmt(self.zcu)});
                        }
                    }
                    // When replacing a directly tracked local slot/struct/array, update its
                    // sub-owner states from `arg_refs[1]` so installing a live owner into a
                    // previously `.uninit`/`.moved` local slot is tracked for leak detection.
                    if (self.resolvePlace(arg)) |ap| {
                        if (ap.root == .alloc and !self.isIndirectOwnerPtr(arg)) {
                            try self.markOwnerReplacedByPlace(ap, arg_refs[1]);
                        }
                    }
                } else {
                    for (arg_origins.items) |cand| {
                        try self.checkOwnerNotMovedByPlace(cand, child_ty, callee_name);
                    }
                    if (ai == 0 and is_std and isUringMethod(fqn, callee_name, "init") and ZestCommon.isStdZestUring(child_ty, self.zcu)) {
                        if (arg_origins.items.len != 1 or arg_has_unknown) {
                            return self.fail("zest.core.unsupported_op: cannot call std.zest.Uring.init through multi-origin or unknown pointer (initialize a single local 'var rt: std.zest.Uring = .uninit;' directly)", .{});
                        }
                        const ap = arg_origins.items[0];
                        if (ap.root != .alloc or self.isIndirectOwnerPtr(arg)) {
                            return self.fail("zest.core.leak: cannot call std.zest.Uring.init on borrowed parameter or indirect pointer (initialize a local 'var rt: std.zest.Uring = .uninit;' instead)", .{});
                        }
                        const path = extractOwnerPath(ap);
                        if (path.has_dyn_elem or path.truncated or path.is_indirect) {
                            return self.fail("zest.core.unsupported_op: cannot statically track std.zest.Uring.init through dynamic array index or deep/indirect path (initialize a direct local 'var rt: std.zest.Uring = .uninit;')", .{});
                        }
                        if (self.hasOwnerEntries(ap.root.alloc)) {
                            const prefix = path.slice();
                            var oit = self.owners.iterator();
                            while (oit.next()) |kv| {
                                if (kv.key_ptr.alloc != ap.root.alloc) continue;
                                if (!(kv.key_ptr.matchesPrefix(prefix) or kv.key_ptr.isStrictAncestorOf(prefix))) continue;
                                if (!self.ownerKeyContainsUring(kv.key_ptr.*)) continue;
                                if (kv.value_ptr.* == .live or kv.value_ptr.* == .maybe_live) {
                                    return self.fail("zest.core.leak: calling 'init' on an already-initialized std.zest.Uring would leak the active runtime (call deinit() first)", .{});
                                }
                            }
                        }
                        if (!self.promoteUninitOwnerToLive(ap)) {
                            return self.fail("zest.core.unsupported_op: cannot statically track std.zest.Uring.init on union or large-array (>64) element (initialize a direct local 'var rt: std.zest.Uring = .uninit;')", .{});
                        }
                        if (ret_ty.zigTypeTag(self.zcu) == .error_union) {
                            try self.err_uninit_owners.put(self.zcu.gpa, inst, ap);
                        }
                    } else if (!ZestCommon.isStdZestUring(child_ty, self.zcu)) {
                        if (self.resolvePlace(arg)) |ap| {
                            if (ai == 0 and arg_ty.ptrIsMutable(self.zcu) and isDirectHeapOwnerType(child_ty, self.zcu)) {
                                if (self.promoteUninitOwnerToLive(ap) and ret_ty.zigTypeTag(self.zcu) == .error_union) {
                                    try self.err_uninit_owners.put(self.zcu.gpa, inst, ap);
                                }
                            }
                        }
                    }
                }
            } else if (isHeapOwnerType(arg_ty, self.zcu)) {
                if (self.hasPendingFutureBorrows(arg)) {
                    return self.fail("zest.core.dangling_return: cannot pass Future '{f}' holding active spawned borrows by value (store in a local variable and await/cancel in this scope)", .{arg_ty.fmt(self.zcu)});
                }
                const owner_load_ptr = self.unwrapOwnerLoadOperand(arg);
                const src_place_opt: ?Place = if (owner_load_ptr) |src_ptr|
                    self.resolvePlace(src_ptr)
                else
                    self.resolvePlace(arg);
                if (src_place_opt) |src_p| {
                    if (is_mut_borrow_std_recv) {
                        const is_param_ro = src_p.root == .param and !(self.param_is_mut.get(src_p.root.param) orelse true);
                        const load_ptr_is_const = if (owner_load_ptr) |src_ptr| blk_lc: {
                            const spt = self.air.typeOf(src_ptr, ip);
                            break :blk_lc spt.zigTypeTag(self.zcu) == .pointer and spt.ptrInfo(self.zcu).flags.is_const;
                        } else false;
                        if (src_p.readonly_view or is_param_ro or load_ptr_is_const) {
                            return self.fail("zest.core.const_interior_mut: cannot pass *const view/owner to mutating call '{s}'", .{callee_name});
                        }
                        try self.checkOwnerNotMovedByPlace(src_p, arg_ty, callee_name);
                    } else if (is_non_consuming_std_recv) {
                        try self.checkOwnerNotMovedByPlace(src_p, arg_ty, callee_name);
                    } else if (!(src_p.root == .param and owner_load_ptr == null and src_p.len == 0)) {
                        const restored = self.snapshotLiveOwnerKeysForPlace(src_p);
                        try self.markOwnerMovedByPlace(src_p, arg_ty, "zest.core.use_after_move: passing already moved owner '{f}' by value");
                        if (is_std and ret_ty.zigTypeTag(self.zcu) == .error_union and !restored.isEmpty()) {
                            try self.err_restored_owners.put(self.zcu.gpa, inst, restored);
                        }
                    } else if (is_std and ret_ty.zigTypeTag(self.zcu) == .error_union and arg_was_ssa_owner) {
                        // A direct by-value `.arg` owner tracked in `ssa_owners` (e.g.
                        // after a read-only const spill `b.get()`) is NOT freed by `std`
                        // on OOM: restore it in `ssa_owners` on the error branch so Core
                        // Zest reports the leak unless the error path frees it.
                        if (arg.toIndex()) |arg_i| {
                            try self.err_restored_owners.put(self.zcu.gpa, inst, .{
                                .ssa_inst = arg_i,
                                .ssa_loc = arg_ssa_loc,
                            });
                        }
                    }
                } else if (is_mut_borrow_std_recv) {
                    // An unplaced SSA owner (`const m = makeMap(gpa)` or temporary) has no
                    // addressable mutable place to anchor an exclusive borrow against.
                    return self.fail("zest.core.const_interior_mut: cannot mutably borrow temporary or const SSA owner via '{s}'", .{callee_name});
                } else if (is_non_consuming_std_recv) {
                    const ret_u = classifyType(ret_ty, self.zcu);
                    if (ret_u == .ref or ret_u == .view) {
                        return self.fail("zest.core.dangling_return: cannot borrow view '{f}' from temporary or unplaced SSA owner via '{s}'", .{ ret_ty.fmt(self.zcu), callee_name });
                    }
                } else if (is_std and ret_ty.zigTypeTag(self.zcu) == .error_union and arg_was_ssa_owner) {
                    // An unnamed temporary SSA owner passed to a fallible `std` insert
                    // (`try list.append(alloc, try Box(u32).init(alloc, 1))`) cannot be freed
                    // by the caller on OOM; restore it in `ssa_owners` on the error path so
                    // Core Zest reports the leak.
                    if (arg.toIndex()) |arg_i| {
                        try self.err_restored_owners.put(self.zcu.gpa, inst, .{
                            .ssa_inst = arg_i,
                            .ssa_loc = arg_ssa_loc,
                        });
                    }
                }
            }
            // Enforce initialized-Uring invariant for EVERY argument type that can
            // reach a `std.zest.Uring` (`*Uring`, `*const Uring`, `?*const Uring`,
            // `View = struct { r: *const Uring }`, `*const View`, etc.), excluding
            // `Uring.init` (which initializes `.uninit`) and `Uring.deinit` (handled
            // by `markOwnerDestroyedByPlace`).
            const is_uring_init_arg = ai == 0 and is_std and isUringMethod(fqn, callee_name, "init") and
                arg_ty.zigTypeTag(self.zcu) == .pointer and ZestCommon.isStdZestUring(arg_ty.childType(self.zcu), self.zcu);
            if (!is_uring_init_arg and !(ai == 0 and is_destroy_call) and typeCanReachUring(arg_ty, self.zcu)) {
                if (arg_has_unknown) {
                    return self.fail("zest.core.use_after_move: cannot statically verify initialization state of std.zest.Uring in call to '{s}'", .{callee_name});
                }
                for (arg_origins.items) |cand| {
                    try self.checkPlaceUringInitialized(cand, callee_name, 0);
                }
                if (arg_ty.zigTypeTag(self.zcu) == .pointer) {
                    if (self.resolveAllocRoot(arg)) |arg_slot| {
                        try self.checkPlaceUringInitialized(.{ .root = .{ .alloc = arg_slot } }, callee_name, 0);
                    }
                }
            }
        }

        // Clear Scope/Future/TaskGroup borrows when waitAll/deinit/await/cancel completes.
        if (arg_refs.len >= 1 and
            ((std.mem.eql(u8, callee_name, "waitAll") or std.mem.eql(u8, callee_name, "deinit")) or
                is_async_await or is_async_cancel))
        {
            const recv_ty = self.air.typeOf(arg_refs[0], ip);
            if (recv_ty.zigTypeTag(self.zcu) == .pointer and
                (isStdZestScope(recv_ty.childType(self.zcu), self.zcu) or is_async_await or is_async_cancel))
            {
                if (self.resolvePlace(arg_refs[0])) |rp| {
                    self.clearScopeBorrows(rp);
                }
            }
        }

        // Propagate Allocator borrows from ArenaAllocator / FixedBufferAllocator and containers using them.
        const ru = classifyType(ret_ty, self.zcu);
        if (is_alloc_getter and arg_refs.len >= 1) {
            // Collect ALL origin places (including `alt_places` from conditional branches like
            // `const chosen = if (cond) &sim1 else &sim2; const io = chosen.io();`) so every
            // candidate backing owner/FBA buffer is tracked.
            var getter_origins: std.ArrayListUnmanaged(Place) = .empty;
            defer getter_origins.deinit(self.zcu.gpa);
            var getter_unknown = false;
            try self.collectRefOriginPlaces(arg_refs[0], false, &getter_origins, &getter_unknown);
            for (getter_origins.items) |ap| {
                if (self.isRefSpillSlotWithAltPlaces(ap)) continue;
                try self.recordAllocatorOriginForInst(inst, inst, ap);
                if (ap.root == .alloc) {
                    if (self.slot_places.get(ap.root.alloc)) |fba_buf| {
                        try self.recordAllocatorOriginForInst(inst, inst, fba_buf);
                    }
                }
            }
        } else if ((!isDestroyMethod(callee_name) and !is_zest_destroy_helper and !is_provided_packet_release) and !is_async_await and !is_async_cancel) {
            // Also include direct `*SimIo` / `?*SimIo` / `*Uring` / `?*Uring` argument places
            // (including all `alt_places`) in `call_alloc_origins` so calls returning or writing
            // `std.Io`, `TaskHandle`, or `ProvidedPacket` propagate the runtime borrow origin.
            for (arg_refs) |arg| {
                const aty = ZestCommon.unwrapOptAndErr(self.air.typeOf(arg, ip), self.zcu);
                if (!ZestCommon.isPoisonOrNone(aty) and aty.zigTypeTag(self.zcu) == .pointer and
                    (ZestCommon.isStdZestSimIo(aty.childType(self.zcu), self.zcu) or
                        ZestCommon.isStdZestUring(aty.childType(self.zcu), self.zcu)))
                {
                    var sim_origins: std.ArrayListUnmanaged(Place) = .empty;
                    defer sim_origins.deinit(self.zcu.gpa);
                    var sim_unknown = false;
                    try self.collectRefOriginPlaces(arg, false, &sim_origins, &sim_unknown);
                    for (sim_origins.items) |sp| {
                        if (self.isRefSpillSlotWithAltPlaces(sp)) continue;
                        try self.appendUniquePlace(&call_alloc_origins, sp);
                    }
                }
            }
            if (call_alloc_origins.items.len > 0) {
                if (!is_box_consuming) {
                    for (arg_refs, 0..) |arg, ai| {
                        const a_ty = self.air.typeOf(arg, ip);
                        if (!ZestCommon.isPoisonOrNone(a_ty) and a_ty.zigTypeTag(self.zcu) == .pointer and a_ty.ptrIsMutable(self.zcu)) {
                            if (self.resolveAllocRoot(arg)) |recv_alloc| {
                                const recv_can_hold_io = typeCanContainIoOrTask(a_ty.childType(self.zcu), self.zcu);
                                for (call_alloc_origins.items) |ao| {
                                    if (self.isSimIoOriginPlace(ao)) {
                                        if (!recv_can_hold_io) continue;
                                        if (ao.root == .alloc and ao.root.alloc == recv_alloc) continue;
                                    } else if (ai != 0) {
                                        continue;
                                    }
                                    try self.recordAllocatorOriginForInst(recv_alloc, recv_alloc, ao);
                                }
                            }
                        }
                    }
                }
                if (ru == .owner or ru == .ref or ru == .view) {
                    const ret_can_hold_io = typeCanContainIoOrTask(ret_ty, self.zcu);
                    for (call_alloc_origins.items) |ao| {
                        if (self.isSimIoOriginPlace(ao) and !ret_can_hold_io) continue;
                        try self.recordAllocatorOriginForInst(inst, inst, ao);
                    }
                }
            }
            // When a helper returns a `std.Io` or composite/task type containing `std.Io`
            // (e.g. `fn getIo(sim: *SimIo) std.Io`, `getIoOpt(?*SimIo)`, or `getIoHolder(Holder)`),
            // link the returned value back to the callee's single borrow-source parameter
            // (`borrow_src_idx`) including transitive inner references so caller-side `sim.deinit()`
            // sees the live borrow.
            if (typeCanContainIoOrTask(ret_ty, self.zcu) and arg_refs.len > 0) {
                const io_borrow_src_idx: ?usize = blk_ibs: {
                    for (arg_refs, 0..) |arg, ai| {
                        const eff_ty: Type = if (ai < callee_param_types.len) blk_pt: {
                            const pty: Type = .fromInterned(callee_param_types[ai]);
                            break :blk_pt if (!ZestCommon.isPoisonOrNone(pty)) pty else self.air.typeOf(arg, ip);
                        } else self.air.typeOf(arg, ip);
                        const au = classifyType(eff_ty, self.zcu);
                        if (au == .ref or au == .view or au == .owner) break :blk_ibs ai;
                    }
                    break :blk_ibs null;
                };
                if (io_borrow_src_idx) |bsi| {
                    const borrow_arg = arg_refs[bsi];
                    const bty = self.air.typeOf(borrow_arg, ip);
                    const bu = classifyType(bty, self.zcu);
                    if (bu == .ref or bu == .view) {
                        var src_origins: std.ArrayListUnmanaged(Place) = .empty;
                        defer src_origins.deinit(self.zcu.gpa);
                        var src_aos: std.ArrayListUnmanaged(Place) = .empty;
                        defer src_aos.deinit(self.zcu.gpa);
                        var src_unknown = false;
                        try self.collectRefOriginPlaces(borrow_arg, false, &src_origins, &src_unknown);
                        try self.expandTransitiveSpawnBorrows(&src_origins, &src_aos, &src_unknown);
                        for (src_origins.items) |p0| {
                            if (self.isRefSpillSlotWithAltPlaces(p0)) continue;
                            try self.recordAllocatorOriginForInst(inst, inst, p0);
                        }
                        for (src_aos.items) |ao0| {
                            try self.recordAllocatorOriginForInst(inst, inst, ao0);
                        }
                    }
                }
            }
        }

        // Propagate single-source borrow return from the first Ref/View/Owner argument
        // (matching callee's borrow_src_param) & track heap owner results.
        // Also propagate shared borrows onto affine `RefCell(T).Ref` / `RefMut` guards so
        // the borrowed `RefCell` / enclosing `Rc` stays pinned until the guard is deinited.
        const ret_is_refcell_guard = typeContainsRefCellGuard(ret_ty, self.zcu);
        const is_refcell_guard_get_mut = is_std and ZestCommon.fqnOuterMatchesPrefix(fqn, "zest.RefCell(") and
            std.mem.eql(u8, callee_name, "get") and arg_refs.len >= 1 and blk_rgm: {
            const bty = ZestCommon.unwrapOptAndErr(self.air.typeOf(arg_refs[0], ip), self.zcu);
            break :blk_rgm !ZestCommon.isPoisonOrNone(bty) and bty.zigTypeTag(self.zcu) == .pointer and
                ZestCommon.isStdZestRefCellRefMut(bty.childType(self.zcu), self.zcu);
        };
        const is_refcell_guard_get_const = is_std and ZestCommon.fqnOuterMatchesPrefix(fqn, "zest.RefCell(") and
            (std.mem.eql(u8, callee_name, "get") or std.mem.eql(u8, callee_name, "getConst")) and
            !is_refcell_guard_get_mut and arg_refs.len >= 1 and blk_rgc: {
            const bty = ZestCommon.unwrapOptAndErr(self.air.typeOf(arg_refs[0], ip), self.zcu);
            break :blk_rgc !ZestCommon.isPoisonOrNone(bty) and bty.zigTypeTag(self.zcu) == .pointer and
                ZestCommon.isStdZestRefCellGuard(bty.childType(self.zcu), self.zcu);
        };
        const is_refcell_guard_get = is_refcell_guard_get_mut or is_refcell_guard_get_const;
        if ((ru == .ref or ru == .view or ret_is_refcell_guard) and arg_refs.len > 0) {
            const borrow_src_idx: ?usize = blk_bs: {
                for (arg_refs, 0..) |arg, ai| {
                    const eff_ty: Type = if (ai < callee_param_types.len) blk_pt: {
                        const pty: Type = .fromInterned(callee_param_types[ai]);
                        break :blk_pt if (!ZestCommon.isPoisonOrNone(pty)) pty else self.air.typeOf(arg, ip);
                    } else self.air.typeOf(arg, ip);
                    const au = classifyType(eff_ty, self.zcu);
                    if (au == .ref or au == .view or au == .owner) break :blk_bs ai;
                }
                break :blk_bs null;
            };
            if (borrow_src_idx) |bsi| {
                const borrow_arg = arg_refs[bsi];
                const is_io_reader_buf_view = is_std and isIoReaderBufferViewMethod(callee_name) and blk_rv: {
                    const bty = ZestCommon.unwrapOptAndErr(self.air.typeOf(borrow_arg, ip), self.zcu);
                    const bbase = if (!ZestCommon.isPoisonOrNone(bty) and bty.zigTypeTag(self.zcu) == .pointer)
                        bty.childType(self.zcu)
                    else
                        bty;
                    break :blk_rv ZestCommon.isIoReaderType(bbase, self.zcu) or ZestCommon.fqnMatchesPrefix(fqn, "Io.Reader.");
                };
                if (!is_zest_arena_alloc and !is_refcell_guard_get) {
                    if (self.resolveAllocRoot(borrow_arg)) |arg0_slot| {
                        if (!self.slot_places.contains(arg0_slot) or self.countBorrowsForHolder(arg0_slot) > 1) {
                            try self.copyBorrowsToHolder(arg0_slot, inst);
                        }
                        try self.copyAltPlacesToInst(arg0_slot, inst);
                    }
                    if (borrow_arg.toIndex()) |a0i| {
                        try self.copyAltPlacesToInst(a0i, inst);
                    }
                }
                var arg0_origins: std.ArrayListUnmanaged(Place) = .empty;
                defer arg0_origins.deinit(self.zcu.gpa);
                var arg0_unknown = false;
                try self.collectRefOriginPlaces(borrow_arg, false, &arg0_origins, &arg0_unknown);
                // When `borrow_arg` is `&view_var` (e.g. `var it = map.iterator(); it.next()`
                // or a local view-holder cursor), unwrap any whole-slot `Place(.alloc)` entry
                // through `slot_places[slot]` and `alt_places[slot]` so returned borrows anchor
                // onto the underlying container (`map`).
                //
                // Soundness for non-`std` functions and `zest.interface.*` coercions:
                // Unlike audited `std` iterators/cursors (`it.next()`, `out.written()`), a
                // user method taking `*View`/`*const View` or an interface fat pointer `&view_var`
                // can point directly at `view_var`'s own stack slot (e.g. `&self.pos` or
                // `const s: ByteStream = &reader`). Retain `raw_p0` alongside the unwrapped
                // backing places (marking backing places `readonly_view = true` when `View`
                // holds only read-only borrows so multiple cursors over the same slice can
                // coexist while still blocking dangling returns and cursor aliasing).
                //
                // For `RefCell.{Ref,RefMut}.{get,getConst}`, NEVER unwrap the guard's backing
                // `RefCell`/`Rc` slot: the returned `*T` / `*const T` MUST borrow directly from
                // the guard itself so `guard.deinit()` and aliased `guard.get()` calls conflict
                // statically while sibling `tryBorrow()` calls on the underlying `RefCell`/`Rc`
                // remain allowed to compile.
                const drop_cursor_slot_on_unwrap = is_std and !ZestCommon.fqnMatchesPrefix(fqn, "zest.interface.");
                const borrow_arg_ty = ZestCommon.unwrapOptAndErr(self.air.typeOf(borrow_arg, ip), self.zcu);
                const borrow_arg_ro_view_ptr = !ZestCommon.isPoisonOrNone(borrow_arg_ty) and
                    borrow_arg_ty.zigTypeTag(self.zcu) == .pointer and
                    !ZestCommon.typeCanContainMutablePtrOrSlice(borrow_arg_ty.childType(self.zcu), self.zcu);
                var unwrapped_origins: std.ArrayListUnmanaged(Place) = .empty;
                defer unwrapped_origins.deinit(self.zcu.gpa);
                for (arg0_origins.items) |raw_p0| {
                    if (!is_refcell_guard_get and raw_p0.root == .alloc and raw_p0.len == 0) {
                        const slot = raw_p0.root.alloc;
                        if (self.unknown_origin_insts.contains(slot)) {
                            arg0_unknown = true;
                        }
                        if (self.slot_places.get(slot)) |sp| {
                            if (!drop_cursor_slot_on_unwrap) {
                                try self.appendUniquePlace(&unwrapped_origins, raw_p0);
                            }
                            var up = sp;
                            up.readonly_view = up.readonly_view or raw_p0.readonly_view or borrow_arg_ro_view_ptr;
                            if (!drop_cursor_slot_on_unwrap and borrow_arg_ro_view_ptr) {
                                up.transitive_ro_backing = true;
                            }
                            try self.appendUniquePlace(&unwrapped_origins, up);
                            if (self.alt_places.get(slot)) |alts| {
                                for (alts.items) |ap| {
                                    var uap = ap;
                                    uap.readonly_view = uap.readonly_view or raw_p0.readonly_view or borrow_arg_ro_view_ptr;
                                    if (!drop_cursor_slot_on_unwrap and borrow_arg_ro_view_ptr) {
                                        uap.transitive_ro_backing = true;
                                    }
                                    try self.appendUniquePlace(&unwrapped_origins, uap);
                                }
                            }
                            continue;
                        }
                    }
                    try self.appendUniquePlace(&unwrapped_origins, raw_p0);
                }
                if (arg0_unknown) {
                    try self.unknown_origin_insts.put(self.zcu.gpa, inst, {});
                }
                for (unwrapped_origins.items, 0..) |p0, oi| {
                    var rp = p0;
                    if (mal_col) |col| _ = rp.push(.{ .mal_col = col });
                    if (is_heap_deref_borrow) {
                        if (!rp.push(.heap_deref)) rp.truncated = true;
                    }
                    if (is_zest_arena_alloc) {
                        if (!rp.push(.{ .arena_alloc = @backingInt(inst) })) rp.truncated = true;
                    }
                    if (is_io_reader_buf_view) {
                        rp.readonly_view = true;
                    }
                    const param_readonly = p0.root == .param and !(self.param_is_mut.get(p0.root.param) orelse true);
                    const ph_opt = p0.holder orelse (if (p0.root == .alloc) p0.root.alloc else null);
                    if (ph_opt) |ph| {
                        if (ph != inst and !self.borrow_parent.contains(inst)) {
                            try self.borrow_parent.put(self.zcu.gpa, inst, ph);
                        }
                    }
                    rp.holder = inst;
                    if (ret_is_refcell_guard) {
                        // A `RefCell` borrow guard holds a shared borrow on its `RefCell`/`Rc`
                        // so multiple dynamic `borrow`/`tryBorrow`/`borrowMut` calls compile
                        // while any move/write/`deinit` on the `RefCell`/`Rc` is rejected.
                        rp.readonly_view = false;
                        rp.is_mut = false;
                    } else if (is_refcell_guard_get_mut) {
                        // `RefMut.get()` dynamically proved exclusive interior access; clear any
                        // inherited `readonly_view` and borrow the `RefMut` guard mutably so
                        // simultaneous `g.get()` calls conflict statically.
                        rp.readonly_view = false;
                        rp.is_mut = true;
                    } else if (is_refcell_guard_get_const) {
                        // `Ref.get()` and `RefMut.getConst()` always yield a read-only interior
                        // borrow anchored on the guard (`readonly_view = true`).
                        rp.readonly_view = true;
                        rp.is_mut = false;
                    } else {
                        // Derive mutability of the returned borrow from the return type itself:
                        // - Optional/error-union wrappers around mutable pointers/entries (`?*V`,
                        //   `?Entry`, `[]V`) keep `is_mut = true` (e.g. `getPtr`, `getEntry`, `values`).
                        // - Purely read-only returned views (`?Record { payload: []const u8 }`,
                        //   `[]const u8`) downgrade to a shared borrow (`is_mut = false`).
                        // - `std.Io.Reader.fixed(buf)` borrows `buf` as a shared read-only view
                        //   (`is_mut = false`) because its buffer views are `readonly_view = true`
                        //   and direct `.buffer` field access is forbidden by the Type Wall, while
                        //   concurrent mutation of `buf` is still rejected as `alias_conflict`.
                        // - `*const` / `readonly_view` receivers never yield a mutable borrow.
                        const ret_unwrapped = ZestCommon.unwrapOptAndErr(ret_ty, self.zcu);
                        const ret_is_ro_const_owner = self.isConstPtrToViewOrOwner(ret_unwrapped) or
                            self.isReadOnlyConstOwnerContainerType(ret_ty);
                        if (ret_is_ro_const_owner) {
                            rp.readonly_view = true;
                        }
                        const is_io_reader_fixed = is_std and
                            std.mem.eql(u8, callee_name, "fixed") and
                            ZestCommon.isIoReaderType(ret_unwrapped, self.zcu);
                        const ret_is_mut_capable = ZestCommon.typeCanContainMutablePtrOrSlice(ret_ty, self.zcu) and
                            !(!isHeapOwnerType(ret_ty, self.zcu) and isReadOnlyViewOrConstOwnerPtrType(ret_ty, self.zcu));
                        rp.is_mut = ret_is_mut_capable and
                            !rp.readonly_view and
                            !is_io_reader_fixed and
                            !(mal_col != null and param_readonly) and
                            !(ZestCommon.isMultiArrayListSliceStruct(ret_unwrapped, self.zcu) and param_readonly);
                    }
                    if (oi == 0 and !self.ssa_places.contains(inst)) {
                        try self.ssa_places.put(self.zcu.gpa, inst, rp);
                    } else {
                        try self.addAltPlaceForInst(inst, rp);
                    }
                    try self.recordBorrow(inst, rp);
                }
                try self.ensureActiveBorrowsForAltPlaces(inst);
            }
        }
        if (isHeapOwnerType(ret_ty, self.zcu)) {
            try self.addSsaOwner(inst);
        }
    }

    fn ensureActiveBorrowsForAltPlaces(self: *CoreChecker, inst: Air.Inst.Index) !void {
        const eff_holder = if (self.ssa_places.get(inst)) |sp|
            (sp.holder orelse inst)
        else if (self.slot_places.get(inst)) |sp|
            (sp.holder orelse inst)
        else
            inst;
        const inst_exp = self.last_use.get(inst) orelse 0;
        if (self.alt_places.get(inst)) |alts| {
            for (alts.items) |alt| {
                var ap = alt;
                ap.holder = eff_holder;
                var has_b = false;
                for (self.active_borrows.items) |*b| {
                    if (b.holder == eff_holder and b.named_borrow == null and !b.is_reservation and Place.eql(b.place, ap)) {
                        if (inst_exp > b.expires_at) {
                            b.expires_at = inst_exp;
                            b.exp_inst = if (inst != eff_holder) inst else null;
                        }
                        has_b = true;
                        break;
                    }
                }
                if (!has_b) try self.recordBorrowExp(eff_holder, inst, ap);
            }
        }
    }

    fn checkLoopBackedge(self: *CoreChecker, target_loop: Air.Inst.Index) Zcu.SemaError!void {
        const ip = &self.zcu.intern_pool;
        var ri: usize = self.loop_snapshots.items.len;
        while (ri > 0) {
            ri -= 1;
            const e = &self.loop_snapshots.items[ri];
            if (e.loop_inst != target_loop) continue;
            var it = self.owners.iterator();
            while (it.next()) |kv| {
                const owner_key = kv.key_ptr.*;
                const cur_st = kv.value_ptr.*;
                const entry_st = e.entry_owners.get(owner_key) orelse .uninit;
                // Reject any loop iteration that transitions an outer affine owner toward a
                // consumed/cancelled state, including `.live_or_awaited -> .maybe_live` and
                // `.awaited -> .moved`/`.uninit_or_moved` (which would otherwise permit a
                // second `cancel()` on iteration 2 of a Future/TaskGroup).
                const moved_across_loop =
                    (entry_st.needsDeinit() and (!cur_st.needsDeinit() or
                        (entry_st == .live and (cur_st == .maybe_live or cur_st == .live_or_awaited)) or
                        (entry_st == .live_or_awaited and cur_st == .maybe_live))) or
                    (entry_st == .awaited and (cur_st == .moved or cur_st == .uninit_or_moved));
                if (moved_across_loop) {
                    return self.fail("zest.core.loop_move: outer affine owner '{f}' moved/freed across loop backedge", .{
                        self.air.typeOfIndex(owner_key.alloc, ip).childType(self.zcu).fmt(self.zcu),
                    });
                }
                if (!entry_st.needsDeinit() and cur_st.needsDeinit()) {
                    const loop_pos = self.def_pos.get(target_loop) orelse 0;
                    const alloc_pos = self.def_pos.get(owner_key.alloc) orelse 0;
                    if (alloc_pos > loop_pos) {
                        return self.fail("zest.core.leak: loop-local affine owner '{f}' is still live at loop backedge (add 'defer x.deinit(...)' or move before next iteration)", .{
                            self.air.typeOfIndex(owner_key.alloc, ip).childType(self.zcu).fmt(self.zcu),
                        });
                    }
                    for (e.stored_owners.items) |sk| {
                        if (OwnerKey.eql(sk, owner_key)) {
                            return self.fail("zest.core.leak: outer affine owner '{f}' overwritten inside loop without deinit across backedge", .{
                                self.air.typeOfIndex(owner_key.alloc, ip).childType(self.zcu).fmt(self.zcu),
                            });
                        }
                    }
                }
            }
            var csit = self.consumed_ssa_owners.keyIterator();
            while (csit.next()) |ck| {
                if (e.entry_consumed_ssa.contains(ck.*)) continue;
                const loop_pos = self.def_pos.get(target_loop) orelse 0;
                const def_pos = self.def_pos.get(ck.*) orelse 0;
                if (def_pos < loop_pos) {
                    return self.fail("zest.core.loop_move: outer affine owner '{f}' moved/freed across loop backedge", .{
                        self.air.typeOfIndex(ck.*, ip).fmt(self.zcu),
                    });
                }
            }
            for (self.scope_borrows.items) |sb| {
                var existed = false;
                for (e.entry_scope_borrows.items) |esb| {
                    if (ScopeBorrow.eql(esb, sb)) {
                        existed = true;
                        break;
                    }
                }
                if (existed) continue;
                for (e.loop_mut_places.items) |mp| {
                    if (mp.allow_sync and sb.is_sync) continue;
                    if (Place.overlaps(mp.place, sb.place)) {
                        return self.fail("zest.core.alias_conflict: mutating place borrowed by active concurrent task/scope across loop backedge", .{});
                    }
                }
            }
            break;
        }
    }

    fn reserveStoreLhsPlace(self: *CoreChecker, inst: Air.Inst.Index, pos: u32) Zcu.SemaError!void {
        const info = self.store_lhs_insts.get(inst) orelse return;
        if (info.count != 1 or info.store_pos <= pos + 1) return;
        const ip = &self.zcu.intern_pool;
        const res_ty = self.air.typeOfIndex(inst, ip);
        if (res_ty.zigTypeTag(self.zcu) == .pointer and !res_ty.ptrInfo(self.zcu).flags.is_const) {
            if (self.resolvePlace(inst.toRef())) |p| {
                const lhs_parent: ?Air.Inst.Index = blk_lp: {
                    if (self.storeLhsChainParent(inst)) |parent_ref| {
                        if (parent_ref.toIndex()) |parent_inst| {
                            for (self.active_borrows.items) |b| {
                                if (b.holder == parent_inst and b.is_reservation and pos <= b.expires_at) {
                                    break :blk_lp parent_inst;
                                }
                            }
                        }
                    }
                    break :blk_lp p.holder;
                };
                if (lhs_parent) |ph| {
                    if (ph != inst and !self.borrow_parent.contains(inst)) {
                        try self.borrow_parent.put(self.zcu.gpa, inst, ph);
                    }
                }
                var rp = p;
                rp.holder = inst;
                rp.is_mut = true;
                try self.checkAccessAgainstAllBorrows(rp, pos, false);
                try self.recordBorrowReservation(inst, rp, info.store_pos - 1);
            }
        }
    }

    // --- Main checker walk (returns true iff path terminates without falling through) ---

    fn unwrapStructFieldPtrInst(self: *const CoreChecker, inst: Air.Inst.Index) ?struct { base: Air.Inst.Ref, field_idx: u32 } {
        const idx = @backingInt(inst);
        const tag = self.air.instructions.items(.tag)[idx];
        const data = self.air.instructions.items(.data)[idx];
        return switch (tag) {
            .struct_field_ptr => blk: {
                const sf = self.air.extraData(Air.StructField, data.ty_pl.payload).data;
                break :blk .{ .base = sf.struct_operand, .field_idx = sf.field_index };
            },
            .struct_field_ptr_index_0 => .{ .base = data.ty_op.operand, .field_idx = 0 },
            .struct_field_ptr_index_1 => .{ .base = data.ty_op.operand, .field_idx = 1 },
            .struct_field_ptr_index_2 => .{ .base = data.ty_op.operand, .field_idx = 2 },
            .struct_field_ptr_index_3 => .{ .base = data.ty_op.operand, .field_idx = 3 },
            else => null,
        };
    }

    /// Scans AIR after `prescanBody` to identify exact compiler-synthesized interface
    /// vtable dispatch chains (`iface.method(args...)`). Each intermediate instruction
    /// (`struct_field_ptr` on `ptr`/`vtable`, loads, optional const-widening `ptr_cast`)
    /// must have use-count == 1 so raw `*anyopaque` / `*const fn` values can never escape
    /// outside the single verified `.call` site.
    fn prescanInterfaceDispatches(self: *CoreChecker) !void {
        if (self.zcu.interface_types.count() == 0) return;
        const gpa = self.zcu.gpa;
        const ip = &self.zcu.intern_pool;
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        const inst_len = self.air.instructions.len;

        for (0..inst_len) |idx| {
            switch (tags[idx]) {
                .call, .call_always_tail, .call_never_tail, .call_never_inline => {},
                else => continue,
            }
            const call_inst: Air.Inst.Index = @fromBackingInt(@intCast(idx));
            const call = self.air.unwrapCall(call_inst);
            if (call.args.len < 1) continue;

            // Match callee chain: load(struct_field_ptr(load(struct_field_ptr_index_1(iface_ptr)), method_idx))
            const fn_ptr_load = call.callee.toIndex() orelse continue;
            if (tags[@backingInt(fn_ptr_load)] != .load or (self.direct_use_counts.get(fn_ptr_load) orelse 0) != 1) continue;

            const fn_ptr_ptr = datas[@backingInt(fn_ptr_load)].ty_op.operand.toIndex() orelse continue;
            if ((self.direct_use_counts.get(fn_ptr_ptr) orelse 0) != 1) continue;
            const fn_sf = self.unwrapStructFieldPtrInst(fn_ptr_ptr) orelse continue;

            const vtable_load = fn_sf.base.toIndex() orelse continue;
            if (tags[@backingInt(vtable_load)] != .load or (self.direct_use_counts.get(vtable_load) orelse 0) != 1) continue;

            const vtable_field_ptr = datas[@backingInt(vtable_load)].ty_op.operand.toIndex() orelse continue;
            if ((self.direct_use_counts.get(vtable_field_ptr) orelse 0) != 1) continue;
            const vt_sf = self.unwrapStructFieldPtrInst(vtable_field_ptr) orelse continue;
            if (vt_sf.field_idx != 1) continue;

            const iface_ptr = vt_sf.base;
            const iface_ptr_ty = self.air.typeOf(iface_ptr, ip);
            if (iface_ptr_ty.zigTypeTag(self.zcu) != .pointer or iface_ptr_ty.ptrSize(self.zcu) != .one) continue;
            const iface_ty = iface_ptr_ty.childType(self.zcu);
            const iface_info = self.zcu.interface_types.get(iface_ty.toIntern()) orelse continue;
            // Field 0 of `I.VTable` is always `_tag: u64`; method thunks live at `1 .. 1 + methods.len`.
            if (fn_sf.field_idx == 0 or fn_sf.field_idx - 1 >= iface_info.methods.len) continue;

            const vtable_ty = self.air.typeOfIndex(vtable_load, ip);
            if (vtable_ty.zigTypeTag(self.zcu) != .pointer or vtable_ty.childType(self.zcu).toIntern() != iface_info.vtable_ty) continue;

            // Match arg0 chain: [ptr_cast(*anyopaque -> *const anyopaque)] load(struct_field_ptr_index_0(iface_ptr))
            var opt_ptr_cast: ?Air.Inst.Index = null;
            var raw_ptr_ref = call.args[0];
            if (raw_ptr_ref.toIndex()) |r0i| {
                if (tags[@backingInt(r0i)] == .ptr_cast) {
                    if ((self.direct_use_counts.get(r0i) orelse 0) != 1) continue;
                    const src_ty = self.air.typeOf(datas[@backingInt(r0i)].ty_op.operand, ip);
                    const dst_ty = self.air.typeOfIndex(r0i, ip);
                    if (src_ty.zigTypeTag(self.zcu) != .pointer or dst_ty.zigTypeTag(self.zcu) != .pointer) continue;
                    if (src_ty.childType(self.zcu).toIntern() != .anyopaque_type or dst_ty.childType(self.zcu).toIntern() != .anyopaque_type) continue;
                    if (!dst_ty.ptrInfo(self.zcu).flags.is_const) continue;
                    opt_ptr_cast = r0i;
                    raw_ptr_ref = datas[@backingInt(r0i)].ty_op.operand;
                }
            }
            const raw_ptr_load = raw_ptr_ref.toIndex() orelse continue;
            if (tags[@backingInt(raw_ptr_load)] != .load or (self.direct_use_counts.get(raw_ptr_load) orelse 0) != 1) continue;

            const raw_ptr_field_ptr = datas[@backingInt(raw_ptr_load)].ty_op.operand.toIndex() orelse continue;
            if ((self.direct_use_counts.get(raw_ptr_field_ptr) orelse 0) != 1) continue;
            const raw_sf = self.unwrapStructFieldPtrInst(raw_ptr_field_ptr) orelse continue;
            if (raw_sf.field_idx != 0 or raw_sf.base != iface_ptr) continue;

            try self.iface_dispatch_calls.put(gpa, call_inst, .{
                .iface_ptr = iface_ptr,
                .iface_ty = iface_ty,
                .method_idx = fn_sf.field_idx - 1,
            });
            try self.iface_dispatch_insts.put(gpa, fn_ptr_load, {});
            try self.iface_dispatch_insts.put(gpa, fn_ptr_ptr, {});
            try self.iface_dispatch_insts.put(gpa, vtable_load, {});
            try self.iface_dispatch_insts.put(gpa, vtable_field_ptr, {});
            try self.iface_dispatch_insts.put(gpa, raw_ptr_load, {});
            try self.iface_dispatch_insts.put(gpa, raw_ptr_field_ptr, {});
            if (opt_ptr_cast) |ci| try self.iface_dispatch_insts.put(gpa, ci, {});
        }
    }

    /// Enforces Core Zest borrow, exclusivity, constness, Owner-move, and return-borrow
    /// rules for a verified interface vtable method call (`iface.method(user_args...)`).
    fn processInterfaceMethodCall(
        self: *CoreChecker,
        inst: Air.Inst.Index,
        pos: u32,
        disp: InterfaceDispatchInfo,
        user_args: []const Air.Inst.Ref,
        ret_ty: Type,
        callee_param_types: []const InternPool.Index,
    ) Zcu.SemaError!void {
        const ip = &self.zcu.intern_pool;
        const gpa = self.zcu.gpa;

        const iface_info = self.zcu.interface_types.get(disp.iface_ty.toIntern()).?;
        const method = iface_info.methods[disp.method_idx];
        const method_name = method.name.toSlice(ip);

        _ = try self.checkTypeAllowed(ret_ty, "interface call return value");
        try self.checkGlobalAccess(disp.iface_ptr);

        const ArgPlace = struct { place: Place, arg_idx: usize };
        var arg_places: [32]ArgPlace = undefined;
        var n_places: usize = 0;

        var ret_origins: std.ArrayListUnmanaged(Place) = .empty;
        defer ret_origins.deinit(gpa);
        var ret_has_unknown = false;

        // 1. Check receiver (`disp.iface_ptr`) and every backing concrete place across
        // all candidate origins (including conditional rvalue branches like
        // `(if (cond) I.from(&a) else I.from(&b)).method()` where each branch spills
        // its own fat-pointer `.alloc` slot).
        var recv_origins: std.ArrayListUnmanaged(Place) = .empty;
        defer recv_origins.deinit(gpa);
        var recv_has_unknown = false;
        try self.collectRefOriginPlaces(disp.iface_ptr, false, &recv_origins, &recv_has_unknown);

        for (recv_origins.items) |rp_raw| {
            if (rp_raw.readonly_view and !rp_raw.transitive_ro_backing and method.is_mut) {
                return self.fail("zest.core.const_interior_mut: cannot call mutating interface method '{s}' on *const view", .{method_name});
            }
            const is_whole_slot_iface = rp_raw.root == .alloc and !rp_raw.truncated and blk_wsi: {
                for (rp_raw.steps[0..rp_raw.len]) |step| {
                    if (step != .opt_payload and step != .err_payload) break :blk_wsi false;
                }
                break :blk_wsi true;
            };
            if (is_whole_slot_iface) {
                const slot = rp_raw.root.alloc;
                if (self.unknown_origin_insts.contains(slot)) recv_has_unknown = true;
                var slot_has_backing = false;
                if (self.slot_places.get(slot)) |sp| {
                    slot_has_backing = true;
                    const is_trob = sp.transitive_ro_backing or rp_raw.transitive_ro_backing;
                    if ((sp.readonly_view or rp_raw.readonly_view) and !is_trob and method.is_mut) {
                        return self.fail("zest.core.const_interior_mut: cannot call mutating interface method '{s}' on *const view", .{method_name});
                    }
                    var backing = sp;
                    backing.readonly_view = backing.readonly_view or rp_raw.readonly_view;
                    backing.transitive_ro_backing = is_trob;
                    const orig_holder = sp.holder orelse slot;
                    backing.holder = if (disp.iface_ptr.toIndex()) |ri|
                        (if (self.isBorrowDescendant(ri, orig_holder)) ri else orig_holder)
                    else
                        orig_holder;
                    backing.is_mut = method.is_mut and !is_trob;
                    try self.checkAccessAgainstAllBorrows(backing, pos, false);
                    if (n_places < arg_places.len) {
                        arg_places[n_places] = .{ .place = backing, .arg_idx = 0 };
                        n_places += 1;
                    }
                    if (backing.is_mut and backing.root == .alloc) {
                        try self.slot_all_static.put(gpa, backing.root.alloc, false);
                    }
                    try self.appendUniquePlace(&ret_origins, backing);
                }
                if (self.alt_places.get(slot)) |alts| {
                    if (alts.items.len > 0) slot_has_backing = true;
                    for (alts.items) |ap| {
                        const is_trob = ap.transitive_ro_backing or rp_raw.transitive_ro_backing;
                        if ((ap.readonly_view or rp_raw.readonly_view) and !is_trob and method.is_mut) {
                            return self.fail("zest.core.const_interior_mut: cannot call mutating interface method '{s}' on *const view", .{method_name});
                        }
                        var backing = ap;
                        backing.readonly_view = backing.readonly_view or rp_raw.readonly_view;
                        backing.transitive_ro_backing = is_trob;
                        const orig_holder = ap.holder orelse slot;
                        backing.holder = if (disp.iface_ptr.toIndex()) |ri|
                            (if (self.isBorrowDescendant(ri, orig_holder)) ri else orig_holder)
                        else
                            orig_holder;
                        backing.is_mut = method.is_mut and !is_trob;
                        try self.checkAccessAgainstAllBorrows(backing, pos, false);
                        if (n_places < arg_places.len) {
                            arg_places[n_places] = .{ .place = backing, .arg_idx = 0 };
                            n_places += 1;
                        }
                        if (backing.is_mut and backing.root == .alloc) {
                            try self.slot_all_static.put(gpa, backing.root.alloc, false);
                        }
                        try self.appendUniquePlace(&ret_origins, backing);
                    }
                }
                if (slot_has_backing) {
                    // Dispatching only reads the `{ ptr, vtable }` header slot itself.
                    var header_rp = rp_raw;
                    header_rp.is_mut = false;
                    try self.checkAccessAgainstAllBorrows(header_rp, pos, false);
                    continue;
                }
            }
            var rp = rp_raw;
            rp.is_mut = method.is_mut and !rp.transitive_ro_backing;
            try self.checkAccessAgainstAllBorrows(rp, pos, false);
            if (n_places < arg_places.len) {
                arg_places[n_places] = .{ .place = rp, .arg_idx = 0 };
                n_places += 1;
            }
            if (rp.is_mut and rp.root == .alloc) {
                try self.slot_all_static.put(gpa, rp.root.alloc, false);
            }
            try self.appendUniquePlace(&ret_origins, rp);
        }
        if (recv_has_unknown) ret_has_unknown = true;

        // 2. Check user arguments (`user_args[0..]`, corresponding to `callee_param_types[1..]`).
        try self.processInterfaceCallUserArgs(
            inst,
            pos,
            method_name,
            user_args,
            ret_ty,
            callee_param_types,
            &arg_places,
            &n_places,
            &ret_origins,
            &ret_has_unknown,
            false,
        );
    }

    /// Enforces Core Zest rules for a devirtualized comptime-known interface method call
    /// (e.g. `const h: Hello = ...; const g: Greeter = &h; g.greet();`), where Sema folded
    /// the vtable lookup to a direct call to `std.zest.interface.makeThunk(...).thunk`
    /// with an interned `*const anyopaque` UAV receiver.
    fn processDevirtualizedInterfaceThunkCall(
        self: *CoreChecker,
        inst: Air.Inst.Index,
        pos: u32,
        recv_arg: Air.Inst.Ref,
        user_args: []const Air.Inst.Ref,
        ret_ty: Type,
        callee_param_types: []const InternPool.Index,
    ) Zcu.SemaError!void {
        const ip = &self.zcu.intern_pool;
        const gpa = self.zcu.gpa;

        const recv_ty = self.air.typeOf(recv_arg, ip);
        if (!recv_ty.ptrInfo(self.zcu).flags.is_const) {
            return self.fail("zest.core.global_mut: mutable global or non-const comptime receiver in devirtualized interface call is forbidden", .{});
        }
        try self.checkGlobalAccess(recv_arg);
        try self.checkNoForgedHandleConstRef(recv_arg);
        _ = try self.checkTypeAllowed(ret_ty, "interface call return value");

        const ArgPlace = struct { place: Place, arg_idx: usize };
        var arg_places: [32]ArgPlace = undefined;
        var n_places: usize = 0;

        var ret_origins: std.ArrayListUnmanaged(Place) = .empty;
        defer ret_origins.deinit(gpa);
        var ret_has_unknown = false;

        try self.processInterfaceCallUserArgs(
            inst,
            pos,
            "thunk",
            user_args,
            ret_ty,
            callee_param_types,
            &arg_places,
            &n_places,
            &ret_origins,
            &ret_has_unknown,
            true,
        );
    }

    fn processInterfaceCallUserArgs(
        self: *CoreChecker,
        inst: Air.Inst.Index,
        pos: u32,
        method_name: []const u8,
        user_args: []const Air.Inst.Ref,
        ret_ty: Type,
        callee_param_types: []const InternPool.Index,
        arg_places: anytype,
        n_places: *usize,
        ret_origins: *std.ArrayListUnmanaged(Place),
        ret_has_unknown: *bool,
        recv_is_static_const: bool,
    ) Zcu.SemaError!void {
        const ip = &self.zcu.intern_pool;
        const gpa = self.zcu.gpa;

        for (user_args, 0..) |arg, ui| {
            const ai = ui + 1;
            try self.checkGlobalAccess(arg);
            try self.checkNoForgedHandleConstRef(arg);
            try self.consumeSsaOwner(arg);

            const arg_ty = self.air.typeOf(arg, ip);
            _ = try self.checkTypeAllowed(arg_ty, "interface call argument");
            if (isHeapOwnerType(arg_ty, self.zcu)) {
                const owner_load_ptr = self.unwrapOwnerLoadOperand(arg);
                const src_place_opt: ?Place = if (owner_load_ptr) |src_ptr|
                    self.resolvePlace(src_ptr)
                else
                    self.resolvePlace(arg);
                if (src_place_opt) |src_p| {
                    if (!(src_p.root == .param and owner_load_ptr == null and src_p.len == 0)) {
                        try self.markOwnerMovedByPlace(src_p, arg_ty, "zest.core.use_after_move: moving already moved owner '{f}' into interface call");
                    }
                }
            }

            const pty_opt: ?Type = if (ai < callee_param_types.len) blk_pt: {
                const pty: Type = .fromInterned(callee_param_types[ai]);
                break :blk_pt if (!ZestCommon.isPoisonOrNone(pty)) pty else null;
            } else null;
            const param_requires_mut = if (pty_opt) |pty| blk_pm: {
                if (pty.zigTypeTag(self.zcu) == .pointer) break :blk_pm !pty.ptrInfo(self.zcu).flags.is_const;
                if (isHeapOwnerType(pty, self.zcu)) break :blk_pm false;
                break :blk_pm ZestCommon.typeCanContainMutablePtrOrSlice(pty, self.zcu);
            } else false;

            var arg_origins: std.ArrayListUnmanaged(Place) = .empty;
            defer arg_origins.deinit(gpa);
            var arg_has_unknown = false;
            const arg_u = classifyType(arg_ty, self.zcu);
            if (arg_ty.zigTypeTag(self.zcu) == .pointer or arg_u == .ref or arg_u == .view) {
                try self.collectRefOriginPlaces(arg, false, &arg_origins, &arg_has_unknown);
                if (arg_has_unknown) ret_has_unknown.* = true;
            } else {
                if (self.resolvePlace(arg)) |ap_raw| {
                    try arg_origins.append(gpa, ap_raw);
                }
                if (arg.toIndex()) |arg_i| {
                    if (self.ssa_const_spills.get(arg_i)) |spills| {
                        for (spills.items) |spill_alloc| {
                            try self.appendUniquePlace(&arg_origins, .{
                                .root = .{ .alloc = spill_alloc },
                                .is_mut = true,
                            });
                        }
                    }
                }
            }

            if (arg_ty.zigTypeTag(self.zcu) == .pointer) {
                const child_ty = arg_ty.childType(self.zcu);
                for (arg_origins.items) |cand| {
                    try self.checkOwnerNotMovedByPlace(cand, child_ty, method_name);
                }
            }

            for (arg_origins.items) |ap_raw| {
                if (ap_raw.readonly_view and !ap_raw.transitive_ro_backing and param_requires_mut) {
                    return self.fail("zest.core.const_interior_mut: cannot pass *const view/owner to mutating interface call '{s}'", .{method_name});
                }
                var ap = ap_raw;
                if (pty_opt) |pty| {
                    if (pty.zigTypeTag(self.zcu) == .pointer and pty.ptrInfo(self.zcu).flags.is_const) {
                        ap.is_mut = false;
                    }
                }
                if (arg_ty.zigTypeTag(self.zcu) != .pointer and isHeapOwnerType(arg_ty, self.zcu)) {
                    ap.is_mut = true;
                }
                if (ap_raw.transitive_ro_backing) {
                    ap.is_mut = false;
                }
                if (n_places.* < arg_places.len) {
                    for (arg_places[0..n_places.*]) |prev| {
                        if (prev.arg_idx == ai) continue;
                        if ((ap.is_mut or prev.place.is_mut) and Place.overlaps(ap, prev.place)) {
                            return self.fail("zest.core.alias_conflict: interface call passes overlapping places (mutable aliasing)", .{});
                        }
                    }
                    arg_places[n_places.*] = .{ .place = ap, .arg_idx = ai };
                    n_places.* += 1;
                }
                try self.checkAccessAgainstAllBorrows(ap, pos, false);
                if (arg_u == .ref or arg_u == .view) {
                    try self.appendUniquePlace(ret_origins, ap);
                }
            }
            if ((arg_ty.zigTypeTag(self.zcu) == .pointer and arg_ty.ptrIsMutable(self.zcu)) or param_requires_mut) {
                for (arg_origins.items) |ap_raw| {
                    if (ap_raw.root == .alloc and !ap_raw.transitive_ro_backing) {
                        try self.slot_all_static.put(gpa, ap_raw.root.alloc, false);
                    }
                }
            }
        }

        // 3. Propagate borrow origins to returned ref/view or RefCell guard, and track returned heap Owners.
        const ret_u = classifyType(ret_ty, self.zcu);
        const ret_is_refcell_guard = typeContainsRefCellGuard(ret_ty, self.zcu);
        if (ret_u == .ref or ret_u == .view or ret_is_refcell_guard) {
            if (ret_has_unknown.* or ((!recv_is_static_const or ret_is_refcell_guard) and ret_origins.items.len == 0)) {
                try self.unknown_origin_insts.put(gpa, inst, {});
            }
            const ret_is_mut_capable = ZestCommon.typeCanContainMutablePtrOrSlice(ret_ty, self.zcu) and
                !(!isHeapOwnerType(ret_ty, self.zcu) and isReadOnlyViewOrConstOwnerPtrType(ret_ty, self.zcu));
            const ret_is_ro_const_owner = self.isConstPtrToViewOrOwner(ret_ty) or
                self.isReadOnlyConstOwnerContainerType(ret_ty);
            for (ret_origins.items, 0..) |p0, oi| {
                var rp = p0;
                const ph_opt = p0.holder orelse (if (p0.root == .alloc) p0.root.alloc else null);
                if (ph_opt) |ph| {
                    if (ph != inst and !self.borrow_parent.contains(inst)) {
                        try self.borrow_parent.put(gpa, inst, ph);
                    }
                }
                rp.holder = inst;
                if (ret_is_refcell_guard) {
                    rp.readonly_view = false;
                    rp.is_mut = false;
                } else {
                    if (ret_is_ro_const_owner) {
                        rp.readonly_view = true;
                    }
                    rp.is_mut = ret_is_mut_capable and !rp.readonly_view;
                }
                if (oi == 0 and !self.ssa_places.contains(inst)) {
                    try self.ssa_places.put(gpa, inst, rp);
                } else {
                    try self.addAltPlaceForInst(inst, rp);
                }
                try self.recordBorrow(inst, rp);
            }
            try self.ensureActiveBorrowsForAltPlaces(inst);
        }
        if (isHeapOwnerType(ret_ty, self.zcu)) {
            try self.addSsaOwner(inst);
        }
    }

    fn checkBody(self: *CoreChecker, body: []const Air.Inst.Index) Zcu.SemaError!bool {
        const ip = &self.zcu.intern_pool;
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);

        for (body) |inst| {
            const pos = self.cur_pos;
            self.cur_pos += 1;

            const idx = @backingInt(inst);
            const tag = tags[idx];
            const data = datas[idx];

            switch (tag) {
                .dbg_stmt => {
                    self.cur_dbg = .{ .line = data.dbg_stmt.line, .column = data.dbg_stmt.column };
                },
                .dbg_var_ptr, .dbg_arg_inline, .dbg_empty_stmt => {},
                .dbg_var_val => {
                    if (self.cur_is_core) {
                        if (data.pl_op.operand.toIndex()) |op_inst| {
                            const op_tag = tags[@backingInt(op_inst)];
                            const op_ty = self.air.typeOfIndex(op_inst, ip);
                            const ou = classifyType(op_ty, self.zcu);
                            if (op_tag == .alloc and (ou == .ref or ou == .view)) {
                                if (self.resolvePlace(data.pl_op.operand)) |rp| {
                                    var bp = rp;
                                    bp.holder = null;
                                    try self.checkAccessAgainstBorrows(bp, pos);
                                    const nts: Air.NullTerminatedString = @fromBackingInt(@intCast(data.pl_op.payload));
                                    const var_name = nts.toSlice(self.air.*);
                                    try self.recordNamedBorrow(op_inst, bp, var_name);
                                }
                            } else if (op_tag != .arg and
                                !self.spilled_ssas.contains(op_inst) and
                                !self.ssa_places.contains(op_inst))
                            {
                                if (ou == .ref or ou == .view) {
                                    var dbg_origins: std.ArrayListUnmanaged(Place) = .empty;
                                    defer dbg_origins.deinit(self.zcu.gpa);
                                    var dbg_unk = false;
                                    try self.collectRefOriginPlaces(data.pl_op.operand, false, &dbg_origins, &dbg_unk);
                                    if (dbg_unk) {
                                        try self.unknown_origin_insts.put(self.zcu.gpa, op_inst, {});
                                    }
                                    for (dbg_origins.items, 0..) |rp, oi| {
                                        var bp = rp;
                                        if (rp.holder) |ph| {
                                            if (ph != op_inst and !self.borrow_parent.contains(op_inst)) {
                                                try self.borrow_parent.put(self.zcu.gpa, op_inst, ph);
                                            }
                                        }
                                        bp.holder = op_inst;
                                        try self.checkAccessAgainstBorrowsEx(bp, pos, op_inst);
                                        if (oi == 0) {
                                            try self.ssa_places.put(self.zcu.gpa, op_inst, bp);
                                        } else {
                                            try self.addAltPlaceForInst(op_inst, bp);
                                        }
                                        try self.recordBorrow(op_inst, bp);
                                        if (rp.root == .alloc and !rp.transitive_ro_backing) {
                                            try self.attachTransitiveRoCursorBackings(rp.root.alloc, op_inst, true);
                                        }
                                    }
                                }
                            }
                        }
                    }
                },

                .arg => {
                    try self.param_insts.put(self.zcu.gpa, inst, self.param_idx);
                    const arg_ty = self.air.typeOfIndex(inst, ip);
                    try self.param_is_mut.put(
                        self.zcu.gpa,
                        self.param_idx,
                        arg_ty.zigTypeTag(self.zcu) == .pointer and !arg_ty.ptrInfo(self.zcu).flags.is_const,
                    );
                    if (self.param_idx == 0 and self.param0_is_ro_iface_default) {
                        try self.ssa_places.put(self.zcu.gpa, inst, .{
                            .root = .{ .param = 0 },
                            .readonly_view = true,
                        });
                    }
                    if (self.cur_is_core) {
                        const u = try self.checkTypeAllowed(arg_ty, "parameter");
                        if (self.borrow_src_param == null and (u == .ref or u == .view or u == .owner)) {
                            self.borrow_src_param = self.param_idx;
                        }
                    }
                    self.param_idx += 1;
                },
                .alloc => {
                    const elem_ty = self.air.typeOfIndex(inst, ip).childType(self.zcu);
                    if (self.cur_is_core) {
                        _ = try self.checkTypeAllowed(elem_ty, "local variable");
                        if (isHeapOwnerType(elem_ty, self.zcu) and !self.const_owner_spills.contains(inst)) {
                            try self.registerOwnerAlloc(inst, elem_ty);
                        }
                    }
                },
                .store, .store_safe => {
                    if (self.cur_is_core) {
                        if (self.resolveGlobalNav(data.bin_op.lhs)) |gnav| {
                            const nav_obj = ip.getNav(gnav);
                            if (nav_obj.resolved) |r| {
                                if (!r.@"const") {
                                    return self.fail("zest.core.global_mut: cannot store directly to mutable global '{s}'; only method calls are allowed on std.atomic.Value and std.zest.Mutex", .{nav_obj.name.toSlice(ip)});
                                }
                            }
                        }
                        try self.checkGlobalAccess(data.bin_op.lhs);
                        try self.checkGlobalAccess(data.bin_op.rhs);
                        try self.checkNoForgedHandleConstRef(data.bin_op.rhs);
                        const is_const_owner_spill = if (data.bin_op.lhs.toIndex()) |di|
                            self.const_owner_spills.contains(di)
                        else
                            false;
                        if (is_const_owner_spill) {
                            if (data.bin_op.rhs.toIndex()) |ri| {
                                if (self.consumed_ssa_owners.get(ri)) |prev_loc| {
                                    const ty = self.air.typeOfIndex(ri, ip);
                                    return self.failWithNote(
                                        prev_loc,
                                        "owner previously moved/consumed here",
                                        "zest.core.use_after_move: affine owner '{f}' was already moved/consumed",
                                        .{ty.fmt(self.zcu)},
                                    );
                                }
                                // Ensure by-value owner parameters (`b: Box(T)`) and unwrapped
                                // optional owner payloads (`if (opt) |b|`) that were not yet in
                                // `ssa_owners` are tracked as live SSA owners so forgetting to
                                // consume/deinit them is caught as a leak (and double-moves as
                                // `use_after_move`) even though the read-only spill slot itself
                                // does not own the value.
                                if (!self.ssa_owners.contains(ri) and
                                    isHeapOwnerType(self.air.typeOfIndex(ri, ip), self.zcu) and
                                    !self.isNonOwningOwnerValue(data.bin_op.rhs))
                                {
                                    try self.addSsaOwner(ri);
                                }
                            }
                        } else {
                            try self.consumeSsaOwner(data.bin_op.rhs);
                        }

                        const dst_ptr = data.bin_op.lhs;
                        if (self.resolvePlace(dst_ptr)) |dp| {
                            if (dp.readonly_view) {
                                return self.fail("zest.core.const_interior_mut: cannot mutate through *const view/owner pointer", .{});
                            }
                            var write_p = dp;
                            write_p.is_mut = true;
                            // For a self-derived `*View` cursor field update (`self.span = self.span[n..]`),
                            // the temporary shared borrow created while evaluating the RHS dies at this
                            // exact `.store` (`b.expires_at == pos`, `!b.place.is_mut`, unnamed, ancestor
                            // of `rhs`). Check scope borrows and all other active borrows normally.
                            const rhs_self_reslice_inst: ?Air.Inst.Index = blk_sr: {
                                if (dp.root != .param or dp.len == 0 or dp.truncated) break :blk_sr null;
                                const rhs_ty = self.air.typeOf(data.bin_op.rhs, ip);
                                if (ZestCommon.typeCanContainMutablePtrOrSlice(rhs_ty, self.zcu)) break :blk_sr null;
                                const ru = classifyType(rhs_ty, self.zcu);
                                if (ru != .ref and !self.zcu.isInterfaceType(ZestCommon.unwrapOptAndErr(rhs_ty, self.zcu))) break :blk_sr null;
                                break :blk_sr data.bin_op.rhs.toIndex();
                            };
                            if (rhs_self_reslice_inst) |_| {
                                try self.checkAccessAgainstScopeBorrows(write_p, false);
                                for (self.active_borrows.items) |b| {
                                    if (pos > b.expires_at) continue;
                                    // An unnamed shared borrow whose last use IS this exact `.store`
                                    // (`expires_at == pos`) can only belong to this `.store`'s own
                                    // LHS/RHS evaluation and has zero uses after the write completes.
                                    if (b.named_borrow == null and !b.place.is_mut and b.expires_at == pos) {
                                        continue;
                                    }
                                    if (b.named_borrow == null) {
                                        if (write_p.holder) |ah| {
                                            if (ah == b.holder or self.isBorrowDescendant(ah, b.holder)) continue;
                                        }
                                    }
                                    if (Place.overlaps(write_p, b.place)) {
                                        return self.reportAliasConflict(b, true);
                                    }
                                }
                            } else {
                                try self.checkAccessAgainstAllBorrows(write_p, pos, false);
                            }
                        }

                        if (self.resolveAllocRoot(dst_ptr)) |alloc_inst| {
                            const alloc_elem = self.air.typeOfIndex(alloc_inst, ip).childType(self.zcu);
                            const store_rhs_ty = self.air.typeOf(data.bin_op.rhs, ip);
                            if (dst_ptr.toIndex() != alloc_inst and
                                isHeapOwnerType(store_rhs_ty, self.zcu) and
                                self.isIndirectOwnerPtr(dst_ptr))
                            {
                                return self.fail("zest.core.leak: cannot overwrite affine owner '{f}' inside Box or container storage directly (use 'Box.replace', 'OwnedSlice.swap', 'HashMap.fetchPut', or 'std.zest.replace')", .{store_rhs_ty.fmt(self.zcu)});
                            }
                            const u = classifyType(alloc_elem, self.zcu);
                            if ((u == .ref or u == .view) and dst_ptr.toIndex() == alloc_inst and
                                !ZestCommon.isStdStackTraceType(alloc_elem, self.zcu))
                            {
                                const prev = self.alloc_writes.get(alloc_inst) orelse 0;
                                var has_partial_write = false;
                                var fw_it = self.field_writes.iterator();
                                while (fw_it.next()) |kv| {
                                    if (kv.key_ptr.alloc == alloc_inst and kv.value_ptr.* >= 1) {
                                        has_partial_write = true;
                                        break;
                                    }
                                }
                                var same_param_cursor_reassigned = false;
                                if (prev >= 1 or has_partial_write) {
                                    if (prev >= 1 and try self.trySameParamCursorReassign(alloc_inst, alloc_elem, data.bin_op.rhs, has_partial_write)) {
                                        try self.alloc_writes.put(self.zcu.gpa, alloc_inst, prev + 1);
                                        same_param_cursor_reassigned = true;
                                    } else {
                                        return self.fail("zest.core.reassigned_ref: cannot reassign ref/view variable of type '{f}' (track a mutable index 'var pos: usize = 0' and slice 'buf[pos..]' instead)", .{alloc_elem.fmt(self.zcu)});
                                    }
                                }
                                if (same_param_cursor_reassigned) {
                                    // Existing `.param(k)` slot place and active borrows already cover
                                    // `alloc_inst`'s lifetime and aliasing; skip first-write setup.
                                } else {
                                    if (!self.isUndefRef(data.bin_op.rhs)) {
                                        try self.alloc_writes.put(self.zcu.gpa, alloc_inst, prev + 1);
                                        const rhs_static = self.isStaticRefValue(data.bin_op.rhs, 0);
                                        if (self.slot_all_static.getPtr(alloc_inst)) |sas| {
                                            if (!rhs_static) sas.* = false;
                                        } else {
                                            try self.slot_all_static.put(self.zcu.gpa, alloc_inst, rhs_static);
                                        }
                                    }
                                    if (data.bin_op.rhs.toIndex()) |ri| {
                                        try self.copyAltPlacesToInst(ri, alloc_inst);
                                        try self.copyAggElemPlaces(ri, alloc_inst);
                                        try self.attachTransitiveRoCursorBackingsFromAltPlaces(ri, alloc_inst, false);
                                    }
                                    if (self.resolvePlace(data.bin_op.rhs)) |src_p| {
                                        var bp = src_p;
                                        var unwrapped_orig_alloc: ?Air.Inst.Index = null;
                                        if (bp.root == .alloc) {
                                            const orig_alloc = bp.root.alloc;
                                            if (self.slot_places.get(orig_alloc)) |underlying| {
                                                const orig_ty = self.air.typeOfIndex(orig_alloc, ip).childType(self.zcu);
                                                if (self.isReadOnlyViewCursorType(orig_ty)) {
                                                    // Whenever `bp` targets a local read-only-borrowed View cursor
                                                    // (`?*SpanReader`, `?*usize = &sr.pos`, `Holder{ .r = &sr }`,
                                                    // `[1]Reader`, `const iface: Reader = &sr`, unions, etc.), ALWAYS
                                                    // keep `Place(orig_alloc)` as primary so UAF returns and cursor
                                                    // aliasing are caught, while attaching `orig_alloc`'s backing
                                                    // places as transitive read-only backings so the underlying
                                                    // slice/container stays immutable and cannot be freed.
                                                    try self.attachTransitiveRoCursorBackings(orig_alloc, alloc_inst, false);
                                                } else {
                                                    // Unwrapping through `slot_places[orig_alloc]` replaces
                                                    // `Place(orig_alloc)` with its first backing place; also
                                                    // propagate `alt_places` and `unknown_origin_insts` from
                                                    // `orig_alloc` so conditional backing buffers (e.g. a
                                                    // conditional `Channel` stored inside a wrapper struct)
                                                    // are never dropped.
                                                    unwrapped_orig_alloc = orig_alloc;
                                                    const was_ro = bp.readonly_view;
                                                    bp = underlying;
                                                    bp.readonly_view = bp.readonly_view or was_ro;
                                                    try self.copyAltPlacesToInst(orig_alloc, alloc_inst);
                                                }
                                            }
                                        }
                                        if (self.isConstPtrToViewOrOwner(alloc_elem)) {
                                            bp.readonly_view = true;
                                        }
                                        const rhs_inst = data.bin_op.rhs.toIndex();
                                        // Parameter spill slots hold the incoming arg itself, not a distinct borrow.
                                        const is_arg_spill = !self.named_allocs.contains(alloc_inst) and
                                            rhs_inst != null and
                                            tags[@backingInt(rhs_inst.?)] == .arg;
                                        const is_unnamed_spill = !self.named_allocs.contains(alloc_inst) and
                                            rhs_inst != null and
                                            tags[@backingInt(rhs_inst.?)] != .alloc and
                                            tags[@backingInt(rhs_inst.?)] != .load;
                                        const existing_spill_place = if (is_unnamed_spill)
                                            self.ssa_places.get(rhs_inst.?) orelse
                                                (if (self.spilled_ssas.get(rhs_inst.?)) |ps| self.slot_places.get(ps) else null)
                                        else
                                            null;
                                        var unwrapped_holder: ?Air.Inst.Index = null;
                                        var unwrapped_exp_inst: Air.Inst.Index = alloc_inst;
                                        if (is_arg_spill) {
                                            bp.holder = alloc_inst;
                                            try self.putSlotPlacePreservingPrev(alloc_inst, bp);
                                            if (!self.spilled_ssas.contains(rhs_inst.?)) {
                                                try self.spilled_ssas.put(self.zcu.gpa, rhs_inst.?, alloc_inst);
                                            }
                                        } else if (existing_spill_place) |sp| {
                                            const reuse_holder = sp.holder orelse rhs_inst.?;
                                            if (reuse_holder != alloc_inst and !self.borrow_parent.contains(alloc_inst)) {
                                                try self.borrow_parent.put(self.zcu.gpa, alloc_inst, reuse_holder);
                                            }
                                            unwrapped_holder = reuse_holder;
                                            unwrapped_exp_inst = alloc_inst;
                                            bp.holder = reuse_holder;
                                            try self.putSlotPlacePreservingPrev(alloc_inst, bp);
                                            if (self.countBorrowsForHolder(rhs_inst.?) > 1) {
                                                const slot_exp = self.last_use.get(alloc_inst) orelse 0;
                                                for (self.active_borrows.items) |*b| {
                                                    if (b.holder == rhs_inst.? and b.named_borrow == null and !b.is_reservation) {
                                                        b.holder = reuse_holder;
                                                        if (slot_exp > b.expires_at) {
                                                            b.expires_at = slot_exp;
                                                            b.exp_inst = if (alloc_inst != reuse_holder) alloc_inst else null;
                                                        } else if (rhs_inst.? != reuse_holder and b.exp_inst == null) {
                                                            b.exp_inst = rhs_inst.?;
                                                        }
                                                    }
                                                }
                                            } else {
                                                try self.recordBorrowExp(reuse_holder, alloc_inst, bp);
                                            }
                                        } else {
                                            const prev_holder = bp.holder;
                                            const transferred = if (rhs_inst) |ri| self.transferBorrowsToSlot(ri, alloc_inst) else false;
                                            if (transferred) {
                                                if (rhs_inst) |ri| {
                                                    if (self.borrow_parent.get(ri)) |rp_parent| {
                                                        if (rp_parent != alloc_inst and !self.borrow_parent.contains(alloc_inst)) {
                                                            try self.borrow_parent.put(self.zcu.gpa, alloc_inst, rp_parent);
                                                        }
                                                    }
                                                }
                                            } else if (prev_holder) |ph| {
                                                if (ph != alloc_inst and !self.borrow_parent.contains(alloc_inst)) {
                                                    try self.borrow_parent.put(self.zcu.gpa, alloc_inst, ph);
                                                }
                                            }
                                            bp.holder = alloc_inst;
                                            try self.putSlotPlacePreservingPrev(alloc_inst, bp);
                                            const slot_exp = self.last_use.get(alloc_inst) orelse 0;
                                            const rhs_exp = if (is_unnamed_spill) (self.last_use.get(rhs_inst.?) orelse 0) else 0;
                                            unwrapped_holder = alloc_inst;
                                            unwrapped_exp_inst = if (rhs_exp > slot_exp) rhs_inst.? else alloc_inst;
                                            if (!transferred) {
                                                if (rhs_exp > slot_exp) {
                                                    try self.recordBorrowExp(alloc_inst, rhs_inst.?, bp);
                                                } else {
                                                    try self.recordBorrow(alloc_inst, bp);
                                                    if (is_unnamed_spill and rhs_inst.? != alloc_inst and self.active_borrows.items.len > 0) {
                                                        const last_b = &self.active_borrows.items[self.active_borrows.items.len - 1];
                                                        if (last_b.holder == alloc_inst and last_b.exp_inst == null) {
                                                            last_b.exp_inst = rhs_inst.?;
                                                        }
                                                    }
                                                }
                                            }
                                            if (is_unnamed_spill and !self.spilled_ssas.contains(rhs_inst.?)) {
                                                try self.spilled_ssas.put(self.zcu.gpa, rhs_inst.?, alloc_inst);
                                            }
                                        }
                                        if (!is_arg_spill) {
                                            try self.ensureActiveBorrowsForAltPlaces(alloc_inst);
                                        }
                                        // When `src_p` unwrapped through `slot_places[orig_alloc]`, also
                                        // record active borrows on `bp` and every copied `alt_place` of
                                        // `orig_alloc` onto `unwrapped_holder` (even when `transferred`
                                        // moved the outer wrapper's borrow of `orig_alloc`), so both
                                        // sequential mutations and spawned tasks retain every backing target.
                                        if (unwrapped_orig_alloc) |orig_alloc| {
                                            if (unwrapped_holder) |eff_holder| {
                                                const eff_exp = self.last_use.get(unwrapped_exp_inst) orelse 0;
                                                var extra_borrows: std.ArrayListUnmanaged(Place) = .empty;
                                                defer extra_borrows.deinit(self.zcu.gpa);
                                                try self.appendUniquePlace(&extra_borrows, bp);
                                                if (self.alt_places.get(orig_alloc)) |orig_alts| {
                                                    for (orig_alts.items) |oa| {
                                                        var copy_oa = oa;
                                                        copy_oa.readonly_view = copy_oa.readonly_view or bp.readonly_view;
                                                        try self.appendUniquePlace(&extra_borrows, copy_oa);
                                                    }
                                                }
                                                for (extra_borrows.items) |eb| {
                                                    var eb_p = eb;
                                                    eb_p.holder = eff_holder;
                                                    var has_b = false;
                                                    for (self.active_borrows.items) |*b| {
                                                        if (b.holder == eff_holder and b.named_borrow == null and !b.is_reservation and Place.eql(b.place, eb_p)) {
                                                            if (eff_exp > b.expires_at) {
                                                                b.expires_at = eff_exp;
                                                                b.exp_inst = if (unwrapped_exp_inst != eff_holder) unwrapped_exp_inst else null;
                                                            }
                                                            has_b = true;
                                                            break;
                                                        }
                                                    }
                                                    if (!has_b) try self.recordBorrowExp(eff_holder, unwrapped_exp_inst, eb_p);
                                                }
                                            }
                                        }
                                    } else if (data.bin_op.rhs.toIndex()) |ri| {
                                        // When a multi-origin ref/view SSA (e.g. a `.block` merging two
                                        // distinct param pointers `if (cond) sim1 else sim2` whose
                                        // single `resolvePlace` is null and whose origins live in
                                        // `alt_places`) is spilled to an unnamed stack slot, transfer
                                        // its borrows AND record `ri` in `spilled_ssas`. Without the
                                        // `spilled_ssas` entry, a subsequent `dbg_var_val(ri, ...)`
                                        // re-checks `ri`'s `alt_places` against the transferred borrows
                                        // owned by `alloc_inst` and emits a false self-conflict.
                                        _ = self.transferBorrowsToSlot(ri, alloc_inst);
                                        const is_unnamed_spill = !self.named_allocs.contains(alloc_inst) and
                                            tags[@backingInt(ri)] != .alloc and
                                            tags[@backingInt(ri)] != .load;
                                        if (is_unnamed_spill and !self.spilled_ssas.contains(ri)) {
                                            try self.spilled_ssas.put(self.zcu.gpa, ri, alloc_inst);
                                        }
                                    }
                                }
                            } else if ((u == .ref or u == .view) and dst_ptr.toIndex() != alloc_inst and
                                !ZestCommon.isStdStackTraceType(alloc_elem, self.zcu))
                            {
                                const rhs_ty = self.air.typeOf(data.bin_op.rhs, ip);
                                const ru = classifyType(rhs_ty, self.zcu);
                                if (ru == .ref or ru == .view or rhs_ty.zigTypeTag(self.zcu) == .pointer) {
                                    const prev = self.alloc_writes.get(alloc_inst) orelse 0;
                                    if (prev >= 1) {
                                        return self.fail("zest.core.reassigned_ref: cannot overwrite field/element of ref/view variable of type '{f}' (track a mutable index 'var pos: usize = 0' and slice 'buf[pos..]' instead)", .{alloc_elem.fmt(self.zcu)});
                                    }
                                    const dp_opt = self.resolvePlace(dst_ptr);
                                    var fw_key: FieldWriteKey = .{ .alloc = alloc_inst };
                                    var has_dyn_or_trunc = false;
                                    if (dp_opt) |dp| {
                                        for (dp.steps[0..dp.len]) |step| {
                                            switch (step) {
                                                .field => |fi| {
                                                    if (fw_key.len < max_field_write_depth) {
                                                        fw_key.steps[fw_key.len] = .{ .kind = .field, .idx = fi };
                                                        fw_key.len += 1;
                                                    } else {
                                                        has_dyn_or_trunc = true;
                                                        break;
                                                    }
                                                },
                                                .elem_const => |ei| {
                                                    if (ei <= std.math.maxInt(u32) and fw_key.len < max_field_write_depth) {
                                                        fw_key.steps[fw_key.len] = .{ .kind = .elem, .idx = @intCast(ei) };
                                                        fw_key.len += 1;
                                                    } else {
                                                        has_dyn_or_trunc = true;
                                                        break;
                                                    }
                                                },
                                                .elem_dyn, .slice_range => {
                                                    has_dyn_or_trunc = true;
                                                    break;
                                                },
                                                .opt_payload, .err_payload => {},
                                                .slice_len, .slice_ptr, .mal_col, .heap_deref, .arena_alloc, .arena_meta => {
                                                    has_dyn_or_trunc = true;
                                                    break;
                                                },
                                            }
                                        }
                                    } else {
                                        has_dyn_or_trunc = true;
                                    }
                                    if (has_dyn_or_trunc) {
                                        var any_fw = false;
                                        var fwi = self.field_writes.iterator();
                                        while (fwi.next()) |kv| {
                                            if (kv.key_ptr.alloc == alloc_inst and kv.value_ptr.* >= 1) {
                                                any_fw = true;
                                                break;
                                            }
                                        }
                                        if (any_fw) {
                                            return self.fail("zest.core.reassigned_ref: cannot overwrite field/element of ref/view variable of type '{f}' (track a mutable index 'var pos: usize = 0' and slice 'buf[pos..]' instead)", .{alloc_elem.fmt(self.zcu)});
                                        }
                                        if (!self.isUndefRef(data.bin_op.rhs)) {
                                            try self.alloc_writes.put(self.zcu.gpa, alloc_inst, 1);
                                        }
                                    } else {
                                        const prefix = fw_key.steps[0..fw_key.len];
                                        var fwi = self.field_writes.iterator();
                                        while (fwi.next()) |kv| {
                                            if (kv.key_ptr.alloc != alloc_inst or kv.value_ptr.* < 1) continue;
                                            if (kv.key_ptr.matchesPrefix(prefix) or kv.key_ptr.isStrictAncestorOf(prefix)) {
                                                return self.fail("zest.core.reassigned_ref: cannot overwrite field/element of ref/view variable of type '{f}' (track a mutable index 'var pos: usize = 0' and slice 'buf[pos..]' instead)", .{alloc_elem.fmt(self.zcu)});
                                            }
                                        }
                                        if (!self.isUndefRef(data.bin_op.rhs)) {
                                            const prev_fw = self.field_writes.get(fw_key) orelse 0;
                                            try self.field_writes.put(self.zcu.gpa, fw_key, prev_fw + 1);
                                        }
                                    }
                                    if (data.bin_op.rhs.toIndex()) |ri| {
                                        _ = self.transferBorrowsToSlot(ri, alloc_inst);
                                        if (tags[@backingInt(ri)] == .load) {
                                            if (self.resolveAllocRoot(datas[@backingInt(ri)].ty_op.operand)) |src_slot| {
                                                try self.copyBorrowsToHolder(src_slot, alloc_inst);
                                            }
                                        }
                                        try self.copyAltPlacesToInst(ri, alloc_inst);
                                        try self.attachTransitiveRoCursorBackingsFromAltPlaces(ri, alloc_inst, true);
                                    }
                                    if (!self.isUndefRef(data.bin_op.rhs)) {
                                        if (!has_dyn_or_trunc) {
                                            const rhs_static = self.isStaticRefValue(data.bin_op.rhs, 0);
                                            if (self.slot_all_static.getPtr(alloc_inst)) |sas| {
                                                if (!rhs_static) sas.* = false;
                                            } else {
                                                try self.slot_all_static.put(self.zcu.gpa, alloc_inst, rhs_static);
                                            }
                                        } else {
                                            try self.slot_all_static.put(self.zcu.gpa, alloc_inst, false);
                                        }
                                    }
                                    if (self.resolvePlace(data.bin_op.rhs)) |src_p| {
                                        if (!has_dyn_or_trunc and fw_key.len > 0 and !self.isUndefRef(data.bin_op.rhs) and !self.isStaticRefValue(data.bin_op.rhs, 0)) {
                                            try self.checkAndRecordFieldPlace(fw_key, src_p, rhs_ty);
                                        }
                                        if (src_p.holder) |ph| {
                                            if (ph != alloc_inst and !self.borrow_parent.contains(alloc_inst)) {
                                                try self.borrow_parent.put(self.zcu.gpa, alloc_inst, ph);
                                            }
                                        }
                                        var bp = src_p;
                                        bp.holder = alloc_inst;
                                        if (!has_dyn_or_trunc and fw_key.len == 1) {
                                            try self.agg_elem_places.put(self.zcu.gpa, .{ .inst = alloc_inst, .idx = fw_key.steps[0].idx }, bp);
                                        }
                                        if (self.slot_places.get(alloc_inst) == null) {
                                            try self.slot_places.put(self.zcu.gpa, alloc_inst, bp);
                                        } else {
                                            try self.addAltPlaceForInst(alloc_inst, bp);
                                        }
                                        try self.recordBorrow(alloc_inst, bp);
                                        if (src_p.root == .alloc and !src_p.transitive_ro_backing) {
                                            try self.attachTransitiveRoCursorBackings(src_p.root.alloc, alloc_inst, true);
                                        }
                                    } else if (!self.isUndefRef(data.bin_op.rhs) and !self.isStaticRefValue(data.bin_op.rhs, 0)) {
                                        try self.unknown_origin_insts.put(self.zcu.gpa, alloc_inst, {});
                                    }
                                }
                            } else if (self.hasOwnerEntries(alloc_inst)) {
                                const rhs_ty = self.air.typeOf(data.bin_op.rhs, ip);
                                if (dst_ptr.toIndex() != alloc_inst) {
                                    const rhs_u = classifyType(rhs_ty, self.zcu);
                                    if (rhs_u == .ref or rhs_u == .view) {
                                        return self.fail("zest.core.stored_ref: cannot store borrowed ref/view '{f}' into owner field", .{rhs_ty.fmt(self.zcu)});
                                    }
                                    if (ZestCommon.isIoWriterAllocatingType(alloc_elem, self.zcu)) {
                                        return self.fail("zest.core.stored_ref: cannot overwrite internal field of std.Io.Writer.Allocating", .{});
                                    }
                                    if (isHeapOwnerType(rhs_ty, self.zcu) and self.isIndirectOwnerPtr(dst_ptr)) {
                                        return self.fail("zest.core.leak: cannot overwrite affine owner '{f}' inside Box or container storage directly (use 'Box.replace', 'OwnedSlice.swap', 'HashMap.fetchPut', or 'std.zest.replace')", .{rhs_ty.fmt(self.zcu)});
                                    }
                                }
                                if (isHeapOwnerType(rhs_ty, self.zcu)) {
                                    if (self.unwrapOwnerLoadOperand(data.bin_op.rhs)) |src_ptr| {
                                        if (self.resolvePlace(src_ptr)) |src_p| {
                                            try self.markOwnerMovedByPlace(src_p, rhs_ty, "zest.core.use_after_move: moving from already moved owner '{f}'");
                                        }
                                    }
                                }
                                if (self.resolvePlace(dst_ptr)) |dp| {
                                    try self.markOwnerStoredByPlace(dp, data.bin_op.rhs, alloc_elem);
                                    try self.attachPendingFutureBorrows(data.bin_op.rhs, dp);
                                }
                                // Propagate dynamic borrow origins onto local `RefCell.{Ref,RefMut}`
                                // guard slots so the borrowed `RefCell`/enclosing `Rc` remains
                                // pinned for the full lifetime of the guard (through `guard.deinit()`).
                                if (typeContainsRefCellGuard(alloc_elem, self.zcu) or typeContainsRefCellGuard(rhs_ty, self.zcu)) {
                                    if (!self.isUndefRef(data.bin_op.rhs) and !self.isNullRef(data.bin_op.rhs)) {
                                        if (data.bin_op.rhs.toIndex()) |ri| {
                                            _ = self.transferBorrowsToSlot(ri, alloc_inst);
                                            try self.copyAltPlacesToInst(ri, alloc_inst);
                                        }
                                        var g_origins: std.ArrayListUnmanaged(Place) = .empty;
                                        defer g_origins.deinit(self.zcu.gpa);
                                        var g_unk = false;
                                        try self.collectRefOriginPlaces(data.bin_op.rhs, false, &g_origins, &g_unk);
                                        if (g_unk) {
                                            try self.unknown_origin_insts.put(self.zcu.gpa, alloc_inst, {});
                                        }
                                        for (g_origins.items, 0..) |gp_raw, gi| {
                                            var gp = gp_raw;
                                            gp.holder = alloc_inst;
                                            gp.is_mut = false;
                                            gp.readonly_view = false;
                                            if (gi == 0 and self.slot_places.get(alloc_inst) == null) {
                                                try self.slot_places.put(self.zcu.gpa, alloc_inst, gp);
                                            } else {
                                                try self.addAltPlaceForInst(alloc_inst, gp);
                                            }
                                            try self.recordBorrow(alloc_inst, gp);
                                        }
                                        try self.ensureActiveBorrowsForAltPlaces(alloc_inst);
                                    }
                                }
                            }
                            var rhs_ao: std.ArrayListUnmanaged(Place) = .empty;
                            defer rhs_ao.deinit(self.zcu.gpa);
                            try self.collectAllocatorOriginsRec(data.bin_op.rhs, &rhs_ao, 0);
                            for (rhs_ao.items) |ao| {
                                try self.recordAllocatorOriginForInst(alloc_inst, alloc_inst, ao);
                            }
                            // Propagate pending error-restore / error-uninit metadata across
                            // spilled local error-union variables (`const res = list.append(...);`).
                            if (dst_ptr.toIndex() == alloc_inst) {
                                _ = self.err_uninit_owners.remove(alloc_inst);
                                if (self.err_restored_owners.fetchRemove(alloc_inst)) |prev| {
                                    // Overwriting a spilled error-union variable without branching on its
                                    // error path discards OOM ownership; restore the owner so leaks are caught.
                                    self.restoreOwnerOnError(prev.value);
                                }
                                if (data.bin_op.rhs.toIndex()) |ri| {
                                    if (self.err_uninit_owners.get(ri)) |pl| {
                                        try self.err_uninit_owners.put(self.zcu.gpa, alloc_inst, pl);
                                    }
                                    if (self.err_restored_owners.get(ri)) |restored| {
                                        try self.err_restored_owners.put(self.zcu.gpa, alloc_inst, restored);
                                    }
                                }
                            }
                        } else {
                            const val_ty = self.air.typeOf(data.bin_op.rhs, ip);
                            const vu = classifyType(val_ty, self.zcu);
                            if (self.isRetPtrRooted(dst_ptr)) {
                                if (self.hasPendingFutureBorrows(data.bin_op.rhs)) {
                                    return self.fail("zest.core.dangling_return: cannot return Future '{f}' while it holds active spawned borrows (await or cancel before returning)", .{val_ty.fmt(self.zcu)});
                                }
                                if (data.bin_op.rhs.toIndex()) |ri| {
                                    if (self.err_restored_owners.get(ri)) |restored| {
                                        try self.ret_ptr_err_restored.append(self.zcu.gpa, restored);
                                        if (dst_ptr.toIndex()) |di| {
                                            try self.err_restored_owners.put(self.zcu.gpa, di, restored);
                                        }
                                    }
                                }
                                if (vu == .ref or vu == .view or typeContainsRefCellGuard(val_ty, self.zcu)) {
                                    const ret_key_opt = self.resolveRetPtrFieldKey(dst_ptr);
                                    const is_ret_top_level = if (ret_key_opt) |rk| rk.len == 0 else false;
                                    if (self.isUndefRef(data.bin_op.rhs) or (typeContainsRefCellGuard(val_ty, self.zcu) and self.isNullRef(data.bin_op.rhs))) {
                                        // Placeholder undef write or null optional guard.
                                    } else if (!typeContainsRefCellGuard(val_ty, self.zcu) and self.isStaticRefValue(data.bin_op.rhs, 0) and
                                        (is_ret_top_level or !ZestCommon.typeCanContainMutablePtrOrSlice(val_ty, self.zcu)))
                                    {
                                        self.ret_ptr_has_static_store = true;
                                    } else {
                                        var rps: std.ArrayListUnmanaged(Place) = .empty;
                                        defer rps.deinit(self.zcu.gpa);
                                        var has_unk = false;
                                        try self.collectRefOriginPlaces(data.bin_op.rhs, false, &rps, &has_unk);
                                        for (rps.items) |rp| {
                                            if (ret_key_opt) |rk| {
                                                if (rk.len > 0) try self.checkAndRecordFieldPlace(rk, rp, val_ty);
                                            }
                                            try self.appendUniquePlace(&self.ret_ptr_ref_places, rp);
                                        }
                                        if (has_unk or rps.items.len == 0) self.ret_ptr_unknown_origin = true;
                                    }
                                }
                                var rhs_ao: std.ArrayListUnmanaged(Place) = .empty;
                                defer rhs_ao.deinit(self.zcu.gpa);
                                try self.collectAllocatorOriginsRec(data.bin_op.rhs, &rhs_ao, 0);
                                for (rhs_ao.items) |ao| {
                                    try self.appendUniquePlace(&self.ret_ptr_alloc_origins, ao);
                                }
                                if (isHeapOwnerType(val_ty, self.zcu)) {
                                    if (self.unwrapOwnerLoadOperand(data.bin_op.rhs)) |src_ptr| {
                                        if (self.resolvePlace(src_ptr)) |src_p| {
                                            try self.ret_ptr_moved.append(self.zcu.gpa, src_p);
                                        }
                                    }
                                }
                            } else {
                                // Overwriting a `Mutex`/`AsyncMutex` through a non-local pointer
                                // (e.g. `mu.* = AsyncMutex.init(0)`) clobbers the internal lock
                                // state and payload concurrently without holding the lock.
                                if (typeContainsMutex(val_ty, self.zcu)) {
                                    return self.fail("zest.core.mutex_bypass: cannot overwrite std.zest.Mutex/AsyncMutex '{f}' through non-local pointer without holding the lock", .{val_ty.fmt(self.zcu)});
                                }
                                if (self.hasPendingFutureBorrows(data.bin_op.rhs)) {
                                    return self.fail("zest.core.dangling_return: cannot store Future '{f}' holding active spawned borrows into non-local memory", .{val_ty.fmt(self.zcu)});
                                }
                                if (vu == .ref or vu == .view) {
                                    // Safe `*View` cursor field update: storing into a read-only
                                    // ref/interface field of a `*View` parameter (`self.span = ...`)
                                    // is sound ONLY when:
                                    // 1. `val_ty` carries no mutable pointers/slices, AND
                                    // 2. `rhs` is either a `'static` ref (`""`, `null`, `&comptime_const`),
                                    //    OR a self-derived re-slice/projection of the EXACT same ref/interface
                                    //    field (`self.span = self.span[n..]`, preventing both local-stack
                                    //    escapes, cross-parameter lifetime escapes, and self-referential
                                    //    `self.p = &self.x` pointers).
                                    const safe_param_view_store = blk_pvs: {
                                        if (ZestCommon.typeCanContainMutablePtrOrSlice(val_ty, self.zcu)) break :blk_pvs false;
                                        const dp = self.resolvePlace(dst_ptr) orelse break :blk_pvs false;
                                        if (dp.root != .param or dp.truncated) break :blk_pvs false;
                                        if (self.isStaticRefValue(data.bin_op.rhs, 0)) break :blk_pvs true;
                                        const val_u = ZestCommon.unwrapOptAndErr(val_ty, self.zcu);
                                        if (dp.len == 0 or (vu != .ref and !self.zcu.isInterfaceType(val_u))) break :blk_pvs false;
                                        var rhs_origins: std.ArrayListUnmanaged(Place) = .empty;
                                        defer rhs_origins.deinit(self.zcu.gpa);
                                        var rhs_unk = false;
                                        try self.collectRefOriginPlaces(data.bin_op.rhs, false, &rhs_origins, &rhs_unk);
                                        if (rhs_unk or rhs_origins.items.len == 0) break :blk_pvs false;
                                        for (rhs_origins.items) |rp| {
                                            if (!PlaceRoot.eql(rp.root, dp.root) or rp.len < dp.len) break :blk_pvs false;
                                            for (dp.steps[0..dp.len], rp.steps[0..dp.len]) |ds, rs| {
                                                if (!std.meta.eql(ds, rs)) break :blk_pvs false;
                                            }
                                        }
                                        break :blk_pvs true;
                                    };
                                    if (!safe_param_view_store) {
                                        return self.fail("zest.core.stored_ref: cannot store borrowed ref/view '{f}' into non-local memory", .{val_ty.fmt(self.zcu)});
                                    }
                                }
                                if (typeCanContainIoOrTask(val_ty, self.zcu) or
                                    typeContainsRefCellGuard(val_ty, self.zcu) or
                                    ZestCommon.isMemAllocatorType(ZestCommon.unwrapOptAndErr(val_ty, self.zcu), self.zcu))
                                {
                                    return self.fail("zest.core.stored_ref: cannot store borrowed capability/task/guard handle '{f}' into non-local memory", .{val_ty.fmt(self.zcu)});
                                }
                                var rhs_ao: std.ArrayListUnmanaged(Place) = .empty;
                                defer rhs_ao.deinit(self.zcu.gpa);
                                try self.collectAllocatorOriginsRec(data.bin_op.rhs, &rhs_ao, 0);
                                for (rhs_ao.items) |ao| {
                                    if (ao.root == .alloc) {
                                        return self.fail("zest.core.dangling_return: cannot store value backed by local stack allocator into non-local memory", .{});
                                    }
                                }
                                if (isHeapOwnerType(val_ty, self.zcu)) {
                                    return self.fail("zest.core.leak: cannot overwrite affine owner '{f}' through non-local pointer without destroying previous value (use 'Box.replace', 'OwnedSlice.swap', 'HashMap.fetchPut', or 'std.zest.replace')", .{val_ty.fmt(self.zcu)});
                                }
                            }
                        }
                    }
                },
                .load => {
                    if (self.cur_is_core and !self.iface_dispatch_insts.contains(inst)) {
                        if (self.resolveGlobalNav(data.ty_op.operand)) |gnav| {
                            const nav_obj = ip.getNav(gnav);
                            if (nav_obj.resolved) |r| {
                                if (!r.@"const") {
                                    return self.fail("zest.core.global_mut: cannot load directly from mutable global '{s}'; use atomic/Mutex methods", .{nav_obj.name.toSlice(ip)});
                                }
                            }
                        }
                        try self.checkGlobalAccess(data.ty_op.operand);
                        const loaded_ty = self.air.typeOfIndex(inst, ip);
                        _ = try self.checkTypeAllowed(loaded_ty, "load");
                        if (typeContainsMutex(loaded_ty, self.zcu)) {
                            return self.fail("zest.core.mutex_bypass: cannot copy std.zest.Mutex value '{f}'", .{loaded_ty.fmt(self.zcu)});
                        }
                        if ((isHeapOwnerType(loaded_ty, self.zcu) or typeContainsRefCell(loaded_ty, self.zcu)) and self.isIndirectOwnerPtr(data.ty_op.operand)) {
                            const only_std_owner_method = self.owner_load_std_method_use.contains(inst) and
                                !self.owner_load_other_use.contains(inst);
                            if (!only_std_owner_method) {
                                return self.fail("zest.core.use_after_move: cannot copy affine owner or RefCell '{f}' out of borrowed pointer, Box, or container (borrow via '*const T'/'*T' or move out via 'intoInner'/'pop'/'swapRemove'/'fetchRemove'/'std.zest.replace')", .{loaded_ty.fmt(self.zcu)});
                            }
                        }
                        if (self.resolveAllocRoot(data.ty_op.operand)) |lslot| {
                            if (self.err_uninit_owners.get(lslot)) |pl| {
                                try self.err_uninit_owners.put(self.zcu.gpa, inst, pl);
                            }
                            if (self.err_restored_owners.get(lslot)) |restored| {
                                try self.err_restored_owners.put(self.zcu.gpa, inst, restored);
                            }
                        }
                        if (self.resolvePlace(data.ty_op.operand)) |rp| {
                            try self.checkOwnerNotMovedByPlace(rp, loaded_ty, "load");
                            const is_mal_header_copy = ZestCommon.isMultiArrayListStruct(loaded_ty, self.zcu) or
                                ZestCommon.isMultiArrayListSliceStruct(loaded_ty, self.zcu);
                            const lu = classifyType(loaded_ty, self.zcu);
                            if (!is_mal_header_copy) {
                                if (typeContainsRefCell(loaded_ty, self.zcu)) {
                                    // Copying/moving a `RefCell` by value while a `Ref`/`RefMut` guard
                                    // is active would duplicate its live `borrow_state` and alias its
                                    // interior; require exclusive unborrowed access on load.
                                    var move_rc_p = rp;
                                    move_rc_p.is_mut = true;
                                    try self.checkAccessAgainstAllBorrows(move_rc_p, pos, false);
                                } else {
                                    var read_p = rp;
                                    read_p.is_mut = false;
                                    try self.checkAccessAgainstBorrowsEx(read_p, pos, if (lu == .ref or lu == .view) inst else null);
                                }
                            }
                            if (typeContainsRefCellGuard(loaded_ty, self.zcu)) {
                                if (self.resolveAllocRoot(data.ty_op.operand)) |gslot| {
                                    try self.copyAltPlacesToInst(gslot, inst);
                                    if (self.unknown_origin_insts.contains(gslot)) {
                                        try self.unknown_origin_insts.put(self.zcu.gpa, inst, {});
                                    }
                                    if (self.slot_places.get(gslot)) |gsp| {
                                        var gp = gsp;
                                        gp.holder = inst;
                                        gp.is_mut = false;
                                        gp.readonly_view = false;
                                        try self.ssa_places.put(self.zcu.gpa, inst, gp);
                                        try self.recordBorrow(inst, gp);
                                    }
                                    try self.ensureActiveBorrowsForAltPlaces(inst);
                                }
                            }
                            if (lu == .owner or lu == .ref or lu == .view) {
                                var load_ao: std.ArrayListUnmanaged(Place) = .empty;
                                defer load_ao.deinit(self.zcu.gpa);
                                try self.collectAllocatorOriginsRec(data.ty_op.operand, &load_ao, 0);
                                if (self.resolveAllocRoot(data.ty_op.operand)) |lslot| {
                                    if (self.allocator_origins.get(lslot)) |ao| try self.appendUniquePlace(&load_ao, ao);
                                    if (self.allocator_alt_origins.get(lslot)) |list| {
                                        for (list.items) |ao| try self.appendUniquePlace(&load_ao, ao);
                                    }
                                }
                                if (load_ao.items.len > 0) {
                                    const load_can_hold_io = typeCanContainIoOrTask(loaded_ty, self.zcu);
                                    for (load_ao.items) |ao| {
                                        if (self.isSimIoOriginPlace(ao) and !load_can_hold_io) continue;
                                        try self.recordAllocatorOriginForInst(inst, inst, ao);
                                    }
                                }
                            }
                            if (lu == .ref or lu == .view) {
                                const load_slot_opt: ?Air.Inst.Index = blk_ls: {
                                    var s = data.ty_op.operand.toIndex() orelse break :blk_ls null;
                                    for (0..8) |_| {
                                        const sidx = @backingInt(s);
                                        if (tags[sidx] == .ptr_cast) {
                                            s = datas[sidx].ty_op.operand.toIndex() orelse break :blk_ls null;
                                        } else break;
                                    }
                                    if (tags[@backingInt(s)] == .alloc) break :blk_ls s;
                                    break :blk_ls null;
                                };
                                if (load_slot_opt) |lslot| {
                                    try self.copyAltPlacesToInst(lslot, inst);
                                    if (self.unknown_origin_insts.contains(lslot)) {
                                        try self.unknown_origin_insts.put(self.zcu.gpa, inst, {});
                                    }
                                }
                                const maybe_slot = self.resolveAllocRoot(data.ty_op.operand);
                                if (maybe_slot) |slot| {
                                    if (rp.len == 0 and (self.slot_all_static.get(slot) orelse false)) {
                                        try self.ssa_static_refs.put(self.zcu.gpa, inst, {});
                                    }
                                    if (!self.slot_places.contains(slot) or (rp.len == 0 and self.countBorrowsForHolder(slot) > 1)) {
                                        try self.copyBorrowsToHolder(slot, inst);
                                    }
                                    if (rp.len == 0) {
                                        try self.copyAltPlacesToInst(slot, inst);
                                        try self.copyAggElemPlaces(slot, inst);
                                    }
                                }
                                const from_slot = if (maybe_slot) |slot| blk_fs: {
                                    if (rp.len == 1 and rp.steps[0] == .field) {
                                        if (self.agg_elem_places.get(.{ .inst = slot, .idx = rp.steps[0].field })) |fp| {
                                            var fcopy = fp;
                                            fcopy.readonly_view = fcopy.readonly_view or rp.readonly_view;
                                            break :blk_fs fcopy;
                                        }
                                    }
                                    break :blk_fs self.slot_places.get(slot);
                                } else null;
                                // When a loaded mutable slice/pointer (`[]u8`, `*T`) is exclusively
                                // consumed by const-widening `ptr_cast`s (`[]const u8`, `*const T`)
                                // (and optional read-only metadata like `.len`/`dbg_var_val`), no
                                // mutation can occur through this load, so record a shared borrow
                                // (`is_mut = false`) instead of an exclusive mutable borrow.
                                const is_const_cast_only_load = self.load_has_const_cast.contains(inst) and
                                    !self.load_has_other_use.contains(inst);
                                if (from_slot) |sp| {
                                    const slot = maybe_slot.?;
                                    var lp = sp;
                                    var ok = true;
                                    if (!(rp.len == 1 and rp.steps[0] == .field and self.agg_elem_places.contains(.{ .inst = slot, .idx = rp.steps[0].field }))) {
                                        for (rp.steps[0..rp.len]) |step| {
                                            if (!lp.push(step)) {
                                                ok = false;
                                                break;
                                            }
                                        }
                                    }
                                    if (ok) {
                                        lp.holder = sp.holder orelse slot;
                                        lp.readonly_view = lp.readonly_view or rp.readonly_view;
                                        lp.is_mut = if (loaded_ty.zigTypeTag(self.zcu) == .pointer)
                                            (!loaded_ty.ptrInfo(self.zcu).flags.is_const and !is_const_cast_only_load)
                                        else
                                            sp.is_mut;
                                        try self.ssa_places.put(self.zcu.gpa, inst, lp);
                                        if (lp.holder) |lh| {
                                            if (lh != inst and !self.borrow_parent.contains(inst)) {
                                                try self.borrow_parent.put(self.zcu.gpa, inst, lh);
                                            }
                                        }
                                        if (!is_mal_header_copy and rp.len > 0) {
                                            // Keep an active borrow on a spilled ref/view slot live
                                            // through the last use of a projected field load (e.g.
                                            // `const vp = e.value_ptr` loaded out of a spilled `?Entry`
                                            // temporary whose own last use ended here). Parameter spill
                                            // slots have no entry in `active_borrows` and are skipped.
                                            const h = lp.holder.?;
                                            var has_parent_borrow = false;
                                            for (self.active_borrows.items) |b| {
                                                if ((b.holder == h or b.holder == slot) and b.named_borrow == null and !b.is_reservation) {
                                                    has_parent_borrow = true;
                                                    break;
                                                }
                                            }
                                            if (has_parent_borrow) {
                                                try self.recordBorrowExp(h, inst, lp);
                                            }
                                        }
                                    }
                                } else {
                                    var lp = rp;
                                    lp.holder = inst;
                                    lp.is_mut = if (loaded_ty.zigTypeTag(self.zcu) == .pointer)
                                        (!loaded_ty.ptrInfo(self.zcu).flags.is_const and !is_const_cast_only_load)
                                    else
                                        rp.is_mut;
                                    try self.ssa_places.put(self.zcu.gpa, inst, lp);
                                    if (!is_mal_header_copy) {
                                        try self.recordBorrow(inst, lp);
                                    }
                                }
                                if (!is_mal_header_copy) {
                                    try self.ensureActiveBorrowsForAltPlaces(inst);
                                }
                            }
                        }
                        var load_ao: std.ArrayListUnmanaged(Place) = .empty;
                        defer load_ao.deinit(self.zcu.gpa);
                        try self.collectAllocatorOriginsRec(data.ty_op.operand, &load_ao, 0);
                        for (load_ao.items) |ao| {
                            try self.recordAllocatorOriginForInst(inst, inst, ao);
                        }
                    }
                },
                .bit_cast, .bit_cast_safe => {
                    if (self.cur_is_core) {
                        const src_ty = self.air.typeOf(data.ty_op.operand, ip);
                        const dst_ty = self.air.typeOfIndex(inst, ip);
                        if (classifyType(src_ty, self.zcu) != .value or classifyType(dst_ty, self.zcu) != .value) {
                            return self.fail("zest.core.unsafe_cast: @bitCast is only allowed between Value types ('{f}' -> '{f}')", .{ src_ty.fmt(self.zcu), dst_ty.fmt(self.zcu) });
                        }
                        if ((try ZestCommon.typeContainsGpuGlobalSlice(src_ty, self.zcu)) or
                            (try ZestCommon.typeContainsGpuGlobalSlice(dst_ty, self.zcu)))
                        {
                            return self.fail("zest.core.unsafe_cast: @bitCast cannot construct or inspect GPU GlobalSlice capabilities ('{f}' -> '{f}')", .{ src_ty.fmt(self.zcu), dst_ty.fmt(self.zcu) });
                        }
                    }
                },
                .memcpy, .memmove, .memset, .memset_safe => {
                    if (self.cur_is_core) {
                        try self.checkGlobalAccess(data.bin_op.lhs);
                        try self.checkGlobalAccess(data.bin_op.rhs);
                        const dst_ty = self.air.typeOf(data.bin_op.lhs, ip);
                        const elem_ty = dst_ty.childType(self.zcu);
                        if (classifyType(elem_ty, self.zcu) != .value) {
                            return self.fail("zest.core.unsafe_mem: @memcpy/@memset/@memmove only allowed on Value elements, got '{f}'", .{elem_ty.fmt(self.zcu)});
                        }
                        var dst_origins: std.ArrayListUnmanaged(Place) = .empty;
                        defer dst_origins.deinit(self.zcu.gpa);
                        var dst_unk = false;
                        try self.collectRefOriginPlaces(data.bin_op.lhs, false, &dst_origins, &dst_unk);
                        const is_memmove = tag == .memmove;
                        const lhs_mm_inst: ?Air.Inst.Index = if (is_memmove) data.bin_op.lhs.toIndex() else null;
                        for (dst_origins.items) |dp| {
                            if (dp.readonly_view) {
                                return self.fail("zest.core.const_interior_mut: cannot mutate through *const view/owner pointer", .{});
                            }
                            var wp = dp;
                            wp.is_mut = true;
                            try self.checkAccessAgainstBorrowsEx(wp, pos, if (is_memmove) (dp.holder orelse lhs_mm_inst) else null);
                            try self.checkAccessAgainstScopeBorrows(wp, false);
                            try self.recordLoopMutPlace(wp, false);
                        }
                        if (tag == .memcpy or tag == .memmove) {
                            var src_origins: std.ArrayListUnmanaged(Place) = .empty;
                            defer src_origins.deinit(self.zcu.gpa);
                            var src_unk = false;
                            try self.collectRefOriginPlaces(data.bin_op.rhs, false, &src_origins, &src_unk);
                            const rhs_mm_inst: ?Air.Inst.Index = if (is_memmove) data.bin_op.rhs.toIndex() else null;
                            for (src_origins.items) |sp| {
                                var rp = sp;
                                rp.is_mut = false;
                                try self.checkAccessAgainstBorrowsEx(rp, pos, if (is_memmove) (sp.holder orelse rhs_mm_inst) else null);
                                try self.checkAccessAgainstScopeBorrows(rp, false);
                                try self.recordLoopMutPlace(rp, false);
                            }
                            if (tag == .memcpy) {
                                for (dst_origins.items) |dp| {
                                    for (src_origins.items) |sp| {
                                        if (Place.overlaps(dp, sp)) {
                                            return self.fail("zest.core.alias_conflict: @memcpy on overlapping slices", .{});
                                        }
                                    }
                                }
                            }
                        }
                    }
                },
                .ret, .ret_safe => {
                    if (self.cur_is_core) {
                        try self.checkGlobalAccess(data.un_op);
                        const ret_ty = self.air.typeOf(data.un_op, ip);
                        if (!self.ret_checked) {
                            const u = try self.checkTypeAllowed(ret_ty, "return type");
                            if (u == .ref or u == .view) {
                                const is_const_static_ret = !ZestCommon.typeCanContainMutablePtrOrSlice(ret_ty, self.zcu) and
                                    self.isStaticRefValue(data.un_op, 0);
                                if (!is_const_static_ret) {
                                    if (self.borrow_src_param == null) {
                                        return self.fail("zest.core.return_borrow: returning ref/view '{f}' requires a Ref/View/Owner parameter or a static literal (make the borrowed source parameter 0, or return an index/range instead)", .{ret_ty.fmt(self.zcu)});
                                    }
                                }
                            }
                            self.ret_checked = true;
                        }
                        try self.checkNoForgedHandleConstRef(data.un_op);
                        try self.checkReturnBorrowOrigin(data.un_op, ret_ty, false);
                        if (self.hasPendingFutureBorrows(data.un_op)) {
                            return self.fail("zest.core.dangling_return: cannot return Future '{f}' while it holds active spawned borrows (await or cancel before returning)", .{ret_ty.fmt(self.zcu)});
                        }
                        try self.consumeSsaOwner(data.un_op);
                        if (isHeapOwnerType(ret_ty, self.zcu)) {
                            if (self.unwrapOwnerLoadOperand(data.un_op)) |src_ptr| {
                                if (self.resolvePlace(src_ptr)) |src_p| {
                                    try self.markOwnerMovedByPlace(src_p, ret_ty, "zest.core.use_after_move: returning already moved owner '{f}'");
                                }
                            }
                        }
                        if (!self.isStaticRefValue(data.un_op, 0)) {
                            for (self.ret_ptr_moved.items) |rp| {
                                try self.markOwnerMovedByPlace(rp, ret_ty, "zest.core.use_after_move: returning already moved owner '{f}'");
                            }
                        }
                        // SRET return of an uninspected fallible `std` owner-consuming call
                        // (`return OwnedSlice.fromArrayList(alloc, &list);` without `errdefer`)
                        // leaks the moved owner on OOM; restore pending entries before leak check.
                        for (self.ret_ptr_err_restored.items) |r| {
                            self.restoreOwnerOnError(r);
                        }
                        if (data.un_op.toIndex()) |ri| {
                            if (self.err_restored_owners.fetchRemove(ri)) |kv| {
                                self.restoreOwnerOnError(kv.value);
                            }
                        }
                        try self.checkNoLiveOwners("return");
                    }
                    return true;
                },
                .ret_load => {
                    if (self.cur_is_core) {
                        try self.checkGlobalAccess(data.un_op);
                        const ret_ty = self.air.typeOf(data.un_op, ip).childType(self.zcu);
                        if (!self.ret_checked) {
                            const u = try self.checkTypeAllowed(ret_ty, "return type");
                            if (u == .ref or u == .view) {
                                const is_ret_static = !ZestCommon.typeCanContainMutablePtrOrSlice(ret_ty, self.zcu) and
                                    (self.isStaticRefValue(data.un_op, 0) or
                                        (self.ret_ptr_has_static_store and !self.ret_ptr_unknown_origin and self.ret_ptr_ref_places.items.len == 0));
                                if (!is_ret_static) {
                                    if (self.borrow_src_param == null) {
                                        return self.fail("zest.core.return_borrow: returning ref/view '{f}' requires a Ref/View/Owner parameter (make the borrowed source parameter 0, or return an index/range instead)", .{ret_ty.fmt(self.zcu)});
                                    }
                                }
                            }
                            self.ret_checked = true;
                        }
                        try self.checkReturnBorrowOrigin(data.un_op, ret_ty, true);
                        if (isHeapOwnerType(ret_ty, self.zcu)) {
                            if (self.resolvePlace(data.un_op)) |src_p| {
                                try self.markOwnerMovedByPlace(src_p, ret_ty, "zest.core.use_after_move: returning already moved owner '{f}'");
                            }
                        }
                        if (!self.isStaticRefValue(data.un_op, 0)) {
                            for (self.ret_ptr_moved.items) |rp| {
                                try self.markOwnerMovedByPlace(rp, ret_ty, "zest.core.use_after_move: returning already moved owner '{f}'");
                            }
                        }
                        // SRET return of an uninspected fallible `std` owner-consuming call
                        // (`return OwnedSlice.fromArrayList(alloc, &list);` without `errdefer`)
                        // leaks the moved owner on OOM; restore pending entries before leak check.
                        for (self.ret_ptr_err_restored.items) |r| {
                            self.restoreOwnerOnError(r);
                        }
                        if (data.un_op.toIndex()) |ri| {
                            if (self.err_restored_owners.fetchRemove(ri)) |kv| {
                                self.restoreOwnerOnError(kv.value);
                            }
                        }
                        try self.checkNoLiveOwners("return");
                    }
                    return true;
                },
                .call, .call_always_tail, .call_never_tail, .call_never_inline => {
                    if (self.cur_is_core) {
                        const call = self.air.unwrapCall(inst);
                        if (self.iface_dispatch_calls.get(inst)) |disp| {
                            const ret_ty = self.air.typeOfIndex(inst, ip);
                            const callee_ty = self.air.typeOf(call.callee, ip);
                            const callee_fn_ty: ?InternPool.Index = blk_ift: {
                                const ft = if (callee_ty.zigTypeTag(self.zcu) == .pointer) callee_ty.childType(self.zcu) else callee_ty;
                                const fi = ft.toIntern();
                                if (fi != .none and ip.indexToKey(fi) == .func_type) break :blk_ift fi;
                                break :blk_ift null;
                            };
                            const callee_param_types: []const InternPool.Index = if (callee_fn_ty) |fi|
                                ip.indexToKey(fi).func_type.param_types.get(ip)
                            else
                                &.{};
                            try self.processInterfaceMethodCall(inst, pos, disp, call.args[1..], ret_ty, callee_param_types);
                        } else {
                            const callee_nav = ZestCommon.resolveOrigCalleeNav(self.zcu, call.callee) orelse {
                                return self.fail("zest.core.indirect_call: indirect function-pointer call is forbidden in Core Zest", .{});
                            };
                            const ret_ty = self.air.typeOfIndex(inst, ip);
                            const callee_ty = self.air.typeOf(call.callee, ip);
                            const callee_fn_ty: ?InternPool.Index = blk_ft: {
                                const ft = if (callee_ty.zigTypeTag(self.zcu) == .pointer) callee_ty.childType(self.zcu) else callee_ty;
                                const fi = ft.toIntern();
                                if (fi != .none and ip.indexToKey(fi) == .func_type) break :blk_ft fi;
                                break :blk_ft null;
                            };
                            const callee_param_types: []const InternPool.Index = if (callee_fn_ty) |fi|
                                ip.indexToKey(fi).func_type.param_types.get(ip)
                            else
                                &.{};
                            const nav_obj = ip.getNav(callee_nav);
                            const callee_file = self.zcu.fileByIndex(self.zcu.navFileScopeIndex(callee_nav));
                            const callee_fqn = nav_obj.fqn.toSlice(ip);
                            const is_devirt_iface_thunk = callee_file.mod == self.zcu.std_mod and
                                std.mem.eql(u8, nav_obj.name.toSlice(ip), "thunk") and
                                ZestCommon.fqnMatchesPrefix(callee_fqn, "zest.interface.makeThunk(") and
                                call.args.len >= 1 and
                                call.args[0].toInterned() != null and blk_dt: {
                                const a0_ip = call.args[0].toInterned().?;
                                if (Value.fromInterned(a0_ip).isUndef(self.zcu)) break :blk_dt false;
                                const a0_ty = self.air.typeOf(call.args[0], ip);
                                break :blk_dt a0_ty.zigTypeTag(self.zcu) == .pointer and
                                    a0_ty.ptrSize(self.zcu) == .one and
                                    a0_ty.childType(self.zcu).toIntern() == .anyopaque_type;
                            };
                            if (is_devirt_iface_thunk) {
                                try self.processDevirtualizedInterfaceThunkCall(
                                    inst,
                                    pos,
                                    call.args[0],
                                    call.args[1..],
                                    ret_ty,
                                    callee_param_types,
                                );
                            } else {
                                const mal_col = self.extractMalItemsCol(call.callee, call.args);
                                try self.processCallArgsAndReturn(
                                    inst,
                                    pos,
                                    callee_nav,
                                    call.args,
                                    ret_ty,
                                    callee_param_types,
                                    mal_col,
                                );
                            }
                        }
                    }
                },
                .block => {
                    const blk = self.air.unwrapBlock(inst);
                    const fell_term = try self.checkBody(blk.body);
                    if (self.blk_places.fetchRemove(inst)) |pkv| {
                        if (pkv.value) |bp| {
                            var sp = bp;
                            sp.holder = inst;
                            if (self.cur_is_core) {
                                const transferred = if (bp.holder) |bh| self.transferBorrowsToSlot(bh, inst) else false;
                                if (transferred) {
                                    if (bp.holder) |bh| {
                                        if (self.borrow_parent.get(bh)) |bh_parent| {
                                            if (bh_parent != inst and !self.borrow_parent.contains(inst)) {
                                                try self.borrow_parent.put(self.zcu.gpa, inst, bh_parent);
                                            }
                                        }
                                    }
                                } else {
                                    if (bp.holder) |bh| {
                                        if (bh != inst and !self.borrow_parent.contains(inst)) {
                                            try self.borrow_parent.put(self.zcu.gpa, inst, bh);
                                        }
                                    }
                                }
                                try self.checkAccessAgainstBorrows(sp, pos);
                                if (!transferred) {
                                    try self.recordBorrow(inst, sp);
                                }
                            }
                            try self.ssa_places.put(self.zcu.gpa, inst, sp);
                        }
                    }
                    if (self.blk_alt_places.fetchRemove(inst)) |akv| {
                        var alts = akv.value;
                        defer alts.deinit(self.zcu.gpa);
                        if (self.cur_is_core) {
                            const blk_ty = self.air.typeOfIndex(inst, ip);
                            const is_transfer_view_blk = ZestCommon.isStdZestChannel(blk_ty, self.zcu, .{}) or
                                ZestCommon.isStdZestSlotMapTwoMut(blk_ty, self.zcu);
                            const blk_range = if (is_transfer_view_blk and blk.body.len > 0)
                                self.body_ranges.get(@intFromPtr(blk.body.ptr))
                            else
                                null;
                            for (alts.items) |ap| {
                                // For `std.zest.Channel(T)` blocks (e.g. `if (cond) Channel.init(&b1) else Channel.init(&b2)`),
                                // transfer borrows owned by block-local branch temporaries onto the merged block value so the
                                // else branch's backing buffer does not self-conflict with its own dead branch temporary while
                                // preserving outer-scope alias detection and existing conservative checks on generic View structs.
                                if (blk_range) |br| {
                                    if (ap.holder) |ah| {
                                        if (self.def_pos.get(ah)) |ah_pos| {
                                            if (ah_pos >= br.start and ah_pos < br.end) {
                                                _ = self.transferBorrowsToSlot(ah, inst);
                                            }
                                        }
                                    }
                                }
                                var sp = ap;
                                sp.holder = inst;
                                try self.checkAccessAgainstBorrows(sp, pos);
                                try self.addAltPlaceForInst(inst, sp);
                                var dup = false;
                                for (self.active_borrows.items) |b| {
                                    if (b.holder == inst and b.named_borrow == null and !b.is_reservation and
                                        PlaceRoot.eql(b.place.root, sp.root) and b.place.is_mut == sp.is_mut)
                                    {
                                        var bi: usize = 0;
                                        var si: usize = 0;
                                        var steps_match = true;
                                        while (true) {
                                            while (bi < b.place.len and (b.place.steps[bi] == .opt_payload or b.place.steps[bi] == .err_payload)) bi += 1;
                                            while (si < sp.len and (sp.steps[si] == .opt_payload or sp.steps[si] == .err_payload)) si += 1;
                                            if (bi >= b.place.len and si >= sp.len) break;
                                            if (bi >= b.place.len or si >= sp.len or !std.meta.eql(b.place.steps[bi], sp.steps[si])) {
                                                steps_match = false;
                                                break;
                                            }
                                            bi += 1;
                                            si += 1;
                                        }
                                        if (steps_match) {
                                            dup = true;
                                            break;
                                        }
                                    }
                                }
                                if (!dup) try self.recordBorrow(inst, sp);
                                if (sp.root == .alloc and !sp.transitive_ro_backing) {
                                    try self.attachTransitiveRoCursorBackings(sp.root.alloc, inst, true);
                                }
                            }
                        }
                    }
                    if (self.blk_all_static.fetchRemove(inst)) |skv| {
                        if (skv.value and self.cur_is_core) {
                            try self.ssa_static_refs.put(self.zcu.gpa, inst, {});
                        }
                    }
                    if (self.blk_unknown_origins.fetchRemove(inst) != null and self.cur_is_core) {
                        try self.unknown_origin_insts.put(self.zcu.gpa, inst, {});
                    }
                    if (self.blk_alloc_origins.fetchRemove(inst)) |bakv| {
                        var aos = bakv.value;
                        defer aos.deinit(self.zcu.gpa);
                        if (self.cur_is_core) {
                            for (aos.items) |ao| {
                                try self.recordAllocatorOriginForInst(inst, inst, ao);
                            }
                        }
                    }
                    if (self.blk_live_ssa_joins.fetchRemove(inst)) |lkv| {
                        self.ssa_owners.deinit(self.zcu.gpa);
                        self.ssa_owners = lkv.value;
                    }
                    if (self.blk_ssa_owners.fetchRemove(inst) != null and self.cur_is_core) {
                        try self.addSsaOwner(inst);
                    }
                    if (self.blk_err_uninit.fetchRemove(inst)) |kv| {
                        if (self.cur_is_core) {
                            try self.err_uninit_owners.put(self.zcu.gpa, inst, kv.value);
                        }
                    }
                    if (self.blk_err_restored.fetchRemove(inst)) |kv| {
                        if (self.cur_is_core) {
                            try self.err_restored_owners.put(self.zcu.gpa, inst, kv.value);
                        }
                    }
                    if (self.blk_pending_future_borrows.fetchRemove(inst)) |bpfb| {
                        var list = bpfb.value;
                        defer list.deinit(self.zcu.gpa);
                        if (self.cur_is_core) {
                            for (list.items) |pb| try self.appendPendingFutureBorrow(inst, pb);
                        }
                    }
                    if (self.blk_scope_joins.fetchRemove(inst)) |skv| {
                        self.scope_borrows.deinit(self.zcu.gpa);
                        self.scope_borrows = skv.value;
                    }
                    if (self.blk_consumed_ssa_joins.fetchRemove(inst)) |ckv| {
                        self.consumed_ssa_owners.deinit(self.zcu.gpa);
                        self.consumed_ssa_owners = ckv.value;
                    }
                    if (self.blk_write_joins.fetchRemove(inst)) |wkv| {
                        self.adoptWriteState(wkv.value);
                    }
                    if (self.blk_ret_ptr_joins.fetchRemove(inst)) |rkv| {
                        self.adoptRetPtrOriginState(rkv.value);
                    }
                    if (self.blk_joins.fetchRemove(inst)) |kv| {
                        var joined = kv.value;
                        self.owners.deinit(self.zcu.gpa);
                        self.owners = joined;
                        _ = &joined;
                    } else if (fell_term) {
                        return true;
                    }
                },
                .loop => {
                    const gpa = self.zcu.gpa;
                    const blk = self.air.unwrapBlock(inst);
                    var entry_owners = try self.cloneOwners();
                    var entry_owns = true;
                    errdefer if (entry_owns) entry_owners.deinit(gpa);
                    var entry_scope_borrows = try self.cloneScopeBorrows();
                    errdefer if (entry_owns) entry_scope_borrows.deinit(gpa);
                    var entry_consumed_ssa: std.AutoHashMapUnmanaged(Air.Inst.Index, void) = .empty;
                    errdefer if (entry_owns) entry_consumed_ssa.deinit(gpa);
                    var cs_init_it = self.consumed_ssa_owners.keyIterator();
                    while (cs_init_it.next()) |ck| try entry_consumed_ssa.put(gpa, ck.*, {});
                    try self.loop_snapshots.append(gpa, .{
                        .loop_inst = inst,
                        .entry_owners = entry_owners,
                        .entry_consumed_ssa = entry_consumed_ssa,
                        .entry_scope_borrows = entry_scope_borrows,
                    });
                    entry_owns = false;
                    defer {
                        var e = self.loop_snapshots.pop().?;
                        e.deinit(gpa);
                    }
                    _ = try self.checkBody(blk.body);
                },
                .br => {
                    if (self.cur_is_core) {
                        try self.checkNoForgedHandleConstRef(data.br.operand);
                    }
                    const target_blk = data.br.block_inst;
                    if (self.blk_joins.getPtr(target_blk)) |jm| {
                        try self.joinOwnersInto(jm, &self.owners);
                    } else {
                        try self.blk_joins.put(self.zcu.gpa, target_blk, try self.cloneOwners());
                    }
                    if (self.blk_scope_joins.getPtr(target_blk)) |sm| {
                        try joinScopeBorrowsInto(self.zcu.gpa, sm, &self.scope_borrows);
                    } else {
                        try self.blk_scope_joins.put(self.zcu.gpa, target_blk, try self.cloneScopeBorrows());
                    }
                    if (self.blk_consumed_ssa_joins.getPtr(target_blk)) |cm| {
                        var cit = self.consumed_ssa_owners.iterator();
                        while (cit.next()) |kv| {
                            if (!cm.contains(kv.key_ptr.*)) {
                                try cm.put(self.zcu.gpa, kv.key_ptr.*, kv.value_ptr.*);
                            }
                        }
                    } else {
                        try self.blk_consumed_ssa_joins.put(self.zcu.gpa, target_blk, try self.consumed_ssa_owners.clone(self.zcu.gpa));
                    }
                    if (self.blk_write_joins.getPtr(target_blk)) |wm| {
                        const cur_w = self.currentWriteStateView();
                        try joinWriteStateInto(self.zcu.gpa, wm, &cur_w);
                    } else {
                        var cloned_w = try self.cloneWriteState();
                        errdefer cloned_w.deinit(self.zcu.gpa);
                        try self.blk_write_joins.put(self.zcu.gpa, target_blk, cloned_w);
                    }
                    if (self.blk_ret_ptr_joins.getPtr(target_blk)) |rm| {
                        const cur_r = self.currentRetPtrOriginStateView();
                        try joinRetPtrOriginStateInto(self.zcu.gpa, rm, &cur_r);
                    } else {
                        var cloned_r = try self.cloneRetPtrOriginState();
                        errdefer cloned_r.deinit(self.zcu.gpa);
                        try self.blk_ret_ptr_joins.put(self.zcu.gpa, target_blk, cloned_r);
                    }
                    if (self.cur_is_core) {
                        const br_op = data.br.operand;
                        try self.checkGlobalAccess(br_op);
                        const br_was_ssa = if (br_op.toIndex()) |bi| self.ssa_owners.contains(bi) else false;
                        try self.consumeSsaOwner(br_op);
                        const blk_ty = self.air.typeOfIndex(target_blk, ip);
                        if (br_was_ssa and isHeapOwnerType(blk_ty, self.zcu)) {
                            try self.blk_ssa_owners.put(self.zcu.gpa, target_blk, {});
                        }
                    }
                    // Join remaining live SSA owners AFTER `consumeSsaOwner(br_op)` so
                    // SSA owners created inside a terminating branch (e.g. `if (opt) |b|`)
                    // propagate across `br` to the enclosing block for leak detection,
                    // while a `break :blk owner` result is not double-counted.
                    if (self.blk_live_ssa_joins.getPtr(target_blk)) |lm| {
                        var lit = self.ssa_owners.keyIterator();
                        while (lit.next()) |k| {
                            try lm.put(self.zcu.gpa, k.*, {});
                        }
                    } else {
                        try self.blk_live_ssa_joins.put(self.zcu.gpa, target_blk, try self.ssa_owners.clone(self.zcu.gpa));
                    }
                    if (self.cur_is_core) {
                        const br_op = data.br.operand;
                        const blk_ty = self.air.typeOfIndex(target_blk, ip);
                        if (br_op.toIndex()) |bi| {
                            if (self.err_uninit_owners.get(bi)) |pl| {
                                try self.blk_err_uninit.put(self.zcu.gpa, target_blk, pl);
                            }
                            if (self.err_restored_owners.get(bi)) |restored| {
                                try self.blk_err_restored.put(self.zcu.gpa, target_blk, restored);
                            }
                            if (self.pending_future_borrows.get(bi)) |list| {
                                const gop_pfb = try self.blk_pending_future_borrows.getOrPut(self.zcu.gpa, target_blk);
                                if (!gop_pfb.found_existing) gop_pfb.value_ptr.* = .empty;
                                for (list.items) |pb| {
                                    var dup = false;
                                    for (gop_pfb.value_ptr.items) |ex| {
                                        if (PendingScopeBorrow.eql(ex, pb)) {
                                            dup = true;
                                            break;
                                        }
                                    }
                                    if (!dup) try gop_pfb.value_ptr.append(self.zcu.gpa, pb);
                                }
                            }
                        }
                        var br_aos: std.ArrayListUnmanaged(Place) = .empty;
                        defer br_aos.deinit(self.zcu.gpa);
                        try self.collectAllocatorOriginsRec(br_op, &br_aos, 0);
                        if (br_aos.items.len > 0) {
                            const gop_ao = try self.blk_alloc_origins.getOrPut(self.zcu.gpa, target_blk);
                            if (!gop_ao.found_existing) gop_ao.value_ptr.* = .empty;
                            for (br_aos.items) |ao| try self.appendUniquePlace(gop_ao.value_ptr, ao);
                        }
                        const bu = classifyType(blk_ty, self.zcu);
                        if (bu == .ref or bu == .view or typeContainsRefCellGuard(blk_ty, self.zcu)) {
                            const br_is_static = if (typeContainsRefCellGuard(blk_ty, self.zcu))
                                self.isNullRef(br_op)
                            else
                                self.isStaticRefValue(br_op, 0);
                            if (self.blk_all_static.getPtr(target_blk)) |all_s| {
                                if (!br_is_static) all_s.* = false;
                            } else {
                                try self.blk_all_static.put(self.zcu.gpa, target_blk, br_is_static);
                            }
                            if (!br_is_static) {
                                const br_p = self.resolvePlace(br_op);
                                var br_alts: std.ArrayListUnmanaged(Place) = .empty;
                                defer br_alts.deinit(self.zcu.gpa);
                                var br_unk = false;
                                try self.collectRefOriginPlaces(br_op, false, &br_alts, &br_unk);
                                if (br_unk or br_alts.items.len == 0) {
                                    try self.blk_unknown_origins.put(self.zcu.gpa, target_blk, {});
                                }
                                if (br_alts.items.len > 0) {
                                    const gop = try self.blk_alt_places.getOrPut(self.zcu.gpa, target_blk);
                                    if (!gop.found_existing) gop.value_ptr.* = .empty;
                                    for (br_alts.items) |ap| try self.appendUniquePlace(gop.value_ptr, ap);
                                }
                                if (self.blk_places.getPtr(target_blk)) |existing| {
                                    if (existing.*) |ep| {
                                        if (ep.root == .alloc) {
                                            // Preserve stack allocation provenance so dangling_return fires.
                                        } else if (br_p) |bp| {
                                            if (bp.root == .alloc) {
                                                existing.* = bp;
                                            } else if (!PlaceRoot.eql(ep.root, bp.root)) {
                                                existing.* = null;
                                            }
                                        } else {
                                            existing.* = null;
                                        }
                                    } else if (br_p) |bp| {
                                        if (bp.root == .alloc) existing.* = bp;
                                    }
                                } else {
                                    try self.blk_places.put(self.zcu.gpa, target_blk, br_p);
                                }
                            }
                        }
                    }
                    return true;
                },
                .dbg_inline_block => {
                    const dbg_blk = self.air.unwrapDbgBlock(inst);
                    const saved_nav = self.cur_nav;
                    const saved_dbg = self.cur_dbg;
                    const saved_is_core = self.cur_is_core;
                    const inline_nav = self.zcu.funcInfo(dbg_blk.func).owner_nav;
                    const orig_inline_nav = ZestCommon.resolveFuncOrigNav(self.zcu, dbg_blk.func);
                    const inline_file = self.zcu.fileByIndex(self.zcu.navFileScopeIndex(orig_inline_nav));
                    if (self.cur_is_core and inline_file.mod == self.zcu.std_mod) {
                        const inline_fqn = ip.getNav(orig_inline_nav).fqn.toSlice(ip);
                        const is_zest_iface_helper = ZestCommon.fqnMatchesPrefix(inline_fqn, "zest.interface.");
                        const is_zest_iface_make = is_zest_iface_helper and
                            ZestCommon.fqnMatchesPrefix(inline_fqn, "zest.interface.make");
                        const inline_ret_ty = self.air.typeOfIndex(inst, ip);
                        const unwrapped_ret_ty = ZestCommon.unwrapOptAndErr(inline_ret_ty, self.zcu);
                        const is_ro_iface_ret = is_zest_iface_helper and blk_ro: {
                            if (self.zcu.interface_types.get(unwrapped_ret_ty.toIntern())) |ii| {
                                break :blk_ro !ii.is_mut;
                            }
                            break :blk_ro false;
                        };
                        var inline_args_buf: [16]Air.Inst.Ref = undefined;
                        var inline_param_types_buf: [16]InternPool.Index = undefined;
                        var n_inline_args: usize = 0;
                        for (dbg_blk.body) |binst| {
                            const bidx = @backingInt(binst);
                            if (tags[bidx] != .dbg_arg_inline) continue;
                            const arg_ref = datas[bidx].pl_op.operand;
                            // For `std.zest.interface.{makeComptime,upcast,downcast}`, `dbg_arg_inline`
                            // includes comptime params (`I: type`, `Concrete: type`,
                            // `embed_field: []const u8`, `vtable: *const I.VTable`). Strip defined
                            // comptime params (rejecting `undefined` so a forged vtable can never
                            // sneak through) AND build a matching runtime `inline_param_types` slice
                            // so `processCallArgsAndReturn` sees exact 1-to-1 alignment with the
                            // runtime `ptr`/`sub`/`iface` argument. For read-only interface results
                            // (`!iface_info.is_mut`), present a mutable `*Child` input as `*const Child`
                            // so multiple shared views of a `var` coexist without false `alias_conflict`.
                            if (is_zest_iface_helper) {
                                if (arg_ref.toInterned()) |arg_ip| {
                                    if (Value.fromInterned(arg_ip).isUndef(self.zcu)) {
                                        return self.fail("zest.core.type_wall: undefined argument to internal interface helper is forbidden", .{});
                                    }
                                    const aty = self.air.typeOf(arg_ref, ip);
                                    if (aty.zigTypeTag(self.zcu) == .type) continue;
                                    if (aty.isSlice(self.zcu) and aty.childType(self.zcu).toIntern() == .u8_type and aty.ptrInfo(self.zcu).flags.is_const) continue;
                                    if (aty.zigTypeTag(self.zcu) == .pointer and aty.ptrSize(self.zcu) == .one and aty.ptrInfo(self.zcu).flags.is_const) {
                                        const child_ip = aty.childType(self.zcu).toIntern();
                                        var vit = self.zcu.interface_types.valueIterator();
                                        var is_iface_vtable = false;
                                        while (vit.next()) |ii| {
                                            if (ii.vtable_ty == child_ip) {
                                                is_iface_vtable = true;
                                                break;
                                            }
                                        }
                                        if (is_iface_vtable) continue;
                                    }
                                }
                            }
                            if (n_inline_args < inline_args_buf.len) {
                                inline_args_buf[n_inline_args] = arg_ref;
                                const aty = self.air.typeOf(arg_ref, ip);
                                // Enforce the `typeCanContainScope` soundness invariant for interfaces:
                                // since `typeCanContainScope(I)` returns false, concrete types containing
                                // a `Scope`, `TaskGroup`, `Io.Group`, or `Future` must never be erased
                                // into an interface View (neither directly nor via optional coercion).
                                if (is_zest_iface_make) {
                                    const maybe_ptr_ty = if (aty.zigTypeTag(self.zcu) == .optional) aty.optionalChild(self.zcu) else aty;
                                    if (maybe_ptr_ty.zigTypeTag(self.zcu) == .pointer) {
                                        const concrete_ty = maybe_ptr_ty.childType(self.zcu);
                                        if (ZestCommon.typeCanContainScope(concrete_ty, self.zcu, 0)) {
                                            return self.fail("zest.core.type_wall: cannot erase Scope/TaskGroup/Future-containing type '{f}' into interface '{f}'", .{
                                                concrete_ty.fmt(self.zcu),
                                                unwrapped_ret_ty.fmt(self.zcu),
                                            });
                                        }
                                    }
                                }
                                var param_ty_ip = aty.toIntern();
                                if (is_ro_iface_ret) {
                                    if (aty.zigTypeTag(self.zcu) == .pointer and aty.ptrSize(self.zcu) == .one and !aty.ptrInfo(self.zcu).flags.is_const) {
                                        param_ty_ip = (try self.pt.singleConstPtrType(aty.childType(self.zcu))).toIntern();
                                    } else if (aty.zigTypeTag(self.zcu) == .optional) {
                                        const opt_child = aty.optionalChild(self.zcu);
                                        if (opt_child.zigTypeTag(self.zcu) == .pointer and opt_child.ptrSize(self.zcu) == .one and !opt_child.ptrInfo(self.zcu).flags.is_const) {
                                            const cptr = try self.pt.singleConstPtrType(opt_child.childType(self.zcu));
                                            param_ty_ip = (try self.pt.optionalType(cptr.toIntern())).toIntern();
                                        } else if (self.zcu.isInterfaceType(opt_child)) {
                                            param_ty_ip = inline_ret_ty.toIntern();
                                        }
                                    } else if (self.zcu.isInterfaceType(aty)) {
                                        param_ty_ip = inline_ret_ty.toIntern();
                                    }
                                }
                                inline_param_types_buf[n_inline_args] = param_ty_ip;
                                n_inline_args += 1;
                            }
                        }
                        const fn_ty = self.zcu.funcInfo(dbg_blk.func).ty;
                        const inline_param_types: []const InternPool.Index = if (is_zest_iface_helper)
                            inline_param_types_buf[0..n_inline_args]
                        else if (fn_ty != .none and ip.indexToKey(fn_ty) == .func_type)
                            ip.indexToKey(fn_ty).func_type.param_types.get(ip)
                        else
                            &.{};
                        try self.processCallArgsAndReturn(
                            inst,
                            pos,
                            orig_inline_nav,
                            inline_args_buf[0..n_inline_args],
                            inline_ret_ty,
                            inline_param_types,
                            null,
                        );
                    }
                    self.cur_nav = inline_nav;
                    self.cur_dbg = null;
                    self.cur_is_core = inline_file.isZest();
                    defer {
                        self.cur_nav = saved_nav;
                        self.cur_dbg = saved_dbg;
                        self.cur_is_core = saved_is_core;
                    }
                    const fell_term = try self.checkBody(dbg_blk.body);
                    if (self.blk_places.fetchRemove(inst)) |pkv| {
                        if (pkv.value) |bp| {
                            var sp = bp;
                            sp.holder = inst;
                            if (saved_is_core) {
                                try self.recordBorrow(inst, sp);
                            }
                            try self.ssa_places.put(self.zcu.gpa, inst, sp);
                        }
                    }
                    if (self.blk_alt_places.fetchRemove(inst)) |akv| {
                        var alts = akv.value;
                        defer alts.deinit(self.zcu.gpa);
                        if (saved_is_core) {
                            for (alts.items) |ap| {
                                var sp = ap;
                                sp.holder = inst;
                                try self.addAltPlaceForInst(inst, sp);
                                try self.recordBorrow(inst, sp);
                            }
                        }
                    }
                    if (self.blk_unknown_origins.fetchRemove(inst) != null and saved_is_core) {
                        try self.unknown_origin_insts.put(self.zcu.gpa, inst, {});
                    }
                    if (self.blk_alloc_origins.fetchRemove(inst)) |bakv| {
                        var aos = bakv.value;
                        defer aos.deinit(self.zcu.gpa);
                        if (saved_is_core) {
                            for (aos.items) |ao| {
                                try self.recordAllocatorOriginForInst(inst, inst, ao);
                            }
                        }
                    }
                    if (self.blk_live_ssa_joins.fetchRemove(inst)) |lkv| {
                        self.ssa_owners.deinit(self.zcu.gpa);
                        self.ssa_owners = lkv.value;
                    }
                    if (self.blk_ssa_owners.fetchRemove(inst) != null and saved_is_core) {
                        try self.addSsaOwner(inst);
                    }
                    if (self.blk_scope_joins.fetchRemove(inst)) |skv| {
                        self.scope_borrows.deinit(self.zcu.gpa);
                        self.scope_borrows = skv.value;
                    }
                    if (self.blk_consumed_ssa_joins.fetchRemove(inst)) |ckv| {
                        self.consumed_ssa_owners.deinit(self.zcu.gpa);
                        self.consumed_ssa_owners = ckv.value;
                    }
                    if (self.blk_write_joins.fetchRemove(inst)) |wkv| {
                        self.adoptWriteState(wkv.value);
                    }
                    if (self.blk_ret_ptr_joins.fetchRemove(inst)) |rkv| {
                        self.adoptRetPtrOriginState(rkv.value);
                    }
                    if (self.blk_joins.fetchRemove(inst)) |kv| {
                        var joined = kv.value;
                        self.owners.deinit(self.zcu.gpa);
                        self.owners = joined;
                        _ = &joined;
                    } else if (fell_term) {
                        return true;
                    }
                },
                .@"try", .try_cold => {
                    const tr = self.air.unwrapTry(inst);
                    if (self.cur_is_core) try self.consumeSsaOwner(tr.error_union);
                    var saved = try self.cloneOwners();
                    defer saved.deinit(self.zcu.gpa);
                    var saved_writes = try self.cloneWriteState();
                    defer saved_writes.deinit(self.zcu.gpa);
                    var saved_ret_origins = try self.cloneRetPtrOriginState();
                    defer saved_ret_origins.deinit(self.zcu.gpa);
                    var saved_scope_borrows = try self.cloneScopeBorrows();
                    defer saved_scope_borrows.deinit(self.zcu.gpa);
                    var saved_ssa_owners = try self.cloneSsaOwners();
                    defer saved_ssa_owners.deinit(self.zcu.gpa);
                    const saved_ret_moved = self.ret_ptr_moved.items.len;
                    const saved_ret_err_restored = self.ret_ptr_err_restored.items.len;
                    self.dischargeErrOwnerRef(tr.error_union, true);
                    _ = try self.checkTerminatingBranchBody(tr.else_body);
                    self.ret_ptr_moved.shrinkRetainingCapacity(saved_ret_moved);
                    self.ret_ptr_err_restored.shrinkRetainingCapacity(saved_ret_err_restored);
                    self.owners.deinit(self.zcu.gpa);
                    self.owners = try saved.clone(self.zcu.gpa);
                    try self.restoreWriteState(&saved_writes);
                    try self.restoreRetPtrOriginState(&saved_ret_origins);
                    try self.restoreScopeBorrows(&saved_scope_borrows);
                    try self.restoreSsaOwners(&saved_ssa_owners);
                    if (self.cur_is_core) {
                        if (tr.error_union.toIndex()) |eui| {
                            if (self.alt_places.contains(eui) and eui != inst and !self.borrow_parent.contains(inst)) {
                                try self.borrow_parent.put(self.zcu.gpa, inst, eui);
                            }
                            try self.copyAltPlacesToInst(eui, inst);
                            try self.ensureActiveBorrowsForAltPlaces(inst);
                        }
                        try self.copyPendingFutureBorrows(tr.error_union, inst);
                        var try_ao: std.ArrayListUnmanaged(Place) = .empty;
                        defer try_ao.deinit(self.zcu.gpa);
                        try self.collectAllocatorOriginsRec(tr.error_union, &try_ao, 0);
                        for (try_ao.items) |ao| {
                            try self.recordAllocatorOriginForInst(inst, inst, ao);
                        }
                        if (isHeapOwnerType(self.air.typeOfIndex(inst, ip), self.zcu)) {
                            try self.addSsaOwner(inst);
                        }
                    }
                },
                .try_ptr, .try_ptr_cold => {
                    const tp = self.air.unwrapTryPtr(inst);
                    var saved = try self.cloneOwners();
                    defer saved.deinit(self.zcu.gpa);
                    var saved_writes = try self.cloneWriteState();
                    defer saved_writes.deinit(self.zcu.gpa);
                    var saved_ret_origins = try self.cloneRetPtrOriginState();
                    defer saved_ret_origins.deinit(self.zcu.gpa);
                    var saved_scope_borrows = try self.cloneScopeBorrows();
                    defer saved_scope_borrows.deinit(self.zcu.gpa);
                    var saved_ssa_owners = try self.cloneSsaOwners();
                    defer saved_ssa_owners.deinit(self.zcu.gpa);
                    const saved_ret_moved = self.ret_ptr_moved.items.len;
                    const saved_ret_err_restored = self.ret_ptr_err_restored.items.len;
                    self.dischargeErrOwnerRef(tp.error_union_ptr, true);
                    _ = try self.checkTerminatingBranchBody(tp.else_body);
                    self.ret_ptr_moved.shrinkRetainingCapacity(saved_ret_moved);
                    self.ret_ptr_err_restored.shrinkRetainingCapacity(saved_ret_err_restored);
                    self.owners.deinit(self.zcu.gpa);
                    self.owners = try saved.clone(self.zcu.gpa);
                    try self.restoreWriteState(&saved_writes);
                    try self.restoreRetPtrOriginState(&saved_ret_origins);
                    try self.restoreScopeBorrows(&saved_scope_borrows);
                    try self.restoreSsaOwners(&saved_ssa_owners);
                    if (self.cur_is_core) {
                        if (tp.error_union_ptr.toIndex()) |eui| {
                            if (self.alt_places.contains(eui) and eui != inst and !self.borrow_parent.contains(inst)) {
                                try self.borrow_parent.put(self.zcu.gpa, inst, eui);
                            }
                            try self.copyAltPlacesToInst(eui, inst);
                            try self.ensureActiveBorrowsForAltPlaces(inst);
                        }
                    }
                },
                .cond_br => {
                    const cb = self.air.unwrapCondBr(inst);
                    const gpa = self.zcu.gpa;
                    var base = try self.cloneOwners();
                    defer base.deinit(gpa);
                    var base_writes = try self.cloneWriteState();
                    defer base_writes.deinit(gpa);
                    var base_scope_borrows = try self.cloneScopeBorrows();
                    defer base_scope_borrows.deinit(gpa);
                    var base_ssa_owners = try self.cloneSsaOwners();
                    defer base_ssa_owners.deinit(gpa);
                    var base_err_uninit = try self.err_uninit_owners.clone(gpa);
                    defer base_err_uninit.deinit(gpa);
                    var base_err_restored = try self.err_restored_owners.clone(gpa);
                    defer base_err_restored.deinit(gpa);
                    var base_ret_err_restored = try self.ret_ptr_err_restored.clone(gpa);
                    defer base_ret_err_restored.deinit(gpa);
                    var base_ret_origins = try self.cloneRetPtrOriginState();
                    defer base_ret_origins.deinit(gpa);
                    const saved_ret_moved = self.ret_ptr_moved.items.len;

                    var cond_end: u32 = 0;
                    if (cb.then_body.len > 0) {
                        if (self.body_ranges.get(@intFromPtr(cb.then_body.ptr))) |r| {
                            if (r.end > cond_end) cond_end = r.end;
                        }
                    }
                    if (cb.else_body.len > 0) {
                        if (self.body_ranges.get(@intFromPtr(cb.else_body.ptr))) |r| {
                            if (r.end > cond_end) cond_end = r.end;
                        }
                    }
                    const cond_end_opt: ?u32 = if (cond_end > 0) cond_end else null;

                    self.applyCondOwnerRefinement(data.pl_op.operand, true);
                    const then_term = try self.checkBranchBody(cb.then_body, cond_end_opt);
                    var then_owners = try self.cloneOwners();
                    defer then_owners.deinit(gpa);
                    var then_writes = try self.cloneWriteState();
                    defer then_writes.deinit(gpa);
                    var then_scope_borrows = try self.cloneScopeBorrows();
                    defer then_scope_borrows.deinit(gpa);
                    var then_ssa_owners = try self.cloneSsaOwners();
                    defer then_ssa_owners.deinit(gpa);
                    var then_err_uninit = try self.err_uninit_owners.clone(gpa);
                    defer then_err_uninit.deinit(gpa);
                    var then_err_restored = try self.err_restored_owners.clone(gpa);
                    defer then_err_restored.deinit(gpa);
                    var then_ret_err_restored = try self.ret_ptr_err_restored.clone(gpa);
                    defer then_ret_err_restored.deinit(gpa);
                    var then_ret_origins = try self.cloneRetPtrOriginState();
                    defer then_ret_origins.deinit(gpa);

                    self.ret_ptr_moved.shrinkRetainingCapacity(saved_ret_moved);
                    self.ret_ptr_err_restored.deinit(gpa);
                    self.ret_ptr_err_restored = try base_ret_err_restored.clone(gpa);
                    try self.restoreRetPtrOriginState(&base_ret_origins);
                    self.owners.deinit(gpa);
                    self.owners = try base.clone(gpa);
                    try self.restoreWriteState(&base_writes);
                    try self.restoreScopeBorrows(&base_scope_borrows);
                    try self.restoreSsaOwners(&base_ssa_owners);
                    self.err_uninit_owners.deinit(gpa);
                    self.err_uninit_owners = try base_err_uninit.clone(gpa);
                    self.err_restored_owners.deinit(gpa);
                    self.err_restored_owners = try base_err_restored.clone(gpa);
                    self.applyCondOwnerRefinement(data.pl_op.operand, false);
                    const else_term = try self.checkBranchBody(cb.else_body, cond_end_opt);

                    if (then_term and else_term) return true;
                    if (!then_term and !else_term) {
                        try self.joinOwnersInto(&self.owners, &then_owners);
                        try self.joinCurrentWriteState(&then_writes);
                        try self.joinCurrentRetPtrOriginState(&then_ret_origins);
                        try joinScopeBorrowsInto(gpa, &self.scope_borrows, &then_scope_borrows);
                        try self.joinCurrentSsaOwners(&then_ssa_owners);
                        var eu_it = then_err_uninit.iterator();
                        while (eu_it.next()) |kv| {
                            try self.err_uninit_owners.put(gpa, kv.key_ptr.*, kv.value_ptr.*);
                        }
                        var er_it = then_err_restored.iterator();
                        while (er_it.next()) |kv| {
                            try self.err_restored_owners.put(gpa, kv.key_ptr.*, kv.value_ptr.*);
                        }
                        for (then_ret_err_restored.items) |r| {
                            try self.ret_ptr_err_restored.append(gpa, r);
                        }
                    } else if (!then_term and else_term) {
                        self.owners.deinit(gpa);
                        self.owners = try then_owners.clone(gpa);
                        try self.restoreWriteState(&then_writes);
                        try self.restoreRetPtrOriginState(&then_ret_origins);
                        try self.restoreScopeBorrows(&then_scope_borrows);
                        try self.restoreSsaOwners(&then_ssa_owners);
                        self.err_uninit_owners.deinit(gpa);
                        self.err_uninit_owners = try then_err_uninit.clone(gpa);
                        self.err_restored_owners.deinit(gpa);
                        self.err_restored_owners = try then_err_restored.clone(gpa);
                        self.ret_ptr_err_restored.deinit(gpa);
                        self.ret_ptr_err_restored = try then_ret_err_restored.clone(gpa);
                    }
                    return false;
                },
                .switch_br, .loop_switch_br => {
                    const sw = self.air.unwrapSwitch(inst);
                    const gpa = self.zcu.gpa;
                    const is_loop_sw = tag == .loop_switch_br;
                    if (is_loop_sw) {
                        var entry_owners = try self.cloneOwners();
                        var entry_owns = true;
                        errdefer if (entry_owns) entry_owners.deinit(gpa);
                        var entry_scope_borrows = try self.cloneScopeBorrows();
                        errdefer if (entry_owns) entry_scope_borrows.deinit(gpa);
                        var entry_consumed_ssa: std.AutoHashMapUnmanaged(Air.Inst.Index, void) = .empty;
                        errdefer if (entry_owns) entry_consumed_ssa.deinit(gpa);
                        var cs_init_it = self.consumed_ssa_owners.keyIterator();
                        while (cs_init_it.next()) |ck| try entry_consumed_ssa.put(gpa, ck.*, {});
                        try self.loop_snapshots.append(gpa, .{
                            .loop_inst = inst,
                            .entry_owners = entry_owners,
                            .entry_consumed_ssa = entry_consumed_ssa,
                            .entry_scope_borrows = entry_scope_borrows,
                        });
                        entry_owns = false;
                    }
                    defer if (is_loop_sw) {
                        var e = self.loop_snapshots.pop().?;
                        e.deinit(gpa);
                    };
                    var base = try self.cloneOwners();
                    defer base.deinit(gpa);
                    var base_writes = try self.cloneWriteState();
                    defer base_writes.deinit(gpa);
                    var base_scope_borrows = try self.cloneScopeBorrows();
                    defer base_scope_borrows.deinit(gpa);
                    var base_ssa_owners = try self.cloneSsaOwners();
                    defer base_ssa_owners.deinit(gpa);
                    var base_err_uninit = try self.err_uninit_owners.clone(gpa);
                    defer base_err_uninit.deinit(gpa);
                    var base_err_restored = try self.err_restored_owners.clone(gpa);
                    defer base_err_restored.deinit(gpa);
                    var base_ret_err_restored = try self.ret_ptr_err_restored.clone(gpa);
                    defer base_ret_err_restored.deinit(gpa);
                    var base_ret_origins = try self.cloneRetPtrOriginState();
                    defer base_ret_origins.deinit(gpa);
                    const saved_ret_moved = self.ret_ptr_moved.items.len;
                    var acc: ?OwnerMap = null;
                    errdefer if (acc) |*a| a.deinit(gpa);
                    var acc_writes: ?WriteState = null;
                    errdefer if (acc_writes) |*aw| aw.deinit(gpa);
                    var acc_scope_borrows: ?std.ArrayListUnmanaged(ScopeBorrow) = null;
                    defer if (acc_scope_borrows) |*asb| asb.deinit(gpa);
                    var acc_ssa_owners: ?SsaOwnerState = null;
                    defer if (acc_ssa_owners) |*aso| aso.deinit(gpa);
                    var acc_err_uninit: ?std.AutoHashMapUnmanaged(Air.Inst.Index, Place) = null;
                    defer if (acc_err_uninit) |*aeu| aeu.deinit(gpa);
                    var acc_err_restored: ?std.AutoHashMapUnmanaged(Air.Inst.Index, ErrRestoredOwner) = null;
                    defer if (acc_err_restored) |*aer| aer.deinit(gpa);
                    var acc_ret_err_restored: ?std.ArrayListUnmanaged(ErrRestoredOwner) = null;
                    defer if (acc_ret_err_restored) |*arer| arer.deinit(gpa);
                    var acc_ret_origins: ?RetPtrOriginState = null;
                    defer if (acc_ret_origins) |*aro| aro.deinit(gpa);

                    var sw_end: u32 = 0;
                    {
                        var end_it = sw.iterateCases();
                        while (end_it.next()) |c| {
                            if (c.body.len > 0) {
                                if (self.body_ranges.get(@intFromPtr(c.body.ptr))) |r| {
                                    if (r.end > sw_end) sw_end = r.end;
                                }
                            }
                        }
                        const eb_end = end_it.elseBody();
                        if (eb_end.len > 0) {
                            if (self.body_ranges.get(@intFromPtr(eb_end.ptr))) |r| {
                                if (r.end > sw_end) sw_end = r.end;
                            }
                        }
                    }
                    const sw_end_opt: ?u32 = if (sw_end > 0) sw_end else null;

                    var it = sw.iterateCases();
                    while (it.next()) |c| {
                        self.ret_ptr_moved.shrinkRetainingCapacity(saved_ret_moved);
                        self.ret_ptr_err_restored.deinit(gpa);
                        self.ret_ptr_err_restored = try base_ret_err_restored.clone(gpa);
                        try self.restoreRetPtrOriginState(&base_ret_origins);
                        self.owners.deinit(gpa);
                        self.owners = try base.clone(gpa);
                        try self.restoreWriteState(&base_writes);
                        try self.restoreScopeBorrows(&base_scope_borrows);
                        try self.restoreSsaOwners(&base_ssa_owners);
                        self.err_uninit_owners.deinit(gpa);
                        self.err_uninit_owners = try base_err_uninit.clone(gpa);
                        self.err_restored_owners.deinit(gpa);
                        self.err_restored_owners = try base_err_restored.clone(gpa);
                        if (!try self.checkBranchBody(c.body, sw_end_opt)) {
                            if (acc) |*a| {
                                try self.joinOwnersInto(a, &self.owners);
                            } else {
                                acc = try self.cloneOwners();
                            }
                            if (acc_writes) |*aw| {
                                const cur_w = self.currentWriteStateView();
                                try joinWriteStateInto(gpa, aw, &cur_w);
                            } else {
                                acc_writes = try self.cloneWriteState();
                            }
                            if (acc_scope_borrows) |*asb| {
                                try joinScopeBorrowsInto(gpa, asb, &self.scope_borrows);
                            } else {
                                acc_scope_borrows = try self.cloneScopeBorrows();
                            }
                            if (acc_ssa_owners) |*aso| {
                                try self.joinSsaOwnersInto(aso, &.{ .live = self.ssa_owners, .consumed = self.consumed_ssa_owners });
                            } else {
                                acc_ssa_owners = try self.cloneSsaOwners();
                            }
                            if (acc_err_uninit) |*aeu| {
                                var euit = self.err_uninit_owners.iterator();
                                while (euit.next()) |kv| try aeu.put(gpa, kv.key_ptr.*, kv.value_ptr.*);
                            } else {
                                acc_err_uninit = try self.err_uninit_owners.clone(gpa);
                            }
                            if (acc_err_restored) |*aer| {
                                var erit = self.err_restored_owners.iterator();
                                while (erit.next()) |kv| try aer.put(gpa, kv.key_ptr.*, kv.value_ptr.*);
                            } else {
                                acc_err_restored = try self.err_restored_owners.clone(gpa);
                            }
                            if (acc_ret_err_restored) |*arer| {
                                for (self.ret_ptr_err_restored.items) |r| try arer.append(gpa, r);
                            } else {
                                acc_ret_err_restored = try self.ret_ptr_err_restored.clone(gpa);
                            }
                            if (acc_ret_origins) |*aro| {
                                const cur_r = self.currentRetPtrOriginStateView();
                                try joinRetPtrOriginStateInto(gpa, aro, &cur_r);
                            } else {
                                acc_ret_origins = try self.cloneRetPtrOriginState();
                            }
                        }
                    }
                    const else_body = it.elseBody();
                    if (else_body.len > 0) {
                        self.ret_ptr_moved.shrinkRetainingCapacity(saved_ret_moved);
                        self.ret_ptr_err_restored.deinit(gpa);
                        self.ret_ptr_err_restored = try base_ret_err_restored.clone(gpa);
                        try self.restoreRetPtrOriginState(&base_ret_origins);
                        self.owners.deinit(gpa);
                        self.owners = try base.clone(gpa);
                        try self.restoreWriteState(&base_writes);
                        try self.restoreScopeBorrows(&base_scope_borrows);
                        try self.restoreSsaOwners(&base_ssa_owners);
                        self.err_uninit_owners.deinit(gpa);
                        self.err_uninit_owners = try base_err_uninit.clone(gpa);
                        self.err_restored_owners.deinit(gpa);
                        self.err_restored_owners = try base_err_restored.clone(gpa);
                        if (!try self.checkBranchBody(else_body, sw_end_opt)) {
                            if (acc) |*a| {
                                try self.joinOwnersInto(a, &self.owners);
                            } else {
                                acc = try self.cloneOwners();
                            }
                            if (acc_writes) |*aw| {
                                const cur_w = self.currentWriteStateView();
                                try joinWriteStateInto(gpa, aw, &cur_w);
                            } else {
                                acc_writes = try self.cloneWriteState();
                            }
                            if (acc_scope_borrows) |*asb| {
                                try joinScopeBorrowsInto(gpa, asb, &self.scope_borrows);
                            } else {
                                acc_scope_borrows = try self.cloneScopeBorrows();
                            }
                            if (acc_ssa_owners) |*aso| {
                                try self.joinSsaOwnersInto(aso, &.{ .live = self.ssa_owners, .consumed = self.consumed_ssa_owners });
                            } else {
                                acc_ssa_owners = try self.cloneSsaOwners();
                            }
                            if (acc_err_uninit) |*aeu| {
                                var euit = self.err_uninit_owners.iterator();
                                while (euit.next()) |kv| try aeu.put(gpa, kv.key_ptr.*, kv.value_ptr.*);
                            } else {
                                acc_err_uninit = try self.err_uninit_owners.clone(gpa);
                            }
                            if (acc_err_restored) |*aer| {
                                var erit = self.err_restored_owners.iterator();
                                while (erit.next()) |kv| try aer.put(gpa, kv.key_ptr.*, kv.value_ptr.*);
                            } else {
                                acc_err_restored = try self.err_restored_owners.clone(gpa);
                            }
                            if (acc_ret_err_restored) |*arer| {
                                for (self.ret_ptr_err_restored.items) |r| try arer.append(gpa, r);
                            } else {
                                acc_ret_err_restored = try self.ret_ptr_err_restored.clone(gpa);
                            }
                            if (acc_ret_origins) |*aro| {
                                const cur_r = self.currentRetPtrOriginStateView();
                                try joinRetPtrOriginStateInto(gpa, aro, &cur_r);
                            } else {
                                acc_ret_origins = try self.cloneRetPtrOriginState();
                            }
                        }
                    }
                    if (acc) |a| {
                        self.owners.deinit(gpa);
                        self.owners = a;
                        acc = null;
                        if (acc_writes) |aw| {
                            self.adoptWriteState(aw);
                            acc_writes = null;
                        }
                        if (acc_scope_borrows) |asb| {
                            self.scope_borrows.deinit(gpa);
                            self.scope_borrows = asb;
                            acc_scope_borrows = null;
                        }
                        if (acc_ssa_owners) |aso| {
                            self.ssa_owners.deinit(gpa);
                            self.ssa_owners = aso.live;
                            self.consumed_ssa_owners.deinit(gpa);
                            self.consumed_ssa_owners = aso.consumed;
                            acc_ssa_owners = null;
                        }
                        if (acc_err_uninit) |aeu| {
                            self.err_uninit_owners.deinit(gpa);
                            self.err_uninit_owners = aeu;
                            acc_err_uninit = null;
                        }
                        if (acc_err_restored) |aer| {
                            self.err_restored_owners.deinit(gpa);
                            self.err_restored_owners = aer;
                            acc_err_restored = null;
                        }
                        if (acc_ret_err_restored) |arer| {
                            self.ret_ptr_err_restored.deinit(gpa);
                            self.ret_ptr_err_restored = arer;
                            acc_ret_err_restored = null;
                        }
                        if (acc_ret_origins) |aro| {
                            self.adoptRetPtrOriginState(aro);
                            acc_ret_origins = null;
                        }
                        return false;
                    }
                    return true;
                },
                .unreach, .trap => return true,

                .aggregate_init => {
                    if (self.cur_is_core) {
                        const ty = self.air.typeOfIndex(inst, ip);
                        _ = try self.checkTypeAllowed(ty, "composite value");
                        if (ZestCommon.isStdZestUring(ty, self.zcu) or
                            ZestCommon.isStdZestProvidedPacket(ty, self.zcu) or
                            ZestCommon.isStdZestGpuGlobalSlice(ty, self.zcu) or
                            ZestCommon.isAnyFutureType(ty, self.zcu) or
                            ZestCommon.isStdZestRc(ty, self.zcu) or
                            ZestCommon.isStdZestWeak(ty, self.zcu) or
                            ZestCommon.isStdZestCell(ty, self.zcu) or
                            ZestCommon.isStdZestRefCell(ty, self.zcu) or
                            ZestCommon.isStdZestRefCellGuard(ty, self.zcu) or
                            self.zcu.isInterfaceType(ty) or
                            ((ZestCommon.isStdZestSlotMap(ty, self.zcu) or
                                ZestCommon.isStdZestSlotMapTwoMut(ty, self.zcu) or
                                ZestCommon.isStdZestArena(ty, self.zcu)) and
                                !ZestCommon.isStdModNav(self.zcu, self.owner_nav)))
                        {
                            return self.fail("zest.core.type_wall: direct struct-literal construction of '{f}' is forbidden in Core Zest", .{ty.fmt(self.zcu)});
                        }
                        const len: usize = @intCast(ty.arrayLen(self.zcu));
                        const elems: []const Air.Inst.Ref = @ptrCast(self.air.extra.items[data.ty_pl.payload..][0..len]);
                        var elem_places: [16]Place = undefined;
                        var n_elem_places: usize = 0;
                        var has_live_ssa_owner = false;
                        for (elems, 0..) |el, ei| {
                            try self.checkGlobalAccess(el);
                            try self.checkNoForgedHandleConstRef(el);
                            const el_was_ssa = if (el.toIndex()) |eli| self.ssa_owners.contains(eli) else false;
                            try self.consumeSsaOwner(el);
                            const el_ty = self.air.typeOf(el, ip);
                            if (isHeapOwnerType(el_ty, self.zcu)) {
                                try self.copyPendingFutureBorrows(el, inst);
                                if (el_was_ssa or !self.isNonOwningOwnerValue(el)) {
                                    has_live_ssa_owner = true;
                                }
                                if (self.unwrapOwnerLoadOperand(el)) |src_ptr| {
                                    if (self.resolvePlace(src_ptr)) |src_p| {
                                        try self.markOwnerMovedByPlace(src_p, el_ty, "zest.core.use_after_move: moving already moved owner '{f}' into aggregate");
                                    }
                                }
                            }
                            var el_ao: std.ArrayListUnmanaged(Place) = .empty;
                            defer el_ao.deinit(self.zcu.gpa);
                            try self.collectAllocatorOriginsRec(el, &el_ao, 0);
                            for (el_ao.items) |ao| {
                                try self.recordAllocatorOriginForInst(inst, inst, ao);
                            }
                            const el_u = classifyType(el_ty, self.zcu);
                            if (el_u == .ref or el_u == .view or typeContainsRefCellGuard(el_ty, self.zcu)) {
                                if (!self.isStaticRefValue(el, 0)) {
                                    const is_ptr_to_sync_channel = el_ty.zigTypeTag(self.zcu) == .pointer and
                                        ZestCommon.isStdZestChannel(el_ty.childType(self.zcu), self.zcu, .{ .unwrap_opt_err = false });
                                    if (!is_ptr_to_sync_channel) {
                                        if (el.toIndex()) |eli| {
                                            try self.copyAltPlacesToInst(eli, inst);
                                            try self.attachTransitiveRoCursorBackingsFromAltPlaces(eli, inst, true);
                                        }
                                    }
                                    if (self.resolvePlace(el)) |ep| {
                                        var vp = ep;
                                        if (ZestCommon.typeCanContainMutablePtrOrSlice(el_ty, self.zcu)) vp.is_mut = true;
                                        if (n_elem_places < elem_places.len) {
                                            for (elem_places[0..n_elem_places]) |prev| {
                                                if ((vp.is_mut or prev.is_mut) and Place.overlaps(vp, prev)) {
                                                    return self.fail("zest.core.alias_conflict: aggregate initializes overlapping mutable references", .{});
                                                }
                                            }
                                            elem_places[n_elem_places] = vp;
                                            n_elem_places += 1;
                                        }
                                        vp.holder = inst;
                                        try self.agg_elem_places.put(self.zcu.gpa, .{ .inst = inst, .idx = @intCast(ei) }, vp);
                                        if (self.ssa_places.get(inst) == null) {
                                            try self.ssa_places.put(self.zcu.gpa, inst, vp);
                                        } else {
                                            try self.addAltPlaceForInst(inst, vp);
                                        }
                                        try self.recordBorrow(inst, vp);
                                        if (ep.root == .alloc and !ep.transitive_ro_backing) {
                                            try self.attachTransitiveRoCursorBackings(ep.root.alloc, inst, true);
                                        }
                                    } else {
                                        try self.unknown_origin_insts.put(self.zcu.gpa, inst, {});
                                    }
                                }
                            }
                        }
                        if (has_live_ssa_owner and isHeapOwnerType(ty, self.zcu)) {
                            try self.addSsaOwner(inst);
                        }
                    }
                },
                .union_init => {
                    if (self.cur_is_core) {
                        const ty = self.air.typeOfIndex(inst, ip);
                        const u = try self.checkTypeAllowed(ty, "composite value");
                        const ui = self.air.extraData(Air.UnionInit, data.ty_pl.payload).data;
                        try self.checkGlobalAccess(ui.init);
                        try self.checkNoForgedHandleConstRef(ui.init);
                        const init_was_ssa = if (ui.init.toIndex()) |uii| self.ssa_owners.contains(uii) else false;
                        try self.consumeSsaOwner(ui.init);
                        const init_ty = self.air.typeOf(ui.init, ip);
                        if (isHeapOwnerType(init_ty, self.zcu)) {
                            try self.copyPendingFutureBorrows(ui.init, inst);
                            if (self.unwrapOwnerLoadOperand(ui.init)) |src_ptr| {
                                if (self.resolvePlace(src_ptr)) |src_p| {
                                    try self.markOwnerMovedByPlace(src_p, init_ty, "zest.core.use_after_move: moving already moved owner '{f}' into union");
                                }
                            }
                            if (isHeapOwnerType(ty, self.zcu) and (init_was_ssa or !self.isNonOwningOwnerValue(ui.init))) {
                                try self.addSsaOwner(inst);
                            }
                        }
                        var ui_ao: std.ArrayListUnmanaged(Place) = .empty;
                        defer ui_ao.deinit(self.zcu.gpa);
                        try self.collectAllocatorOriginsRec(ui.init, &ui_ao, 0);
                        for (ui_ao.items) |ao| {
                            try self.recordAllocatorOriginForInst(inst, inst, ao);
                        }
                        if (u == .ref or u == .view or typeContainsRefCellGuard(ty, self.zcu)) {
                            if (ui.init.toIndex()) |ui_inst| {
                                _ = self.transferBorrowsToSlot(ui_inst, inst);
                                try self.copyAltPlacesToInst(ui_inst, inst);
                                try self.attachTransitiveRoCursorBackingsFromAltPlaces(ui_inst, inst, true);
                            }
                            if (self.resolvePlace(ui.init)) |ep| {
                                var vp = ep;
                                vp.holder = inst;
                                try self.ssa_places.put(self.zcu.gpa, inst, vp);
                                try self.recordBorrow(inst, vp);
                                if (ep.root == .alloc and !ep.transitive_ro_backing) {
                                    try self.attachTransitiveRoCursorBackings(ep.root.alloc, inst, true);
                                }
                            } else if (!self.isStaticRefValue(ui.init, 0)) {
                                try self.unknown_origin_insts.put(self.zcu.gpa, inst, {});
                            }
                        }
                    }
                },
                .splat => {
                    if (self.cur_is_core) {
                        const ty = self.air.typeOfIndex(inst, ip);
                        const u = try self.checkTypeAllowed(ty, "composite value");
                        const op = data.ty_op.operand;
                        try self.checkGlobalAccess(op);
                        const op_ty = self.air.typeOf(op, ip);
                        if ((isHeapOwnerType(op_ty, self.zcu) or typeContainsMutex(op_ty, self.zcu) or typeContainsRefCell(op_ty, self.zcu)) and op.toInterned() == null) {
                            return self.fail("zest.core.use_after_move: cannot duplicate runtime affine heap owner/Mutex/RefCell '{f}' via @splat", .{op_ty.fmt(self.zcu)});
                        }
                        const op_was_ssa = if (op.toIndex()) |oi| self.ssa_owners.contains(oi) else false;
                        try self.consumeSsaOwner(op);
                        if (isHeapOwnerType(ty, self.zcu) and (op_was_ssa or !self.isNonOwningOwnerValue(op))) {
                            try self.addSsaOwner(inst);
                        }
                        var sp_ao: std.ArrayListUnmanaged(Place) = .empty;
                        defer sp_ao.deinit(self.zcu.gpa);
                        try self.collectAllocatorOriginsRec(op, &sp_ao, 0);
                        for (sp_ao.items) |ao| {
                            try self.recordAllocatorOriginForInst(inst, inst, ao);
                        }
                        if (u == .ref or u == .view or typeContainsRefCellGuard(ty, self.zcu)) {
                            if (ty.arrayLen(self.zcu) >= 2 and ZestCommon.typeCanContainMutablePtrOrSlice(op_ty, self.zcu)) {
                                return self.fail("zest.core.alias_conflict: @splat duplicates mutable reference/view of type '{f}'", .{op_ty.fmt(self.zcu)});
                            }
                            if (op.toIndex()) |oi| {
                                try self.copyAltPlacesToInst(oi, inst);
                                try self.attachTransitiveRoCursorBackingsFromAltPlaces(oi, inst, true);
                            }
                            if (self.resolvePlace(op)) |ep| {
                                var vp = ep;
                                vp.holder = inst;
                                try self.ssa_places.put(self.zcu.gpa, inst, vp);
                                try self.recordBorrow(inst, vp);
                                if (ep.root == .alloc and !ep.transitive_ro_backing) {
                                    try self.attachTransitiveRoCursorBackings(ep.root.alloc, inst, true);
                                }
                            }
                        }
                    }
                },
                .ptr_cast => {
                    if (self.cur_is_core and !self.iface_dispatch_insts.contains(inst)) {
                        const src_ty = self.air.typeOf(data.ty_op.operand, ip);
                        const dst_ty = self.air.typeOfIndex(inst, ip);
                        const src_is_opt = src_ty.zigTypeTag(self.zcu) == .optional;
                        const dst_is_opt = dst_ty.zigTypeTag(self.zcu) == .optional;
                        if (src_is_opt and !dst_is_opt) {
                            return self.fail("zest.core.unsafe_cast: invalid ptr_cast '{f}' -> '{f}'", .{ src_ty.fmt(self.zcu), dst_ty.fmt(self.zcu) });
                        }
                        const src_unwrapped = if (src_is_opt) src_ty.optionalChild(self.zcu) else src_ty;
                        const dst_unwrapped = if (dst_is_opt) dst_ty.optionalChild(self.zcu) else dst_ty;
                        if (src_unwrapped.zigTypeTag(self.zcu) != .pointer or dst_unwrapped.zigTypeTag(self.zcu) != .pointer) {
                            return self.fail("zest.core.unsafe_cast: invalid ptr_cast '{f}' -> '{f}'", .{ src_ty.fmt(self.zcu), dst_ty.fmt(self.zcu) });
                        }
                        const si = src_unwrapped.ptrInfo(self.zcu);
                        const di = dst_unwrapped.ptrInfo(self.zcu);
                        if (si.flags.is_const and !di.flags.is_const) {
                            return self.fail("zest.core.unsafe_cast: ptr_cast discards const qualifier '{f}' -> '{f}'", .{ src_ty.fmt(self.zcu), dst_ty.fmt(self.zcu) });
                        }
                        if (si.flags.is_allowzero or di.flags.is_allowzero or si.flags.size == .c or di.flags.size == .c) {
                            return self.fail("zest.core.unsafe_cast: unsafe pointer cast '{f}' -> '{f}'", .{ src_ty.fmt(self.zcu), dst_ty.fmt(self.zcu) });
                        }
                        const sc = Type.fromInterned(si.child);
                        const dc = Type.fromInterned(di.child);
                        const sc_elem = if (sc.zigTypeTag(self.zcu) == .array) sc.childType(self.zcu) else sc;
                        const dc_elem = if (dc.zigTypeTag(self.zcu) == .array) dc.childType(self.zcu) else dc;
                        if (sc_elem.toIntern() != dc_elem.toIntern() or classifyType(dc_elem, self.zcu) == .forbidden) {
                            return self.fail("zest.core.unsafe_cast: ptr_cast changes pointee type '{f}' -> '{f}'", .{ src_ty.fmt(self.zcu), dst_ty.fmt(self.zcu) });
                        }
                        if (data.ty_op.operand.toIndex()) |oi| {
                            if (self.const_owner_spills.get(oi)) |src_ssa| {
                                if (self.consumed_ssa_owners.get(src_ssa)) |prev_loc| {
                                    return self.failWithNote(
                                        prev_loc,
                                        "owner previously moved/consumed here",
                                        "zest.core.use_after_move: affine owner '{f}' was already moved/consumed",
                                        .{sc.fmt(self.zcu)},
                                    );
                                }
                            }
                            if (self.alt_places.contains(oi) and oi != inst and !self.borrow_parent.contains(inst)) {
                                try self.borrow_parent.put(self.zcu.gpa, inst, oi);
                            }
                            try self.copyAltPlacesToInst(oi, inst);
                        }
                    }
                },
                .field_parent_ptr => {
                    if (self.cur_is_core) {
                        return self.fail("zest.core.unsupported_op: @fieldParentPtr is forbidden in Core Zest", .{});
                    }
                },
                .optional_payload, .unwrap_errunion_payload => {
                    if (self.cur_is_core) {
                        const op = data.ty_op.operand;
                        const was_ssa_owner = if (op.toIndex()) |oi| self.ssa_owners.contains(oi) else false;
                        try self.consumeSsaOwner(op);
                        const res_ty = self.air.typeOfIndex(inst, ip);
                        if (was_ssa_owner and isHeapOwnerType(res_ty, self.zcu)) {
                            try self.addSsaOwner(inst);
                        }
                        if (op.toIndex()) |oi| {
                            if (self.alt_places.contains(oi) and oi != inst and !self.borrow_parent.contains(inst)) {
                                try self.borrow_parent.put(self.zcu.gpa, inst, oi);
                            }
                            try self.copyAltPlacesToInst(oi, inst);
                            if (typeContainsRefCellGuard(res_ty, self.zcu)) {
                                if (self.ssa_places.get(oi)) |sp| {
                                    var gp = sp;
                                    gp.holder = inst;
                                    try self.ssa_places.put(self.zcu.gpa, inst, gp);
                                    try self.recordBorrow(inst, gp);
                                }
                            }
                            try self.ensureActiveBorrowsForAltPlaces(inst);
                        }
                        try self.copyPendingFutureBorrows(op, inst);
                        var op_ao: std.ArrayListUnmanaged(Place) = .empty;
                        defer op_ao.deinit(self.zcu.gpa);
                        try self.collectAllocatorOriginsRec(op, &op_ao, 0);
                        for (op_ao.items) |ao| {
                            try self.recordAllocatorOriginForInst(inst, inst, ao);
                        }
                    }
                },
                .wrap_optional, .wrap_errunion_payload => {
                    if (self.cur_is_core) {
                        const op = data.ty_op.operand;
                        try self.checkNoForgedHandleConstRef(op);
                        const was_ssa_owner = if (op.toIndex()) |oi| self.ssa_owners.contains(oi) else false;
                        try self.consumeSsaOwner(op);
                        const res_ty = self.air.typeOfIndex(inst, ip);
                        if (isHeapOwnerType(res_ty, self.zcu) and
                            (was_ssa_owner or !self.isNonOwningOwnerValue(op)))
                        {
                            try self.addSsaOwner(inst);
                        }
                        if (op.toIndex()) |oi| {
                            if (self.alt_places.contains(oi) and oi != inst and !self.borrow_parent.contains(inst)) {
                                try self.borrow_parent.put(self.zcu.gpa, inst, oi);
                            }
                            try self.copyAltPlacesToInst(oi, inst);
                            if (typeContainsRefCellGuard(res_ty, self.zcu)) {
                                if (self.ssa_places.get(oi)) |sp| {
                                    var gp = sp;
                                    gp.holder = inst;
                                    try self.ssa_places.put(self.zcu.gpa, inst, gp);
                                    try self.recordBorrow(inst, gp);
                                }
                            }
                            try self.ensureActiveBorrowsForAltPlaces(inst);
                        }
                        try self.copyPendingFutureBorrows(op, inst);
                        var op_ao: std.ArrayListUnmanaged(Place) = .empty;
                        defer op_ao.deinit(self.zcu.gpa);
                        try self.collectAllocatorOriginsRec(op, &op_ao, 0);
                        for (op_ao.items) |ao| {
                            try self.recordAllocatorOriginForInst(inst, inst, ao);
                        }
                    }
                },
                .slice => {
                    if (self.cur_is_core) {
                        const b = self.air.extraData(Air.Bin, data.ty_pl.payload).data;
                        if (b.lhs.toIndex()) |li| {
                            if (self.alt_places.contains(li) and li != inst and !self.borrow_parent.contains(inst)) {
                                try self.borrow_parent.put(self.zcu.gpa, inst, li);
                            }
                            try self.copyAltPlacesToInst(li, inst);
                        }
                        var sl_ao: std.ArrayListUnmanaged(Place) = .empty;
                        defer sl_ao.deinit(self.zcu.gpa);
                        try self.collectAllocatorOriginsRec(b.lhs, &sl_ao, 0);
                        if (self.resolveAllocRoot(b.lhs)) |lslot| {
                            if (self.allocator_origins.get(lslot)) |ao| try self.appendUniquePlace(&sl_ao, ao);
                            if (self.allocator_alt_origins.get(lslot)) |list| {
                                for (list.items) |ao| try self.appendUniquePlace(&sl_ao, ao);
                            }
                        }
                        for (sl_ao.items) |ao| {
                            try self.recordAllocatorOriginForInst(inst, inst, ao);
                        }
                    }
                },
                .slice_ptr, .array_to_slice => {
                    if (self.cur_is_core) {
                        if (data.ty_op.operand.toIndex()) |oi| {
                            if (self.alt_places.contains(oi) and oi != inst and !self.borrow_parent.contains(inst)) {
                                try self.borrow_parent.put(self.zcu.gpa, inst, oi);
                            }
                            try self.copyAltPlacesToInst(oi, inst);
                        }
                        var sp_ao: std.ArrayListUnmanaged(Place) = .empty;
                        defer sp_ao.deinit(self.zcu.gpa);
                        try self.collectAllocatorOriginsRec(data.ty_op.operand, &sp_ao, 0);
                        if (self.resolveAllocRoot(data.ty_op.operand)) |oslot| {
                            if (self.allocator_origins.get(oslot)) |ao| try self.appendUniquePlace(&sp_ao, ao);
                            if (self.allocator_alt_origins.get(oslot)) |list| {
                                for (list.items) |ao| try self.appendUniquePlace(&sp_ao, ao);
                            }
                        }
                        for (sp_ao.items) |ao| {
                            try self.recordAllocatorOriginForInst(inst, inst, ao);
                        }
                    }
                },
                .struct_field_ptr, .struct_field_ptr_index_0, .struct_field_ptr_index_1, .struct_field_ptr_index_2, .struct_field_ptr_index_3 => {
                    if (self.cur_is_core and !self.iface_dispatch_insts.contains(inst)) {
                        const struct_ptr: Air.Inst.Ref = if (tag == .struct_field_ptr)
                            self.air.extraData(Air.StructField, data.ty_pl.payload).data.struct_operand
                        else
                            data.ty_op.operand;
                        const field_idx: u32 = switch (tag) {
                            .struct_field_ptr => self.air.extraData(Air.StructField, data.ty_pl.payload).data.field_index,
                            .struct_field_ptr_index_0 => 0,
                            .struct_field_ptr_index_1 => 1,
                            .struct_field_ptr_index_2 => 2,
                            .struct_field_ptr_index_3 => 3,
                            else => unreachable,
                        };
                        const ptr_ty = self.air.typeOf(struct_ptr, ip);
                        if (ptr_ty.zigTypeTag(self.zcu) == .pointer) {
                            const struct_ty = ptr_ty.childType(self.zcu);
                            if (ZestCommon.isStdZestStructType(struct_ty, self.zcu, "zest.Mutex(", .{}) or
                                ZestCommon.isStdZestAsyncMutex(struct_ty, self.zcu, .{}))
                            {
                                return self.fail("zest.core.mutex_bypass: direct field access on '{f}' is forbidden; use 'withLock'", .{struct_ty.fmt(self.zcu)});
                            }
                            if (ZestCommon.isAnyFutureType(struct_ty, self.zcu)) {
                                return self.fail("zest.core.type_wall: direct field access on '{f}' is forbidden in Core Zest (use await/cancel)", .{struct_ty.fmt(self.zcu)});
                            }
                            if (ZestCommon.isAnyTaskGroupType(struct_ty, self.zcu)) {
                                return self.fail("zest.core.type_wall: direct field access on '{f}' is forbidden in Core Zest", .{struct_ty.fmt(self.zcu)});
                            }
                            if (ZestCommon.isStdZestChannel(struct_ty, self.zcu, .{})) {
                                return self.fail("zest.core.type_wall: direct field access on '{f}' is forbidden in Core Zest", .{struct_ty.fmt(self.zcu)});
                            }
                            if (ZestCommon.isMemAllocatorType(struct_ty, self.zcu)) {
                                return self.fail("zest.core.type_wall: direct field access on std.mem.Allocator is forbidden in Core Zest", .{});
                            }
                            if (ZestCommon.isIoType(struct_ty, self.zcu)) {
                                return self.fail("zest.core.type_wall: direct field access on std.Io is forbidden in Core Zest", .{});
                            }
                            if (ZestCommon.isStdZestBox(struct_ty, self.zcu)) {
                                return self.fail("zest.core.type_wall: direct field access on '{f}' is forbidden in Core Zest (use get/getMut/intoInner/replace)", .{struct_ty.fmt(self.zcu)});
                            }
                            if (ZestCommon.isStdZestRc(struct_ty, self.zcu)) {
                                return self.fail("zest.core.type_wall: direct field access on '{f}' is forbidden in Core Zest (use clone/downgrade/get/getMut/view/viewConst/viewMut/as/asMut/strongCount/weakCount/deinit)", .{struct_ty.fmt(self.zcu)});
                            }
                            if (ZestCommon.isStdZestWeak(struct_ty, self.zcu)) {
                                return self.fail("zest.core.type_wall: direct field access on '{f}' is forbidden in Core Zest (use clone/upgrade/isAlive/strongCount/weakCount/identity/deinit)", .{struct_ty.fmt(self.zcu)});
                            }
                            if (ZestCommon.isStdZestCell(struct_ty, self.zcu)) {
                                return self.fail("zest.core.type_wall: direct field access on '{f}' is forbidden in Core Zest (use get/set/replace)", .{struct_ty.fmt(self.zcu)});
                            }
                            if (ZestCommon.isStdZestRefCell(struct_ty, self.zcu)) {
                                return self.fail("zest.core.type_wall: direct field access on '{f}' is forbidden in Core Zest (use borrow/tryBorrow/borrowMut/tryBorrowMut/deinit)", .{struct_ty.fmt(self.zcu)});
                            }
                            if (ZestCommon.isStdZestRefCellGuard(struct_ty, self.zcu)) {
                                return self.fail("zest.core.type_wall: direct field access on '{f}' is forbidden in Core Zest (use get/getConst/deinit)", .{struct_ty.fmt(self.zcu)});
                            }
                            if (self.zcu.isInterfaceType(struct_ty) and !self.iface_dispatch_insts.contains(inst)) {
                                return self.fail("zest.core.type_wall: direct field access on interface '{f}' is forbidden in Core Zest", .{struct_ty.fmt(self.zcu)});
                            }
                            if (ZestCommon.isStdZestSlotMap(struct_ty, self.zcu) and !ZestCommon.isStdModNav(self.zcu, self.owner_nav)) {
                                return self.fail("zest.core.type_wall: direct field access on '{f}' is forbidden in Core Zest (use insert/remove/get/getMut/getTwoMut/contains/count/nextHandle)", .{struct_ty.fmt(self.zcu)});
                            }
                            if (ZestCommon.isStdZestArena(struct_ty, self.zcu) and !ZestCommon.isStdModNav(self.zcu, self.owner_nav)) {
                                return self.fail("zest.core.type_wall: direct field access on std.zest.Arena is forbidden in Core Zest (use create/alloc/dupe/dupeZ/allocBytes/reset/deinit)", .{});
                            }
                            if (ZestCommon.isStdZestSlotMapTwoMut(struct_ty, self.zcu) and
                                !ZestCommon.isStdModNav(self.zcu, self.owner_nav) and
                                self.ptr_non_read_use.contains(inst))
                            {
                                return self.fail("zest.core.type_wall: direct field mutation or struct-literal construction of '{f}' is forbidden in Core Zest (use SlotMap.getTwoMut)", .{struct_ty.fmt(self.zcu)});
                            }
                            if (ZestCommon.isStdZestSimIo(struct_ty, self.zcu)) {
                                return self.fail("zest.core.type_wall: direct field access on std.zest.SimIo is forbidden in Core Zest", .{});
                            }
                            if (ZestCommon.isStdZestUring(struct_ty, self.zcu)) {
                                return self.fail("zest.core.type_wall: direct field access on std.zest.Uring is forbidden in Core Zest", .{});
                            }
                            if (ZestCommon.isStdZestProvidedPacket(struct_ty, self.zcu)) {
                                return self.fail("zest.core.type_wall: direct field access on std.zest.Uring.ProvidedPacket is forbidden in Core Zest (use bytes/len/isEmpty/release)", .{});
                            }
                            if (ZestCommon.isStdZestGpuGlobalSlice(struct_ty, self.zcu)) {
                                return self.fail("zest.core.type_wall: direct field access on '{f}' is forbidden in Core Zest (use load/store/length/asConst)", .{struct_ty.fmt(self.zcu)});
                            }
                            if (ZestCommon.isHashMapStruct(struct_ty, self.zcu)) {
                                return self.fail("zest.core.type_wall: direct field access on '{f}' is forbidden in Core Zest (use container methods like count/getPtr/iterator)", .{struct_ty.fmt(self.zcu)});
                            }
                            if (ZestCommon.isArrayListStruct(struct_ty, self.zcu) or
                                ZestCommon.isStdZestOwnedSlice(struct_ty, self.zcu) or
                                ZestCommon.isMultiArrayListStruct(struct_ty, self.zcu))
                            {
                                try self.container_header_ptrs.put(self.zcu.gpa, inst, struct_ty);
                                if (self.ptr_non_read_use.contains(inst)) {
                                    return self.fail("zest.core.const_interior_mut: cannot mutate or take mutable pointer to internal header field of '{f}'", .{struct_ty.fmt(self.zcu)});
                                }
                            }
                            if (ZestCommon.isIoWriterAllocatingType(struct_ty, self.zcu) and
                                field_idx < struct_ty.structFieldCount(self.zcu))
                            {
                                const fname = if (struct_ty.structFieldName(field_idx, self.zcu).unwrap()) |nts| nts.toSlice(ip) else "";
                                if (!std.mem.eql(u8, fname, "writer")) {
                                    return self.fail("zest.core.type_wall: direct access to internal field '{s}' on std.Io.Writer.Allocating is forbidden in Core Zest", .{fname});
                                }
                            }
                            if (ZestCommon.isIoReaderType(struct_ty, self.zcu) and
                                field_idx < struct_ty.structFieldCount(self.zcu))
                            {
                                const fname = if (struct_ty.structFieldName(field_idx, self.zcu).unwrap()) |nts| nts.toSlice(ip) else "";
                                if (std.mem.eql(u8, fname, "buffer")) {
                                    return self.fail("zest.core.type_wall: direct access to internal field 'buffer' on std.Io.Reader is forbidden in Core Zest (use buffered())", .{});
                                }
                            }
                        }
                        const res_ty = self.air.typeOfIndex(inst, ip);
                        if (res_ty.zigTypeTag(self.zcu) == .pointer) {
                            _ = try self.checkTypeAllowed(res_ty.childType(self.zcu), "field pointer");
                        }
                        if (self.store_lhs_insts.contains(inst)) {
                            try self.reserveStoreLhsPlace(inst, pos);
                        }
                    }
                },
                .ptr_elem_ptr, .slice_elem_ptr, .optional_payload_ptr, .optional_payload_ptr_set, .unwrap_errunion_payload_ptr, .errunion_payload_ptr_set => {
                    if (self.cur_is_core and self.store_lhs_insts.contains(inst)) {
                        try self.reserveStoreLhsPlace(inst, pos);
                    }
                },
                .array_elem_val => {
                    if (self.cur_is_core) {
                        try self.checkGlobalAccess(data.bin_op.lhs);
                        const res_ty = self.air.typeOfIndex(inst, ip);
                        _ = try self.checkTypeAllowed(res_ty, "array element");
                        if (typeContainsMutex(res_ty, self.zcu)) {
                            return self.fail("zest.core.mutex_bypass: cannot copy std.zest.Mutex value '{f}'", .{res_ty.fmt(self.zcu)});
                        }
                        if (typeContainsRefCell(res_ty, self.zcu) or
                            (isHeapOwnerType(res_ty, self.zcu) and !self.isNonOwningOwnerValue(data.bin_op.lhs)))
                        {
                            return self.fail("zest.core.use_after_move: cannot copy affine owner or RefCell '{f}' out of SSA array value (store the array in a 'var' so elements are tracked per slot)", .{res_ty.fmt(self.zcu)});
                        }
                        const ru = classifyType(res_ty, self.zcu);
                        if (ru == .owner or ru == .ref or ru == .view) {
                            var elem_ao: std.ArrayListUnmanaged(Place) = .empty;
                            defer elem_ao.deinit(self.zcu.gpa);
                            try self.collectAllocatorOriginsRec(data.bin_op.lhs, &elem_ao, 0);
                            if (elem_ao.items.len > 0) {
                                const elem_can_hold_io = typeCanContainIoOrTask(res_ty, self.zcu);
                                for (elem_ao.items) |ao| {
                                    if (self.isSimIoOriginPlace(ao) and !elem_can_hold_io) continue;
                                    try self.recordAllocatorOriginForInst(inst, inst, ao);
                                }
                            }
                        }
                        if (ru == .ref or ru == .view) {
                            const elem_is_ro_const_owner = self.isConstPtrToViewOrOwner(res_ty) or
                                self.isReadOnlyConstOwnerContainerType(res_ty);
                            if (data.bin_op.lhs.toIndex()) |lhs_inst| {
                                if (constU64(data.bin_op.rhs, ip)) |ci| {
                                    if (ci <= std.math.maxInt(u32)) {
                                        if (self.agg_elem_places.get(.{ .inst = lhs_inst, .idx = @intCast(ci) })) |ep| {
                                            var ep_copy = ep;
                                            ep_copy.holder = inst;
                                            if (elem_is_ro_const_owner) {
                                                ep_copy.readonly_view = true;
                                                ep_copy.is_mut = false;
                                            }
                                            try self.ssa_places.put(self.zcu.gpa, inst, ep_copy);
                                            try self.recordBorrow(inst, ep_copy);
                                        } else {
                                            if (elem_is_ro_const_owner) {
                                                if (self.resolvePlace(inst.toRef())) |ep| {
                                                    var ep_copy = ep;
                                                    ep_copy.holder = inst;
                                                    ep_copy.readonly_view = true;
                                                    ep_copy.is_mut = false;
                                                    try self.ssa_places.put(self.zcu.gpa, inst, ep_copy);
                                                }
                                            }
                                            try self.copyBorrowsToHolder(lhs_inst, inst);
                                            try self.copyAltPlacesToInst(lhs_inst, inst);
                                        }
                                    }
                                } else {
                                    if (elem_is_ro_const_owner) {
                                        if (self.resolvePlace(inst.toRef())) |ep| {
                                            var ep_copy = ep;
                                            ep_copy.holder = inst;
                                            ep_copy.readonly_view = true;
                                            ep_copy.is_mut = false;
                                            try self.ssa_places.put(self.zcu.gpa, inst, ep_copy);
                                        }
                                    }
                                    try self.copyBorrowsToHolder(lhs_inst, inst);
                                    try self.copyAltPlacesToInst(lhs_inst, inst);
                                }
                            }
                        }
                    }
                },
                .slice_elem_val, .ptr_elem_val => {
                    if (self.cur_is_core) {
                        try self.checkGlobalAccess(data.bin_op.lhs);
                        const res_ty = self.air.typeOfIndex(inst, ip);
                        _ = try self.checkTypeAllowed(res_ty, "element access");
                        if (typeContainsMutex(res_ty, self.zcu)) {
                            return self.fail("zest.core.mutex_bypass: cannot copy std.zest.Mutex value '{f}'", .{res_ty.fmt(self.zcu)});
                        }
                        if (isHeapOwnerType(res_ty, self.zcu) or typeContainsRefCell(res_ty, self.zcu)) {
                            return self.fail("zest.core.use_after_move: cannot copy affine owner or RefCell '{f}' out of slice or container (borrow via '&items[i]'/'for (items) |*item|' or move out via 'pop'/'swapRemove'/'orderedRemove'/'swap')", .{res_ty.fmt(self.zcu)});
                        }
                        const ru = classifyType(res_ty, self.zcu);
                        if (ru == .owner or ru == .ref or ru == .view) {
                            var elem_ao: std.ArrayListUnmanaged(Place) = .empty;
                            defer elem_ao.deinit(self.zcu.gpa);
                            try self.collectAllocatorOriginsRec(data.bin_op.lhs, &elem_ao, 0);
                            if (elem_ao.items.len > 0) {
                                const elem_can_hold_io = typeCanContainIoOrTask(res_ty, self.zcu);
                                for (elem_ao.items) |ao| {
                                    if (self.isSimIoOriginPlace(ao) and !elem_can_hold_io) continue;
                                    try self.recordAllocatorOriginForInst(inst, inst, ao);
                                }
                            }
                        }
                    }
                },
                .set_union_tag => {
                    if (self.cur_is_core) {
                        if (self.resolveGlobalNav(data.bin_op.lhs)) |gnav| {
                            const nav_obj = ip.getNav(gnav);
                            if (nav_obj.resolved) |r| {
                                if (!r.@"const") {
                                    return self.fail("zest.core.global_mut: cannot mutate union tag of mutable global '{s}'", .{nav_obj.name.toSlice(ip)});
                                }
                            }
                        }
                        if (self.resolvePlace(data.bin_op.lhs)) |dp| {
                            if (dp.readonly_view) {
                                return self.fail("zest.core.const_interior_mut: cannot mutate through *const view/owner pointer", .{});
                            }
                            var wp = dp;
                            wp.is_mut = true;
                            try self.checkAccessAgainstScopeBorrows(wp, false);
                            for (self.active_borrows.items) |b| {
                                if (pos > b.expires_at) continue;
                                if (b.is_reservation and PlaceRoot.eql(wp.root, b.place.root) and wp.len <= b.place.len and Place.overlaps(wp, b.place)) {
                                    continue;
                                }
                                if (b.named_borrow) |bname| {
                                    if (wp.root.eql(b.place.root) and wp.len == 0 and b.place.len == 0 and
                                        self.locStartsWithIdent(bname))
                                    {
                                        const mentions_orig = if (b.place.root == .alloc and self.cur_dbg != null) blk_m: {
                                            const vname = self.alloc_names.get(b.place.root.alloc) orelse break :blk_m false;
                                            break :blk_m self.locExprMentionsIdent(self.cur_nav, self.cur_dbg.?, vname);
                                        } else false;
                                        if (!mentions_orig) continue;
                                    }
                                } else {
                                    if (wp.holder) |ah| {
                                        if (ah == b.holder or self.isBorrowDescendant(ah, b.holder)) continue;
                                    }
                                }
                                if (Place.overlaps(wp, b.place)) {
                                    return self.reportAliasConflict(b, true);
                                }
                            }
                        }
                    }
                },
                .agg_field_val => {
                    if (self.cur_is_core) {
                        const sf = self.air.extraData(Air.StructField, data.ty_pl.payload).data;
                        try self.checkGlobalAccess(sf.struct_operand);
                        const struct_ty = self.air.typeOf(sf.struct_operand, ip);
                        if (ZestCommon.isStdZestStructType(struct_ty, self.zcu, "zest.Mutex(", .{}) or
                            ZestCommon.isStdZestAsyncMutex(struct_ty, self.zcu, .{}))
                        {
                            return self.fail("zest.core.mutex_bypass: direct field access on '{f}' is forbidden; use 'withLock'", .{struct_ty.fmt(self.zcu)});
                        }
                        if (ZestCommon.isAnyFutureType(struct_ty, self.zcu)) {
                            return self.fail("zest.core.type_wall: direct field access on '{f}' is forbidden in Core Zest (use await/cancel)", .{struct_ty.fmt(self.zcu)});
                        }
                        if (ZestCommon.isAnyTaskGroupType(struct_ty, self.zcu)) {
                            return self.fail("zest.core.type_wall: direct field access on '{f}' is forbidden in Core Zest", .{struct_ty.fmt(self.zcu)});
                        }
                        if (ZestCommon.isStdZestChannel(struct_ty, self.zcu, .{})) {
                            return self.fail("zest.core.type_wall: direct field access on '{f}' is forbidden in Core Zest", .{struct_ty.fmt(self.zcu)});
                        }
                        if (ZestCommon.isMemAllocatorType(struct_ty, self.zcu)) {
                            return self.fail("zest.core.type_wall: direct field access on std.mem.Allocator is forbidden in Core Zest", .{});
                        }
                        if (ZestCommon.isIoType(struct_ty, self.zcu)) {
                            return self.fail("zest.core.type_wall: direct field access on std.Io is forbidden in Core Zest", .{});
                        }
                        if (ZestCommon.isStdZestBox(struct_ty, self.zcu)) {
                            return self.fail("zest.core.type_wall: direct field access on '{f}' is forbidden in Core Zest (use get/getMut/intoInner/replace)", .{struct_ty.fmt(self.zcu)});
                        }
                        if (ZestCommon.isStdZestRc(struct_ty, self.zcu)) {
                            return self.fail("zest.core.type_wall: direct field access on '{f}' is forbidden in Core Zest (use clone/downgrade/get/getMut/view/viewConst/viewMut/as/asMut/strongCount/weakCount/deinit)", .{struct_ty.fmt(self.zcu)});
                        }
                        if (ZestCommon.isStdZestWeak(struct_ty, self.zcu)) {
                            return self.fail("zest.core.type_wall: direct field access on '{f}' is forbidden in Core Zest (use clone/upgrade/isAlive/strongCount/weakCount/identity/deinit)", .{struct_ty.fmt(self.zcu)});
                        }
                        if (ZestCommon.isStdZestCell(struct_ty, self.zcu)) {
                            return self.fail("zest.core.type_wall: direct field access on '{f}' is forbidden in Core Zest (use get/set/replace)", .{struct_ty.fmt(self.zcu)});
                        }
                        if (ZestCommon.isStdZestRefCell(struct_ty, self.zcu)) {
                            return self.fail("zest.core.type_wall: direct field access on '{f}' is forbidden in Core Zest (use borrow/tryBorrow/borrowMut/tryBorrowMut/deinit)", .{struct_ty.fmt(self.zcu)});
                        }
                        if (ZestCommon.isStdZestRefCellGuard(struct_ty, self.zcu)) {
                            return self.fail("zest.core.type_wall: direct field access on '{f}' is forbidden in Core Zest (use get/getConst/deinit)", .{struct_ty.fmt(self.zcu)});
                        }
                        if (self.zcu.isInterfaceType(struct_ty)) {
                            return self.fail("zest.core.type_wall: direct field access on interface '{f}' is forbidden in Core Zest", .{struct_ty.fmt(self.zcu)});
                        }
                        if (ZestCommon.isStdZestSlotMap(struct_ty, self.zcu) and !ZestCommon.isStdModNav(self.zcu, self.owner_nav)) {
                            return self.fail("zest.core.type_wall: direct field access on '{f}' is forbidden in Core Zest (use insert/remove/get/getMut/getTwoMut/contains/count/nextHandle)", .{struct_ty.fmt(self.zcu)});
                        }
                        if (ZestCommon.isStdZestArena(struct_ty, self.zcu) and !ZestCommon.isStdModNav(self.zcu, self.owner_nav)) {
                            return self.fail("zest.core.type_wall: direct field access on std.zest.Arena is forbidden in Core Zest (use create/alloc/dupe/dupeZ/allocBytes/reset/deinit)", .{});
                        }
                        if (ZestCommon.isStdZestSimIo(struct_ty, self.zcu)) {
                            return self.fail("zest.core.type_wall: direct field access on std.zest.SimIo is forbidden in Core Zest", .{});
                        }
                        if (ZestCommon.isStdZestUring(struct_ty, self.zcu)) {
                            return self.fail("zest.core.type_wall: direct field access on std.zest.Uring is forbidden in Core Zest", .{});
                        }
                        if (ZestCommon.isStdZestProvidedPacket(struct_ty, self.zcu)) {
                            return self.fail("zest.core.type_wall: direct field access on std.zest.Uring.ProvidedPacket is forbidden in Core Zest (use bytes/len/isEmpty/release)", .{});
                        }
                        if (ZestCommon.isStdZestGpuGlobalSlice(struct_ty, self.zcu)) {
                            return self.fail("zest.core.type_wall: direct field access on '{f}' is forbidden in Core Zest (use load/store/length/asConst)", .{struct_ty.fmt(self.zcu)});
                        }
                        if (ZestCommon.isHashMapStruct(struct_ty, self.zcu)) {
                            return self.fail("zest.core.type_wall: direct field access on '{f}' is forbidden in Core Zest (use container methods like count/getPtr/iterator)", .{struct_ty.fmt(self.zcu)});
                        }
                        if (ZestCommon.isIoWriterAllocatingType(struct_ty, self.zcu) and
                            sf.field_index < struct_ty.structFieldCount(self.zcu))
                        {
                            const fname = if (struct_ty.structFieldName(sf.field_index, self.zcu).unwrap()) |nts| nts.toSlice(ip) else "";
                            if (!std.mem.eql(u8, fname, "writer")) {
                                return self.fail("zest.core.type_wall: direct access to internal field '{s}' on std.Io.Writer.Allocating is forbidden in Core Zest", .{fname});
                            }
                        }
                        if (ZestCommon.isIoReaderType(struct_ty, self.zcu) and
                            sf.field_index < struct_ty.structFieldCount(self.zcu))
                        {
                            const fname = if (struct_ty.structFieldName(sf.field_index, self.zcu).unwrap()) |nts| nts.toSlice(ip) else "";
                            if (std.mem.eql(u8, fname, "buffer")) {
                                return self.fail("zest.core.type_wall: direct access to internal field 'buffer' on std.Io.Reader is forbidden in Core Zest (use buffered())", .{});
                            }
                        }
                        const res_ty = self.air.typeOfIndex(inst, ip);
                        _ = try self.checkTypeAllowed(res_ty, "field access");
                        if (typeContainsMutex(res_ty, self.zcu)) {
                            return self.fail("zest.core.mutex_bypass: cannot copy std.zest.Mutex value '{f}'", .{res_ty.fmt(self.zcu)});
                        }
                        if (typeContainsRefCell(res_ty, self.zcu) or
                            (isHeapOwnerType(res_ty, self.zcu) and !self.isNonOwningOwnerValue(sf.struct_operand)))
                        {
                            return self.fail("zest.core.use_after_move: cannot copy affine owner or RefCell '{f}' out of SSA struct/tuple value (store in a 'var' so fields are tracked individually)", .{res_ty.fmt(self.zcu)});
                        }
                        const ru = classifyType(res_ty, self.zcu);
                        if (ru == .owner or ru == .ref or ru == .view) {
                            var field_ao: std.ArrayListUnmanaged(Place) = .empty;
                            defer field_ao.deinit(self.zcu.gpa);
                            try self.collectAllocatorOriginsRec(sf.struct_operand, &field_ao, 0);
                            if (field_ao.items.len > 0) {
                                const field_can_hold_io = typeCanContainIoOrTask(res_ty, self.zcu);
                                for (field_ao.items) |ao| {
                                    if (self.isSimIoOriginPlace(ao) and !field_can_hold_io) continue;
                                    try self.recordAllocatorOriginForInst(inst, inst, ao);
                                }
                            }
                        }
                        if (ru == .ref or ru == .view) {
                            const field_is_ro_const_owner = self.isConstPtrToViewOrOwner(res_ty) or
                                self.isReadOnlyConstOwnerContainerType(res_ty);
                            if (sf.struct_operand.toIndex()) |src_inst| {
                                if (self.agg_elem_places.get(.{ .inst = src_inst, .idx = sf.field_index })) |fp| {
                                    var fp_copy = fp;
                                    fp_copy.holder = inst;
                                    if (field_is_ro_const_owner) {
                                        fp_copy.readonly_view = true;
                                        fp_copy.is_mut = false;
                                    }
                                    try self.ssa_places.put(self.zcu.gpa, inst, fp_copy);
                                    try self.recordBorrow(inst, fp_copy);
                                } else {
                                    // Resolve through unwrap ops (`optional_payload`, `unwrap_errunion_payload`)
                                    // to the effective borrow holder (`src_holder`). When the source is a
                                    // derived view borrow (e.g. `Entry` from `getEntry`, `Record` from
                                    // `nextRecord`), keep its borrowed origin place intact rather than
                                    // pushing `sf.field_index` onto an unrelated owner struct layout.
                                    const resolved_src = self.resolvePlace(sf.struct_operand);
                                    const src_holder = if (resolved_src) |sp| (sp.holder orelse src_inst) else src_inst;
                                    const is_derived_view = resolved_src != null and resolved_src.?.holder != null;
                                    // `SlotMap(T).TwoMut` holds two runtime-proven disjoint mutable pointers
                                    // (`first`, `second`), so projecting each field appends its field index
                                    // to make `first` and `second` disjoint while both still conflict with
                                    // the owning `SlotMap`.
                                    const is_disjoint_view = ZestCommon.isStdZestSlotMapTwoMut(struct_ty, self.zcu);
                                    const field_is_mut_capable = ZestCommon.typeCanContainMutablePtrOrSlice(res_ty, self.zcu) and !field_is_ro_const_owner;
                                    var resolved_fp: ?Place = null;
                                    const fp_opt: ?Place = if (is_derived_view) resolved_src else self.resolvePlace(inst.toRef());
                                    if (fp_opt) |fp| {
                                        var fp_copy = fp;
                                        fp_copy.holder = inst;
                                        if (field_is_ro_const_owner) {
                                            fp_copy.readonly_view = true;
                                        }
                                        fp_copy.is_mut = field_is_mut_capable and !fp_copy.readonly_view;
                                        if (is_disjoint_view) {
                                            if (!fp_copy.push(.{ .field = sf.field_index })) fp_copy.truncated = true;
                                        }
                                        try self.ssa_places.put(self.zcu.gpa, inst, fp_copy);
                                        resolved_fp = fp_copy;
                                    }
                                    if (inst != src_holder and !self.borrow_parent.contains(inst)) {
                                        try self.borrow_parent.put(self.zcu.gpa, inst, src_holder);
                                    }
                                    var cloned_any = false;
                                    if (self.last_use.get(inst)) |dst_exp| {
                                        if (dst_exp >= self.cur_pos) {
                                            const n = self.active_borrows.items.len;
                                            for (0..n) |i| {
                                                const b = self.active_borrows.items[i];
                                                if ((b.holder == src_holder or b.holder == src_inst) and b.named_borrow == null and !b.is_reservation) {
                                                    var nb = b;
                                                    nb.holder = inst;
                                                    nb.exp_inst = null;
                                                    nb.expires_at = dst_exp;
                                                    nb.place.holder = inst;
                                                    if (field_is_ro_const_owner) {
                                                        nb.place.readonly_view = true;
                                                    }
                                                    nb.place.is_mut = field_is_mut_capable and !nb.place.readonly_view;
                                                    if (!is_derived_view or is_disjoint_view) {
                                                        if (!nb.place.push(.{ .field = sf.field_index })) nb.place.truncated = true;
                                                    }
                                                    try self.active_borrows.append(self.zcu.gpa, nb);
                                                    cloned_any = true;
                                                }
                                            }
                                        }
                                    }
                                    if (!cloned_any) {
                                        if (resolved_fp) |fp_copy| {
                                            try self.recordBorrow(inst, fp_copy);
                                        }
                                    }
                                    if (self.alt_places.get(src_holder) orelse self.alt_places.get(src_inst)) |list| {
                                        for (list.items) |p| {
                                            var np = p;
                                            np.holder = inst;
                                            if (field_is_ro_const_owner) {
                                                np.readonly_view = true;
                                                np.is_mut = false;
                                            }
                                            if (!is_derived_view or is_disjoint_view) {
                                                if (!np.push(.{ .field = sf.field_index })) np.truncated = true;
                                            }
                                            try self.addAltPlaceForInst(inst, np);
                                        }
                                    }
                                    if (self.unknown_origin_insts.contains(src_holder) or self.unknown_origin_insts.contains(src_inst)) {
                                        try self.unknown_origin_insts.put(self.zcu.gpa, inst, {});
                                    }
                                }
                            }
                        }
                    }
                },
                .tag_name, .error_name => {
                    // `@tagName` and `@errorName` return static comptime-stored `[:0]const u8` slices.
                    if (self.cur_is_core) {
                        try self.checkGlobalAccess(data.un_op);
                        try self.ssa_static_refs.put(self.zcu.gpa, inst, {});
                    }
                },
                .array_to_vector => {
                    // Safe SIMD array-to-vector conversion (`[N]T -> @Vector(N, T)`),
                    // allowed strictly for pure `.value` elements (no pointers/views/owners).
                    if (self.cur_is_core) {
                        try self.checkGlobalAccess(data.ty_op.operand);
                        const op_ty = self.air.typeOf(data.ty_op.operand, ip);
                        const res_ty = self.air.typeOfIndex(inst, ip);
                        if (ZestCommon.isPoisonOrNone(res_ty) or
                            res_ty.zigTypeTag(self.zcu) != .vector or
                            classifyType(res_ty.childType(self.zcu), self.zcu) != .value or
                            ZestCommon.isPoisonOrNone(op_ty) or
                            op_ty.zigTypeTag(self.zcu) != .array or
                            classifyType(op_ty.childType(self.zcu), self.zcu) != .value)
                        {
                            return self.fail("zest.core.type_wall: array-to-vector conversion requires Value elements, got '{f}'", .{res_ty.fmt(self.zcu)});
                        }
                    }
                },
                .ptr_from_int => {
                    if (self.cur_is_core and data.ty_op.operand.toInterned() == null) {
                        return self.fail("zest.core.unsupported_op: operation '{s}' is outside the Core Zest safe subset (isolate low-level code in a .zig substrate module)", .{@tagName(tag)});
                    }
                },
                .select => {
                    if (self.cur_is_core) {
                        const b = self.air.extraData(Air.Bin, data.pl_op.payload).data;
                        try self.checkGlobalAccess(data.pl_op.operand);
                        try self.checkGlobalAccess(b.lhs);
                        try self.checkGlobalAccess(b.rhs);
                        var sel_ao: std.ArrayListUnmanaged(Place) = .empty;
                        defer sel_ao.deinit(self.zcu.gpa);
                        try self.collectAllocatorOriginsRec(b.lhs, &sel_ao, 0);
                        try self.collectAllocatorOriginsRec(b.rhs, &sel_ao, 0);
                        for (sel_ao.items) |ao| {
                            try self.recordAllocatorOriginForInst(inst, inst, ao);
                        }
                        const ret_ty = self.air.typeOfIndex(inst, ip);
                        const ru = classifyType(ret_ty, self.zcu);
                        if (ru == .ref or ru == .view or typeContainsRefCellGuard(ret_ty, self.zcu)) {
                            if (self.isStaticRefValue(b.lhs, 0) and self.isStaticRefValue(b.rhs, 0)) {
                                try self.ssa_static_refs.put(self.zcu.gpa, inst, {});
                            }
                            const lp = self.resolvePlace(b.lhs);
                            const rp = self.resolvePlace(b.rhs);
                            const chosen: ?Place = blk: {
                                if (lp) |l| {
                                    if (rp) |r| {
                                        if (PlaceRoot.eql(l.root, r.root)) {
                                            var merged = l;
                                            const min_len = @min(l.len, r.len);
                                            var common: u8 = 0;
                                            while (common < min_len) : (common += 1) {
                                                if (!std.meta.eql(l.steps[common], r.steps[common])) break;
                                            }
                                            merged.len = common;
                                            break :blk merged;
                                        }
                                        if (l.root == .alloc) break :blk l;
                                        if (r.root == .alloc) break :blk r;
                                        break :blk null;
                                    }
                                    if (l.root == .alloc or self.isStaticRefValue(b.rhs, 0)) break :blk l;
                                    break :blk null;
                                } else if (rp) |r| {
                                    if (r.root == .alloc or self.isStaticRefValue(b.lhs, 0)) break :blk r;
                                    break :blk null;
                                }
                                break :blk null;
                            };
                            if (b.lhs.toIndex()) |li| try self.copyAltPlacesToInst(li, inst);
                            if (b.rhs.toIndex()) |ri| try self.copyAltPlacesToInst(ri, inst);
                            const effective_chosen: ?Place = chosen orelse if (lp != null and rp != null) lp.? else null;
                            if (effective_chosen) |cp| {
                                var p = cp;
                                p.holder = inst;
                                p.is_mut = (if (lp) |l| l.is_mut else false) or (if (rp) |r| r.is_mut else false);
                                p.readonly_view = (if (lp) |l| l.readonly_view else false) or (if (rp) |r| r.readonly_view else false);
                                try self.checkAccessAgainstBorrows(p, pos);
                                try self.ssa_places.put(self.zcu.gpa, inst, p);
                                try self.recordBorrow(inst, p);
                                if (lp != null and rp != null and !Place.eql(lp.?, rp.?)) {
                                    var rp_alt = rp.?;
                                    rp_alt.holder = inst;
                                    rp_alt.is_mut = p.is_mut;
                                    rp_alt.readonly_view = p.readonly_view;
                                    try self.addAltPlaceForInst(inst, rp_alt);
                                    try self.checkAccessAgainstBorrows(rp_alt, pos);
                                    try self.recordBorrow(inst, rp_alt);
                                    if (!Place.eql(lp.?, p)) {
                                        var lp_alt = lp.?;
                                        lp_alt.holder = inst;
                                        lp_alt.is_mut = p.is_mut;
                                        lp_alt.readonly_view = p.readonly_view;
                                        try self.addAltPlaceForInst(inst, lp_alt);
                                        try self.checkAccessAgainstBorrows(lp_alt, pos);
                                        try self.recordBorrow(inst, lp_alt);
                                    }
                                }
                            }
                        }
                    }
                },
                .repeat => {
                    if (self.cur_is_core) {
                        try self.checkLoopBackedge(data.repeat.loop_inst);
                    }
                    return true;
                },
                .switch_dispatch => {
                    if (self.cur_is_core) {
                        try self.checkGlobalAccess(data.br.operand);
                        try self.checkLoopBackedge(data.br.block_inst);
                    }
                    return true;
                },
                .error_cast => {
                    if (self.cur_is_core) {
                        const op = data.ty_op.operand;
                        const was_ssa_owner = if (op.toIndex()) |oi| self.ssa_owners.contains(oi) else false;
                        try self.consumeSsaOwner(op);
                        if (was_ssa_owner and isHeapOwnerType(self.air.typeOfIndex(inst, ip), self.zcu)) {
                            try self.addSsaOwner(inst);
                        }
                        if (op.toIndex()) |oi| {
                            if (self.err_uninit_owners.get(oi)) |pl| {
                                try self.err_uninit_owners.put(self.zcu.gpa, inst, pl);
                            }
                            if (self.err_restored_owners.get(oi)) |restored| {
                                try self.err_restored_owners.put(self.zcu.gpa, inst, restored);
                            }
                            if (self.alt_places.contains(oi) and oi != inst and !self.borrow_parent.contains(inst)) {
                                try self.borrow_parent.put(self.zcu.gpa, inst, oi);
                            }
                            try self.copyAltPlacesToInst(oi, inst);
                        }
                        try self.copyPendingFutureBorrows(op, inst);
                        var op_ao: std.ArrayListUnmanaged(Place) = .empty;
                        defer op_ao.deinit(self.zcu.gpa);
                        try self.collectAllocatorOriginsRec(op, &op_ao, 0);
                        for (op_ao.items) |ao| {
                            try self.recordAllocatorOriginForInst(inst, inst, ao);
                        }
                    }
                },
                .ptr_slice_len_ptr => {
                    if (self.cur_is_core) {
                        if (data.ty_op.operand.toIndex()) |oi| {
                            if (self.container_header_ptrs.get(oi)) |cty| {
                                try self.container_header_ptrs.put(self.zcu.gpa, inst, cty);
                                if (self.ptr_non_read_use.contains(inst)) {
                                    return self.fail("zest.core.const_interior_mut: cannot mutate or take mutable pointer to '.len' of '{f}'", .{cty.fmt(self.zcu)});
                                }
                            }
                        }
                    }
                },
                .ptr_slice_ptr_ptr => {
                    if (self.cur_is_core) {
                        if (data.ty_op.operand.toIndex()) |oi| {
                            if (self.container_header_ptrs.get(oi)) |cty| {
                                return self.fail("zest.core.const_interior_mut: cannot mutate or take mutable pointer to '.ptr' of '{f}'", .{cty.fmt(self.zcu)});
                            }
                        }
                    }
                },
                // Explicit closed safe AIR allowlist:
                .ret_ptr, .slice_len, .ptr_add, .ptr_sub, .shuffle_one, .shuffle_two, .get_union_tag, .is_named_enum_value, .is_non_null, .is_non_null_ptr, .is_null, .is_null_ptr, .is_err, .is_err_ptr, .is_non_err, .is_non_err_ptr, .unwrap_errunion_err, .unwrap_errunion_err_ptr, .wrap_errunion_err, .err_return_trace, .set_err_return_trace, .save_err_return_trace_index, .breakpoint, .ret_addr, .frame_addr, .clz, .ctz, .popcount, .byte_swap, .bit_reverse, .add, .add_safe, .add_optimized, .add_wrap, .add_sat, .add_with_overflow, .sub, .sub_safe, .sub_optimized, .sub_wrap, .sub_sat, .sub_with_overflow, .mul, .mul_safe, .mul_optimized, .mul_wrap, .mul_sat, .mul_with_overflow, .div_float, .div_float_optimized, .div_trunc, .div_floor, .div_exact, .rem, .mod, .shl, .shl_exact, .shl_sat, .shl_with_overflow, .shr, .shr_exact, .bit_and, .bit_or, .xor, .not, .cmp_lt, .cmp_lt_optimized, .cmp_lte, .cmp_lte_optimized, .cmp_eq, .cmp_eq_optimized, .cmp_gte, .cmp_gte_optimized, .cmp_gt, .cmp_gt_optimized, .cmp_neq, .cmp_neq_optimized, .cmp_vector, .cmp_vector_optimized, .int_cast, .int_cast_safe, .int_from_float, .int_from_float_safe, .float_from_int, .fpext, .fptrunc, .trunc, .neg, .neg_optimized, .abs, .sqrt, .sin, .cos, .tan, .exp, .exp2, .log, .log2, .log10, .floor, .ceil, .round, .trunc_float, .min, .max, .mul_add, .reduce, .reduce_optimized, .inferred_alloc, .inferred_alloc_comptime => {},

                // Default fail-closed wall!
                else => {
                    if (self.cur_is_core) {
                        return self.fail("zest.core.unsupported_op: operation '{s}' is outside the Core Zest safe subset (isolate low-level code in a .zig substrate module)", .{@tagName(tag)});
                    }
                },
            }
        }
        return false;
    }
};

pub fn checkFunc(
    pt: Zcu.PerThread,
    func_index: InternPool.Index,
    air: *const Air,
) Zcu.SemaError!void {
    const zcu = pt.zcu;
    const anal_unit = InternPool.AnalUnit.wrap(.{ .func = func_index });
    if (zcu.failed_analysis.contains(anal_unit)) return;
    const owner_nav = zcu.funcInfo(func_index).owner_nav;
    if (!zcu.fileByIndex(zcu.navFileScopeIndex(owner_nav)).isZest()) return;

    const ip = &zcu.intern_pool;
    const nav_name = ip.getNav(owner_nav).name.toSlice(ip);
    const param0_is_ro_iface_default = blk_ro_def: {
        const prefix = "__zest_default_";
        if (!std.mem.startsWith(u8, nav_name, prefix)) break :blk_ro_def false;
        const method_name = nav_name[prefix.len..];
        const func_ty = zcu.funcInfo(func_index).ty;
        if (func_ty == .none or ip.indexToKey(func_ty) != .func_type) break :blk_ro_def false;
        const params = ip.indexToKey(func_ty).func_type.param_types.get(ip);
        if (params.len == 0) break :blk_ro_def false;
        const iface_ty: Type = .fromInterned(params[0]);
        const iface_info = zcu.interface_types.get(params[0]) orelse break :blk_ro_def false;
        const iface_ns = zcu.namespacePtr(iface_ty.getNamespaceIndex(zcu));
        const matched_nav = iface_ns.priv_decls.getKeyAdapted(ip.getNav(owner_nav).name, Zcu.Namespace.NameAdapter{ .zcu = zcu });
        if (matched_nav != owner_nav) break :blk_ro_def false;
        for (iface_info.methods) |m| {
            if (std.mem.eql(u8, m.name.toSlice(ip), method_name)) {
                break :blk_ro_def !m.is_mut;
            }
        }
        break :blk_ro_def false;
    };

    var checker: CoreChecker = .{
        .pt = pt,
        .zcu = zcu,
        .air = air,
        .anal_unit = anal_unit,
        .owner_nav = owner_nav,
        .cur_nav = owner_nav,
        .param0_is_ro_iface_default = param0_is_ro_iface_default,
    };
    defer checker.deinit();
    const main_body = air.getMainBody();
    try checker.prescanBody(main_body);
    try checker.finalizeConstOwnerSpills();
    try checker.prescanInterfaceDispatches();
    checker.cur_pos = 0;
    const term = try checker.checkBody(main_body);
    if (!term) try checker.checkNoLiveOwners("function exit");
}
