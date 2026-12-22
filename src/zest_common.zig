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

    /// Returns true when both locations refer to the exact same source point.
    pub fn eql(a: DbgLoc, b: DbgLoc) bool {
        return a.nav == b.nav and a.has_dbg == b.has_dbg and a.line == b.line and a.column == b.column;
    }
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
    notes: []const Note,
    comptime format: []const u8,
    args: anytype,
) Allocator.Error!*Zcu.ErrorMsg {
    const gpa = zcu.gpa;
    const err_msg = try Zcu.ErrorMsg.create(gpa, src_loc, format, args);
    errdefer err_msg.destroy(gpa);

    for (notes) |n| {
        try zcu.errNote(n.src_loc, err_msg, "{s}", .{n.msg});
    }
    return err_msg;
}

/// Emits a primary diagnostic with zero or more secondary notes for `anal_unit` into
/// `zcu.failed_analysis` and returns `error.AlreadyReported`.
///
/// Why: Diagnostics like 3-span `zest.core.alias_conflict` (conflict + borrow creation +
/// borrow later-use) and call-argument `zest.uninit.read` (read + undef init + fix hint)
/// attach multiple structured notes in a single `Zcu.ErrorMsg` so both CLI text and
/// `--error-format=json` surface every span together.
pub fn reportErrorWithNotes(
    zcu: *Zcu,
    anal_unit: InternPool.AnalUnit,
    src_loc: Zcu.LazySrcLoc,
    notes: []const Note,
    comptime format: []const u8,
    args: anytype,
) Zcu.SemaError {
    std.debug.assert(!zcu.transitive_failed_analysis.contains(anal_unit));

    const gpa = zcu.gpa;
    if (zcu.failed_analysis.contains(anal_unit)) return error.AlreadyReported;

    const err_msg = try createErrorMsg(zcu, src_loc, notes, format, args);
    err_msg.reference_trace_root = anal_unit.toOptional();

    zcu.failed_analysis.putNoClobber(gpa, anal_unit, err_msg) catch |err| {
        err_msg.destroy(gpa);
        return err;
    };
    return error.AlreadyReported;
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
    if (note) |n| {
        return reportErrorWithNotes(zcu, anal_unit, src_loc, &.{n}, format, args);
    }
    return reportErrorWithNotes(zcu, anal_unit, src_loc, &.{}, format, args);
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

/// Matches `fqn` against generic `prefix` (ending with `(`) ONLY on the outermost type
/// name (up through the first `(` in `fqn`), so nested generic type arguments such as
/// `zest.Rc(zest.RefCell(T))`, `zest.Weak(zest.RefCell(T))`, or `zest.RefCell(zest.Weak(T))`
/// can never falsely match an inner type's prefix.
pub fn fqnOuterMatchesPrefix(fqn: []const u8, prefix: []const u8) bool {
    const first_paren = std.mem.indexOfScalar(u8, fqn, '(') orelse return false;
    const head = fqn[0 .. first_paren + 1];
    return std.mem.eql(u8, head, prefix) or
        (head.len > prefix.len and
            head[head.len - prefix.len - 1] == '.' and
            std.mem.endsWith(u8, head, prefix));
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

/// Returns true if `ty` is `std.heap.SafeAllocator` (Zig 0.17's thread-safe checking allocator
/// used to back `std.testing.allocator_instance`).
pub fn isSafeAllocatorType(ty: Type, zcu: *const Zcu) bool {
    return isTypeInStdMod(ty, zcu) and isStructNamed(ty, zcu, "heap.SafeAllocator");
}

/// Returns true if `ty` is Zig 0.17's top-level `std.Io` capability interface struct.
/// Uses exact FQN matching (`"Io"` / `"std.Io"`) within `std_mod` so unrelated nested
/// structs cannot match.
pub fn isIoType(ty: Type, zcu: *const Zcu) bool {
    if (!isTypeInStdMod(ty, zcu)) return false;
    const fqn = structFqn(ty, zcu) orelse return false;
    return std.mem.eql(u8, fqn, "Io") or std.mem.eql(u8, fqn, "std.Io");
}

/// Returns true if `ty` is Zig 0.17's `std.Io.Writer` buffered writer interface struct.
pub fn isIoWriterType(ty: Type, zcu: *const Zcu) bool {
    return isTypeInStdMod(ty, zcu) and isStructNamed(ty, zcu, "Io.Writer");
}

/// Returns true if `ty` is Zig 0.17's `std.Io.Reader` buffered reader interface struct.
pub fn isIoReaderType(ty: Type, zcu: *const Zcu) bool {
    return isTypeInStdMod(ty, zcu) and isStructNamed(ty, zcu, "Io.Reader");
}

/// Returns true if `ty` is Zig 0.17's `std.Io.Writer.Allocating` heap-owning writer struct.
pub fn isIoWriterAllocatingType(ty: Type, zcu: *const Zcu) bool {
    return isTypeInStdMod(ty, zcu) and isStructNamed(ty, zcu, "Io.Writer.Allocating");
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

/// Returns true if `ty` is Zig 0.17's `std.Io.Group`.
pub fn isIoGroupType(ty: Type, zcu: *const Zcu) bool {
    return isTypeInStdMod(ty, zcu) and isStructNamed(ty, zcu, "Io.Group");
}

/// Returns true if `ty` is `std.zest.TaskGroup`.
pub fn isStdZestTaskGroup(ty: Type, zcu: *const Zcu) bool {
    return isTypeInStdMod(ty, zcu) and isStructNamed(ty, zcu, "zest.TaskGroup");
}

/// Returns true if `ty` is either `std.Io.Group` or `std.zest.TaskGroup`.
pub fn isAnyTaskGroupType(ty: Type, zcu: *const Zcu) bool {
    return isIoGroupType(ty, zcu) or isStdZestTaskGroup(ty, zcu);
}

/// Returns true if `ty` is `std.zest.SimIo` (single-threaded deterministic simulation runtime).
pub fn isStdZestSimIo(ty: Type, zcu: *const Zcu) bool {
    return isTypeInStdMod(ty, zcu) and
        (isStructNamed(ty, zcu, "zest.sim_io.SimIo") or isStructNamed(ty, zcu, "zest.SimIo"));
}

/// Returns true if `ty` is `std.zest.Uring` (native M:N Linux `io_uring` async runtime).
pub fn isStdZestUring(ty: Type, zcu: *const Zcu) bool {
    return isTypeInStdMod(ty, zcu) and
        (isStructNamed(ty, zcu, "zest.uring.Uring") or isStructNamed(ty, zcu, "zest.Uring"));
}

/// Returns true if `ty` is `std.zest.Uring.ProvidedPacket` (affine zero-copy `PBUF_RING` lease).
pub fn isStdZestProvidedPacket(ty: Type, zcu: *const Zcu) bool {
    return isTypeInStdMod(ty, zcu) and
        (isStructNamed(ty, zcu, "zest.uring.Uring.ProvidedPacket") or
            isStructNamed(ty, zcu, "zest.Uring.ProvidedPacket"));
}

/// Returns true if `ty` is `std.zest.Arena` (scoped chunked bump allocator).
pub fn isStdZestArena(ty: Type, zcu: *const Zcu) bool {
    return isTypeInStdMod(ty, zcu) and
        (isStructNamed(ty, zcu, "zest.arena.Arena") or isStructNamed(ty, zcu, "zest.Arena"));
}

/// Returns true if `ty` is `std.zest.gpu.kernel.GlobalSlice(...)` or `ConstGlobalSlice(...)`.
///
/// Why: Those wrappers carry a raw 64-bit GPU virtual address inside an `extern struct`
/// so host `CmdBuf.dispatch` stays `pod.isPod`. Core Zest must treat them as opaque
/// capabilities so `.zest` / `-fzest` code cannot forge addresses, strip constness, or
/// tamper with `.len`.
pub fn isStdZestGpuGlobalSlice(ty: Type, zcu: *const Zcu) bool {
    const u = unwrapOptAndErr(ty, zcu);
    if (isPoisonOrNone(u) or u.zigTypeTag(zcu) != .@"struct" or u.isTuple(zcu)) return false;
    if (!isTypeInStdMod(u, zcu)) return false;
    const ip = &zcu.intern_pool;
    const fqn = ip.loadStructType(u.toIntern()).fqn.toSlice(ip);
    return fqnMatchesPrefix(fqn, "zest.gpu.kernel.GlobalSlice(") or
        fqnMatchesPrefix(fqn, "zest.gpu.kernel.ConstGlobalSlice(") or
        fqnMatchesPrefix(fqn, "zest.gpu.GlobalSlice(") or
        fqnMatchesPrefix(fqn, "zest.gpu.ConstGlobalSlice(");
}

/// Returns true if `ty` is or recursively embeds a `GlobalSlice` / `ConstGlobalSlice`
/// (through value structs, tuples, arrays, optionals, error unions, or tagged unions).
///
/// Used by Core Zest (`@bitCast`) and `zest_check.checkCallRaw` (`std.mem.bytesToValue`,
/// `zeroes`, `asBytes`, etc.) to block smuggling or forging GPU addresses via nested aggregates.
pub fn typeContainsGpuGlobalSlice(ty: Type, zcu: *Zcu) Allocator.Error!bool {
    const root_ty = unwrapOptAndErr(ty, zcu);
    if (isPoisonOrNone(root_ty)) return false;
    switch (root_ty.zigTypeTag(zcu)) {
        .@"struct", .@"union", .array, .optional, .error_union => {},
        else => return false,
    }
    const ip = &zcu.intern_pool;
    const gpa = zcu.gpa;
    var walker: TypeGraphWalker = .{};
    defer walker.deinit(gpa);
    try walker.push(gpa, root_ty.toIntern());

    while (walker.pop()) |cur_ip| {
        const cur: Type = .fromInterned(cur_ip);
        if (isPoisonOrNone(cur)) continue;
        switch (cur.zigTypeTag(zcu)) {
            .optional => try walker.push(gpa, cur.optionalChild(zcu).toIntern()),
            .error_union => try walker.push(gpa, cur.errorUnionPayload(zcu).toIntern()),
            .array => try walker.push(gpa, cur.childType(zcu).toIntern()),
            .@"struct" => {
                if (isStdZestGpuGlobalSlice(cur, zcu)) return true;
                if (cur.isTuple(zcu)) {
                    for (ip.indexToKey(cur_ip).tuple_type.types.get(ip)) |fty_ip| {
                        if (fty_ip != .none) try walker.push(gpa, fty_ip);
                    }
                    continue;
                }
                if (ip.indexToKey(cur_ip) != .struct_type) continue;
                const st = ip.loadStructType(cur_ip);
                if (!st.want_layout) continue;
                for (st.field_types.get(ip)) |fty_ip| {
                    if (fty_ip != .none) try walker.push(gpa, fty_ip);
                }
            },
            .@"union" => {
                if (ip.indexToKey(cur_ip) != .union_type) continue;
                const un = ip.loadUnionType(cur_ip);
                if (!un.want_layout) continue;
                for (un.field_types.get(ip)) |fty_ip| {
                    if (fty_ip != .none) try walker.push(gpa, fty_ip);
                }
            },
            else => {},
        }
    }
    return false;
}

/// Returns true if `ty` is `std.Io.Select(...)`.
pub fn isIoSelectType(ty: Type, zcu: *Zcu) bool {
    const u = unwrapOptAndErr(ty, zcu);
    if (!isStdZestStructType(u, zcu, "Io.Select(", .{ .unwrap_opt_err = false })) return false;
    const ip = &zcu.intern_pool;
    const fqn = ip.loadStructType(u.toIntern()).fqn.toSlice(ip);
    return std.mem.endsWith(u8, fqn, ")");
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
            if (zcu.isInterfaceType(u)) return true;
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

/// Stack-first visited set for `InternPool.Index` graph traversals over potentially cyclic
/// pointer-connected Zig type graphs (e.g. `std.Build` / `std.Build.Step`).
///
/// Why: Recursive type predicates that follow `.pointer` edges (`typeContainsAllowZeroPtr`,
/// `typeMayContainOutSlice`, `typeMayContainUntrustedZestContainer`,
/// `typeCanContainMutablePtrOrSlice`, `typeCanContainScope`) previously relied only on a
/// fixed recursion depth cap (`16` or `32`). On mutually-recursive structs with branching
/// pointer fields, that explodes exponentially (`O(b^d)`), hanging compilation or failing
/// closed on benign cycles.
///
/// How: Keeps up to `inline_cap` (`64`) `InternPool.Index` keys in a stack-resident flat
/// array (zero heap allocations for the common small-type path) and spills to an
/// `AutoHashMapUnmanaged` backed by `gpa` only when a traversal visits more than
/// `inline_cap` distinct types. Combined with an iterative worklist (`TypeGraphWalker`),
/// every reachable type is expanded at most once (`O(V + E)`) with no depth-cutoff
/// staleness and no call-stack overflow risk.
pub const TypeVisitedSet = struct {
    const inline_cap = 64;

    inline_items: [inline_cap]InternPool.Index = undefined,
    inline_len: u8 = 0,
    spilled: std.AutoHashMapUnmanaged(InternPool.Index, void) = .empty,

    pub fn deinit(self: *TypeVisitedSet, gpa: Allocator) void {
        self.spilled.deinit(gpa);
    }

    /// Inserts `key` if not already present. Returns `true` iff `key` was newly inserted.
    pub fn insert(self: *TypeVisitedSet, gpa: Allocator, key: InternPool.Index) Allocator.Error!bool {
        if (self.spilled.capacity() == 0) {
            for (self.inline_items[0..self.inline_len]) |existing| {
                if (existing == key) return false;
            }
            if (self.inline_len < inline_cap) {
                self.inline_items[self.inline_len] = key;
                self.inline_len += 1;
                return true;
            }
            try self.spilled.ensureTotalCapacity(gpa, inline_cap * 2);
            for (self.inline_items[0..self.inline_len]) |existing| {
                self.spilled.putAssumeCapacityNoClobber(existing, {});
            }
            self.spilled.putAssumeCapacityNoClobber(key, {});
            return true;
        }
        const gop = try self.spilled.getOrPut(gpa, key);
        return !gop.found_existing;
    }
};

/// Compact stack-first LIFO worklist + deduplicating visited set for iterative
/// `InternPool.Index` graph traversals.
///
/// Why: Eliminates both exponential cycle blowup and recursive call-stack overflow on deep
/// type graphs while avoiding heap allocation for graphs with <= 64 distinct types.
///
/// How: `push` inserts `key` into `visited` first and only enqueues newly discovered keys,
/// bounding total pushes to `|V|` rather than `|E|`.
pub const TypeGraphWalker = struct {
    const inline_cap = 64;

    visited: TypeVisitedSet = .{},
    inline_stack: [inline_cap]InternPool.Index = undefined,
    inline_len: u8 = 0,
    spilled_stack: std.ArrayList(InternPool.Index) = .empty,

    pub fn deinit(self: *TypeGraphWalker, gpa: Allocator) void {
        self.visited.deinit(gpa);
        self.spilled_stack.deinit(gpa);
    }

    /// Enqueues `key` if it is non-`.none` and has not been visited yet.
    pub fn push(self: *TypeGraphWalker, gpa: Allocator, key: InternPool.Index) Allocator.Error!void {
        if (key == .none) return;
        if (!try self.visited.insert(gpa, key)) return;
        if (self.spilled_stack.capacity == 0) {
            if (self.inline_len < inline_cap) {
                self.inline_stack[self.inline_len] = key;
                self.inline_len += 1;
                return;
            }
            try self.spilled_stack.ensureTotalCapacity(gpa, inline_cap * 2);
            self.spilled_stack.appendSliceAssumeCapacity(self.inline_stack[0..self.inline_len]);
            self.inline_len = 0;
            self.spilled_stack.appendAssumeCapacity(key);
            return;
        }
        try self.spilled_stack.append(gpa, key);
    }

    /// Pops the next unexpanded `InternPool.Index` from the worklist, or `null` when done.
    pub fn pop(self: *TypeGraphWalker) ?InternPool.Index {
        if (self.spilled_stack.capacity != 0) {
            return self.spilled_stack.pop();
        }
        if (self.inline_len == 0) return null;
        self.inline_len -= 1;
        return self.inline_stack[self.inline_len];
    }
};

/// Returns true if `ty` can reach a mutable pointer or slice (including through const pointers).
///
/// Why: Core Zest treats `*const T` as deeply readonly only when no mutable pointer/slice is
/// reachable inside `T`. Following const pointers can form cycles (e.g. `const Node = struct {
/// next: ?*const Node }`), which must terminate in `O(V + E)` without falsely failing closed
/// at an arbitrary depth cap.
///
/// How: Iterative worklist DFS with `TypeGraphWalker` over unwrapped `InternPool.Index`
/// nodes. Fails closed (`true`) on unresolved struct/union layouts or allocator OOM.
pub fn typeCanContainMutablePtrOrSlice(ty: Type, zcu: *const Zcu) bool {
    const root = unwrapOptAndErr(ty, zcu);
    if (isPoisonOrNone(root)) return false;
    switch (root.zigTypeTag(zcu)) {
        .pointer, .array, .vector, .@"struct", .@"union" => {},
        else => return false,
    }
    const ip = &zcu.intern_pool;
    const gpa = zcu.gpa;
    var walker: TypeGraphWalker = .{};
    defer walker.deinit(gpa);
    walker.push(gpa, root.toIntern()) catch return true;

    while (walker.pop()) |cur_ip| {
        const u = unwrapOptAndErr(.fromInterned(cur_ip), zcu);
        if (isPoisonOrNone(u)) continue;
        switch (u.zigTypeTag(zcu)) {
            .pointer => {
                const child = u.childType(zcu);
                if (isPoisonOrNone(child)) {
                    if (u.ptrIsMutable(zcu)) return true;
                    continue;
                }
                if (child.zigTypeTag(zcu) == .@"fn") continue;
                if (u.ptrIsMutable(zcu)) return true;
                const cu = unwrapOptAndErr(child, zcu);
                if (!isPoisonOrNone(cu)) {
                    switch (cu.zigTypeTag(zcu)) {
                        .pointer, .array, .vector, .@"struct", .@"union" => walker.push(gpa, cu.toIntern()) catch return true,
                        else => {},
                    }
                }
            },
            .array, .vector => {
                const cu = unwrapOptAndErr(u.childType(zcu), zcu);
                if (!isPoisonOrNone(cu)) {
                    switch (cu.zigTypeTag(zcu)) {
                        .pointer, .array, .vector, .@"struct", .@"union" => walker.push(gpa, cu.toIntern()) catch return true,
                        else => {},
                    }
                }
            },
            .@"struct" => {
                if (isIoType(u, zcu)) continue;
                if (isStdZestCell(u, zcu) or isStdZestRefCell(u, zcu) or isStdZestRefCellGuard(u, zcu)) continue;
                if (zcu.interface_types.get(u.toIntern())) |iface_info| {
                    if (iface_info.is_mut) return true;
                    continue;
                }
                if (zcu.isInterfaceType(u)) return true;
                if (u.isTuple(zcu)) {
                    const tuple = ip.indexToKey(u.toIntern()).tuple_type;
                    for (tuple.types.get(ip)) |fty_ip| {
                        const fu = unwrapOptAndErr(.fromInterned(fty_ip), zcu);
                        if (isPoisonOrNone(fu)) continue;
                        switch (fu.zigTypeTag(zcu)) {
                            .pointer, .array, .vector, .@"struct", .@"union" => walker.push(gpa, fu.toIntern()) catch return true,
                            else => {},
                        }
                    }
                    continue;
                }
                const st = ip.loadStructType(u.toIntern());
                if (st.layout == .@"packed") continue;
                if (!structFieldsAreResolved(st, ip)) return true;
                for (st.field_types.get(ip)) |fty_ip| {
                    const fu = unwrapOptAndErr(.fromInterned(fty_ip), zcu);
                    if (isPoisonOrNone(fu)) continue;
                    switch (fu.zigTypeTag(zcu)) {
                        .pointer, .array, .vector, .@"struct", .@"union" => walker.push(gpa, fu.toIntern()) catch return true,
                        else => {},
                    }
                }
            },
            .@"union" => {
                const un = ip.loadUnionType(u.toIntern());
                if (un.layout == .@"packed") continue;
                if (!unionFieldsAreResolved(un, ip)) return true;
                for (un.field_types.get(ip)) |fty_ip| {
                    const fu = unwrapOptAndErr(.fromInterned(fty_ip), zcu);
                    if (isPoisonOrNone(fu)) continue;
                    switch (fu.zigTypeTag(zcu)) {
                        .pointer, .array, .vector, .@"struct", .@"union" => walker.push(gpa, fu.toIntern()) catch return true,
                        else => {},
                    }
                }
            },
            else => {},
        }
    }
    return false;
}

/// Legacy signature wrapper for `typeCanContainMutablePtrOrSlice`; cycle safety is now
/// handled via `TypeGraphWalker` rather than a fixed recursion depth cap.
pub fn typeCanContainMutablePtrOrSliceDepth(ty: Type, zcu: *const Zcu, _: u8) bool {
    return typeCanContainMutablePtrOrSlice(ty, zcu);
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

/// Returns true if `ty` is `std.zest.AsyncMutex(...)`.
/// Uses trailing `)` check so unrelated nested helper structs cannot match.
pub fn isStdZestAsyncMutex(ty: Type, zcu: *Zcu, opts: StdZestStructOptions) bool {
    const u = if (opts.unwrap_opt_err) unwrapOptAndErr(ty, zcu) else ty;
    if (!isStdZestStructType(u, zcu, "zest.AsyncMutex(", .{ .unwrap_opt_err = false, .require_layout = opts.require_layout })) {
        return false;
    }
    const ip = &zcu.intern_pool;
    const fqn = ip.loadStructType(u.toIntern()).fqn.toSlice(ip);
    return std.mem.endsWith(u8, fqn, ")");
}

/// Returns true if `ty` is `std.zest.Channel(...)`.
/// Uses trailing `)` check so unrelated nested helper structs cannot match.
pub fn isStdZestChannel(ty: Type, zcu: *Zcu, opts: StdZestStructOptions) bool {
    const u = if (opts.unwrap_opt_err) unwrapOptAndErr(ty, zcu) else ty;
    if (!isStdZestStructType(u, zcu, "zest.Channel(", .{ .unwrap_opt_err = false, .require_layout = opts.require_layout })) {
        return false;
    }
    const ip = &zcu.intern_pool;
    const fqn = ip.loadStructType(u.toIntern()).fqn.toSlice(ip);
    return std.mem.endsWith(u8, fqn, ")");
}

/// Returns true if `ty` is Zig 0.17's `std.Io.Future(...)`.
pub fn isIoFutureType(ty: Type, zcu: *Zcu) bool {
    const u = unwrapOptAndErr(ty, zcu);
    if (!isStdZestStructType(u, zcu, "Io.Future(", .{ .unwrap_opt_err = false })) return false;
    const ip = &zcu.intern_pool;
    const fqn = ip.loadStructType(u.toIntern()).fqn.toSlice(ip);
    return std.mem.endsWith(u8, fqn, ")");
}

/// Returns true if `ty` is `std.zest.Future(...)`.
pub fn isStdZestFuture(ty: Type, zcu: *Zcu) bool {
    const u = unwrapOptAndErr(ty, zcu);
    if (!isStdZestStructType(u, zcu, "zest.Future(", .{ .unwrap_opt_err = false })) return false;
    const ip = &zcu.intern_pool;
    const fqn = ip.loadStructType(u.toIntern()).fqn.toSlice(ip);
    return std.mem.endsWith(u8, fqn, ")");
}

/// Returns true if `ty` is `std.zest.Box(...)`.
/// Uses outermost-prefix + trailing `)` check so nested generic arguments or inner helper
/// structs cannot match.
pub fn isStdZestBox(ty: Type, zcu: *Zcu) bool {
    const u = unwrapOptAndErr(ty, zcu);
    if (!isTypeInStdMod(u, zcu)) return false;
    const fqn = structFqn(u, zcu) orelse return false;
    return fqnOuterMatchesPrefix(fqn, "zest.Box(") and std.mem.endsWith(u8, fqn, ")");
}

/// Returns true if `ty` is `std.zest.Rc(...)`.
/// Uses outermost-prefix + trailing `)` check so nested generic arguments (e.g.
/// `RefCell(Rc(T))`) or inner helper structs cannot match.
pub fn isStdZestRc(ty: Type, zcu: *Zcu) bool {
    const u = unwrapOptAndErr(ty, zcu);
    if (!isTypeInStdMod(u, zcu)) return false;
    const fqn = structFqn(u, zcu) orelse return false;
    return fqnOuterMatchesPrefix(fqn, "zest.Rc(") and std.mem.endsWith(u8, fqn, ")");
}

/// Returns true if `ty` is `std.zest.Weak(...)`.
/// Uses outermost-prefix + trailing `)` check so nested generic arguments or inner helper
/// structs cannot match.
pub fn isStdZestWeak(ty: Type, zcu: *const Zcu) bool {
    const u = unwrapOptAndErr(ty, zcu);
    if (!isTypeInStdMod(u, zcu)) return false;
    const fqn = structFqn(u, zcu) orelse return false;
    return fqnOuterMatchesPrefix(fqn, "zest.Weak(") and std.mem.endsWith(u8, fqn, ")");
}

/// Returns true if `ty` is `std.zest.Cell(...)`.
/// Uses outermost-prefix + trailing `)` check so nested generic arguments or inner helper
/// structs cannot match.
pub fn isStdZestCell(ty: Type, zcu: *const Zcu) bool {
    const u = unwrapOptAndErr(ty, zcu);
    if (!isTypeInStdMod(u, zcu)) return false;
    const fqn = structFqn(u, zcu) orelse return false;
    return fqnOuterMatchesPrefix(fqn, "zest.Cell(") and std.mem.endsWith(u8, fqn, ")");
}

/// Returns true if `ty` is `std.zest.RefCell(...)` (excluding its nested `.Ref` / `.RefMut` guards).
pub fn isStdZestRefCell(ty: Type, zcu: *const Zcu) bool {
    const u = unwrapOptAndErr(ty, zcu);
    if (!isTypeInStdMod(u, zcu)) return false;
    const fqn = structFqn(u, zcu) orelse return false;
    return fqnOuterMatchesPrefix(fqn, "zest.RefCell(") and std.mem.endsWith(u8, fqn, ")");
}

/// Returns true if `ty` is `std.zest.RefCell(...).Ref` (shared dynamic borrow guard).
pub fn isStdZestRefCellRef(ty: Type, zcu: *const Zcu) bool {
    const u = unwrapOptAndErr(ty, zcu);
    if (!isTypeInStdMod(u, zcu)) return false;
    const fqn = structFqn(u, zcu) orelse return false;
    return fqnOuterMatchesPrefix(fqn, "zest.RefCell(") and std.mem.endsWith(u8, fqn, ").Ref");
}

/// Returns true if `ty` is `std.zest.RefCell(...).RefMut` (exclusive mutable dynamic borrow guard).
pub fn isStdZestRefCellRefMut(ty: Type, zcu: *const Zcu) bool {
    const u = unwrapOptAndErr(ty, zcu);
    if (!isTypeInStdMod(u, zcu)) return false;
    const fqn = structFqn(u, zcu) orelse return false;
    return fqnOuterMatchesPrefix(fqn, "zest.RefCell(") and std.mem.endsWith(u8, fqn, ").RefMut");
}

/// Returns true if `ty` is either `std.zest.RefCell(...).Ref` or `std.zest.RefCell(...).RefMut`.
pub fn isStdZestRefCellGuard(ty: Type, zcu: *const Zcu) bool {
    return isStdZestRefCellRef(ty, zcu) or isStdZestRefCellRefMut(ty, zcu);
}

/// Returns true if `ty` is `std.zest.OwnedSlice(...)`.
/// Uses outermost-prefix + trailing `)` check so nested generic arguments or inner helper
/// structs cannot match.
pub fn isStdZestOwnedSlice(ty: Type, zcu: *Zcu) bool {
    const u = unwrapOptAndErr(ty, zcu);
    if (!isTypeInStdMod(u, zcu)) return false;
    const fqn = structFqn(u, zcu) orelse return false;
    return fqnOuterMatchesPrefix(fqn, "zest.OwnedSlice(") and std.mem.endsWith(u8, fqn, ")");
}

/// Returns true if `ty` is `std.zest.SlotMap(...)`.
/// Uses trailing `)` check so unrelated nested helper structs (e.g. `TwoMut`) cannot match.
pub fn isStdZestSlotMap(ty: Type, zcu: *Zcu) bool {
    const u = unwrapOptAndErr(ty, zcu);
    if (!isStdZestStructType(u, zcu, "zest.slot_map_arena.SlotMap(", .{ .unwrap_opt_err = false }) and
        !isStdZestStructType(u, zcu, "zest.slot_map.SlotMap(", .{ .unwrap_opt_err = false }) and
        !isStdZestStructType(u, zcu, "zest.SlotMap(", .{ .unwrap_opt_err = false }))
    {
        return false;
    }
    const ip = &zcu.intern_pool;
    const fqn = ip.loadStructType(u.toIntern()).fqn.toSlice(ip);
    return std.mem.endsWith(u8, fqn, ")");
}

/// Returns true if `ty` is `std.zest.SlotMap(...).TwoMut` (a disjoint mutable pointer pair
/// `{ first: *T, second: *T }` returned by `SlotMap.getTwoMut`).
pub fn isStdZestSlotMapTwoMut(ty: Type, zcu: *Zcu) bool {
    const u = unwrapOptAndErr(ty, zcu);
    if (!isStdZestStructType(u, zcu, "zest.slot_map_arena.SlotMap(", .{ .unwrap_opt_err = false }) and
        !isStdZestStructType(u, zcu, "zest.slot_map.SlotMap(", .{ .unwrap_opt_err = false }) and
        !isStdZestStructType(u, zcu, "zest.SlotMap(", .{ .unwrap_opt_err = false }))
    {
        return false;
    }
    const ip = &zcu.intern_pool;
    const fqn = ip.loadStructType(u.toIntern()).fqn.toSlice(ip);
    return std.mem.endsWith(u8, fqn, ").TwoMut");
}

/// Returns true if `ty` is `std.zest.Uring.TaskHandle(...)`.
/// Uses trailing `)` check so unrelated nested helper structs cannot match.
pub fn isStdZestUringTaskHandle(ty: Type, zcu: *Zcu) bool {
    const u = unwrapOptAndErr(ty, zcu);
    if (!isStdZestStructType(u, zcu, "zest.uring.Uring.TaskHandle(", .{ .unwrap_opt_err = false }) and
        !isStdZestStructType(u, zcu, "zest.Uring.TaskHandle(", .{ .unwrap_opt_err = false }))
    {
        return false;
    }
    const ip = &zcu.intern_pool;
    const fqn = ip.loadStructType(u.toIntern()).fqn.toSlice(ip);
    return std.mem.endsWith(u8, fqn, ")");
}

/// Returns true if `ty` is `std.Io.Future(...)`, `std.zest.Future(...)`, or
/// `std.zest.Uring.TaskHandle(...)`.
pub fn isAnyFutureType(ty: Type, zcu: *Zcu) bool {
    return isIoFutureType(ty, zcu) or isStdZestFuture(ty, zcu) or isStdZestUringTaskHandle(ty, zcu);
}

/// Returns true iff `ty` (traversing pointers, optionals, error unions, arrays, vectors,
/// structs, tuples, and unions) is or may contain `std.zest.Scope`.
///
/// Fails closed (`true`) on `opaque` types, unresolved layouts, or allocator OOM, while
/// explicitly excluding `std.mem.Allocator` (whose internal `*anyopaque` context cannot
/// spawn scoped threads capturing caller borrows).
///
/// Why: A Core Zest callee receiving `*std.zest.Scope` (or an aggregate containing one)
/// may spawn a worker thread on the caller's scope that captures another pointer argument
/// past the callee's return until `scope.waitAll()` / `scope.deinit()`. Such calls MUST NOT
/// have their pointer arguments marked `nocapture`.
///
/// How: Uses iterative `TypeGraphWalker` DFS so cyclic pointer graphs terminate in
/// `O(V + E)` without exponential blowup or false-positive depth-cutoff failures.
pub fn typeCanContainScope(ty: Type, zcu: *Zcu, _: u8) bool {
    if (isPoisonOrNone(ty)) return false;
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
        .pointer, .optional, .error_union, .array, .vector, .@"struct", .@"union" => {},
        else => return true,
    }
    const ip = &zcu.intern_pool;
    const gpa = zcu.gpa;
    var walker: TypeGraphWalker = .{};
    defer walker.deinit(gpa);
    walker.push(gpa, ty.toIntern()) catch return true;

    while (walker.pop()) |cur_ip| {
        const cur: Type = .fromInterned(cur_ip);
        if (isPoisonOrNone(cur)) continue;
        switch (cur.zigTypeTag(zcu)) {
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
            => continue,
            .pointer => {
                const child = cur.childType(zcu);
                if (isPoisonOrNone(child)) return true;
                if (child.zigTypeTag(zcu) == .@"fn") continue;
                walker.push(gpa, child.toIntern()) catch return true;
            },
            .optional => walker.push(gpa, cur.optionalChild(zcu).toIntern()) catch return true,
            .error_union => walker.push(gpa, cur.errorUnionPayload(zcu).toIntern()) catch return true,
            .array, .vector => walker.push(gpa, cur.childType(zcu).toIntern()) catch return true,
            .@"struct" => {
                if (zcu.isInterfaceType(cur)) continue;
                if (isStdZestScope(cur, zcu) or isAnyTaskGroupType(cur, zcu) or isAnyFutureType(cur, zcu)) return true;
                if (isStdZestBox(cur, zcu) or isStdZestRc(cur, zcu) or isStdZestWeak(cur, zcu) or isStdZestRefCell(cur, zcu)) {
                    const st_br = ip.loadStructType(cur_ip);
                    // `Box(T)`, `Rc(T)`, `Weak(T)`, and `RefCell(T)` capture their element type
                    // `T` as a comptime type capture, and interface `Box(I)` / `Rc(I)` / `Weak(I)`
                    // statically reject any Scope/TaskGroup/Future concrete payload in
                    // `init`/`fromBox`/`fromRc`/`fromWeak`. Inspect `T` directly so internal
                    // `*anyopaque` fields never falsely mark safe owners as Scope-containing.
                    var found_child: ?InternPool.Index = null;
                    for (st_br.captures.get(ip)) |cap| {
                        switch (cap.unwrap()) {
                            .@"comptime" => |ci| {
                                if (ci != .none and ip.typeOf(ci) == .type_type) {
                                    found_child = ci;
                                    break;
                                }
                            },
                            else => {},
                        }
                    }
                    if (found_child) |child_ip| {
                        const child_ty: Type = .fromInterned(child_ip);
                        if (zcu.isInterfaceType(child_ty)) continue;
                        walker.push(gpa, child_ip) catch return true;
                        continue;
                    }
                    return true;
                }
                if (isMemAllocatorType(cur, zcu) or
                    isIoType(cur, zcu) or
                    isStdZestSimIo(cur, zcu) or
                    isStdZestUring(cur, zcu) or
                    isStdZestProvidedPacket(cur, zcu) or
                    isStdZestArena(cur, zcu) or
                    isStdZestCell(cur, zcu) or
                    isStdZestRefCellGuard(cur, zcu))
                {
                    continue;
                }
                if (cur.isTuple(zcu)) {
                    const tuple = ip.indexToKey(cur_ip).tuple_type;
                    for (tuple.types.get(ip)) |fty_ip| {
                        walker.push(gpa, fty_ip) catch return true;
                    }
                    continue;
                }
                const st = ip.loadStructType(cur_ip);
                if (st.layout == .@"packed") {
                    if (!st.want_layout) {
                        // `std.hash_map.*.Metadata` is a 1-byte packed struct (`u7 + u1`) behind
                        // `?[*]Metadata` whose layout may not yet be demanded before `put`/`getPtr`
                        // is analyzed; it can never contain a Scope/TaskGroup/Future.
                        if (cur.getNamespace(zcu).unwrap()) |ns| {
                            if (zcu.namespacePtr(ns).fileScope(zcu).mod == zcu.std_mod and
                                std.mem.endsWith(u8, st.fqn.toSlice(ip), ".Metadata"))
                            {
                                continue;
                            }
                        }
                        return true;
                    }
                    for (st.field_types.get(ip)) |fty_ip| {
                        if (fty_ip == .none) return true;
                        walker.push(gpa, fty_ip) catch return true;
                    }
                    continue;
                }
                if (!structFieldsAreResolved(st, ip)) return true;
                for (st.field_types.get(ip)) |fty_ip| {
                    walker.push(gpa, fty_ip) catch return true;
                }
            },
            .@"union" => {
                const un = ip.loadUnionType(cur_ip);
                if (un.layout == .@"packed") {
                    if (!un.want_layout) return true;
                    for (un.field_types.get(ip)) |fty_ip| {
                        if (fty_ip == .none) return true;
                        walker.push(gpa, fty_ip) catch return true;
                    }
                    continue;
                }
                if (!unionFieldsAreResolved(un, ip)) return true;
                for (un.field_types.get(ip)) |fty_ip| {
                    walker.push(gpa, fty_ip) catch return true;
                }
            },
            else => return true,
        }
    }
    return false;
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
            if (isStdZestAsyncMutex(ty, zcu, .{ .unwrap_opt_err = false })) return false;
            if (isStdZestChannel(ty, zcu, .{ .unwrap_opt_err = false })) return false;
            if (isStdZestRc(ty, zcu)) return false;
            if (isStdZestWeak(ty, zcu)) return false;
            if (isStdZestCell(ty, zcu)) return false;
            if (isStdZestRefCell(ty, zcu)) return false;
            if (isStdZestRefCellGuard(ty, zcu)) return false;
            if (zcu.interface_types.get(ty.toIntern())) |iface_info| return !iface_info.is_mut;
            if (zcu.isInterfaceType(ty)) return false;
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
