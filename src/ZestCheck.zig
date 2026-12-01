//! Zest safety analysis passes and diagnostic helpers.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const Air = @import("Air.zig");
const InternPool = @import("InternPool.zig");
const Sema = @import("Sema.zig");
const Type = @import("Type.zig");
const Value = @import("Value.zig");
const Zcu = @import("Zcu.zig");
const Zir = std.zig.Zir;

const log = std.log.scoped(.zest_check);
const ZestEscapeAlias = @import("ZestEscapeAlias.zig");
const ZestAffine = @import("ZestAffine.zig");
const ZestRace = @import("ZestRace.zig");

pub const Note = struct {
    src_loc: Zcu.LazySrcLoc,
    msg: []const u8,
};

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

// ---------------------------------------------------------------------------
// Pass 1: Sema-level raw unsafe checks (active only for `.zest` source files)
// ---------------------------------------------------------------------------

pub fn checkPtrCastFlags(
    sema: *Sema,
    block: *Sema.Block,
    src: Zcu.LazySrcLoc,
    flags: Zir.Inst.FullPtrCastFlags,
) Zcu.CompileError!void {
    if (!block.getFileScope(sema.pt.zcu).isZest()) return;
    if (flags.ptr_cast) {
        return sema.fail(block, src, "zest.raw.ptr_cast: @ptrCast is forbidden in .zest files", .{});
    }
    if (flags.align_cast) {
        return sema.fail(block, src, "zest.raw.align_cast: @alignCast is forbidden in .zest files", .{});
    }
    if (flags.const_cast) {
        return sema.fail(block, src, "zest.raw.const_cast: @constCast is forbidden in .zest files", .{});
    }
    if (flags.volatile_cast) {
        return sema.fail(block, src, "zest.raw.volatile_cast: @volatileCast is forbidden in .zest files", .{});
    }
    if (flags.addrspace_cast) {
        return sema.fail(block, src, "zest.raw.addrspace_cast: @addrSpaceCast is forbidden in .zest files", .{});
    }
}

pub fn checkSetRuntimeSafetyFalse(
    sema: *Sema,
    block: *Sema.Block,
    src: Zcu.LazySrcLoc,
) Zcu.CompileError!void {
    if (!block.getFileScope(sema.pt.zcu).isZest()) return;
    return sema.fail(
        block,
        src,
        "zest.raw.runtime_safety_off: @setRuntimeSafety(false) is forbidden in .zest files",
        .{},
    );
}

pub fn checkFieldParentPtr(
    sema: *Sema,
    block: *Sema.Block,
    src: Zcu.LazySrcLoc,
) Zcu.CompileError!void {
    if (!block.getFileScope(sema.pt.zcu).isZest()) return;
    return sema.fail(
        block,
        src,
        "zest.raw.field_parent_ptr: @fieldParentPtr is forbidden in .zest files",
        .{},
    );
}

pub fn checkPtrFromInt(
    sema: *Sema,
    block: *Sema.Block,
    src: Zcu.LazySrcLoc,
) Zcu.CompileError!void {
    if (!block.getFileScope(sema.pt.zcu).isZest()) return;
    return sema.fail(block, src, "zest.raw.ptr_from_int: @ptrFromInt is forbidden in .zest files", .{});
}

pub fn checkIntFromPtr(
    sema: *Sema,
    block: *Sema.Block,
    src: Zcu.LazySrcLoc,
) Zcu.CompileError!void {
    if (!block.getFileScope(sema.pt.zcu).isZest()) return;
    return sema.fail(block, src, "zest.raw.int_from_ptr: @intFromPtr is forbidden in .zest files", .{});
}

pub fn checkInlineAsm(
    sema: *Sema,
    block: *Sema.Block,
    src: Zcu.LazySrcLoc,
) Zcu.CompileError!void {
    if (!block.getFileScope(sema.pt.zcu).isZest()) return;
    return sema.fail(block, src, "zest.raw.inline_asm: inline assembly is forbidden in .zest files", .{});
}

pub fn checkPtrSize(
    sema: *Sema,
    block: *Sema.Block,
    src: Zcu.LazySrcLoc,
    size: std.lang.Type.Pointer.Size,
) Zcu.CompileError!void {
    if (!block.getFileScope(sema.pt.zcu).isZest()) return;
    switch (size) {
        .one, .slice => {},
        .many => return sema.fail(
            block,
            src,
            "zest.raw.many_ptr: unbounded many-item pointer '[*]T' is forbidden in .zest files; use a slice '[]T'",
            .{},
        ),
        .c => return sema.fail(
            block,
            src,
            "zest.raw.c_ptr: C pointer '[*c]T' is forbidden in .zest files",
            .{},
        ),
    }
}

pub fn checkExtern(
    sema: *Sema,
    block: *Sema.Block,
    src: Zcu.LazySrcLoc,
) Zcu.CompileError!void {
    if (!block.getFileScope(sema.pt.zcu).isZest()) return;
    return sema.fail(
        block,
        src,
        "zest.raw.extern_ffi: extern FFI declarations belong in .zig substrate modules, not .zest",
        .{},
    );
}

pub fn checkBareUnion(
    sema: *Sema,
    block: *Sema.Block,
    src: Zcu.LazySrcLoc,
) Zcu.CompileError!void {
    if (!block.getFileScope(sema.pt.zcu).isZest()) return;
    return sema.fail(
        block,
        src,
        "zest.raw.bare_union: untagged bare unions are forbidden in .zest files; use a tagged union 'union(enum)'",
        .{},
    );
}

// ---------------------------------------------------------------------------
// Pass 1: AIR-level uninitialized / conditional-init dataflow analysis
// ---------------------------------------------------------------------------

const InitState = enum {
    init,
    maybe_init,
    partial,
    uninit,
};

pub const DbgLoc = struct {
    nav: InternPool.Nav.Index,
    line: u32,
    column: u32,
    has_dbg: bool,
};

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

const WILD_ELEM: u16 = std.math.maxInt(u16);

const MalFieldPath = struct {
    len: u8 = 0,
    elems: [8]u16 = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
    truncated: bool = false,

    fn eql(a: MalFieldPath, b: MalFieldPath) bool {
        if (a.len != b.len or a.truncated != b.truncated) return false;
        return std.mem.eql(u16, a.elems[0..a.len], b.elems[0..b.len]);
    }

    fn hasWildcard(self: MalFieldPath) bool {
        for (self.elems[0..self.len]) |e| {
            if (e == WILD_ELEM) return true;
        }
        return false;
    }

    fn elemMatches(a: u16, b: u16) bool {
        return a == b or a == WILD_ELEM or b == WILD_ELEM;
    }

    fn hasExactPrefix(prefix: MalFieldPath, full: MalFieldPath) bool {
        if (prefix.truncated or full.len < prefix.len) return false;
        return std.mem.eql(u16, prefix.elems[0..prefix.len], full.elems[0..prefix.len]);
    }

    fn matchesPrefixWildcard(prefix: MalFieldPath, full: MalFieldPath) bool {
        if (full.len < prefix.len) return false;
        for (0..prefix.len) |i| {
            if (!elemMatches(prefix.elems[i], full.elems[i])) return false;
        }
        return true;
    }

    fn appendField(base: MalFieldPath, field_idx: usize) MalFieldPath {
        var out = base;
        if (out.len < out.elems.len and field_idx < WILD_ELEM) {
            out.elems[out.len] = @intCast(field_idx);
            out.len += 1;
        } else {
            out.truncated = true;
        }
        return out;
    }

    fn appendWildcard(base: MalFieldPath) MalFieldPath {
        var out = base;
        if (out.len < out.elems.len) {
            out.elems[out.len] = WILD_ELEM;
            out.len += 1;
        } else {
            out.truncated = true;
        }
        return out;
    }

    fn concat(prefix: MalFieldPath, suffix: MalFieldPath) MalFieldPath {
        var out = prefix;
        if (suffix.truncated) out.truncated = true;
        for (suffix.elems[0..suffix.len]) |elem| {
            if (out.len < out.elems.len) {
                out.elems[out.len] = elem;
                out.len += 1;
            } else {
                out.truncated = true;
                break;
            }
        }
        return out;
    }

    fn stripExactPrefix(full: MalFieldPath, prefix: MalFieldPath) ?MalFieldPath {
        if (!prefix.hasExactPrefix(full)) return null;
        var out: MalFieldPath = .{ .truncated = full.truncated };
        const rem = full.len - prefix.len;
        for (0..rem) |i| {
            out.elems[i] = full.elems[prefix.len + i];
        }
        out.len = rem;
        return out;
    }

    fn stripPrefixWildcard(full: MalFieldPath, prefix: MalFieldPath) ?MalFieldPath {
        if (!prefix.matchesPrefixWildcard(full)) return null;
        var out: MalFieldPath = .{ .truncated = full.truncated };
        const rem = full.len - prefix.len;
        for (0..rem) |i| {
            out.elems[i] = full.elems[prefix.len + i];
        }
        out.len = rem;
        return out;
    }
};

const MAX_ORIGINS = 16;

const OriginList = struct {
    first: ?PtrOrigin = null,
    rest: []const PtrOrigin = &.{},

    fn single(o: PtrOrigin) OriginList {
        return .{ .first = o };
    }

    fn isEmpty(self: OriginList) bool {
        return self.first == null;
    }

    fn count(self: OriginList) usize {
        return if (self.first == null) 0 else 1 + self.rest.len;
    }

    fn slice(self: OriginList, buf: *[MAX_ORIGINS]PtrOrigin) []const PtrOrigin {
        const f = self.first orelse return &.{};
        buf[0] = f;
        const n = @min(self.rest.len, MAX_ORIGINS - 1);
        @memcpy(buf[1 .. 1 + n], self.rest[0..n]);
        return buf[0 .. 1 + n];
    }

    fn contains(self: OriginList, o: PtrOrigin) bool {
        const f = self.first orelse return false;
        if (originEql(f, o)) return true;
        for (self.rest) |r| {
            if (originEql(r, o)) return true;
        }
        return false;
    }

    fn eql(a: OriginList, b: OriginList) bool {
        if (a.count() != b.count()) return false;
        const af = a.first orelse return true;
        if (!b.contains(af)) return false;
        for (a.rest) |ar| {
            if (!b.contains(ar)) return false;
        }
        return true;
    }

    fn fromSlice(arena: Allocator, items: []const PtrOrigin) Allocator.Error!OriginList {
        if (items.len == 0) return .{};
        var dedup: [MAX_ORIGINS]PtrOrigin = undefined;
        var len: usize = 0;
        for (items) |item| {
            var dup = false;
            for (dedup[0..len]) |ex| {
                if (originEql(ex, item)) {
                    dup = true;
                    break;
                }
            }
            if (!dup and len < MAX_ORIGINS) {
                dedup[len] = item;
                len += 1;
            }
        }
        if (len == 0) return .{};
        if (len == 1) return .{ .first = dedup[0] };
        return .{
            .first = dedup[0],
            .rest = try arena.dupe(PtrOrigin, dedup[1..len]),
        };
    }

    fn join(arena: Allocator, a: OriginList, b: OriginList) Allocator.Error!OriginList {
        if (a.isEmpty()) return b;
        if (b.isEmpty()) return a;
        if (a.eql(b)) return a;
        var buf: [MAX_ORIGINS]PtrOrigin = undefined;
        var len: usize = 0;
        var abuf: [MAX_ORIGINS]PtrOrigin = undefined;
        for (a.slice(&abuf)) |ao| {
            if (len < MAX_ORIGINS) {
                buf[len] = ao;
                len += 1;
            }
        }
        var bbuf: [MAX_ORIGINS]PtrOrigin = undefined;
        for (b.slice(&bbuf)) |bo| {
            var dup = false;
            for (buf[0..len]) |ex| {
                if (originEql(ex, bo)) {
                    dup = true;
                    break;
                }
            }
            if (!dup and len < MAX_ORIGINS) {
                buf[len] = bo;
                len += 1;
            }
        }
        if (len == 0) return .{};
        if (len == 1) return .{ .first = buf[0] };
        return .{
            .first = buf[0],
            .rest = try arena.dupe(PtrOrigin, buf[1..len]),
        };
    }
};

const AggPtrTarget = struct {
    field_path: MalFieldPath,
    targets: OriginList = .{},
    is_mal_bytes: bool,
    is_always_uninit: bool = false,
    is_invariant_field: bool = false,
    is_out_slice_buf_field: bool = false,

    fn eql(a: AggPtrTarget, b: AggPtrTarget) bool {
        return a.is_mal_bytes == b.is_mal_bytes and
            a.is_always_uninit == b.is_always_uninit and
            a.is_invariant_field == b.is_invariant_field and
            a.is_out_slice_buf_field == b.is_out_slice_buf_field and
            a.field_path.eql(b.field_path) and
            a.targets.eql(b.targets);
    }
};

const AllocSlot = struct {
    state: InitState,
    is_zest: bool,
    var_name: ?[:0]const u8,
    undef_loc: ?DbgLoc,
    ptr_targets: OriginList = .{},
    ptr_target_is_mal_bytes: bool = false,
    ptr_target_is_always_uninit: bool = false,
    ptr_target_is_invariant_field: bool = false,
    ptr_target_is_out_slice_buf_field: bool = false,
    ptr_target_is_untrusted_container: bool = false,
    mal_undef_paths: []const MalFieldPath = &.{},
    undef_paths: []const MalFieldPath = &.{},
    has_exact_field_undefs: bool = false,
    rls_finalized: bool = false,
    rls_field_mask: u8 = 0,
    rls_nonzero_len: bool = false,
    rls_uninit_buf: bool = false,
    field_ptr_targets: []const AggPtrTarget = &.{},
};

const PtrOrigin = struct {
    alloc_idx: u32,
    is_partial: bool,
    field_path: MalFieldPath = .{},
    has_untracked_offset: bool = false,

    fn effectiveFieldPath(self: PtrOrigin) MalFieldPath {
        return if (self.has_untracked_offset) self.field_path.appendWildcard() else self.field_path;
    }
};

fn originEql(ao: PtrOrigin, bo: PtrOrigin) bool {
    return ao.alloc_idx == bo.alloc_idx and ao.is_partial == bo.is_partial and
        ao.has_untracked_offset == bo.has_untracked_offset and ao.field_path.eql(bo.field_path);
}

const UndefKind = enum {
    defined,
    partial_undef,
    full_undef,
};

const StateVec = std.ArrayList(AllocSlot);

const ExitKind = enum {
    terminated,
    fallthrough,
};

const UninitChecker = struct {
    arena: Allocator,
    zcu: *Zcu,
    air: *const Air,
    anal_unit: InternPool.AnalUnit,
    cur_nav: InternPool.Nav.Index,
    cur_dbg: ?struct { line: u32, column: u32 } = null,
    cur_is_zest: bool,
    alloc_indices: std.AutoHashMapUnmanaged(Air.Inst.Index, u32) = .empty,
    ptr_origins: std.AutoHashMapUnmanaged(Air.Inst.Index, OriginList) = .empty,
    mal_bytes_ptrs: std.AutoHashMapUnmanaged(Air.Inst.Index, void) = .empty,
    always_uninit_ptrs: std.AutoHashMapUnmanaged(Air.Inst.Index, void) = .empty,
    out_slice_buf_field_ptrs: std.AutoHashMapUnmanaged(Air.Inst.Index, void) = .empty,
    invariant_field_ptrs: std.AutoHashMapUnmanaged(Air.Inst.Index, void) = .empty,
    arg_untrusted_containers: std.AutoHashMapUnmanaged(Air.Inst.Index, void) = .empty,
    mal_empty_aggs: std.AutoHashMapUnmanaged(Air.Inst.Index, []const MalFieldPath) = .empty,
    agg_ptr_targets: std.AutoHashMapUnmanaged(Air.Inst.Index, []const AggPtrTarget) = .empty,
    undef_values: std.AutoHashMapUnmanaged(Air.Inst.Index, UndefKind) = .empty,
    undef_field_paths: std.AutoHashMapUnmanaged(Air.Inst.Index, []const MalFieldPath) = .empty,
    block_joins: std.AutoHashMapUnmanaged(Air.Inst.Index, ?StateVec) = .empty,
    block_result_origins: std.AutoHashMapUnmanaged(Air.Inst.Index, OriginList) = .empty,
    block_result_mal_paths: std.AutoHashMapUnmanaged(Air.Inst.Index, []const MalFieldPath) = .empty,
    block_result_agg_ptr_targets: std.AutoHashMapUnmanaged(Air.Inst.Index, []const AggPtrTarget) = .empty,
    block_result_mal_bytes_ptr: std.AutoHashMapUnmanaged(Air.Inst.Index, bool) = .empty,
    block_result_always_uninit_ptr: std.AutoHashMapUnmanaged(Air.Inst.Index, bool) = .empty,
    block_result_invariant_field_ptr: std.AutoHashMapUnmanaged(Air.Inst.Index, bool) = .empty,
    block_result_out_slice_buf_field_ptr: std.AutoHashMapUnmanaged(Air.Inst.Index, bool) = .empty,
    block_result_undef: std.AutoHashMapUnmanaged(Air.Inst.Index, UndefKind) = .empty,
    block_result_undef_paths: std.AutoHashMapUnmanaged(Air.Inst.Index, []const MalFieldPath) = .empty,
    loop_repeats: std.AutoHashMapUnmanaged(Air.Inst.Index, ?StateVec) = .empty,

    fn prePopulateAllocs(self: *UninitChecker) Allocator.Error!StateVec {
        const tags = self.air.instructions.items(.tag);
        const ip = &self.zcu.intern_pool;
        var state: StateVec = .empty;
        for (tags, 0..) |tag, raw_idx| {
            switch (tag) {
                .alloc, .ret_ptr => {
                    const inst: Air.Inst.Index = @enumFromInt(raw_idx);
                    const slot_idx: u32 = @intCast(state.items.len);
                    try self.alloc_indices.put(self.arena, inst, slot_idx);
                    try state.append(self.arena, .{
                        .state = .init,
                        .is_zest = (tag == .ret_ptr) and self.cur_is_zest,
                        .var_name = null,
                        .undef_loc = null,
                    });
                },
                .arg => if (self.cur_is_zest) {
                    const inst: Air.Inst.Index = @enumFromInt(raw_idx);
                    const arg_ty = self.air.typeOfIndex(inst, ip);
                    if (typeMayContainUntrustedZestContainer(self.zcu, arg_ty, 0)) {
                        try self.arg_untrusted_containers.put(self.arena, inst, {});
                    }
                },
                else => {},
            }
        }
        return state;
    }

    fn currentLoc(self: *const UninitChecker) DbgLoc {
        return if (self.cur_dbg) |d| .{
            .nav = self.cur_nav,
            .line = d.line,
            .column = d.column,
            .has_dbg = true,
        } else .{
            .nav = self.cur_nav,
            .line = 0,
            .column = 0,
            .has_dbg = false,
        };
    }

    fn resolveLoc(self: *const UninitChecker, loc: DbgLoc) Zcu.LazySrcLoc {
        return @import("ZestCheck.zig").resolveLoc(self.zcu, loc);
    }

    fn cloneState(self: *UninitChecker, src: *const StateVec) Allocator.Error!StateVec {
        var copy: StateVec = .empty;
        try copy.appendSlice(self.arena, src.items);
        return copy;
    }

    fn malOriginMatches(slot: AllocSlot, origin: PtrOrigin) bool {
        if (slot.mal_undef_paths.len == 0) return false;
        const eff_path = origin.effectiveFieldPath();
        for (slot.mal_undef_paths) |mp| {
            if (mp.matchesPrefixWildcard(eff_path)) return true;
        }
        return false;
    }

    fn malPathsEql(a: []const MalFieldPath, b: []const MalFieldPath) bool {
        if (a.len != b.len) return false;
        for (a) |ap| {
            var found = false;
            for (b) |bp| {
                if (ap.eql(bp)) {
                    found = true;
                    break;
                }
            }
            if (!found) return false;
        }
        return true;
    }

    fn joinMalPaths(arena: Allocator, a: []const MalFieldPath, b: []const MalFieldPath) Allocator.Error![]const MalFieldPath {
        if (a.len == 0) return b;
        if (b.len == 0) return a;
        if (malPathsEql(a, b)) return a;
        var out: std.ArrayList(MalFieldPath) = .empty;
        try out.appendSlice(arena, a);
        for (b) |bp| {
            var dup = false;
            for (out.items) |ep| {
                if (ep.eql(bp)) {
                    dup = true;
                    break;
                }
            }
            if (!dup) try out.append(arena, bp);
        }
        return out.items;
    }

    fn aggPtrTargetsEql(a: []const AggPtrTarget, b: []const AggPtrTarget) bool {
        if (a.len != b.len) return false;
        for (a) |ap| {
            var found = false;
            for (b) |bp| {
                if (ap.eql(bp)) {
                    found = true;
                    break;
                }
            }
            if (!found) return false;
        }
        return true;
    }

    fn joinAggPtrTargets(arena: Allocator, a: []const AggPtrTarget, b: []const AggPtrTarget) Allocator.Error![]const AggPtrTarget {
        if (a.len == 0) return b;
        if (b.len == 0) return a;
        if (aggPtrTargetsEql(a, b)) return a;
        var out: std.ArrayList(AggPtrTarget) = .empty;
        try out.appendSlice(arena, a);
        for (b) |bp| {
            var dup = false;
            for (out.items) |ep| {
                if (ep.eql(bp)) {
                    dup = true;
                    break;
                }
            }
            if (!dup) try out.append(arena, bp);
        }
        return out.items;
    }

    fn joinSlot(
        arena: Allocator,
        a: AllocSlot,
        b: AllocSlot,
    ) Allocator.Error!AllocSlot {
        const state: InitState = if (a.state == b.state)
            a.state
        else if (a.state == .maybe_init or b.state == .maybe_init)
            .maybe_init
        else if (a.state == .init or b.state == .init)
            .maybe_init
        else
            .partial;
        const both_exact = (a.state == .init or a.has_exact_field_undefs) and
            (b.state == .init or b.has_exact_field_undefs) and
            a.state != .uninit and b.state != .uninit;
        const joined_undef_paths = if (both_exact)
            try joinMalPaths(arena, a.undef_paths, b.undef_paths)
        else
            &.{};
        const has_exact = both_exact and joined_undef_paths.len > 0;
        return .{
            .state = state,
            .is_zest = a.is_zest or b.is_zest,
            .var_name = a.var_name orelse b.var_name,
            .undef_loc = a.undef_loc orelse b.undef_loc,
            .ptr_targets = try OriginList.join(arena, a.ptr_targets, b.ptr_targets),
            .ptr_target_is_mal_bytes = a.ptr_target_is_mal_bytes or b.ptr_target_is_mal_bytes,
            .ptr_target_is_always_uninit = a.ptr_target_is_always_uninit or b.ptr_target_is_always_uninit,
            .ptr_target_is_invariant_field = a.ptr_target_is_invariant_field or b.ptr_target_is_invariant_field,
            .ptr_target_is_out_slice_buf_field = a.ptr_target_is_out_slice_buf_field or b.ptr_target_is_out_slice_buf_field,
            .ptr_target_is_untrusted_container = a.ptr_target_is_untrusted_container or b.ptr_target_is_untrusted_container,
            .mal_undef_paths = try joinMalPaths(arena, a.mal_undef_paths, b.mal_undef_paths),
            .undef_paths = joined_undef_paths,
            .has_exact_field_undefs = has_exact,
            .rls_finalized = a.rls_finalized or b.rls_finalized,
            .rls_field_mask = a.rls_field_mask | b.rls_field_mask,
            .rls_nonzero_len = a.rls_nonzero_len or b.rls_nonzero_len,
            .rls_uninit_buf = a.rls_uninit_buf or b.rls_uninit_buf,
            .field_ptr_targets = try joinAggPtrTargets(arena, a.field_ptr_targets, b.field_ptr_targets),
        };
    }

    fn joinInto(arena: Allocator, dst: *StateVec, src: *const StateVec) Allocator.Error!bool {
        var changed = false;
        const n = @min(dst.items.len, src.items.len);
        for (dst.items[0..n], src.items[0..n]) |*d, s| {
            const joined = try joinSlot(arena, d.*, s);
            if (joined.state != d.state or
                joined.ptr_target_is_mal_bytes != d.ptr_target_is_mal_bytes or
                joined.ptr_target_is_always_uninit != d.ptr_target_is_always_uninit or
                joined.ptr_target_is_invariant_field != d.ptr_target_is_invariant_field or
                joined.ptr_target_is_out_slice_buf_field != d.ptr_target_is_out_slice_buf_field or
                joined.ptr_target_is_untrusted_container != d.ptr_target_is_untrusted_container or
                joined.has_exact_field_undefs != d.has_exact_field_undefs or
                joined.rls_finalized != d.rls_finalized or
                joined.rls_field_mask != d.rls_field_mask or
                joined.rls_nonzero_len != d.rls_nonzero_len or
                joined.rls_uninit_buf != d.rls_uninit_buf or
                !malPathsEql(joined.mal_undef_paths, d.mal_undef_paths) or
                !malPathsEql(joined.undef_paths, d.undef_paths) or
                !aggPtrTargetsEql(joined.field_ptr_targets, d.field_ptr_targets) or
                !joined.ptr_targets.eql(d.ptr_targets))
            {
                changed = true;
            }
            d.* = joined;
        }
        return changed;
    }

    fn joinUndef(a: UndefKind, b: UndefKind) UndefKind {
        if (a == b) return a;
        if (a == .defined and b == .defined) return .defined;
        return .partial_undef;
    }

    fn getUndefFieldPaths(self: *UninitChecker, ref: Air.Inst.Ref) Allocator.Error![]const MalFieldPath {
        if (ref.toInterned()) |ip_idx| {
            var out: std.ArrayList(MalFieldPath) = .empty;
            try self.collectIpUndefFieldPaths(ip_idx, .{}, &out, 0);
            return out.items;
        }
        if (ref.toIndex()) |inst| {
            return self.undef_field_paths.get(inst) orelse &.{};
        }
        return &.{};
    }

    fn mergeBlockJoin(self: *UninitChecker, block_inst: Air.Inst.Index, state: *const StateVec, result_ref: Air.Inst.Ref) Allocator.Error!void {
        const slot = self.block_joins.getPtr(block_inst) orelse return;
        const res_mal = try self.getMalEmptyPaths(result_ref);
        const res_pts: []const AggPtrTarget = if (result_ref.toIndex()) |ri|
            (self.agg_ptr_targets.get(ri) orelse &.{})
        else
            &.{};
        const res_is_mal_ptr = if (result_ref.toIndex()) |ri| self.mal_bytes_ptrs.contains(ri) else false;
        const res_is_always_uninit_ptr = try self.isRefAlwaysUninitPtr(result_ref);
        const res_is_invariant_field_ptr = self.isRefInvariantFieldPtr(result_ref);
        const res_is_out_slice_buf_field_ptr = self.isRefOutSliceBufFieldPtr(result_ref);
        const res_undef = self.classifyRefUndef(result_ref);
        const res_undef_paths = try self.getUndefFieldPaths(result_ref);
        if (slot.*) |*existing| {
            if (self.block_result_origins.getPtr(block_inst)) |res_ptr| {
                res_ptr.* = try OriginList.join(self.arena, res_ptr.*, self.getOrigins(result_ref));
            }
            if (self.block_result_mal_paths.getPtr(block_inst)) |mal_ptr| {
                mal_ptr.* = try joinMalPaths(self.arena, mal_ptr.*, res_mal);
            }
            if (self.block_result_agg_ptr_targets.getPtr(block_inst)) |pts_ptr| {
                pts_ptr.* = try joinAggPtrTargets(self.arena, pts_ptr.*, res_pts);
            }
            if (self.block_result_mal_bytes_ptr.getPtr(block_inst)) |mbp| {
                mbp.* = mbp.* or res_is_mal_ptr;
            }
            if (self.block_result_always_uninit_ptr.getPtr(block_inst)) |aup| {
                aup.* = aup.* or res_is_always_uninit_ptr;
            }
            if (self.block_result_invariant_field_ptr.getPtr(block_inst)) |ifp| {
                ifp.* = ifp.* or res_is_invariant_field_ptr;
            }
            if (self.block_result_out_slice_buf_field_ptr.getPtr(block_inst)) |obfp| {
                obfp.* = obfp.* or res_is_out_slice_buf_field_ptr;
            }
            if (self.block_result_undef.getPtr(block_inst)) |undef_ptr| {
                undef_ptr.* = joinUndef(undef_ptr.*, res_undef);
            }
            if (self.block_result_undef_paths.getPtr(block_inst)) |up_ptr| {
                up_ptr.* = try joinMalPaths(self.arena, up_ptr.*, res_undef_paths);
            }
            _ = try joinInto(self.arena, existing, state);
        } else {
            slot.* = try self.cloneState(state);
            try self.block_result_origins.put(self.arena, block_inst, self.getOrigins(result_ref));
            try self.block_result_mal_paths.put(self.arena, block_inst, res_mal);
            try self.block_result_agg_ptr_targets.put(self.arena, block_inst, res_pts);
            try self.block_result_mal_bytes_ptr.put(self.arena, block_inst, res_is_mal_ptr);
            try self.block_result_always_uninit_ptr.put(self.arena, block_inst, res_is_always_uninit_ptr);
            try self.block_result_invariant_field_ptr.put(self.arena, block_inst, res_is_invariant_field_ptr);
            try self.block_result_out_slice_buf_field_ptr.put(self.arena, block_inst, res_is_out_slice_buf_field_ptr);
            try self.block_result_undef.put(self.arena, block_inst, res_undef);
            try self.block_result_undef_paths.put(self.arena, block_inst, res_undef_paths);
        }
    }

    fn mergeLoopRepeat(self: *UninitChecker, loop_inst: Air.Inst.Index, state: *const StateVec) Allocator.Error!void {
        const slot = self.loop_repeats.getPtr(loop_inst) orelse return;
        if (slot.*) |*existing| {
            _ = try joinInto(self.arena, existing, state);
        } else {
            slot.* = try self.cloneState(state);
        }
    }

    fn isPoisonOrNone(ty: Type) bool {
        const raw = ty.toIntern();
        return raw == .none or raw == .generic_poison_type or raw == .undef;
    }

    fn fqnMatchesPrefix(fqn: []const u8, prefix: []const u8) bool {
        return std.mem.startsWith(u8, fqn, prefix) or
            (fqn.len > prefix.len and blk: {
                if (std.mem.indexOf(u8, fqn, prefix)) |idx| {
                    break :blk idx > 0 and fqn[idx - 1] == '.';
                }
                break :blk false;
            });
    }

    fn isNonZestOpaqueCtxField(zcu: *Zcu, agg_ty: Type, field_idx: usize) bool {
        if (isPoisonOrNone(agg_ty)) return false;
        if (agg_ty.zigTypeTag(zcu) != .@"struct" or agg_ty.isTuple(zcu)) return false;
        const ip = &zcu.intern_pool;
        if (ip.indexToKey(agg_ty.toIntern()) != .struct_type) return false;
        const st = ip.loadStructType(agg_ty.toIntern());
        if (!st.want_layout) return false;
        const ns = agg_ty.getNamespace(zcu).unwrap() orelse return false;
        if (zcu.namespacePtr(ns).fileScope(zcu).isZest()) return false;
        const fts = st.field_types.get(ip);
        if (field_idx >= fts.len or fts[field_idx] == .none) return false;
        const fty: Type = .fromInterned(fts[field_idx]);
        if (isPoisonOrNone(fty)) return false;
        return fty.zigTypeTag(zcu) == .pointer and fty.childType(zcu).toIntern() == .anyopaque_type;
    }

    fn resolveOrigCalleeNav(zcu: *const Zcu, callee: Air.Inst.Ref) ?InternPool.Nav.Index {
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

    fn isStdModNav(zcu: *Zcu, nav: InternPool.Nav.Index) bool {
        return zcu.fileByIndex(zcu.navFileScopeIndex(nav)).mod == zcu.std_mod;
    }

    fn isStdZestStructType(zcu: *Zcu, ty: Type, prefix: []const u8) bool {
        if (isPoisonOrNone(ty)) return false;
        const ip = &zcu.intern_pool;
        if (ip.indexToKey(ty.toIntern()) != .struct_type) return false;
        const st = ip.loadStructType(ty.toIntern());
        if (!st.want_layout) return false;
        const ns = ty.getNamespace(zcu).unwrap() orelse return false;
        if (zcu.namespacePtr(ns).fileScope(zcu).mod != zcu.std_mod) return false;
        return fqnMatchesPrefix(st.fqn.toSlice(ip), prefix);
    }

    fn isOutSliceStructType(zcu: *Zcu, ty: Type) bool {
        return isStdZestStructType(zcu, ty, "zest.OutSlice(");
    }

    fn isBoundedArrayStructType(zcu: *Zcu, ty: Type) bool {
        return isStdZestStructType(zcu, ty, "zest.BoundedArray(");
    }

    fn typeMayContainUntrustedZestContainer(zcu: *Zcu, ty: Type, depth: u8) bool {
        if (depth >= 8) return false;
        if (isPoisonOrNone(ty)) return false;
        const raw = ty.toIntern();
        return switch (ty.zigTypeTag(zcu)) {
            .pointer => typeMayContainUntrustedZestContainer(zcu, ty.childType(zcu), depth + 1),
            .optional => typeMayContainUntrustedZestContainer(zcu, ty.optionalChild(zcu), depth + 1),
            .error_union => typeMayContainUntrustedZestContainer(zcu, ty.errorUnionPayload(zcu), depth + 1),
            .array => typeMayContainUntrustedZestContainer(zcu, ty.childType(zcu), depth + 1),
            .@"struct" => blk: {
                if (isBoundedArrayStructType(zcu, ty) or isOutSliceStructType(zcu, ty)) break :blk true;
                const ip = &zcu.intern_pool;
                if (ty.isTuple(zcu)) {
                    const tuple = ip.indexToKey(raw).tuple_type;
                    for (tuple.types.get(ip)) |fty_ip| {
                        if (typeMayContainUntrustedZestContainer(zcu, .fromInterned(fty_ip), depth + 1)) break :blk true;
                    }
                    break :blk false;
                }
                if (ip.indexToKey(raw) != .struct_type) break :blk false;
                const st = ip.loadStructType(raw);
                if (!st.want_layout) break :blk false;
                for (st.field_types.get(ip)) |fty_ip| {
                    if (fty_ip == .none) continue;
                    if (typeMayContainUntrustedZestContainer(zcu, .fromInterned(fty_ip), depth + 1)) break :blk true;
                }
                break :blk false;
            },
            .@"union" => blk: {
                const ip = &zcu.intern_pool;
                if (ip.indexToKey(raw) != .union_type) break :blk false;
                const un = ip.loadUnionType(raw);
                if (!un.want_layout) break :blk false;
                for (un.field_types.get(ip)) |fty_ip| {
                    if (fty_ip == .none) continue;
                    if (typeMayContainUntrustedZestContainer(zcu, .fromInterned(fty_ip), depth + 1)) break :blk true;
                }
                break :blk false;
            },
            else => false,
        };
    }

    fn collectTypeZestContainerPaths(
        self: *UninitChecker,
        ty: Type,
        prefix: MalFieldPath,
        ba_out: *std.ArrayList(MalFieldPath),
        out_slice_buf_out: ?*std.ArrayList(MalFieldPath),
        depth: u8,
    ) Allocator.Error!void {
        if (depth >= 8) return;
        if (isPoisonOrNone(ty)) return;
        const raw = ty.toIntern();
        switch (ty.zigTypeTag(self.zcu)) {
            .optional => try self.collectTypeZestContainerPaths(ty.optionalChild(self.zcu), prefix, ba_out, out_slice_buf_out, depth + 1),
            .error_union => try self.collectTypeZestContainerPaths(ty.errorUnionPayload(self.zcu), prefix, ba_out, out_slice_buf_out, depth + 1),
            .array => try self.collectTypeZestContainerPaths(ty.childType(self.zcu), prefix.appendWildcard(), ba_out, out_slice_buf_out, depth + 1),
            .@"struct" => {
                if (isBoundedArrayStructType(self.zcu, ty)) {
                    try ba_out.append(self.arena, prefix);
                    return;
                }
                if (out_slice_buf_out) |os_out| {
                    if (isOutSliceStructType(self.zcu, ty)) {
                        if (structFieldIndexByName(self.zcu, ty, "buf")) |buf_idx| {
                            try os_out.append(self.arena, prefix.appendField(buf_idx));
                        }
                        return;
                    }
                }
                const ip = &self.zcu.intern_pool;
                if (ty.isTuple(self.zcu)) {
                    const tuple = ip.indexToKey(raw).tuple_type;
                    for (tuple.types.get(ip), 0..) |fty_ip, i| {
                        try self.collectTypeZestContainerPaths(.fromInterned(fty_ip), prefix.appendField(i), ba_out, out_slice_buf_out, depth + 1);
                    }
                    return;
                }
                if (ip.indexToKey(raw) != .struct_type) return;
                const st = ip.loadStructType(raw);
                if (!st.want_layout) return;
                for (st.field_types.get(ip), 0..) |fty_ip, i| {
                    if (fty_ip == .none) continue;
                    try self.collectTypeZestContainerPaths(.fromInterned(fty_ip), prefix.appendField(i), ba_out, out_slice_buf_out, depth + 1);
                }
            },
            .@"union" => {
                const ip = &self.zcu.intern_pool;
                if (ip.indexToKey(raw) != .union_type) return;
                const un = ip.loadUnionType(raw);
                if (!un.want_layout) return;
                for (un.field_types.get(ip), 0..) |fty_ip, i| {
                    if (fty_ip == .none) continue;
                    try self.collectTypeZestContainerPaths(.fromInterned(fty_ip), prefix.appendField(i), ba_out, out_slice_buf_out, depth + 1);
                }
            },
            else => {},
        }
    }

    fn structFieldIndexByName(zcu: *Zcu, struct_ty: Type, target_name: []const u8) ?usize {
        if (struct_ty.zigTypeTag(zcu) != .@"struct" or struct_ty.isTuple(zcu)) return null;
        const ip = &zcu.intern_pool;
        const n = struct_ty.structFieldCount(zcu);
        for (0..n) |i| {
            const name_nts = struct_ty.structFieldName(i, zcu).unwrap() orelse continue;
            if (std.mem.eql(u8, name_nts.toSlice(ip), target_name)) return i;
        }
        return null;
    }

    fn isStdMemDoNotOptimizeAway(zcu: *Zcu, callee: Air.Inst.Ref) bool {
        const nav = resolveOrigCalleeNav(zcu, callee) orelse return false;
        if (!isStdModNav(zcu, nav)) return false;
        const ip = &zcu.intern_pool;
        return std.mem.eql(u8, ip.getNav(nav).name.toSlice(ip), "doNotOptimizeAway");
    }

    fn navFqnHasStructPrefixAndSuffix(zcu: *const Zcu, nav: InternPool.Nav.Index, prefix: []const u8, suffix: []const u8) bool {
        const ip = &zcu.intern_pool;
        const fqn = ip.getNav(nav).fqn.toSlice(ip);
        return fqnMatchesPrefix(fqn, prefix) and std.mem.endsWith(u8, fqn, suffix);
    }

    fn isOutSliceInitCall(zcu: *Zcu, callee: Air.Inst.Ref, args: []const Air.Inst.Ref, ret_ty: Type) bool {
        if (args.len < 1) return false;
        const nav = resolveOrigCalleeNav(zcu, callee) orelse return false;
        if (!isStdModNav(zcu, nav)) return false;
        return navFqnHasStructPrefixAndSuffix(zcu, nav, "zest.OutSlice(", ").init") and
            isOutSliceStructType(zcu, ret_ty);
    }

    fn isBoundedArrayShrinkCall(zcu: *Zcu, callee: Air.Inst.Ref) bool {
        const nav = resolveOrigCalleeNav(zcu, callee) orelse return false;
        if (!isStdModNav(zcu, nav)) return false;
        return navFqnHasStructPrefixAndSuffix(zcu, nav, "zest.BoundedArray(", ").pop") or
            navFqnHasStructPrefixAndSuffix(zcu, nav, "zest.BoundedArray(", ").orderedRemove") or
            navFqnHasStructPrefixAndSuffix(zcu, nav, "zest.BoundedArray(", ").swapRemove") or
            navFqnHasStructPrefixAndSuffix(zcu, nav, "zest.BoundedArray(", ").clear");
    }

    fn isInvariantContainerField(zcu: *Zcu, agg_ty: Type, field_idx: usize) bool {
        if (agg_ty.zigTypeTag(zcu) != .@"struct" or agg_ty.isTuple(zcu)) return false;
        if (field_idx >= agg_ty.structFieldCount(zcu)) return false;
        const ip = &zcu.intern_pool;
        const fname = (agg_ty.structFieldName(field_idx, zcu).unwrap() orelse return false).toSlice(ip);
        if (isOutSliceStructType(zcu, agg_ty)) {
            return std.mem.eql(u8, fname, "buf") or std.mem.eql(u8, fname, "pos");
        }
        if (isBoundedArrayStructType(zcu, agg_ty)) {
            return std.mem.eql(u8, fname, "len");
        }
        return false;
    }

    fn isMultiArrayListStructType(zcu: *Zcu, ty: Type) bool {
        return isStdZestStructType(zcu, ty, "multi_array_list.MultiArrayList(");
    }

    fn isMultiArrayListEmptyFieldHeader(zcu: *Zcu, agg_ty: Type, field_idx: usize, elem_len: usize) bool {
        const is_mal = isMultiArrayListStructType(zcu, agg_ty);
        const is_ba = !is_mal and isBoundedArrayStructType(zcu, agg_ty);
        if (!is_mal and !is_ba) return false;
        const ip = &zcu.intern_pool;
        const n = agg_ty.structFieldCount(zcu);
        if (field_idx >= n or elem_len < n) return false;
        const fname = (agg_ty.structFieldName(field_idx, zcu).unwrap() orelse return false).toSlice(ip);
        if (is_ba) return std.mem.eql(u8, fname, "buffer");
        const fqn = ip.loadStructType(agg_ty.toIntern()).fqn.toSlice(ip);
        const expected = if (std.mem.endsWith(u8, fqn, ").Slice")) "ptrs" else "bytes";
        return std.mem.eql(u8, fname, expected);
    }

    fn isIpZeroInt(zcu: *const Zcu, idx: InternPool.Index) bool {
        const ip = &zcu.intern_pool;
        if (ip.isUndef(idx) or ip.indexToKey(idx) != .int) return false;
        return Value.fromInterned(idx).getUnsignedInt(zcu) == 0;
    }

    fn isMultiArrayListEmptyElem(zcu: *Zcu, agg_ty: Type, field_idx: usize, comptime ElemT: type, elems: []const ElemT) bool {
        if (!isMultiArrayListEmptyFieldHeader(zcu, agg_ty, field_idx, elems.len)) return false;
        const is_ba = isBoundedArrayStructType(zcu, agg_ty);
        const ip = &zcu.intern_pool;
        const n = agg_ty.structFieldCount(zcu);
        var len_zero = false;
        var cap_zero = false;
        for (0..n) |i| {
            const name_nts = agg_ty.structFieldName(i, zcu).unwrap() orelse continue;
            const name = name_nts.toSlice(ip);
            const ip_idx: InternPool.Index = if (ElemT == InternPool.Index)
                elems[i]
            else
                (elems[i].toInterned() orelse continue);
            if (std.mem.eql(u8, name, "len")) len_zero = isIpZeroInt(zcu, ip_idx);
            if (std.mem.eql(u8, name, "capacity")) cap_zero = isIpZeroInt(zcu, ip_idx);
        }
        return if (is_ba) len_zero else (len_zero and cap_zero);
    }

    fn classifyIpUndef(zcu: *Zcu, idx: InternPool.Index) UndefKind {
        const ip = &zcu.intern_pool;
        if (ip.isUndef(idx)) return .full_undef;
        return switch (ip.indexToKey(idx)) {
            .aggregate => |agg| switch (agg.storage) {
                .bytes => .defined,
                .repeated_elem => |elem| classifyIpUndef(zcu, elem),
                .elems => |elems| {
                    const agg_ty: Type = .fromInterned(agg.ty);
                    var any_undef = false;
                    var all_full_undef = elems.len > 0;
                    for (elems, 0..) |elem, i| {
                        const kind = classifyIpUndef(zcu, elem);
                        if (kind != .defined) {
                            if ((kind == .full_undef and isNonZestOpaqueCtxField(zcu, agg_ty, i)) or
                                ((kind == .full_undef or isBoundedArrayStructType(zcu, agg_ty)) and
                                    isMultiArrayListEmptyElem(zcu, agg_ty, i, InternPool.Index, elems)))
                            {
                                all_full_undef = false;
                                continue;
                            }
                            any_undef = true;
                        }
                        if (kind != .full_undef) all_full_undef = false;
                    }
                    if (!any_undef) return .defined;
                    return if (all_full_undef) .full_undef else .partial_undef;
                },
            },
            .un => |un| {
                if (un.tag != .none and classifyIpUndef(zcu, un.val) != .defined) {
                    return .partial_undef;
                }
                return .defined;
            },
            .opt => |opt| if (opt.val != .none) classifyIpUndef(zcu, opt.val) else .defined,
            .error_union => |eu| switch (eu.val) {
                .payload => |p| classifyIpUndef(zcu, p),
                .err_name => .defined,
            },
            else => .defined,
        };
    }

    fn classifyRefUndef(self: *const UninitChecker, ref: Air.Inst.Ref) UndefKind {
        if (ref.toInterned()) |ip_idx| {
            return classifyIpUndef(self.zcu, ip_idx);
        }
        if (ref.toIndex()) |inst| {
            return self.undef_values.get(inst) orelse .defined;
        }
        return .defined;
    }

    fn checkValueDefined(self: *const UninitChecker, ref: Air.Inst.Ref, report_errors: bool) Zcu.SemaError!void {
        if (!report_errors or !self.cur_is_zest) return;
        if (self.classifyRefUndef(ref) == .defined) return;
        const read_src = self.resolveLoc(self.currentLoc());
        if (ref.toIndex()) |inst| {
            if (self.mal_bytes_ptrs.contains(inst) or self.always_uninit_ptrs.contains(inst)) {
                return reportError(
                    self.zcu,
                    self.anal_unit,
                    read_src,
                    null,
                    "zest.uninit.read: read of uninitialized buffer on empty container",
                    .{},
                );
            }
        }
        return reportError(
            self.zcu,
            self.anal_unit,
            read_src,
            null,
            "zest.uninit.read: read of undefined value",
            .{},
        );
    }

    fn collectIpUndefFieldPaths(
        self: *UninitChecker,
        idx: InternPool.Index,
        prefix: MalFieldPath,
        out: *std.ArrayList(MalFieldPath),
        depth: u8,
    ) Allocator.Error!void {
        if (depth >= 32) return;
        const ip = &self.zcu.intern_pool;
        if (ip.isUndef(idx)) {
            try out.append(self.arena, prefix);
            return;
        }
        switch (ip.indexToKey(idx)) {
            .aggregate => |agg| switch (agg.storage) {
                .bytes => {},
                .repeated_elem => |elem| {
                    try self.collectIpUndefFieldPaths(elem, prefix.appendWildcard(), out, depth + 1);
                },
                .elems => |elems| {
                    const agg_ty: Type = .fromInterned(agg.ty);
                    for (elems, 0..) |elem, i| {
                        const kind = classifyIpUndef(self.zcu, elem);
                        if (kind != .defined) {
                            if (kind == .full_undef and isNonZestOpaqueCtxField(self.zcu, agg_ty, i)) continue;
                            if ((kind == .full_undef or isBoundedArrayStructType(self.zcu, agg_ty)) and
                                isMultiArrayListEmptyElem(self.zcu, agg_ty, i, InternPool.Index, elems))
                            {
                                continue;
                            }
                            try self.collectIpUndefFieldPaths(elem, prefix.appendField(i), out, depth + 1);
                        }
                    }
                },
            },
            .un => |un| {
                if (un.tag != .none) {
                    const union_ty: Type = .fromInterned(un.ty);
                    if (union_ty.unionTagFieldIndex(.fromInterned(un.tag), self.zcu)) |fidx| {
                        try self.collectIpUndefFieldPaths(un.val, prefix.appendField(fidx), out, depth + 1);
                    }
                }
            },
            .opt => |opt| {
                if (opt.val != .none) try self.collectIpUndefFieldPaths(opt.val, prefix, out, depth + 1);
            },
            .error_union => |eu| switch (eu.val) {
                .payload => |p| try self.collectIpUndefFieldPaths(p, prefix, out, depth + 1),
                .err_name => {},
            },
            else => {},
        }
    }

    fn collectIpMalEmptyPaths(
        self: *UninitChecker,
        idx: InternPool.Index,
        prefix: MalFieldPath,
        out: *std.ArrayList(MalFieldPath),
        depth: u8,
    ) Allocator.Error!void {
        if (depth >= 32) return;
        const ip = &self.zcu.intern_pool;
        if (ip.isUndef(idx)) return;
        switch (ip.indexToKey(idx)) {
            .aggregate => |agg| switch (agg.storage) {
                .elems => |elems| {
                    const agg_ty: Type = .fromInterned(agg.ty);
                    var found_empty_header = false;
                    for (elems, 0..) |elem, i| {
                        const elem_undef = classifyIpUndef(self.zcu, elem);
                        if (elem_undef != .defined and
                            (elem_undef == .full_undef or isBoundedArrayStructType(self.zcu, agg_ty)) and
                            isMultiArrayListEmptyElem(self.zcu, agg_ty, i, InternPool.Index, elems))
                        {
                            try out.append(self.arena, prefix);
                            found_empty_header = true;
                            break;
                        }
                    }
                    if (!found_empty_header) {
                        for (elems, 0..) |elem, i| {
                            try self.collectIpMalEmptyPaths(elem, prefix.appendField(i), out, depth + 1);
                        }
                    }
                },
                .repeated_elem => |elem| {
                    const agg_ty: Type = .fromInterned(agg.ty);
                    const len = @as(usize, @intCast(agg_ty.arrayLen(self.zcu)));
                    var sub_out: std.ArrayList(MalFieldPath) = .empty;
                    try self.collectIpMalEmptyPaths(elem, .{}, &sub_out, depth + 1);
                    if (sub_out.items.len > 0) {
                        if (len <= 16) {
                            for (0..len) |i| {
                                for (sub_out.items) |sub| {
                                    try out.append(self.arena, prefix.appendField(i).concat(sub));
                                }
                            }
                        } else {
                            for (sub_out.items) |sub| {
                                try out.append(self.arena, prefix.appendWildcard().concat(sub));
                            }
                        }
                    }
                },
                else => {},
            },
            .un => |un| {
                if (un.tag != .none) {
                    const union_ty: Type = .fromInterned(un.ty);
                    if (union_ty.unionTagFieldIndex(.fromInterned(un.tag), self.zcu)) |fidx| {
                        try self.collectIpMalEmptyPaths(un.val, prefix.appendField(fidx), out, depth + 1);
                    }
                }
            },
            .opt => |opt| {
                if (opt.val != .none) try self.collectIpMalEmptyPaths(opt.val, prefix, out, depth + 1);
            },
            .error_union => |eu| switch (eu.val) {
                .payload => |p| try self.collectIpMalEmptyPaths(p, prefix, out, depth + 1),
                .err_name => {},
            },
            else => {},
        }
    }

    fn appendSlicePrefixFromVal(
        self: *UninitChecker,
        val_idx: InternPool.Index,
        ptr_ty: Type,
        byte_offset: u64,
        slice_len: ?u64,
        out: *std.ArrayList(MalFieldPath),
        depth: u8,
    ) Allocator.Error!void {
        const val_ty = Value.fromInterned(val_idx).typeOf(self.zcu);
        var raw_paths: std.ArrayList(MalFieldPath) = .empty;
        try self.collectIpMalEmptyPaths(val_idx, .{}, &raw_paths, depth + 1);
        if (raw_paths.items.len == 0) return;

        var cur_ty = val_ty;
        var rem_off = byte_offset;
        var base_path: MalFieldPath = .{};
        const is_slice_view = slice_len != null;
        const ptr_is_one = ptr_ty.zigTypeTag(self.zcu) == .pointer and ptr_ty.ptrSize(self.zcu) == .one;
        const target_elem_ty: ?Type = if (slice_len != null and ptr_ty.zigTypeTag(self.zcu) == .pointer)
            ptr_ty.childType(self.zcu)
        else if (ptr_is_one and ptr_ty.childType(self.zcu).zigTypeTag(self.zcu) == .array)
            ptr_ty.childType(self.zcu).childType(self.zcu)
        else
            null;

        var steps: usize = 0;
        while (steps < 16) : (steps += 1) {
            if (!is_slice_view and ptr_is_one and rem_off == 0 and
                cur_ty.toIntern() == ptr_ty.childType(self.zcu).toIntern())
            {
                for (raw_paths.items) |mp| {
                    if (mp.stripExactPrefix(base_path)) |sub| {
                        try out.append(self.arena, sub);
                    } else if (base_path.truncated and base_path.hasExactPrefix(mp)) {
                        try out.append(self.arena, .{ .truncated = true });
                    }
                }
                return;
            }
            switch (cur_ty.zigTypeTag(self.zcu)) {
                .array => {
                    const elem_ty = cur_ty.childType(self.zcu);
                    const arr_len = cur_ty.arrayLen(self.zcu);
                    const at_slice_dim = if (target_elem_ty) |te| blk: {
                        if (elem_ty.toIntern() != te.toIntern()) break :blk false;
                        // Avoid matching *const [N]T when pointing directly to [N]T (e.g. &empty_2d[1] when rem_off==0 handled above,
                        // or &arr[0] cast to *const [N]T where N == arr_len).
                        if (!is_slice_view and ptr_is_one and cur_ty.toIntern() == ptr_ty.childType(self.zcu).toIntern()) {
                            break :blk false;
                        }
                        break :blk true;
                    } else false;

                    const stride: u64 = if (rem_off > 0 and !elem_ty.comptimeOnly(self.zcu) and elem_ty.hasRuntimeBits(self.zcu))
                        elem_ty.abiSize(self.zcu)
                    else
                        0;

                    if (at_slice_dim) {
                        if (rem_off > 0 and stride == 0) break;
                        const start_idx: u64 = if (rem_off > 0) rem_off / stride else 0;
                        const in_elem_off: u64 = if (rem_off > 0) rem_off % stride else 0;
                        if (in_elem_off != 0) break;
                        const vlen: u64 = slice_len orelse ptr_ty.childType(self.zcu).arrayLen(self.zcu);
                        for (raw_paths.items) |mp| {
                            if (mp.stripExactPrefix(base_path)) |sub| {
                                if (sub.len == 0) {
                                    try out.append(self.arena, sub);
                                } else if (sub.elems[0] == WILD_ELEM) {
                                    try out.append(self.arena, sub);
                                } else if (sub.elems[0] >= start_idx and sub.elems[0] < start_idx +| vlen) {
                                    var shifted = sub;
                                    shifted.elems[0] -= @intCast(start_idx);
                                    try out.append(self.arena, shifted);
                                }
                            }
                        }
                        return;
                    }

                    if (rem_off > 0 and stride == 0) break;
                    const idx: u64 = if (rem_off > 0) rem_off / stride else 0;
                    if (idx >= arr_len) break;
                    if (rem_off > 0) rem_off = rem_off % stride;
                    base_path = base_path.appendField(@intCast(idx));
                    cur_ty = elem_ty;
                },
                .@"struct" => {
                    if (rem_off == 0) {
                        if (is_slice_view or (ptr_is_one and ptr_ty.childType(self.zcu).zigTypeTag(self.zcu) == .array)) {
                            const vlen: u64 = slice_len orelse ptr_ty.childType(self.zcu).arrayLen(self.zcu);
                            const pfx = if (vlen == 1) MalFieldPath.appendField(.{}, 0) else MalFieldPath.appendWildcard(.{});
                            for (raw_paths.items) |mp| {
                                if (mp.stripExactPrefix(base_path)) |sub| {
                                    try out.append(self.arena, pfx.concat(sub));
                                }
                            }
                            return;
                        }
                        break;
                    }
                    if (cur_ty.containerLayout(self.zcu) != .@"extern" or cur_ty.isTuple(self.zcu)) break;
                    const n = cur_ty.structFieldCount(self.zcu);
                    var advanced = false;
                    for (0..n) |fi| {
                        const foff = cur_ty.structFieldOffset(fi, self.zcu);
                        const fty = cur_ty.fieldType(fi, self.zcu);
                        const fsz: u64 = if (!fty.comptimeOnly(self.zcu) and fty.hasRuntimeBits(self.zcu)) fty.abiSize(self.zcu) else 0;
                        if (fsz > 0 and rem_off >= foff and rem_off < foff + fsz) {
                            rem_off -= foff;
                            base_path = base_path.appendField(fi);
                            cur_ty = fty;
                            advanced = true;
                            break;
                        }
                    }
                    if (!advanced) break;
                },
                else => {
                    if (rem_off == 0 and (is_slice_view or (ptr_is_one and ptr_ty.childType(self.zcu).zigTypeTag(self.zcu) == .array))) {
                        const vlen: u64 = slice_len orelse ptr_ty.childType(self.zcu).arrayLen(self.zcu);
                        const pfx = if (vlen == 1) MalFieldPath.appendField(.{}, 0) else MalFieldPath.appendWildcard(.{});
                        for (raw_paths.items) |mp| {
                            if (mp.stripExactPrefix(base_path)) |sub| {
                                try out.append(self.arena, pfx.concat(sub));
                            }
                        }
                        return;
                    }
                    break;
                },
            }
        }

        // Fallback if layout resolution could not step offset
        if (byte_offset == 0) {
            try out.appendSlice(self.arena, raw_paths.items);
        }
    }

    fn collectIpPtrMalEmptyPaths(
        self: *UninitChecker,
        ptr_idx: InternPool.Index,
        slice_len: ?u64,
        out: *std.ArrayList(MalFieldPath),
        depth: u8,
    ) Allocator.Error!void {
        if (depth >= 32) return;
        const ip = &self.zcu.intern_pool;
        if (ip.isUndef(ptr_idx)) return;
        switch (ip.indexToKey(ptr_idx)) {
            .slice => |sl| {
                const len_opt: ?u64 = if (!ip.isUndef(sl.len) and ip.indexToKey(sl.len) == .int)
                    Value.fromInterned(sl.len).getUnsignedInt(self.zcu)
                else
                    null;
                try self.collectIpPtrMalEmptyPaths(sl.ptr, len_opt, out, depth + 1);
            },
            .ptr => |ptr| {
                const ptr_ty: Type = .fromInterned(ptr.ty);
                switch (ptr.base_addr) {
                    .uav => |uav| try self.appendSlicePrefixFromVal(uav.val, ptr_ty, ptr.byte_offset, slice_len, out, depth),
                    .nav => |nav| {
                        const nav_obj = ip.getNav(nav);
                        if (nav_obj.resolved) |r| {
                            if (r.@"const" and r.value != .none) {
                                try self.appendSlicePrefixFromVal(r.value, ptr_ty, ptr.byte_offset, slice_len, out, depth);
                            }
                        }
                    },
                    .comptime_field => |val| try self.appendSlicePrefixFromVal(val, ptr_ty, ptr.byte_offset, slice_len, out, depth),
                    .eu_payload, .opt_payload => |base| try self.collectIpPtrMalEmptyPaths(base, slice_len, out, depth + 1),
                    .field => |f| {
                        var sub_out: std.ArrayList(MalFieldPath) = .empty;
                        try self.collectIpPtrMalEmptyPaths(f.base, null, &sub_out, depth + 1);
                        const base_ty = Value.fromInterned(f.base).typeOf(self.zcu);
                        const is_header_field = !isPoisonOrNone(base_ty) and
                            base_ty.zigTypeTag(self.zcu) == .pointer and blk: {
                            const agg_ty = base_ty.childType(self.zcu);
                            if (isPoisonOrNone(agg_ty) or agg_ty.zigTypeTag(self.zcu) != .@"struct" or agg_ty.isTuple(self.zcu)) {
                                break :blk false;
                            }
                            break :blk isMultiArrayListEmptyFieldHeader(self.zcu, agg_ty, @intCast(f.index), agg_ty.structFieldCount(self.zcu));
                        };
                        const prefix = MalFieldPath.appendField(.{}, @intCast(f.index));
                        for (sub_out.items) |mp| {
                            if (mp.len == 0 and is_header_field) {
                                try out.append(self.arena, .{ .truncated = mp.truncated });
                            } else if (mp.stripExactPrefix(prefix)) |sub| {
                                try out.append(self.arena, sub);
                            }
                        }
                    },
                    .arr_elem => |e| {
                        var sub_out: std.ArrayList(MalFieldPath) = .empty;
                        try self.collectIpPtrMalEmptyPaths(e.base, null, &sub_out, depth + 1);
                        const base_ty = Value.fromInterned(e.base).typeOf(self.zcu);
                        const base_is_non_array = base_ty.zigTypeTag(self.zcu) == .pointer and
                            base_ty.ptrSize(self.zcu) == .one and
                            base_ty.childType(self.zcu).zigTypeTag(self.zcu) != .array;
                        if (base_is_non_array) {
                            const pfx = if (slice_len == 1 or (ptr_ty.zigTypeTag(self.zcu) == .pointer and
                                ptr_ty.ptrSize(self.zcu) == .one and
                                ptr_ty.childType(self.zcu).zigTypeTag(self.zcu) == .array and
                                ptr_ty.childType(self.zcu).arrayLen(self.zcu) == 1))
                                MalFieldPath.appendField(.{}, 0)
                            else
                                MalFieldPath.appendWildcard(.{});
                            for (sub_out.items) |mp| {
                                try out.append(self.arena, pfx.concat(mp));
                            }
                            return;
                        }
                        const view_len: ?u64 = blk: {
                            if (slice_len) |sl| break :blk sl;
                            if (ptr_ty.zigTypeTag(self.zcu) == .pointer and ptr_ty.ptrSize(self.zcu) == .one) {
                                const ptr_child = ptr_ty.childType(self.zcu);
                                if (ptr_child.zigTypeTag(self.zcu) == .array and base_ty.zigTypeTag(self.zcu) == .pointer) {
                                    const base_elem_ty = if (base_ty.ptrSize(self.zcu) == .one and
                                        base_ty.childType(self.zcu).zigTypeTag(self.zcu) == .array)
                                        base_ty.childType(self.zcu).childType(self.zcu)
                                    else
                                        base_ty.childType(self.zcu);
                                    if (ptr_child.toIntern() != base_elem_ty.toIntern() and
                                        ptr_child.childType(self.zcu).toIntern() == base_elem_ty.toIntern())
                                    {
                                        break :blk ptr_child.arrayLen(self.zcu);
                                    }
                                }
                            }
                            break :blk null;
                        };
                        if (view_len) |vlen| {
                            for (sub_out.items) |mp| {
                                if (mp.len > 0) {
                                    if (mp.elems[0] == WILD_ELEM) {
                                        try out.append(self.arena, mp);
                                    } else if (mp.elems[0] >= e.index and mp.elems[0] < e.index +| vlen) {
                                        var shifted = mp;
                                        shifted.elems[0] -= @intCast(e.index);
                                        try out.append(self.arena, shifted);
                                    }
                                }
                            }
                        } else {
                            for (sub_out.items) |mp| {
                                if (mp.len > 0 and (mp.elems[0] == e.index or mp.elems[0] == WILD_ELEM)) {
                                    var stripped: MalFieldPath = .{ .len = mp.len - 1, .truncated = mp.truncated };
                                    for (0..stripped.len) |i| {
                                        stripped.elems[i] = mp.elems[i + 1];
                                    }
                                    try out.append(self.arena, stripped);
                                }
                            }
                        }
                    },
                    else => {},
                }
            },
            else => {},
        }
    }

    fn getMalEmptyPaths(self: *UninitChecker, ref: Air.Inst.Ref) Allocator.Error![]const MalFieldPath {
        if (ref.toInterned()) |ip_idx| {
            var out: std.ArrayList(MalFieldPath) = .empty;
            try self.collectIpMalEmptyPaths(ip_idx, .{}, &out, 0);
            return out.items;
        }
        if (ref.toIndex()) |inst| {
            return self.mal_empty_aggs.get(inst) orelse &.{};
        }
        return &.{};
    }

    fn getPtrMalEmptyPaths(self: *UninitChecker, ptr_ref: Air.Inst.Ref) Allocator.Error![]const MalFieldPath {
        if (ptr_ref.toInterned()) |ip_idx| {
            var out: std.ArrayList(MalFieldPath) = .empty;
            try self.collectIpPtrMalEmptyPaths(ip_idx, null, &out, 0);
            return out.items;
        }
        if (ptr_ref.toIndex()) |inst| {
            return self.mal_empty_aggs.get(inst) orelse &.{};
        }
        return &.{};
    }

    fn stripMalPathsAtElem(
        self: *UninitChecker,
        paths: []const MalFieldPath,
        idx_const: ?u64,
    ) Allocator.Error![]const MalFieldPath {
        if (paths.len == 0) return &.{};
        var rem: std.ArrayList(MalFieldPath) = .empty;
        for (paths) |mp| {
            if (mp.len == 0) {
                if (mp.truncated) try rem.append(self.arena, mp);
            } else if (idx_const) |iv| {
                if (iv < WILD_ELEM) {
                    const prefix = MalFieldPath.appendField(.{}, @intCast(iv));
                    if (mp.stripPrefixWildcard(prefix)) |sub| {
                        try rem.append(self.arena, sub);
                    }
                }
            } else {
                var sub: MalFieldPath = .{ .len = mp.len - 1, .truncated = mp.truncated };
                for (0..sub.len) |i| {
                    sub.elems[i] = mp.elems[i + 1];
                }
                try rem.append(self.arena, sub);
            }
        }
        return rem.items;
    }

    fn isPtrToNonArray(self: *const UninitChecker, ty: Type) bool {
        if (ty.zigTypeTag(self.zcu) != .pointer) return false;
        if (ty.ptrSize(self.zcu) != .one) return false;
        return ty.childType(self.zcu).zigTypeTag(self.zcu) != .array;
    }

    fn getMemcpySrcMalPaths(
        self: *UninitChecker,
        state: *const StateVec,
        ref: Air.Inst.Ref,
        dst_has_offset: bool,
    ) Allocator.Error![]const MalFieldPath {
        var out: std.ArrayList(MalFieldPath) = .empty;
        var obuf: [MAX_ORIGINS]PtrOrigin = undefined;
        for (self.getOrigins(ref).slice(&obuf)) |src_origin| {
            if (src_origin.alloc_idx >= state.items.len) continue;
            for (state.items[src_origin.alloc_idx].mal_undef_paths) |mp| {
                if (!src_origin.has_untracked_offset) {
                    if (mp.stripPrefixWildcard(src_origin.field_path)) |sub| {
                        if (dst_has_offset and sub.len > 0) {
                            var elem_sub: MalFieldPath = .{ .len = sub.len - 1, .truncated = sub.truncated };
                            for (0..elem_sub.len) |i| {
                                elem_sub.elems[i] = sub.elems[i + 1];
                            }
                            try out.append(self.arena, elem_sub);
                        } else {
                            try out.append(self.arena, sub);
                        }
                    } else if (mp.matchesPrefixWildcard(src_origin.field_path)) {
                        try out.append(self.arena, .{});
                    }
                } else {
                    if (mp.stripPrefixWildcard(src_origin.field_path)) |after_base| {
                        if (dst_has_offset) {
                            if (after_base.len > 0) {
                                var elem_sub: MalFieldPath = .{ .len = after_base.len - 1, .truncated = after_base.truncated };
                                for (0..elem_sub.len) |i| {
                                    elem_sub.elems[i] = after_base.elems[i + 1];
                                }
                                try out.append(self.arena, elem_sub);
                            } else {
                                try out.append(self.arena, .{});
                            }
                        } else {
                            if (after_base.len > 0) {
                                var elem_sub = after_base;
                                elem_sub.elems[0] = WILD_ELEM;
                                try out.append(self.arena, elem_sub);
                            } else {
                                try out.append(self.arena, MalFieldPath.appendWildcard(.{}));
                            }
                        }
                    } else if (mp.matchesPrefixWildcard(src_origin.field_path)) {
                        try out.append(self.arena, if (dst_has_offset) .{} else MalFieldPath.appendWildcard(.{}));
                    }
                }
            }
        }

        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        const ip = &self.zcu.intern_pool;
        var cur = ref;
        var saw_slice_or_add = false;
        var steps: usize = 0;
        while (steps < 16) : (steps += 1) {
            if (cur.toInterned()) |ip_idx| {
                var ip_paths: std.ArrayList(MalFieldPath) = .empty;
                try self.collectIpPtrMalEmptyPaths(ip_idx, null, &ip_paths, 0);
                const cur_is_non_array = self.isPtrToNonArray(Value.fromInterned(ip_idx).typeOf(self.zcu));
                for (ip_paths.items) |mp| {
                    if (saw_slice_or_add) {
                        if (cur_is_non_array) {
                            try out.append(self.arena, if (dst_has_offset) mp else MalFieldPath.appendWildcard(.{}).concat(mp));
                        } else if (dst_has_offset and mp.len > 0) {
                            var elem_sub: MalFieldPath = .{ .len = mp.len - 1, .truncated = mp.truncated };
                            for (0..elem_sub.len) |i| {
                                elem_sub.elems[i] = mp.elems[i + 1];
                            }
                            try out.append(self.arena, elem_sub);
                        } else if (!dst_has_offset and mp.len > 0) {
                            var elem_sub = mp;
                            elem_sub.elems[0] = WILD_ELEM;
                            try out.append(self.arena, elem_sub);
                        } else {
                            try out.append(self.arena, mp);
                        }
                    } else if (dst_has_offset and mp.len > 0) {
                        var elem_sub: MalFieldPath = .{ .len = mp.len - 1, .truncated = mp.truncated };
                        for (0..elem_sub.len) |i| {
                            elem_sub.elems[i] = mp.elems[i + 1];
                        }
                        try out.append(self.arena, elem_sub);
                    } else {
                        try out.append(self.arena, mp);
                    }
                }
                break;
            }
            const inst = cur.toIndex() orelse break;
            const cur_is_non_array = self.isPtrToNonArray(self.air.typeOf(cur, ip));
            for (try self.getMalEmptyPaths(cur)) |mp| {
                if (saw_slice_or_add) {
                    if (cur_is_non_array) {
                        try out.append(self.arena, if (dst_has_offset) mp else MalFieldPath.appendWildcard(.{}).concat(mp));
                    } else if (dst_has_offset and mp.len > 0) {
                        var elem_sub: MalFieldPath = .{ .len = mp.len - 1, .truncated = mp.truncated };
                        for (0..elem_sub.len) |i| {
                            elem_sub.elems[i] = mp.elems[i + 1];
                        }
                        try out.append(self.arena, elem_sub);
                    } else if (!dst_has_offset and mp.len > 0) {
                        var elem_sub = mp;
                        elem_sub.elems[0] = WILD_ELEM;
                        try out.append(self.arena, elem_sub);
                    } else {
                        try out.append(self.arena, mp);
                    }
                } else if (dst_has_offset and mp.len > 0) {
                    var elem_sub: MalFieldPath = .{ .len = mp.len - 1, .truncated = mp.truncated };
                    for (0..elem_sub.len) |i| {
                        elem_sub.elems[i] = mp.elems[i + 1];
                    }
                    try out.append(self.arena, elem_sub);
                } else {
                    try out.append(self.arena, mp);
                }
            }
            const tag = tags[@backingInt(inst)];
            const data = datas[@backingInt(inst)];
            switch (tag) {
                .bit_cast, .ptr_cast, .addrspace_cast, .array_to_slice, .slice_ptr => {
                    cur = data.ty_op.operand;
                },
                .slice, .ptr_add, .ptr_sub => {
                    saw_slice_or_add = true;
                    cur = self.air.extraData(Air.Bin, data.ty_pl.payload).data.lhs;
                },
                else => break,
            }
        }
        return out.items;
    }

    fn getMemcpySrcFieldPtrTargets(
        self: *UninitChecker,
        state: *const StateVec,
        ref: Air.Inst.Ref,
        dst_has_offset: bool,
    ) Allocator.Error![]const AggPtrTarget {
        var out: std.ArrayList(AggPtrTarget) = .empty;
        var obuf: [MAX_ORIGINS]PtrOrigin = undefined;
        for (self.getOrigins(ref).slice(&obuf)) |src_origin| {
            if (src_origin.alloc_idx >= state.items.len) continue;
            const slot = state.items[src_origin.alloc_idx];
            if (!slot.ptr_targets.isEmpty() or slot.ptr_target_is_mal_bytes or slot.ptr_target_is_always_uninit) {
                if (!src_origin.is_partial or src_origin.has_untracked_offset) {
                    const fp: MalFieldPath = if (dst_has_offset) .{} else MalFieldPath.appendWildcard(.{});
                    try out.append(self.arena, .{
                        .field_path = fp,
                        .targets = slot.ptr_targets,
                        .is_mal_bytes = slot.ptr_target_is_mal_bytes,
                        .is_always_uninit = slot.ptr_target_is_always_uninit,
                    });
                }
            }
            for (slot.field_ptr_targets) |fpt| {
                if (!src_origin.has_untracked_offset) {
                    if (fpt.field_path.stripPrefixWildcard(src_origin.field_path)) |sub| {
                        if (dst_has_offset and sub.len > 0) {
                            var elem_sub: MalFieldPath = .{ .len = sub.len - 1, .truncated = sub.truncated };
                            for (0..elem_sub.len) |i| {
                                elem_sub.elems[i] = sub.elems[i + 1];
                            }
                            try out.append(self.arena, .{
                                .field_path = elem_sub,
                                .targets = fpt.targets,
                                .is_mal_bytes = fpt.is_mal_bytes,
                                .is_always_uninit = fpt.is_always_uninit,
                            });
                        } else {
                            try out.append(self.arena, .{
                                .field_path = sub,
                                .targets = fpt.targets,
                                .is_mal_bytes = fpt.is_mal_bytes,
                                .is_always_uninit = fpt.is_always_uninit,
                            });
                        }
                    }
                } else {
                    if (fpt.field_path.stripPrefixWildcard(src_origin.field_path)) |after_base| {
                        if (dst_has_offset) {
                            const elem_sub: MalFieldPath = if (after_base.len > 0) blk: {
                                var s: MalFieldPath = .{ .len = after_base.len - 1, .truncated = after_base.truncated };
                                for (0..s.len) |i| s.elems[i] = after_base.elems[i + 1];
                                break :blk s;
                            } else .{};
                            try out.append(self.arena, .{
                                .field_path = elem_sub,
                                .targets = fpt.targets,
                                .is_mal_bytes = fpt.is_mal_bytes,
                                .is_always_uninit = fpt.is_always_uninit,
                            });
                        } else {
                            const elem_sub: MalFieldPath = if (after_base.len > 0) blk: {
                                var s = after_base;
                                s.elems[0] = WILD_ELEM;
                                break :blk s;
                            } else MalFieldPath.appendWildcard(.{});
                            try out.append(self.arena, .{
                                .field_path = elem_sub,
                                .targets = fpt.targets,
                                .is_mal_bytes = fpt.is_mal_bytes,
                                .is_always_uninit = fpt.is_always_uninit,
                            });
                        }
                    }
                }
            }
        }

        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        const ip = &self.zcu.intern_pool;
        var cur = ref;
        var saw_slice_or_add = false;
        var steps: usize = 0;
        while (steps < 16) : (steps += 1) {
            const inst = cur.toIndex() orelse break;
            if (self.agg_ptr_targets.get(inst)) |pts| {
                const cur_is_non_array = self.isPtrToNonArray(self.air.typeOf(cur, ip));
                for (pts) |pt| {
                    if (saw_slice_or_add and cur_is_non_array) {
                        const fp = if (dst_has_offset) pt.field_path else MalFieldPath.appendWildcard(.{}).concat(pt.field_path);
                        try out.append(self.arena, .{ .field_path = fp, .targets = pt.targets, .is_mal_bytes = pt.is_mal_bytes, .is_always_uninit = pt.is_always_uninit });
                    } else if ((saw_slice_or_add or dst_has_offset) and dst_has_offset and pt.field_path.len > 0) {
                        var elem_sub: MalFieldPath = .{ .len = pt.field_path.len - 1, .truncated = pt.field_path.truncated };
                        for (0..elem_sub.len) |i| elem_sub.elems[i] = pt.field_path.elems[i + 1];
                        try out.append(self.arena, .{ .field_path = elem_sub, .targets = pt.targets, .is_mal_bytes = pt.is_mal_bytes, .is_always_uninit = pt.is_always_uninit });
                    } else if (saw_slice_or_add and !dst_has_offset and pt.field_path.len > 0) {
                        var elem_sub = pt.field_path;
                        elem_sub.elems[0] = WILD_ELEM;
                        try out.append(self.arena, .{ .field_path = elem_sub, .targets = pt.targets, .is_mal_bytes = pt.is_mal_bytes, .is_always_uninit = pt.is_always_uninit });
                    } else {
                        try out.append(self.arena, pt);
                    }
                }
            }
            const tag = tags[@backingInt(inst)];
            const data = datas[@backingInt(inst)];
            switch (tag) {
                .bit_cast, .ptr_cast, .addrspace_cast, .array_to_slice, .slice_ptr => {
                    cur = data.ty_op.operand;
                },
                .slice, .ptr_add, .ptr_sub => {
                    saw_slice_or_add = true;
                    cur = self.air.extraData(Air.Bin, data.ty_pl.payload).data.lhs;
                },
                else => break,
            }
        }
        return out.items;
    }

    fn isNonEmptyUninitBoundedArray(zcu: *Zcu, val_idx: InternPool.Index) bool {
        const ip = &zcu.intern_pool;
        if (ip.isUndef(val_idx)) return false;
        const agg = switch (ip.indexToKey(val_idx)) {
            .aggregate => |a| a,
            else => return false,
        };
        const elems = switch (agg.storage) {
            .elems => |e| e,
            else => return false,
        };
        const agg_ty: Type = .fromInterned(agg.ty);
        if (!isBoundedArrayStructType(zcu, agg_ty)) return false;
        const n = agg_ty.structFieldCount(zcu);
        if (elems.len < n) return false;
        var len_zero = false;
        var buf_undef = false;
        for (0..n) |i| {
            const name_nts = agg_ty.structFieldName(i, zcu).unwrap() orelse continue;
            const name = name_nts.toSlice(ip);
            if (std.mem.eql(u8, name, "len")) len_zero = isIpZeroInt(zcu, elems[i]);
            if (std.mem.eql(u8, name, "buffer")) buf_undef = classifyIpUndef(zcu, elems[i]) != .defined;
        }
        return !len_zero and buf_undef;
    }

    fn isIpTargetUninit(zcu: *Zcu, val_idx: InternPool.Index) bool {
        return classifyIpUndef(zcu, val_idx) == .full_undef or isNonEmptyUninitBoundedArray(zcu, val_idx);
    }

    fn resolveIpPtrValue(zcu: *Zcu, ptr_idx: InternPool.Index, depth: u8) ?InternPool.Index {
        if (depth >= 32) return null;
        const ip = &zcu.intern_pool;
        if (ip.isUndef(ptr_idx)) return null;
        return switch (ip.indexToKey(ptr_idx)) {
            .slice => |sl| resolveIpPtrValue(zcu, sl.ptr, depth + 1),
            .ptr => |ptr| switch (ptr.base_addr) {
                .uav => |uav| if (ptr.byte_offset == 0) uav.val else null,
                .nav => |nav| blk: {
                    const nav_obj = ip.getNav(nav);
                    if (nav_obj.resolved) |r| {
                        if (r.@"const" and r.value != .none and ptr.byte_offset == 0) {
                            break :blk r.value;
                        }
                    }
                    break :blk null;
                },
                .comptime_field => |val| if (ptr.byte_offset == 0) val else null,
                .opt_payload => |base| blk: {
                    const bv = resolveIpPtrValue(zcu, base, depth + 1) orelse break :blk null;
                    if (ip.isUndef(bv)) break :blk bv;
                    if (ip.indexToKey(bv) == .opt) {
                        const opt = ip.indexToKey(bv).opt;
                        if (opt.val != .none) break :blk opt.val;
                    }
                    break :blk null;
                },
                .eu_payload => |base| blk: {
                    const bv = resolveIpPtrValue(zcu, base, depth + 1) orelse break :blk null;
                    if (ip.isUndef(bv)) break :blk bv;
                    if (ip.indexToKey(bv) == .error_union) {
                        switch (ip.indexToKey(bv).error_union.val) {
                            .payload => |p| break :blk p,
                            .err_name => {},
                        }
                    }
                    break :blk null;
                },
                .field => |f| blk: {
                    const bv = resolveIpPtrValue(zcu, f.base, depth + 1) orelse break :blk null;
                    if (ip.isUndef(bv)) break :blk bv;
                    switch (ip.indexToKey(bv)) {
                        .aggregate => |agg| switch (agg.storage) {
                            .elems => |elems| if (f.index < elems.len) break :blk elems[f.index],
                            .repeated_elem => |elem| break :blk elem,
                            .bytes => {},
                        },
                        .un => |un| if (un.tag != .none) break :blk un.val,
                        else => {},
                    }
                    break :blk null;
                },
                .arr_elem => |e| blk: {
                    const bv = resolveIpPtrValue(zcu, e.base, depth + 1) orelse break :blk null;
                    if (ip.isUndef(bv)) break :blk bv;
                    switch (ip.indexToKey(bv)) {
                        .aggregate => |agg| switch (agg.storage) {
                            .elems => |elems| if (e.index < elems.len) break :blk elems[e.index],
                            .repeated_elem => |elem| break :blk elem,
                            .bytes => {},
                        },
                        else => {},
                    }
                    break :blk null;
                },
                else => null,
            },
            else => null,
        };
    }

    fn isIpPtrToUninitBuffer(self: *UninitChecker, ptr_idx: InternPool.Index, depth: u8) Allocator.Error!bool {
        if (depth >= 32) return false;
        const ip = &self.zcu.intern_pool;
        if (ip.isUndef(ptr_idx)) return true;
        switch (ip.indexToKey(ptr_idx)) {
            .slice => |sl| {
                if (sl.len != .none and !ip.isUndef(sl.len) and ip.indexToKey(sl.len) == .int) {
                    const sl_len = Value.fromInterned(sl.len).getUnsignedInt(self.zcu) orelse 0;
                    if (sl_len == 0) return false;
                    // Check sliced range elements when sl.ptr is .arr_elem into an IP array
                    if (!ip.isUndef(sl.ptr) and ip.indexToKey(sl.ptr) == .ptr) {
                        const sptr = ip.indexToKey(sl.ptr).ptr;
                        if (sptr.base_addr == .arr_elem) {
                            const ae = sptr.base_addr.arr_elem;
                            if (resolveIpPtrValue(self.zcu, ae.base, 0)) |arr_val| {
                                if (ip.isUndef(arr_val)) return true;
                                if (ip.indexToKey(arr_val) == .aggregate) {
                                    switch (ip.indexToKey(arr_val).aggregate.storage) {
                                        .elems => |elems| {
                                            const end = @min(elems.len, ae.index +| sl_len);
                                            var idx = ae.index;
                                            while (idx < end) : (idx += 1) {
                                                if (classifyIpUndef(self.zcu, elems[idx]) == .full_undef) return true;
                                            }
                                        },
                                        .repeated_elem => |re| {
                                            if (classifyIpUndef(self.zcu, re) == .full_undef) return true;
                                        },
                                        .bytes => {},
                                    }
                                }
                            }
                        }
                    }
                }
                return self.isIpPtrToUninitBuffer(sl.ptr, depth + 1);
            },
            .ptr => |ptr| switch (ptr.base_addr) {
                .field => |f| {
                    const base_ty = Value.fromInterned(f.base).typeOf(self.zcu);
                    if (!isPoisonOrNone(base_ty) and base_ty.zigTypeTag(self.zcu) == .pointer) {
                        const agg_ty = base_ty.childType(self.zcu);
                        if (!isPoisonOrNone(agg_ty) and agg_ty.zigTypeTag(self.zcu) == .@"struct" and !agg_ty.isTuple(self.zcu) and
                            isMultiArrayListEmptyFieldHeader(self.zcu, agg_ty, @intCast(f.index), agg_ty.structFieldCount(self.zcu)))
                        {
                            var sub_out: std.ArrayList(MalFieldPath) = .empty;
                            try self.collectIpPtrMalEmptyPaths(f.base, null, &sub_out, 0);
                            for (sub_out.items) |mp| {
                                if (mp.len == 0) return true;
                            }
                        }
                    }
                    if (resolveIpPtrValue(self.zcu, ptr_idx, 0)) |target_val| {
                        return isIpTargetUninit(self.zcu, target_val);
                    }
                    return self.isIpPtrToUninitBuffer(f.base, depth + 1);
                },
                .arr_elem => |e| {
                    if (resolveIpPtrValue(self.zcu, ptr_idx, 0)) |target_val| {
                        return isIpTargetUninit(self.zcu, target_val);
                    }
                    return self.isIpPtrToUninitBuffer(e.base, depth + 1);
                },
                .eu_payload, .opt_payload => |base| {
                    if (resolveIpPtrValue(self.zcu, ptr_idx, 0)) |target_val| {
                        return isIpTargetUninit(self.zcu, target_val);
                    }
                    return self.isIpPtrToUninitBuffer(base, depth + 1);
                },
                .uav, .nav, .comptime_field => {
                    if (resolveIpPtrValue(self.zcu, ptr_idx, 0)) |target_val| {
                        if (isIpTargetUninit(self.zcu, target_val)) return true;
                    }
                    // Also handle non-zero byte_offset or *BoundedArray.buffer coerced at offset 0
                    const base_val: ?InternPool.Index = switch (ptr.base_addr) {
                        .uav => |uav| uav.val,
                        .nav => |nav| blk: {
                            const nav_obj = ip.getNav(nav);
                            if (nav_obj.resolved) |r| {
                                if (r.@"const" and r.value != .none) break :blk r.value;
                            }
                            break :blk null;
                        },
                        .comptime_field => |v| v,
                        else => null,
                    };
                    if (base_val) |bv| {
                        if (ptr.byte_offset == 0 and isNonEmptyUninitBoundedArray(self.zcu, bv)) return true;
                    }
                    return false;
                },
                else => return false,
            },
            else => return false,
        }
    }

    fn isRefAlwaysUninitPtr(self: *UninitChecker, ref: Air.Inst.Ref) Allocator.Error!bool {
        if (ref.toInterned()) |ip_idx| {
            return self.isIpPtrToUninitBuffer(ip_idx, 0);
        }
        const inst = ref.toIndex() orelse return false;
        return self.always_uninit_ptrs.contains(inst);
    }

    fn isRefInvariantFieldPtr(self: *const UninitChecker, ref: Air.Inst.Ref) bool {
        const inst = ref.toIndex() orelse return false;
        return self.invariant_field_ptrs.contains(inst);
    }

    fn isRefOutSliceBufFieldPtr(self: *const UninitChecker, ref: Air.Inst.Ref) bool {
        const inst = ref.toIndex() orelse return false;
        return self.out_slice_buf_field_ptrs.contains(inst);
    }

    fn propagatePtrFlags(self: *UninitChecker, dst: Air.Inst.Index, src_ref: Air.Inst.Ref) Allocator.Error!void {
        return self.propagatePtrFlagsOpts(dst, src_ref, true);
    }

    fn propagatePtrFlagsOpts(
        self: *UninitChecker,
        dst: Air.Inst.Index,
        src_ref: Air.Inst.Ref,
        include_out_slice_buf_field: bool,
    ) Allocator.Error!void {
        if (src_ref.toInterned()) |ip_idx| {
            if (try self.isIpPtrToUninitBuffer(ip_idx, 0)) {
                try self.always_uninit_ptrs.put(self.arena, dst, {});
            }
            return;
        }
        const src_inst = src_ref.toIndex() orelse return;
        if (self.mal_bytes_ptrs.contains(src_inst)) {
            try self.mal_bytes_ptrs.put(self.arena, dst, {});
        }
        if (self.always_uninit_ptrs.contains(src_inst)) {
            try self.always_uninit_ptrs.put(self.arena, dst, {});
        }
        if (include_out_slice_buf_field and self.out_slice_buf_field_ptrs.contains(src_inst)) {
            try self.out_slice_buf_field_ptrs.put(self.arena, dst, {});
        }
        if (self.invariant_field_ptrs.contains(src_inst)) {
            try self.invariant_field_ptrs.put(self.arena, dst, {});
        }
        if (self.arg_untrusted_containers.contains(src_inst)) {
            try self.arg_untrusted_containers.put(self.arena, dst, {});
        }
    }

    fn getOrigins(self: *const UninitChecker, ref: Air.Inst.Ref) OriginList {
        const inst = ref.toIndex() orelse return .{};
        return self.ptr_origins.get(inst) orelse .{};
    }

    fn recordOrigin(self: *UninitChecker, inst: Air.Inst.Index, base_ref: Air.Inst.Ref, force_partial: bool, set_untracked_offset: bool) Allocator.Error!void {
        const base_list = self.getOrigins(base_ref);
        if (base_list.isEmpty()) return;
        var buf: [MAX_ORIGINS]PtrOrigin = undefined;
        const bases = base_list.slice(&buf);
        var out: [MAX_ORIGINS]PtrOrigin = undefined;
        for (bases, 0..) |bo, i| {
            out[i] = .{
                .alloc_idx = bo.alloc_idx,
                .is_partial = bo.is_partial or force_partial,
                .field_path = bo.field_path,
                .has_untracked_offset = bo.has_untracked_offset or set_untracked_offset,
            };
        }
        try self.ptr_origins.put(self.arena, inst, try OriginList.fromSlice(self.arena, out[0..bases.len]));
    }

    fn recordFieldOrigin(self: *UninitChecker, inst: Air.Inst.Index, base_ref: Air.Inst.Ref, field_idx: usize) Allocator.Error!void {
        const base_list = self.getOrigins(base_ref);
        if (base_list.isEmpty()) return;
        var buf: [MAX_ORIGINS]PtrOrigin = undefined;
        const bases = base_list.slice(&buf);
        var out: [MAX_ORIGINS]PtrOrigin = undefined;
        for (bases, 0..) |bo, i| {
            const base_path = bo.effectiveFieldPath();
            out[i] = .{
                .alloc_idx = bo.alloc_idx,
                .is_partial = true,
                .field_path = base_path.appendField(field_idx),
                .has_untracked_offset = false,
            };
        }
        try self.ptr_origins.put(self.arena, inst, try OriginList.fromSlice(self.arena, out[0..bases.len]));
    }

    fn recordWildcardOrigin(self: *UninitChecker, inst: Air.Inst.Index, base_ref: Air.Inst.Ref) Allocator.Error!void {
        const base_list = self.getOrigins(base_ref);
        if (base_list.isEmpty()) return;
        var buf: [MAX_ORIGINS]PtrOrigin = undefined;
        const bases = base_list.slice(&buf);
        var out: [MAX_ORIGINS]PtrOrigin = undefined;
        for (bases, 0..) |bo, i| {
            out[i] = .{
                .alloc_idx = bo.alloc_idx,
                .is_partial = true,
                .field_path = bo.field_path.appendWildcard(),
                .has_untracked_offset = false,
            };
        }
        try self.ptr_origins.put(self.arena, inst, try OriginList.fromSlice(self.arena, out[0..bases.len]));
    }

    fn checkRead(self: *UninitChecker, state: *const StateVec, ptr_ref: Air.Inst.Ref, report_errors: bool) Zcu.SemaError!void {
        if (!report_errors) return;
        if (self.cur_is_zest) {
            if (ptr_ref.toIndex()) |p_inst| {
                if (self.always_uninit_ptrs.contains(p_inst)) {
                    return reportError(
                        self.zcu,
                        self.anal_unit,
                        self.resolveLoc(self.currentLoc()),
                        null,
                        "zest.uninit.read: read of uninitialized buffer",
                        .{},
                    );
                }
            } else if (ptr_ref.toInterned()) |ip_idx| {
                if (try self.isIpPtrToUninitBuffer(ip_idx, 0)) {
                    return reportError(
                        self.zcu,
                        self.anal_unit,
                        self.resolveLoc(self.currentLoc()),
                        null,
                        "zest.uninit.read: read of uninitialized buffer",
                        .{},
                    );
                }
            }
        }
        const origins = self.getOrigins(ptr_ref);
        if (origins.isEmpty()) return;
        var buf: [MAX_ORIGINS]PtrOrigin = undefined;
        for (origins.slice(&buf)) |origin| {
            if (origin.alloc_idx >= state.items.len) continue;
            const slot = state.items[origin.alloc_idx];
            if (!slot.is_zest) continue;

            if (ptr_ref.toIndex()) |p_inst| {
                if (self.mal_bytes_ptrs.contains(p_inst) and malOriginMatches(slot, origin)) {
                    const read_src = self.resolveLoc(self.currentLoc());
                    const note: ?Note = if (slot.undef_loc) |ul| .{
                        .src_loc = self.resolveLoc(ul),
                        .msg = "initialized with undefined buffer here",
                    } else null;
                    if (slot.var_name) |name| {
                        return reportError(
                            self.zcu,
                            self.anal_unit,
                            read_src,
                            note,
                            "zest.uninit.read: read of uninitialized field on empty '{s}'",
                            .{name},
                        );
                    }
                    return reportError(
                        self.zcu,
                        self.anal_unit,
                        read_src,
                        note,
                        "zest.uninit.read: read of uninitialized buffer on empty container",
                        .{},
                    );
                }
            }

            switch (slot.state) {
                .init => {},
                .uninit, .partial => {
                    if (slot.state == .partial and origin.is_partial and slot.has_exact_field_undefs) {
                        const eff_path = origin.effectiveFieldPath();
                        var overlaps = false;
                        for (slot.undef_paths) |up| {
                            if (up.matchesPrefixWildcard(eff_path) or eff_path.matchesPrefixWildcard(up)) {
                                overlaps = true;
                                break;
                            }
                        }
                        if (!overlaps) continue;
                    }
                    const read_src = self.resolveLoc(self.currentLoc());
                    const note: ?Note = if (slot.undef_loc) |ul| .{
                        .src_loc = self.resolveLoc(ul),
                        .msg = "initialized to 'undefined' here",
                    } else null;
                    if (slot.var_name) |name| {
                        return reportError(
                            self.zcu,
                            self.anal_unit,
                            read_src,
                            note,
                            "zest.uninit.read: read of uninitialized variable '{s}'",
                            .{name},
                        );
                    }
                    return reportError(
                        self.zcu,
                        self.anal_unit,
                        read_src,
                        note,
                        "zest.uninit.read: read of uninitialized memory",
                        .{},
                    );
                },
                .maybe_init => {
                    if (origin.is_partial and slot.has_exact_field_undefs) {
                        const eff_path = origin.effectiveFieldPath();
                        var overlaps = false;
                        for (slot.undef_paths) |up| {
                            if (up.matchesPrefixWildcard(eff_path) or eff_path.matchesPrefixWildcard(up)) {
                                overlaps = true;
                                break;
                            }
                        }
                        if (!overlaps) continue;
                    }
                    const read_src = self.resolveLoc(self.currentLoc());
                    const note: ?Note = if (slot.undef_loc) |ul| .{
                        .src_loc = self.resolveLoc(ul),
                        .msg = "declared with 'undefined' here; not initialized on all paths",
                    } else null;
                    if (slot.var_name) |name| {
                        return reportError(
                            self.zcu,
                            self.anal_unit,
                            read_src,
                            note,
                            "zest.uninit.conditional: read of conditionally initialized variable '{s}'",
                            .{name},
                        );
                    }
                    return reportError(
                        self.zcu,
                        self.anal_unit,
                        read_src,
                        note,
                        "zest.uninit.conditional: read of conditionally initialized memory",
                        .{},
                    );
                },
            }
        }
    }

    fn applyWrite(
        self: *UninitChecker,
        state: *StateVec,
        ptr_ref: Air.Inst.Ref,
        undef_kind: UndefKind,
        rhs_undef_paths: []const MalFieldPath,
        ptr_targets: OriginList,
        rhs_is_mal_bytes: bool,
        rhs_is_always_uninit: bool,
        rhs_is_invariant_field: bool,
        rhs_is_out_slice_buf_field: bool,
    ) Allocator.Error!void {
        const origin_list = self.getOrigins(ptr_ref);
        if (origin_list.isEmpty()) return;
        var buf: [MAX_ORIGINS]PtrOrigin = undefined;
        const origins = origin_list.slice(&buf);
        const multi_origin = origins.len > 1;
        for (origins) |origin| {
            if (origin.alloc_idx >= state.items.len) continue;
            const slot = &state.items[origin.alloc_idx];
            if (origin.is_partial) {
                const eff_path = origin.effectiveFieldPath();
                const is_exact = !origin.has_untracked_offset and !origin.field_path.hasWildcard();
                switch (undef_kind) {
                    .defined => {
                        if (slot.state == .uninit) {
                            slot.state = .partial;
                            slot.has_exact_field_undefs = false;
                            slot.undef_paths = &.{};
                        } else if ((slot.state == .partial or slot.state == .maybe_init) and
                            slot.has_exact_field_undefs and is_exact)
                        {
                            var kept: std.ArrayList(MalFieldPath) = .empty;
                            for (slot.undef_paths) |up| {
                                if (eff_path.hasExactPrefix(up)) continue;
                                try kept.append(self.arena, up);
                            }
                            slot.undef_paths = kept.items;
                            if (kept.items.len == 0) {
                                slot.state = .init;
                                slot.has_exact_field_undefs = false;
                                slot.undef_loc = null;
                            }
                        }
                    },
                    .partial_undef, .full_undef => {
                        const was_exact_or_init = (slot.state == .init) or slot.has_exact_field_undefs;
                        if (slot.state != .uninit) {
                            slot.state = .partial;
                        }
                        slot.undef_loc = self.currentLoc();
                        if (was_exact_or_init) {
                            slot.has_exact_field_undefs = true;
                            var next_paths: std.ArrayList(MalFieldPath) = .empty;
                            for (slot.undef_paths) |up| {
                                if (is_exact and eff_path.hasExactPrefix(up)) continue;
                                try next_paths.append(self.arena, up);
                            }
                            if (undef_kind == .full_undef or rhs_undef_paths.len == 0) {
                                try next_paths.append(self.arena, eff_path);
                            } else {
                                for (rhs_undef_paths) |sub| {
                                    try next_paths.append(self.arena, eff_path.concat(sub));
                                }
                            }
                            slot.undef_paths = next_paths.items;
                        } else {
                            slot.has_exact_field_undefs = false;
                            slot.undef_paths = &.{};
                        }
                    },
                }
                continue;
            }
            if (multi_origin) {
                switch (undef_kind) {
                    .defined => {
                        if (slot.state == .uninit) {
                            slot.state = .maybe_init;
                            slot.has_exact_field_undefs = false;
                            slot.undef_paths = &.{};
                        }
                        slot.ptr_targets = try OriginList.join(self.arena, slot.ptr_targets, ptr_targets);
                        slot.ptr_target_is_mal_bytes = slot.ptr_target_is_mal_bytes or rhs_is_mal_bytes;
                        slot.ptr_target_is_always_uninit = slot.ptr_target_is_always_uninit or rhs_is_always_uninit;
                        slot.ptr_target_is_invariant_field = slot.ptr_target_is_invariant_field or rhs_is_invariant_field;
                        slot.ptr_target_is_out_slice_buf_field = slot.ptr_target_is_out_slice_buf_field or rhs_is_out_slice_buf_field;
                    },
                    .partial_undef, .full_undef => {
                        if (slot.state != .uninit) slot.state = .partial;
                        slot.has_exact_field_undefs = false;
                        slot.undef_paths = &.{};
                        slot.undef_loc = self.currentLoc();
                        slot.ptr_targets = try OriginList.join(self.arena, slot.ptr_targets, ptr_targets);
                        slot.ptr_target_is_mal_bytes = slot.ptr_target_is_mal_bytes or rhs_is_mal_bytes;
                        slot.ptr_target_is_always_uninit = slot.ptr_target_is_always_uninit or rhs_is_always_uninit;
                        slot.ptr_target_is_invariant_field = slot.ptr_target_is_invariant_field or rhs_is_invariant_field;
                        slot.ptr_target_is_out_slice_buf_field = slot.ptr_target_is_out_slice_buf_field or rhs_is_out_slice_buf_field;
                    },
                }
                continue;
            }
            switch (undef_kind) {
                .defined => {
                    slot.state = .init;
                    slot.undef_loc = null;
                    slot.undef_paths = &.{};
                    slot.has_exact_field_undefs = false;
                    slot.ptr_targets = ptr_targets;
                    slot.ptr_target_is_mal_bytes = rhs_is_mal_bytes;
                    slot.ptr_target_is_always_uninit = rhs_is_always_uninit;
                    slot.ptr_target_is_invariant_field = rhs_is_invariant_field;
                    slot.ptr_target_is_out_slice_buf_field = rhs_is_out_slice_buf_field;
                },
                .partial_undef => {
                    slot.state = .partial;
                    slot.undef_loc = self.currentLoc();
                    slot.has_exact_field_undefs = rhs_undef_paths.len > 0;
                    slot.undef_paths = if (rhs_undef_paths.len > 0) rhs_undef_paths else &.{};
                    slot.ptr_targets = ptr_targets;
                    slot.ptr_target_is_mal_bytes = rhs_is_mal_bytes;
                    slot.ptr_target_is_always_uninit = rhs_is_always_uninit;
                    slot.ptr_target_is_invariant_field = rhs_is_invariant_field;
                    slot.ptr_target_is_out_slice_buf_field = rhs_is_out_slice_buf_field;
                },
                .full_undef => {
                    slot.state = .uninit;
                    slot.undef_loc = self.currentLoc();
                    slot.undef_paths = &.{};
                    slot.has_exact_field_undefs = false;
                    slot.ptr_targets = .{};
                    slot.ptr_target_is_mal_bytes = false;
                    slot.ptr_target_is_always_uninit = false;
                    slot.ptr_target_is_invariant_field = false;
                    slot.ptr_target_is_out_slice_buf_field = false;
                },
            }
        }
    }

    fn clearMalPathsUnder(self: *UninitChecker, state: *StateVec, alloc_idx: u32, prefix: MalFieldPath) Allocator.Error!void {
        if (alloc_idx >= state.items.len or prefix.hasWildcard()) return;
        const cur = state.items[alloc_idx].mal_undef_paths;
        if (cur.len == 0) return;
        var kept: std.ArrayList(MalFieldPath) = .empty;
        for (cur) |mp| {
            if (prefix.hasExactPrefix(mp) or mp.hasExactPrefix(prefix)) continue;
            try kept.append(self.arena, mp);
        }
        state.items[alloc_idx].mal_undef_paths = kept.items;
    }

    fn setMalPathsAtOrigin(
        self: *UninitChecker,
        state: *StateVec,
        origin: PtrOrigin,
        new_sub_paths: []const MalFieldPath,
    ) Allocator.Error!void {
        if (origin.has_untracked_offset or origin.field_path.hasWildcard() or origin.alloc_idx >= state.items.len) return;
        const cur = state.items[origin.alloc_idx].mal_undef_paths;
        var out: std.ArrayList(MalFieldPath) = .empty;
        for (cur) |mp| {
            if (origin.field_path.hasExactPrefix(mp)) continue;
            try out.append(self.arena, mp);
        }
        for (new_sub_paths) |sub| {
            const full = origin.field_path.concat(sub);
            var dup = false;
            for (out.items) |ep| {
                if (ep.eql(full)) {
                    dup = true;
                    break;
                }
            }
            if (!dup) try out.append(self.arena, full);
        }
        state.items[origin.alloc_idx].mal_undef_paths = out.items;
        if (new_sub_paths.len > 0) {
            state.items[origin.alloc_idx].undef_loc = self.currentLoc();
        }
    }

    fn mergeMalPathsAtWildcardOrigin(
        self: *UninitChecker,
        state: *StateVec,
        origin: PtrOrigin,
        new_sub_paths: []const MalFieldPath,
    ) Allocator.Error!void {
        if (origin.alloc_idx >= state.items.len or new_sub_paths.len == 0) return;
        const base = origin.effectiveFieldPath();
        const cur = state.items[origin.alloc_idx].mal_undef_paths;
        var out: std.ArrayList(MalFieldPath) = .empty;
        try out.appendSlice(self.arena, cur);
        for (new_sub_paths) |sub| {
            const full = base.concat(sub);
            var dup = false;
            for (out.items) |ep| {
                if (ep.eql(full)) {
                    dup = true;
                    break;
                }
            }
            if (!dup) try out.append(self.arena, full);
        }
        state.items[origin.alloc_idx].mal_undef_paths = out.items;
        state.items[origin.alloc_idx].undef_loc = self.currentLoc();
    }

    const SavedBlockJoin = struct {
        inst: Air.Inst.Index,
        state: ?StateVec,
        res_origins: OriginList,
        res_mal_paths: []const MalFieldPath,
        res_agg_ptr_targets: []const AggPtrTarget,
        res_mal_bytes_ptr: bool,
        res_always_uninit_ptr: bool,
        res_invariant_field_ptr: bool,
        res_out_slice_buf_field_ptr: bool,
        res_undef: UndefKind,
        res_undef_paths: []const MalFieldPath,
    };

    fn saveBlockJoins(self: *UninitChecker) Allocator.Error![]SavedBlockJoin {
        var list: std.ArrayList(SavedBlockJoin) = .empty;
        var it = self.block_joins.iterator();
        while (it.next()) |entry| {
            const inst = entry.key_ptr.*;
            try list.append(self.arena, .{
                .inst = inst,
                .state = if (entry.value_ptr.*) |*sv| try self.cloneState(sv) else null,
                .res_origins = self.block_result_origins.get(inst) orelse .{},
                .res_mal_paths = self.block_result_mal_paths.get(inst) orelse &.{},
                .res_agg_ptr_targets = self.block_result_agg_ptr_targets.get(inst) orelse &.{},
                .res_mal_bytes_ptr = self.block_result_mal_bytes_ptr.get(inst) orelse false,
                .res_always_uninit_ptr = self.block_result_always_uninit_ptr.get(inst) orelse false,
                .res_invariant_field_ptr = self.block_result_invariant_field_ptr.get(inst) orelse false,
                .res_out_slice_buf_field_ptr = self.block_result_out_slice_buf_field_ptr.get(inst) orelse false,
                .res_undef = self.block_result_undef.get(inst) orelse .defined,
                .res_undef_paths = self.block_result_undef_paths.get(inst) orelse &.{},
            });
        }
        return list.items;
    }

    fn restoreBlockJoins(self: *UninitChecker, saved: []const SavedBlockJoin, clone_values: bool) Allocator.Error!void {
        for (saved) |sj| {
            const val: ?StateVec = if (sj.state) |*sv|
                (if (clone_values) try self.cloneState(sv) else sv.*)
            else
                null;
            self.block_joins.putAssumeCapacity(sj.inst, val);
            try self.block_result_origins.put(self.arena, sj.inst, sj.res_origins);
            try self.block_result_mal_paths.put(self.arena, sj.inst, sj.res_mal_paths);
            try self.block_result_agg_ptr_targets.put(self.arena, sj.inst, sj.res_agg_ptr_targets);
            try self.block_result_mal_bytes_ptr.put(self.arena, sj.inst, sj.res_mal_bytes_ptr);
            try self.block_result_always_uninit_ptr.put(self.arena, sj.inst, sj.res_always_uninit_ptr);
            try self.block_result_invariant_field_ptr.put(self.arena, sj.inst, sj.res_invariant_field_ptr);
            try self.block_result_out_slice_buf_field_ptr.put(self.arena, sj.inst, sj.res_out_slice_buf_field_ptr);
            try self.block_result_undef.put(self.arena, sj.inst, sj.res_undef);
            try self.block_result_undef_paths.put(self.arena, sj.inst, sj.res_undef_paths);
        }
    }

    fn widenChanged(header: *StateVec, repeat: *const StateVec) void {
        const n = @min(header.items.len, repeat.items.len);
        for (header.items[0..n], repeat.items[0..n]) |*h, r| {
            if (h.state != r.state) {
                h.state = .maybe_init;
                h.has_exact_field_undefs = false;
                h.undef_paths = &.{};
                if (h.undef_loc == null) h.undef_loc = r.undef_loc;
            }
        }
    }

    fn analyzeLoop(
        self: *UninitChecker,
        loop_inst: Air.Inst.Index,
        body: []const Air.Inst.Index,
        entry_state: *const StateVec,
        report_errors: bool,
    ) Zcu.SemaError!void {
        var header_state = try self.cloneState(entry_state);
        const saved_joins = try self.saveBlockJoins();
        const saved_dbg = self.cur_dbg;

        var iter: usize = 0;
        const max_iters: usize = 6;
        while (iter < max_iters) : (iter += 1) {
            try self.restoreBlockJoins(saved_joins, true);
            self.cur_dbg = saved_dbg;
            try self.loop_repeats.put(self.arena, loop_inst, null);

            var iter_state = try self.cloneState(&header_state);
            _ = try self.analyzeBody(body, &iter_state, false);

            const repeat_opt = self.loop_repeats.fetchRemove(loop_inst).?.value;
            if (repeat_opt) |repeat_state| {
                if (!try joinInto(self.arena, &header_state, &repeat_state)) break;
                if (iter + 1 == max_iters) {
                    widenChanged(&header_state, &repeat_state);
                }
            } else {
                break;
            }
        }

        try self.restoreBlockJoins(saved_joins, false);
        self.cur_dbg = saved_dbg;
        try self.loop_repeats.put(self.arena, loop_inst, null);
        var final_state = try self.cloneState(&header_state);
        _ = try self.analyzeBody(body, &final_state, report_errors);
        _ = self.loop_repeats.fetchRemove(loop_inst);
    }

    fn propagateAggPtrTargetsThroughPrefix(
        self: *UninitChecker,
        dst: Air.Inst.Index,
        src_inst: Air.Inst.Index,
        prefix: MalFieldPath,
    ) Allocator.Error!void {
        const pts = self.agg_ptr_targets.get(src_inst) orelse return;
        var rem_pts: std.ArrayList(AggPtrTarget) = .empty;
        var merged_targets: OriginList = self.ptr_origins.get(dst) orelse .{};
        for (pts) |pt| {
            if (pt.field_path.stripPrefixWildcard(prefix)) |sub| {
                if (sub.len == 0) {
                    merged_targets = try OriginList.join(self.arena, merged_targets, pt.targets);
                    if (pt.is_mal_bytes) try self.mal_bytes_ptrs.put(self.arena, dst, {});
                    if (pt.is_always_uninit) try self.always_uninit_ptrs.put(self.arena, dst, {});
                    if (pt.is_invariant_field) try self.invariant_field_ptrs.put(self.arena, dst, {});
                    if (pt.is_out_slice_buf_field) try self.out_slice_buf_field_ptrs.put(self.arena, dst, {});
                } else {
                    try rem_pts.append(self.arena, .{
                        .field_path = sub,
                        .targets = pt.targets,
                        .is_mal_bytes = pt.is_mal_bytes,
                        .is_always_uninit = pt.is_always_uninit,
                        .is_invariant_field = pt.is_invariant_field,
                        .is_out_slice_buf_field = pt.is_out_slice_buf_field,
                    });
                }
            }
        }
        if (!merged_targets.isEmpty()) {
            try self.ptr_origins.put(self.arena, dst, merged_targets);
        }
        if (rem_pts.items.len > 0) {
            try self.agg_ptr_targets.put(self.arena, dst, rem_pts.items);
        }
    }

    fn initBlockResultMaps(self: *UninitChecker, inst: Air.Inst.Index) Allocator.Error!void {
        try self.block_joins.put(self.arena, inst, null);
        try self.block_result_origins.put(self.arena, inst, .{});
        try self.block_result_mal_paths.put(self.arena, inst, &.{});
        try self.block_result_agg_ptr_targets.put(self.arena, inst, &.{});
        try self.block_result_mal_bytes_ptr.put(self.arena, inst, false);
        try self.block_result_always_uninit_ptr.put(self.arena, inst, false);
        try self.block_result_invariant_field_ptr.put(self.arena, inst, false);
        try self.block_result_out_slice_buf_field_ptr.put(self.arena, inst, false);
        try self.block_result_undef.put(self.arena, inst, .defined);
        try self.block_result_undef_paths.put(self.arena, inst, &.{});
    }

    fn applyBlockResultMaps(self: *UninitChecker, inst: Air.Inst.Index, state: *StateVec) Allocator.Error!bool {
        const res_origins = self.block_result_origins.fetchRemove(inst).?.value;
        const res_mal = self.block_result_mal_paths.fetchRemove(inst).?.value;
        const res_pts = self.block_result_agg_ptr_targets.fetchRemove(inst).?.value;
        const res_mal_ptr = self.block_result_mal_bytes_ptr.fetchRemove(inst).?.value;
        const res_always_uninit_ptr = self.block_result_always_uninit_ptr.fetchRemove(inst).?.value;
        const res_invariant_field_ptr = self.block_result_invariant_field_ptr.fetchRemove(inst).?.value;
        const res_out_slice_buf_field_ptr = self.block_result_out_slice_buf_field_ptr.fetchRemove(inst).?.value;
        const res_undef = self.block_result_undef.fetchRemove(inst).?.value;
        const res_undef_paths = self.block_result_undef_paths.fetchRemove(inst).?.value;
        const join_opt = self.block_joins.fetchRemove(inst).?.value;
        if (join_opt) |join_state| {
            state.* = join_state;
            if (!res_origins.isEmpty()) {
                try self.ptr_origins.put(self.arena, inst, res_origins);
            }
            if (res_mal.len > 0) {
                try self.mal_empty_aggs.put(self.arena, inst, res_mal);
            }
            if (res_pts.len > 0) {
                try self.agg_ptr_targets.put(self.arena, inst, res_pts);
            }
            if (res_mal_ptr) {
                try self.mal_bytes_ptrs.put(self.arena, inst, {});
            }
            if (res_always_uninit_ptr) {
                try self.always_uninit_ptrs.put(self.arena, inst, {});
            }
            if (res_invariant_field_ptr) {
                try self.invariant_field_ptrs.put(self.arena, inst, {});
            }
            if (res_out_slice_buf_field_ptr) {
                try self.out_slice_buf_field_ptrs.put(self.arena, inst, {});
            }
            if (res_undef != .defined) {
                try self.undef_values.put(self.arena, inst, res_undef);
            }
            if (res_undef_paths.len > 0) {
                try self.undef_field_paths.put(self.arena, inst, res_undef_paths);
            }
            return true;
        }
        return false;
    }

    fn handleStructFieldPtr(
        self: *UninitChecker,
        inst: Air.Inst.Index,
        base_ref: Air.Inst.Ref,
        field_idx: usize,
    ) Allocator.Error!void {
        try self.recordFieldOrigin(inst, base_ref, field_idx);
        try self.propagatePtrFlags(inst, base_ref);
        const ip = &self.zcu.intern_pool;
        const base_ty = self.air.typeOf(base_ref, ip);
        if (isPoisonOrNone(base_ty) or base_ty.zigTypeTag(self.zcu) != .pointer) return;
        const agg_ty = base_ty.childType(self.zcu);
        if (agg_ty.zigTypeTag(self.zcu) == .@"union") {
            const rem = try self.stripMalPathsAtElem(try self.getPtrMalEmptyPaths(base_ref), field_idx);
            if (rem.len > 0) try self.mal_empty_aggs.put(self.arena, inst, rem);
            return;
        }
        if (isPoisonOrNone(agg_ty) or agg_ty.zigTypeTag(self.zcu) != .@"struct" or agg_ty.isTuple(self.zcu)) return;
        if (isInvariantContainerField(self.zcu, agg_ty, field_idx)) {
            try self.invariant_field_ptrs.put(self.arena, inst, {});
        }
        if (isMultiArrayListEmptyFieldHeader(self.zcu, agg_ty, field_idx, agg_ty.structFieldCount(self.zcu))) {
            if (base_ref.toInterned()) |ip_idx| {
                var sub_out: std.ArrayList(MalFieldPath) = .empty;
                try self.collectIpPtrMalEmptyPaths(ip_idx, null, &sub_out, 0);
                for (sub_out.items) |mp| {
                    if (mp.len == 0) {
                        try self.always_uninit_ptrs.put(self.arena, inst, {});
                        break;
                    }
                }
            } else if (!self.getOrigins(base_ref).isEmpty()) {
                try self.mal_bytes_ptrs.put(self.arena, inst, {});
            } else if (base_ref.toIndex()) |bi| {
                var has_empty_mal = false;
                if (self.mal_empty_aggs.get(bi)) |mps| {
                    for (mps) |mp| {
                        if (mp.len == 0) {
                            has_empty_mal = true;
                            break;
                        }
                    }
                }
                if (has_empty_mal or self.arg_untrusted_containers.contains(bi)) {
                    try self.always_uninit_ptrs.put(self.arena, inst, {});
                }
            }
        } else {
            const rem = try self.stripMalPathsAtElem(try self.getPtrMalEmptyPaths(base_ref), field_idx);
            if (rem.len > 0) try self.mal_empty_aggs.put(self.arena, inst, rem);
            if (isOutSliceStructType(self.zcu, agg_ty) and field_idx < agg_ty.structFieldCount(self.zcu)) {
                const fname = (agg_ty.structFieldName(field_idx, self.zcu).unwrap() orelse return).toSlice(ip);
                if (std.mem.eql(u8, fname, "buf")) {
                    if (base_ref.toIndex()) |bi| {
                        if (self.getOrigins(base_ref).isEmpty() and self.arg_untrusted_containers.contains(bi)) {
                            try self.out_slice_buf_field_ptrs.put(self.arena, inst, {});
                        }
                    }
                }
            }
        }
    }

    fn analyzeBody(
        self: *UninitChecker,
        body: []const Air.Inst.Index,
        state: *StateVec,
        report_errors: bool,
    ) Zcu.SemaError!ExitKind {
        const air = self.air;
        const tags = air.instructions.items(.tag);
        const datas = air.instructions.items(.data);
        const ip = &self.zcu.intern_pool;

        for (body) |inst| {
            const tag = tags[@backingInt(inst)];
            const data = datas[@backingInt(inst)];

            switch (tag) {
                .dbg_stmt => {
                    self.cur_dbg = .{
                        .line = data.dbg_stmt.line,
                        .column = data.dbg_stmt.column,
                    };
                },
                .dbg_var_ptr => {
                    const ptr_ref = data.pl_op.operand;
                    const origins = self.getOrigins(ptr_ref);
                    if (origins.count() == 1) {
                        const origin = origins.first.?;
                        if (!origin.is_partial and origin.alloc_idx < state.items.len) {
                            const nts: Air.NullTerminatedString = @enumFromInt(data.pl_op.payload);
                            state.items[origin.alloc_idx].var_name = nts.toSlice(air.*);
                        }
                    }
                },
                .alloc, .ret_ptr => {
                    const idx = self.alloc_indices.get(inst).?;
                    state.items[idx] = .{
                        .state = .init,
                        .is_zest = self.cur_is_zest,
                        .var_name = state.items[idx].var_name,
                        .undef_loc = null,
                    };
                    try self.ptr_origins.put(self.arena, inst, OriginList.single(.{
                        .alloc_idx = idx,
                        .is_partial = false,
                    }));
                },

                // Pointer derivations
                .bit_cast,
                .ptr_cast,
                .addrspace_cast,
                .array_to_slice,
                .wrap_optional,
                .optional_payload,
                .unwrap_errunion_payload,
                .wrap_errunion_payload,
                => {
                    try self.recordOrigin(inst, data.ty_op.operand, false, false);
                    try self.propagatePtrFlags(inst, data.ty_op.operand);
                    const op_ty = air.typeOf(data.ty_op.operand, ip);
                    const mal_eps = if (!isPoisonOrNone(op_ty) and (op_ty.isPtrAtRuntime(self.zcu) or op_ty.isSlice(self.zcu)))
                        try self.getPtrMalEmptyPaths(data.ty_op.operand)
                    else
                        try self.getMalEmptyPaths(data.ty_op.operand);
                    if (mal_eps.len > 0) try self.mal_empty_aggs.put(self.arena, inst, mal_eps);
                    if (data.ty_op.operand.toIndex()) |op_inst| {
                        if (self.agg_ptr_targets.get(op_inst)) |pts| {
                            try self.agg_ptr_targets.put(self.arena, inst, pts);
                        }
                    }
                    const op_undef = self.classifyRefUndef(data.ty_op.operand);
                    if (op_undef != .defined) {
                        const res_undef: UndefKind = if (tag == .bit_cast) .full_undef else op_undef;
                        try self.undef_values.put(self.arena, inst, res_undef);
                        if (tag != .bit_cast) {
                            const op_ups = try self.getUndefFieldPaths(data.ty_op.operand);
                            if (op_ups.len > 0) try self.undef_field_paths.put(self.arena, inst, op_ups);
                        }
                    }
                },
                .optional_payload_ptr,
                .optional_payload_ptr_set,
                .unwrap_errunion_payload_ptr,
                .errunion_payload_ptr_set,
                .ptr_slice_ptr_ptr,
                => {
                    try self.recordOrigin(inst, data.ty_op.operand, true, false);
                    try self.propagatePtrFlags(inst, data.ty_op.operand);
                },
                .ptr_slice_len_ptr => {
                    try self.recordOrigin(inst, data.ty_op.operand, true, false);
                    try self.propagatePtrFlagsOpts(inst, data.ty_op.operand, false);
                },
                .slice_ptr => {
                    try self.recordOrigin(inst, data.ty_op.operand, false, false);
                    try self.propagatePtrFlags(inst, data.ty_op.operand);
                    if (self.classifyRefUndef(data.ty_op.operand) != .defined) {
                        try self.undef_values.put(self.arena, inst, .full_undef);
                    }
                },
                .slice_len => {
                    try self.checkValueDefined(data.ty_op.operand, report_errors);
                },
                .unwrap_errunion_err_ptr => {
                    try self.checkValueDefined(data.ty_op.operand, report_errors);
                    try self.checkRead(state, data.ty_op.operand, report_errors);
                    try self.recordOrigin(inst, data.ty_op.operand, true, false);
                    try self.propagatePtrFlags(inst, data.ty_op.operand);
                },
                .struct_field_ptr_index_0,
                .struct_field_ptr_index_1,
                .struct_field_ptr_index_2,
                .struct_field_ptr_index_3,
                => {
                    const field_idx: usize = switch (tag) {
                        .struct_field_ptr_index_0 => 0,
                        .struct_field_ptr_index_1 => 1,
                        .struct_field_ptr_index_2 => 2,
                        .struct_field_ptr_index_3 => 3,
                        else => unreachable,
                    };
                    try self.handleStructFieldPtr(inst, data.ty_op.operand, field_idx);
                },
                .struct_field_ptr => {
                    const extra = air.extraData(Air.StructField, data.ty_pl.payload).data;
                    try self.handleStructFieldPtr(inst, extra.struct_operand, extra.field_index);
                },
                .ptr_elem_ptr => {
                    const bin = air.extraData(Air.Bin, data.ty_pl.payload).data;
                    try self.checkValueDefined(bin.lhs, report_errors);
                    try self.checkValueDefined(bin.rhs, report_errors);
                    if (self.classifyRefUndef(bin.lhs) != .defined) {
                        try self.undef_values.put(self.arena, inst, .full_undef);
                    }
                    const idx_const: ?usize = if (bin.rhs.toInterned()) |idx_ip| blk: {
                        if (!ip.isUndef(idx_ip) and ip.indexToKey(idx_ip) == .int) {
                            const val = Value.fromInterned(idx_ip).getUnsignedInt(self.zcu) orelse break :blk null;
                            break :blk std.math.cast(usize, val);
                        }
                        break :blk null;
                    } else null;
                    const base_origins = self.getOrigins(bin.lhs);
                    if (!base_origins.isEmpty()) {
                        var bbuf: [MAX_ORIGINS]PtrOrigin = undefined;
                        const bases = base_origins.slice(&bbuf);
                        var out: [MAX_ORIGINS]PtrOrigin = undefined;
                        for (bases, 0..) |bo, i| {
                            if (!bo.has_untracked_offset and idx_const != null) {
                                out[i] = .{
                                    .alloc_idx = bo.alloc_idx,
                                    .is_partial = true,
                                    .field_path = bo.field_path.appendField(idx_const.?),
                                    .has_untracked_offset = false,
                                };
                            } else {
                                out[i] = .{
                                    .alloc_idx = bo.alloc_idx,
                                    .is_partial = true,
                                    .field_path = bo.field_path.appendWildcard(),
                                    .has_untracked_offset = false,
                                };
                            }
                        }
                        try self.ptr_origins.put(self.arena, inst, try OriginList.fromSlice(self.arena, out[0..bases.len]));
                    }
                    try self.propagatePtrFlags(inst, bin.lhs);
                    const lhs_mal = try self.getPtrMalEmptyPaths(bin.lhs);
                    const stripped_mal = try self.stripMalPathsAtElem(lhs_mal, idx_const);
                    if (stripped_mal.len > 0) {
                        try self.mal_empty_aggs.put(self.arena, inst, stripped_mal);
                    }
                },
                .slice_elem_ptr => {
                    const bin = air.extraData(Air.Bin, data.ty_pl.payload).data;
                    try self.checkValueDefined(bin.lhs, report_errors);
                    try self.checkValueDefined(bin.rhs, report_errors);
                    if (self.classifyRefUndef(bin.lhs) != .defined) {
                        try self.undef_values.put(self.arena, inst, .full_undef);
                    }
                    try self.recordWildcardOrigin(inst, bin.lhs);
                    try self.propagatePtrFlags(inst, bin.lhs);
                    const lhs_mal = try self.getPtrMalEmptyPaths(bin.lhs);
                    const stripped_mal = try self.stripMalPathsAtElem(lhs_mal, null);
                    if (stripped_mal.len > 0) {
                        try self.mal_empty_aggs.put(self.arena, inst, stripped_mal);
                    }
                },
                .ptr_add, .ptr_sub, .slice => {
                    const bin = air.extraData(Air.Bin, data.ty_pl.payload).data;
                    try self.checkValueDefined(bin.lhs, report_errors);
                    try self.checkValueDefined(bin.rhs, report_errors);
                    if (self.classifyRefUndef(bin.lhs) != .defined) {
                        try self.undef_values.put(self.arena, inst, .full_undef);
                    }
                    try self.recordOrigin(inst, bin.lhs, true, true);
                    try self.propagatePtrFlags(inst, bin.lhs);
                },
                .select => {
                    try self.checkValueDefined(data.pl_op.operand, report_errors);
                    const bin = air.extraData(Air.Bin, data.pl_op.payload).data;
                    const joined_origins = try OriginList.join(self.arena, self.getOrigins(bin.lhs), self.getOrigins(bin.rhs));
                    if (!joined_origins.isEmpty()) {
                        try self.ptr_origins.put(self.arena, inst, joined_origins);
                    }
                    const sel_mal = try joinMalPaths(self.arena, try self.getMalEmptyPaths(bin.lhs), try self.getMalEmptyPaths(bin.rhs));
                    if (sel_mal.len > 0) try self.mal_empty_aggs.put(self.arena, inst, sel_mal);
                    const sel_pts = try joinAggPtrTargets(
                        self.arena,
                        if (bin.lhs.toIndex()) |li| (self.agg_ptr_targets.get(li) orelse &.{}) else &.{},
                        if (bin.rhs.toIndex()) |ri| (self.agg_ptr_targets.get(ri) orelse &.{}) else &.{},
                    );
                    if (sel_pts.len > 0) try self.agg_ptr_targets.put(self.arena, inst, sel_pts);
                    try self.propagatePtrFlags(inst, bin.lhs);
                    try self.propagatePtrFlags(inst, bin.rhs);
                    const sel_undef = joinUndef(self.classifyRefUndef(bin.lhs), self.classifyRefUndef(bin.rhs));
                    if (sel_undef != .defined) {
                        try self.undef_values.put(self.arena, inst, sel_undef);
                    }
                    const sel_undef_paths = try joinMalPaths(
                        self.arena,
                        try self.getUndefFieldPaths(bin.lhs),
                        try self.getUndefFieldPaths(bin.rhs),
                    );
                    if (sel_undef_paths.len > 0) {
                        try self.undef_field_paths.put(self.arena, inst, sel_undef_paths);
                    }
                },

                // Aggregate / composite constructors (track internal undef)
                .aggregate_init => {
                    const agg_ty = data.ty_pl.ty;
                    const len = @as(usize, @intCast(agg_ty.arrayLen(self.zcu)));
                    const elems: []const Air.Inst.Ref = @ptrCast(air.extra.items[data.ty_pl.payload..][0..len]);
                    if (self.cur_is_zest and isOutSliceStructType(self.zcu, agg_ty)) {
                        if (structFieldIndexByName(self.zcu, agg_ty, "buf")) |buf_idx| {
                            if (buf_idx < elems.len) {
                                try self.checkValueDefined(elems[buf_idx], report_errors);
                                const pos_is_zero = if (structFieldIndexByName(self.zcu, agg_ty, "pos")) |pos_idx| blk: {
                                    if (pos_idx < elems.len) {
                                        if (elems[pos_idx].toInterned()) |pos_ip| {
                                            break :blk isIpZeroInt(self.zcu, pos_ip);
                                        }
                                    }
                                    break :blk false;
                                } else false;
                                if (!pos_is_zero) {
                                    try self.checkRead(state, elems[buf_idx], report_errors);
                                }
                            }
                        }
                    }
                    var any_undef = false;
                    var all_full_undef = len > 0;
                    var mal_paths: std.ArrayList(MalFieldPath) = .empty;
                    var undef_paths_out: std.ArrayList(MalFieldPath) = .empty;
                    var ptr_targets: std.ArrayList(AggPtrTarget) = .empty;
                    const is_ba_agg = isBoundedArrayStructType(self.zcu, agg_ty);
                    for (elems, 0..) |elem, i| {
                        const elem_origins = self.getOrigins(elem);
                        const elem_mal_bytes = if (elem.toIndex()) |ei| self.mal_bytes_ptrs.contains(ei) else false;
                        const elem_always_uninit = try self.isRefAlwaysUninitPtr(elem);
                        const elem_inv = self.isRefInvariantFieldPtr(elem);
                        const elem_os_buf = self.isRefOutSliceBufFieldPtr(elem);
                        if (!elem_origins.isEmpty() or elem_mal_bytes or elem_always_uninit or elem_inv or elem_os_buf) {
                            try ptr_targets.append(self.arena, .{
                                .field_path = MalFieldPath.appendField(.{}, i),
                                .targets = elem_origins,
                                .is_mal_bytes = elem_mal_bytes,
                                .is_always_uninit = elem_always_uninit,
                                .is_invariant_field = elem_inv,
                                .is_out_slice_buf_field = elem_os_buf,
                            });
                        }
                        if (elem.toIndex()) |ei| {
                            if (self.agg_ptr_targets.get(ei)) |sub_targets| {
                                for (sub_targets) |st| {
                                    try ptr_targets.append(self.arena, .{
                                        .field_path = MalFieldPath.appendField(.{}, i).concat(st.field_path),
                                        .targets = st.targets,
                                        .is_mal_bytes = st.is_mal_bytes,
                                        .is_always_uninit = st.is_always_uninit,
                                        .is_invariant_field = st.is_invariant_field,
                                        .is_out_slice_buf_field = st.is_out_slice_buf_field,
                                    });
                                }
                            }
                        }
                        const kind = self.classifyRefUndef(elem);
                        if (kind != .defined) {
                            if (kind == .full_undef and isNonZestOpaqueCtxField(self.zcu, agg_ty, i)) {
                                all_full_undef = false;
                                continue;
                            }
                            if ((kind == .full_undef or is_ba_agg) and isMultiArrayListEmptyElem(self.zcu, agg_ty, i, Air.Inst.Ref, elems)) {
                                try mal_paths.append(self.arena, .{});
                                all_full_undef = false;
                                continue;
                            }
                            any_undef = true;
                            const elem_ups = try self.getUndefFieldPaths(elem);
                            if (kind == .full_undef or elem_ups.len == 0) {
                                try undef_paths_out.append(self.arena, MalFieldPath.appendField(.{}, i));
                            } else {
                                for (elem_ups) |ep| {
                                    try undef_paths_out.append(self.arena, MalFieldPath.appendField(.{}, i).concat(ep));
                                }
                            }
                        }
                        if (kind != .full_undef) all_full_undef = false;
                        for (try self.getMalEmptyPaths(elem)) |ep| {
                            try mal_paths.append(self.arena, MalFieldPath.appendField(.{}, i).concat(ep));
                        }
                    }
                    if (mal_paths.items.len > 0) {
                        try self.mal_empty_aggs.put(self.arena, inst, mal_paths.items);
                    }
                    if (ptr_targets.items.len > 0) {
                        try self.agg_ptr_targets.put(self.arena, inst, ptr_targets.items);
                    }
                    if (any_undef) {
                        try self.undef_values.put(self.arena, inst, if (all_full_undef) .full_undef else .partial_undef);
                    }
                    if (undef_paths_out.items.len > 0) {
                        try self.undef_field_paths.put(self.arena, inst, undef_paths_out.items);
                    }
                },
                .union_init => {
                    const ui = air.extraData(Air.UnionInit, data.ty_pl.payload).data;
                    const field_prefix = MalFieldPath.appendField(.{}, ui.field_index);
                    const init_mal = try self.getMalEmptyPaths(ui.init);
                    if (init_mal.len > 0) {
                        var mal_paths: std.ArrayList(MalFieldPath) = .empty;
                        for (init_mal) |ep| {
                            try mal_paths.append(self.arena, field_prefix.concat(ep));
                        }
                        if (mal_paths.items.len > 0) {
                            try self.mal_empty_aggs.put(self.arena, inst, mal_paths.items);
                        }
                    }
                    var ptr_targets: std.ArrayList(AggPtrTarget) = .empty;
                    const init_origins = self.getOrigins(ui.init);
                    const init_mal_bytes = if (ui.init.toIndex()) |ii| self.mal_bytes_ptrs.contains(ii) else false;
                    const init_always_uninit = try self.isRefAlwaysUninitPtr(ui.init);
                    const init_inv = self.isRefInvariantFieldPtr(ui.init);
                    const init_os_buf = self.isRefOutSliceBufFieldPtr(ui.init);
                    if (!init_origins.isEmpty() or init_mal_bytes or init_always_uninit or init_inv or init_os_buf) {
                        try ptr_targets.append(self.arena, .{
                            .field_path = field_prefix,
                            .targets = init_origins,
                            .is_mal_bytes = init_mal_bytes,
                            .is_always_uninit = init_always_uninit,
                            .is_invariant_field = init_inv,
                            .is_out_slice_buf_field = init_os_buf,
                        });
                    }
                    if (ui.init.toIndex()) |ii| {
                        if (self.agg_ptr_targets.get(ii)) |sub_targets| {
                            for (sub_targets) |st| {
                                try ptr_targets.append(self.arena, .{
                                    .field_path = field_prefix.concat(st.field_path),
                                    .targets = st.targets,
                                    .is_mal_bytes = st.is_mal_bytes,
                                    .is_always_uninit = st.is_always_uninit,
                                    .is_invariant_field = st.is_invariant_field,
                                    .is_out_slice_buf_field = st.is_out_slice_buf_field,
                                });
                            }
                        }
                    }
                    if (ptr_targets.items.len > 0) {
                        try self.agg_ptr_targets.put(self.arena, inst, ptr_targets.items);
                    }
                    const init_kind = self.classifyRefUndef(ui.init);
                    if (init_kind != .defined) {
                        try self.undef_values.put(self.arena, inst, .partial_undef);
                        var up_out: std.ArrayList(MalFieldPath) = .empty;
                        const init_ups = try self.getUndefFieldPaths(ui.init);
                        if (init_kind == .full_undef or init_ups.len == 0) {
                            try up_out.append(self.arena, field_prefix);
                        } else {
                            for (init_ups) |ep| {
                                try up_out.append(self.arena, field_prefix.concat(ep));
                            }
                        }
                        try self.undef_field_paths.put(self.arena, inst, up_out.items);
                    }
                },
                .splat => {
                    const op = data.ty_op.operand;
                    const kind = self.classifyRefUndef(op);
                    const wild_prefix = MalFieldPath.appendWildcard(.{});
                    if (kind != .defined) {
                        try self.undef_values.put(self.arena, inst, kind);
                        var up_out: std.ArrayList(MalFieldPath) = .empty;
                        const op_ups = try self.getUndefFieldPaths(op);
                        if (kind == .full_undef or op_ups.len == 0) {
                            try up_out.append(self.arena, wild_prefix);
                        } else {
                            for (op_ups) |ep| {
                                try up_out.append(self.arena, wild_prefix.concat(ep));
                            }
                        }
                        try self.undef_field_paths.put(self.arena, inst, up_out.items);
                    }
                    const mal_eps = try self.getMalEmptyPaths(op);
                    if (mal_eps.len > 0) {
                        var splat_mal: std.ArrayList(MalFieldPath) = .empty;
                        for (mal_eps) |ep| {
                            try splat_mal.append(self.arena, wild_prefix.concat(ep));
                        }
                        if (splat_mal.items.len > 0) {
                            try self.mal_empty_aggs.put(self.arena, inst, splat_mal.items);
                        }
                    }
                    var splat_pts: std.ArrayList(AggPtrTarget) = .empty;
                    const op_origins = self.getOrigins(op);
                    const op_mal_bytes = if (op.toIndex()) |oi| self.mal_bytes_ptrs.contains(oi) else false;
                    const op_always_uninit = try self.isRefAlwaysUninitPtr(op);
                    const op_inv = self.isRefInvariantFieldPtr(op);
                    const op_os_buf = self.isRefOutSliceBufFieldPtr(op);
                    if (!op_origins.isEmpty() or op_mal_bytes or op_always_uninit or op_inv or op_os_buf) {
                        try splat_pts.append(self.arena, .{
                            .field_path = wild_prefix,
                            .targets = op_origins,
                            .is_mal_bytes = op_mal_bytes,
                            .is_always_uninit = op_always_uninit,
                            .is_invariant_field = op_inv,
                            .is_out_slice_buf_field = op_os_buf,
                        });
                    }
                    if (op.toIndex()) |oi| {
                        if (self.agg_ptr_targets.get(oi)) |sub_pts| {
                            for (sub_pts) |st| {
                                try splat_pts.append(self.arena, .{
                                    .field_path = wild_prefix.concat(st.field_path),
                                    .targets = st.targets,
                                    .is_mal_bytes = st.is_mal_bytes,
                                    .is_always_uninit = st.is_always_uninit,
                                    .is_invariant_field = st.is_invariant_field,
                                    .is_out_slice_buf_field = st.is_out_slice_buf_field,
                                });
                            }
                        }
                    }
                    if (splat_pts.items.len > 0) {
                        try self.agg_ptr_targets.put(self.arena, inst, splat_pts.items);
                    }
                },
                .agg_field_val => {
                    const sf = air.extraData(Air.StructField, data.ty_pl.payload).data;
                    const agg_ty = air.typeOf(sf.struct_operand, ip);
                    const is_header_field = !isPoisonOrNone(agg_ty) and
                        agg_ty.zigTypeTag(self.zcu) == .@"struct" and
                        !agg_ty.isTuple(self.zcu) and
                        isMultiArrayListEmptyFieldHeader(self.zcu, agg_ty, sf.field_index, agg_ty.structFieldCount(self.zcu));
                    var is_mal_undef_field = false;
                    var is_untrusted_mal_field = false;
                    var is_untrusted_out_buf_field = false;
                    const mal_paths = try self.getMalEmptyPaths(sf.struct_operand);
                    const field_prefix = MalFieldPath.appendField(.{}, sf.field_index);
                    if (mal_paths.len > 0) {
                        var rem_paths: std.ArrayList(MalFieldPath) = .empty;
                        for (mal_paths) |mp| {
                            if (mp.len == 0) {
                                if (is_header_field) {
                                    is_mal_undef_field = true;
                                } else if (mp.truncated) {
                                    try rem_paths.append(self.arena, mp);
                                }
                            } else if (mp.stripPrefixWildcard(field_prefix)) |sub| {
                                try rem_paths.append(self.arena, sub);
                            }
                        }
                        if (rem_paths.items.len > 0) {
                            try self.mal_empty_aggs.put(self.arena, inst, rem_paths.items);
                        }
                    }
                    if (sf.struct_operand.toIndex()) |agg_inst| {
                        if (self.arg_untrusted_containers.contains(agg_inst)) {
                            if (is_header_field) {
                                is_untrusted_mal_field = true;
                            } else if (isOutSliceStructType(self.zcu, agg_ty) and sf.field_index < agg_ty.structFieldCount(self.zcu)) {
                                const fname = (agg_ty.structFieldName(sf.field_index, self.zcu).unwrap() orelse unreachable).toSlice(ip);
                                if (std.mem.eql(u8, fname, "buf")) is_untrusted_out_buf_field = true;
                            } else if (typeMayContainUntrustedZestContainer(self.zcu, air.typeOfIndex(inst, ip), 0)) {
                                try self.arg_untrusted_containers.put(self.arena, inst, {});
                            }
                        }
                    }
                    var rem_undef_paths: std.ArrayList(MalFieldPath) = .empty;
                    const parent_ups = try self.getUndefFieldPaths(sf.struct_operand);
                    for (parent_ups) |up| {
                        if (up.len == 0) {
                            try rem_undef_paths.append(self.arena, up);
                        } else if (up.stripPrefixWildcard(field_prefix)) |sub| {
                            try rem_undef_paths.append(self.arena, sub);
                        }
                    }
                    const field_kind: UndefKind = fk: {
                        if (is_mal_undef_field or is_untrusted_mal_field) break :fk .full_undef;
                        if (sf.struct_operand.toIndex()) |agg_inst| {
                            if (tags[@backingInt(agg_inst)] == .aggregate_init) {
                                const agg_pl = datas[@backingInt(agg_inst)].ty_pl;
                                const init_agg_ty = agg_pl.ty;
                                const len = @as(usize, @intCast(init_agg_ty.arrayLen(self.zcu)));
                                if (sf.field_index < len) {
                                    const elems: []const Air.Inst.Ref = @ptrCast(air.extra.items[agg_pl.payload..][0..len]);
                                    const k = self.classifyRefUndef(elems[sf.field_index]);
                                    if (k == .full_undef and isNonZestOpaqueCtxField(self.zcu, init_agg_ty, sf.field_index)) {
                                        break :fk .defined;
                                    }
                                    break :fk k;
                                }
                            }
                        } else if (sf.struct_operand.toInterned()) |ip_idx| {
                            const ip_key = ip.indexToKey(ip_idx);
                            if (ip.isUndef(ip_idx)) break :fk .full_undef;
                            if (ip_key == .aggregate) {
                                switch (ip_key.aggregate.storage) {
                                    .bytes => break :fk .defined,
                                    .repeated_elem => |elem| break :fk classifyIpUndef(self.zcu, elem),
                                    .elems => |elems| if (sf.field_index < elems.len) {
                                        const ip_agg_ty: Type = .fromInterned(ip_key.aggregate.ty);
                                        const k = classifyIpUndef(self.zcu, elems[sf.field_index]);
                                        if (k == .full_undef and isNonZestOpaqueCtxField(self.zcu, ip_agg_ty, sf.field_index)) {
                                            break :fk .defined;
                                        }
                                        break :fk k;
                                    },
                                }
                            }
                        }
                        const parent_kind = self.classifyRefUndef(sf.struct_operand);
                        if (parent_kind == .full_undef) break :fk .full_undef;
                        if (rem_undef_paths.items.len > 0) {
                            for (rem_undef_paths.items) |rp| {
                                if (rp.len == 0) break :fk parent_kind;
                            }
                            break :fk .partial_undef;
                        }
                        break :fk .defined;
                    };
                    if (is_mal_undef_field or is_untrusted_mal_field) {
                        try self.mal_bytes_ptrs.put(self.arena, inst, {});
                    }
                    if (is_untrusted_mal_field or is_untrusted_out_buf_field) {
                        try self.always_uninit_ptrs.put(self.arena, inst, {});
                    }
                    if (sf.struct_operand.toIndex()) |agg_inst| {
                        try self.propagateAggPtrTargetsThroughPrefix(inst, agg_inst, field_prefix);
                    }
                    if (field_kind != .defined) {
                        try self.undef_values.put(self.arena, inst, field_kind);
                    }
                    if (rem_undef_paths.items.len > 0) {
                        try self.undef_field_paths.put(self.arena, inst, rem_undef_paths.items);
                    }
                },
                .array_elem_val => {
                    try self.checkValueDefined(data.bin_op.rhs, report_errors);
                    const idx_const: ?u64 = if (data.bin_op.rhs.toInterned()) |idx_ip| blk: {
                        if (!ip.isUndef(idx_ip) and ip.indexToKey(idx_ip) == .int) {
                            break :blk Value.fromInterned(idx_ip).getUnsignedInt(self.zcu);
                        }
                        break :blk null;
                    } else null;
                    const elem_prefix: ?MalFieldPath = if (idx_const) |iv|
                        (if (iv < WILD_ELEM) MalFieldPath.appendField(.{}, @intCast(iv)) else null)
                    else
                        MalFieldPath.appendWildcard(.{});
                    if (data.bin_op.lhs.toIndex()) |lhs_inst| {
                        if (elem_prefix) |pfx| {
                            try self.propagateAggPtrTargetsThroughPrefix(inst, lhs_inst, pfx);
                        }
                        if (self.arg_untrusted_containers.contains(lhs_inst) and
                            typeMayContainUntrustedZestContainer(self.zcu, air.typeOfIndex(inst, ip), 0))
                        {
                            try self.arg_untrusted_containers.put(self.arena, inst, {});
                        }
                    }
                    const lhs_mal = try self.getMalEmptyPaths(data.bin_op.lhs);
                    if (lhs_mal.len > 0) {
                        var rem: std.ArrayList(MalFieldPath) = .empty;
                        for (lhs_mal) |mp| {
                            if (mp.len == 0) {
                                try rem.append(self.arena, mp);
                            } else if (idx_const) |iv| {
                                if (iv < WILD_ELEM) {
                                    const prefix = MalFieldPath.appendField(.{}, @intCast(iv));
                                    if (mp.stripPrefixWildcard(prefix)) |sub| {
                                        try rem.append(self.arena, sub);
                                    }
                                }
                            } else {
                                var sub: MalFieldPath = .{ .len = mp.len - 1, .truncated = mp.truncated };
                                for (0..sub.len) |i| {
                                    sub.elems[i] = mp.elems[i + 1];
                                }
                                try rem.append(self.arena, sub);
                            }
                        }
                        if (rem.items.len > 0) {
                            try self.mal_empty_aggs.put(self.arena, inst, rem.items);
                        }
                    }
                    var rem_ups: std.ArrayList(MalFieldPath) = .empty;
                    for (try self.getUndefFieldPaths(data.bin_op.lhs)) |up| {
                        if (up.len == 0) {
                            try rem_ups.append(self.arena, up);
                        } else if (elem_prefix) |pfx| {
                            if (up.stripPrefixWildcard(pfx)) |sub| {
                                try rem_ups.append(self.arena, sub);
                            }
                        }
                    }
                    const lhs_kind = self.classifyRefUndef(data.bin_op.lhs);
                    if (lhs_kind != .defined) {
                        const elem_kind: UndefKind = ek: {
                            if (lhs_kind == .full_undef) break :ek .full_undef;
                            if (idx_const) |idx_val| {
                                if (data.bin_op.lhs.toIndex()) |agg_inst| {
                                    if (tags[@backingInt(agg_inst)] == .aggregate_init) {
                                        const agg_pl = datas[@backingInt(agg_inst)].ty_pl;
                                        const len = @as(usize, @intCast(agg_pl.ty.arrayLen(self.zcu)));
                                        if (idx_val < len) {
                                            const elems: []const Air.Inst.Ref = @ptrCast(air.extra.items[agg_pl.payload..][0..len]);
                                            break :ek self.classifyRefUndef(elems[@intCast(idx_val)]);
                                        }
                                    }
                                } else if (data.bin_op.lhs.toInterned()) |ip_idx| {
                                    const ip_key = ip.indexToKey(ip_idx);
                                    if (ip_key == .aggregate) {
                                        switch (ip_key.aggregate.storage) {
                                            .bytes => break :ek .defined,
                                            .repeated_elem => |elem| break :ek classifyIpUndef(self.zcu, elem),
                                            .elems => |elems| if (idx_val < elems.len) {
                                                break :ek classifyIpUndef(self.zcu, elems[@intCast(idx_val)]);
                                            },
                                        }
                                    }
                                }
                            }
                            if (rem_ups.items.len > 0) {
                                for (rem_ups.items) |rp| {
                                    if (rp.len == 0) break :ek lhs_kind;
                                }
                                break :ek .partial_undef;
                            }
                            if (idx_const == null) break :ek lhs_kind;
                            break :ek .defined;
                        };
                        if (elem_kind != .defined) {
                            try self.undef_values.put(self.arena, inst, elem_kind);
                        }
                    }
                    if (rem_ups.items.len > 0) {
                        try self.undef_field_paths.put(self.arena, inst, rem_ups.items);
                    }
                },

                // Writes
                .store,
                .store_safe,
                .atomic_store_unordered,
                .atomic_store_monotonic,
                .atomic_store_release,
                .atomic_store_seq_cst,
                => {
                    try self.checkValueDefined(data.bin_op.lhs, report_errors);
                    const rhs_kind = self.classifyRefUndef(data.bin_op.rhs);
                    const rhs_undef_paths = try self.getUndefFieldPaths(data.bin_op.rhs);
                    const rhs_is_mal_bytes = if (data.bin_op.rhs.toIndex()) |ri| self.mal_bytes_ptrs.contains(ri) else false;
                    const rhs_is_always_uninit = try self.isRefAlwaysUninitPtr(data.bin_op.rhs);
                    const rhs_is_invariant_field = self.isRefInvariantFieldPtr(data.bin_op.rhs);
                    const rhs_is_out_slice_buf_field = self.isRefOutSliceBufFieldPtr(data.bin_op.rhs);
                    const rhs_origins = self.getOrigins(data.bin_op.rhs);

                    // Allow first-time RLS field initialization on fresh local OutSlice/BoundedArray slots,
                    // while rejecting post-init direct mutations of invariant container fields.
                    var rls_ba_undef_buf = false;
                    var is_rls_container_init = false;
                    if (self.cur_is_zest) {
                        if (data.bin_op.lhs.toIndex()) |lhs_inst| {
                            const lhs_tag = tags[@backingInt(lhs_inst)];
                            const field_info: ?struct { base: Air.Inst.Ref, idx: usize } = switch (lhs_tag) {
                                .struct_field_ptr_index_0 => .{ .base = datas[@backingInt(lhs_inst)].ty_op.operand, .idx = 0 },
                                .struct_field_ptr_index_1 => .{ .base = datas[@backingInt(lhs_inst)].ty_op.operand, .idx = 1 },
                                .struct_field_ptr_index_2 => .{ .base = datas[@backingInt(lhs_inst)].ty_op.operand, .idx = 2 },
                                .struct_field_ptr_index_3 => .{ .base = datas[@backingInt(lhs_inst)].ty_op.operand, .idx = 3 },
                                .struct_field_ptr => blk: {
                                    const sf_d = air.extraData(Air.StructField, datas[@backingInt(lhs_inst)].ty_pl.payload).data;
                                    break :blk .{ .base = sf_d.struct_operand, .idx = sf_d.field_index };
                                },
                                else => null,
                            };
                            if (field_info) |fi| {
                                const base_origins = self.getOrigins(fi.base);
                                if (base_origins.count() == 1) {
                                    const bo = base_origins.first.?;
                                    if (!bo.is_partial and !bo.has_untracked_offset and bo.alloc_idx < state.items.len) {
                                        const bslot = &state.items[bo.alloc_idx];
                                        const bty = air.typeOf(fi.base, ip);
                                        if (bslot.is_zest and !bslot.rls_finalized and !isPoisonOrNone(bty) and bty.zigTypeTag(self.zcu) == .pointer) {
                                            const agg_ty = bty.childType(self.zcu);
                                            const is_os = isOutSliceStructType(self.zcu, agg_ty);
                                            const is_ba = !is_os and isBoundedArrayStructType(self.zcu, agg_ty);
                                            if ((is_os or is_ba) and fi.idx < agg_ty.structFieldCount(self.zcu)) {
                                                const bit: u8 = @as(u8, 1) << @intCast(@min(fi.idx, 7));
                                                if ((bslot.rls_field_mask & bit) == 0) {
                                                    bslot.rls_field_mask |= bit;
                                                    is_rls_container_init = true;
                                                    const fname = (agg_ty.structFieldName(fi.idx, self.zcu).unwrap() orelse unreachable).toSlice(ip);
                                                    if (is_os) {
                                                        if (std.mem.eql(u8, fname, "buf")) {
                                                            try self.checkValueDefined(data.bin_op.rhs, report_errors);
                                                            var buf_uninit = rhs_is_always_uninit or rhs_is_mal_bytes;
                                                            if (!buf_uninit) {
                                                                var rbuf: [MAX_ORIGINS]PtrOrigin = undefined;
                                                                for (rhs_origins.slice(&rbuf)) |ro| {
                                                                    if (ro.alloc_idx < state.items.len and state.items[ro.alloc_idx].state != .init) {
                                                                        buf_uninit = true;
                                                                        break;
                                                                    }
                                                                }
                                                            }
                                                            if (buf_uninit) bslot.rls_uninit_buf = true;
                                                            if (bslot.rls_nonzero_len) {
                                                                try self.checkRead(state, data.bin_op.rhs, report_errors);
                                                            }
                                                        } else if (std.mem.eql(u8, fname, "pos")) {
                                                            const is_zero = if (data.bin_op.rhs.toInterned()) |rip| isIpZeroInt(self.zcu, rip) else false;
                                                            if (!is_zero) {
                                                                bslot.rls_nonzero_len = true;
                                                                if (bslot.rls_uninit_buf and report_errors) {
                                                                    return reportError(
                                                                        self.zcu,
                                                                        self.anal_unit,
                                                                        self.resolveLoc(self.currentLoc()),
                                                                        null,
                                                                        "zest.uninit.read: read of uninitialized buffer",
                                                                        .{},
                                                                    );
                                                                }
                                                            }
                                                        }
                                                    } else if (is_ba) {
                                                        if (std.mem.eql(u8, fname, "buffer")) {
                                                            if (rhs_kind != .defined) {
                                                                bslot.rls_uninit_buf = true;
                                                                if (bslot.rls_nonzero_len and report_errors) {
                                                                    return reportError(
                                                                        self.zcu,
                                                                        self.anal_unit,
                                                                        self.resolveLoc(self.currentLoc()),
                                                                        null,
                                                                        "zest.uninit.read: read of undefined value",
                                                                        .{},
                                                                    );
                                                                }
                                                                rls_ba_undef_buf = true;
                                                            }
                                                        } else if (std.mem.eql(u8, fname, "len")) {
                                                            const is_zero = if (data.bin_op.rhs.toInterned()) |rip| isIpZeroInt(self.zcu, rip) else false;
                                                            if (!is_zero) {
                                                                bslot.rls_nonzero_len = true;
                                                                if (bslot.rls_uninit_buf and report_errors) {
                                                                    return reportError(
                                                                        self.zcu,
                                                                        self.anal_unit,
                                                                        self.resolveLoc(self.currentLoc()),
                                                                        null,
                                                                        "zest.uninit.read: read of undefined value",
                                                                        .{},
                                                                    );
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            if (!is_rls_container_init and report_errors and self.invariant_field_ptrs.contains(lhs_inst)) {
                                return reportError(
                                    self.zcu,
                                    self.anal_unit,
                                    self.resolveLoc(self.currentLoc()),
                                    null,
                                    "zest.uninit.read: direct mutation of internal container field breaks initialized-prefix invariant",
                                    .{},
                                );
                            }
                        }
                    }

                    const effective_write_kind: UndefKind = if (rls_ba_undef_buf) .defined else rhs_kind;
                    const effective_write_paths: []const MalFieldPath = if (rls_ba_undef_buf) &.{} else rhs_undef_paths;
                    try self.applyWrite(
                        state,
                        data.bin_op.lhs,
                        effective_write_kind,
                        effective_write_paths,
                        rhs_origins,
                        rhs_is_mal_bytes,
                        rhs_is_always_uninit,
                        rhs_is_invariant_field,
                        rhs_is_out_slice_buf_field,
                    );
                    const lhs_origin_list = self.getOrigins(data.bin_op.lhs);
                    if (!lhs_origin_list.isEmpty()) {
                        var rhs_mal_list: std.ArrayList(MalFieldPath) = .empty;
                        try rhs_mal_list.appendSlice(self.arena, try self.getMalEmptyPaths(data.bin_op.rhs));
                        if (data.bin_op.rhs.toInterned()) |rhs_ip| {
                            const rhs_ip_ty = Value.fromInterned(rhs_ip).typeOf(self.zcu);
                            if (rhs_ip_ty.zigTypeTag(self.zcu) == .pointer) {
                                try self.collectIpPtrMalEmptyPaths(rhs_ip, null, &rhs_mal_list, 0);
                            }
                        }
                        const rhs_is_untrusted = if (data.bin_op.rhs.toIndex()) |ri|
                            self.arg_untrusted_containers.contains(ri)
                        else
                            false;
                        const rhs_ty = air.typeOf(data.bin_op.rhs, ip);
                        var untrusted_out_buf_paths: std.ArrayList(MalFieldPath) = .empty;
                        if (rhs_is_untrusted) {
                            try self.collectTypeZestContainerPaths(rhs_ty, .{}, &rhs_mal_list, &untrusted_out_buf_paths, 0);
                        }
                        const rhs_mal = rhs_mal_list.items;
                        var lbuf: [MAX_ORIGINS]PtrOrigin = undefined;
                        const lhs_origins = lhs_origin_list.slice(&lbuf);
                        const single_lhs = lhs_origins.len == 1;
                        for (lhs_origins) |origin| {
                            const is_exact = single_lhs and !origin.field_path.hasWildcard() and !origin.has_untracked_offset;
                            if (!origin.is_partial and origin.alloc_idx < state.items.len) {
                                state.items[origin.alloc_idx].rls_finalized = true;
                            }
                            if (rls_ba_undef_buf and origin.alloc_idx < state.items.len) {
                                const ba_empty = [1]MalFieldPath{.{}};
                                try self.mergeMalPathsAtWildcardOrigin(state, .{ .alloc_idx = origin.alloc_idx, .is_partial = false }, &ba_empty);
                            } else if (is_exact) {
                                if (data.bin_op.lhs.toIndex()) |lhs_inst| {
                                    if (self.mal_bytes_ptrs.contains(lhs_inst) and rhs_kind == .defined and
                                        tags[@backingInt(lhs_inst)] != .ptr_elem_ptr and tags[@backingInt(lhs_inst)] != .slice_elem_ptr)
                                    {
                                        try self.clearMalPathsUnder(state, origin.alloc_idx, origin.field_path);
                                    }
                                }
                                try self.setMalPathsAtOrigin(state, origin, rhs_mal);
                            } else if (rhs_mal.len > 0) {
                                try self.mergeMalPathsAtWildcardOrigin(state, origin, rhs_mal);
                            }

                            if (origin.alloc_idx < state.items.len) {
                                const store_path = origin.effectiveFieldPath();
                                var kept_pts: std.ArrayList(AggPtrTarget) = .empty;
                                for (state.items[origin.alloc_idx].field_ptr_targets) |existing| {
                                    if (is_exact and store_path.hasExactPrefix(existing.field_path)) continue;
                                    try kept_pts.append(self.arena, existing);
                                }
                                if (data.bin_op.rhs.toIndex()) |ri| {
                                    if (self.agg_ptr_targets.get(ri)) |rhs_pts| {
                                        for (rhs_pts) |rpt| {
                                            try kept_pts.append(self.arena, .{
                                                .field_path = store_path.concat(rpt.field_path),
                                                .targets = rpt.targets,
                                                .is_mal_bytes = rpt.is_mal_bytes,
                                                .is_always_uninit = rpt.is_always_uninit,
                                                .is_invariant_field = rpt.is_invariant_field,
                                                .is_out_slice_buf_field = rpt.is_out_slice_buf_field,
                                            });
                                        }
                                    }
                                }
                                for (untrusted_out_buf_paths.items) |obp| {
                                    try kept_pts.append(self.arena, .{
                                        .field_path = store_path.concat(obp),
                                        .targets = .{},
                                        .is_mal_bytes = false,
                                        .is_always_uninit = true,
                                    });
                                }
                                if (!rhs_origins.isEmpty() or rhs_is_mal_bytes or rhs_is_always_uninit or rhs_is_invariant_field or rhs_is_out_slice_buf_field) {
                                    try kept_pts.append(self.arena, .{
                                        .field_path = store_path,
                                        .targets = rhs_origins,
                                        .is_mal_bytes = rhs_is_mal_bytes,
                                        .is_always_uninit = rhs_is_always_uninit,
                                        .is_invariant_field = rhs_is_invariant_field,
                                        .is_out_slice_buf_field = rhs_is_out_slice_buf_field,
                                    });
                                }
                                state.items[origin.alloc_idx].field_ptr_targets = kept_pts.items;
                                if (!origin.is_partial) {
                                    state.items[origin.alloc_idx].ptr_target_is_untrusted_container =
                                        if (single_lhs) rhs_is_untrusted else (state.items[origin.alloc_idx].ptr_target_is_untrusted_container or rhs_is_untrusted);
                                }
                            }
                        }
                    }
                },
                .memset, .memset_safe => {
                    try self.checkValueDefined(data.bin_op.lhs, report_errors);
                    try self.applyWrite(state, data.bin_op.lhs, self.classifyRefUndef(data.bin_op.rhs), &.{}, .{}, false, false, false, false);
                },
                .memcpy, .memmove => {
                    try self.checkValueDefined(data.bin_op.lhs, report_errors);
                    try self.checkValueDefined(data.bin_op.rhs, report_errors);
                    try self.checkRead(state, data.bin_op.rhs, report_errors);
                    try self.applyWrite(state, data.bin_op.lhs, .defined, &.{}, .{}, false, false, false, false);
                    const dst_origin_list = self.getOrigins(data.bin_op.lhs);
                    if (!dst_origin_list.isEmpty()) {
                        var dbuf: [MAX_ORIGINS]PtrOrigin = undefined;
                        const dst_origins = dst_origin_list.slice(&dbuf);
                        const single_dst = dst_origins.len == 1;
                        for (dst_origins) |dst_origin| {
                            const src_mal = try self.getMemcpySrcMalPaths(state, data.bin_op.rhs, dst_origin.has_untracked_offset);
                            const is_exact = single_dst and !dst_origin.has_untracked_offset and !dst_origin.field_path.hasWildcard();
                            if (is_exact) {
                                try self.setMalPathsAtOrigin(state, dst_origin, src_mal);
                            } else if (src_mal.len > 0) {
                                try self.mergeMalPathsAtWildcardOrigin(state, dst_origin, src_mal);
                            }
                            if (dst_origin.alloc_idx < state.items.len) {
                                state.items[dst_origin.alloc_idx].rls_finalized = true;
                                const src_pts = try self.getMemcpySrcFieldPtrTargets(state, data.bin_op.rhs, dst_origin.has_untracked_offset);
                                const dst_path = dst_origin.effectiveFieldPath();
                                var kept_pts: std.ArrayList(AggPtrTarget) = .empty;
                                for (state.items[dst_origin.alloc_idx].field_ptr_targets) |existing| {
                                    if (is_exact and dst_path.hasExactPrefix(existing.field_path)) continue;
                                    try kept_pts.append(self.arena, existing);
                                }
                                for (src_pts) |spt| {
                                    try kept_pts.append(self.arena, .{
                                        .field_path = dst_path.concat(spt.field_path),
                                        .targets = spt.targets,
                                        .is_mal_bytes = spt.is_mal_bytes,
                                        .is_always_uninit = spt.is_always_uninit,
                                        .is_invariant_field = spt.is_invariant_field,
                                        .is_out_slice_buf_field = spt.is_out_slice_buf_field,
                                    });
                                }
                                state.items[dst_origin.alloc_idx].field_ptr_targets = kept_pts.items;
                            }
                        }
                    }
                },

                // Reads
                .load => {
                    try self.checkValueDefined(data.ty_op.operand, report_errors);
                    try self.checkRead(state, data.ty_op.operand, report_errors);
                    if (data.ty_op.operand.toIndex()) |op_inst| {
                        if (self.arg_untrusted_containers.contains(op_inst)) {
                            try self.arg_untrusted_containers.put(self.arena, inst, {});
                        }
                        if (self.out_slice_buf_field_ptrs.contains(op_inst)) {
                            try self.always_uninit_ptrs.put(self.arena, inst, {});
                        }
                    }
                    const op_origins = self.getOrigins(data.ty_op.operand);
                    if (!op_origins.isEmpty()) {
                        var obuf: [MAX_ORIGINS]PtrOrigin = undefined;
                        var merged_targets: OriginList = .{};
                        var loaded_pts: std.ArrayList(AggPtrTarget) = .empty;
                        var loaded_mal: std.ArrayList(MalFieldPath) = .empty;
                        var loaded_undef_paths: std.ArrayList(MalFieldPath) = .empty;
                        for (op_origins.slice(&obuf)) |origin| {
                            if (origin.alloc_idx < state.items.len) {
                                state.items[origin.alloc_idx].rls_finalized = true;
                            }
                            if (!origin.is_partial and origin.alloc_idx < state.items.len) {
                                merged_targets = try OriginList.join(self.arena, merged_targets, state.items[origin.alloc_idx].ptr_targets);
                                if (state.items[origin.alloc_idx].ptr_target_is_mal_bytes) {
                                    try self.mal_bytes_ptrs.put(self.arena, inst, {});
                                }
                                if (state.items[origin.alloc_idx].ptr_target_is_always_uninit) {
                                    try self.always_uninit_ptrs.put(self.arena, inst, {});
                                }
                                if (state.items[origin.alloc_idx].ptr_target_is_invariant_field) {
                                    try self.invariant_field_ptrs.put(self.arena, inst, {});
                                }
                                if (state.items[origin.alloc_idx].ptr_target_is_out_slice_buf_field) {
                                    try self.out_slice_buf_field_ptrs.put(self.arena, inst, {});
                                }
                                if (state.items[origin.alloc_idx].ptr_target_is_untrusted_container) {
                                    try self.arg_untrusted_containers.put(self.arena, inst, {});
                                }
                            }
                            const eff_path = origin.effectiveFieldPath();
                            if (origin.alloc_idx < state.items.len and
                                state.items[origin.alloc_idx].field_ptr_targets.len > 0)
                            {
                                for (state.items[origin.alloc_idx].field_ptr_targets) |fpt| {
                                    if (fpt.field_path.len == eff_path.len and fpt.field_path.matchesPrefixWildcard(eff_path)) {
                                        merged_targets = try OriginList.join(self.arena, merged_targets, fpt.targets);
                                        if (fpt.is_mal_bytes) {
                                            try self.mal_bytes_ptrs.put(self.arena, inst, {});
                                        }
                                        if (fpt.is_always_uninit) {
                                            try self.always_uninit_ptrs.put(self.arena, inst, {});
                                        }
                                        if (fpt.is_invariant_field) {
                                            try self.invariant_field_ptrs.put(self.arena, inst, {});
                                        }
                                        if (fpt.is_out_slice_buf_field) {
                                            try self.out_slice_buf_field_ptrs.put(self.arena, inst, {});
                                        }
                                    } else if (fpt.field_path.stripPrefixWildcard(eff_path)) |sub| {
                                        try loaded_pts.append(self.arena, .{
                                            .field_path = sub,
                                            .targets = fpt.targets,
                                            .is_mal_bytes = fpt.is_mal_bytes,
                                            .is_always_uninit = fpt.is_always_uninit,
                                            .is_invariant_field = fpt.is_invariant_field,
                                            .is_out_slice_buf_field = fpt.is_out_slice_buf_field,
                                        });
                                    }
                                }
                            }
                            if (origin.alloc_idx < state.items.len and
                                state.items[origin.alloc_idx].mal_undef_paths.len > 0)
                            {
                                for (state.items[origin.alloc_idx].mal_undef_paths) |mp| {
                                    if (mp.stripPrefixWildcard(eff_path)) |sub| {
                                        try loaded_mal.append(self.arena, sub);
                                    } else if (mp.truncated and mp.len < eff_path.len and mp.matchesPrefixWildcard(eff_path)) {
                                        try loaded_mal.append(self.arena, .{ .truncated = true });
                                    }
                                }
                            }
                            if (origin.alloc_idx < state.items.len and
                                state.items[origin.alloc_idx].has_exact_field_undefs and
                                state.items[origin.alloc_idx].undef_paths.len > 0)
                            {
                                for (state.items[origin.alloc_idx].undef_paths) |up| {
                                    if (up.stripPrefixWildcard(eff_path)) |sub| {
                                        try loaded_undef_paths.append(self.arena, sub);
                                    }
                                }
                            }
                        }
                        if (!merged_targets.isEmpty()) {
                            try self.ptr_origins.put(self.arena, inst, merged_targets);
                        }
                        if (loaded_pts.items.len > 0) {
                            try self.agg_ptr_targets.put(self.arena, inst, loaded_pts.items);
                        }
                        if (loaded_mal.items.len > 0) {
                            try self.mal_empty_aggs.put(self.arena, inst, loaded_mal.items);
                        }
                        if (loaded_undef_paths.items.len > 0) {
                            try self.undef_field_paths.put(self.arena, inst, loaded_undef_paths.items);
                        }
                    }
                },
                .ret_load => {
                    try self.checkValueDefined(data.un_op, report_errors);
                    try self.checkRead(state, data.un_op, report_errors);
                    return .terminated;
                },
                .atomic_load => {
                    try self.checkValueDefined(data.atomic_load.ptr, report_errors);
                    try self.checkRead(state, data.atomic_load.ptr, report_errors);
                },
                .atomic_rmw => {
                    try self.checkValueDefined(data.pl_op.operand, report_errors);
                    try self.checkRead(state, data.pl_op.operand, report_errors);
                },
                .cmpxchg_weak, .cmpxchg_strong => {
                    const cx = air.extraData(Air.Cmpxchg, data.ty_pl.payload).data;
                    try self.checkValueDefined(cx.ptr, report_errors);
                    try self.checkRead(state, cx.ptr, report_errors);
                },
                .slice_elem_val, .ptr_elem_val => {
                    try self.checkValueDefined(data.bin_op.lhs, report_errors);
                    try self.checkRead(state, data.bin_op.lhs, report_errors);
                    try self.checkValueDefined(data.bin_op.rhs, report_errors);
                    if (data.bin_op.lhs.toIndex()) |lhs_inst| {
                        const elem_ty = air.typeOfIndex(inst, ip);
                        if (self.arg_untrusted_containers.contains(lhs_inst) and
                            typeMayContainUntrustedZestContainer(self.zcu, elem_ty, 0))
                        {
                            try self.arg_untrusted_containers.put(self.arena, inst, {});
                            var ba_paths: std.ArrayList(MalFieldPath) = .empty;
                            var out_buf_paths: std.ArrayList(MalFieldPath) = .empty;
                            try self.collectTypeZestContainerPaths(elem_ty, .{}, &ba_paths, &out_buf_paths, 0);
                            if (ba_paths.items.len > 0) {
                                try self.mal_empty_aggs.put(self.arena, inst, ba_paths.items);
                            }
                            if (out_buf_paths.items.len > 0) {
                                const pts = try self.arena.alloc(AggPtrTarget, out_buf_paths.items.len);
                                for (out_buf_paths.items, 0..) |obp, oi| {
                                    pts[oi] = .{
                                        .field_path = obp,
                                        .targets = .{},
                                        .is_mal_bytes = false,
                                        .is_always_uninit = true,
                                    };
                                }
                                try self.agg_ptr_targets.put(self.arena, inst, pts);
                            }
                        }
                        try self.propagateAggPtrTargetsThroughPrefix(inst, lhs_inst, MalFieldPath.appendWildcard(.{}));
                    }
                },
                .is_null_ptr, .is_non_null_ptr, .is_err_ptr, .is_non_err_ptr => {
                    try self.checkValueDefined(data.un_op, report_errors);
                    try self.checkRead(state, data.un_op, report_errors);
                },
                .call, .call_always_tail, .call_never_tail, .call_never_inline => {
                    const call = air.unwrapCall(inst);
                    const ret_ty = air.typeOfIndex(inst, ip);
                    const is_out_slice_init = isOutSliceInitCall(self.zcu, call.callee, call.args, ret_ty);
                    const is_do_not_opt = isStdMemDoNotOptimizeAway(self.zcu, call.callee);
                    const orig_nav = resolveOrigCalleeNav(self.zcu, call.callee);
                    const is_std_callee = if (orig_nav) |n| isStdModNav(self.zcu, n) else false;
                    for (call.args, 0..) |arg, arg_idx| {
                        try self.checkValueDefined(arg, report_errors);
                        const arg_ty = air.typeOf(arg, ip);
                        if (arg_ty.isPtrAtRuntime(self.zcu) or arg_ty.isSlice(self.zcu)) {
                            if (!(is_out_slice_init and arg_idx == 0)) {
                                try self.checkRead(state, arg, report_errors);
                            }
                            {
                                var obuf: [MAX_ORIGINS]PtrOrigin = undefined;
                                for (self.getOrigins(arg).slice(&obuf)) |ao| {
                                    if (ao.alloc_idx < state.items.len) {
                                        state.items[ao.alloc_idx].rls_finalized = true;
                                    }
                                }
                            }
                            if (self.cur_is_zest and report_errors and !is_do_not_opt and
                                arg_ty.zigTypeTag(self.zcu) == .pointer and arg_ty.ptrIsMutable(self.zcu))
                            {
                                if (arg.toIndex()) |arg_inst| {
                                    if (self.invariant_field_ptrs.contains(arg_inst)) {
                                        return reportError(
                                            self.zcu,
                                            self.anal_unit,
                                            self.resolveLoc(self.currentLoc()),
                                            null,
                                            "zest.uninit.read: direct mutation of internal container field breaks initialized-prefix invariant",
                                            .{},
                                        );
                                    }
                                }
                            }
                            if (!is_do_not_opt and
                                arg_ty.zigTypeTag(self.zcu) == .pointer and
                                arg_ty.ptrSize(self.zcu) != .slice and
                                arg_ty.ptrIsMutable(self.zcu))
                            {
                                const recv_ty = arg_ty.childType(self.zcu);
                                if (isMultiArrayListStructType(self.zcu, recv_ty)) {
                                    const arg_origins = self.getOrigins(arg);
                                    if (arg_origins.count() == 1) {
                                        const origin = arg_origins.first.?;
                                        if (!origin.has_untracked_offset and !origin.field_path.hasWildcard()) {
                                            try self.clearMalPathsUnder(state, origin.alloc_idx, origin.field_path);
                                        }
                                    }
                                } else if (arg_idx == 0 and
                                    isBoundedArrayStructType(self.zcu, recv_ty) and
                                    isBoundedArrayShrinkCall(self.zcu, call.callee))
                                {
                                    const arg_origins = self.getOrigins(arg);
                                    var obuf: [MAX_ORIGINS]PtrOrigin = undefined;
                                    const origins = arg_origins.slice(&obuf);
                                    const single = origins.len == 1;
                                    const ba_empty = [1]MalFieldPath{.{}};
                                    for (origins) |origin| {
                                        if (single and !origin.has_untracked_offset and !origin.field_path.hasWildcard()) {
                                            try self.setMalPathsAtOrigin(state, origin, &ba_empty);
                                        } else {
                                            try self.mergeMalPathsAtWildcardOrigin(state, origin, &ba_empty);
                                        }
                                    }
                                } else if (!is_std_callee and typeMayContainUntrustedZestContainer(self.zcu, recv_ty, 0)) {
                                    var arg_ba_paths: std.ArrayList(MalFieldPath) = .empty;
                                    var arg_out_buf_paths: std.ArrayList(MalFieldPath) = .empty;
                                    try self.collectTypeZestContainerPaths(recv_ty, .{}, &arg_ba_paths, &arg_out_buf_paths, 0);
                                    const arg_origins = self.getOrigins(arg);
                                    var obuf: [MAX_ORIGINS]PtrOrigin = undefined;
                                    const origins = arg_origins.slice(&obuf);
                                    const single = origins.len == 1;
                                    for (origins) |origin| {
                                        if (arg_ba_paths.items.len > 0) {
                                            if (single and !origin.has_untracked_offset and !origin.field_path.hasWildcard()) {
                                                try self.setMalPathsAtOrigin(state, origin, arg_ba_paths.items);
                                            } else {
                                                try self.mergeMalPathsAtWildcardOrigin(state, origin, arg_ba_paths.items);
                                            }
                                        }
                                        if (arg_out_buf_paths.items.len > 0 and origin.alloc_idx < state.items.len) {
                                            const base_path = origin.effectiveFieldPath();
                                            var next_pts: std.ArrayList(AggPtrTarget) = .empty;
                                            try next_pts.appendSlice(self.arena, state.items[origin.alloc_idx].field_ptr_targets);
                                            for (arg_out_buf_paths.items) |obp| {
                                                const full_p = base_path.concat(obp);
                                                var updated = false;
                                                for (next_pts.items) |*existing| {
                                                    if (existing.field_path.eql(full_p)) {
                                                        existing.is_always_uninit = true;
                                                        updated = true;
                                                    }
                                                }
                                                if (!updated) {
                                                    try next_pts.append(self.arena, .{
                                                        .field_path = full_p,
                                                        .targets = .{},
                                                        .is_mal_bytes = false,
                                                        .is_always_uninit = true,
                                                    });
                                                }
                                            }
                                            state.items[origin.alloc_idx].field_ptr_targets = next_pts.items;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (is_out_slice_init) {
                        const buf_arg = call.args[0];
                        const buf_origins = self.getOrigins(buf_arg);
                        const buf_is_mal = if (buf_arg.toIndex()) |bi| self.mal_bytes_ptrs.contains(bi) else false;
                        const buf_is_always_uninit = try self.isRefAlwaysUninitPtr(buf_arg);
                        if (!buf_origins.isEmpty() or buf_is_mal or buf_is_always_uninit) {
                            if (structFieldIndexByName(self.zcu, ret_ty, "buf")) |buf_idx| {
                                const pts = try self.arena.alloc(AggPtrTarget, 1);
                                pts[0] = .{
                                    .field_path = MalFieldPath.appendField(.{}, buf_idx),
                                    .targets = buf_origins,
                                    .is_mal_bytes = buf_is_mal,
                                    .is_always_uninit = buf_is_always_uninit,
                                };
                                try self.agg_ptr_targets.put(self.arena, inst, pts);
                            }
                        }
                    } else if (typeMayContainUntrustedZestContainer(self.zcu, ret_ty, 0)) {
                        try self.arg_untrusted_containers.put(self.arena, inst, {});
                    }
                    var ba_paths: std.ArrayList(MalFieldPath) = .empty;
                    var out_buf_paths: std.ArrayList(MalFieldPath) = .empty;
                    try self.collectTypeZestContainerPaths(
                        ret_ty,
                        .{},
                        &ba_paths,
                        if (is_out_slice_init) null else &out_buf_paths,
                        0,
                    );
                    if (ba_paths.items.len > 0) {
                        try self.mal_empty_aggs.put(self.arena, inst, ba_paths.items);
                    }
                    if (!is_out_slice_init and out_buf_paths.items.len > 0) {
                        const pts = try self.arena.alloc(AggPtrTarget, out_buf_paths.items.len);
                        for (out_buf_paths.items, 0..) |obp, oi| {
                            pts[oi] = .{
                                .field_path = obp,
                                .targets = .{},
                                .is_mal_bytes = false,
                                .is_always_uninit = true,
                            };
                        }
                        try self.agg_ptr_targets.put(self.arena, inst, pts);
                    }
                },

                // Value consumers (reject direct undefined values)
                .add,
                .add_safe,
                .add_optimized,
                .add_wrap,
                .add_sat,
                .sub,
                .sub_safe,
                .sub_optimized,
                .sub_wrap,
                .sub_sat,
                .mul,
                .mul_safe,
                .mul_optimized,
                .mul_wrap,
                .mul_sat,
                .div_float,
                .div_float_optimized,
                .div_trunc,
                .div_trunc_optimized,
                .div_floor,
                .div_floor_optimized,
                .div_ceil,
                .div_ceil_optimized,
                .div_exact,
                .div_exact_optimized,
                .rem,
                .rem_optimized,
                .mod,
                .mod_optimized,
                .bit_and,
                .bit_or,
                .xor,
                .shr,
                .shr_exact,
                .shl,
                .shl_exact,
                .shl_sat,
                .min,
                .max,
                .cmp_lt,
                .cmp_lt_optimized,
                .cmp_lte,
                .cmp_lte_optimized,
                .cmp_eq,
                .cmp_eq_optimized,
                .cmp_gte,
                .cmp_gte_optimized,
                .cmp_gt,
                .cmp_gt_optimized,
                .cmp_neq,
                .cmp_neq_optimized,
                => {
                    try self.checkValueDefined(data.bin_op.lhs, report_errors);
                    try self.checkValueDefined(data.bin_op.rhs, report_errors);
                },
                .bit_cast_safe,
                .int_cast,
                .int_cast_safe,
                .trunc,
                .fptrunc,
                .fpext,
                .not,
                .abs,
                .clz,
                .ctz,
                .popcount,
                .byte_swap,
                .bit_reverse,
                .int_from_float,
                .int_from_float_optimized,
                .int_from_float_safe,
                .int_from_float_optimized_safe,
                .float_from_int,
                => {
                    try self.checkValueDefined(data.ty_op.operand, report_errors);
                },
                .neg,
                .neg_optimized,
                .sqrt,
                .sin,
                .cos,
                .tan,
                .exp,
                .exp2,
                .log,
                .log2,
                .log10,
                .floor,
                .ceil,
                .round,
                .trunc_float,
                .is_null,
                .is_non_null,
                .is_err,
                .is_non_err,
                => {
                    try self.checkValueDefined(data.un_op, report_errors);
                },

                // Control flow
                .block => {
                    const blk = air.unwrapBlock(inst);
                    try self.initBlockResultMaps(inst);
                    _ = try self.analyzeBody(blk.body, state, report_errors);
                    if (!try self.applyBlockResultMaps(inst, state)) {
                        return .terminated;
                    }
                },
                .dbg_inline_block => {
                    const dbg_blk = air.unwrapDbgBlock(inst);
                    const saved_nav = self.cur_nav;
                    const saved_dbg = self.cur_dbg;
                    const saved_is_zest = self.cur_is_zest;
                    const inline_nav = self.zcu.funcInfo(dbg_blk.func).owner_nav;
                    self.cur_nav = inline_nav;
                    self.cur_dbg = null;
                    self.cur_is_zest = self.zcu.fileByIndex(self.zcu.navFileScopeIndex(inline_nav)).isZest();
                    defer {
                        self.cur_nav = saved_nav;
                        self.cur_dbg = saved_dbg;
                        self.cur_is_zest = saved_is_zest;
                    }

                    try self.initBlockResultMaps(inst);
                    const exit = try self.analyzeBody(dbg_blk.body, state, report_errors);
                    if (!try self.applyBlockResultMaps(inst, state) and exit == .terminated) {
                        return .terminated;
                    }
                },
                .@"try", .try_cold => {
                    const tr = air.unwrapTry(inst);
                    try self.recordOrigin(inst, tr.error_union, false, false);
                    try self.propagatePtrFlags(inst, tr.error_union);
                    const tr_mal = try self.getMalEmptyPaths(tr.error_union);
                    if (tr_mal.len > 0) try self.mal_empty_aggs.put(self.arena, inst, tr_mal);
                    if (tr.error_union.toIndex()) |ei| {
                        if (self.agg_ptr_targets.get(ei)) |pts| {
                            try self.agg_ptr_targets.put(self.arena, inst, pts);
                        }
                    }
                    const tr_undef = self.classifyRefUndef(tr.error_union);
                    if (tr_undef != .defined) {
                        try self.undef_values.put(self.arena, inst, tr_undef);
                        const tr_ups = try self.getUndefFieldPaths(tr.error_union);
                        if (tr_ups.len > 0) try self.undef_field_paths.put(self.arena, inst, tr_ups);
                    }
                    var err_state = try self.cloneState(state);
                    const saved_dbg = self.cur_dbg;
                    _ = try self.analyzeBody(tr.else_body, &err_state, report_errors);
                    self.cur_dbg = saved_dbg;
                },
                .try_ptr, .try_ptr_cold => {
                    const tp = air.unwrapTryPtr(inst);
                    try self.checkValueDefined(tp.error_union_ptr, report_errors);
                    try self.checkRead(state, tp.error_union_ptr, report_errors);
                    try self.recordOrigin(inst, tp.error_union_ptr, true, false);
                    try self.propagatePtrFlags(inst, tp.error_union_ptr);
                    var err_state = try self.cloneState(state);
                    const saved_dbg = self.cur_dbg;
                    _ = try self.analyzeBody(tp.else_body, &err_state, report_errors);
                    self.cur_dbg = saved_dbg;
                },
                .cond_br => {
                    const cb = air.unwrapCondBr(inst);
                    try self.checkValueDefined(cb.condition, report_errors);
                    const saved_dbg = self.cur_dbg;
                    var then_state = try self.cloneState(state);
                    _ = try self.analyzeBody(cb.then_body, &then_state, report_errors);
                    self.cur_dbg = saved_dbg;
                    _ = try self.analyzeBody(cb.else_body, state, report_errors);
                    return .terminated;
                },
                .switch_br => {
                    const sw = air.unwrapSwitch(inst);
                    try self.checkValueDefined(sw.operand, report_errors);
                    const saved_dbg = self.cur_dbg;
                    var it = sw.iterateCases();
                    while (it.next()) |c| {
                        self.cur_dbg = saved_dbg;
                        var case_state = try self.cloneState(state);
                        _ = try self.analyzeBody(c.body, &case_state, report_errors);
                    }
                    const else_body = it.elseBody();
                    if (else_body.len > 0) {
                        self.cur_dbg = saved_dbg;
                        _ = try self.analyzeBody(else_body, state, report_errors);
                    }
                    return .terminated;
                },
                .loop => {
                    const blk = air.unwrapBlock(inst);
                    try self.analyzeLoop(inst, blk.body, state, report_errors);
                    return .terminated;
                },
                .loop_switch_br => {
                    const sw = air.unwrapSwitch(inst);
                    try self.checkValueDefined(sw.operand, report_errors);
                    var header_state = try self.cloneState(state);
                    const saved_joins = try self.saveBlockJoins();
                    const saved_dbg = self.cur_dbg;
                    var iter: usize = 0;
                    const max_iters: usize = 6;
                    while (iter < max_iters) : (iter += 1) {
                        try self.restoreBlockJoins(saved_joins, true);
                        try self.loop_repeats.put(self.arena, inst, null);
                        var it = sw.iterateCases();
                        while (it.next()) |c| {
                            self.cur_dbg = saved_dbg;
                            var case_state = try self.cloneState(&header_state);
                            _ = try self.analyzeBody(c.body, &case_state, false);
                        }
                        const else_body = it.elseBody();
                        if (else_body.len > 0) {
                            self.cur_dbg = saved_dbg;
                            var else_state = try self.cloneState(&header_state);
                            _ = try self.analyzeBody(else_body, &else_state, false);
                        }
                        const repeat_opt = self.loop_repeats.fetchRemove(inst).?.value;
                        if (repeat_opt) |repeat_state| {
                            if (!try joinInto(self.arena, &header_state, &repeat_state)) break;
                            if (iter + 1 == max_iters) {
                                widenChanged(&header_state, &repeat_state);
                            }
                        } else break;
                    }
                    try self.restoreBlockJoins(saved_joins, false);
                    try self.loop_repeats.put(self.arena, inst, null);
                    var it = sw.iterateCases();
                    while (it.next()) |c| {
                        self.cur_dbg = saved_dbg;
                        var case_state = try self.cloneState(&header_state);
                        _ = try self.analyzeBody(c.body, &case_state, report_errors);
                    }
                    const else_body = it.elseBody();
                    if (else_body.len > 0) {
                        self.cur_dbg = saved_dbg;
                        _ = try self.analyzeBody(else_body, &header_state, report_errors);
                    }
                    _ = self.loop_repeats.fetchRemove(inst);
                    return .terminated;
                },
                .br => {
                    try self.mergeBlockJoin(data.br.block_inst, state, data.br.operand);
                    return .terminated;
                },
                .repeat => {
                    try self.mergeLoopRepeat(data.repeat.loop_inst, state);
                    return .terminated;
                },
                .switch_dispatch => {
                    try self.mergeLoopRepeat(data.br.block_inst, state);
                    return .terminated;
                },
                .ret, .ret_safe => {
                    try self.checkValueDefined(data.un_op, report_errors);
                    return .terminated;
                },
                .unreach, .trap => {
                    return .terminated;
                },

                else => {},
            }
        }
        return .fallthrough;
    }
};

/// Runs Zest safety analysis passes on a single function's AIR.
pub fn checkFunc(
    pt: Zcu.PerThread,
    func_index: InternPool.Index,
    air: *const Air,
) Zcu.SemaError!void {
    const zcu = pt.zcu;
    const anal_unit = InternPool.AnalUnit.wrap(.{ .func = func_index });
    if (zcu.failed_analysis.contains(anal_unit)) return;
    const owner_nav = zcu.funcInfo(func_index).owner_nav;
    const tags = air.instructions.items(.tag);
    log.debug("checkFunc {f} ({d} air insts)", .{ zcu.fmtAnalUnit(anal_unit), tags.len });

    {
        var arena_impl: std.heap.ArenaAllocator = .init(zcu.gpa);
        defer arena_impl.deinit();

        var checker: UninitChecker = .{
            .arena = arena_impl.allocator(),
            .zcu = zcu,
            .air = air,
            .anal_unit = anal_unit,
            .cur_nav = owner_nav,
            .cur_is_zest = zcu.fileByIndex(zcu.navFileScopeIndex(owner_nav)).isZest(),
        };
        var state = try checker.prePopulateAllocs();
        _ = try checker.analyzeBody(air.getMainBody(), &state, true);
    }

    try ZestEscapeAlias.checkFunc(zcu, func_index, air, anal_unit);
    try ZestAffine.checkFunc(zcu, func_index, air, anal_unit);
    if (zcu.failed_analysis.contains(anal_unit)) return;
    try ZestRace.checkFunc(zcu, func_index, air, anal_unit);
}

pub const RenderJsonError = std.zig.ErrorBundle.RenderToStderrError || Io.Writer.Error;

/// Renders an `ErrorBundle` to stderr as JSON.
pub fn renderErrorBundleJson(eb: std.zig.ErrorBundle, io: Io) RenderJsonError!void {
    var buffer: [1024]u8 = undefined;
    const stderr = try io.lockStderr(&buffer, .no_color);
    defer io.unlockStderr();
    const w = &stderr.file_writer.interface;
    writeErrorBundleJson(eb, w) catch |err| switch (err) {
        error.WriteFailed => return stderr.file_writer.err orelse error.WriteFailed,
    };
    w.flush() catch |err| switch (err) {
        error.WriteFailed => return stderr.file_writer.err orelse error.WriteFailed,
    };
}

fn writeErrorBundleJson(eb: std.zig.ErrorBundle, w: *Io.Writer) Io.Writer.Error!void {
    var jw: std.json.Stringify = .{ .writer = w, .options = .{} };
    try jw.beginObject();
    try jw.objectField("diagnostics");
    try jw.beginArray();

    const msgs: []const std.zig.ErrorBundle.MessageIndex = if (eb.extra.len == 0) &.{} else eb.getMessages();
    for (msgs) |msg_idx| {
        const err_msg = eb.getErrorMessage(msg_idx);
        try jw.beginObject();
        try jw.objectField("severity");
        try jw.write("error");
        try jw.objectField("message");
        try jw.write(eb.nullTerminatedString(err_msg.msg));
        if (err_msg.count > 1) {
            try jw.objectField("count");
            try jw.write(err_msg.count);
        }
        try writeJsonLocation(eb, &jw, err_msg.src_loc);
        try jw.objectField("notes");
        try writeJsonNotes(eb, &jw, eb.getNotes(msg_idx));
        try jw.endObject();
    }

    try jw.endArray();
    if (eb.extra.len > 0) {
        const log_text = eb.getCompileLogOutput();
        if (log_text.len > 0) {
            try jw.objectField("compile_log");
            try jw.write(log_text);
        }
    }
    try jw.endObject();
    try w.writeByte('\n');
}

fn writeJsonNotes(
    eb: std.zig.ErrorBundle,
    jw: *std.json.Stringify,
    notes: []const std.zig.ErrorBundle.MessageIndex,
) Io.Writer.Error!void {
    try jw.beginArray();
    for (notes) |note_idx| {
        const note = eb.getErrorMessage(note_idx);
        try jw.beginObject();
        try jw.objectField("message");
        try jw.write(eb.nullTerminatedString(note.msg));
        if (note.count > 1) {
            try jw.objectField("count");
            try jw.write(note.count);
        }
        try writeJsonLocation(eb, jw, note.src_loc);
        const nested_notes = eb.getNotes(note_idx);
        if (nested_notes.len > 0) {
            try jw.objectField("notes");
            try writeJsonNotes(eb, jw, nested_notes);
        }
        try jw.endObject();
    }
    try jw.endArray();
}

fn writeJsonLocation(
    eb: std.zig.ErrorBundle,
    jw: *std.json.Stringify,
    src_loc: std.zig.ErrorBundle.SourceLocationIndex,
) Io.Writer.Error!void {
    if (src_loc != .none) {
        const src = eb.getSourceLocation(src_loc);
        try jw.objectField("file");
        try jw.write(eb.nullTerminatedString(src.src_path));
        try jw.objectField("line");
        try jw.write(@as(u64, src.line) + 1);
        try jw.objectField("column");
        try jw.write(@as(u64, src.column) + 1);
    } else {
        try jw.objectField("file");
        try jw.write(@as(?[]const u8, null));
        try jw.objectField("line");
        try jw.write(@as(?u64, null));
        try jw.objectField("column");
        try jw.write(@as(?u64, null));
    }
}
