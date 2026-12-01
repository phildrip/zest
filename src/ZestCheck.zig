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

    fn eql(a: AggPtrTarget, b: AggPtrTarget) bool {
        return a.is_mal_bytes == b.is_mal_bytes and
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
    mal_undef_paths: []const MalFieldPath = &.{},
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
    mal_empty_aggs: std.AutoHashMapUnmanaged(Air.Inst.Index, []const MalFieldPath) = .empty,
    agg_ptr_targets: std.AutoHashMapUnmanaged(Air.Inst.Index, []const AggPtrTarget) = .empty,
    undef_values: std.AutoHashMapUnmanaged(Air.Inst.Index, UndefKind) = .empty,
    block_joins: std.AutoHashMapUnmanaged(Air.Inst.Index, ?StateVec) = .empty,
    block_result_origins: std.AutoHashMapUnmanaged(Air.Inst.Index, OriginList) = .empty,
    block_result_mal_paths: std.AutoHashMapUnmanaged(Air.Inst.Index, []const MalFieldPath) = .empty,
    block_result_agg_ptr_targets: std.AutoHashMapUnmanaged(Air.Inst.Index, []const AggPtrTarget) = .empty,
    block_result_mal_bytes_ptr: std.AutoHashMapUnmanaged(Air.Inst.Index, bool) = .empty,
    block_result_undef: std.AutoHashMapUnmanaged(Air.Inst.Index, UndefKind) = .empty,
    loop_repeats: std.AutoHashMapUnmanaged(Air.Inst.Index, ?StateVec) = .empty,

    fn prePopulateAllocs(self: *UninitChecker) Allocator.Error!StateVec {
        const tags = self.air.instructions.items(.tag);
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
        return .{
            .state = state,
            .is_zest = a.is_zest or b.is_zest,
            .var_name = a.var_name orelse b.var_name,
            .undef_loc = a.undef_loc orelse b.undef_loc,
            .ptr_targets = try OriginList.join(arena, a.ptr_targets, b.ptr_targets),
            .ptr_target_is_mal_bytes = a.ptr_target_is_mal_bytes or b.ptr_target_is_mal_bytes,
            .mal_undef_paths = try joinMalPaths(arena, a.mal_undef_paths, b.mal_undef_paths),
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
                !malPathsEql(joined.mal_undef_paths, d.mal_undef_paths) or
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

    fn mergeBlockJoin(self: *UninitChecker, block_inst: Air.Inst.Index, state: *const StateVec, result_ref: Air.Inst.Ref) Allocator.Error!void {
        const slot = self.block_joins.getPtr(block_inst) orelse return;
        const res_mal = try self.getMalEmptyPaths(result_ref);
        const res_pts: []const AggPtrTarget = if (result_ref.toIndex()) |ri|
            (self.agg_ptr_targets.get(ri) orelse &.{})
        else
            &.{};
        const res_is_mal_ptr = if (result_ref.toIndex()) |ri| self.mal_bytes_ptrs.contains(ri) else false;
        const res_undef = self.classifyRefUndef(result_ref);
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
            if (self.block_result_undef.getPtr(block_inst)) |undef_ptr| {
                undef_ptr.* = joinUndef(undef_ptr.*, res_undef);
            }
            _ = try joinInto(self.arena, existing, state);
        } else {
            slot.* = try self.cloneState(state);
            try self.block_result_origins.put(self.arena, block_inst, self.getOrigins(result_ref));
            try self.block_result_mal_paths.put(self.arena, block_inst, res_mal);
            try self.block_result_agg_ptr_targets.put(self.arena, block_inst, res_pts);
            try self.block_result_mal_bytes_ptr.put(self.arena, block_inst, res_is_mal_ptr);
            try self.block_result_undef.put(self.arena, block_inst, res_undef);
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

    fn isNonZestOpaqueCtxField(zcu: *Zcu, agg_ty: Type, field_idx: usize) bool {
        if (agg_ty.zigTypeTag(zcu) != .@"struct" or agg_ty.isTuple(zcu)) return false;
        const ns = agg_ty.getNamespace(zcu).unwrap() orelse return false;
        if (zcu.namespacePtr(ns).fileScope(zcu).isZest()) return false;
        if (field_idx >= agg_ty.structFieldCount(zcu)) return false;
        const fty = agg_ty.fieldType(field_idx, zcu);
        return fty.zigTypeTag(zcu) == .pointer and fty.childType(zcu).toIntern() == .anyopaque_type;
    }

    fn isStdMemDoNotOptimizeAway(zcu: *Zcu, callee: Air.Inst.Ref) bool {
        const ip = &zcu.intern_pool;
        const ip_idx = callee.toInterned() orelse return false;
        var nav = Value.fromInterned(ip_idx).pointerNav(zcu) orelse return false;
        const nav_obj = ip.getNav(nav);
        if (nav_obj.resolved) |r| {
            if (r.value != .none and ip.indexToKey(r.value) == .func) {
                const f = ip.indexToKey(r.value).func;
                if (f.generic_owner != .none) nav = ip.funcDeclInfo(f.generic_owner).owner_nav;
            }
        }
        if (zcu.fileByIndex(zcu.navFileScopeIndex(nav)).mod != zcu.std_mod) return false;
        return std.mem.eql(u8, ip.getNav(nav).name.toSlice(ip), "doNotOptimizeAway");
    }

    fn isMultiArrayListStructType(zcu: *Zcu, ty: Type) bool {
        if (ty.zigTypeTag(zcu) != .@"struct" or ty.isTuple(zcu)) return false;
        const ns = ty.getNamespace(zcu).unwrap() orelse return false;
        if (zcu.namespacePtr(ns).fileScope(zcu).mod != zcu.std_mod) return false;
        const ip = &zcu.intern_pool;
        const fqn = ip.loadStructType(ty.toIntern()).fqn.toSlice(ip);
        return std.mem.startsWith(u8, fqn, "multi_array_list.MultiArrayList(") or
            std.mem.indexOf(u8, fqn, ".multi_array_list.MultiArrayList(") != null;
    }

    fn isMultiArrayListEmptyFieldHeader(zcu: *Zcu, agg_ty: Type, field_idx: usize, elem_len: usize) bool {
        if (!isMultiArrayListStructType(zcu, agg_ty)) return false;
        const ip = &zcu.intern_pool;
        const fqn = ip.loadStructType(agg_ty.toIntern()).fqn.toSlice(ip);
        const n = agg_ty.structFieldCount(zcu);
        if (field_idx >= n or elem_len < n) return false;
        const fname = (agg_ty.structFieldName(field_idx, zcu).unwrap() orelse return false).toSlice(ip);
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
        return len_zero and cap_zero;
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
                            if (kind == .full_undef and
                                (isNonZestOpaqueCtxField(zcu, agg_ty, i) or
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
            if (self.mal_bytes_ptrs.contains(inst)) {
                return reportError(
                    self.zcu,
                    self.anal_unit,
                    read_src,
                    null,
                    "zest.uninit.read: read of uninitialized buffer pointer on empty MultiArrayList",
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
                        if (ip.isUndef(elem) and isMultiArrayListEmptyElem(self.zcu, agg_ty, i, InternPool.Index, elems)) {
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
                            try out.append(self.arena, prefix);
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
                            if (r.value != .none) {
                                try self.appendSlicePrefixFromVal(r.value, ptr_ty, ptr.byte_offset, slice_len, out, depth);
                            }
                        }
                    },
                    .comptime_field => |val| try self.appendSlicePrefixFromVal(val, ptr_ty, ptr.byte_offset, slice_len, out, depth),
                    .eu_payload, .opt_payload => |base| try self.collectIpPtrMalEmptyPaths(base, slice_len, out, depth + 1),
                    .field => |f| {
                        var sub_out: std.ArrayList(MalFieldPath) = .empty;
                        try self.collectIpPtrMalEmptyPaths(f.base, null, &sub_out, depth + 1);
                        const prefix = MalFieldPath.appendField(.{}, @intCast(f.index));
                        for (sub_out.items) |mp| {
                            if (mp.stripExactPrefix(prefix)) |sub| {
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
            if (!slot.ptr_targets.isEmpty() or slot.ptr_target_is_mal_bytes) {
                if (!src_origin.is_partial or src_origin.has_untracked_offset) {
                    const fp: MalFieldPath = if (dst_has_offset) .{} else MalFieldPath.appendWildcard(.{});
                    try out.append(self.arena, .{
                        .field_path = fp,
                        .targets = slot.ptr_targets,
                        .is_mal_bytes = slot.ptr_target_is_mal_bytes,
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
                            });
                        } else {
                            try out.append(self.arena, .{
                                .field_path = sub,
                                .targets = fpt.targets,
                                .is_mal_bytes = fpt.is_mal_bytes,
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
                        try out.append(self.arena, .{ .field_path = fp, .targets = pt.targets, .is_mal_bytes = pt.is_mal_bytes });
                    } else if ((saw_slice_or_add or dst_has_offset) and dst_has_offset and pt.field_path.len > 0) {
                        var elem_sub: MalFieldPath = .{ .len = pt.field_path.len - 1, .truncated = pt.field_path.truncated };
                        for (0..elem_sub.len) |i| elem_sub.elems[i] = pt.field_path.elems[i + 1];
                        try out.append(self.arena, .{ .field_path = elem_sub, .targets = pt.targets, .is_mal_bytes = pt.is_mal_bytes });
                    } else if (saw_slice_or_add and !dst_has_offset and pt.field_path.len > 0) {
                        var elem_sub = pt.field_path;
                        elem_sub.elems[0] = WILD_ELEM;
                        try out.append(self.arena, .{ .field_path = elem_sub, .targets = pt.targets, .is_mal_bytes = pt.is_mal_bytes });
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

    fn propagateMalBytesPtr(self: *UninitChecker, dst: Air.Inst.Index, src_ref: Air.Inst.Ref) Allocator.Error!void {
        const src_inst = src_ref.toIndex() orelse return;
        if (self.mal_bytes_ptrs.contains(src_inst)) {
            try self.mal_bytes_ptrs.put(self.arena, dst, {});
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

    fn checkRead(self: *const UninitChecker, state: *const StateVec, ptr_ref: Air.Inst.Ref, report_errors: bool) Zcu.SemaError!void {
        if (!report_errors) return;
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
                        .msg = "initialized to '.empty' with undefined buffer pointer here",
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
                        "zest.uninit.read: read of uninitialized buffer pointer on empty MultiArrayList",
                        .{},
                    );
                }
            }

            switch (slot.state) {
                .init => {},
                .uninit, .partial => {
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
        ptr_targets: OriginList,
        rhs_is_mal_bytes: bool,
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
                switch (undef_kind) {
                    .defined => {
                        if (slot.state == .uninit) {
                            slot.state = .partial;
                        }
                    },
                    .partial_undef, .full_undef => {
                        if (slot.state != .uninit) {
                            slot.state = .partial;
                        }
                        slot.undef_loc = self.currentLoc();
                    },
                }
                continue;
            }
            if (multi_origin) {
                switch (undef_kind) {
                    .defined => {
                        if (slot.state == .uninit) slot.state = .maybe_init;
                        slot.ptr_targets = try OriginList.join(self.arena, slot.ptr_targets, ptr_targets);
                        slot.ptr_target_is_mal_bytes = slot.ptr_target_is_mal_bytes or rhs_is_mal_bytes;
                    },
                    .partial_undef, .full_undef => {
                        if (slot.state != .uninit) slot.state = .partial;
                        slot.undef_loc = self.currentLoc();
                        slot.ptr_targets = try OriginList.join(self.arena, slot.ptr_targets, ptr_targets);
                        slot.ptr_target_is_mal_bytes = slot.ptr_target_is_mal_bytes or rhs_is_mal_bytes;
                    },
                }
                continue;
            }
            switch (undef_kind) {
                .defined => {
                    slot.state = .init;
                    slot.undef_loc = null;
                    slot.ptr_targets = ptr_targets;
                    slot.ptr_target_is_mal_bytes = rhs_is_mal_bytes;
                },
                .partial_undef => {
                    slot.state = .partial;
                    slot.undef_loc = self.currentLoc();
                    slot.ptr_targets = ptr_targets;
                    slot.ptr_target_is_mal_bytes = rhs_is_mal_bytes;
                },
                .full_undef => {
                    slot.state = .uninit;
                    slot.undef_loc = self.currentLoc();
                    slot.ptr_targets = .{};
                    slot.ptr_target_is_mal_bytes = false;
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
        res_undef: UndefKind,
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
                .res_undef = self.block_result_undef.get(inst) orelse .defined,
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
            try self.block_result_undef.put(self.arena, sj.inst, sj.res_undef);
        }
    }

    fn widenChanged(header: *StateVec, repeat: *const StateVec) void {
        const n = @min(header.items.len, repeat.items.len);
        for (header.items[0..n], repeat.items[0..n]) |*h, r| {
            if (h.state != r.state) {
                h.state = .maybe_init;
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
                    try self.propagateMalBytesPtr(inst, data.ty_op.operand);
                    const mal_eps = try self.getMalEmptyPaths(data.ty_op.operand);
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
                    }
                },
                .optional_payload_ptr,
                .optional_payload_ptr_set,
                .unwrap_errunion_payload_ptr,
                .errunion_payload_ptr_set,
                .ptr_slice_ptr_ptr,
                .ptr_slice_len_ptr,
                => {
                    try self.recordOrigin(inst, data.ty_op.operand, true, false);
                },
                .slice_ptr => {
                    try self.recordOrigin(inst, data.ty_op.operand, false, false);
                    try self.propagateMalBytesPtr(inst, data.ty_op.operand);
                },
                .unwrap_errunion_err_ptr => {
                    try self.checkRead(state, data.ty_op.operand, report_errors);
                    try self.recordOrigin(inst, data.ty_op.operand, true, false);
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
                    try self.recordFieldOrigin(inst, data.ty_op.operand, field_idx);
                    const base_ty = air.typeOf(data.ty_op.operand, ip);
                    if (base_ty.zigTypeTag(self.zcu) == .pointer) {
                        const agg_ty = base_ty.childType(self.zcu);
                        if (agg_ty.zigTypeTag(self.zcu) == .@"struct" and !agg_ty.isTuple(self.zcu) and
                            isMultiArrayListEmptyFieldHeader(self.zcu, agg_ty, field_idx, agg_ty.structFieldCount(self.zcu)))
                        {
                            try self.mal_bytes_ptrs.put(self.arena, inst, {});
                        }
                    }
                },
                .struct_field_ptr => {
                    const extra = air.extraData(Air.StructField, data.ty_pl.payload).data;
                    try self.recordFieldOrigin(inst, extra.struct_operand, extra.field_index);
                    const base_ty = air.typeOf(extra.struct_operand, ip);
                    if (base_ty.zigTypeTag(self.zcu) == .pointer) {
                        const agg_ty = base_ty.childType(self.zcu);
                        if (agg_ty.zigTypeTag(self.zcu) == .@"struct" and !agg_ty.isTuple(self.zcu) and
                            isMultiArrayListEmptyFieldHeader(self.zcu, agg_ty, extra.field_index, agg_ty.structFieldCount(self.zcu)))
                        {
                            try self.mal_bytes_ptrs.put(self.arena, inst, {});
                        }
                    }
                },
                .ptr_elem_ptr => {
                    const bin = air.extraData(Air.Bin, data.ty_pl.payload).data;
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
                    try self.propagateMalBytesPtr(inst, bin.lhs);
                },
                .slice_elem_ptr => {
                    const bin = air.extraData(Air.Bin, data.ty_pl.payload).data;
                    try self.recordWildcardOrigin(inst, bin.lhs);
                    try self.propagateMalBytesPtr(inst, bin.lhs);
                },
                .ptr_add, .ptr_sub, .slice => {
                    const bin = air.extraData(Air.Bin, data.ty_pl.payload).data;
                    try self.recordOrigin(inst, bin.lhs, true, true);
                    try self.propagateMalBytesPtr(inst, bin.lhs);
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
                    try self.propagateMalBytesPtr(inst, bin.lhs);
                    try self.propagateMalBytesPtr(inst, bin.rhs);
                    const sel_undef = joinUndef(self.classifyRefUndef(bin.lhs), self.classifyRefUndef(bin.rhs));
                    if (sel_undef != .defined) {
                        try self.undef_values.put(self.arena, inst, sel_undef);
                    }
                },

                // Aggregate / composite constructors (track internal undef)
                .aggregate_init => {
                    const agg_ty = data.ty_pl.ty;
                    const len = @as(usize, @intCast(agg_ty.arrayLen(self.zcu)));
                    const elems: []const Air.Inst.Ref = @ptrCast(air.extra.items[data.ty_pl.payload..][0..len]);
                    var any_undef = false;
                    var all_full_undef = len > 0;
                    var mal_paths: std.ArrayList(MalFieldPath) = .empty;
                    var ptr_targets: std.ArrayList(AggPtrTarget) = .empty;
                    for (elems, 0..) |elem, i| {
                        const elem_origins = self.getOrigins(elem);
                        const elem_mal_bytes = if (elem.toIndex()) |ei| self.mal_bytes_ptrs.contains(ei) else false;
                        if (!elem_origins.isEmpty() or elem_mal_bytes) {
                            try ptr_targets.append(self.arena, .{
                                .field_path = MalFieldPath.appendField(.{}, i),
                                .targets = elem_origins,
                                .is_mal_bytes = elem_mal_bytes,
                            });
                        }
                        if (elem.toIndex()) |ei| {
                            if (self.agg_ptr_targets.get(ei)) |sub_targets| {
                                for (sub_targets) |st| {
                                    try ptr_targets.append(self.arena, .{
                                        .field_path = MalFieldPath.appendField(.{}, i).concat(st.field_path),
                                        .targets = st.targets,
                                        .is_mal_bytes = st.is_mal_bytes,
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
                            if (kind == .full_undef and isMultiArrayListEmptyElem(self.zcu, agg_ty, i, Air.Inst.Ref, elems)) {
                                try mal_paths.append(self.arena, .{});
                                all_full_undef = false;
                                continue;
                            }
                            any_undef = true;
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
                    if (!init_origins.isEmpty() or init_mal_bytes) {
                        try ptr_targets.append(self.arena, .{
                            .field_path = field_prefix,
                            .targets = init_origins,
                            .is_mal_bytes = init_mal_bytes,
                        });
                    }
                    if (ui.init.toIndex()) |ii| {
                        if (self.agg_ptr_targets.get(ii)) |sub_targets| {
                            for (sub_targets) |st| {
                                try ptr_targets.append(self.arena, .{
                                    .field_path = field_prefix.concat(st.field_path),
                                    .targets = st.targets,
                                    .is_mal_bytes = st.is_mal_bytes,
                                });
                            }
                        }
                    }
                    if (ptr_targets.items.len > 0) {
                        try self.agg_ptr_targets.put(self.arena, inst, ptr_targets.items);
                    }
                    if (self.classifyRefUndef(ui.init) != .defined) {
                        try self.undef_values.put(self.arena, inst, .partial_undef);
                    }
                },
                .splat => {
                    const op = data.ty_op.operand;
                    const kind = self.classifyRefUndef(op);
                    if (kind != .defined) {
                        try self.undef_values.put(self.arena, inst, kind);
                    }
                    const wild_prefix = MalFieldPath.appendWildcard(.{});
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
                    if (!op_origins.isEmpty() or op_mal_bytes) {
                        try splat_pts.append(self.arena, .{
                            .field_path = wild_prefix,
                            .targets = op_origins,
                            .is_mal_bytes = op_mal_bytes,
                        });
                    }
                    if (op.toIndex()) |oi| {
                        if (self.agg_ptr_targets.get(oi)) |sub_pts| {
                            for (sub_pts) |st| {
                                try splat_pts.append(self.arena, .{
                                    .field_path = wild_prefix.concat(st.field_path),
                                    .targets = st.targets,
                                    .is_mal_bytes = st.is_mal_bytes,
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
                    var is_mal_undef_field = false;
                    const mal_paths = try self.getMalEmptyPaths(sf.struct_operand);
                    if (mal_paths.len > 0) {
                        const field_prefix = MalFieldPath.appendField(.{}, sf.field_index);
                        const agg_ty = air.typeOf(sf.struct_operand, ip);
                        const is_header_field = agg_ty.zigTypeTag(self.zcu) == .@"struct" and
                            !agg_ty.isTuple(self.zcu) and
                            isMultiArrayListEmptyFieldHeader(self.zcu, agg_ty, sf.field_index, agg_ty.structFieldCount(self.zcu));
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
                    const field_kind: UndefKind = fk: {
                        if (is_mal_undef_field) break :fk .full_undef;
                        if (sf.struct_operand.toIndex()) |agg_inst| {
                            if (tags[@backingInt(agg_inst)] == .aggregate_init) {
                                const agg_pl = datas[@backingInt(agg_inst)].ty_pl;
                                const agg_ty = agg_pl.ty;
                                const len = @as(usize, @intCast(agg_ty.arrayLen(self.zcu)));
                                if (sf.field_index < len) {
                                    const elems: []const Air.Inst.Ref = @ptrCast(air.extra.items[agg_pl.payload..][0..len]);
                                    const k = self.classifyRefUndef(elems[sf.field_index]);
                                    if (k == .full_undef and isNonZestOpaqueCtxField(self.zcu, agg_ty, sf.field_index)) {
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
                                        const agg_ty: Type = .fromInterned(ip_key.aggregate.ty);
                                        const k = classifyIpUndef(self.zcu, elems[sf.field_index]);
                                        if (k == .full_undef and isNonZestOpaqueCtxField(self.zcu, agg_ty, sf.field_index)) {
                                            break :fk .defined;
                                        }
                                        break :fk k;
                                    },
                                }
                            }
                        }
                        break :fk self.classifyRefUndef(sf.struct_operand);
                    };
                    if (is_mal_undef_field) {
                        try self.mal_bytes_ptrs.put(self.arena, inst, {});
                    }
                    if (sf.struct_operand.toIndex()) |agg_inst| {
                        if (self.agg_ptr_targets.get(agg_inst)) |pts| {
                            const field_prefix = MalFieldPath.appendField(.{}, sf.field_index);
                            var rem_pts: std.ArrayList(AggPtrTarget) = .empty;
                            var merged_targets: OriginList = self.ptr_origins.get(inst) orelse .{};
                            for (pts) |pt| {
                                if (pt.field_path.stripPrefixWildcard(field_prefix)) |sub| {
                                    if (sub.len == 0) {
                                        merged_targets = try OriginList.join(self.arena, merged_targets, pt.targets);
                                        if (pt.is_mal_bytes) try self.mal_bytes_ptrs.put(self.arena, inst, {});
                                    } else {
                                        try rem_pts.append(self.arena, .{
                                            .field_path = sub,
                                            .targets = pt.targets,
                                            .is_mal_bytes = pt.is_mal_bytes,
                                        });
                                    }
                                }
                            }
                            if (!merged_targets.isEmpty()) {
                                try self.ptr_origins.put(self.arena, inst, merged_targets);
                            }
                            if (rem_pts.items.len > 0) {
                                try self.agg_ptr_targets.put(self.arena, inst, rem_pts.items);
                            }
                        }
                    }
                    if (field_kind != .defined) {
                        try self.undef_values.put(self.arena, inst, field_kind);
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
                    if (data.bin_op.lhs.toIndex()) |lhs_inst| {
                        if (self.agg_ptr_targets.get(lhs_inst)) |pts| {
                            const prefix: ?MalFieldPath = if (idx_const) |iv|
                                (if (iv < WILD_ELEM) MalFieldPath.appendField(.{}, @intCast(iv)) else null)
                            else
                                MalFieldPath.appendWildcard(.{});
                            if (prefix) |pfx| {
                                var rem_pts: std.ArrayList(AggPtrTarget) = .empty;
                                var merged_targets: OriginList = self.ptr_origins.get(inst) orelse .{};
                                for (pts) |pt| {
                                    if (pt.field_path.stripPrefixWildcard(pfx)) |sub| {
                                        if (sub.len == 0) {
                                            merged_targets = try OriginList.join(self.arena, merged_targets, pt.targets);
                                            if (pt.is_mal_bytes) try self.mal_bytes_ptrs.put(self.arena, inst, {});
                                        } else {
                                            try rem_pts.append(self.arena, .{
                                                .field_path = sub,
                                                .targets = pt.targets,
                                                .is_mal_bytes = pt.is_mal_bytes,
                                            });
                                        }
                                    }
                                }
                                if (!merged_targets.isEmpty()) {
                                    try self.ptr_origins.put(self.arena, inst, merged_targets);
                                }
                                if (rem_pts.items.len > 0) {
                                    try self.agg_ptr_targets.put(self.arena, inst, rem_pts.items);
                                }
                            }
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
                    const lhs_kind = self.classifyRefUndef(data.bin_op.lhs);
                    if (lhs_kind != .defined) {
                        const elem_kind: UndefKind = ek: {
                            if (data.bin_op.rhs.toInterned()) |idx_ip| {
                                if (!ip.isUndef(idx_ip)) {
                                    const idx_val = Value.fromInterned(idx_ip).toUnsignedInt(self.zcu);
                                    if (data.bin_op.lhs.toIndex()) |agg_inst| {
                                        if (tags[@backingInt(agg_inst)] == .aggregate_init) {
                                            const agg_pl = datas[@backingInt(agg_inst)].ty_pl;
                                            const len = @as(usize, @intCast(agg_pl.ty.arrayLen(self.zcu)));
                                            if (idx_val < len) {
                                                const elems: []const Air.Inst.Ref = @ptrCast(air.extra.items[agg_pl.payload..][0..len]);
                                                break :ek self.classifyRefUndef(elems[@intCast(idx_val)]);
                                            }
                                        }
                                    }
                                }
                            }
                            break :ek lhs_kind;
                        };
                        if (elem_kind != .defined) {
                            try self.undef_values.put(self.arena, inst, elem_kind);
                        }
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
                    const rhs_kind = self.classifyRefUndef(data.bin_op.rhs);
                    const rhs_is_mal_bytes = if (data.bin_op.rhs.toIndex()) |ri| self.mal_bytes_ptrs.contains(ri) else false;
                    const rhs_origins = self.getOrigins(data.bin_op.rhs);
                    try self.applyWrite(
                        state,
                        data.bin_op.lhs,
                        rhs_kind,
                        rhs_origins,
                        rhs_is_mal_bytes,
                    );
                    const lhs_origin_list = self.getOrigins(data.bin_op.lhs);
                    if (!lhs_origin_list.isEmpty()) {
                        const rhs_mal = try self.getMalEmptyPaths(data.bin_op.rhs);
                        var lbuf: [MAX_ORIGINS]PtrOrigin = undefined;
                        const lhs_origins = lhs_origin_list.slice(&lbuf);
                        const single_lhs = lhs_origins.len == 1;
                        for (lhs_origins) |origin| {
                            const is_exact = single_lhs and !origin.field_path.hasWildcard() and !origin.has_untracked_offset;
                            if (is_exact) {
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
                                            });
                                        }
                                    }
                                }
                                if (!rhs_origins.isEmpty() or rhs_is_mal_bytes) {
                                    try kept_pts.append(self.arena, .{
                                        .field_path = store_path,
                                        .targets = rhs_origins,
                                        .is_mal_bytes = rhs_is_mal_bytes,
                                    });
                                }
                                state.items[origin.alloc_idx].field_ptr_targets = kept_pts.items;
                            }
                        }
                    }
                },
                .memset, .memset_safe => {
                    try self.applyWrite(state, data.bin_op.lhs, self.classifyRefUndef(data.bin_op.rhs), .{}, false);
                },
                .memcpy, .memmove => {
                    try self.checkRead(state, data.bin_op.rhs, report_errors);
                    try self.applyWrite(state, data.bin_op.lhs, .defined, .{}, false);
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
                                    });
                                }
                                state.items[dst_origin.alloc_idx].field_ptr_targets = kept_pts.items;
                            }
                        }
                    }
                },

                // Reads
                .load => {
                    try self.checkRead(state, data.ty_op.operand, report_errors);
                    const op_origins = self.getOrigins(data.ty_op.operand);
                    if (!op_origins.isEmpty()) {
                        var obuf: [MAX_ORIGINS]PtrOrigin = undefined;
                        var merged_targets: OriginList = .{};
                        var loaded_pts: std.ArrayList(AggPtrTarget) = .empty;
                        var loaded_mal: std.ArrayList(MalFieldPath) = .empty;
                        for (op_origins.slice(&obuf)) |origin| {
                            if (!origin.is_partial and origin.alloc_idx < state.items.len) {
                                merged_targets = try OriginList.join(self.arena, merged_targets, state.items[origin.alloc_idx].ptr_targets);
                                if (state.items[origin.alloc_idx].ptr_target_is_mal_bytes) {
                                    try self.mal_bytes_ptrs.put(self.arena, inst, {});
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
                                    } else if (fpt.field_path.stripPrefixWildcard(eff_path)) |sub| {
                                        try loaded_pts.append(self.arena, .{
                                            .field_path = sub,
                                            .targets = fpt.targets,
                                            .is_mal_bytes = fpt.is_mal_bytes,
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
                    }
                },
                .ret_load => {
                    try self.checkRead(state, data.un_op, report_errors);
                    return .terminated;
                },
                .atomic_load => {
                    try self.checkRead(state, data.atomic_load.ptr, report_errors);
                },
                .atomic_rmw => {
                    try self.checkRead(state, data.pl_op.operand, report_errors);
                },
                .cmpxchg_weak, .cmpxchg_strong => {
                    const cx = air.extraData(Air.Cmpxchg, data.ty_pl.payload).data;
                    try self.checkRead(state, cx.ptr, report_errors);
                },
                .slice_elem_val, .ptr_elem_val => {
                    try self.checkRead(state, data.bin_op.lhs, report_errors);
                    try self.checkValueDefined(data.bin_op.rhs, report_errors);
                },
                .is_null_ptr, .is_non_null_ptr, .is_err_ptr, .is_non_err_ptr => {
                    try self.checkRead(state, data.un_op, report_errors);
                },
                .call, .call_always_tail, .call_never_tail, .call_never_inline => {
                    const call = air.unwrapCall(inst);
                    for (call.args) |arg| {
                        try self.checkValueDefined(arg, report_errors);
                        const arg_ty = air.typeOf(arg, ip);
                        if (arg_ty.isPtrAtRuntime(self.zcu) or arg_ty.isSlice(self.zcu)) {
                            try self.checkRead(state, arg, report_errors);
                            if (!isStdMemDoNotOptimizeAway(self.zcu, call.callee) and
                                arg_ty.zigTypeTag(self.zcu) == .pointer and
                                arg_ty.ptrSize(self.zcu) != .slice and
                                arg_ty.ptrIsMutable(self.zcu) and
                                isMultiArrayListStructType(self.zcu, arg_ty.childType(self.zcu)))
                            {
                                const arg_origins = self.getOrigins(arg);
                                if (arg_origins.count() == 1) {
                                    const origin = arg_origins.first.?;
                                    if (!origin.has_untracked_offset and !origin.field_path.hasWildcard()) {
                                        try self.clearMalPathsUnder(state, origin.alloc_idx, origin.field_path);
                                    }
                                }
                            }
                        }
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
                    try self.block_joins.put(self.arena, inst, null);
                    try self.block_result_origins.put(self.arena, inst, .{});
                    try self.block_result_mal_paths.put(self.arena, inst, &.{});
                    try self.block_result_agg_ptr_targets.put(self.arena, inst, &.{});
                    try self.block_result_mal_bytes_ptr.put(self.arena, inst, false);
                    try self.block_result_undef.put(self.arena, inst, .defined);
                    _ = try self.analyzeBody(blk.body, state, report_errors);
                    const res_origins = self.block_result_origins.fetchRemove(inst).?.value;
                    const res_mal = self.block_result_mal_paths.fetchRemove(inst).?.value;
                    const res_pts = self.block_result_agg_ptr_targets.fetchRemove(inst).?.value;
                    const res_mal_ptr = self.block_result_mal_bytes_ptr.fetchRemove(inst).?.value;
                    const res_undef = self.block_result_undef.fetchRemove(inst).?.value;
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
                        if (res_undef != .defined) {
                            try self.undef_values.put(self.arena, inst, res_undef);
                        }
                    } else {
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

                    try self.block_joins.put(self.arena, inst, null);
                    try self.block_result_origins.put(self.arena, inst, .{});
                    try self.block_result_mal_paths.put(self.arena, inst, &.{});
                    try self.block_result_agg_ptr_targets.put(self.arena, inst, &.{});
                    try self.block_result_mal_bytes_ptr.put(self.arena, inst, false);
                    try self.block_result_undef.put(self.arena, inst, .defined);
                    const exit = try self.analyzeBody(dbg_blk.body, state, report_errors);
                    const res_origins = self.block_result_origins.fetchRemove(inst).?.value;
                    const res_mal = self.block_result_mal_paths.fetchRemove(inst).?.value;
                    const res_pts = self.block_result_agg_ptr_targets.fetchRemove(inst).?.value;
                    const res_mal_ptr = self.block_result_mal_bytes_ptr.fetchRemove(inst).?.value;
                    const res_undef = self.block_result_undef.fetchRemove(inst).?.value;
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
                        if (res_undef != .defined) {
                            try self.undef_values.put(self.arena, inst, res_undef);
                        }
                    } else if (exit == .terminated) {
                        return .terminated;
                    }
                },
                .@"try", .try_cold => {
                    const tr = air.unwrapTry(inst);
                    try self.recordOrigin(inst, tr.error_union, false, false);
                    try self.propagateMalBytesPtr(inst, tr.error_union);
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
                    }
                    var err_state = try self.cloneState(state);
                    const saved_dbg = self.cur_dbg;
                    _ = try self.analyzeBody(tr.else_body, &err_state, report_errors);
                    self.cur_dbg = saved_dbg;
                },
                .try_ptr, .try_ptr_cold => {
                    const tp = air.unwrapTryPtr(inst);
                    try self.checkRead(state, tp.error_union_ptr, report_errors);
                    try self.recordOrigin(inst, tp.error_union_ptr, true, false);
                    try self.propagateMalBytesPtr(inst, tp.error_union_ptr);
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
