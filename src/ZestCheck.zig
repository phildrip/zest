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

const AllocSlot = struct {
    state: InitState,
    is_zest: bool,
    var_name: ?[:0]const u8,
    undef_loc: ?DbgLoc,
    ptr_target: ?PtrOrigin,
};

const PtrOrigin = struct {
    alloc_idx: u32,
    is_partial: bool,
};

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
    ptr_origins: std.AutoHashMapUnmanaged(Air.Inst.Index, PtrOrigin) = .empty,
    undef_values: std.AutoHashMapUnmanaged(Air.Inst.Index, UndefKind) = .empty,
    block_joins: std.AutoHashMapUnmanaged(Air.Inst.Index, ?StateVec) = .empty,
    block_result_origins: std.AutoHashMapUnmanaged(Air.Inst.Index, ?PtrOrigin) = .empty,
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
                        .ptr_target = null,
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

    fn joinOrigin(a: ?PtrOrigin, b: ?PtrOrigin, a_state: *const StateVec, b_state: *const StateVec) ?PtrOrigin {
        const ao = a orelse return b;
        const bo = b orelse return a;
        if (ao.alloc_idx == bo.alloc_idx and ao.is_partial == bo.is_partial) return ao;
        if (ao.alloc_idx < a_state.items.len and a_state.items[ao.alloc_idx].state != .init) return ao;
        if (bo.alloc_idx < b_state.items.len and b_state.items[bo.alloc_idx].state != .init) return bo;
        return ao;
    }

    fn joinSlot(a: AllocSlot, b: AllocSlot, a_state: *const StateVec, b_state: *const StateVec) AllocSlot {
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
            .ptr_target = joinOrigin(a.ptr_target, b.ptr_target, a_state, b_state),
        };
    }

    fn optOriginEql(a: ?PtrOrigin, b: ?PtrOrigin) bool {
        if (a == null and b == null) return true;
        const ao = a orelse return false;
        const bo = b orelse return false;
        return ao.alloc_idx == bo.alloc_idx and ao.is_partial == bo.is_partial;
    }

    fn joinInto(dst: *StateVec, src: *const StateVec) bool {
        var changed = false;
        const n = @min(dst.items.len, src.items.len);
        for (dst.items[0..n], src.items[0..n]) |*d, s| {
            const joined = joinSlot(d.*, s, dst, src);
            if (joined.state != d.state or !optOriginEql(joined.ptr_target, d.ptr_target)) {
                changed = true;
            }
            d.* = joined;
        }
        return changed;
    }

    fn mergeBlockJoin(self: *UninitChecker, block_inst: Air.Inst.Index, state: *const StateVec, result_ref: Air.Inst.Ref) Allocator.Error!void {
        const slot = self.block_joins.getPtr(block_inst) orelse return;
        if (slot.*) |*existing| {
            if (self.block_result_origins.getPtr(block_inst)) |res_ptr| {
                res_ptr.* = joinOrigin(res_ptr.*, self.getOrigin(result_ref), existing, state);
            }
            _ = joinInto(existing, state);
        } else {
            slot.* = try self.cloneState(state);
            try self.block_result_origins.put(self.arena, block_inst, self.getOrigin(result_ref));
        }
    }

    fn mergeLoopRepeat(self: *UninitChecker, loop_inst: Air.Inst.Index, state: *const StateVec) Allocator.Error!void {
        const slot = self.loop_repeats.getPtr(loop_inst) orelse return;
        if (slot.*) |*existing| {
            _ = joinInto(existing, state);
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
                            if (kind == .full_undef and isNonZestOpaqueCtxField(zcu, agg_ty, i)) {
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
        return reportError(
            self.zcu,
            self.anal_unit,
            read_src,
            null,
            "zest.uninit.read: read of undefined value",
            .{},
        );
    }

    fn recordOrigin(self: *UninitChecker, inst: Air.Inst.Index, base_ref: Air.Inst.Ref, force_partial: bool) Allocator.Error!void {
        const base_inst = base_ref.toIndex() orelse return;
        const base_origin = self.ptr_origins.get(base_inst) orelse return;
        try self.ptr_origins.put(self.arena, inst, .{
            .alloc_idx = base_origin.alloc_idx,
            .is_partial = base_origin.is_partial or force_partial,
        });
    }

    fn getOrigin(self: *const UninitChecker, ref: Air.Inst.Ref) ?PtrOrigin {
        const inst = ref.toIndex() orelse return null;
        return self.ptr_origins.get(inst);
    }

    fn checkRead(self: *const UninitChecker, state: *const StateVec, ptr_ref: Air.Inst.Ref, report_errors: bool) Zcu.SemaError!void {
        if (!report_errors) return;
        const origin = self.getOrigin(ptr_ref) orelse return;
        if (origin.alloc_idx >= state.items.len) return;
        const slot = state.items[origin.alloc_idx];
        if (!slot.is_zest) return;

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

    fn applyWrite(self: *UninitChecker, state: *StateVec, ptr_ref: Air.Inst.Ref, undef_kind: UndefKind, ptr_target: ?PtrOrigin) void {
        const origin = self.getOrigin(ptr_ref) orelse return;
        if (origin.alloc_idx >= state.items.len) return;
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
            return;
        }
        switch (undef_kind) {
            .defined => {
                slot.state = .init;
                slot.undef_loc = null;
                slot.ptr_target = ptr_target;
            },
            .partial_undef => {
                slot.state = .partial;
                slot.undef_loc = self.currentLoc();
                slot.ptr_target = ptr_target;
            },
            .full_undef => {
                slot.state = .uninit;
                slot.undef_loc = self.currentLoc();
                slot.ptr_target = null;
            },
        }
    }

    const SavedBlockJoin = struct {
        inst: Air.Inst.Index,
        state: ?StateVec,
        res_origin: ?PtrOrigin,
    };

    fn saveBlockJoins(self: *UninitChecker) Allocator.Error![]SavedBlockJoin {
        var list: std.ArrayList(SavedBlockJoin) = .empty;
        var it = self.block_joins.iterator();
        while (it.next()) |entry| {
            const inst = entry.key_ptr.*;
            try list.append(self.arena, .{
                .inst = inst,
                .state = if (entry.value_ptr.*) |*sv| try self.cloneState(sv) else null,
                .res_origin = self.block_result_origins.get(inst) orelse null,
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
            try self.block_result_origins.put(self.arena, sj.inst, sj.res_origin);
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
                if (!joinInto(&header_state, &repeat_state)) break;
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
                    if (self.getOrigin(ptr_ref)) |origin| {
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
                        .ptr_target = null,
                    };
                    try self.ptr_origins.put(self.arena, inst, .{
                        .alloc_idx = idx,
                        .is_partial = false,
                    });
                },

                // Pointer derivations
                .bit_cast,
                .ptr_cast,
                .addrspace_cast,
                .array_to_slice,
                .wrap_optional,
                .optional_payload,
                .unwrap_errunion_payload,
                => {
                    try self.recordOrigin(inst, data.ty_op.operand, false);
                },
                .optional_payload_ptr,
                .optional_payload_ptr_set,
                .unwrap_errunion_payload_ptr,
                .errunion_payload_ptr_set,
                .ptr_slice_ptr_ptr,
                .ptr_slice_len_ptr,
                => {
                    try self.recordOrigin(inst, data.ty_op.operand, true);
                },
                .unwrap_errunion_err_ptr => {
                    try self.checkRead(state, data.ty_op.operand, report_errors);
                    try self.recordOrigin(inst, data.ty_op.operand, true);
                },
                .struct_field_ptr_index_0,
                .struct_field_ptr_index_1,
                .struct_field_ptr_index_2,
                .struct_field_ptr_index_3,
                => {
                    try self.recordOrigin(inst, data.ty_op.operand, true);
                },
                .struct_field_ptr => {
                    const extra = air.extraData(Air.StructField, data.ty_pl.payload).data;
                    try self.recordOrigin(inst, extra.struct_operand, true);
                },
                .ptr_elem_ptr, .slice_elem_ptr, .ptr_add, .ptr_sub, .slice => {
                    const bin = air.extraData(Air.Bin, data.ty_pl.payload).data;
                    try self.recordOrigin(inst, bin.lhs, true);
                },
                .select => {
                    try self.checkValueDefined(data.pl_op.operand, report_errors);
                    const bin = air.extraData(Air.Bin, data.pl_op.payload).data;
                    if (joinOrigin(self.getOrigin(bin.lhs), self.getOrigin(bin.rhs), state, state)) |origin| {
                        try self.ptr_origins.put(self.arena, inst, origin);
                    }
                },

                // Aggregate / composite constructors (track internal undef)
                .aggregate_init => {
                    const agg_ty = data.ty_pl.ty;
                    const len = @as(usize, @intCast(agg_ty.arrayLen(self.zcu)));
                    const elems: []const Air.Inst.Ref = @ptrCast(air.extra.items[data.ty_pl.payload..][0..len]);
                    var any_undef = false;
                    var all_full_undef = len > 0;
                    for (elems, 0..) |elem, i| {
                        const kind = self.classifyRefUndef(elem);
                        if (kind != .defined) {
                            if (kind == .full_undef and isNonZestOpaqueCtxField(self.zcu, agg_ty, i)) {
                                all_full_undef = false;
                                continue;
                            }
                            any_undef = true;
                        }
                        if (kind != .full_undef) all_full_undef = false;
                    }
                    if (any_undef) {
                        try self.undef_values.put(self.arena, inst, if (all_full_undef) .full_undef else .partial_undef);
                    }
                },
                .union_init => {
                    const ui = air.extraData(Air.UnionInit, data.ty_pl.payload).data;
                    if (self.classifyRefUndef(ui.init) != .defined) {
                        try self.undef_values.put(self.arena, inst, .partial_undef);
                    }
                },
                .splat => {
                    const kind = self.classifyRefUndef(data.ty_op.operand);
                    if (kind != .defined) {
                        try self.undef_values.put(self.arena, inst, kind);
                    }
                },
                .agg_field_val => {
                    const sf = air.extraData(Air.StructField, data.ty_pl.payload).data;
                    const field_kind: UndefKind = fk: {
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
                    if (field_kind != .defined) {
                        try self.undef_values.put(self.arena, inst, field_kind);
                    }
                },
                .array_elem_val => {
                    try self.checkValueDefined(data.bin_op.rhs, report_errors);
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
                    self.applyWrite(
                        state,
                        data.bin_op.lhs,
                        self.classifyRefUndef(data.bin_op.rhs),
                        self.getOrigin(data.bin_op.rhs),
                    );
                },
                .memset, .memset_safe => {
                    self.applyWrite(state, data.bin_op.lhs, self.classifyRefUndef(data.bin_op.rhs), null);
                },
                .memcpy, .memmove => {
                    try self.checkRead(state, data.bin_op.rhs, report_errors);
                    self.applyWrite(state, data.bin_op.lhs, .defined, null);
                },

                // Reads
                .load => {
                    try self.checkRead(state, data.ty_op.operand, report_errors);
                    if (self.getOrigin(data.ty_op.operand)) |origin| {
                        if (!origin.is_partial and origin.alloc_idx < state.items.len) {
                            if (state.items[origin.alloc_idx].ptr_target) |target| {
                                try self.ptr_origins.put(self.arena, inst, target);
                            }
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
                    try self.block_result_origins.put(self.arena, inst, null);
                    _ = try self.analyzeBody(blk.body, state, report_errors);
                    const res_origin = self.block_result_origins.fetchRemove(inst).?.value;
                    const join_opt = self.block_joins.fetchRemove(inst).?.value;
                    if (join_opt) |join_state| {
                        state.* = join_state;
                        if (res_origin) |ro| {
                            try self.ptr_origins.put(self.arena, inst, ro);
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
                    try self.block_result_origins.put(self.arena, inst, null);
                    const exit = try self.analyzeBody(dbg_blk.body, state, report_errors);
                    const res_origin = self.block_result_origins.fetchRemove(inst).?.value;
                    const join_opt = self.block_joins.fetchRemove(inst).?.value;
                    if (join_opt) |join_state| {
                        state.* = join_state;
                        if (res_origin) |ro| {
                            try self.ptr_origins.put(self.arena, inst, ro);
                        }
                    } else if (exit == .terminated) {
                        return .terminated;
                    }
                },
                .@"try", .try_cold => {
                    const tr = air.unwrapTry(inst);
                    try self.recordOrigin(inst, tr.error_union, false);
                    var err_state = try self.cloneState(state);
                    const saved_dbg = self.cur_dbg;
                    _ = try self.analyzeBody(tr.else_body, &err_state, report_errors);
                    self.cur_dbg = saved_dbg;
                },
                .try_ptr, .try_ptr_cold => {
                    const tp = air.unwrapTryPtr(inst);
                    try self.checkRead(state, tp.error_union_ptr, report_errors);
                    try self.recordOrigin(inst, tp.error_union_ptr, true);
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
                            if (!joinInto(&header_state, &repeat_state)) break;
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
