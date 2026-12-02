//! Zest Pass 4: Static data-race freedom across threads over AIR (and ZIR for spawned workers).

const std = @import("std");
const Allocator = std.mem.Allocator;
const Air = @import("Air.zig");
const InternPool = @import("InternPool.zig");
const Module = @import("Module.zig");
const Type = @import("Type.zig");
const Value = @import("Value.zig");
const Zcu = @import("Zcu.zig");
const Zir = std.zig.Zir;
const ZestCommon = @import("ZestCommon.zig");
const DbgLoc = ZestCommon.DbgLoc;
const Note = ZestCommon.Note;

const ThreadId = u32;

const PlaceRoot = union(enum) {
    local_alloc: u32,
    param: u32,
    call_buf: Air.Inst.Index,
    global_nav: InternPool.Nav.Index,
    uav: InternPool.Index,
};

const SliceRange = ZestCommon.SliceRange;
const rangesOverlap = ZestCommon.rangesOverlap;

const SplitStep = struct {
    call_inst: Air.Inst.Index,
    side: u1,
    epoch: u64 = 0,
};

const PlaceStep = union(enum) {
    field: u32,
    union_field: u32,
    range: SliceRange,
    split: SplitStep,

    fn eql(a: PlaceStep, b: PlaceStep) bool {
        return switch (a) {
            .field => |fa| switch (b) {
                .field => |fb| fa == fb,
                else => false,
            },
            .union_field => |ua| switch (b) {
                .union_field => |ub| ua == ub,
                else => false,
            },
            .range => |ra| switch (b) {
                .range => |rb| ra.start == rb.start and ra.end == rb.end,
                else => false,
            },
            .split => |sa| switch (b) {
                .split => |sb| sa.call_inst == sb.call_inst and sa.epoch == sb.epoch and sa.side == sb.side,
                else => false,
            },
        };
    }

    fn overlaps(a: PlaceStep, b: PlaceStep) bool {
        return switch (a) {
            .field => |fa| switch (b) {
                .field => |fb| fa == fb,
                else => true,
            },
            .union_field => true,
            .range => |ra| switch (b) {
                .range => |rb| rangesOverlap(ra, rb),
                else => true,
            },
            .split => |sa| switch (b) {
                .split => |sb| if (sa.call_inst == sb.call_inst and sa.epoch == sb.epoch) sa.side == sb.side else true,
                else => true,
            },
        };
    }
};

const Place = struct {
    root: PlaceRoot,
    steps: [12]PlaceStep = undefined,
    len: u8 = 0,
    truncated: bool = false,
    pending_elem_offset: ?u64 = null,
    has_pending_offset: bool = false,
    last_range_is_elem_subarray: bool = false,

    fn pushStep(self: Place, step: PlaceStep) Place {
        var next = self;
        if (next.len < next.steps.len) {
            next.steps[next.len] = step;
            next.len += 1;
        } else {
            next.truncated = true;
        }
        next.has_pending_offset = false;
        next.pending_elem_offset = null;
        next.last_range_is_elem_subarray = false;
        return next;
    }

    fn refineOrPushRange(self: Place, start: ?u64, end: ?u64, is_elem_subarray: bool) Place {
        var next = self;
        if (next.len > 0 and next.steps[next.len - 1] == .range and !next.last_range_is_elem_subarray) {
            next.steps[next.len - 1] = .{ .range = .{ .start = start, .end = end } };
        } else if (next.len < next.steps.len) {
            next.steps[next.len] = .{ .range = .{ .start = start, .end = end } };
            next.len += 1;
        } else {
            next.truncated = true;
        }
        next.has_pending_offset = false;
        next.pending_elem_offset = null;
        next.last_range_is_elem_subarray = is_elem_subarray;
        return next;
    }

    fn lastRangeStart(self: Place) ?u64 {
        if (self.has_pending_offset) return self.pending_elem_offset;
        if (self.len > 0 and self.steps[self.len - 1] == .range and !self.last_range_is_elem_subarray) {
            return self.steps[self.len - 1].range.start;
        }
        return null;
    }

    fn stepsOverlap(a: Place, b: Place) bool {
        const common = @min(a.len, b.len);
        for (0..common) |i| {
            if (!a.steps[i].overlaps(b.steps[i])) return false;
        }
        return true;
    }

    fn stepsEqual(a: Place, b: Place) bool {
        if (a.len != b.len or a.truncated != b.truncated) return false;
        for (0..a.len) |i| {
            if (!a.steps[i].eql(b.steps[i])) return false;
        }
        return true;
    }

    fn isPrefixOf(prefix: Place, full: Place) bool {
        if (prefix.truncated or prefix.len > full.len) return false;
        for (0..prefix.len) |i| {
            if (!prefix.steps[i].overlaps(full.steps[i])) return false;
            if (prefix.steps[i] == .range and full.steps[i] == .range) {
                const pr = prefix.steps[i].range;
                const fr = full.steps[i].range;
                if (pr.start != null and fr.start != null and pr.start.? > fr.start.?) return false;
                if (pr.end != null and fr.end != null and pr.end.? < fr.end.?) return false;
                if (pr.start != null and fr.start == null) return false;
                if (pr.end != null and fr.end == null) return false;
            }
        }
        return true;
    }

    fn isExactPath(self: Place) bool {
        if (self.truncated) return false;
        for (0..self.len) |i| {
            switch (self.steps[i]) {
                .union_field => return false,
                .range => |r| {
                    if (r.start == null or r.end == null or r.end.? != r.start.? +| 1) return false;
                },
                .field, .split => {},
            }
        }
        return true;
    }
};

const ThreadBorrow = struct {
    place: Place,
    is_mut: bool,
    is_slice: bool,
    is_sync: bool,
    is_local_stack: bool,
    local_alloc_idx: ?u32,
    borrow_loc: DbgLoc,
    sub_steps: [12]PlaceStep = undefined,
    sub_len: u8 = 0,
    is_opaque_composite: bool = false,
    lock_guarded_struct: ?InternPool.Index = null,

    fn subStepsEqual(a: ThreadBorrow, b: ThreadBorrow) bool {
        if (a.sub_len != b.sub_len) return false;
        for (0..a.sub_len) |i| {
            if (!a.sub_steps[i].eql(b.sub_steps[i])) return false;
        }
        return true;
    }
};

const StoredBorrow = struct {
    path: Place,
    borrow: ThreadBorrow,
};

const ThreadMeta = struct {
    spawn_loc: DbgLoc,
    borrows: []const ThreadBorrow,
    has_local_stack_borrow: bool,
    local_decl_loc: ?DbgLoc,
};

const ThreadState = struct {
    active: bool = false,
    borrowing: bool = false,
};

const SlotThreadBinding = struct {
    path: Place,
    threads: []const ThreadId,
    conditional: bool = false,
};

const AllocInfo = struct {
    inst: Air.Inst.Index,
    is_ret_ptr: bool,
    var_name: ?[:0]const u8 = null,
    decl_loc: ?DbgLoc = null,
};

const SplitPair = struct {
    left: []const Place,
    right: []const Place,
    is_mut: bool = true,
    is_sync: bool = false,
};

const StoredSplitPair = struct {
    path: Place,
    pair: SplitPair,
};

const AnalysisState = struct {
    threads: std.ArrayList(ThreadState),
    slot_threads: [][]const SlotThreadBinding,
    slot_places: [][]const Place,
    slot_split_pairs: [][]const StoredSplitPair,
    slot_borrows: [][]const StoredBorrow,
    slot_non_send_alloc: []bool,
};

const ExitKind = enum {
    terminated,
    fallthrough,
};

const DbgPos = ZestCommon.DbgPos;

const AllocKind = enum {
    none,
    non_send,
    thread_safe,
};

const ZestLockGuard = @import("ZestLockGuard.zig");
const LockGuardedInfo = ZestLockGuard.LockGuardedInfo;

fn placeTouchesLockField(info: LockGuardedInfo, access_place: Place, borrow_place: Place) bool {
    if (access_place.len <= borrow_place.len) return true;
    const step = access_place.steps[borrow_place.len];
    return switch (step) {
        .field => |fidx| fidx == info.lock_field_idx,
        else => true,
    };
}

fn placeTargetsNonLockSyncField(info: LockGuardedInfo, zcu: *const Zcu, access_place: Place, borrow_place: Place) bool {
    if (access_place.len <= borrow_place.len) return false;
    const step = access_place.steps[borrow_place.len];
    const fidx = switch (step) {
        .field => |fi| fi,
        else => return false,
    };
    if (fidx == info.lock_field_idx) return false;
    const ip = &zcu.intern_pool;
    const st = ip.loadStructType(info.struct_ip);
    if (!ZestCommon.structFieldsAreResolved(st, ip)) return false;
    const ftypes = st.field_types.get(ip);
    if (fidx >= ftypes.len) return false;
    return ZestLockGuard.isSynchronizedType(.fromInterned(ftypes[fidx]), zcu, 0);
}

const Checker = struct {
    arena: Allocator,
    zcu: *Zcu,
    air: *const Air,
    anal_unit: InternPool.AnalUnit,
    cur_nav: InternPool.Nav.Index,
    cur_dbg: ?DbgPos = null,
    cur_is_zest: bool,
    zest_call_loc: ?DbgLoc = null,
    main_mod: ?*Module,

    allocs: std.ArrayList(AllocInfo) = .empty,
    alloc_indices: std.AutoHashMapUnmanaged(Air.Inst.Index, u32) = .empty,
    thread_metas: std.ArrayList(ThreadMeta) = .empty,
    spawn_inst_to_tid: std.AutoHashMapUnmanaged(Air.Inst.Index, ThreadId) = .empty,

    // Per-SSA instruction metadata
    inst_places: std.AutoHashMapUnmanaged(Air.Inst.Index, []const Place) = .empty,
    inst_split_pair: std.AutoHashMapUnmanaged(Air.Inst.Index, SplitPair) = .empty,
    inst_nested_split_pairs: std.AutoHashMapUnmanaged(Air.Inst.Index, []const StoredSplitPair) = .empty,
    inst_threads: std.AutoHashMapUnmanaged(Air.Inst.Index, []const ThreadId) = .empty,
    inst_thread_conditional: std.AutoHashMapUnmanaged(Air.Inst.Index, bool) = .empty,
    inst_spawn_call: std.AutoHashMapUnmanaged(Air.Inst.Index, ThreadId) = .empty,
    inst_non_send_alloc: std.AutoHashMapUnmanaged(Air.Inst.Index, bool) = .empty,
    inst_agg_elems: std.AutoHashMapUnmanaged(Air.Inst.Index, []const Air.Inst.Ref) = .empty,
    inst_borrows: std.AutoHashMapUnmanaged(Air.Inst.Index, []const ThreadBorrow) = .empty,

    // Control-flow join tables
    block_joins: std.AutoHashMapUnmanaged(Air.Inst.Index, ?AnalysisState) = .empty,
    block_res_places: std.AutoHashMapUnmanaged(Air.Inst.Index, []const Place) = .empty,
    block_res_split_pair: std.AutoHashMapUnmanaged(Air.Inst.Index, ?SplitPair) = .empty,
    block_res_nested_split_pairs: std.AutoHashMapUnmanaged(Air.Inst.Index, []const StoredSplitPair) = .empty,
    block_res_threads: std.AutoHashMapUnmanaged(Air.Inst.Index, []const ThreadId) = .empty,
    block_res_thread_conditional: std.AutoHashMapUnmanaged(Air.Inst.Index, bool) = .empty,
    block_res_non_send_alloc: std.AutoHashMapUnmanaged(Air.Inst.Index, bool) = .empty,
    block_res_agg_elems: std.AutoHashMapUnmanaged(Air.Inst.Index, []const Air.Inst.Ref) = .empty,
    block_res_borrows: std.AutoHashMapUnmanaged(Air.Inst.Index, []const ThreadBorrow) = .empty,
    loop_repeats: std.AutoHashMapUnmanaged(Air.Inst.Index, ?AnalysisState) = .empty,
    cur_split_epoch: u64 = 0,
    lock_guarded_cache: std.AutoHashMapUnmanaged(InternPool.Index, ?LockGuardedInfo) = .empty,
    cur_lgs_inline_ns: ?Zcu.Namespace.Index = null,

    fn currentLoc(self: *const Checker) DbgLoc {
        return ZestCommon.makeDbgLoc(self.cur_nav, self.cur_dbg);
    }

    fn diagLoc(self: *const Checker) DbgLoc {
        if (self.cur_is_zest) return self.currentLoc();
        return self.zest_call_loc orelse self.currentLoc();
    }

    fn inZestContext(self: *const Checker) bool {
        return self.cur_is_zest or self.zest_call_loc != null;
    }

    // -----------------------------------------------------------------------
    // Pre-pass: collect allocs & var names
    // -----------------------------------------------------------------------

    fn prePass(self: *Checker) Allocator.Error!void {
        var pre_dbg: ?DbgPos = null;
        var pre_nav = self.cur_nav;
        try self.prePassBody(self.air.getMainBody(), &pre_nav, &pre_dbg);
    }

    fn prePassBody(
        self: *Checker,
        body: []const Air.Inst.Index,
        cur_nav: *InternPool.Nav.Index,
        cur_dbg: *?DbgPos,
    ) Allocator.Error!void {
        const air = self.air;
        const tags = air.instructions.items(.tag);
        const datas = air.instructions.items(.data);

        for (body) |inst| {
            const idx = @backingInt(inst);
            const tag = tags[idx];
            const data = datas[idx];
            switch (tag) {
                .dbg_stmt => cur_dbg.* = .{ .line = data.dbg_stmt.line, .column = data.dbg_stmt.column },
                .dbg_var_ptr => {
                    if (data.pl_op.operand.toIndex()) |alloc_inst| {
                        if (self.alloc_indices.get(alloc_inst)) |aidx| {
                            const nts: Air.NullTerminatedString = @enumFromInt(data.pl_op.payload);
                            self.allocs.items[aidx].var_name = nts.toSlice(air.*);
                        }
                    }
                },
                .alloc, .ret_ptr => {
                    const aidx: u32 = @intCast(self.allocs.items.len);
                    try self.alloc_indices.put(self.arena, inst, aidx);
                    const loc: DbgLoc = ZestCommon.makeDbgLoc(cur_nav.*, cur_dbg.*);
                    try self.allocs.append(self.arena, .{
                        .inst = inst,
                        .is_ret_ptr = tag == .ret_ptr,
                        .decl_loc = loc,
                    });
                },
                .block, .loop => {
                    const blk = air.unwrapBlock(inst);
                    try self.prePassBody(blk.body, cur_nav, cur_dbg);
                },
                .dbg_inline_block => {
                    const dbg_blk = air.unwrapDbgBlock(inst);
                    const saved_nav = cur_nav.*;
                    const saved_dbg = cur_dbg.*;
                    cur_nav.* = self.zcu.funcInfo(dbg_blk.func).owner_nav;
                    cur_dbg.* = null;
                    try self.prePassBody(dbg_blk.body, cur_nav, cur_dbg);
                    cur_nav.* = saved_nav;
                    cur_dbg.* = saved_dbg;
                },
                .cond_br => {
                    const cb = air.unwrapCondBr(inst);
                    const saved_dbg = cur_dbg.*;
                    try self.prePassBody(cb.then_body, cur_nav, cur_dbg);
                    cur_dbg.* = saved_dbg;
                    try self.prePassBody(cb.else_body, cur_nav, cur_dbg);
                },
                .switch_br, .loop_switch_br => {
                    const sw = air.unwrapSwitch(inst);
                    const saved_dbg = cur_dbg.*;
                    var it = sw.iterateCases();
                    while (it.next()) |c| {
                        cur_dbg.* = saved_dbg;
                        try self.prePassBody(c.body, cur_nav, cur_dbg);
                    }
                    const else_body = it.elseBody();
                    if (else_body.len > 0) {
                        cur_dbg.* = saved_dbg;
                        try self.prePassBody(else_body, cur_nav, cur_dbg);
                    }
                },
                .@"try", .try_cold => {
                    const tr = air.unwrapTry(inst);
                    const saved_dbg = cur_dbg.*;
                    try self.prePassBody(tr.else_body, cur_nav, cur_dbg);
                    cur_dbg.* = saved_dbg;
                },
                .try_ptr, .try_ptr_cold => {
                    const tp = air.unwrapTryPtr(inst);
                    const saved_dbg = cur_dbg.*;
                    try self.prePassBody(tp.else_body, cur_nav, cur_dbg);
                    cur_dbg.* = saved_dbg;
                },
                else => {},
            }
        }
    }

    // -----------------------------------------------------------------------
    // Type, Callee & InternPool Classification Helpers
    // -----------------------------------------------------------------------

    const isPoisonOrNone = ZestCommon.isPoisonOrNone;
    const structFieldsAreResolved = ZestCommon.structFieldsAreResolved;
    const unionFieldsAreResolved = ZestCommon.unionFieldsAreResolved;
    const isStructNamed = ZestCommon.isStructNamed;

    fn isThreadType(ty: Type, zcu: *const Zcu) bool {
        return isStructNamed(ty, zcu, "Thread");
    }

    const isMemAllocatorType = ZestCommon.isMemAllocatorType;
    const unwrapOptAndErr = ZestCommon.unwrapOptAndErr;
    const isTypedPtrOrSlice = ZestCommon.isTypedPtrOrSlice;
    const isMutablePtrOrSlice = ZestCommon.isMutablePtrOrSlice;

    fn typeCanContainPtrOrSlice(ty: Type, zcu: *const Zcu, depth: u8) bool {
        return ZestCommon.typeCanContainPtrOrSlice(ty, zcu, depth, .{ .allow_opaque = false, .max_depth = 8 });
    }


    const isSynchronizedType = ZestLockGuard.isSynchronizedType;
    const isNonSendType = ZestLockGuard.isNonSendType;
    const typeHasMutablePtr = ZestLockGuard.typeHasMutablePtr;
    const resolveFuncIp = ZestLockGuard.resolveFuncIp;
    const funcNamespace = ZestLockGuard.funcNamespace;
    const DeclTarget = ZestLockGuard.DeclTarget;
    const ScopeRef = ZestLockGuard.ScopeRef;
    const lookupInScopeSingle = ZestLockGuard.lookupInScopeSingle;
    const lookupInScopeChain = ZestLockGuard.lookupInScopeChain;
    const targetHasMutablePtrType = ZestLockGuard.targetHasMutablePtrType;
    const isTargetUnsyncGlobalVar = ZestLockGuard.isTargetUnsyncGlobalVar;
    const isTargetMutableGlobalPtrOrSlice = ZestLockGuard.isTargetMutableGlobalPtrOrSlice;
    const resolveTargetScope = ZestLockGuard.resolveTargetScope;
    const ZirCalleeTarget = ZestLockGuard.ZirCalleeTarget;
    const resolveTargetToZirFunc = ZestLockGuard.resolveTargetToZirFunc;


    const resolveCalleeNav = ZestCommon.resolveOrigCalleeNav;
    const isZestSplitAt = ZestCommon.isZestSplitAt;
    const classifyOutSliceCall = ZestCommon.classifyOutSliceCall;
    const classifyPoolCall = ZestCommon.classifyPoolCall;

    const ThreadCallKind = enum {
        none,
        thread_spawn,
        thread_join,
        thread_detach,
    };

    fn classifyThreadCall(
        zcu: *const Zcu,
        air: *const Air,
        callee: Air.Inst.Ref,
        args: []const Air.Inst.Ref,
        ret_ty: Type,
    ) ThreadCallKind {
        const ip = &zcu.intern_pool;
        const nav = resolveCalleeNav(zcu, callee) orelse return .none;
        const fqn = ip.getNav(nav).fqn.toSlice(ip);

        if ((std.mem.eql(u8, fqn, "Thread.spawn") or std.mem.endsWith(u8, fqn, ".Thread.spawn")) and
            args.len >= 2 and isThreadType(unwrapOptAndErr(ret_ty, zcu), zcu))
        {
            return .thread_spawn;
        }
        if ((std.mem.eql(u8, fqn, "Thread.join") or std.mem.endsWith(u8, fqn, ".Thread.join")) and
            args.len >= 1 and isThreadType(unwrapOptAndErr(air.typeOf(args[0], ip), zcu), zcu))
        {
            return .thread_join;
        }
        if ((std.mem.eql(u8, fqn, "Thread.detach") or std.mem.endsWith(u8, fqn, ".Thread.detach")) and
            args.len >= 1 and isThreadType(unwrapOptAndErr(air.typeOf(args[0], ip), zcu), zcu))
        {
            return .thread_detach;
        }
        return .none;
    }

    fn classifyAllocGetter(zcu: *const Zcu, callee: Air.Inst.Ref, ret_ty: Type) AllocKind {
        if (!isMemAllocatorType(unwrapOptAndErr(ret_ty, zcu), zcu)) return .none;
        const ip = &zcu.intern_pool;
        const nav = resolveCalleeNav(zcu, callee) orelse return .none;
        const fqn = ip.getNav(nav).fqn.toSlice(ip);
        if (std.mem.indexOf(u8, fqn, "ArenaAllocator.allocator") != null or
            std.mem.indexOf(u8, fqn, "FixedBufferAllocator.allocator") != null or
            std.mem.indexOf(u8, fqn, "StackFallbackAllocator(") != null)
        {
            return .non_send;
        }
        if (std.mem.indexOf(u8, fqn, "ThreadSafeAllocator.allocator") != null) {
            return .thread_safe;
        }
        return .none;
    }

    fn isIpNonSendAllocator(zcu: *const Zcu, ip_idx: InternPool.Index, depth: u8) bool {
        if (depth >= 8) return false;
        const ip = &zcu.intern_pool;
        if (ip.isUndef(ip_idx)) return false;
        switch (ip.indexToKey(ip_idx)) {
            .aggregate => |agg| {
                const agg_ty: Type = .fromInterned(agg.ty);
                if (isMemAllocatorType(agg_ty, zcu)) {
                    switch (agg.storage) {
                        .elems => |elems| {
                            if (elems.len >= 2) {
                                if (Value.fromInterned(elems[1]).pointerNav(zcu)) |vtable_nav| {
                                    const fqn = ip.getNav(vtable_nav).fqn.toSlice(ip);
                                    if (std.mem.indexOf(u8, fqn, "ArenaAllocator") != null or
                                        std.mem.indexOf(u8, fqn, "FixedBufferAllocator") != null or
                                        std.mem.indexOf(u8, fqn, "StackFallbackAllocator") != null)
                                    {
                                        return true;
                                    }
                                }
                            }
                        },
                        else => {},
                    }
                    return false;
                }
                switch (agg.storage) {
                    .elems => |elems| {
                        for (elems) |el| {
                            if (isIpNonSendAllocator(zcu, el, depth + 1)) return true;
                        }
                    },
                    .repeated_elem => |el| return isIpNonSendAllocator(zcu, el, depth + 1),
                    .bytes => {},
                }
                return false;
            },
            .opt => |opt| if (opt.val != .none) return isIpNonSendAllocator(zcu, opt.val, depth + 1),
            .error_union => |eu| switch (eu.val) {
                .payload => |pl| return isIpNonSendAllocator(zcu, pl, depth + 1),
                .err_name => {},
            },
            .un => |un| if (un.tag != .none) return isIpNonSendAllocator(zcu, un.val, depth + 1),
            else => {},
        }
        return false;
    }

    fn isRefNonSendAllocator(
        self: *const Checker,
        state: *const AnalysisState,
        ref: Air.Inst.Ref,
        ty: Type,
        depth: u8,
    ) bool {
        if (depth >= 8) return false;
        if (ref.toInterned()) |ip_idx| {
            return isIpNonSendAllocator(self.zcu, ip_idx, depth);
        }
        const inst = ref.toIndex() orelse return false;
        if (self.inst_non_send_alloc.get(inst) orelse false) return true;
        if (self.inst_agg_elems.get(inst)) |elems| {
            const ip = &self.zcu.intern_pool;
            for (elems) |el| {
                if (self.isRefNonSendAllocator(state, el, self.air.typeOf(el, ip), depth + 1)) return true;
            }
        }
        const u = unwrapOptAndErr(ty, self.zcu);
        if (isMemAllocatorType(u, self.zcu) or
            (isTypedPtrOrSlice(u, self.zcu) and isMemAllocatorType(unwrapOptAndErr(u.childType(self.zcu), self.zcu), self.zcu)) or
            (!isPoisonOrNone(u) and u.zigTypeTag(self.zcu) == .@"struct"))
        {
            for (self.getPlaces(ref)) |p| {
                if (p.root == .local_alloc and p.root.local_alloc < state.slot_non_send_alloc.len) {
                    if (state.slot_non_send_alloc[p.root.local_alloc]) return true;
                }
            }
        }
        return false;
    }

    // -----------------------------------------------------------------------
    // Place & Slice Overlap Helpers
    // -----------------------------------------------------------------------

    const getConstU64 = ZestCommon.getConstU64;

    fn ipPtrToPlace(zcu: *const Zcu, ip_idx: InternPool.Index, depth: u8) ?Place {
        if (depth >= 16) return null;
        const ip = &zcu.intern_pool;
        switch (ip.indexToKey(ip_idx)) {
            .ptr => |ptr| {
                var p: Place = switch (ptr.base_addr) {
                    .nav => |nav| .{ .root = .{ .global_nav = nav } },
                    .uav => |uav| .{ .root = .{ .uav = uav.val } },
                    .field => |f| blk: {
                        const base_p = ipPtrToPlace(zcu, f.base, depth + 1) orelse return null;
                        const base_ty: Type = .fromInterned(ip.typeOf(f.base));
                        const u_base = unwrapOptAndErr(base_ty, zcu);
                        const is_union = isTypedPtrOrSlice(base_ty, zcu) and
                            u_base.childType(zcu).zigTypeTag(zcu) == .@"union";
                        break :blk base_p.pushStep(if (is_union)
                            .{ .union_field = @intCast(f.index) }
                        else
                            .{ .field = @intCast(f.index) });
                    },
                    .arr_elem => |e| blk: {
                        const base_p = ipPtrToPlace(zcu, e.base, depth + 1) orelse return null;
                        const elem_ty: Type = .fromInterned(ip.typeOf(ip_idx));
                        const u_elem = unwrapOptAndErr(elem_ty, zcu);
                        const is_subarray = isTypedPtrOrSlice(elem_ty, zcu) and
                            u_elem.childType(zcu).zigTypeTag(zcu) == .array;
                        break :blk base_p.refineOrPushRange(e.index, e.index +| 1, is_subarray);
                    },
                    .eu_payload, .opt_payload => |base| ipPtrToPlace(zcu, base, depth + 1) orelse return null,
                    else => return null,
                };
                if (ptr.byte_offset != 0) {
                    // Non-zero byte offset: conservatively widen to root so we don't misclassify sub-offsets
                    p.len = 0;
                    p.truncated = false;
                }
                return p;
            },
            .slice => |sl| {
                const base_p = ipPtrToPlace(zcu, sl.ptr, depth + 1) orelse return null;
                const len_c = getConstU64(zcu, .fromIntern(sl.len));
                const s: u64 = base_p.lastRangeStart() orelse 0;
                return base_p.refineOrPushRange(s, if (len_c) |l| s +| l else null, false);
            },
            .opt => |opt| if (opt.val != .none) return ipPtrToPlace(zcu, opt.val, depth + 1) else return null,
            .error_union => |eu| switch (eu.val) {
                .payload => |pl| return ipPtrToPlace(zcu, pl, depth + 1),
                .err_name => return null,
            },
            else => return null,
        }
    }

    fn getPlaces(self: *const Checker, ref: Air.Inst.Ref) []const Place {
        if (ref.toIndex()) |inst| {
            return self.inst_places.get(inst) orelse &.{};
        }
        if (ref.toInterned()) |ip_idx| {
            if (ipPtrToPlace(self.zcu, ip_idx, 0)) |p| {
                const single = self.arena.alloc(Place, 1) catch return &.{};
                single[0] = p;
                return single;
            }
        }
        return &.{};
    }

    fn setInstPlace(self: *Checker, inst: Air.Inst.Index, p: Place) Allocator.Error!void {
        const single = try self.arena.alloc(Place, 1);
        single[0] = p;
        try self.inst_places.put(self.arena, inst, single);
    }

    fn setInstPlaces(self: *Checker, inst: Air.Inst.Index, ps: []const Place) Allocator.Error!void {
        if (ps.len == 0) return;
        try self.inst_places.put(self.arena, inst, ps);
    }

    fn rootsEqual(a: PlaceRoot, b: PlaceRoot) bool {
        return switch (a) {
            .local_alloc => |ai| switch (b) {
                .local_alloc => |bi| ai == bi,
                else => false,
            },
            .param => |ai| switch (b) {
                .param => |bi| ai == bi,
                else => false,
            },
            .call_buf => |ai| switch (b) {
                .call_buf => |bi| ai == bi,
                else => false,
            },
            .global_nav => |ai| switch (b) {
                .global_nav => |bi| ai == bi,
                else => false,
            },
            .uav => |ai| switch (b) {
                .uav => |bi| ai == bi,
                else => false,
            },
        };
    }

    fn placeEql(a: Place, b: Place) bool {
        return rootsEqual(a.root, b.root) and a.stepsEqual(b);
    }

    fn placesOverlap(a: Place, b: Place) bool {
        if (!rootsEqual(a.root, b.root)) return false;
        return a.stepsOverlap(b);
    }

    // -----------------------------------------------------------------------
    // State Cloning & Joining
    // -----------------------------------------------------------------------

    fn initState(self: *Checker) Allocator.Error!AnalysisState {
        const n = self.allocs.items.len;
        const slot_threads = try self.arena.alloc([]const SlotThreadBinding, n);
        const slot_places = try self.arena.alloc([]const Place, n);
        const slot_split_pairs = try self.arena.alloc([]const StoredSplitPair, n);
        const slot_borrows = try self.arena.alloc([]const StoredBorrow, n);
        const slot_non_send_alloc = try self.arena.alloc(bool, n);
        @memset(slot_threads, &.{});
        @memset(slot_places, &.{});
        @memset(slot_split_pairs, &.{});
        @memset(slot_borrows, &.{});
        @memset(slot_non_send_alloc, false);
        return .{
            .threads = .empty,
            .slot_threads = slot_threads,
            .slot_places = slot_places,
            .slot_split_pairs = slot_split_pairs,
            .slot_borrows = slot_borrows,
            .slot_non_send_alloc = slot_non_send_alloc,
        };
    }

    fn cloneState(self: *Checker, src: *const AnalysisState) Allocator.Error!AnalysisState {
        var threads_copy: std.ArrayList(ThreadState) = .empty;
        try threads_copy.appendSlice(self.arena, src.threads.items);

        const slot_threads = try self.arena.alloc([]const SlotThreadBinding, src.slot_threads.len);
        @memcpy(slot_threads, src.slot_threads);

        const slot_places = try self.arena.alloc([]const Place, src.slot_places.len);
        @memcpy(slot_places, src.slot_places);

        const slot_split_pairs = try self.arena.alloc([]const StoredSplitPair, src.slot_split_pairs.len);
        @memcpy(slot_split_pairs, src.slot_split_pairs);

        const slot_borrows = try self.arena.alloc([]const StoredBorrow, src.slot_borrows.len);
        @memcpy(slot_borrows, src.slot_borrows);

        const slot_non_send_alloc = try self.arena.alloc(bool, src.slot_non_send_alloc.len);
        @memcpy(slot_non_send_alloc, src.slot_non_send_alloc);

        return .{
            .threads = threads_copy,
            .slot_threads = slot_threads,
            .slot_places = slot_places,
            .slot_split_pairs = slot_split_pairs,
            .slot_borrows = slot_borrows,
            .slot_non_send_alloc = slot_non_send_alloc,
        };
    }

    fn mergeThreadIdLists(self: *const Checker, a: []const ThreadId, b: []const ThreadId) Allocator.Error![]const ThreadId {
        if (b.len == 0) return a;
        if (a.len == 0) return b;
        var out: std.ArrayList(ThreadId) = .empty;
        try out.appendSlice(self.arena, a);
        for (b) |tid| {
            var found = false;
            for (out.items) |ex| {
                if (ex == tid) {
                    found = true;
                    break;
                }
            }
            if (!found) try out.append(self.arena, tid);
        }
        return out.items;
    }

    fn mergePlaceLists(self: *const Checker, a: []const Place, b: []const Place) Allocator.Error![]const Place {
        if (b.len == 0) return a;
        if (a.len == 0) return try self.arena.dupe(Place, b);
        var out: std.ArrayList(Place) = .empty;
        try out.appendSlice(self.arena, a);
        for (b) |pb| {
            var found = false;
            for (out.items) |pa| {
                if (placeEql(pa, pb)) {
                    found = true;
                    break;
                }
            }
            if (!found) try out.append(self.arena, pb);
        }
        return out.items;
    }

    fn mergeRefChunks(
        self: *const Checker,
        a: []const Air.Inst.Ref,
        b: []const Air.Inst.Ref,
        arity: usize,
    ) Allocator.Error![]const Air.Inst.Ref {
        if (b.len == 0) return a;
        if (a.len == 0) {
            if (arity > 1 and b.len == 1 and arity <= 64) {
                const expanded = try self.arena.alloc(Air.Inst.Ref, arity);
                @memset(expanded, b[0]);
                return expanded;
            }
            return b;
        }
        var out: std.ArrayList(Air.Inst.Ref) = .empty;
        try out.appendSlice(self.arena, a);

        // Normalize single-element splat to a full arity-sized chunk when merging with tuple/array branches
        var b_buf: [64]Air.Inst.Ref = undefined;
        const b_chunks: []const Air.Inst.Ref = if (arity > 1 and b.len == 1 and arity <= b_buf.len) blk: {
            @memset(b_buf[0..arity], b[0]);
            break :blk b_buf[0..arity];
        } else b;

        if (arity > 0 and out.items.len % arity == 0 and b_chunks.len % arity == 0) {
            var off: usize = 0;
            while (off + arity <= b_chunks.len) : (off += arity) {
                const chunk = b_chunks[off .. off + arity];
                var found = false;
                var a_off: usize = 0;
                while (a_off + arity <= out.items.len) : (a_off += arity) {
                    if (std.mem.eql(Air.Inst.Ref, out.items[a_off .. a_off + arity], chunk)) {
                        found = true;
                        break;
                    }
                }
                if (!found) try out.appendSlice(self.arena, chunk);
            }
            return out.items;
        }

        // Fallback if arities cannot be aligned
        try out.appendSlice(self.arena, b_chunks);
        return out.items;
    }

    fn slotHasTid(slots: []const SlotThreadBinding, path: Place, tid: ThreadId) bool {
        for (slots) |sb| {
            if (path.stepsOverlap(sb.path)) {
                for (sb.threads) |t| {
                    if (t == tid) return true;
                }
            }
        }
        return false;
    }

    fn anyTidActiveWithoutSlot(
        tids: []const ThreadId,
        path: Place,
        other_slots: []const SlotThreadBinding,
        other_threads: []const ThreadState,
    ) bool {
        for (tids) |tid| {
            if (tid < other_threads.len and other_threads[tid].active) {
                if (!slotHasTid(other_slots, path, tid)) return true;
            }
        }
        return false;
    }

    fn mergeSlotThreadBindings(
        self: *const Checker,
        a: []const SlotThreadBinding,
        b: []const SlotThreadBinding,
        a_threads: []const ThreadState,
        b_threads: []const ThreadState,
    ) Allocator.Error!struct { items: []const SlotThreadBinding, changed: bool } {
        if (a.len == 0 and b.len == 0) return .{ .items = a, .changed = false };
        var changed = false;
        var out: std.ArrayList(SlotThreadBinding) = .empty;
        try out.appendSlice(self.arena, a);
        for (out.items) |*ex| {
            var matched: ?SlotThreadBinding = null;
            for (b) |sb| {
                if (ex.path.stepsEqual(sb.path)) {
                    matched = sb;
                    break;
                }
            }
            if (matched) |sb| {
                const prev_threads = ex.threads;
                const prev_len = prev_threads.len;
                const prev_cond = ex.conditional;
                ex.threads = try self.mergeThreadIdLists(prev_threads, sb.threads);
                if (ex.threads.len != prev_len) changed = true;
                if (sb.conditional) ex.conditional = true;
                for (ex.threads) |tid| {
                    if (!hasTidInSlice(sb.threads, tid) and tid < b_threads.len and b_threads[tid].active) {
                        ex.conditional = true;
                    }
                    if (!hasTidInSlice(prev_threads, tid) and tid < a_threads.len and a_threads[tid].active) {
                        ex.conditional = true;
                    }
                }
                if (ex.conditional != prev_cond) changed = true;
            } else if (!ex.conditional and anyTidActiveWithoutSlot(ex.threads, ex.path, b, b_threads)) {
                ex.conditional = true;
                changed = true;
            }
        }
        for (b) |sb| {
            var found = false;
            for (out.items) |ex| {
                if (ex.path.stepsEqual(sb.path)) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                var item = sb;
                if (!item.conditional and anyTidActiveWithoutSlot(item.threads, item.path, a, a_threads)) {
                    item.conditional = true;
                }
                try out.append(self.arena, item);
                changed = true;
            }
        }
        return .{ .items = out.items, .changed = changed };
    }

    fn mergeStoredBorrows(
        self: *const Checker,
        a: []const StoredBorrow,
        b: []const StoredBorrow,
    ) Allocator.Error!struct { items: []const StoredBorrow, changed: bool } {
        if (b.len == 0) return .{ .items = a, .changed = false };
        if (a.len == 0) return .{ .items = try self.arena.dupe(StoredBorrow, b), .changed = true };
        var changed = false;
        var out: std.ArrayList(StoredBorrow) = .empty;
        try out.appendSlice(self.arena, a);
        for (b) |sb| {
            var found = false;
            for (out.items) |ex| {
                if (ex.path.stepsEqual(sb.path) and
                    ex.borrow.is_mut == sb.borrow.is_mut and
                    ex.borrow.is_opaque_composite == sb.borrow.is_opaque_composite and
                    ex.borrow.lock_guarded_struct == sb.borrow.lock_guarded_struct and
                    placeEql(ex.borrow.place, sb.borrow.place))
                {
                    found = true;
                    break;
                }
            }
            if (!found) {
                try out.append(self.arena, sb);
                changed = true;
            }
        }
        return .{ .items = out.items, .changed = changed };
    }

    fn mergeThreadBorrowLists(
        self: *const Checker,
        a: []const ThreadBorrow,
        b: []const ThreadBorrow,
    ) Allocator.Error![]const ThreadBorrow {
        if (b.len == 0) return a;
        if (a.len == 0) return try self.arena.dupe(ThreadBorrow, b);
        var out: std.ArrayList(ThreadBorrow) = .empty;
        try out.appendSlice(self.arena, a);
        for (b) |tb| {
            var found = false;
            for (out.items) |ex| {
                if (ex.is_mut == tb.is_mut and
                    ex.is_opaque_composite == tb.is_opaque_composite and
                    ex.lock_guarded_struct == tb.lock_guarded_struct and
                    ex.subStepsEqual(tb) and
                    placeEql(ex.place, tb.place))
                {
                    found = true;
                    break;
                }
            }
            if (!found) try out.append(self.arena, tb);
        }
        return out.items;
    }

    fn joinStateInto(self: *Checker, dst: *AnalysisState, src: *const AnalysisState) Allocator.Error!bool {
        var changed = false;
        if (dst.threads.items.len < src.threads.items.len) {
            const old_len = dst.threads.items.len;
            try dst.threads.resize(self.arena, src.threads.items.len);
            for (dst.threads.items[old_len..], src.threads.items[old_len..]) |*d, s| {
                d.* = s;
                if (s.active or s.borrowing) changed = true;
            }
        }
        const nt = @min(dst.threads.items.len, src.threads.items.len);
        for (dst.threads.items[0..nt], src.threads.items[0..nt]) |*d, s| {
            if ((s.active and !d.active) or (s.borrowing and !d.borrowing)) {
                d.active = d.active or s.active;
                d.borrowing = d.borrowing or s.borrowing;
                changed = true;
            }
        }

        const ns = @min(dst.slot_threads.len, src.slot_threads.len);
        for (0..ns) |i| {
            const m_st = try self.mergeSlotThreadBindings(
                dst.slot_threads[i],
                src.slot_threads[i],
                dst.threads.items,
                src.threads.items,
            );
            if (m_st.changed) changed = true;
            dst.slot_threads[i] = m_st.items;

            const prev_plen = dst.slot_places[i].len;
            dst.slot_places[i] = try self.mergePlaceLists(dst.slot_places[i], src.slot_places[i]);
            if (dst.slot_places[i].len != prev_plen) changed = true;

            const m_ssp = try self.mergeStoredSplitPairs(dst.slot_split_pairs[i], src.slot_split_pairs[i]);
            if (m_ssp.changed) changed = true;
            dst.slot_split_pairs[i] = m_ssp.items;

            const m_sb = try self.mergeStoredBorrows(dst.slot_borrows[i], src.slot_borrows[i]);
            if (m_sb.changed) changed = true;
            dst.slot_borrows[i] = m_sb.items;

            if (src.slot_non_send_alloc[i] and !dst.slot_non_send_alloc[i]) {
                dst.slot_non_send_alloc[i] = true;
                changed = true;
            }
        }
        return changed;
    }

    fn hasTidInSlice(tids: []const ThreadId, tid: ThreadId) bool {
        for (tids) |t| {
            if (t == tid) return true;
        }
        return false;
    }

    fn aggTypeArity(self: *const Checker, ty: Type, fallback: usize) usize {
        return ZestCommon.aggTypeArity(self.zcu, ty, fallback);
    }

    fn mergeSplitPairs(self: *const Checker, a: ?SplitPair, b: ?SplitPair) Allocator.Error!?SplitPair {
        const av = a orelse return b;
        const bv = b orelse return a;
        return .{
            .left = try self.mergePlaceLists(av.left, bv.left),
            .right = try self.mergePlaceLists(av.right, bv.right),
            .is_mut = av.is_mut or bv.is_mut,
            .is_sync = av.is_sync and bv.is_sync,
        };
    }

    fn mergeStoredSplitPairs(
        self: *const Checker,
        a: []const StoredSplitPair,
        b: []const StoredSplitPair,
    ) Allocator.Error!struct { items: []const StoredSplitPair, changed: bool } {
        if (b.len == 0) return .{ .items = a, .changed = false };
        if (a.len == 0) return .{ .items = try self.arena.dupe(StoredSplitPair, b), .changed = true };
        var changed = false;
        var out: std.ArrayList(StoredSplitPair) = .empty;
        try out.appendSlice(self.arena, a);
        for (b) |sb| {
            var matched: ?usize = null;
            for (out.items, 0..) |ex, idx| {
                if (ex.path.stepsEqual(sb.path)) {
                    matched = idx;
                    break;
                }
            }
            if (matched) |idx| {
                const prev_l = out.items[idx].pair.left.len;
                const prev_r = out.items[idx].pair.right.len;
                const prev_mut = out.items[idx].pair.is_mut;
                const merged = (try self.mergeSplitPairs(out.items[idx].pair, sb.pair)).?;
                out.items[idx].pair = merged;
                if (merged.left.len != prev_l or merged.right.len != prev_r or merged.is_mut != prev_mut) {
                    changed = true;
                }
            } else {
                try out.append(self.arena, sb);
                changed = true;
            }
        }
        return .{ .items = out.items, .changed = changed };
    }

    fn mergeBlockJoin(
        self: *Checker,
        block_inst: Air.Inst.Index,
        state: *const AnalysisState,
        result_ref: Air.Inst.Ref,
    ) Allocator.Error!void {
        const slot = self.block_joins.getPtr(block_inst) orelse return;
        const res_places = self.getPlaces(result_ref);
        const res_split = if (result_ref.toIndex()) |ri| self.inst_split_pair.get(ri) else null;
        const res_nested_sp = if (result_ref.toIndex()) |ri| (self.inst_nested_split_pairs.get(ri) orelse &.{}) else &.{};
        const res_threads = self.getInstThreads(result_ref);
        const res_thread_cond = self.isRefThreadsConditional(state, result_ref);
        const res_ty = self.air.typeOf(result_ref, &self.zcu.intern_pool);
        const res_ns = self.isRefNonSendAllocator(state, result_ref, res_ty, 0);
        const res_agg = if (result_ref.toIndex()) |ri| (self.inst_agg_elems.get(ri) orelse &.{}) else &.{};
        const res_arity = self.aggTypeArity(res_ty, res_agg.len);
        var res_borrows_list: std.ArrayList(ThreadBorrow) = .empty;
        if (result_ref.toIndex()) |ri| {
            if (self.inst_borrows.get(ri)) |ibs| {
                try res_borrows_list.appendSlice(self.arena, ibs);
            }
        } else {
            try self.collectBorrowsFromRef(state, result_ref, res_ty, null, &res_borrows_list, 0);
        }
        const res_borrows = res_borrows_list.items;

        if (slot.*) |*existing| {
            const existing_threads = self.block_res_threads.get(block_inst) orelse &.{};
            var became_cond = res_thread_cond;
            for (existing_threads) |tid| {
                if (!hasTidInSlice(res_threads, tid) and tid < state.threads.items.len and state.threads.items[tid].active) {
                    became_cond = true;
                }
            }
            for (res_threads) |tid| {
                if (!hasTidInSlice(existing_threads, tid) and tid < existing.threads.items.len and existing.threads.items[tid].active) {
                    became_cond = true;
                }
            }
            _ = try self.joinStateInto(existing, state);
            if (self.block_res_places.getPtr(block_inst)) |pp| {
                pp.* = try self.mergePlaceLists(pp.*, res_places);
            }
            if (self.block_res_split_pair.getPtr(block_inst)) |sp| {
                sp.* = try self.mergeSplitPairs(sp.*, res_split);
            }
            if (self.block_res_nested_split_pairs.getPtr(block_inst)) |nsp| {
                const m_nsp = try self.mergeStoredSplitPairs(nsp.*, res_nested_sp);
                nsp.* = m_nsp.items;
            }
            if (self.block_res_threads.getPtr(block_inst)) |tp| {
                tp.* = try self.mergeThreadIdLists(tp.*, res_threads);
            }
            if (self.block_res_thread_conditional.getPtr(block_inst)) |cp| {
                if (became_cond) cp.* = true;
            }
            if (self.block_res_non_send_alloc.getPtr(block_inst)) |np| {
                np.* = np.* or res_ns;
            }
            if (self.block_res_agg_elems.getPtr(block_inst)) |ap| {
                const agg_arity = if (res_arity > 0) res_arity else ap.*.len;
                ap.* = try self.mergeRefChunks(ap.*, res_agg, agg_arity);
            }
            if (self.block_res_borrows.getPtr(block_inst)) |bp| {
                bp.* = try self.mergeThreadBorrowLists(bp.*, res_borrows);
            }
        } else {
            const init_agg = try self.mergeRefChunks(&.{}, res_agg, res_arity);
            slot.* = try self.cloneState(state);
            try self.block_res_places.put(self.arena, block_inst, res_places);
            try self.block_res_split_pair.put(self.arena, block_inst, res_split);
            try self.block_res_nested_split_pairs.put(self.arena, block_inst, res_nested_sp);
            try self.block_res_threads.put(self.arena, block_inst, res_threads);
            try self.block_res_thread_conditional.put(self.arena, block_inst, res_thread_cond);
            try self.block_res_non_send_alloc.put(self.arena, block_inst, res_ns);
            try self.block_res_agg_elems.put(self.arena, block_inst, init_agg);
            try self.block_res_borrows.put(self.arena, block_inst, res_borrows);
        }
    }

    fn mergeLoopRepeat(self: *Checker, loop_inst: Air.Inst.Index, state: *const AnalysisState) Allocator.Error!void {
        const slot = self.loop_repeats.getPtr(loop_inst) orelse return;
        if (slot.*) |*existing| {
            _ = try self.joinStateInto(existing, state);
        } else {
            slot.* = try self.cloneState(state);
        }
    }

    const SavedBlockJoin = struct {
        inst: Air.Inst.Index,
        state: ?AnalysisState,
        res_places: []const Place,
        res_split: ?SplitPair,
        res_nested_split_pairs: []const StoredSplitPair,
        res_threads: []const ThreadId,
        res_thread_cond: bool,
        res_ns: bool,
        res_agg: []const Air.Inst.Ref,
        res_borrows: []const ThreadBorrow,
    };

    fn saveBlockJoins(self: *Checker) Allocator.Error![]SavedBlockJoin {
        var list: std.ArrayList(SavedBlockJoin) = .empty;
        var it = self.block_joins.iterator();
        while (it.next()) |entry| {
            const inst = entry.key_ptr.*;
            try list.append(self.arena, .{
                .inst = inst,
                .state = if (entry.value_ptr.*) |*sv| try self.cloneState(sv) else null,
                .res_places = self.block_res_places.get(inst) orelse &.{},
                .res_split = self.block_res_split_pair.get(inst) orelse null,
                .res_nested_split_pairs = self.block_res_nested_split_pairs.get(inst) orelse &.{},
                .res_threads = self.block_res_threads.get(inst) orelse &.{},
                .res_thread_cond = self.block_res_thread_conditional.get(inst) orelse false,
                .res_ns = self.block_res_non_send_alloc.get(inst) orelse false,
                .res_agg = self.block_res_agg_elems.get(inst) orelse &.{},
                .res_borrows = self.block_res_borrows.get(inst) orelse &.{},
            });
        }
        return list.items;
    }

    fn restoreBlockJoins(self: *Checker, saved: []const SavedBlockJoin, clone_values: bool) Allocator.Error!void {
        for (saved) |sj| {
            const val: ?AnalysisState = if (sj.state) |*sv|
                (if (clone_values) try self.cloneState(sv) else sv.*)
            else
                null;
            self.block_joins.putAssumeCapacity(sj.inst, val);
            try self.block_res_places.put(self.arena, sj.inst, sj.res_places);
            try self.block_res_split_pair.put(self.arena, sj.inst, sj.res_split);
            try self.block_res_nested_split_pairs.put(self.arena, sj.inst, sj.res_nested_split_pairs);
            try self.block_res_threads.put(self.arena, sj.inst, sj.res_threads);
            try self.block_res_thread_conditional.put(self.arena, sj.inst, sj.res_thread_cond);
            try self.block_res_non_send_alloc.put(self.arena, sj.inst, sj.res_ns);
            try self.block_res_agg_elems.put(self.arena, sj.inst, sj.res_agg);
            try self.block_res_borrows.put(self.arena, sj.inst, sj.res_borrows);
        }
    }

    // -----------------------------------------------------------------------
    // Thread Handle Helpers
    // -----------------------------------------------------------------------

    fn getInstThreads(self: *const Checker, ref: Air.Inst.Ref) []const ThreadId {
        const inst = ref.toIndex() orelse return &.{};
        return self.inst_threads.get(inst) orelse &.{};
    }

    fn setInstThreads(self: *Checker, inst: Air.Inst.Index, tids: []const ThreadId) Allocator.Error!void {
        if (tids.len == 0) return;
        try self.inst_threads.put(self.arena, inst, tids);
    }

    fn collectThreadsFromRef(
        self: *const Checker,
        state: *const AnalysisState,
        ref: Air.Inst.Ref,
    ) Allocator.Error![]const ThreadId {
        const direct = self.getInstThreads(ref);
        if (direct.len > 0) return direct;
        var acc: []const ThreadId = &.{};
        for (self.getPlaces(ref)) |p| {
            if (p.root == .local_alloc and p.root.local_alloc < state.slot_threads.len) {
                for (state.slot_threads[p.root.local_alloc]) |sb| {
                    if (p.stepsOverlap(sb.path)) {
                        acc = try self.mergeThreadIdLists(acc, sb.threads);
                    }
                }
            }
        }
        return acc;
    }

    fn isRefThreadsConditional(
        self: *const Checker,
        state: *const AnalysisState,
        ref: Air.Inst.Ref,
    ) bool {
        if (ref.toIndex()) |inst| {
            if (self.inst_thread_conditional.get(inst) orelse false) return true;
        }
        for (self.getPlaces(ref)) |p| {
            if (p.root == .local_alloc and p.root.local_alloc < state.slot_threads.len) {
                for (state.slot_threads[p.root.local_alloc]) |sb| {
                    if (p.stepsOverlap(sb.path) and sb.conditional) return true;
                }
            }
        }
        return false;
    }

    fn storeThreadsToSlot(
        self: *Checker,
        state: *AnalysisState,
        aidx: u32,
        dst_path: Place,
        tids: []const ThreadId,
        is_may_alias: bool,
        is_conditional: bool,
    ) Allocator.Error!void {
        if (aidx >= state.slot_threads.len) return;
        const exact = !is_may_alias and dst_path.isExactPath();
        var next: std.ArrayList(SlotThreadBinding) = .empty;
        var merged_dynamic = tids;
        var merged_cond = is_conditional or (is_may_alias and tids.len > 0);
        for (state.slot_threads[aidx]) |sb| {
            if (exact and dst_path.isPrefixOf(sb.path)) {
                // Overwritten by exact assignment at this path (or whole-variable overwrite)
                continue;
            }
            if (!exact and dst_path.stepsOverlap(sb.path)) {
                merged_dynamic = try self.mergeThreadIdLists(merged_dynamic, sb.threads);
                if (sb.conditional) merged_cond = true;
            }
            try next.append(self.arena, sb);
        }
        if (merged_dynamic.len > 0) {
            try next.append(self.arena, .{
                .path = dst_path,
                .threads = merged_dynamic,
                .conditional = merged_cond,
            });
        }
        state.slot_threads[aidx] = next.items;
    }

    fn deactivateThread(state: *AnalysisState, tid: ThreadId, also_stop_borrowing: bool) void {
        if (tid < state.threads.items.len) {
            state.threads.items[tid].active = false;
            if (also_stop_borrowing) {
                state.threads.items[tid].borrowing = false;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Borrow Collection & Conflict Checks
    // -----------------------------------------------------------------------

    fn collectBorrowsFromIp(
        self: *Checker,
        ip_idx: InternPool.Index,
        ty: Type,
        override_ptr_ty: ?Type,
        out: *std.ArrayList(ThreadBorrow),
        depth: u8,
    ) Allocator.Error!void {
        if (depth >= 8) return;
        const ip = &self.zcu.intern_pool;
        if (ip.isUndef(ip_idx)) return;

        const effective_ty = override_ptr_ty orelse ty;
        if (isTypedPtrOrSlice(effective_ty, self.zcu)) {
            const u = unwrapOptAndErr(effective_ty, self.zcu);
            const child = u.childType(self.zcu);
            const is_intrinsic_sync = isSynchronizedType(child, self.zcu, 0);
            const lgs_info = if (!is_intrinsic_sync and !u.isSlice(self.zcu)) self.verifyLockGuardedStruct(child) else null;
            const is_sync = is_intrinsic_sync or (lgs_info != null);
            const lgs_ip: ?InternPool.Index = if (lgs_info) |info| info.struct_ip else null;
            const ptr_is_mut = isMutablePtrOrSlice(effective_ty, self.zcu);
            const child_has_mut_ptr = !is_sync and typeHasMutablePtr(self.zcu, child, 0);
            if (ipPtrToPlace(self.zcu, ip_idx, 0)) |p| {
                try out.append(self.arena, .{
                    .place = p,
                    .is_mut = ptr_is_mut or child_has_mut_ptr,
                    .is_slice = u.isSlice(self.zcu) or (p.len > 0 and p.steps[p.len - 1] == .range),
                    .is_sync = is_sync,
                    .is_local_stack = false,
                    .local_alloc_idx = null,
                    .borrow_loc = self.diagLoc(),
                    .lock_guarded_struct = lgs_ip,
                });
            }
            if (ip.indexToKey(ip_idx) == .ptr) {
                switch (ip.indexToKey(ip_idx).ptr.base_addr) {
                    .uav => |uav| {
                        try self.collectBorrowsFromIp(uav.val, .fromInterned(ip.typeOf(uav.val)), null, out, depth + 1);
                    },
                    .nav => |nav| {
                        if (ip.getNav(nav).resolved) |r| {
                            if (r.@"const" and r.value != .none and !ip.isUndef(r.value)) {
                                try self.collectBorrowsFromIp(r.value, .fromInterned(r.type), null, out, depth + 1);
                            }
                        }
                    },
                    else => {},
                }
            }
            return;
        }

        switch (ip.indexToKey(ip_idx)) {
            .aggregate => |agg| switch (agg.storage) {
                .elems => |elems| {
                    for (elems) |el| {
                        try self.collectBorrowsFromIp(el, .fromInterned(ip.typeOf(el)), null, out, depth + 1);
                    }
                },
                .repeated_elem => |el| {
                    try self.collectBorrowsFromIp(el, .fromInterned(ip.typeOf(el)), null, out, depth + 1);
                },
                .bytes => {},
            },
            .opt => |opt| if (opt.val != .none) {
                try self.collectBorrowsFromIp(opt.val, .fromInterned(ip.typeOf(opt.val)), null, out, depth + 1);
            },
            .error_union => |eu| switch (eu.val) {
                .payload => |pl| try self.collectBorrowsFromIp(pl, .fromInterned(ip.typeOf(pl)), null, out, depth + 1),
                .err_name => {},
            },
            .un => |un| if (un.tag != .none) {
                try self.collectBorrowsFromIp(un.val, .fromInterned(ip.typeOf(un.val)), null, out, depth + 1);
            },
            else => {},
        }
    }

    fn collectTypePtrBorrows(
        self: *Checker,
        base_place: Place,
        ty: Type,
        out: *std.ArrayList(ThreadBorrow),
        depth: u8,
    ) Allocator.Error!void {
        if (depth >= 8) return;
        const u = unwrapOptAndErr(ty, self.zcu);
        if (isPoisonOrNone(u)) return;
        const ip = &self.zcu.intern_pool;

        if (isTypedPtrOrSlice(u, self.zcu)) {
            const child = u.childType(self.zcu);
            const is_intrinsic_sync = isSynchronizedType(child, self.zcu, 0);
            const is_slice_ty = u.isSlice(self.zcu);
            const lgs_info = if (!is_intrinsic_sync and !is_slice_ty) self.verifyLockGuardedStruct(child) else null;
            const is_sync = is_intrinsic_sync or (lgs_info != null);
            const lgs_ip: ?InternPool.Index = if (lgs_info) |info| info.struct_ip else null;
            const ptr_is_mut = isMutablePtrOrSlice(u, self.zcu);
            const child_has_mut_ptr = !is_sync and typeHasMutablePtr(self.zcu, child, 0);
            try out.append(self.arena, .{
                .place = base_place,
                .is_mut = ptr_is_mut or child_has_mut_ptr,
                .is_slice = is_slice_ty or (base_place.len > 0 and base_place.steps[base_place.len - 1] == .range),
                .is_sync = is_sync,
                .is_local_stack = false,
                .local_alloc_idx = null,
                .borrow_loc = self.diagLoc(),
                .lock_guarded_struct = lgs_ip,
            });
            return;
        }

        switch (u.zigTypeTag(self.zcu)) {
            .@"struct" => {
                if (u.isTuple(self.zcu)) {
                    const tuple = ip.indexToKey(u.toIntern()).tuple_type;
                    for (tuple.types.get(ip), 0..) |fty_ip, fi| {
                        try self.collectTypePtrBorrows(base_place.pushStep(.{ .field = @intCast(fi) }), .fromInterned(fty_ip), out, depth + 1);
                    }
                    return;
                }
                const st = ip.loadStructType(u.toIntern());
                if (st.layout == .@"packed" or !structFieldsAreResolved(st, ip)) return;
                for (st.field_types.get(ip), 0..) |fty_ip, fi| {
                    try self.collectTypePtrBorrows(base_place.pushStep(.{ .field = @intCast(fi) }), .fromInterned(fty_ip), out, depth + 1);
                }
            },
            .@"union" => {
                const un = ip.loadUnionType(u.toIntern());
                if (un.layout == .@"packed" or !unionFieldsAreResolved(un, ip)) return;
                for (un.field_types.get(ip), 0..) |fty_ip, fi| {
                    try self.collectTypePtrBorrows(base_place.pushStep(.{ .union_field = @intCast(fi) }), .fromInterned(fty_ip), out, depth + 1);
                }
            },
            .array => {
                const elem_place = base_place.pushStep(.{ .range = .{ .start = 0, .end = u.arrayLen(self.zcu) } });
                try self.collectTypePtrBorrows(elem_place, u.childType(self.zcu), out, depth + 1);
            },
            else => {},
        }
    }

    fn collectBorrowsFromRef(
        self: *Checker,
        state: *const AnalysisState,
        ref: Air.Inst.Ref,
        ty: Type,
        override_ptr_ty: ?Type,
        out: *std.ArrayList(ThreadBorrow),
        depth: u8,
    ) Allocator.Error!void {
        if (depth >= 8) return;
        const ip = &self.zcu.intern_pool;
        if (ref.toInterned()) |ip_idx| {
            return self.collectBorrowsFromIp(ip_idx, ty, override_ptr_ty, out, depth);
        }

        const effective_ty = override_ptr_ty orelse ty;
        if (isTypedPtrOrSlice(effective_ty, self.zcu)) {
            const u = unwrapOptAndErr(effective_ty, self.zcu);
            const child = u.childType(self.zcu);
            const is_intrinsic_sync = isSynchronizedType(child, self.zcu, 0);
            const is_slice_ty = u.isSlice(self.zcu);
            const lgs_info = if (!is_intrinsic_sync and !is_slice_ty) self.verifyLockGuardedStruct(child) else null;
            const is_sync = is_intrinsic_sync or (lgs_info != null);
            const lgs_ip: ?InternPool.Index = if (lgs_info) |info| info.struct_ip else null;
            const ptr_is_mut = isMutablePtrOrSlice(effective_ty, self.zcu);
            const child_has_mut_ptr = !is_sync and typeHasMutablePtr(self.zcu, child, 0);

            for (self.getPlaces(ref)) |p| {
                const is_local = p.root == .local_alloc and
                    p.root.local_alloc < self.allocs.items.len and
                    !self.allocs.items[p.root.local_alloc].is_ret_ptr;
                var has_local_slot_borrows = false;
                if (p.root == .local_alloc and p.root.local_alloc < state.slot_borrows.len) {
                    for (state.slot_borrows[p.root.local_alloc]) |sb| {
                        if (p.stepsOverlap(sb.path)) {
                            has_local_slot_borrows = true;
                            var inner = sb.borrow;
                            inner.borrow_loc = self.diagLoc();
                            try out.append(self.arena, inner);
                        }
                    }
                }
                const effective_mut = ptr_is_mut or (child_has_mut_ptr and !has_local_slot_borrows);
                try out.append(self.arena, .{
                    .place = p,
                    .is_mut = effective_mut,
                    .is_slice = is_slice_ty or (p.len > 0 and p.steps[p.len - 1] == .range),
                    .is_sync = is_sync,
                    .is_local_stack = is_local,
                    .local_alloc_idx = if (is_local) p.root.local_alloc else null,
                    .borrow_loc = self.diagLoc(),
                    .lock_guarded_struct = lgs_ip,
                });
            }
            return;
        }

        const inst = ref.toIndex() orelse return;
        var had_inst_borrows = false;
        if (self.inst_borrows.get(inst)) |ibs| {
            had_inst_borrows = true;
            for (ibs) |ib| {
                var copy = ib;
                copy.borrow_loc = self.diagLoc();
                try out.append(self.arena, copy);
            }
        }
        if (!had_inst_borrows) {
            if (self.inst_split_pair.get(inst)) |sp| {
                try self.appendSplitPairBorrows(sp, out);
            }
            if (self.inst_nested_split_pairs.get(inst)) |nsps| {
                for (nsps) |nssp| {
                    try self.appendSplitPairBorrows(nssp.pair, out);
                }
            }
        }
        if (self.inst_agg_elems.get(inst)) |elems| {
            const raw_arity = self.aggTypeArity(ty, elems.len);
            const u_agg = unwrapOptAndErr(ty, self.zcu);
            const agg_tag = if (!isPoisonOrNone(u_agg)) u_agg.zigTypeTag(self.zcu) else .@"struct";
            const is_arr_or_vec = agg_tag == .array or agg_tag == .vector;
            const is_unaligned_arr = is_arr_or_vec and raw_arity > 0 and elems.len > 0 and elems.len % raw_arity != 0;
            const arity: usize = if (raw_arity > 0 and elems.len % raw_arity == 0) raw_arity else elems.len;
            for (elems, 0..) |elem, ei| {
                const elem_idx: u32 = @intCast(if (arity > 0) ei % arity else ei);
                const step: PlaceStep = switch (agg_tag) {
                    .array, .vector => if (is_unaligned_arr)
                        .{ .range = .{ .start = 0, .end = @intCast(raw_arity) } }
                    else
                        .{ .range = .{ .start = elem_idx, .end = elem_idx + 1 } },
                    .@"union" => .{ .union_field = elem_idx },
                    else => .{ .field = elem_idx },
                };
                var elem_borrows: std.ArrayList(ThreadBorrow) = .empty;
                try self.collectBorrowsFromRef(state, elem, self.air.typeOf(elem, ip), null, &elem_borrows, depth + 1);
                for (elem_borrows.items) |eb| {
                    var copy = eb;
                    if (copy.sub_len < copy.sub_steps.len) {
                        var k: usize = copy.sub_len;
                        while (k > 0) : (k -= 1) {
                            copy.sub_steps[k] = copy.sub_steps[k - 1];
                        }
                        copy.sub_steps[0] = step;
                        copy.sub_len += 1;
                    } else {
                        copy.sub_len = 0;
                    }
                    try out.append(self.arena, copy);
                }
            }
            return;
        }
        for (self.getPlaces(ref)) |p| {
            if (p.root == .local_alloc and p.root.local_alloc < state.slot_borrows.len) {
                var had_slot_borrow = false;
                for (state.slot_borrows[p.root.local_alloc]) |sb| {
                    if (p.stepsOverlap(sb.path)) {
                        had_slot_borrow = true;
                        var copy = sb.borrow;
                        copy.borrow_loc = self.diagLoc();
                        try out.append(self.arena, copy);
                    }
                }
                if (!had_slot_borrow) {
                    for (state.slot_split_pairs[p.root.local_alloc]) |ssp| {
                        if (p.stepsOverlap(ssp.path)) {
                            try self.appendSplitPairBorrows(ssp.pair, out);
                        }
                    }
                }
            } else if (!had_inst_borrows and p.root != .local_alloc) {
                try self.collectTypePtrBorrows(p, effective_ty, out, depth);
            }
        }
    }

    fn appendSplitPairBorrows(
        self: *const Checker,
        sp: SplitPair,
        out: *std.ArrayList(ThreadBorrow),
    ) Allocator.Error!void {
        for (sp.left) |lp| {
            const is_local = lp.root == .local_alloc and
                lp.root.local_alloc < self.allocs.items.len and
                !self.allocs.items[lp.root.local_alloc].is_ret_ptr;
            var tb: ThreadBorrow = .{
                .place = lp,
                .is_mut = sp.is_mut,
                .is_slice = true,
                .is_sync = sp.is_sync,
                .is_local_stack = is_local,
                .local_alloc_idx = if (is_local) lp.root.local_alloc else null,
                .borrow_loc = self.diagLoc(),
                .sub_len = 1,
            };
            tb.sub_steps[0] = .{ .field = 0 };
            try out.append(self.arena, tb);
        }
        for (sp.right) |rp| {
            const is_local = rp.root == .local_alloc and
                rp.root.local_alloc < self.allocs.items.len and
                !self.allocs.items[rp.root.local_alloc].is_ret_ptr;
            var tb: ThreadBorrow = .{
                .place = rp,
                .is_mut = sp.is_mut,
                .is_slice = true,
                .is_sync = sp.is_sync,
                .is_local_stack = is_local,
                .local_alloc_idx = if (is_local) rp.root.local_alloc else null,
                .borrow_loc = self.diagLoc(),
                .sub_len = 1,
            };
            tb.sub_steps[0] = .{ .field = 1 };
            try out.append(self.arena, tb);
        }
    }

    fn collectSpawnBorrows(
        self: *Checker,
        state: *const AnalysisState,
        args_ref: Air.Inst.Ref,
        args_ty: Type,
        worker_ip: ?InternPool.Index,
        out: *std.ArrayList(ThreadBorrow),
    ) Allocator.Error!void {
        const ip = &self.zcu.intern_pool;
        var param_types: []const InternPool.Index = &.{};
        var ft_comptime_bits: u32 = 0;
        var have_fn_ty = false;
        if (worker_ip) |wip| {
            const wfn_ty = ip.typeOf(wip);
            if (ip.indexToKey(wfn_ty) == .func_type) {
                const ft = ip.indexToKey(wfn_ty).func_type;
                param_types = ft.param_types.get(ip);
                ft_comptime_bits = ft.comptime_bits;
                have_fn_ty = true;
            }
        }

        const paramTyForIdx = struct {
            fn get(ptypes: []const InternPool.Index, cbits: u32, has_ft: bool, idx: usize) ?Type {
                if (!has_ft or idx >= ptypes.len) return null;
                if (idx < 32 and ((cbits >> @as(u5, @intCast(idx))) & 1) != 0) return null;
                const pty: Type = .fromInterned(ptypes[idx]);
                if (isPoisonOrNone(pty)) return null;
                return pty;
            }
        }.get;

        if (args_ref.toInterned()) |ip_idx| {
            if (ip.indexToKey(ip_idx) == .aggregate) {
                const agg = ip.indexToKey(ip_idx).aggregate;
                if (agg.storage == .elems) {
                    for (agg.storage.elems, 0..) |el, i| {
                        const pty = paramTyForIdx(param_types, ft_comptime_bits, have_fn_ty, i);
                        try self.collectBorrowsFromIp(el, .fromInterned(ip.typeOf(el)), pty, out, 0);
                    }
                    return;
                }
            }
            return self.collectBorrowsFromIp(ip_idx, args_ty, null, out, 0);
        }

        if (args_ref.toIndex()) |inst| {
            if (self.inst_agg_elems.get(inst)) |elems| {
                const tuple_arity: usize = if (!isPoisonOrNone(args_ty) and args_ty.zigTypeTag(self.zcu) == .@"struct" and args_ty.isTuple(self.zcu))
                    args_ty.structFieldCount(self.zcu)
                else
                    0;
                for (elems, 0..) |el, i| {
                    const param_i = if (tuple_arity > 0) i % tuple_arity else i;
                    const pty = paramTyForIdx(param_types, ft_comptime_bits, have_fn_ty, param_i);
                    try self.collectBorrowsFromRef(state, el, self.air.typeOf(el, ip), pty, out, 0);
                }
                if (self.inst_borrows.get(inst)) |ibs| {
                    for (ibs) |ib| {
                        var copy = ib;
                        copy.borrow_loc = self.diagLoc();
                        try out.append(self.arena, copy);
                    }
                }
                return;
            }
        }

        return self.collectBorrowsFromRef(state, args_ref, args_ty, null, out, 0);
    }

    fn checkSpawnBorrowsAgainstActive(
        self: *const Checker,
        state: *const AnalysisState,
        new_borrows: []const ThreadBorrow,
        report_errors: bool,
    ) Zcu.SemaError!void {
        if (!report_errors or !self.inZestContext()) return;
        for (state.threads.items, 0..) |ts, raw_tid| {
            if (!ts.borrowing) continue;
            const meta = self.thread_metas.items[raw_tid];
            for (new_borrows) |nb| {
                for (meta.borrows) |ab| {
                    if (nb.is_sync and ab.is_sync) continue;
                    if (!nb.is_mut and !ab.is_mut) continue;
                    if (!placesOverlap(nb.place, ab.place)) continue;

                    const note: ?Note = .{
                        .src_loc = ZestCommon.resolveLoc(self.zcu, ab.borrow_loc),
                        .msg = "previously borrowed by active spawned thread here",
                    };
                    if (nb.is_slice and ab.is_slice) {
                        return ZestCommon.reportError(
                            self.zcu,
                            self.anal_unit,
                            ZestCommon.resolveLoc(self.zcu, self.diagLoc()),
                            note,
                            "zest.race.shared_mut: cannot pass overlapping mutable slices to concurrent spawned threads",
                            .{},
                        );
                    }
                    return ZestCommon.reportError(
                        self.zcu,
                        self.anal_unit,
                        ZestCommon.resolveLoc(self.zcu, self.diagLoc()),
                        note,
                        "zest.race.shared_mut: cannot share mutable reference across concurrent spawned threads",
                        .{},
                    );
                }
            }
        }
    }

    fn checkParentAccessAgainstActive(
        self: *const Checker,
        state: *const AnalysisState,
        place: Place,
        target_ty: Type,
        is_write: bool,
        is_atomic_op: bool,
        report_errors: bool,
    ) Zcu.SemaError!void {
        return self.checkParentAccessWithSync(
            state,
            place,
            isSynchronizedType(target_ty, self.zcu, 0),
            is_write,
            is_atomic_op,
            report_errors,
        );
    }

    const SyncAccessKind = enum {
        none,
        sync_type,
        verified_lgs_method,
    };

    fn checkParentAccessWithSync(
        self: *const Checker,
        state: *const AnalysisState,
        place: Place,
        target_sync: bool,
        is_write: bool,
        is_atomic_op: bool,
        report_errors: bool,
    ) Zcu.SemaError!void {
        return self.checkParentAccessWithSyncKind(
            state,
            place,
            if (target_sync) .sync_type else .none,
            is_write,
            is_atomic_op,
            report_errors,
        );
    }

    fn checkParentAccessWithSyncKind(
        self: *const Checker,
        state: *const AnalysisState,
        place: Place,
        sync_kind: SyncAccessKind,
        is_write: bool,
        is_atomic_op: bool,
        report_errors: bool,
    ) Zcu.SemaError!void {
        if (!report_errors or !self.inZestContext()) return;

        for (state.threads.items, 0..) |ts, raw_tid| {
            if (!ts.borrowing) continue;
            const meta = self.thread_metas.items[raw_tid];
            for (meta.borrows) |ab| {
                if (!is_write and !ab.is_mut) continue;
                if (!placesOverlap(place, ab.place)) continue;
                if (ab.lock_guarded_struct) |lgs_ip| {
                    const info_opt = self.lock_guarded_cache.get(lgs_ip) orelse null;
                    if (info_opt) |info| {
                        if (self.cur_lgs_inline_ns != null and self.cur_lgs_inline_ns.? == info.namespace) {
                            continue;
                        }
                        if (sync_kind == .verified_lgs_method) {
                            continue;
                        }
                        if (!placeTouchesLockField(info, place, ab.place) and
                            (sync_kind == .sync_type or ((is_atomic_op or !self.cur_is_zest) and placeTargetsNonLockSyncField(info, self.zcu, place, ab.place))))
                        {
                            continue;
                        }
                    }
                } else if (ab.is_sync and (sync_kind != .none or is_atomic_op or !self.cur_is_zest)) {
                    continue;
                }

                const note: ?Note = .{
                    .src_loc = ZestCommon.resolveLoc(self.zcu, ab.borrow_loc),
                    .msg = "borrowed by active spawned thread here",
                };
                if (is_write) {
                    return ZestCommon.reportError(
                        self.zcu,
                        self.anal_unit,
                        ZestCommon.resolveLoc(self.zcu, self.diagLoc()),
                        note,
                        "zest.race.shared_mut: parent thread cannot mutate value while borrowed by an active spawned thread",
                        .{},
                    );
                }
                return ZestCommon.reportError(
                    self.zcu,
                    self.anal_unit,
                    ZestCommon.resolveLoc(self.zcu, self.diagLoc()),
                    note,
                    "zest.race.shared_mut: parent thread cannot read value while mutably borrowed by an active spawned thread",
                    .{},
                );
            }
        }
    }

    fn checkExitStackEscapes(
        self: *const Checker,
        state: *const AnalysisState,
        report_errors: bool,
    ) Zcu.SemaError!void {
        if (!report_errors or !self.cur_is_zest) return;
        for (state.threads.items, 0..) |ts, raw_tid| {
            if (!ts.active) continue;
            const meta = self.thread_metas.items[raw_tid];
            if (!meta.has_local_stack_borrow) continue;

            const note: ?Note = .{
                .src_loc = ZestCommon.resolveLoc(self.zcu, meta.spawn_loc),
                .msg = "thread spawned with reference to local stack variable here without being joined",
            };
            return ZestCommon.reportError(
                self.zcu,
                self.anal_unit,
                ZestCommon.resolveLoc(self.zcu, self.diagLoc()),
                note,
                "zest.race.stack_escape: spawned thread referencing local stack variable may outlive stack frame",
                .{},
            );
        }
    }

    // -----------------------------------------------------------------------
    // Worker Global Mutation & Read Check (ZIR / InternPool, order-independent)
    // -----------------------------------------------------------------------


    fn extractSpawnWorkerFunc(zcu: *const Zcu, callee: Air.Inst.Ref) ?InternPool.Index {
        const ip = &zcu.intern_pool;
        const callee_ip = callee.toInterned() orelse return null;
        const spawn_func_ip = resolveFuncIp(zcu, callee_ip) orelse return null;
        const spawn_func = ip.indexToKey(spawn_func_ip).func;
        const cargs = spawn_func.comptime_args.get(ip);
        if (cargs.len < 2) return null;
        return resolveFuncIp(zcu, cargs[1]);
    }


    // -----------------------------------------------------------------------
    // Pure-Zig Lock-Guarded Struct Verification (zest-168)
    // -----------------------------------------------------------------------

    fn calleeNamespace(zcu: *Zcu, callee: Air.Inst.Ref) ?Zcu.Namespace.Index {
        const ip = &zcu.intern_pool;
        const nav = resolveCalleeNav(zcu, callee) orelse return null;
        const nav_obj = ip.getNav(nav);
        if (nav_obj.analysis) |a| return a.namespace;
        if (nav_obj.resolved) |r| {
            if (resolveFuncIp(zcu, r.value)) |fip| {
                return funcNamespace(zcu, fip);
            }
        }
        return null;
    }

    fn calleeMethodName(zcu: *const Zcu, callee: Air.Inst.Ref) ?[]const u8 {
        const ip = &zcu.intern_pool;
        const nav = resolveCalleeNav(zcu, callee) orelse return null;
        return ip.getNav(nav).name.toSlice(ip);
    }


    fn verifyLockGuardedStruct(self: *Checker, ty: Type) ?LockGuardedInfo {
        return ZestLockGuard.verifyLockGuardedStruct(self.arena, self.zcu, self.cur_nav, &self.lock_guarded_cache, ty);
    }


    const ZirLgsVal = struct {
        info: LockGuardedInfo,
        is_alloc_slot: bool = false,
        is_sync_field: bool = false,
        wrapped_field: ?[]const u8 = null,
        wrapped_any_field: bool = false,

        fn eql(a: ZirLgsVal, b: ZirLgsVal) bool {
            if (a.info.struct_ip != b.info.struct_ip or
                a.is_alloc_slot != b.is_alloc_slot or
                a.is_sync_field != b.is_sync_field or
                a.wrapped_any_field != b.wrapped_any_field)
            {
                return false;
            }
            if (a.wrapped_field == null and b.wrapped_field == null) return true;
            if (a.wrapped_field == null or b.wrapped_field == null) return false;
            return std.mem.eql(u8, a.wrapped_field.?, b.wrapped_field.?);
        }

        fn isWrapper(self: ZirLgsVal) bool {
            return self.wrapped_any_field or self.wrapped_field != null;
        }
    };

    const ZirFuncKey = struct {
        file: Zcu.File.Index,
        inst: Zir.Inst.Index,
        param_lgs: []const ?ZirLgsVal = &.{},
        param_tys: []const InternPool.Index = &.{},

        const Context = struct {
            pub fn hash(_: Context, k: ZirFuncKey) u64 {
                var h = std.hash.Wyhash.init(0);
                const f_int = @intFromEnum(k.file);
                const i_int = @intFromEnum(k.inst);
                h.update(std.mem.asBytes(&f_int));
                h.update(std.mem.asBytes(&i_int));
                h.update(std.mem.asBytes(&k.param_lgs.len));
                for (k.param_lgs) |pl_opt| {
                    if (pl_opt) |pl| {
                        const sip = @intFromEnum(pl.info.struct_ip);
                        h.update(&.{1});
                        h.update(std.mem.asBytes(&sip));
                        const flags: u8 = (@as(u8, @intFromBool(pl.is_alloc_slot)) << 2) |
                            (@as(u8, @intFromBool(pl.is_sync_field)) << 1) |
                            @intFromBool(pl.wrapped_any_field);
                        h.update(&.{flags});
                        if (pl.wrapped_field) |wf| {
                            h.update(wf);
                        }
                    } else {
                        h.update(&.{0});
                    }
                }
                h.update(std.mem.asBytes(&k.param_tys.len));
                for (k.param_tys) |ty_ip| {
                    const tip = @intFromEnum(ty_ip);
                    h.update(std.mem.asBytes(&tip));
                }
                return h.final();
            }

            pub fn eql(_: Context, a: ZirFuncKey, b: ZirFuncKey) bool {
                if (a.file != b.file or a.inst != b.inst) return false;
                if (a.param_lgs.len != b.param_lgs.len) return false;
                if (a.param_tys.len != b.param_tys.len) return false;
                for (a.param_lgs, b.param_lgs) |al, bl| {
                    if (al == null and bl == null) continue;
                    if (al == null or bl == null) return false;
                    if (!al.?.eql(bl.?)) return false;
                }
                for (a.param_tys, b.param_tys) |at, bt| {
                    if (at != bt) return false;
                }
                return true;
            }
        };
    };

    const ZirGlobalChecker = struct {
        checker: *Checker,
        spawn_loc: DbgLoc,
        report_errors: bool = true,
        visited_funcs: std.HashMapUnmanaged(ZirFuncKey, void, ZirFuncKey.Context, 80) = .empty,
        read_globals: std.ArrayList(InternPool.Nav.Index) = .empty,
        lock_guarded_structs: std.AutoHashMapUnmanaged(InternPool.Index, LockGuardedInfo) = .empty,

        const BlockVal = struct {
            set: bool = false,
            lgs: ?ZirLgsVal = null,
            ty: ?Type = null,
            global: ?DeclTarget = null,
            scope: ?*const ScopeRef = null,
            isc: ?*const ScopeRef = null,
            decl: ?DeclTarget = null,
        };

        const ScanCtx = struct {
            inst_global: std.AutoHashMapUnmanaged(Zir.Inst.Index, DeclTarget) = .empty,
            inst_scope: std.AutoHashMapUnmanaged(Zir.Inst.Index, *const ScopeRef) = .empty,
            inst_instance_scope: std.AutoHashMapUnmanaged(Zir.Inst.Index, *const ScopeRef) = .empty,
            inst_decl: std.AutoHashMapUnmanaged(Zir.Inst.Index, DeclTarget) = .empty,
            inst_lgs: std.AutoHashMapUnmanaged(Zir.Inst.Index, ZirLgsVal) = .empty,
            inst_resolved_ty: std.AutoHashMapUnmanaged(Zir.Inst.Index, Type) = .empty,
            inst_local_init_target: std.AutoHashMapUnmanaged(Zir.Inst.Index, Zir.Inst.Index) = .empty,
            block_exits: std.AutoHashMapUnmanaged(Zir.Inst.Index, BlockVal) = .empty,
            defers: std.AutoHashMapUnmanaged(u32, void) = .empty,
            cur_dbg: ?DbgPos = null,
        };

        fn checkWorker(self: *ZirGlobalChecker, worker_func_ip: InternPool.Index) Zcu.SemaError!void {
            const ip = &self.checker.zcu.intern_pool;
            const fi = self.checker.zcu.funcInfo(worker_func_ip);
            const tracked = fi.zirBodyInstUnordered(ip);
            const res = tracked.resolveFull(ip) orelse return;
            const ns = funcNamespace(self.checker.zcu, worker_func_ip) orelse return;
            const s = try self.checker.arena.create(ScopeRef);
            s.* = .{ .zcu_ns = ns };
            try self.visitFunc(.{
                .key_file = res.file,
                .key_inst = res.inst,
                .owner_nav = fi.owner_nav,
                .func_ip = worker_func_ip,
                .zir_file = res.file,
                .zir_fn_inst = res.inst,
                .scope = s,
            }, &.{}, &.{}, 0);
        }

        fn lgsFromType(
            ty: Type,
            zcu: *const Zcu,
            map: *const std.AutoHashMapUnmanaged(InternPool.Index, LockGuardedInfo),
        ) ?LockGuardedInfo {
            if (map.count() == 0 or isPoisonOrNone(ty)) return null;
            const u = unwrapOptAndErr(ty, zcu);
            if (isPoisonOrNone(u)) return null;
            if (u.zigTypeTag(zcu) == .pointer) {
                const child = unwrapOptAndErr(u.childType(zcu), zcu);
                if (isPoisonOrNone(child)) return null;
                return map.get(child.toIntern());
            }
            return map.get(u.toIntern());
        }

        fn typeContainsLgs(
            ty: Type,
            zcu: *const Zcu,
            map: *const std.AutoHashMapUnmanaged(InternPool.Index, LockGuardedInfo),
            depth: u8,
        ) ?LockGuardedInfo {
            if (map.count() == 0 or depth >= 8 or isPoisonOrNone(ty)) return null;
            const u = unwrapOptAndErr(ty, zcu);
            if (isPoisonOrNone(u)) return null;
            if (map.get(u.toIntern())) |info| return info;
            const ip = &zcu.intern_pool;
            switch (u.zigTypeTag(zcu)) {
                .pointer => {
                    const child = unwrapOptAndErr(u.childType(zcu), zcu);
                    if (isPoisonOrNone(child)) return null;
                    return typeContainsLgs(child, zcu, map, depth + 1);
                },
                .array, .vector => return typeContainsLgs(u.childType(zcu), zcu, map, depth + 1),
                .@"struct" => {
                    if (u.isTuple(zcu)) {
                        const tuple = ip.indexToKey(u.toIntern()).tuple_type;
                        for (tuple.types.get(ip)) |fty| {
                            if (typeContainsLgs(.fromInterned(fty), zcu, map, depth + 1)) |info| return info;
                        }
                        return null;
                    }
                    const st = ip.loadStructType(u.toIntern());
                    if (!structFieldsAreResolved(st, ip)) return null;
                    for (st.field_types.get(ip)) |fty| {
                        if (typeContainsLgs(.fromInterned(fty), zcu, map, depth + 1)) |info| return info;
                    }
                    return null;
                },
                .@"union" => {
                    const un = ip.loadUnionType(u.toIntern());
                    if (!unionFieldsAreResolved(un, ip)) return null;
                    for (un.field_types.get(ip)) |fty| {
                        if (typeContainsLgs(.fromInterned(fty), zcu, map, depth + 1)) |info| return info;
                    }
                    return null;
                },
                else => return null,
            }
        }

        fn resolveFieldTypeOnType(ty: Type, fname: []const u8, zcu: *const Zcu) ?Type {
            if (isPoisonOrNone(ty)) return null;
            var u = unwrapOptAndErr(ty, zcu);
            if (isPoisonOrNone(u)) return null;
            if (u.zigTypeTag(zcu) == .pointer) {
                u = unwrapOptAndErr(u.childType(zcu), zcu);
                if (isPoisonOrNone(u)) return null;
            }
            const ip = &zcu.intern_pool;
            switch (u.zigTypeTag(zcu)) {
                .@"struct" => {
                    if (u.isTuple(zcu)) {
                        const idx = std.fmt.parseInt(usize, fname, 10) catch return null;
                        const tuple = ip.indexToKey(u.toIntern()).tuple_type;
                        const types = tuple.types.get(ip);
                        if (idx >= types.len) return null;
                        return .fromInterned(types[idx]);
                    }
                    const st = ip.loadStructType(u.toIntern());
                    if (!structFieldsAreResolved(st, ip)) return null;
                    const fnames = st.field_names.get(ip);
                    const ftypes = st.field_types.get(ip);
                    for (fnames, ftypes) |fn_nts, fty_ip| {
                        if (std.mem.eql(u8, fn_nts.toSlice(ip), fname)) {
                            return .fromInterned(fty_ip);
                        }
                    }
                    return null;
                },
                .@"union" => {
                    const un = ip.loadUnionType(u.toIntern());
                    if (!unionFieldsAreResolved(un, ip)) return null;
                    const ftypes = un.field_types.get(ip);
                    const fnames = if (un.is_reified)
                        un.reified_field_names.get(ip)
                    else if (un.enum_tag_type != .none and ip.indexToKey(un.enum_tag_type) == .enum_type)
                        ip.loadEnumType(un.enum_tag_type).field_names.get(ip)
                    else
                        return null;
                    if (fnames.len != ftypes.len) return null;
                    for (fnames, ftypes) |fn_nts, fty_ip| {
                        if (std.mem.eql(u8, fn_nts.toSlice(ip), fname)) {
                            return .fromInterned(fty_ip);
                        }
                    }
                    return null;
                },
                else => return null,
            }
        }

        fn unwrapPtrAndOptType(ty: Type, zcu: *const Zcu) ?Type {
            if (isPoisonOrNone(ty)) return null;
            const u = unwrapOptAndErr(ty, zcu);
            if (isPoisonOrNone(u)) return null;
            if (u.zigTypeTag(zcu) == .pointer) return u.childType(zcu);
            return u;
        }

        fn isInsideLgsNamespace(scope: *const ScopeRef, info: LockGuardedInfo) bool {
            return scope.* == .zcu_ns and scope.zcu_ns == info.namespace;
        }

        fn isZirLocalAlloc(zir: *const Zir, inst: Zir.Inst.Index) bool {
            const tags = zir.instructions.items(.tag);
            const datas = zir.instructions.items(.data);
            return switch (tags[@backingInt(inst)]) {
                .alloc, .alloc_mut, .alloc_inferred, .alloc_inferred_mut, .resolve_inferred_alloc, .make_ptr_const => true,
                .extended => datas[@backingInt(inst)].extended.opcode == .alloc,
                else => false,
            };
        }

        fn joinLgsVals(a_opt: ?ZirLgsVal, b_opt: ?ZirLgsVal) ?ZirLgsVal {
            if (a_opt == null) return b_opt;
            if (b_opt == null) return a_opt;
            const a = a_opt.?;
            const b = b_opt.?;
            if (a.info.struct_ip != b.info.struct_ip) return a;
            const same_wf = if (a.wrapped_field != null and b.wrapped_field != null)
                std.mem.eql(u8, a.wrapped_field.?, b.wrapped_field.?)
            else
                a.wrapped_field == null and b.wrapped_field == null;
            const any_wrap = a.wrapped_any_field or b.wrapped_any_field or
                ((a.isWrapper() or b.isWrapper()) and !same_wf);
            return .{
                .info = a.info,
                .is_alloc_slot = a.is_alloc_slot or b.is_alloc_slot,
                .is_sync_field = a.is_sync_field and b.is_sync_field,
                .wrapped_field = if (!any_wrap and same_wf) a.wrapped_field else null,
                .wrapped_any_field = any_wrap,
            };
        }

        fn recordBlockExit(
            self: *const ZirGlobalChecker,
            sctx: *ScanCtx,
            target_block: Zir.Inst.Index,
            operand: Zir.Inst.Ref,
        ) void {
            const exit = sctx.block_exits.getPtr(target_block) orelse return;
            const op_i = operand.toIndexAllowNone() orelse {
                exit.set = true;
                return;
            };
            const op_lgs = sctx.inst_lgs.get(op_i);
            const op_ty = sctx.inst_resolved_ty.get(op_i);
            const op_global = sctx.inst_global.get(op_i);
            const op_scope = sctx.inst_scope.get(op_i);
            const op_isc = sctx.inst_instance_scope.get(op_i);
            const op_decl = sctx.inst_decl.get(op_i);

            if (!exit.set) {
                exit.* = .{
                    .set = true,
                    .lgs = op_lgs,
                    .ty = op_ty,
                    .global = op_global,
                    .scope = op_scope,
                    .isc = op_isc,
                    .decl = op_decl,
                };
                return;
            }
            exit.lgs = joinLgsVals(exit.lgs, op_lgs);
            if (exit.ty == null) {
                exit.ty = op_ty;
            } else if (op_ty) |ot| {
                const zcu = self.checker.zcu;
                if (typeContainsLgs(exit.ty.?, zcu, &self.lock_guarded_structs, 0) == null and
                    typeContainsLgs(ot, zcu, &self.lock_guarded_structs, 0) != null)
                {
                    exit.ty = ot;
                }
            }
            if (exit.global == null) exit.global = op_global;
            if (exit.scope == null) exit.scope = op_scope;
            if (exit.isc == null) exit.isc = op_isc;
            if (exit.decl == null) exit.decl = op_decl;
        }

        fn applyBlockExitToInst(
            self: *const ZirGlobalChecker,
            sctx: *ScanCtx,
            block_inst: Zir.Inst.Index,
        ) Allocator.Error!void {
            const arena = self.checker.arena;
            const kv = sctx.block_exits.fetchRemove(block_inst) orelse return;
            const exit = kv.value;
            if (!exit.set) return;
            if (exit.lgs) |lgs| try sctx.inst_lgs.put(arena, block_inst, lgs);
            if (exit.ty) |ty| try sctx.inst_resolved_ty.put(arena, block_inst, ty);
            if (exit.global) |g| try sctx.inst_global.put(arena, block_inst, g);
            if (exit.scope) |sc| try sctx.inst_scope.put(arena, block_inst, sc);
            if (exit.isc) |isc| try sctx.inst_instance_scope.put(arena, block_inst, isc);
            if (exit.decl) |dt| try sctx.inst_decl.put(arena, block_inst, dt);
        }

        fn reportLgsBypass(
            self: *const ZirGlobalChecker,
            msg: []const u8,
            worker_nav: InternPool.Nav.Index,
            cur_dbg: ?DbgPos,
        ) Zcu.SemaError!void {
            if (!self.report_errors) return;
            const zcu = self.checker.zcu;
            const access_loc: DbgLoc = ZestCommon.makeDbgLoc(worker_nav, cur_dbg);
            const note: ?Note = .{
                .src_loc = ZestCommon.resolveLoc(zcu, access_loc),
                .msg = "unsynchronized access to lock-guarded struct occurs here",
            };
            return ZestCommon.reportError(
                zcu,
                self.checker.anal_unit,
                ZestCommon.resolveLoc(zcu, self.spawn_loc),
                note,
                "zest.race.shared_mut: {s}",
                .{msg},
            );
        }

        fn hasTrackedLgsArgs(
            self: *const ZirGlobalChecker,
            scope: *const ScopeRef,
            param_lgs: []const ?ZirLgsVal,
            param_tys: []const InternPool.Index,
        ) bool {
            for (param_lgs) |pl_opt| {
                if (pl_opt) |pl| {
                    if (!pl.is_sync_field and !isInsideLgsNamespace(scope, pl.info)) return true;
                }
            }
            for (param_tys) |tip| {
                const ty: Type = .fromInterned(tip);
                if (typeContainsLgs(ty, self.checker.zcu, &self.lock_guarded_structs, 0)) |info| {
                    if (!isInsideLgsNamespace(scope, info)) return true;
                }
            }
            return false;
        }

        fn visitFunc(
            self: *ZirGlobalChecker,
            target: ZirCalleeTarget,
            param_lgs: []const ?ZirLgsVal,
            param_tys: []const InternPool.Index,
            depth: u8,
        ) Zcu.SemaError!void {
            const zcu = self.checker.zcu;
            const ip = &zcu.intern_pool;
            const file = zcu.fileByIndex(target.zir_file);
            if (depth >= 16) {
                if (self.hasTrackedLgsArgs(target.scope, param_lgs, param_tys)) {
                    try self.reportLgsBypass("cannot pass lock-guarded struct across call depth limit", target.owner_nav, null);
                }
                return;
            }
            if (!file.isZest() and file.mod != self.checker.main_mod) {
                if (self.hasTrackedLgsArgs(target.scope, param_lgs, param_tys)) {
                    try self.reportLgsBypass("cannot pass lock-guarded struct to external unverified module", target.owner_nav, null);
                }
                return;
            }
            const fk: ZirFuncKey = .{
                .file = target.key_file,
                .inst = target.key_inst,
                .param_lgs = param_lgs,
                .param_tys = param_tys,
            };
            if (self.visited_funcs.contains(fk)) return;
            try self.visited_funcs.put(self.checker.arena, fk, {});

            const zir = if (file.zir) |*z| z else return;
            const tags = zir.instructions.items(.tag);
            const fn_tag = tags[@backingInt(target.zir_fn_inst)];
            if (fn_tag != .func and fn_tag != .func_inferred and fn_tag != .func_fancy) return;
            const fn_info = zir.getFnInfo(target.zir_fn_inst);

            var sctx: ScanCtx = .{};

            if (self.lock_guarded_structs.count() > 0) {
                var fn_type_params: ?[]const InternPool.Index = null;
                var fn_comptime_bits: u32 = 0;
                if (target.func_ip) |fip| {
                    const fty_ip = ip.typeOf(fip);
                    if (ip.indexToKey(fty_ip) == .func_type) {
                        const ft = ip.indexToKey(fty_ip).func_type;
                        fn_type_params = ft.param_types.get(ip);
                        fn_comptime_bits = ft.comptime_bits;
                    }
                }
                var p_idx: usize = 0;
                for (fn_info.param_body) |pi| {
                    const pt = tags[@backingInt(pi)];
                    if (pt != .param and pt != .param_comptime and pt != .param_anytype and pt != .param_anytype_comptime) continue;
                    defer p_idx += 1;
                    var pty_opt: ?Type = if (p_idx < param_tys.len and param_tys[p_idx] != .none) .fromInterned(param_tys[p_idx]) else null;
                    if (fn_type_params) |ptypes| {
                        if (p_idx < ptypes.len and !(p_idx < 32 and ((fn_comptime_bits >> @as(u5, @intCast(p_idx))) & 1) != 0)) {
                            const pty: Type = .fromInterned(ptypes[p_idx]);
                            if (!isPoisonOrNone(pty)) pty_opt = pty;
                        }
                    }
                    if (pty_opt) |pty| {
                        try sctx.inst_resolved_ty.put(self.checker.arena, pi, pty);
                        if (lgsFromType(pty, zcu, &self.lock_guarded_structs)) |linfo| {
                            try sctx.inst_lgs.put(self.checker.arena, pi, .{ .info = linfo });
                            const s = try self.checker.arena.create(ScopeRef);
                            s.* = .{ .zcu_ns = linfo.namespace };
                            try sctx.inst_instance_scope.put(self.checker.arena, pi, s);
                        }
                    }
                    if (p_idx < param_lgs.len) {
                        if (param_lgs[p_idx]) |pl| {
                            try sctx.inst_lgs.put(self.checker.arena, pi, pl);
                            if (!pl.isWrapper()) {
                                const s = try self.checker.arena.create(ScopeRef);
                                s.* = .{ .zcu_ns = pl.info.namespace };
                                try sctx.inst_instance_scope.put(self.checker.arena, pi, s);
                            }
                        }
                    }
                }
            }

            try self.scanZirBody(
                zir,
                target.zir_file,
                target.owner_nav,
                target.scope,
                fn_info.body,
                &sctx,
                depth,
            );
        }

        fn recordGlobalRead(self: *ZirGlobalChecker, target: DeclTarget) Allocator.Error!void {
            switch (target) {
                .nav => |nav| {
                    for (self.read_globals.items) |ex| {
                        if (ex == nav) return;
                    }
                    try self.read_globals.append(self.checker.arena, nav);
                },
                .zir_decl => {},
            }
        }

        fn refGlobal(
            inst_global: *const std.AutoHashMapUnmanaged(Zir.Inst.Index, DeclTarget),
            ref: Zir.Inst.Ref,
        ) ?DeclTarget {
            const idx = ref.toIndexAllowNone() orelse return null;
            return inst_global.get(idx);
        }

        fn reportGlobalMut(
            self: *const ZirGlobalChecker,
            target: DeclTarget,
            worker_nav: InternPool.Nav.Index,
            cur_dbg: ?DbgPos,
        ) Zcu.SemaError!void {
            if (!self.report_errors) return;
            const zcu = self.checker.zcu;
            const gname = target.nameSlice(zcu);
            const write_loc: DbgLoc = ZestCommon.makeDbgLoc(worker_nav, cur_dbg);
            const note: ?Note = .{
                .src_loc = ZestCommon.resolveLoc(zcu, write_loc),
                .msg = "unsynchronized write to global variable occurs here",
            };
            return ZestCommon.reportError(
                zcu,
                self.checker.anal_unit,
                ZestCommon.resolveLoc(zcu, self.spawn_loc),
                note,
                "zest.race.global_mut: spawned thread writes to unsynchronized global variable '{s}'",
                .{gname},
            );
        }

        fn calleeArgIsKnownConstPtr(arena: Allocator, zcu: *Zcu, worker_nav: InternPool.Nav.Index, callee_target: DeclTarget, arg_idx: usize) bool {
            const ip = &zcu.intern_pool;
            switch (callee_target) {
                .nav => |nav| {
                    const r = ip.getNav(nav).resolved orelse {
                        if (resolveTargetToZirFunc(arena, zcu, nav, callee_target) catch null) |zt| {
                            return zirParamIsKnownConstPtr(zcu, zt.zir_file, zt.zir_fn_inst, zt.scope, arg_idx);
                        }
                        return false;
                    };
                    if (r.value == .none) return false;
                    const fip = resolveFuncIp(zcu, r.value) orelse return false;
                    const fn_ty_ip = ip.typeOf(fip);
                    if (ip.indexToKey(fn_ty_ip) != .func_type) return false;
                    const ft = ip.indexToKey(fn_ty_ip).func_type;
                    const params = ft.param_types.get(ip);
                    if (arg_idx >= params.len) return false;
                    const pty: Type = .fromInterned(params[arg_idx]);
                    if (isPoisonOrNone(pty)) return false;
                    if (arg_idx < 32 and ft.paramIsComptime(@intCast(arg_idx))) return true;
                    const u = unwrapOptAndErr(pty, zcu);
                    if (isPoisonOrNone(u)) return false;
                    if (u.zigTypeTag(zcu) == .pointer) {
                        if (u.ptrIsMutable(zcu)) return false;
                        return !typeHasMutablePtr(zcu, u.childType(zcu), 0);
                    }
                    return !typeHasMutablePtr(zcu, u, 0);
                },
                .zir_decl => {
                    if (resolveTargetToZirFunc(arena, zcu, worker_nav, callee_target) catch null) |zt| {
                        return zirParamIsKnownConstPtr(zcu, zt.zir_file, zt.zir_fn_inst, zt.scope, arg_idx);
                    }
                    return false;
                },
            }
        }

        fn zirParamIsKnownConstPtr(
            zcu: *Zcu,
            file_idx: Zcu.File.Index,
            fn_inst: Zir.Inst.Index,
            scope: ?*const ScopeRef,
            arg_idx: usize,
        ) bool {
            const file = zcu.fileByIndex(file_idx);
            const zir = if (file.zir) |*z| z else return false;
            const pbody = zir.getParamBody(fn_inst);
            const tags = zir.instructions.items(.tag);
            const datas = zir.instructions.items(.data);
            var p_idx: usize = 0;
            for (pbody) |pi| {
                const pt = tags[@backingInt(pi)];
                if (pt == .param or pt == .param_comptime) {
                    if (p_idx == arg_idx) {
                        const ex = zir.extraData(Zir.Inst.Param, datas[@backingInt(pi)].pl_tok.payload_index);
                        const tb = zir.bodySlice(ex.end, ex.data.type.body_len);
                        if (tb.len == 0) return false;
                        // If param type ends in a ptr_type without is_mutable, check its elem_type has no interior mut ptrs
                        for (tb) |ti| {
                            if (tags[@backingInt(ti)] == .ptr_type) {
                                const pt_d = datas[@backingInt(ti)].ptr_type;
                                if (pt_d.flags.is_mutable) return false;
                                const pt_ex = zir.extraData(Zir.Inst.PtrType, pt_d.payload_index).data;
                                if (pt_ex.elem_type.toIndexAllowNone()) |elem_i| {
                                    const etag = tags[@backingInt(elem_i)];
                                    if (etag == .int_type) return true;
                                    if (etag == .decl_val) {
                                        if (scope) |sc| {
                                            const name = datas[@backingInt(elem_i)].str_tok.get(zir.*);
                                            if (lookupInScopeChain(zcu, sc, name)) |target| {
                                                return !targetHasMutablePtrType(zcu, target, 0);
                                            }
                                        }
                                    }
                                    return false;
                                }
                                return true; // builtin primitive type ref (u8, u64, bool, etc.)
                            }
                        }
                        return false;
                    }
                    p_idx += 1;
                } else if (pt == .param_anytype or pt == .param_anytype_comptime) {
                    if (p_idx == arg_idx) return false;
                    p_idx += 1;
                }
            }
            return false;
        }

        fn scanZirBody(
            self: *ZirGlobalChecker,
            zir: *const Zir,
            cur_file: Zcu.File.Index,
            worker_nav: InternPool.Nav.Index,
            scope: *const ScopeRef,
            body: []const Zir.Inst.Index,
            sctx: *ScanCtx,
            depth: u8,
        ) Zcu.SemaError!void {
            const zcu = self.checker.zcu;
            const arena = self.checker.arena;
            const tags = zir.instructions.items(.tag);
            const datas = zir.instructions.items(.data);
            const check_lgs = self.lock_guarded_structs.count() > 0;

            for (body) |inst| {
                const idx = @backingInt(inst);
                const tag = tags[idx];
                const data = datas[idx];

                switch (tag) {
                    .dbg_stmt => {
                        sctx.cur_dbg = .{ .line = data.dbg_stmt.line, .column = data.dbg_stmt.column };
                    },
                    .decl_ref => {
                        const name = data.str_tok.get(zir.*);
                        if (lookupInScopeChain(zcu, scope, name)) |target| {
                            try sctx.inst_decl.put(arena, inst, target);
                            if (try resolveTargetScope(arena, zcu, target)) |sub_sc| {
                                try sctx.inst_scope.put(arena, inst, sub_sc);
                            }
                            if (isTargetUnsyncGlobalVar(zcu, target)) {
                                try sctx.inst_global.put(arena, inst, target);
                            }
                        }
                    },
                    .decl_val => {
                        const name = data.str_tok.get(zir.*);
                        if (lookupInScopeChain(zcu, scope, name)) |target| {
                            try sctx.inst_decl.put(arena, inst, target);
                            if (try resolveTargetScope(arena, zcu, target)) |sub_sc| {
                                try sctx.inst_scope.put(arena, inst, sub_sc);
                            }
                            if (isTargetMutableGlobalPtrOrSlice(zcu, target)) {
                                try sctx.inst_global.put(arena, inst, target);
                            }
                            if (isTargetUnsyncGlobalVar(zcu, target)) {
                                try self.recordGlobalRead(target);
                            }
                        }
                    },
                    .struct_init_field_ptr => {
                        const f = zir.extraData(Zir.Inst.Field, data.pl_node.payload_index).data;
                        if (f.lhs.toIndexAllowNone()) |li| {
                            if (isZirLocalAlloc(zir, li)) {
                                try sctx.inst_local_init_target.put(arena, inst, li);
                            } else if (sctx.inst_local_init_target.get(li)) |root_alloc| {
                                try sctx.inst_local_init_target.put(arena, inst, root_alloc);
                            }
                        }
                    },
                    .array_init_elem_ptr => {
                        const ep = zir.extraData(Zir.Inst.ElemPtrImm, data.pl_node.payload_index).data;
                        if (ep.ptr.toIndexAllowNone()) |pi| {
                            if (isZirLocalAlloc(zir, pi)) {
                                try sctx.inst_local_init_target.put(arena, inst, pi);
                            } else if (sctx.inst_local_init_target.get(pi)) |root_alloc| {
                                try sctx.inst_local_init_target.put(arena, inst, root_alloc);
                            }
                        }
                    },
                    .field_ptr => {
                        const extra = zir.extraData(Zir.Inst.Field, data.pl_node.payload_index).data;
                        const fname = zir.nullTerminatedString(extra.field_name_start);
                        if (extra.lhs.toIndexAllowNone()) |lhs_inst| {
                            var resolved_decl = false;
                            if (sctx.inst_scope.get(lhs_inst)) |sub_sc| {
                                if (lookupInScopeSingle(zcu, sub_sc, fname)) |target| {
                                    resolved_decl = true;
                                    try sctx.inst_decl.put(arena, inst, target);
                                    if (try resolveTargetScope(arena, zcu, target)) |next_sc| {
                                        try sctx.inst_scope.put(arena, inst, next_sc);
                                    }
                                    if (isTargetUnsyncGlobalVar(zcu, target)) {
                                        try sctx.inst_global.put(arena, inst, target);
                                    }
                                }
                            }
                            if (!resolved_decl) {
                                if (sctx.inst_global.get(lhs_inst)) |gtarget| {
                                    try sctx.inst_global.put(arena, inst, gtarget);
                                } else if (check_lgs) {
                                    if (sctx.inst_lgs.get(lhs_inst)) |lgs| {
                                        if (lgs.isWrapper()) {
                                            if (lgs.wrapped_any_field or (lgs.wrapped_field != null and std.mem.eql(u8, lgs.wrapped_field.?, fname))) {
                                                try sctx.inst_lgs.put(arena, inst, .{ .info = lgs.info, .is_alloc_slot = true });
                                                const s = try arena.create(ScopeRef);
                                                s.* = .{ .zcu_ns = lgs.info.namespace };
                                                try sctx.inst_instance_scope.put(arena, inst, s);
                                            }
                                        } else if (!isInsideLgsNamespace(scope, lgs.info)) {
                                            if (lgs.is_sync_field) {
                                                try self.reportLgsBypass("cannot access raw sub-field of synchronized field inside lock-guarded struct outside its verified methods", worker_nav, sctx.cur_dbg);
                                            } else if (std.mem.eql(u8, fname, lgs.info.lock_field_name)) {
                                                try self.reportLgsBypass("cannot access lock field of lock-guarded struct outside its verified methods", worker_nav, sctx.cur_dbg);
                                            } else if (lgs.info.isSyncField(fname)) {
                                                try sctx.inst_lgs.put(arena, inst, .{ .info = lgs.info, .is_sync_field = true });
                                            } else {
                                                const msg = try std.fmt.allocPrint(arena, "cannot access field '{s}' of lock-guarded struct outside its verified methods", .{fname});
                                                try self.reportLgsBypass(msg, worker_nav, sctx.cur_dbg);
                                            }
                                        }
                                    } else if (sctx.inst_resolved_ty.get(lhs_inst)) |lhs_ty| {
                                        if (resolveFieldTypeOnType(lhs_ty, fname, zcu)) |fty| {
                                            try sctx.inst_resolved_ty.put(arena, inst, fty);
                                            if (lgsFromType(fty, zcu, &self.lock_guarded_structs)) |f_info| {
                                                try sctx.inst_lgs.put(arena, inst, .{
                                                    .info = f_info,
                                                    .is_alloc_slot = isTypedPtrOrSlice(fty, zcu),
                                                });
                                                const s = try arena.create(ScopeRef);
                                                s.* = .{ .zcu_ns = f_info.namespace };
                                                try sctx.inst_instance_scope.put(arena, inst, s);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    },
                    .field_ptr_load => {
                        const extra = zir.extraData(Zir.Inst.Field, data.pl_node.payload_index).data;
                        const fname = zir.nullTerminatedString(extra.field_name_start);
                        if (extra.lhs.toIndexAllowNone()) |lhs_inst| {
                            var resolved_decl = false;
                            if (sctx.inst_scope.get(lhs_inst)) |sub_sc| {
                                if (lookupInScopeSingle(zcu, sub_sc, fname)) |target| {
                                    resolved_decl = true;
                                    try sctx.inst_decl.put(arena, inst, target);
                                    if (try resolveTargetScope(arena, zcu, target)) |next_sc| {
                                        try sctx.inst_scope.put(arena, inst, next_sc);
                                    }
                                    if (isTargetMutableGlobalPtrOrSlice(zcu, target)) {
                                        try sctx.inst_global.put(arena, inst, target);
                                    }
                                    if (isTargetUnsyncGlobalVar(zcu, target)) {
                                        try self.recordGlobalRead(target);
                                    }
                                }
                            }
                            if (!resolved_decl) {
                                if (sctx.inst_global.get(lhs_inst)) |gtarget| {
                                    try self.recordGlobalRead(gtarget);
                                } else if (check_lgs) {
                                    if (sctx.inst_lgs.get(lhs_inst)) |lgs| {
                                        if (lgs.isWrapper()) {
                                            if (lgs.wrapped_any_field or (lgs.wrapped_field != null and std.mem.eql(u8, lgs.wrapped_field.?, fname))) {
                                                try sctx.inst_lgs.put(arena, inst, .{ .info = lgs.info, .is_alloc_slot = false });
                                                const s = try arena.create(ScopeRef);
                                                s.* = .{ .zcu_ns = lgs.info.namespace };
                                                try sctx.inst_instance_scope.put(arena, inst, s);
                                            }
                                        } else if (!isInsideLgsNamespace(scope, lgs.info)) {
                                            const msg = try std.fmt.allocPrint(arena, "cannot read field '{s}' of lock-guarded struct outside its verified methods", .{fname});
                                            try self.reportLgsBypass(msg, worker_nav, sctx.cur_dbg);
                                        }
                                    } else if (sctx.inst_resolved_ty.get(lhs_inst)) |lhs_ty| {
                                        if (resolveFieldTypeOnType(lhs_ty, fname, zcu)) |fty| {
                                            try sctx.inst_resolved_ty.put(arena, inst, fty);
                                            if (lgsFromType(fty, zcu, &self.lock_guarded_structs)) |f_info| {
                                                try sctx.inst_lgs.put(arena, inst, .{ .info = f_info });
                                                const s = try arena.create(ScopeRef);
                                                s.* = .{ .zcu_ns = f_info.namespace };
                                                try sctx.inst_instance_scope.put(arena, inst, s);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    },
                    .field_ptr_named, .field_ptr_named_load => {
                        const fn_d = zir.extraData(Zir.Inst.FieldNamed, data.pl_node.payload_index).data;
                        if (refGlobal(&sctx.inst_global, fn_d.lhs)) |gtarget| {
                            if (tag == .field_ptr_named) {
                                try sctx.inst_global.put(arena, inst, gtarget);
                            } else {
                                try self.recordGlobalRead(gtarget);
                            }
                        }
                        if (check_lgs) {
                            if (fn_d.lhs.toIndexAllowNone()) |lhs_inst| {
                                if (sctx.inst_lgs.get(lhs_inst)) |lgs| {
                                    if (!isInsideLgsNamespace(scope, lgs.info)) {
                                        try self.reportLgsBypass("cannot access field of lock-guarded struct outside its verified methods", worker_nav, sctx.cur_dbg);
                                    }
                                } else if (sctx.inst_resolved_ty.get(lhs_inst)) |lhs_ty| {
                                    if (typeContainsLgs(lhs_ty, zcu, &self.lock_guarded_structs, 0)) |info| {
                                        if (!isInsideLgsNamespace(scope, info)) {
                                            try self.reportLgsBypass("cannot access field of lock-guarded struct outside its verified methods", worker_nav, sctx.cur_dbg);
                                        }
                                    }
                                }
                            }
                        }
                    },
                    .elem_ptr, .elem_ptr_node => {
                        const bin = zir.extraData(Zir.Inst.Bin, data.pl_node.payload_index).data;
                        if (refGlobal(&sctx.inst_global, bin.lhs)) |gtarget| {
                            try sctx.inst_global.put(arena, inst, gtarget);
                        }
                        if (check_lgs) {
                            if (bin.lhs.toIndexAllowNone()) |li| {
                                if (sctx.inst_lgs.get(li)) |lgs| {
                                    if (lgs.isWrapper()) {
                                        try sctx.inst_lgs.put(arena, inst, .{ .info = lgs.info, .is_alloc_slot = true });
                                        const s = try arena.create(ScopeRef);
                                        s.* = .{ .zcu_ns = lgs.info.namespace };
                                        try sctx.inst_instance_scope.put(arena, inst, s);
                                    } else {
                                        try sctx.inst_lgs.put(arena, inst, lgs);
                                    }
                                }
                                if (sctx.inst_resolved_ty.get(li)) |lty| {
                                    if (unwrapPtrAndOptType(lty, zcu)) |child| {
                                        if (child.zigTypeTag(zcu) == .array or child.zigTypeTag(zcu) == .vector or child.zigTypeTag(zcu) == .pointer) {
                                            const elem_ty = child.childType(zcu);
                                            try sctx.inst_resolved_ty.put(arena, inst, elem_ty);
                                            if (lgsFromType(elem_ty, zcu, &self.lock_guarded_structs)) |ei| {
                                                try sctx.inst_lgs.put(arena, inst, .{ .info = ei, .is_alloc_slot = isTypedPtrOrSlice(elem_ty, zcu) });
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    },
                    .elem_ptr_load, .elem_val, .elem_val_imm => {
                        const lhs_ref = switch (tag) {
                            .elem_val_imm => data.elem_val_imm.operand,
                            else => zir.extraData(Zir.Inst.Bin, data.pl_node.payload_index).data.lhs,
                        };
                        if (tag == .elem_ptr_load) {
                            if (refGlobal(&sctx.inst_global, lhs_ref)) |gtarget| {
                                try self.recordGlobalRead(gtarget);
                            }
                        }
                        if (check_lgs) {
                            if (lhs_ref.toIndexAllowNone()) |li| {
                                if (sctx.inst_lgs.get(li)) |lgs| {
                                    if (lgs.isWrapper()) {
                                        try sctx.inst_lgs.put(arena, inst, .{ .info = lgs.info, .is_alloc_slot = false });
                                        const s = try arena.create(ScopeRef);
                                        s.* = .{ .zcu_ns = lgs.info.namespace };
                                        try sctx.inst_instance_scope.put(arena, inst, s);
                                    } else {
                                        try sctx.inst_lgs.put(arena, inst, .{ .info = lgs.info });
                                    }
                                }
                                if (sctx.inst_resolved_ty.get(li)) |lty| {
                                    if (unwrapPtrAndOptType(lty, zcu)) |child| {
                                        if (child.zigTypeTag(zcu) == .array or child.zigTypeTag(zcu) == .vector or child.zigTypeTag(zcu) == .pointer) {
                                            const elem_ty = child.childType(zcu);
                                            try sctx.inst_resolved_ty.put(arena, inst, elem_ty);
                                            if (lgsFromType(elem_ty, zcu, &self.lock_guarded_structs)) |ei| {
                                                try sctx.inst_lgs.put(arena, inst, .{ .info = ei });
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    },
                    .slice_start, .slice_end, .slice_sentinel, .slice_length => {
                        const lhs_ref = switch (tag) {
                            .slice_start => zir.extraData(Zir.Inst.SliceStart, data.pl_node.payload_index).data.lhs,
                            .slice_end => zir.extraData(Zir.Inst.SliceEnd, data.pl_node.payload_index).data.lhs,
                            .slice_sentinel => zir.extraData(Zir.Inst.SliceSentinel, data.pl_node.payload_index).data.lhs,
                            .slice_length => zir.extraData(Zir.Inst.SliceLength, data.pl_node.payload_index).data.lhs,
                            else => unreachable,
                        };
                        if (refGlobal(&sctx.inst_global, lhs_ref)) |gtarget| try sctx.inst_global.put(arena, inst, gtarget);
                        if (check_lgs) {
                            if (lhs_ref.toIndexAllowNone()) |li| {
                                if (sctx.inst_lgs.get(li)) |lgs| try sctx.inst_lgs.put(arena, inst, lgs);
                                if (sctx.inst_resolved_ty.get(li)) |lty| try sctx.inst_resolved_ty.put(arena, inst, lty);
                            }
                        }
                    },
                    .ptr_cast => {
                        const bin = zir.extraData(Zir.Inst.Bin, data.pl_node.payload_index).data;
                        if (refGlobal(&sctx.inst_global, bin.rhs)) |gtarget| try sctx.inst_global.put(arena, inst, gtarget);
                        if (check_lgs) {
                            if (bin.rhs.toIndexAllowNone()) |ri| {
                                if (sctx.inst_lgs.get(ri)) |lgs| try sctx.inst_lgs.put(arena, inst, lgs);
                                if (sctx.inst_resolved_ty.get(ri)) |rty| try sctx.inst_resolved_ty.put(arena, inst, rty);
                            }
                        }
                    },
                    .as_node, .as_shift_operand => {
                        const as_d = zir.extraData(Zir.Inst.As, data.pl_node.payload_index).data;
                        if (refGlobal(&sctx.inst_global, as_d.operand)) |gtarget| try sctx.inst_global.put(arena, inst, gtarget);
                        if (as_d.operand.toIndexAllowNone()) |oi| {
                            if (sctx.inst_scope.get(oi)) |sc| try sctx.inst_scope.put(arena, inst, sc);
                            if (sctx.inst_instance_scope.get(oi)) |isc| try sctx.inst_instance_scope.put(arena, inst, isc);
                            if (sctx.inst_decl.get(oi)) |dt| try sctx.inst_decl.put(arena, inst, dt);
                            if (check_lgs) {
                                if (sctx.inst_lgs.get(oi)) |lgs| try sctx.inst_lgs.put(arena, inst, lgs);
                                if (sctx.inst_resolved_ty.get(oi)) |oty| try sctx.inst_resolved_ty.put(arena, inst, oty);
                            }
                        }
                    },
                    .ref_deref,
                    .optional_payload_safe_ptr,
                    .optional_payload_unsafe_ptr,
                    .err_union_payload_unsafe_ptr,
                    .optional_payload_safe,
                    .optional_payload_unsafe,
                    .err_union_payload_unsafe,
                    => {
                        if (refGlobal(&sctx.inst_global, data.un_node.operand)) |gtarget| {
                            try sctx.inst_global.put(arena, inst, gtarget);
                        }
                        if (data.un_node.operand.toIndexAllowNone()) |oi| {
                            if (sctx.inst_instance_scope.get(oi)) |isc| try sctx.inst_instance_scope.put(arena, inst, isc);
                            if (sctx.inst_scope.get(oi)) |sc| try sctx.inst_scope.put(arena, inst, sc);
                            if (sctx.inst_decl.get(oi)) |dt| try sctx.inst_decl.put(arena, inst, dt);
                            if (check_lgs) {
                                if (sctx.inst_lgs.get(oi)) |lgs| try sctx.inst_lgs.put(arena, inst, lgs);
                                if (sctx.inst_resolved_ty.get(oi)) |oty| try sctx.inst_resolved_ty.put(arena, inst, oty);
                            }
                        }
                    },
                    .resolve_inferred_alloc, .make_ptr_const => {
                        if (refGlobal(&sctx.inst_global, data.un_node.operand)) |gtarget| {
                            try sctx.inst_global.put(arena, inst, gtarget);
                        }
                        if (data.un_node.operand.toIndexAllowNone()) |oi| {
                            if (sctx.inst_instance_scope.get(oi)) |isc| try sctx.inst_instance_scope.put(arena, inst, isc);
                            if (sctx.inst_scope.get(oi)) |sc| try sctx.inst_scope.put(arena, inst, sc);
                            if (sctx.inst_decl.get(oi)) |dt| try sctx.inst_decl.put(arena, inst, dt);
                            if (check_lgs) {
                                if (sctx.inst_lgs.get(oi)) |lgs| try sctx.inst_lgs.put(arena, inst, lgs);
                                if (sctx.inst_resolved_ty.get(oi)) |oty| try sctx.inst_resolved_ty.put(arena, inst, oty);
                            }
                        }
                    },
                    .deref => {
                        if (refGlobal(&sctx.inst_global, data.un_node.operand)) |gtarget| {
                            try self.recordGlobalRead(gtarget);
                            try sctx.inst_global.put(arena, inst, gtarget);
                        }
                        if (data.un_node.operand.toIndexAllowNone()) |oi| {
                            if (sctx.inst_instance_scope.get(oi)) |isc| try sctx.inst_instance_scope.put(arena, inst, isc);
                            if (check_lgs) {
                                if (sctx.inst_lgs.get(oi)) |lgs| {
                                    if (!lgs.is_alloc_slot and !lgs.isWrapper() and !isInsideLgsNamespace(scope, lgs.info)) {
                                        try self.reportLgsBypass("cannot dereference lock-guarded struct outside its verified methods", worker_nav, sctx.cur_dbg);
                                    }
                                    try sctx.inst_lgs.put(arena, inst, .{
                                        .info = lgs.info,
                                        .wrapped_field = lgs.wrapped_field,
                                        .wrapped_any_field = lgs.wrapped_any_field,
                                    });
                                }
                                if (sctx.inst_resolved_ty.get(oi)) |oty| {
                                    if (unwrapPtrAndOptType(oty, zcu)) |cty| try sctx.inst_resolved_ty.put(arena, inst, cty);
                                }
                            }
                        }
                    },
                    .load => {
                        if (data.un_node.operand.toIndexAllowNone()) |op_i| {
                            if (sctx.inst_instance_scope.get(op_i)) |isc| try sctx.inst_instance_scope.put(arena, inst, isc);
                            if (check_lgs) {
                                if (sctx.inst_lgs.get(op_i)) |lgs| {
                                    if (lgs.is_alloc_slot or lgs.isWrapper()) {
                                        try sctx.inst_lgs.put(arena, inst, .{
                                            .info = lgs.info,
                                            .wrapped_field = lgs.wrapped_field,
                                            .wrapped_any_field = lgs.wrapped_any_field,
                                        });
                                    } else if (!isInsideLgsNamespace(scope, lgs.info)) {
                                        try self.reportLgsBypass("cannot read lock-guarded struct by value outside its verified methods", worker_nav, sctx.cur_dbg);
                                    }
                                }
                                if (sctx.inst_resolved_ty.get(op_i)) |oty| {
                                    try sctx.inst_resolved_ty.put(arena, inst, oty);
                                }
                            }
                        }
                        if (refGlobal(&sctx.inst_global, data.un_node.operand)) |gtarget| {
                            try self.recordGlobalRead(gtarget);
                            if (data.un_node.operand.toIndexAllowNone()) |op_i| {
                                const is_local_alloc = isZirLocalAlloc(zir, op_i);
                                if (is_local_alloc or isTargetMutableGlobalPtrOrSlice(zcu, gtarget)) {
                                    try sctx.inst_global.put(arena, inst, gtarget);
                                }
                            }
                        }
                    },
                    .ref => {
                        if (refGlobal(&sctx.inst_global, data.un_tok.operand)) |gtarget| {
                            try sctx.inst_global.put(arena, inst, gtarget);
                        }
                        if (data.un_tok.operand.toIndexAllowNone()) |oi| {
                            if (sctx.inst_instance_scope.get(oi)) |isc| try sctx.inst_instance_scope.put(arena, inst, isc);
                            if (check_lgs) {
                                if (sctx.inst_lgs.get(oi)) |lgs| {
                                    try sctx.inst_lgs.put(arena, inst, .{
                                        .info = lgs.info,
                                        .is_alloc_slot = !lgs.is_alloc_slot,
                                        .wrapped_field = lgs.wrapped_field,
                                        .wrapped_any_field = lgs.wrapped_any_field,
                                    });
                                }
                                if (sctx.inst_resolved_ty.get(oi)) |oty| try sctx.inst_resolved_ty.put(arena, inst, oty);
                            }
                        }
                    },
                    .store_node, .store_to_inferred_ptr => {
                        const bin = zir.extraData(Zir.Inst.Bin, data.pl_node.payload_index).data;
                        if (refGlobal(&sctx.inst_global, bin.lhs)) |gtarget| {
                            try self.reportGlobalMut(gtarget, worker_nav, sctx.cur_dbg);
                        }
                        if (bin.lhs.toIndexAllowNone()) |lhs_inst| {
                            const init_root = sctx.inst_local_init_target.get(lhs_inst);
                            const is_local_target = isZirLocalAlloc(zir, lhs_inst) or (init_root != null);
                            const target_alloc = init_root orelse lhs_inst;

                            if (check_lgs) {
                                if (sctx.inst_lgs.get(lhs_inst)) |lhs_lgs| {
                                    if (!lhs_lgs.is_alloc_slot and !lhs_lgs.isWrapper() and !isInsideLgsNamespace(scope, lhs_lgs.info)) {
                                        try self.reportLgsBypass("cannot write lock-guarded struct outside its verified methods", worker_nav, sctx.cur_dbg);
                                    }
                                }
                            }
                            if (refGlobal(&sctx.inst_global, bin.rhs)) |gtarget| {
                                try sctx.inst_global.put(arena, target_alloc, gtarget);
                            }
                            if (bin.rhs.toIndexAllowNone()) |rhs_inst| {
                                if (sctx.inst_scope.get(rhs_inst)) |sc| {
                                    try sctx.inst_scope.put(arena, target_alloc, sc);
                                }
                                if (sctx.inst_instance_scope.get(rhs_inst)) |isc| {
                                    try sctx.inst_instance_scope.put(arena, target_alloc, isc);
                                }
                                if (check_lgs) {
                                    const rhs_lgs_opt = sctx.inst_lgs.get(rhs_inst);
                                    const rhs_ty_opt = sctx.inst_resolved_ty.get(rhs_inst);
                                    const rhs_has_lgs = (rhs_lgs_opt != null and !rhs_lgs_opt.?.is_sync_field and !isInsideLgsNamespace(scope, rhs_lgs_opt.?.info)) or
                                        (if (rhs_ty_opt) |rty| (if (typeContainsLgs(rty, zcu, &self.lock_guarded_structs, 0)) |info| !isInsideLgsNamespace(scope, info) else false) else false);
                                    if (rhs_has_lgs and !is_local_target) {
                                        try self.reportLgsBypass("cannot store lock-guarded struct into non-local memory", worker_nav, sctx.cur_dbg);
                                    }
                                    if (is_local_target) {
                                        if (rhs_lgs_opt) |rhs_lgs| {
                                            const wrapped_field = if (init_root != null and tags[@backingInt(lhs_inst)] == .struct_init_field_ptr) blk: {
                                                const f = zir.extraData(Zir.Inst.Field, datas[@backingInt(lhs_inst)].pl_node.payload_index).data;
                                                break :blk zir.nullTerminatedString(f.field_name_start);
                                            } else rhs_lgs.wrapped_field;
                                            const wrapped_any = (init_root != null and tags[@backingInt(lhs_inst)] == .array_init_elem_ptr) or rhs_lgs.wrapped_any_field;
                                            const new_val: ZirLgsVal = .{
                                                .info = rhs_lgs.info,
                                                .is_alloc_slot = (init_root == null),
                                                .is_sync_field = rhs_lgs.is_sync_field,
                                                .wrapped_field = wrapped_field,
                                                .wrapped_any_field = wrapped_any,
                                            };
                                            const merged = joinLgsVals(sctx.inst_lgs.get(target_alloc), new_val).?;
                                            try sctx.inst_lgs.put(arena, target_alloc, merged);
                                        }
                                        if (init_root == null) {
                                            if (rhs_ty_opt) |rty| {
                                                try sctx.inst_resolved_ty.put(arena, target_alloc, rty);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    },
                    .struct_init_empty => {
                        if (data.un_node.operand.toIndexAllowNone()) |ti| {
                            if (sctx.inst_scope.get(ti)) |sc| try sctx.inst_instance_scope.put(arena, inst, sc);
                            if (check_lgs) {
                                if (sctx.inst_decl.get(ti)) |dt| {
                                    if (dt == .nav) {
                                        if (zcu.intern_pool.getNav(dt.nav).resolved) |r| {
                                            if (r.type == .type_type and r.value != .none) {
                                                try sctx.inst_resolved_ty.put(arena, inst, .fromInterned(r.value));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    },
                    .struct_init_field_type => {
                        const ft = zir.extraData(Zir.Inst.FieldType, data.pl_node.payload_index).data;
                        if (ft.container_type.toIndexAllowNone()) |ti| {
                            if (sctx.inst_scope.get(ti)) |sc| try sctx.inst_instance_scope.put(arena, inst, sc);
                            if (sctx.inst_decl.get(ti)) |dt| try sctx.inst_decl.put(arena, inst, dt);
                        }
                    },
                    .struct_init, .struct_init_ref => {
                        const ex = zir.extraData(Zir.Inst.StructInit, data.pl_node.payload_index);
                        const flen = ex.data.fields_len;
                        var item_idx: usize = ex.end;
                        var fi: u32 = 0;
                        var agg_lgs: ?ZirLgsVal = null;
                        while (fi < flen) : (fi += 1) {
                            const item = zir.extraData(Zir.Inst.StructInit.Item, item_idx);
                            item_idx = item.end;
                            if (fi == 0) {
                                if (sctx.inst_instance_scope.get(item.data.field_type)) |sc| {
                                    try sctx.inst_instance_scope.put(arena, inst, sc);
                                }
                                if (check_lgs) {
                                    if (sctx.inst_decl.get(item.data.field_type)) |dt| {
                                        if (dt == .nav) {
                                            if (zcu.intern_pool.getNav(dt.nav).resolved) |r| {
                                                if (r.type == .type_type and r.value != .none) {
                                                    try sctx.inst_resolved_ty.put(arena, inst, .fromInterned(r.value));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            if (refGlobal(&sctx.inst_global, item.data.init)) |gtarget| {
                                try sctx.inst_global.put(arena, inst, gtarget);
                            }
                            if (check_lgs) {
                                if (item.data.init.toIndexAllowNone()) |ii| {
                                    if (sctx.inst_lgs.get(ii)) |ilgs| {
                                        if (!ilgs.is_sync_field and !isInsideLgsNamespace(scope, ilgs.info)) {
                                            const ft_data = zir.extraData(Zir.Inst.FieldType, datas[@backingInt(item.data.field_type)].pl_node.payload_index).data;
                                            const fname = zir.nullTerminatedString(ft_data.name_start);
                                            agg_lgs = joinLgsVals(agg_lgs, .{
                                                .info = ilgs.info,
                                                .wrapped_field = if (ilgs.isWrapper()) null else fname,
                                                .wrapped_any_field = ilgs.isWrapper(),
                                            });
                                        }
                                    } else if (sctx.inst_resolved_ty.get(ii)) |ity| {
                                        if (typeContainsLgs(ity, zcu, &self.lock_guarded_structs, 0)) |info| {
                                            if (!isInsideLgsNamespace(scope, info)) {
                                                agg_lgs = joinLgsVals(agg_lgs, .{ .info = info, .wrapped_any_field = true });
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if (agg_lgs) |al| try sctx.inst_lgs.put(arena, inst, al);
                    },
                    .struct_init_anon => {
                        const ex = zir.extraData(Zir.Inst.StructInitAnon, data.pl_node.payload_index);
                        var item_idx: usize = ex.end;
                        var fi: u32 = 0;
                        var agg_lgs: ?ZirLgsVal = null;
                        while (fi < ex.data.fields_len) : (fi += 1) {
                            const item = zir.extraData(Zir.Inst.StructInitAnon.Item, item_idx);
                            item_idx = item.end;
                            if (refGlobal(&sctx.inst_global, item.data.init)) |gtarget| {
                                try sctx.inst_global.put(arena, inst, gtarget);
                            }
                            if (check_lgs) {
                                if (item.data.init.toIndexAllowNone()) |ii| {
                                    if (sctx.inst_lgs.get(ii)) |ilgs| {
                                        if (!ilgs.is_sync_field and !isInsideLgsNamespace(scope, ilgs.info)) {
                                            const fname = zir.nullTerminatedString(item.data.field_name);
                                            agg_lgs = joinLgsVals(agg_lgs, .{
                                                .info = ilgs.info,
                                                .wrapped_field = if (ilgs.isWrapper()) null else fname,
                                                .wrapped_any_field = ilgs.isWrapper(),
                                            });
                                        }
                                    } else if (sctx.inst_resolved_ty.get(ii)) |ity| {
                                        if (typeContainsLgs(ity, zcu, &self.lock_guarded_structs, 0)) |info| {
                                            if (!isInsideLgsNamespace(scope, info)) {
                                                agg_lgs = joinLgsVals(agg_lgs, .{ .info = info, .wrapped_any_field = true });
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if (agg_lgs) |al| try sctx.inst_lgs.put(arena, inst, al);
                    },
                    .array_init_anon, .array_init, .array_init_ref => {
                        const ex = zir.extraData(Zir.Inst.MultiOp, data.pl_node.payload_index);
                        const ops = zir.refSlice(ex.end, ex.data.operands_len);
                        const elem_ops = if (tag == .array_init_anon) ops else if (ops.len > 1) ops[1..] else &.{};
                        var agg_lgs: ?ZirLgsVal = null;
                        for (elem_ops) |op_ref| {
                            if (refGlobal(&sctx.inst_global, op_ref)) |gtarget| {
                                try sctx.inst_global.put(arena, inst, gtarget);
                            }
                            if (check_lgs) {
                                if (op_ref.toIndexAllowNone()) |ei| {
                                    if (sctx.inst_lgs.get(ei)) |elgs| {
                                        if (!elgs.is_sync_field and !isInsideLgsNamespace(scope, elgs.info)) {
                                            agg_lgs = joinLgsVals(agg_lgs, .{ .info = elgs.info, .wrapped_any_field = true });
                                        }
                                    } else if (sctx.inst_resolved_ty.get(ei)) |ety| {
                                        if (typeContainsLgs(ety, zcu, &self.lock_guarded_structs, 0)) |info| {
                                            if (!isInsideLgsNamespace(scope, info)) {
                                                agg_lgs = joinLgsVals(agg_lgs, .{ .info = info, .wrapped_any_field = true });
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if (agg_lgs) |al| try sctx.inst_lgs.put(arena, inst, al);
                    },
                    .union_init => {
                        const ui = zir.extraData(Zir.Inst.UnionInit, data.pl_node.payload_index).data;
                        if (refGlobal(&sctx.inst_global, ui.init)) |gtarget| {
                            try sctx.inst_global.put(arena, inst, gtarget);
                        }
                        if (check_lgs) {
                            if (ui.init.toIndexAllowNone()) |ii| {
                                if (sctx.inst_lgs.get(ii)) |ilgs| {
                                    if (!ilgs.is_sync_field and !isInsideLgsNamespace(scope, ilgs.info)) {
                                        try sctx.inst_lgs.put(arena, inst, .{ .info = ilgs.info, .wrapped_any_field = true });
                                    }
                                } else if (sctx.inst_resolved_ty.get(ii)) |ity| {
                                    if (typeContainsLgs(ity, zcu, &self.lock_guarded_structs, 0)) |info| {
                                        if (!isInsideLgsNamespace(scope, info)) {
                                            try sctx.inst_lgs.put(arena, inst, .{ .info = info, .wrapped_any_field = true });
                                        }
                                    }
                                }
                            }
                        }
                    },
                    .memcpy, .memmove, .memset => {
                        const bin = zir.extraData(Zir.Inst.Bin, data.pl_node.payload_index).data;
                        if (refGlobal(&sctx.inst_global, bin.lhs)) |gtarget| {
                            try self.reportGlobalMut(gtarget, worker_nav, sctx.cur_dbg);
                        }
                        if (check_lgs) {
                            if (bin.lhs.toIndexAllowNone()) |li| {
                                if (sctx.inst_lgs.get(li)) |lgs| {
                                    if (!lgs.is_alloc_slot and !lgs.isWrapper() and !isInsideLgsNamespace(scope, lgs.info)) {
                                        try self.reportLgsBypass("cannot mutate lock-guarded struct outside its verified methods", worker_nav, sctx.cur_dbg);
                                    }
                                }
                            }
                            if (tag != .memset) {
                                if (bin.rhs.toIndexAllowNone()) |ri| {
                                    if (sctx.inst_lgs.get(ri)) |lgs| {
                                        if (!lgs.is_alloc_slot and !lgs.isWrapper() and !isInsideLgsNamespace(scope, lgs.info)) {
                                            try self.reportLgsBypass("cannot read lock-guarded struct outside its verified methods", worker_nav, sctx.cur_dbg);
                                        }
                                    }
                                }
                            }
                        }
                    },
                    .atomic_store => {
                        const as_d = zir.extraData(Zir.Inst.AtomicStore, data.pl_node.payload_index).data;
                        if (refGlobal(&sctx.inst_global, as_d.ptr)) |gtarget| {
                            try self.reportGlobalMut(gtarget, worker_nav, sctx.cur_dbg);
                        }
                        if (check_lgs) {
                            if (as_d.ptr.toIndexAllowNone()) |pi| {
                                if (sctx.inst_lgs.get(pi)) |lgs| {
                                    if (!lgs.is_sync_field and !lgs.is_alloc_slot and !isInsideLgsNamespace(scope, lgs.info)) {
                                        try self.reportLgsBypass("cannot access lock-guarded struct outside its verified methods", worker_nav, sctx.cur_dbg);
                                    }
                                }
                            }
                        }
                    },
                    .atomic_rmw => {
                        const rmw = zir.extraData(Zir.Inst.AtomicRmw, data.pl_node.payload_index).data;
                        if (refGlobal(&sctx.inst_global, rmw.ptr)) |gtarget| {
                            try self.reportGlobalMut(gtarget, worker_nav, sctx.cur_dbg);
                        }
                        if (check_lgs) {
                            if (rmw.ptr.toIndexAllowNone()) |pi| {
                                if (sctx.inst_lgs.get(pi)) |lgs| {
                                    if (!lgs.is_sync_field and !lgs.is_alloc_slot and !isInsideLgsNamespace(scope, lgs.info)) {
                                        try self.reportLgsBypass("cannot access lock-guarded struct outside its verified methods", worker_nav, sctx.cur_dbg);
                                    }
                                }
                            }
                        }
                    },
                    .extended => {
                        const ext = data.extended;
                        switch (ext.opcode) {
                            .ptr_cast_full, .error_cast => {
                                const bin = zir.extraData(Zir.Inst.BinNode, ext.operand).data;
                                if (refGlobal(&sctx.inst_global, bin.rhs)) |gtarget| try sctx.inst_global.put(arena, inst, gtarget);
                                if (check_lgs) {
                                    if (bin.rhs.toIndexAllowNone()) |ri| {
                                        if (sctx.inst_lgs.get(ri)) |lgs| try sctx.inst_lgs.put(arena, inst, lgs);
                                        if (sctx.inst_resolved_ty.get(ri)) |rty| try sctx.inst_resolved_ty.put(arena, inst, rty);
                                    }
                                }
                            },
                            .ptr_cast_no_dest => {
                                const un = zir.extraData(Zir.Inst.UnNode, ext.operand).data;
                                if (refGlobal(&sctx.inst_global, un.operand)) |gtarget| try sctx.inst_global.put(arena, inst, gtarget);
                                if (check_lgs) {
                                    if (un.operand.toIndexAllowNone()) |oi| {
                                        if (sctx.inst_lgs.get(oi)) |lgs| try sctx.inst_lgs.put(arena, inst, lgs);
                                        if (sctx.inst_resolved_ty.get(oi)) |oty| try sctx.inst_resolved_ty.put(arena, inst, oty);
                                    }
                                }
                            },
                            .select => {
                                const sel = zir.extraData(Zir.Inst.Select, ext.operand).data;
                                if (refGlobal(&sctx.inst_global, sel.a)) |gtarget| {
                                    try sctx.inst_global.put(arena, inst, gtarget);
                                } else if (refGlobal(&sctx.inst_global, sel.b)) |gtarget| {
                                    try sctx.inst_global.put(arena, inst, gtarget);
                                }
                                if (check_lgs) {
                                    const algs = if (sel.a.toIndexAllowNone()) |ai| sctx.inst_lgs.get(ai) else null;
                                    const blgs = if (sel.b.toIndexAllowNone()) |bi| sctx.inst_lgs.get(bi) else null;
                                    if (joinLgsVals(algs, blgs)) |jl| {
                                        try sctx.inst_lgs.put(arena, inst, jl);
                                    }
                                    if (sel.a.toIndexAllowNone()) |ai| {
                                        if (sctx.inst_resolved_ty.get(ai)) |aty| try sctx.inst_resolved_ty.put(arena, inst, aty);
                                    } else if (sel.b.toIndexAllowNone()) |bi| {
                                        if (sctx.inst_resolved_ty.get(bi)) |bty| try sctx.inst_resolved_ty.put(arena, inst, bty);
                                    }
                                }
                            },
                            .cmpxchg => {
                                const cx = zir.extraData(Zir.Inst.Cmpxchg, ext.operand).data;
                                if (refGlobal(&sctx.inst_global, cx.ptr)) |gtarget| {
                                    try self.reportGlobalMut(gtarget, worker_nav, sctx.cur_dbg);
                                }
                                if (check_lgs) {
                                    if (cx.ptr.toIndexAllowNone()) |pi| {
                                        if (sctx.inst_lgs.get(pi)) |lgs| {
                                            if (!lgs.is_sync_field and !lgs.is_alloc_slot and !isInsideLgsNamespace(scope, lgs.info)) {
                                                try self.reportLgsBypass("cannot access lock-guarded struct outside its verified methods", worker_nav, sctx.cur_dbg);
                                            }
                                        }
                                    }
                                }
                            },
                            else => {},
                        }
                    },
                    .call, .field_call => {
                        const pl = data.pl_node;
                        const is_field_call = (tag == .field_call);
                        var field_call_recv_lgs: ?ZirLgsVal = null;
                        var field_call_recv_ty: ?Type = null;
                        var field_call_fname: ?[]const u8 = null;
                        var field_call_is_ns = false;
                        const args_len: u32, const extra_end: usize, const callee_target_opt: ?DeclTarget = if (!is_field_call) blk: {
                            const ex = zir.extraData(Zir.Inst.Call, pl.payload_index);
                            const ct = if (ex.data.callee.toIndexAllowNone()) |ci| sctx.inst_decl.get(ci) else null;
                            break :blk .{ ex.data.flags.args_len, ex.end, ct };
                        } else blk: {
                            const ex = zir.extraData(Zir.Inst.FieldCall, pl.payload_index);
                            const fname = zir.nullTerminatedString(ex.data.field_name_start);
                            field_call_fname = fname;
                            var ct: ?DeclTarget = null;
                            if (ex.data.obj_ptr.toIndexAllowNone()) |oi| {
                                if (sctx.inst_scope.get(oi)) |sub_sc| {
                                    field_call_is_ns = true;
                                    ct = lookupInScopeSingle(zcu, sub_sc, fname);
                                } else {
                                    if (sctx.inst_instance_scope.get(oi)) |isc| {
                                        ct = lookupInScopeSingle(zcu, isc, fname);
                                    } else if (sctx.inst_decl.get(oi)) |dt| {
                                        if (try resolveTargetScope(arena, zcu, dt)) |dsc| {
                                            ct = lookupInScopeSingle(zcu, dsc, fname);
                                        }
                                    }
                                    if (check_lgs) {
                                        field_call_recv_lgs = sctx.inst_lgs.get(oi);
                                        field_call_recv_ty = sctx.inst_resolved_ty.get(oi);
                                        if (field_call_recv_lgs) |rlgs| {
                                            if (ct == null and !rlgs.is_sync_field and !rlgs.isWrapper()) {
                                                const s = try arena.create(ScopeRef);
                                                s.* = .{ .zcu_ns = rlgs.info.namespace };
                                                ct = lookupInScopeSingle(zcu, s, fname);
                                            }
                                        }
                                    }
                                    if (sctx.inst_global.get(oi)) |gtarget| {
                                        if (ct == null) {
                                            if (try resolveTargetScope(arena, zcu, gtarget)) |gsc| {
                                                ct = lookupInScopeSingle(zcu, gsc, fname);
                                            }
                                        }
                                        const is_const_method = if (ct) |mt|
                                            calleeArgIsKnownConstPtr(arena, zcu, worker_nav, mt, 0)
                                        else
                                            false;
                                        if (!is_const_method) {
                                            try self.reportGlobalMut(gtarget, worker_nav, sctx.cur_dbg);
                                        } else {
                                            try self.recordGlobalRead(gtarget);
                                        }
                                    }
                                }
                            }
                            break :blk .{ ex.data.flags.args_len, ex.end, ct };
                        };

                        if (check_lgs) {
                            if (field_call_recv_lgs) |rlgs| {
                                if (!rlgs.is_sync_field and !rlgs.isWrapper() and !isInsideLgsNamespace(scope, rlgs.info)) {
                                    if (callee_target_opt == null) {
                                        try self.reportLgsBypass("cannot call unresolved method on lock-guarded struct", worker_nav, sctx.cur_dbg);
                                    } else if (field_call_fname) |fname| {
                                        if (rlgs.info.isSpinlockHelperName(fname)) {
                                            try self.reportLgsBypass("cannot call internal spinlock lock/unlock method directly outside struct methods", worker_nav, sctx.cur_dbg);
                                        }
                                        const ct = callee_target_opt.?;
                                        const in_s_ns = switch (ct) {
                                            .nav => |cnav| if (zcu.intern_pool.getNav(cnav).analysis) |ca| ca.namespace == rlgs.info.namespace else false,
                                            .zir_decl => false,
                                        };
                                        if (!in_s_ns) {
                                            try self.reportLgsBypass("cannot call method outside lock-guarded struct namespace", worker_nav, sctx.cur_dbg);
                                        } else if (try resolveTargetToZirFunc(arena, zcu, worker_nav, ct)) |zt| {
                                            if (!zirFirstParamIsPointer(zcu, zt.zir_file, zt.zir_fn_inst)) {
                                                try self.reportLgsBypass("cannot call by-value method on shared lock-guarded struct", worker_nav, sctx.cur_dbg);
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        const total_params: usize = args_len + @as(usize, @intFromBool(is_field_call and !field_call_is_ns));
                        const call_param_lgs = try arena.alloc(?ZirLgsVal, total_params);
                        @memset(call_param_lgs, null);
                        const call_param_tys = try arena.alloc(InternPool.Index, total_params);
                        @memset(call_param_tys, .none);
                        var has_any_param_meta = false;

                        if (is_field_call and !field_call_is_ns and total_params > 0) {
                            if (field_call_recv_lgs) |rlgs| {
                                if (!rlgs.is_sync_field) {
                                    call_param_lgs[0] = rlgs;
                                    has_any_param_meta = true;
                                }
                            }
                            if (field_call_recv_ty) |rty| {
                                call_param_tys[0] = rty.toIntern();
                                has_any_param_meta = true;
                            }
                        }

                        if (args_len > 0) {
                            var arg_i: u32 = 0;
                            var prev_off: u32 = args_len;
                            while (arg_i < args_len) : (arg_i += 1) {
                                const end_off = zir.extra[extra_end + arg_i];
                                const arg_body = zir.bodySlice(extra_end + prev_off, end_off - prev_off);
                                prev_off = end_off;
                                try self.scanZirBody(zir, cur_file, worker_nav, scope, arg_body, sctx, depth);
                                if (arg_body.len > 0) {
                                    const last_inst = arg_body[arg_body.len - 1];
                                    const arg_res_inst_opt: ?Zir.Inst.Index = if (tags[@backingInt(last_inst)] == .break_inline)
                                        datas[@backingInt(last_inst)].@"break".operand.toIndexAllowNone()
                                    else
                                        last_inst;
                                    const gtarget_opt: ?DeclTarget = if (arg_res_inst_opt) |ari| sctx.inst_global.get(ari) else null;
                                    const param_idx: usize = if (is_field_call and !field_call_is_ns) arg_i + 1 else arg_i;
                                    if (gtarget_opt) |gtarget| {
                                        const is_const = if (callee_target_opt) |ct| calleeArgIsKnownConstPtr(arena, zcu, worker_nav, ct, param_idx) else false;
                                        if (!is_const) {
                                            try self.reportGlobalMut(gtarget, worker_nav, sctx.cur_dbg);
                                        } else {
                                            try self.recordGlobalRead(gtarget);
                                        }
                                    }
                                    if (check_lgs) {
                                        if (arg_res_inst_opt) |ari| {
                                            var arg_tracks_lgs: ?LockGuardedInfo = null;
                                            if (sctx.inst_resolved_ty.get(ari)) |aty| {
                                                if (param_idx < call_param_tys.len) {
                                                    call_param_tys[param_idx] = aty.toIntern();
                                                    has_any_param_meta = true;
                                                }
                                                if (typeContainsLgs(aty, zcu, &self.lock_guarded_structs, 0)) |info| {
                                                    if (!isInsideLgsNamespace(scope, info)) arg_tracks_lgs = info;
                                                }
                                            }
                                            if (sctx.inst_lgs.get(ari)) |algs| {
                                                if (!algs.is_sync_field and !isInsideLgsNamespace(scope, algs.info)) {
                                                    if (param_idx < call_param_lgs.len) {
                                                        call_param_lgs[param_idx] = algs;
                                                        has_any_param_meta = true;
                                                    }
                                                    arg_tracks_lgs = algs.info;
                                                }
                                            }
                                            if (arg_tracks_lgs) |linfo| {
                                                if (callee_target_opt == null) {
                                                    try self.reportLgsBypass("cannot pass lock-guarded struct to unverified call", worker_nav, sctx.cur_dbg);
                                                } else if (callee_target_opt) |ct| {
                                                    const callee_z = try resolveTargetToZirFunc(arena, zcu, worker_nav, ct);
                                                    if (callee_z == null) {
                                                        try self.reportLgsBypass("cannot pass lock-guarded struct to external unverified function", worker_nav, sctx.cur_dbg);
                                                    } else {
                                                        const cz_file = zcu.fileByIndex(callee_z.?.zir_file);
                                                        const in_s_ns = callee_z.?.scope.* == .zcu_ns and callee_z.?.scope.zcu_ns == linfo.namespace;
                                                        if (!in_s_ns and !cz_file.isZest() and cz_file.mod != self.checker.main_mod) {
                                                            try self.reportLgsBypass("cannot pass lock-guarded struct to external unverified function", worker_nav, sctx.cur_dbg);
                                                        }
                                                        if (in_s_ns and ct == .nav) {
                                                            const cname = zcu.intern_pool.getNav(ct.nav).name.toSlice(&zcu.intern_pool);
                                                            if (linfo.isSpinlockHelperName(cname)) {
                                                                try self.reportLgsBypass("cannot call internal spinlock lock/unlock method directly outside struct methods", worker_nav, sctx.cur_dbg);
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

                        if (callee_target_opt) |ct| {
                            if (try resolveTargetToZirFunc(arena, zcu, worker_nav, ct)) |callee_target| {
                                const pass_lgs = if (has_any_param_meta) call_param_lgs else &.{};
                                const pass_tys = if (has_any_param_meta) call_param_tys else &.{};
                                try self.visitFunc(callee_target, pass_lgs, pass_tys, depth + 1);
                            }
                        }
                    },

                    // Control flow & Sub-bodies
                    .@"break", .break_inline => {
                        const br = zir.extraData(Zir.Inst.Break, data.@"break".payload_index).data;
                        self.recordBlockExit(sctx, br.block_inst, data.@"break".operand);
                    },
                    .block, .block_inline, .loop => {
                        const ex = zir.extraData(Zir.Inst.Block, data.pl_node.payload_index);
                        const sub = zir.bodySlice(ex.end, ex.data.body_len);
                        try sctx.block_exits.put(arena, inst, .{});
                        const saved_dbg = sctx.cur_dbg;
                        try self.scanZirBody(zir, cur_file, worker_nav, scope, sub, sctx, depth);
                        sctx.cur_dbg = saved_dbg;
                        try self.applyBlockExitToInst(sctx, inst);
                    },
                    .typeof_builtin => {
                        const ex = zir.extraData(Zir.Inst.Block, data.pl_node.payload_index);
                        const sub = zir.bodySlice(ex.end, ex.data.body_len);
                        const saved_dbg = sctx.cur_dbg;
                        try self.scanZirBody(zir, cur_file, worker_nav, scope, sub, sctx, depth);
                        sctx.cur_dbg = saved_dbg;
                    },
                    .block_comptime => {
                        const ex = zir.extraData(Zir.Inst.BlockComptime, data.pl_node.payload_index);
                        const sub = zir.bodySlice(ex.end, ex.data.body_len);
                        try sctx.block_exits.put(arena, inst, .{});
                        const saved_dbg = sctx.cur_dbg;
                        try self.scanZirBody(zir, cur_file, worker_nav, scope, sub, sctx, depth);
                        sctx.cur_dbg = saved_dbg;
                        try self.applyBlockExitToInst(sctx, inst);
                    },
                    .bool_br_and, .bool_br_or => {
                        const ex = zir.extraData(Zir.Inst.BoolBr, data.pl_node.payload_index);
                        const sub = zir.bodySlice(ex.end, ex.data.body_len);
                        const saved_dbg = sctx.cur_dbg;
                        try self.scanZirBody(zir, cur_file, worker_nav, scope, sub, sctx, depth);
                        sctx.cur_dbg = saved_dbg;
                    },
                    .condbr, .condbr_inline => {
                        const ex = zir.extraData(Zir.Inst.CondBr, data.pl_node.payload_index);
                        const then_b = zir.bodySlice(ex.end, ex.data.then_body_len);
                        const else_b = zir.bodySlice(ex.end + then_b.len, ex.data.else_body_len);
                        const saved_dbg = sctx.cur_dbg;
                        try self.scanZirBody(zir, cur_file, worker_nav, scope, then_b, sctx, depth);
                        sctx.cur_dbg = saved_dbg;
                        try self.scanZirBody(zir, cur_file, worker_nav, scope, else_b, sctx, depth);
                        sctx.cur_dbg = saved_dbg;
                    },
                    .@"try", .try_ptr => {
                        const ex = zir.extraData(Zir.Inst.Try, data.pl_node.payload_index);
                        const sub = zir.bodySlice(ex.end, ex.data.body_len);
                        const saved_dbg = sctx.cur_dbg;
                        try self.scanZirBody(zir, cur_file, worker_nav, scope, sub, sctx, depth);
                        sctx.cur_dbg = saved_dbg;
                        if (refGlobal(&sctx.inst_global, ex.data.operand)) |gtarget| {
                            try sctx.inst_global.put(arena, inst, gtarget);
                        }
                        if (ex.data.operand.toIndexAllowNone()) |oi| {
                            if (sctx.inst_instance_scope.get(oi)) |isc| try sctx.inst_instance_scope.put(arena, inst, isc);
                            if (sctx.inst_scope.get(oi)) |sc| try sctx.inst_scope.put(arena, inst, sc);
                            if (sctx.inst_decl.get(oi)) |dt| try sctx.inst_decl.put(arena, inst, dt);
                            if (check_lgs) {
                                if (sctx.inst_lgs.get(oi)) |lgs| try sctx.inst_lgs.put(arena, inst, lgs);
                                if (sctx.inst_resolved_ty.get(oi)) |oty| {
                                    const unwrapped = unwrapOptAndErr(oty, zcu);
                                    if (!isPoisonOrNone(unwrapped)) try sctx.inst_resolved_ty.put(arena, inst, unwrapped);
                                }
                            }
                        }
                    },
                    .switch_block, .switch_block_ref, .switch_block_err_union => {
                        const sw = zir.getSwitchBlock(inst);
                        try sctx.block_exits.put(arena, inst, .{});
                        if (sw.payload_capture_placeholder.unwrap()) |ph| {
                            if (refGlobal(&sctx.inst_global, sw.main_operand)) |gtarget| {
                                try sctx.inst_global.put(arena, ph, gtarget);
                            }
                            if (sw.main_operand.toIndexAllowNone()) |mi| {
                                if (sctx.inst_instance_scope.get(mi)) |isc| try sctx.inst_instance_scope.put(arena, ph, isc);
                                if (sctx.inst_scope.get(mi)) |sc| try sctx.inst_scope.put(arena, ph, sc);
                                if (sctx.inst_decl.get(mi)) |dt| try sctx.inst_decl.put(arena, ph, dt);
                                if (check_lgs) {
                                    if (sctx.inst_lgs.get(mi)) |lgs| try sctx.inst_lgs.put(arena, ph, lgs);
                                    if (sctx.inst_resolved_ty.get(mi)) |mty| {
                                        const unwrapped = unwrapOptAndErr(mty, zcu);
                                        if (!isPoisonOrNone(unwrapped)) try sctx.inst_resolved_ty.put(arena, ph, unwrapped);
                                    }
                                }
                            }
                        }
                        const saved_dbg = sctx.cur_dbg;
                        if (sw.non_err_case) |nec| {
                            sctx.cur_dbg = saved_dbg;
                            try self.scanZirBody(zir, cur_file, worker_nav, scope, nec.body, sctx, depth);
                        }
                        if (sw.else_case) |ec| {
                            sctx.cur_dbg = saved_dbg;
                            try self.scanZirBody(zir, cur_file, worker_nav, scope, ec.body, sctx, depth);
                        }
                        var extra_index = sw.end;
                        var case_it = sw.iterateCases();
                        while (case_it.next()) |case| {
                            const prong_body = zir.bodySlice(extra_index, case.prong_info.body_len);
                            extra_index += prong_body.len;
                            sctx.cur_dbg = saved_dbg;
                            try self.scanZirBody(zir, cur_file, worker_nav, scope, prong_body, sctx, depth);
                            for (case.item_infos) |ii| {
                                if (ii.bodyLen()) |bl| extra_index += bl;
                            }
                            for (case.range_infos) |ri| {
                                if (ri[0].bodyLen()) |bl| extra_index += bl;
                                if (ri[1].bodyLen()) |bl| extra_index += bl;
                            }
                        }
                        sctx.cur_dbg = saved_dbg;
                        try self.applyBlockExitToInst(sctx, inst);
                    },
                    .@"defer" => {
                        const d = data.@"defer";
                        const gop = try sctx.defers.getOrPut(arena, d.index);
                        if (!gop.found_existing) {
                            const sub = zir.bodySlice(d.index, d.len);
                            const saved_dbg = sctx.cur_dbg;
                            try self.scanZirBody(zir, cur_file, worker_nav, scope, sub, sctx, depth);
                            sctx.cur_dbg = saved_dbg;
                        }
                    },
                    else => {},
                }
            }
        }

        fn zirFirstParamIsPointer(zcu: *Zcu, file_idx: Zcu.File.Index, fn_inst: Zir.Inst.Index) bool {
            const file = zcu.fileByIndex(file_idx);
            const zir = if (file.zir) |*z| z else return false;
            const pbody = zir.getParamBody(fn_inst);
            const tags = zir.instructions.items(.tag);
            const datas = zir.instructions.items(.data);
            for (pbody) |pi| {
                const pt = tags[@backingInt(pi)];
                if (pt == .param or pt == .param_comptime) {
                    const ex = zir.extraData(Zir.Inst.Param, datas[@backingInt(pi)].pl_tok.payload_index);
                    const tb = zir.bodySlice(ex.end, ex.data.type.body_len);
                    if (tb.len == 0) return false;
                    const res_ref = ZestLockGuard.argBodyResultRef(zir, tb);
                    const res_inst = res_ref.toIndexAllowNone() orelse return false;
                    return tags[@backingInt(res_inst)] == .ptr_type;
                } else if (pt == .param_anytype or pt == .param_anytype_comptime) {
                    return false;
                }
            }
            return false;
        }
    };

    // -----------------------------------------------------------------------
    // Condition Refinement for `if (std.Thread.spawn(...))` & `if (opt_t)`
    // -----------------------------------------------------------------------

    fn identifyInactiveBranchThreads(
        self: *const Checker,
        state: *const AnalysisState,
        cond_ref: Air.Inst.Ref,
    ) Allocator.Error!?struct { tids: []const ThreadId, inactive_is_then: bool } {
        const cond_inst = cond_ref.toIndex() orelse return null;
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        const ctag = tags[@backingInt(cond_inst)];
        const op_ref: Air.Inst.Ref, const inactive_is_then: bool = switch (ctag) {
            .is_non_err, .is_non_null => .{ datas[@backingInt(cond_inst)].un_op, false },
            .is_err, .is_null => .{ datas[@backingInt(cond_inst)].un_op, true },
            .is_non_err_ptr, .is_non_null_ptr => .{ datas[@backingInt(cond_inst)].un_op, false },
            .is_err_ptr, .is_null_ptr => .{ datas[@backingInt(cond_inst)].un_op, true },
            else => return null,
        };
        const tids = try self.collectThreadsFromRef(state, op_ref);
        if (tids.len == 1 and !self.isRefThreadsConditional(state, op_ref)) {
            return .{ .tids = tids, .inactive_is_then = inactive_is_then };
        }
        if (tids.len == 0) {
            if (op_ref.toIndex()) |op_inst| {
                if (self.inst_spawn_call.get(op_inst)) |tid| {
                    const single = try self.arena.alloc(ThreadId, 1);
                    single[0] = tid;
                    return .{ .tids = single, .inactive_is_then = inactive_is_then };
                }
            }
        }
        return null;
    }

    // -----------------------------------------------------------------------
    // Forward Flow-Sensitive Analysis over AIR
    // -----------------------------------------------------------------------

    fn analyzeLoop(
        self: *Checker,
        loop_inst: Air.Inst.Index,
        body: []const Air.Inst.Index,
        entry_state: *const AnalysisState,
        report_errors: bool,
    ) Zcu.SemaError!void {
        var header_state = try self.cloneState(entry_state);
        const saved_joins = try self.saveBlockJoins();
        const saved_dbg = self.cur_dbg;
        const saved_epoch = self.cur_split_epoch;
        defer self.cur_split_epoch = saved_epoch;

        const max_iters: usize = 6;
        var iter: usize = 0;
        while (iter < max_iters) : (iter += 1) {
            self.cur_split_epoch = saved_epoch *% 4 +% (if (iter == 0) @as(u64, 1) else 2);
            try self.restoreBlockJoins(saved_joins, true);
            self.cur_dbg = saved_dbg;
            try self.loop_repeats.put(self.arena, loop_inst, null);

            var iter_state = try self.cloneState(&header_state);
            _ = try self.analyzeBody(body, &iter_state, false);

            const repeat_opt = if (self.loop_repeats.fetchRemove(loop_inst)) |kv| kv.value else null;
            if (repeat_opt) |repeat_state| {
                if (!(try self.joinStateInto(&header_state, &repeat_state))) break;
            } else {
                break;
            }
        }

        self.cur_split_epoch = saved_epoch *% 4 +% 3;
        try self.restoreBlockJoins(saved_joins, false);
        self.cur_dbg = saved_dbg;
        try self.loop_repeats.put(self.arena, loop_inst, null);
        var final_state = try self.cloneState(&header_state);
        _ = try self.analyzeBody(body, &final_state, report_errors);
        _ = self.loop_repeats.fetchRemove(loop_inst);
    }

    fn allocThreadIdForSpawn(
        self: *Checker,
        spawn_inst: Air.Inst.Index,
        meta: ThreadMeta,
    ) Allocator.Error!ThreadId {
        if (self.spawn_inst_to_tid.get(spawn_inst)) |existing_tid| {
            self.thread_metas.items[existing_tid] = meta;
            return existing_tid;
        }
        const tid: ThreadId = @intCast(self.thread_metas.items.len);
        try self.thread_metas.append(self.arena, meta);
        try self.spawn_inst_to_tid.put(self.arena, spawn_inst, tid);
        return tid;
    }

    fn bodyTailExitsDirectly(air: *const Air, tail: []const Air.Inst.Index) bool {
        const tags = air.instructions.items(.tag);
        for (tail) |inst| {
            switch (tags[@backingInt(inst)]) {
                .ret, .ret_safe, .ret_load => return true,
                .call,
                .call_always_tail,
                .call_never_tail,
                .call_never_inline,
                .cond_br,
                .switch_br,
                .loop,
                .loop_switch_br,
                .@"try",
                .try_cold,
                .try_ptr,
                .try_ptr_cold,
                .br,
                .repeat,
                .switch_dispatch,
                => return false,
                .block => {
                    const blk = air.unwrapBlock(inst);
                    // Only allow compiler-generated returnError trace blocks
                    if (blk.body.len != 1 or tags[@backingInt(blk.body[0])] != .cond_br) return false;
                },
                else => {},
            }
        }
        return false;
    }

    fn storeAggregateRef(
        self: *Checker,
        state: *AnalysisState,
        aidx: u32,
        dst_path: Place,
        ref: Air.Inst.Ref,
        ref_ty: Type,
        is_may_alias: bool,
        force_cond: bool,
        next_sb: *std.ArrayList(StoredBorrow),
        next_ssp: *std.ArrayList(StoredSplitPair),
        depth: u8,
    ) Allocator.Error!void {
        const ip = &self.zcu.intern_pool;
        const rhs_agg = if (ref.toIndex()) |ri| self.inst_agg_elems.get(ri) else null;
        const u_ty = unwrapOptAndErr(ref_ty, self.zcu);
        const can_recurse = depth < 8 and rhs_agg != null and !isPoisonOrNone(u_ty) and
            (u_ty.zigTypeTag(self.zcu) == .array or u_ty.zigTypeTag(self.zcu) == .@"struct" or u_ty.zigTypeTag(self.zcu) == .@"union") and
            !ZestCommon.isOutSliceStructType(u_ty, self.zcu, .{});

        if (can_recurse) {
            const elems = rhs_agg.?;
            var extra_top_tids: []const ThreadId = &.{};
            if (ref.toIndex()) |ri| {
                if (self.inst_borrows.get(ri)) |ibs| {
                    for (ibs) |rb| {
                        var sb_path = dst_path;
                        for (rb.sub_steps[0..rb.sub_len]) |st| {
                            sb_path = sb_path.pushStep(st);
                        }
                        var clean_rb = rb;
                        clean_rb.sub_len = 0;
                        try next_sb.append(self.arena, .{ .path = sb_path, .borrow = clean_rb });
                    }
                }
                if (self.inst_threads.get(ri)) |top_tids| {
                    var elem_tids: []const ThreadId = &.{};
                    for (elems) |el| {
                        const et = try self.collectThreadsFromRef(state, el);
                        elem_tids = try self.mergeThreadIdLists(elem_tids, et);
                    }
                    var extra_list: std.ArrayList(ThreadId) = .empty;
                    for (top_tids) |tid| {
                        var in_elem = false;
                        for (elem_tids) |etid| {
                            if (etid == tid) {
                                in_elem = true;
                                break;
                            }
                        }
                        if (!in_elem) try extra_list.append(self.arena, tid);
                    }
                    extra_top_tids = extra_list.items;
                }
            }
            const has_extra_top_tids = extra_top_tids.len > 0;
            if (has_extra_top_tids) {
                try self.storeThreadsToSlot(state, aidx, dst_path, extra_top_tids, is_may_alias, true);
            }

            const is_arr = u_ty.zigTypeTag(self.zcu) == .array;
            const is_union_agg = u_ty.zigTypeTag(self.zcu) == .@"union";
            const raw_arity = self.aggTypeArity(ref_ty, elems.len);

            var splat_buf: [64]Air.Inst.Ref = undefined;
            const is_splat_expanded = is_arr and elems.len == 1 and raw_arity > 1 and raw_arity <= splat_buf.len;
            const is_unaligned_splat = is_arr and !is_splat_expanded and raw_arity > 0 and elems.len > 0 and elems.len % raw_arity != 0;
            const iter_elems: []const Air.Inst.Ref = if (is_splat_expanded) blk: {
                @memset(splat_buf[0..raw_arity], elems[0]);
                break :blk splat_buf[0..raw_arity];
            } else elems;
            const arity: usize = if (is_splat_expanded) raw_arity else if (raw_arity > 0 and iter_elems.len % raw_arity == 0) raw_arity else iter_elems.len;
            const is_multi_chunk = iter_elems.len > arity;
            const child_force_cond = force_cond or is_multi_chunk or is_unaligned_splat or has_extra_top_tids;

            for (iter_elems, 0..) |el, ei| {
                const elem_idx: u32 = @intCast(if (arity > 0) ei % arity else ei);
                const el_path = if (is_unaligned_splat)
                    dst_path.pushStep(.{ .range = .{ .start = 0, .end = @intCast(raw_arity) } })
                else if (is_arr)
                    dst_path.pushStep(.{ .range = .{ .start = elem_idx, .end = elem_idx + 1 } })
                else if (is_union_agg)
                    dst_path.pushStep(.{ .union_field = elem_idx })
                else
                    dst_path.pushStep(.{ .field = elem_idx });
                const el_ty = self.air.typeOf(el, ip);
                const chunk_may_alias = is_may_alias or is_unaligned_splat or (is_multi_chunk and ei >= arity);

                if (el.toIndex()) |eli| {
                    if (self.inst_split_pair.get(eli)) |esp| {
                        const entry = [1]StoredSplitPair{.{ .path = el_path, .pair = esp }};
                        const m_ssp = try self.mergeStoredSplitPairs(next_ssp.items, &entry);
                        next_ssp.clearRetainingCapacity();
                        try next_ssp.appendSlice(self.arena, m_ssp.items);
                    }
                    if (self.inst_nested_split_pairs.get(eli)) |nsps| {
                        for (nsps) |nssp| {
                            var full_path = el_path;
                            for (nssp.path.steps[0..nssp.path.len]) |st| {
                                full_path = full_path.pushStep(st);
                            }
                            const entry = [1]StoredSplitPair{.{ .path = full_path, .pair = nssp.pair }};
                            const m_ssp = try self.mergeStoredSplitPairs(next_ssp.items, &entry);
                            next_ssp.clearRetainingCapacity();
                            try next_ssp.appendSlice(self.arena, m_ssp.items);
                        }
                    }
                }

                const el_u = unwrapOptAndErr(el_ty, self.zcu);
                const el_agg = if (el.toIndex()) |eli| self.inst_agg_elems.get(eli) else null;
                if (el_agg != null and !isPoisonOrNone(el_u) and
                    (el_u.zigTypeTag(self.zcu) == .array or el_u.zigTypeTag(self.zcu) == .@"struct" or el_u.zigTypeTag(self.zcu) == .@"union") and
                    !ZestCommon.isOutSliceStructType(el_u, self.zcu, .{}))
                {
                    try self.storeAggregateRef(state, aidx, el_path, el, el_ty, chunk_may_alias, child_force_cond, next_sb, next_ssp, depth + 1);
                } else {
                    const el_tids = try self.collectThreadsFromRef(state, el);
                    const el_cond = self.isRefThreadsConditional(state, el) or child_force_cond;
                    try self.storeThreadsToSlot(state, aidx, el_path, el_tids, chunk_may_alias, el_cond);

                    var el_borrows: std.ArrayList(ThreadBorrow) = .empty;
                    try self.collectBorrowsFromRef(state, el, el_ty, null, &el_borrows, 0);
                    for (el_borrows.items) |eb| {
                        var sb_path = el_path;
                        for (eb.sub_steps[0..eb.sub_len]) |st| {
                            sb_path = sb_path.pushStep(st);
                        }
                        var clean_eb = eb;
                        clean_eb.sub_len = 0;
                        try next_sb.append(self.arena, .{ .path = sb_path, .borrow = clean_eb });
                    }
                }
            }
        } else {
            const tids = try self.collectThreadsFromRef(state, ref);
            const rhs_cond = self.isRefThreadsConditional(state, ref) or force_cond;
            try self.storeThreadsToSlot(state, aidx, dst_path, tids, is_may_alias, rhs_cond);

            var rhs_borrows: std.ArrayList(ThreadBorrow) = .empty;
            try self.collectBorrowsFromRef(state, ref, ref_ty, null, &rhs_borrows, 0);
            for (rhs_borrows.items) |rb| {
                var sb_path = dst_path;
                for (rb.sub_steps[0..rb.sub_len]) |st| {
                    sb_path = sb_path.pushStep(st);
                }
                var clean_rb = rb;
                clean_rb.sub_len = 0;
                try next_sb.append(self.arena, .{ .path = sb_path, .borrow = clean_rb });
            }
        }
    }

    fn analyzeBody(
        self: *Checker,
        body: []const Air.Inst.Index,
        state: *AnalysisState,
        report_errors: bool,
    ) Zcu.SemaError!ExitKind {
        const air = self.air;
        const tags = air.instructions.items(.tag);
        const datas = air.instructions.items(.data);
        const ip = &self.zcu.intern_pool;

        for (body, 0..) |inst, body_idx| {
            const idx = @backingInt(inst);
            const tag = tags[idx];
            const data = datas[idx];

            switch (tag) {
                .dbg_stmt => {
                    self.cur_dbg = .{
                        .line = data.dbg_stmt.line,
                        .column = data.dbg_stmt.column,
                    };
                },
                .arg => {
                    if (isTypedPtrOrSlice(data.arg.ty, self.zcu) or typeCanContainPtrOrSlice(data.arg.ty, self.zcu, 0)) {
                        try self.setInstPlace(inst, .{
                            .root = .{ .param = data.arg.zir_param_index },
                        });
                    }
                },
                .runtime_nav_ptr => {
                    try self.setInstPlace(inst, .{
                        .root = .{ .global_nav = data.ty_nav.nav },
                    });
                },
                .alloc, .ret_ptr => {
                    const aidx = self.alloc_indices.get(inst).?;
                    if (aidx < state.slot_threads.len) {
                        state.slot_threads[aidx] = &.{};
                        state.slot_places[aidx] = &.{};
                        state.slot_split_pairs[aidx] = &.{};
                        state.slot_borrows[aidx] = &.{};
                        state.slot_non_send_alloc[aidx] = false;
                    }
                    try self.setInstPlace(inst, .{
                        .root = .{ .local_alloc = aidx },
                    });
                },

                // Pointer / slice / wrapper derivations
                .bit_cast,
                .ptr_cast,
                .addrspace_cast,
                .array_to_slice,
                .wrap_optional,
                .optional_payload,
                .optional_payload_ptr,
                .optional_payload_ptr_set,
                .unwrap_errunion_payload,
                .unwrap_errunion_payload_ptr,
                .errunion_payload_ptr_set,
                .wrap_errunion_payload,
                .error_cast,
                .ptr_slice_ptr_ptr,
                => {
                    const op = data.ty_op.operand;
                    if (tag == .optional_payload_ptr_set or tag == .errunion_payload_ptr_set) {
                        const pty = air.typeOf(op, ip);
                        const pt = if (!isPoisonOrNone(pty) and pty.zigTypeTag(self.zcu) == .pointer) pty.childType(self.zcu) else pty;
                        for (self.getPlaces(op)) |pp| {
                            try self.checkParentAccessAgainstActive(state, pp, pt, true, false, report_errors);
                        }
                    }

                    try self.setInstThreads(inst, self.getInstThreads(op));
                    if (op.toIndex()) |oi| {
                        if (self.inst_thread_conditional.get(oi) orelse false) {
                            try self.inst_thread_conditional.put(self.arena, inst, true);
                        }
                        if (self.inst_non_send_alloc.get(oi)) |ns| {
                            try self.inst_non_send_alloc.put(self.arena, inst, ns);
                        }
                        if (self.inst_agg_elems.get(oi)) |elems| {
                            try self.inst_agg_elems.put(self.arena, inst, elems);
                        }
                        if (self.inst_borrows.get(oi)) |ibs| {
                            try self.inst_borrows.put(self.arena, inst, ibs);
                        }
                        if (self.inst_split_pair.get(oi)) |sp| {
                            try self.inst_split_pair.put(self.arena, inst, sp);
                        }
                        if (self.inst_nested_split_pairs.get(oi)) |nsps| {
                            try self.inst_nested_split_pairs.put(self.arena, inst, nsps);
                        }
                    }

                    const base_places = self.getPlaces(op);
                    if (base_places.len > 0) {
                        const res_ty = air.typeOfIndex(inst, ip);
                        var out_places: std.ArrayList(Place) = .empty;
                        for (base_places) |base_place| {
                            var new_place = base_place;
                            if (tag == .ptr_cast and !isPoisonOrNone(res_ty) and res_ty.zigTypeTag(self.zcu) == .pointer) {
                                const ptr_info = res_ty.ptrInfo(self.zcu);
                                if (ptr_info.flags.size == .many) {
                                    if (!new_place.has_pending_offset) {
                                        new_place.has_pending_offset = true;
                                        new_place.pending_elem_offset = base_place.lastRangeStart() orelse 0;
                                    }
                                } else if (ptr_info.flags.size == .one) {
                                    const child = Type.fromInterned(ptr_info.child);
                                    if (!isPoisonOrNone(child) and child.zigTypeTag(self.zcu) == .array and new_place.has_pending_offset) {
                                        const arr_len = child.arrayLen(self.zcu);
                                        const s = new_place.pending_elem_offset;
                                        new_place = new_place.refineOrPushRange(s, if (s) |sv| sv +| arr_len else null, false);
                                    }
                                }
                            } else if (tag == .array_to_slice and !(new_place.len > 0 and new_place.steps[new_place.len - 1] == .range and !new_place.last_range_is_elem_subarray)) {
                                const op_ty = air.typeOf(op, ip);
                                if (!isPoisonOrNone(op_ty) and op_ty.zigTypeTag(self.zcu) == .pointer) {
                                    const child = op_ty.childType(self.zcu);
                                    if (!isPoisonOrNone(child) and child.zigTypeTag(self.zcu) == .array) {
                                        new_place = new_place.refineOrPushRange(0, child.arrayLen(self.zcu), false);
                                    }
                                }
                            }
                            try out_places.append(self.arena, new_place);
                        }
                        try self.setInstPlaces(inst, out_places.items);
                    }
                },
                .unwrap_errunion_err_ptr => {
                    const op = data.ty_op.operand;
                    const pty = air.typeOf(op, ip);
                    const pt = if (!isPoisonOrNone(pty) and pty.zigTypeTag(self.zcu) == .pointer) pty.childType(self.zcu) else pty;
                    for (self.getPlaces(op)) |pp| {
                        try self.checkParentAccessAgainstActive(state, pp, pt, false, false, report_errors);
                    }
                    try self.setInstPlaces(inst, self.getPlaces(op));
                },
                .slice_ptr => {
                    const op = data.ty_op.operand;
                    const base_places = self.getPlaces(op);
                    if (base_places.len > 0) {
                        var out_places: std.ArrayList(Place) = .empty;
                        for (base_places) |base_place| {
                            var new_place = base_place;
                            new_place.has_pending_offset = true;
                            new_place.pending_elem_offset = base_place.lastRangeStart() orelse 0;
                            try out_places.append(self.arena, new_place);
                        }
                        try self.setInstPlaces(inst, out_places.items);
                    }
                },
                .struct_field_ptr_index_0,
                .struct_field_ptr_index_1,
                .struct_field_ptr_index_2,
                .struct_field_ptr_index_3,
                .struct_field_ptr,
                => {
                    const op = if (tag == .struct_field_ptr)
                        air.extraData(Air.StructField, data.ty_pl.payload).data.struct_operand
                    else
                        data.ty_op.operand;
                    const field_idx: u32 = switch (tag) {
                        .struct_field_ptr_index_0 => 0,
                        .struct_field_ptr_index_1 => 1,
                        .struct_field_ptr_index_2 => 2,
                        .struct_field_ptr_index_3 => 3,
                        .struct_field_ptr => air.extraData(Air.StructField, data.ty_pl.payload).data.field_index,
                        else => unreachable,
                    };
                    const op_ty = air.typeOf(op, ip);
                    const is_union = !isPoisonOrNone(op_ty) and op_ty.zigTypeTag(self.zcu) == .pointer and
                        !isPoisonOrNone(op_ty.childType(self.zcu)) and op_ty.childType(self.zcu).zigTypeTag(self.zcu) == .@"union";
                    const base_places = self.getPlaces(op);
                    if (base_places.len > 0) {
                        var out_places: std.ArrayList(Place) = .empty;
                        for (base_places) |bp| {
                            try out_places.append(self.arena, bp.pushStep(if (is_union)
                                .{ .union_field = field_idx }
                            else
                                .{ .field = field_idx }));
                        }
                        try self.setInstPlaces(inst, out_places.items);
                    }
                },
                .ptr_add, .ptr_sub => {
                    const bin = air.extraData(Air.Bin, data.ty_pl.payload).data;
                    const delta = getConstU64(self.zcu, bin.rhs);
                    const base_places = self.getPlaces(bin.lhs);
                    if (base_places.len > 0) {
                        var out_places: std.ArrayList(Place) = .empty;
                        for (base_places) |bp| {
                            var np = bp;
                            const base_off: ?u64 = if (bp.has_pending_offset) bp.pending_elem_offset else bp.lastRangeStart();
                            if (tag == .ptr_add) {
                                np.pending_elem_offset = if (base_off != null and delta != null) base_off.? +| delta.? else null;
                            } else {
                                np.pending_elem_offset = if (base_off != null and delta != null and base_off.? >= delta.?) base_off.? - delta.? else null;
                            }
                            np.has_pending_offset = true;
                            try out_places.append(self.arena, np);
                        }
                        try self.setInstPlaces(inst, out_places.items);
                    }
                },
                .slice => {
                    const bin = air.extraData(Air.Bin, data.ty_pl.payload).data;
                    const len_const = getConstU64(self.zcu, bin.rhs);
                    const base_places = self.getPlaces(bin.lhs);
                    if (base_places.len > 0) {
                        var out_places: std.ArrayList(Place) = .empty;
                        for (base_places) |bp| {
                            const s = if (bp.has_pending_offset)
                                bp.pending_elem_offset
                            else
                                bp.lastRangeStart();
                            const end: ?u64 = if (s != null and len_const != null) s.? +| len_const.? else null;
                            try out_places.append(self.arena, bp.refineOrPushRange(s, end, false));
                        }
                        try self.setInstPlaces(inst, out_places.items);
                    }
                },
                .ptr_elem_ptr, .slice_elem_ptr => {
                    const bin = air.extraData(Air.Bin, data.ty_pl.payload).data;
                    const idx_const = getConstU64(self.zcu, bin.rhs);
                    const res_ty = air.typeOfIndex(inst, ip);
                    const is_subarray = isTypedPtrOrSlice(res_ty, self.zcu) and
                        unwrapOptAndErr(res_ty, self.zcu).childType(self.zcu).zigTypeTag(self.zcu) == .array;
                    const base_places = self.getPlaces(bin.lhs);
                    if (base_places.len > 0) {
                        var out_places: std.ArrayList(Place) = .empty;
                        for (base_places) |bp| {
                            if (bp.len > 0 and bp.steps[bp.len - 1] == .range and !bp.last_range_is_elem_subarray) {
                                const bs = if (bp.has_pending_offset) bp.pending_elem_offset else bp.steps[bp.len - 1].range.start;
                                if (bs != null and idx_const != null) {
                                    const elem = bs.? +| idx_const.?;
                                    try out_places.append(self.arena, bp.refineOrPushRange(elem, elem +| 1, is_subarray));
                                } else {
                                    try out_places.append(self.arena, bp.refineOrPushRange(null, null, is_subarray));
                                }
                            } else {
                                const bs: ?u64 = if (bp.has_pending_offset) bp.pending_elem_offset else 0;
                                if (bs != null and idx_const != null) {
                                    const elem = bs.? +| idx_const.?;
                                    try out_places.append(self.arena, bp.refineOrPushRange(elem, elem +| 1, is_subarray));
                                } else {
                                    try out_places.append(self.arena, bp.refineOrPushRange(null, null, is_subarray));
                                }
                            }
                        }
                        try self.setInstPlaces(inst, out_places.items);
                    }
                },
                .select => {
                    const bin = air.extraData(Air.Bin, data.pl_op.payload).data;
                    const ltids = self.getInstThreads(bin.lhs);
                    const rtids = self.getInstThreads(bin.rhs);
                    const merged = try self.mergeThreadIdLists(ltids, rtids);
                    try self.setInstThreads(inst, merged);
                    var sel_cond = self.isRefThreadsConditional(state, bin.lhs) or self.isRefThreadsConditional(state, bin.rhs);
                    if (!sel_cond) {
                        for (ltids) |tid| {
                            if (!hasTidInSlice(rtids, tid) and tid < state.threads.items.len and state.threads.items[tid].active) {
                                sel_cond = true;
                            }
                        }
                        for (rtids) |tid| {
                            if (!hasTidInSlice(ltids, tid) and tid < state.threads.items.len and state.threads.items[tid].active) {
                                sel_cond = true;
                            }
                        }
                    }
                    if (sel_cond) try self.inst_thread_conditional.put(self.arena, inst, true);
                    const merged_p = try self.mergePlaceLists(self.getPlaces(bin.lhs), self.getPlaces(bin.rhs));
                    try self.setInstPlaces(inst, merged_p);
                    const lsp = if (bin.lhs.toIndex()) |li| self.inst_split_pair.get(li) else null;
                    const rsp = if (bin.rhs.toIndex()) |ri| self.inst_split_pair.get(ri) else null;
                    if (try self.mergeSplitPairs(lsp, rsp)) |msp| {
                        try self.inst_split_pair.put(self.arena, inst, msp);
                    }
                    const l_nsp = if (bin.lhs.toIndex()) |li| (self.inst_nested_split_pairs.get(li) orelse &.{}) else &.{};
                    const r_nsp = if (bin.rhs.toIndex()) |ri| (self.inst_nested_split_pairs.get(ri) orelse &.{}) else &.{};
                    const m_nsp = try self.mergeStoredSplitPairs(l_nsp, r_nsp);
                    if (m_nsp.items.len > 0) try self.inst_nested_split_pairs.put(self.arena, inst, m_nsp.items);
                    const l_agg = if (bin.lhs.toIndex()) |li| (self.inst_agg_elems.get(li) orelse &.{}) else &.{};
                    const r_agg = if (bin.rhs.toIndex()) |ri| (self.inst_agg_elems.get(ri) orelse &.{}) else &.{};
                    if (l_agg.len > 0 or r_agg.len > 0) {
                        const sel_ty = air.typeOfIndex(inst, ip);
                        const arity = self.aggTypeArity(sel_ty, @max(l_agg.len, r_agg.len));
                        const merged_agg = try self.mergeRefChunks(l_agg, r_agg, arity);
                        if (merged_agg.len > 0) try self.inst_agg_elems.put(self.arena, inst, merged_agg);
                    }
                    const lb = if (bin.lhs.toIndex()) |li| (self.inst_borrows.get(li) orelse &.{}) else &.{};
                    const rb = if (bin.rhs.toIndex()) |ri| (self.inst_borrows.get(ri) orelse &.{}) else &.{};
                    const merged_b = try self.mergeThreadBorrowLists(lb, rb);
                    if (merged_b.len > 0) try self.inst_borrows.put(self.arena, inst, merged_b);
                    const lns = if (bin.lhs.toIndex()) |li| (self.inst_non_send_alloc.get(li) orelse false) else false;
                    const rns = if (bin.rhs.toIndex()) |ri| (self.inst_non_send_alloc.get(ri) orelse false) else false;
                    if (lns or rns) try self.inst_non_send_alloc.put(self.arena, inst, true);
                },
                .aggregate_init => {
                    const len = @as(usize, @intCast(data.ty_pl.ty.arrayLen(self.zcu)));
                    const elems: []const Air.Inst.Ref = @ptrCast(air.extra.items[data.ty_pl.payload..][0..len]);
                    try self.inst_agg_elems.put(self.arena, inst, elems);
                    var any_ns = false;
                    var all_tids: []const ThreadId = &.{};
                    for (elems) |el| {
                        if (self.isRefNonSendAllocator(state, el, air.typeOf(el, ip), 0)) any_ns = true;
                        all_tids = try self.mergeThreadIdLists(all_tids, self.getInstThreads(el));
                    }
                    if (any_ns) try self.inst_non_send_alloc.put(self.arena, inst, true);
                    try self.setInstThreads(inst, all_tids);
                },
                .union_init => {
                    const ui = air.extraData(Air.UnionInit, data.ty_pl.payload).data;
                    const single = try self.arena.alloc(Air.Inst.Ref, 1);
                    single[0] = ui.init;
                    try self.inst_agg_elems.put(self.arena, inst, single);
                    if (self.isRefNonSendAllocator(state, ui.init, air.typeOf(ui.init, ip), 0)) {
                        try self.inst_non_send_alloc.put(self.arena, inst, true);
                    }
                    try self.setInstThreads(inst, self.getInstThreads(ui.init));
                },
                .splat => {
                    const op = data.ty_op.operand;
                    const single = try self.arena.alloc(Air.Inst.Ref, 1);
                    single[0] = op;
                    try self.inst_agg_elems.put(self.arena, inst, single);
                    if (self.isRefNonSendAllocator(state, op, air.typeOf(op, ip), 0)) {
                        try self.inst_non_send_alloc.put(self.arena, inst, true);
                    }
                    try self.setInstThreads(inst, self.getInstThreads(op));
                },
                .array_elem_val => {
                    const lhs = data.bin_op.lhs;
                    const res_ty = air.typeOfIndex(inst, ip);
                    if (lhs.toIndex()) |li| {
                        var out_tids: []const ThreadId = &.{};
                        var out_places: []const Place = &.{};
                        var out_borrows: []const ThreadBorrow = &.{};
                        var out_split: ?SplitPair = null;
                        var out_nested_sp: []const StoredSplitPair = &.{};
                        var out_ns = false;
                        var out_cond = false;

                        const idx_opt = getConstU64(self.zcu, data.bin_op.rhs);
                        if (self.inst_nested_split_pairs.get(li)) |nsps| {
                            for (nsps) |nssp| {
                                if (nssp.path.len > 0 and nssp.path.steps[0] == .range) {
                                    const matches = if (idx_opt) |iv|
                                        rangesOverlap(nssp.path.steps[0].range, .{ .start = iv, .end = iv +| 1 })
                                    else
                                        true;
                                    if (!matches) continue;
                                    if (nssp.path.len == 1) {
                                        out_split = try self.mergeSplitPairs(out_split, nssp.pair);
                                    } else {
                                        var shifted: Place = .{ .root = nssp.path.root };
                                        for (nssp.path.steps[1..nssp.path.len]) |st| {
                                            shifted = shifted.pushStep(st);
                                        }
                                        const entry = [1]StoredSplitPair{.{ .path = shifted, .pair = nssp.pair }};
                                        const m_nsp = try self.mergeStoredSplitPairs(out_nested_sp, &entry);
                                        out_nested_sp = m_nsp.items;
                                    }
                                }
                            }
                        }

                        if (self.inst_borrows.get(li)) |ibs| {
                            for (ibs) |tb| {
                                if (tb.sub_len == 0) {
                                    if (isTypedPtrOrSlice(res_ty, self.zcu)) {
                                        const single = [1]Place{tb.place};
                                        out_places = try self.mergePlaceLists(out_places, &single);
                                    }
                                    if (tb.is_opaque_composite or isTypedPtrOrSlice(res_ty, self.zcu) or tb.sub_len == 0) {
                                        const single = [1]ThreadBorrow{tb};
                                        out_borrows = try self.mergeThreadBorrowLists(out_borrows, &single);
                                    }
                                } else if (tb.sub_steps[0] == .range) {
                                    const matches = if (idx_opt) |iv|
                                        rangesOverlap(tb.sub_steps[0].range, .{ .start = iv, .end = iv +| 1 })
                                    else
                                        true;
                                    if (!matches) continue;
                                    if (tb.sub_len == 1) {
                                        if (isTypedPtrOrSlice(res_ty, self.zcu)) {
                                            const single = [1]Place{tb.place};
                                            out_places = try self.mergePlaceLists(out_places, &single);
                                        }
                                        var next_tb = tb;
                                        next_tb.sub_len = 0;
                                        const single = [1]ThreadBorrow{next_tb};
                                        out_borrows = try self.mergeThreadBorrowLists(out_borrows, &single);
                                    } else {
                                        var next_tb = tb;
                                        next_tb.sub_len -= 1;
                                        for (0..next_tb.sub_len) |i| {
                                            next_tb.sub_steps[i] = tb.sub_steps[i + 1];
                                        }
                                        const single = [1]ThreadBorrow{next_tb};
                                        out_borrows = try self.mergeThreadBorrowLists(out_borrows, &single);
                                    }
                                }
                            }
                        }

                        if (self.inst_agg_elems.get(li)) |elems| {
                            const lhs_ty = air.typeOf(lhs, ip);
                            const raw_arity = self.aggTypeArity(lhs_ty, elems.len);
                            const u_lhs_ty = unwrapOptAndErr(lhs_ty, self.zcu);
                            const is_unaligned_splat = !isPoisonOrNone(u_lhs_ty) and
                                (u_lhs_ty.zigTypeTag(self.zcu) == .array or u_lhs_ty.zigTypeTag(self.zcu) == .vector) and
                                raw_arity > 0 and elems.len > 0 and elems.len % raw_arity != 0;
                            const arity: usize = if (raw_arity > 0 and elems.len % raw_arity == 0) raw_arity else elems.len;
                            for (elems, 0..) |elem, ei| {
                                if (idx_opt) |iv| {
                                    if (is_unaligned_splat) {
                                        if (iv >= raw_arity) continue;
                                    } else if (arity == 0 or iv >= arity or ei % arity != iv) continue;
                                }
                                out_tids = try self.mergeThreadIdLists(out_tids, self.getInstThreads(elem));
                                out_places = try self.mergePlaceLists(out_places, self.getPlaces(elem));
                                if (elem.toIndex()) |ei_idx| {
                                    out_split = try self.mergeSplitPairs(out_split, self.inst_split_pair.get(ei_idx));
                                    if (self.inst_nested_split_pairs.get(ei_idx)) |nsps| {
                                        const m_nsp = try self.mergeStoredSplitPairs(out_nested_sp, nsps);
                                        out_nested_sp = m_nsp.items;
                                    }
                                }
                                if (self.isRefThreadsConditional(state, elem)) out_cond = true;
                                if (self.isRefNonSendAllocator(state, elem, air.typeOf(elem, ip), 0)) out_ns = true;
                                var elem_borrows: std.ArrayList(ThreadBorrow) = .empty;
                                try self.collectBorrowsFromRef(state, elem, air.typeOf(elem, ip), null, &elem_borrows, 0);
                                out_borrows = try self.mergeThreadBorrowLists(out_borrows, elem_borrows.items);
                            }
                            if (idx_opt == null and out_tids.len > 0) out_cond = true;
                        }

                        if (out_places.len == 0 and (isTypedPtrOrSlice(res_ty, self.zcu) or typeCanContainPtrOrSlice(res_ty, self.zcu, 0))) {
                            const r: SliceRange = if (idx_opt) |iv| .{ .start = iv, .end = iv +| 1 } else .{ .start = null, .end = null };
                            for (self.getPlaces(lhs)) |bp| {
                                const single = [1]Place{bp.pushStep(.{ .range = r })};
                                out_places = try self.mergePlaceLists(out_places, &single);
                            }
                        }
                        try self.setInstThreads(inst, out_tids);
                        if (out_cond) try self.inst_thread_conditional.put(self.arena, inst, true);
                        try self.setInstPlaces(inst, out_places);
                        if (out_split) |sp| try self.inst_split_pair.put(self.arena, inst, sp);
                        if (out_nested_sp.len > 0) try self.inst_nested_split_pairs.put(self.arena, inst, out_nested_sp);
                        if (out_ns) try self.inst_non_send_alloc.put(self.arena, inst, true);
                        if (out_borrows.len > 0) try self.inst_borrows.put(self.arena, inst, out_borrows);
                    }
                },
                .agg_field_val => {
                    const sf = air.extraData(Air.StructField, data.ty_pl.payload).data;
                    if (sf.struct_operand.toIndex()) |agg_inst| {
                        const res_ty = air.typeOfIndex(inst, ip);
                        var out_tids: []const ThreadId = &.{};
                        var out_places: []const Place = &.{};
                        var out_borrows: []const ThreadBorrow = &.{};
                        var out_split: ?SplitPair = null;
                        var out_nested_sp: []const StoredSplitPair = &.{};
                        var out_ns = false;
                        var out_cond = false;

                        if (self.inst_split_pair.get(agg_inst)) |sp| {
                            if (sf.field_index == 0 or sf.field_index == 1) {
                                out_places = try self.mergePlaceLists(out_places, if (sf.field_index == 0) sp.left else sp.right);
                            }
                        }
                        if (self.inst_nested_split_pairs.get(agg_inst)) |nsps| {
                            for (nsps) |nssp| {
                                if (nssp.path.len > 0 and nssp.path.steps[0] == .field and nssp.path.steps[0].field == sf.field_index) {
                                    if (nssp.path.len == 1) {
                                        out_split = try self.mergeSplitPairs(out_split, nssp.pair);
                                    } else {
                                        var shifted: Place = .{ .root = nssp.path.root };
                                        for (nssp.path.steps[1..nssp.path.len]) |st| {
                                            shifted = shifted.pushStep(st);
                                        }
                                        const entry = [1]StoredSplitPair{.{ .path = shifted, .pair = nssp.pair }};
                                        const m_nsp = try self.mergeStoredSplitPairs(out_nested_sp, &entry);
                                        out_nested_sp = m_nsp.items;
                                    }
                                }
                            }
                        }
                        if (self.inst_borrows.get(agg_inst)) |ibs| {
                            for (ibs) |tb| {
                                const matches = tb.sub_len == 0 or
                                    (tb.sub_steps[0] == .field and tb.sub_steps[0].field == sf.field_index);
                                if (!matches) continue;
                                if (tb.sub_len <= 1) {
                                    if (isTypedPtrOrSlice(res_ty, self.zcu)) {
                                        const single = [1]Place{tb.place};
                                        out_places = try self.mergePlaceLists(out_places, &single);
                                    }
                                    if (tb.is_opaque_composite or isTypedPtrOrSlice(res_ty, self.zcu) or tb.sub_len == 0) {
                                        var next_tb = tb;
                                        next_tb.sub_len = 0;
                                        const single = [1]ThreadBorrow{next_tb};
                                        out_borrows = try self.mergeThreadBorrowLists(out_borrows, &single);
                                    }
                                } else {
                                    var next_tb = tb;
                                    next_tb.sub_len -= 1;
                                    for (0..next_tb.sub_len) |i| {
                                        next_tb.sub_steps[i] = tb.sub_steps[i + 1];
                                    }
                                    const single = [1]ThreadBorrow{next_tb};
                                    out_borrows = try self.mergeThreadBorrowLists(out_borrows, &single);
                                }
                            }
                        }
                        if (self.inst_agg_elems.get(agg_inst)) |elems| {
                            const raw_arity = self.aggTypeArity(air.typeOf(sf.struct_operand, ip), elems.len);
                            const arity: usize = if (raw_arity > 0 and elems.len % raw_arity == 0) raw_arity else elems.len;
                            if (arity > 0) {
                                for (elems, 0..) |elem, k| {
                                    if (k % arity == sf.field_index) {
                                        out_tids = try self.mergeThreadIdLists(out_tids, self.getInstThreads(elem));
                                        out_places = try self.mergePlaceLists(out_places, self.getPlaces(elem));
                                        if (elem.toIndex()) |ei| {
                                            out_split = try self.mergeSplitPairs(out_split, self.inst_split_pair.get(ei));
                                            if (self.inst_nested_split_pairs.get(ei)) |nsps| {
                                                const m_nsp = try self.mergeStoredSplitPairs(out_nested_sp, nsps);
                                                out_nested_sp = m_nsp.items;
                                            }
                                        }
                                        if (self.isRefThreadsConditional(state, elem)) out_cond = true;
                                        if (self.isRefNonSendAllocator(state, elem, air.typeOf(elem, ip), 0)) out_ns = true;
                                        var elem_borrows: std.ArrayList(ThreadBorrow) = .empty;
                                        try self.collectBorrowsFromRef(state, elem, air.typeOf(elem, ip), null, &elem_borrows, 0);
                                        out_borrows = try self.mergeThreadBorrowLists(out_borrows, elem_borrows.items);
                                    }
                                }
                            }
                        }
                        if (out_places.len == 0 and (isTypedPtrOrSlice(res_ty, self.zcu) or typeCanContainPtrOrSlice(res_ty, self.zcu, 0))) {
                            for (self.getPlaces(sf.struct_operand)) |bp| {
                                const single = [1]Place{bp.pushStep(.{ .field = sf.field_index })};
                                out_places = try self.mergePlaceLists(out_places, &single);
                            }
                        }
                        try self.setInstThreads(inst, out_tids);
                        if (out_cond) try self.inst_thread_conditional.put(self.arena, inst, true);
                        try self.setInstPlaces(inst, out_places);
                        if (out_split) |sp| try self.inst_split_pair.put(self.arena, inst, sp);
                        if (out_nested_sp.len > 0) try self.inst_nested_split_pairs.put(self.arena, inst, out_nested_sp);
                        if (out_ns) try self.inst_non_send_alloc.put(self.arena, inst, true);
                        if (out_borrows.len > 0) try self.inst_borrows.put(self.arena, inst, out_borrows);
                    }
                },

                // Memory writes
                .store,
                .store_safe,
                .atomic_store_unordered,
                .atomic_store_monotonic,
                .atomic_store_release,
                .atomic_store_seq_cst,
                => {
                    const lhs = data.bin_op.lhs;
                    const rhs = data.bin_op.rhs;
                    const rhs_ty = air.typeOf(rhs, ip);
                    const is_atomic_op = (tag != .store and tag != .store_safe);
                    const lhs_ty = air.typeOf(lhs, ip);
                    const pointee_ty = if (!isPoisonOrNone(lhs_ty) and lhs_ty.zigTypeTag(self.zcu) == .pointer) lhs_ty.childType(self.zcu) else rhs_ty;

                    const lhs_places = self.getPlaces(lhs);
                    const is_may_alias = lhs_places.len > 1;
                    for (lhs_places) |dst_place| {
                        try self.checkParentAccessAgainstActive(state, dst_place, pointee_ty, true, is_atomic_op, report_errors);

                        if (dst_place.root == .local_alloc and dst_place.root.local_alloc < state.slot_threads.len) {
                            const aidx = dst_place.root.local_alloc;

                            // Store threads & borrows: if rhs is an aggregate_init (e.g. `[2]Thread` or `.{ .left = &other, .right = &other }`), store per-element!
                            var next_sb: std.ArrayList(StoredBorrow) = .empty;
                            for (state.slot_borrows[aidx]) |sb| {
                                if (!is_may_alias and dst_place.isExactPath() and dst_place.isPrefixOf(sb.path)) continue;
                                try next_sb.append(self.arena, sb);
                            }

                            var next_ssp: std.ArrayList(StoredSplitPair) = .empty;
                            for (state.slot_split_pairs[aidx]) |ssp| {
                                if (!is_may_alias and dst_place.isExactPath()) {
                                    if (dst_place.isPrefixOf(ssp.path)) continue;
                                    if (ssp.path.len < dst_place.len and ssp.path.isPrefixOf(dst_place) and
                                        dst_place.steps[ssp.path.len] == .field)
                                    {
                                        const fidx = dst_place.steps[ssp.path.len].field;
                                        if (fidx == 0 or fidx == 1) {
                                            const other_side: u32 = 1 - fidx;
                                            const surviving = if (other_side == 0) ssp.pair.left else ssp.pair.right;
                                            const surv_path = ssp.path.pushStep(.{ .field = other_side });
                                            for (surviving) |sp_place| {
                                                const is_local = sp_place.root == .local_alloc and
                                                    sp_place.root.local_alloc < self.allocs.items.len and
                                                    !self.allocs.items[sp_place.root.local_alloc].is_ret_ptr;
                                                try next_sb.append(self.arena, .{
                                                    .path = surv_path,
                                                    .borrow = .{
                                                        .place = sp_place,
                                                        .is_mut = ssp.pair.is_mut,
                                                        .is_slice = true,
                                                        .is_sync = ssp.pair.is_sync,
                                                        .is_local_stack = is_local,
                                                        .local_alloc_idx = if (is_local) sp_place.root.local_alloc else null,
                                                        .borrow_loc = self.diagLoc(),
                                                    },
                                                });
                                            }
                                            if (dst_place.len > ssp.path.len + 1) {
                                                const partial = if (fidx == 0) ssp.pair.left else ssp.pair.right;
                                                const part_path = ssp.path.pushStep(.{ .field = fidx });
                                                for (partial) |sp_place| {
                                                    const is_local = sp_place.root == .local_alloc and
                                                        sp_place.root.local_alloc < self.allocs.items.len and
                                                        !self.allocs.items[sp_place.root.local_alloc].is_ret_ptr;
                                                    try next_sb.append(self.arena, .{
                                                        .path = part_path,
                                                        .borrow = .{
                                                            .place = sp_place,
                                                            .is_mut = ssp.pair.is_mut,
                                                            .is_slice = true,
                                                            .is_sync = ssp.pair.is_sync,
                                                            .is_local_stack = is_local,
                                                            .local_alloc_idx = if (is_local) sp_place.root.local_alloc else null,
                                                            .borrow_loc = self.diagLoc(),
                                                        },
                                                    });
                                                }
                                            }
                                            continue;
                                        }
                                    }
                                }
                                try next_ssp.append(self.arena, ssp);
                            }

                            try self.storeAggregateRef(state, aidx, dst_place, rhs, rhs_ty, is_may_alias, false, &next_sb, &next_ssp, 0);
                            state.slot_borrows[aidx] = next_sb.items;

                            if (rhs.toIndex()) |ri| {
                                if (self.inst_split_pair.get(ri)) |rhs_sp| {
                                    const entry = [1]StoredSplitPair{.{ .path = dst_place, .pair = rhs_sp }};
                                    const m_ssp = try self.mergeStoredSplitPairs(next_ssp.items, &entry);
                                    next_ssp.clearRetainingCapacity();
                                    try next_ssp.appendSlice(self.arena, m_ssp.items);
                                }
                                if (self.inst_nested_split_pairs.get(ri)) |nsps| {
                                    for (nsps) |nssp| {
                                        var full_path = dst_place;
                                        for (nssp.path.steps[0..nssp.path.len]) |st| {
                                            full_path = full_path.pushStep(st);
                                        }
                                        const entry = [1]StoredSplitPair{.{ .path = full_path, .pair = nssp.pair }};
                                        const m_ssp = try self.mergeStoredSplitPairs(next_ssp.items, &entry);
                                        next_ssp.clearRetainingCapacity();
                                        try next_ssp.appendSlice(self.arena, m_ssp.items);
                                    }
                                }
                            }
                            state.slot_split_pairs[aidx] = next_ssp.items;

                            if (!is_may_alias and dst_place.len == 0) {
                                state.slot_places[aidx] = self.getPlaces(rhs);
                                state.slot_non_send_alloc[aidx] = self.isRefNonSendAllocator(state, rhs, rhs_ty, 0);
                            } else {
                                state.slot_places[aidx] = try self.mergePlaceLists(state.slot_places[aidx], self.getPlaces(rhs));
                                if (self.isRefNonSendAllocator(state, rhs, rhs_ty, 0)) {
                                    state.slot_non_send_alloc[aidx] = true;
                                }
                            }
                        }
                    }
                },
                .memset, .memset_safe => {
                    const lhs = data.bin_op.lhs;
                    const lhs_ty = air.typeOf(lhs, ip);
                    const pointee_ty = if (!isPoisonOrNone(lhs_ty) and lhs_ty.zigTypeTag(self.zcu) == .pointer) lhs_ty.childType(self.zcu) else lhs_ty;
                    for (self.getPlaces(lhs)) |dst_place| {
                        try self.checkParentAccessAgainstActive(state, dst_place, pointee_ty, true, false, report_errors);
                    }
                },
                .memcpy, .memmove => {
                    const lhs = data.bin_op.lhs;
                    const rhs = data.bin_op.rhs;
                    const lty = air.typeOf(lhs, ip);
                    const lpt = if (!isPoisonOrNone(lty) and lty.zigTypeTag(self.zcu) == .pointer) lty.childType(self.zcu) else lty;
                    for (self.getPlaces(lhs)) |dp| {
                        try self.checkParentAccessAgainstActive(state, dp, lpt, true, false, report_errors);
                    }
                    const rty = air.typeOf(rhs, ip);
                    const rpt = if (!isPoisonOrNone(rty) and rty.zigTypeTag(self.zcu) == .pointer) rty.childType(self.zcu) else rty;
                    for (self.getPlaces(rhs)) |sp| {
                        try self.checkParentAccessAgainstActive(state, sp, rpt, false, false, report_errors);
                    }
                },
                .set_union_tag => {
                    const lty = air.typeOf(data.bin_op.lhs, ip);
                    const pt = if (!isPoisonOrNone(lty) and lty.zigTypeTag(self.zcu) == .pointer) lty.childType(self.zcu) else lty;
                    for (self.getPlaces(data.bin_op.lhs)) |dp| {
                        try self.checkParentAccessAgainstActive(state, dp, pt, true, false, report_errors);
                    }
                },
                .atomic_rmw => {
                    const ptr = data.pl_op.operand;
                    const lty = air.typeOf(ptr, ip);
                    const pt = if (!isPoisonOrNone(lty) and lty.zigTypeTag(self.zcu) == .pointer) lty.childType(self.zcu) else lty;
                    for (self.getPlaces(ptr)) |dp| {
                        try self.checkParentAccessAgainstActive(state, dp, pt, true, true, report_errors);
                    }
                },
                .cmpxchg_weak, .cmpxchg_strong => {
                    const cx = air.extraData(Air.Cmpxchg, data.ty_pl.payload).data;
                    const lty = air.typeOf(cx.ptr, ip);
                    const pt = if (!isPoisonOrNone(lty) and lty.zigTypeTag(self.zcu) == .pointer) lty.childType(self.zcu) else lty;
                    for (self.getPlaces(cx.ptr)) |dp| {
                        try self.checkParentAccessAgainstActive(state, dp, pt, true, true, report_errors);
                    }
                },

                // Memory reads
                .load, .atomic_load => {
                    const ptr = if (tag == .load) data.ty_op.operand else data.atomic_load.ptr;
                    const res_ty = air.typeOfIndex(inst, ip);
                    const is_atomic_op = (tag == .atomic_load);
                    var tids: []const ThreadId = &.{};
                    var loaded_cond = false;
                    var loaded_places: []const Place = &.{};
                    var loaded_split_pair: ?SplitPair = null;
                    var loaded_nested_sp: []const StoredSplitPair = &.{};
                    var loaded_borrows: []const ThreadBorrow = &.{};
                    var loaded_ns = false;

                    if (bodyTailExitsDirectly(air, body[body_idx + 1 ..])) {
                        try self.checkExitStackEscapes(state, report_errors);
                    }

                    for (self.getPlaces(ptr)) |pp| {
                        try self.checkParentAccessAgainstActive(state, pp, res_ty, false, is_atomic_op, report_errors);
                        if (pp.root == .local_alloc and pp.root.local_alloc < state.slot_threads.len) {
                            const aidx = pp.root.local_alloc;
                            for (state.slot_threads[aidx]) |sb| {
                                if (pp.stepsOverlap(sb.path)) {
                                    tids = try self.mergeThreadIdLists(tids, sb.threads);
                                    if (sb.conditional) loaded_cond = true;
                                }
                            }
                            for (state.slot_split_pairs[aidx]) |ssp| {
                                if (pp.stepsEqual(ssp.path)) {
                                    loaded_split_pair = try self.mergeSplitPairs(loaded_split_pair, ssp.pair);
                                } else if (ssp.path.len > pp.len and pp.isPrefixOf(ssp.path)) {
                                    var remapped_path: Place = .{ .root = ssp.path.root };
                                    for (ssp.path.steps[pp.len..ssp.path.len]) |st| {
                                        remapped_path = remapped_path.pushStep(st);
                                    }
                                    const entry = [1]StoredSplitPair{.{ .path = remapped_path, .pair = ssp.pair }};
                                    const m_nsp = try self.mergeStoredSplitPairs(loaded_nested_sp, &entry);
                                    loaded_nested_sp = m_nsp.items;
                                } else if (isTypedPtrOrSlice(res_ty, self.zcu) and
                                    pp.len == ssp.path.len + 1 and
                                    pp.steps[ssp.path.len] == .field and
                                    ssp.path.isPrefixOf(pp))
                                {
                                    const fidx = pp.steps[ssp.path.len].field;
                                    if (fidx == 0 or fidx == 1) {
                                        loaded_places = try self.mergePlaceLists(
                                            loaded_places,
                                            if (fidx == 0) ssp.pair.left else ssp.pair.right,
                                        );
                                    }
                                }
                            }
                            if (isTypedPtrOrSlice(res_ty, self.zcu)) {
                                if (pp.len == 0) {
                                    loaded_places = try self.mergePlaceLists(loaded_places, state.slot_places[aidx]);
                                }
                                for (state.slot_borrows[aidx]) |sb| {
                                    if (pp.len > 0 and pp.stepsOverlap(sb.path)) {
                                        const single = [1]Place{sb.borrow.place};
                                        loaded_places = try self.mergePlaceLists(loaded_places, &single);
                                    }
                                }
                            } else {
                                if (pp.len == 0) {
                                    loaded_places = try self.mergePlaceLists(loaded_places, state.slot_places[aidx]);
                                }
                                for (state.slot_borrows[aidx]) |sb| {
                                    if (pp.stepsOverlap(sb.path)) {
                                        var tb = sb.borrow;
                                        if (pp.isPrefixOf(sb.path) and sb.path.len > pp.len) {
                                            const rem_len = sb.path.len - pp.len;
                                            for (0..rem_len) |i| {
                                                tb.sub_steps[i] = sb.path.steps[pp.len + i];
                                            }
                                            tb.sub_len = rem_len;
                                        } else {
                                            tb.sub_len = 0;
                                        }
                                        const single = [1]ThreadBorrow{tb};
                                        loaded_borrows = try self.mergeThreadBorrowLists(loaded_borrows, &single);
                                    }
                                }
                            }
                            if (state.slot_non_send_alloc[aidx]) loaded_ns = true;
                        }
                    }

                    try self.setInstThreads(inst, tids);
                    if (loaded_cond) try self.inst_thread_conditional.put(self.arena, inst, true);
                    try self.setInstPlaces(inst, loaded_places);
                    if (loaded_split_pair) |lsp| try self.inst_split_pair.put(self.arena, inst, lsp);
                    if (loaded_nested_sp.len > 0) try self.inst_nested_split_pairs.put(self.arena, inst, loaded_nested_sp);
                    if (loaded_borrows.len > 0) try self.inst_borrows.put(self.arena, inst, loaded_borrows);
                    if (loaded_ns) try self.inst_non_send_alloc.put(self.arena, inst, true);
                },
                .slice_elem_val, .ptr_elem_val => {
                    const base = data.bin_op.lhs;
                    const res_ty = air.typeOfIndex(inst, ip);
                    const idx_opt = getConstU64(self.zcu, data.bin_op.rhs);
                    for (self.getPlaces(base)) |bp| {
                        const elem_place = if (bp.len > 0 and bp.steps[bp.len - 1] == .range and !bp.last_range_is_elem_subarray) blk: {
                            const bs = if (bp.has_pending_offset) bp.pending_elem_offset else bp.steps[bp.len - 1].range.start;
                            break :blk if (bs != null and idx_opt != null)
                                bp.refineOrPushRange(bs.? +| idx_opt.?, bs.? +| idx_opt.? +| 1, false)
                            else
                                bp.refineOrPushRange(null, null, false);
                        } else blk: {
                            const bs: ?u64 = if (bp.has_pending_offset) bp.pending_elem_offset else if (tag == .ptr_elem_val) @as(?u64, 0) else null;
                            break :blk if (bs != null and idx_opt != null)
                                bp.refineOrPushRange(bs.? +| idx_opt.?, bs.? +| idx_opt.? +| 1, false)
                            else
                                bp.refineOrPushRange(null, null, false);
                        };
                        try self.checkParentAccessAgainstActive(state, elem_place, res_ty, false, false, report_errors);
                    }
                },
                .is_null_ptr, .is_non_null_ptr, .is_err_ptr, .is_non_err_ptr => {
                    const ptr = data.un_op;
                    const pty = air.typeOf(ptr, ip);
                    const pt = if (!isPoisonOrNone(pty) and pty.zigTypeTag(self.zcu) == .pointer) pty.childType(self.zcu) else pty;
                    for (self.getPlaces(ptr)) |pp| {
                        try self.checkParentAccessAgainstActive(state, pp, pt, false, false, report_errors);
                    }
                },

                // Function calls (Thread.spawn, Thread.join, Thread.detach, allocator getters, thread wrappers, general calls)
                .call, .call_always_tail, .call_never_tail, .call_never_inline => {
                    const call = air.unwrapCall(inst);
                    const ret_ty = air.typeOfIndex(inst, ip);
                    const kind = classifyThreadCall(self.zcu, air, call.callee, call.args, ret_ty);

                    switch (kind) {
                        .thread_spawn => {
                            const args_ref = call.args[1];
                            const args_ty = air.typeOf(args_ref, ip);

                            if (self.cur_is_zest and report_errors) {
                                // 1. zest.race.non_send
                                if (isNonSendType(args_ty, self.zcu, 0)) |bad_name| {
                                    return ZestCommon.reportError(
                                        self.zcu,
                                        self.anal_unit,
                                        ZestCommon.resolveLoc(self.zcu, self.diagLoc()),
                                        null,
                                        "zest.race.non_send: cannot pass non-Send type '{s}' across thread boundary",
                                        .{bad_name},
                                    );
                                }
                                if (self.isRefNonSendAllocator(state, args_ref, args_ty, 0)) {
                                    return ZestCommon.reportError(
                                        self.zcu,
                                        self.anal_unit,
                                        ZestCommon.resolveLoc(self.zcu, self.diagLoc()),
                                        null,
                                        "zest.race.non_send: cannot pass non-thread-safe std.mem.Allocator across thread boundary",
                                        .{},
                                    );
                                }
                            }

                            const worker_ip = extractSpawnWorkerFunc(self.zcu, call.callee);

                            // 2. Collect borrows from spawn args (respecting worker parameter constness)
                            var new_borrows: std.ArrayList(ThreadBorrow) = .empty;
                            try self.collectSpawnBorrows(state, args_ref, args_ty, worker_ip, &new_borrows);

                            // 4. zest.race.global_mut & lock-guarded struct field encapsulation in spawned worker & transitive callees
                            if (worker_ip) |wip| {
                                var gchecker: ZirGlobalChecker = .{
                                    .checker = self,
                                    .spawn_loc = self.diagLoc(),
                                    .report_errors = self.cur_is_zest and report_errors,
                                };
                                for (new_borrows.items) |nb| {
                                    if (nb.lock_guarded_struct) |lgs_ip| {
                                        if (self.lock_guarded_cache.get(lgs_ip)) |info_opt| {
                                            if (info_opt) |info| {
                                                try gchecker.lock_guarded_structs.put(self.arena, lgs_ip, info);
                                            }
                                        }
                                    }
                                }
                                try gchecker.checkWorker(wip);
                                for (gchecker.read_globals.items) |rg_nav| {
                                    try new_borrows.append(self.arena, .{
                                        .place = .{ .root = .{ .global_nav = rg_nav } },
                                        .is_mut = false,
                                        .is_slice = false,
                                        .is_sync = false,
                                        .is_local_stack = false,
                                        .local_alloc_idx = null,
                                        .borrow_loc = self.diagLoc(),
                                    });
                                }
                            }

                            // 3. zest.race.shared_mut against currently active/borrowing threads
                            try self.checkSpawnBorrowsAgainstActive(state, new_borrows.items, report_errors);

                            // 5. Register active spawned thread handle
                            var has_local = false;
                            var local_decl_loc: ?DbgLoc = null;
                            for (new_borrows.items) |nb| {
                                if (nb.is_local_stack) {
                                    has_local = true;
                                    if (nb.local_alloc_idx) |la| {
                                        if (la < self.allocs.items.len) {
                                            local_decl_loc = self.allocs.items[la].decl_loc;
                                        }
                                    }
                                    break;
                                }
                            }
                            const tid = try self.allocThreadIdForSpawn(inst, .{
                                .spawn_loc = self.diagLoc(),
                                .borrows = new_borrows.items,
                                .has_local_stack_borrow = has_local,
                                .local_decl_loc = local_decl_loc,
                            });
                            while (state.threads.items.len <= tid) {
                                try state.threads.append(self.arena, .{});
                            }
                            state.threads.items[tid] = .{ .active = true, .borrowing = true };
                            const single_tid = try self.arena.alloc(ThreadId, 1);
                            single_tid[0] = tid;
                            try self.setInstThreads(inst, single_tid);
                            try self.inst_spawn_call.put(self.arena, inst, tid);
                        },
                        .thread_join => {
                            const tids = try self.collectThreadsFromRef(state, call.args[0]);
                            if (tids.len == 1) {
                                deactivateThread(state, tids[0], true);
                            }
                        },
                        .thread_detach => {
                            const tids = try self.collectThreadsFromRef(state, call.args[0]);
                            for (tids) |tid| {
                                if (self.cur_is_zest and report_errors and tid < state.threads.items.len and state.threads.items[tid].active) {
                                    const meta = self.thread_metas.items[tid];
                                    if (meta.has_local_stack_borrow) {
                                        const note: ?Note = .{
                                            .src_loc = ZestCommon.resolveLoc(self.zcu, meta.spawn_loc),
                                            .msg = "spawned thread borrows local stack variable here",
                                        };
                                        return ZestCommon.reportError(
                                            self.zcu,
                                            self.anal_unit,
                                            ZestCommon.resolveLoc(self.zcu, self.diagLoc()),
                                            note,
                                            "zest.race.stack_escape: cannot detach thread holding pointer to local stack variable",
                                            .{},
                                        );
                                    }
                                }
                                // Detached thread can no longer be joined, but still borrows concurrently.
                                deactivateThread(state, tid, false);
                            }
                        },
                        .none => {
                            const alloc_kind = classifyAllocGetter(self.zcu, call.callee, ret_ty);
                            if (alloc_kind == .non_send) {
                                try self.inst_non_send_alloc.put(self.arena, inst, true);
                            }

                            const unwrapped_ret = unwrapOptAndErr(ret_ty, self.zcu);
                            if (isThreadType(unwrapped_ret, self.zcu)) {
                                // Wrapper function returning std.Thread / !std.Thread / ?std.Thread
                                var wrap_borrows: std.ArrayList(ThreadBorrow) = .empty;
                                for (call.args) |arg| {
                                    try self.collectBorrowsFromRef(state, arg, air.typeOf(arg, ip), null, &wrap_borrows, 0);
                                }
                                try self.checkSpawnBorrowsAgainstActive(state, wrap_borrows.items, report_errors);
                                var has_local = false;
                                var local_decl_loc: ?DbgLoc = null;
                                for (wrap_borrows.items) |wb| {
                                    if (wb.is_local_stack) {
                                        has_local = true;
                                        if (wb.local_alloc_idx) |la| {
                                            if (la < self.allocs.items.len) local_decl_loc = self.allocs.items[la].decl_loc;
                                        }
                                        break;
                                    }
                                }
                                const tid = try self.allocThreadIdForSpawn(inst, .{
                                    .spawn_loc = self.diagLoc(),
                                    .borrows = wrap_borrows.items,
                                    .has_local_stack_borrow = has_local,
                                    .local_decl_loc = local_decl_loc,
                                });
                                while (state.threads.items.len <= tid) {
                                    try state.threads.append(self.arena, .{});
                                }
                                state.threads.items[tid] = .{ .active = true, .borrowing = true };
                                const single_tid = try self.arena.alloc(ThreadId, 1);
                                single_tid[0] = tid;
                                try self.setInstThreads(inst, single_tid);
                                try self.inst_spawn_call.put(self.arena, inst, tid);
                            } else if (isZestSplitAt(self.zcu, call.callee) and call.args.len >= 1) {
                                const slice_arg = call.args[0];
                                const slice_ty = air.typeOf(slice_arg, ip);
                                const is_mut = isMutablePtrOrSlice(slice_ty, self.zcu);
                                const u_slice = unwrapOptAndErr(slice_ty, self.zcu);
                                const elem_sync = if (!isPoisonOrNone(u_slice) and u_slice.zigTypeTag(self.zcu) == .pointer)
                                    isSynchronizedType(u_slice.childType(self.zcu), self.zcu, 0)
                                else
                                    false;
                                const base_places = self.getPlaces(slice_arg);
                                var left_list: std.ArrayList(Place) = .empty;
                                var right_list: std.ArrayList(Place) = .empty;
                                const mid_const = if (call.args.len >= 2) getConstU64(self.zcu, call.args[1]) else null;
                                const fallback = [1]Place{.{ .root = .{ .call_buf = inst } }};
                                const srcs = if (base_places.len > 0) base_places else &fallback;
                                for (srcs) |bp| {
                                    var left_p = bp;
                                    var right_p = bp;
                                    if (mid_const) |mid_val| {
                                        if (bp.len > 0 and bp.steps[bp.len - 1] == .range and !bp.last_range_is_elem_subarray) {
                                            const sr = bp.steps[bp.len - 1].range;
                                            if (sr.start) |bs| {
                                                const split_pt = if (sr.end) |be| @min(be, bs +| mid_val) else bs +| mid_val;
                                                left_p = bp.refineOrPushRange(bs, split_pt, false);
                                                right_p = bp.refineOrPushRange(split_pt, sr.end, false);
                                            }
                                        }
                                    }
                                    left_p = left_p.pushStep(.{ .split = .{ .call_inst = inst, .side = 0, .epoch = self.cur_split_epoch } });
                                    right_p = right_p.pushStep(.{ .split = .{ .call_inst = inst, .side = 1, .epoch = self.cur_split_epoch } });
                                    try left_list.append(self.arena, left_p);
                                    try right_list.append(self.arena, right_p);
                                }
                                const sp: SplitPair = .{
                                    .left = left_list.items,
                                    .right = right_list.items,
                                    .is_mut = is_mut,
                                    .is_sync = elem_sync,
                                };
                                try self.inst_split_pair.put(self.arena, inst, sp);
                                var sp_borrows: std.ArrayList(ThreadBorrow) = .empty;
                                try self.appendSplitPairBorrows(sp, &sp_borrows);
                                if (sp_borrows.items.len > 0) {
                                    try self.inst_borrows.put(self.arena, inst, sp_borrows.items);
                                }
                            } else {
                                const out_slice_kind = classifyOutSliceCall(self.zcu, air, call.callee, call.args, ret_ty);
                                const pool_kind = classifyPoolCall(self.zcu, air, call.callee, call.args);
                                const ba_kind = ZestCommon.classifyBoundedArrayCall(self.zcu, air, call.callee, call.args);
                                if (out_slice_kind == .init) {
                                    const buf_arg = call.args[0];
                                    const buf_places = self.getPlaces(buf_arg);
                                    try self.setInstPlaces(inst, buf_places);
                                    var init_borrows: std.ArrayList(ThreadBorrow) = .empty;
                                    try self.collectBorrowsFromRef(state, buf_arg, air.typeOf(buf_arg, ip), null, &init_borrows, 0);
                                    if (init_borrows.items.len > 0) {
                                        try self.inst_borrows.put(self.arena, inst, init_borrows.items);
                                    }
                                } else if (out_slice_kind == .written or out_slice_kind == .written_mut) {
                                    const recv = call.args[0];
                                    var backing_places: []const Place = &.{};
                                    for (self.getPlaces(recv)) |pp| {
                                        if (self.inZestContext() and report_errors) {
                                            const rty = air.typeOf(recv, ip);
                                            const pt = if (!isPoisonOrNone(rty) and rty.zigTypeTag(self.zcu) == .pointer) rty.childType(self.zcu) else rty;
                                            try self.checkParentAccessAgainstActive(state, pp, pt, false, false, report_errors);
                                        }
                                        if (pp.root == .local_alloc and pp.root.local_alloc < state.slot_places.len) {
                                            const aidx = pp.root.local_alloc;
                                            if (pp.len == 0) {
                                                backing_places = try self.mergePlaceLists(backing_places, state.slot_places[aidx]);
                                            }
                                            for (state.slot_borrows[aidx]) |sb| {
                                                if (pp.stepsOverlap(sb.path)) {
                                                    const single = [1]Place{sb.borrow.place};
                                                    backing_places = try self.mergePlaceLists(backing_places, &single);
                                                }
                                            }
                                        }
                                    }
                                    if (backing_places.len > 0) {
                                        try self.setInstPlaces(inst, backing_places);
                                    } else {
                                        try self.setInstPlace(inst, .{ .root = .{ .call_buf = inst } });
                                    }
                                } else if (pool_kind != .none or ba_kind == .slice or ba_kind == .const_slice) {
                                    const recv = call.args[0];
                                    const recv_ps = self.getPlaces(recv);
                                    const is_mut = if (pool_kind != .none) (pool_kind == .get_mut) else (ba_kind == .slice);
                                    if (self.inZestContext() and report_errors) {
                                        for (recv_ps) |pp| {
                                            try self.checkParentAccessWithSync(state, pp, false, is_mut, false, report_errors);
                                        }
                                    }
                                    if (recv_ps.len > 0) {
                                        try self.setInstPlaces(inst, recv_ps);
                                    } else {
                                        try self.setInstPlace(inst, .{ .root = .{ .call_buf = inst } });
                                    }
                                } else if (ba_kind == .get or ba_kind == .pop or ba_kind == .ordered_remove or ba_kind == .swap_remove) {
                                    const recv = call.args[0];
                                    const recv_ps = self.getPlaces(recv);
                                    const is_mut = (ba_kind != .get);
                                    if (self.inZestContext() and report_errors) {
                                        for (recv_ps) |pp| {
                                            try self.checkParentAccessWithSync(state, pp, false, is_mut, false, report_errors);
                                        }
                                    }
                                    if (typeCanContainPtrOrSlice(ret_ty, self.zcu, 0)) {
                                        var elem_places: []const Place = &.{};
                                        var elem_borrows: []const ThreadBorrow = &.{};
                                        for (recv_ps) |pp| {
                                            if (pp.root == .local_alloc and pp.root.local_alloc < state.slot_borrows.len) {
                                                for (state.slot_borrows[pp.root.local_alloc]) |sb| {
                                                    if (pp.stepsOverlap(sb.path)) {
                                                        const single_p = [1]Place{sb.borrow.place};
                                                        elem_places = try self.mergePlaceLists(elem_places, &single_p);
                                                        const single_b = [1]ThreadBorrow{sb.borrow};
                                                        elem_borrows = try self.mergeThreadBorrowLists(elem_borrows, &single_b);
                                                    }
                                                }
                                            }
                                        }
                                        if (elem_places.len > 0) {
                                            try self.setInstPlaces(inst, elem_places);
                                        } else {
                                            try self.setInstPlace(inst, .{ .root = .{ .call_buf = inst } });
                                        }
                                        if (elem_borrows.len > 0) {
                                            try self.inst_borrows.put(self.arena, inst, elem_borrows);
                                        }
                                    }
                                } else if (ba_kind == .append or ba_kind == .append_assume_capacity or ba_kind == .append_slice or ba_kind == .set) {
                                    const recv = call.args[0];
                                    const recv_ps = self.getPlaces(recv);
                                    if (self.inZestContext() and report_errors) {
                                        for (recv_ps) |pp| {
                                            try self.checkParentAccessWithSync(state, pp, false, true, false, report_errors);
                                        }
                                        for (call.args[1..]) |arg| {
                                            var arg_borrows: std.ArrayList(ThreadBorrow) = .empty;
                                            try self.collectBorrowsFromRef(state, arg, air.typeOf(arg, ip), null, &arg_borrows, 0);
                                            for (arg_borrows.items) |ab| {
                                                const target_sync = if (ab.lock_guarded_struct != null) false else ab.is_sync;
                                                try self.checkParentAccessWithSync(state, ab.place, target_sync, ab.is_mut, false, report_errors);
                                            }
                                        }
                                    }
                                    const elem_arg_opt: ?Air.Inst.Ref = if (ba_kind == .set)
                                        (if (call.args.len >= 3) call.args[2] else null)
                                    else
                                        (if (call.args.len >= 2) call.args[1] else null);
                                    if (elem_arg_opt) |elem_arg| {
                                        var elem_borrows: std.ArrayList(ThreadBorrow) = .empty;
                                        const elem_ty = air.typeOf(elem_arg, ip);
                                        if (ba_kind == .append_slice) {
                                            const u_elem = unwrapOptAndErr(elem_ty, self.zcu);
                                            const child_has_ptr = !isPoisonOrNone(u_elem) and
                                                u_elem.isSlice(self.zcu) and
                                                typeCanContainPtrOrSlice(u_elem.childType(self.zcu), self.zcu, 0);
                                            if (child_has_ptr) {
                                                for (self.getPlaces(elem_arg)) |ep| {
                                                    if (ep.root == .local_alloc and ep.root.local_alloc < state.slot_borrows.len) {
                                                        for (state.slot_borrows[ep.root.local_alloc]) |sb| {
                                                            if (ep.stepsOverlap(sb.path)) {
                                                                try elem_borrows.append(self.arena, sb.borrow);
                                                            }
                                                        }
                                                    }
                                                }
                                                if (elem_arg.toIndex()) |ei| {
                                                    if (self.inst_borrows.get(ei)) |ibs| {
                                                        try elem_borrows.appendSlice(self.arena, ibs);
                                                    }
                                                }
                                            }
                                        } else {
                                            try self.collectBorrowsFromRef(state, elem_arg, elem_ty, null, &elem_borrows, 0);
                                        }
                                        if (elem_borrows.items.len > 0) {
                                            for (recv_ps) |pp| {
                                                if (pp.root == .local_alloc and pp.root.local_alloc < state.slot_borrows.len) {
                                                    const aidx = pp.root.local_alloc;
                                                    var new_entries: std.ArrayList(StoredBorrow) = .empty;
                                                    for (elem_borrows.items) |eb| {
                                                        var clean_eb = eb;
                                                        clean_eb.sub_len = 0;
                                                        try new_entries.append(self.arena, .{ .path = pp, .borrow = clean_eb });
                                                    }
                                                    state.slot_borrows[aidx] = (try self.mergeStoredBorrows(state.slot_borrows[aidx], new_entries.items)).items;
                                                }
                                            }
                                        }
                                    }
                                } else if (ba_kind == .clear) {
                                    const recv_ps = self.getPlaces(call.args[0]);
                                    if (self.inZestContext() and report_errors) {
                                        for (recv_ps) |pp| {
                                            try self.checkParentAccessWithSync(state, pp, false, true, false, report_errors);
                                        }
                                    }
                                    if (recv_ps.len == 1 and recv_ps[0].root == .local_alloc and recv_ps[0].len == 0 and
                                        recv_ps[0].root.local_alloc < state.slot_borrows.len)
                                    {
                                        state.slot_borrows[recv_ps[0].root.local_alloc] = &.{};
                                    }
                                } else {
                                    if (isTypedPtrOrSlice(unwrapped_ret, self.zcu)) {
                                        // Heap allocation or pointer/slice returned from helper: assign call_buf Place
                                        try self.setInstPlace(inst, .{ .root = .{ .call_buf = inst } });
                                    } else if (typeCanContainPtrOrSlice(ret_ty, self.zcu, 0)) {
                                        // Non-splitAt call returning a composite containing pointers/slices:
                                        // preserve argument borrows (or fallback call_buf) across agg_field_val / load / spawn.
                                        const ret_has_mut = typeHasMutablePtr(self.zcu, unwrapped_ret, 0);
                                        var ret_borrows: []const ThreadBorrow = &.{};
                                        for (call.args) |arg| {
                                            const arg_ty = air.typeOf(arg, ip);
                                            if (isMemAllocatorType(unwrapOptAndErr(arg_ty, self.zcu), self.zcu)) continue;
                                            var arg_borrows: std.ArrayList(ThreadBorrow) = .empty;
                                            try self.collectBorrowsFromRef(state, arg, arg_ty, null, &arg_borrows, 0);
                                            for (arg_borrows.items) |ab| {
                                                var ob = ab;
                                                ob.sub_len = 0;
                                                ob.is_opaque_composite = true;
                                                ob.is_mut = ob.is_mut or ret_has_mut;
                                                const single = [1]ThreadBorrow{ob};
                                                ret_borrows = try self.mergeThreadBorrowLists(ret_borrows, &single);
                                            }
                                        }
                                        if (ret_borrows.len == 0) {
                                            const fallback = [1]ThreadBorrow{.{
                                                .place = .{ .root = .{ .call_buf = inst } },
                                                .is_mut = ret_has_mut,
                                                .is_slice = true,
                                                .is_sync = false,
                                                .is_local_stack = false,
                                                .local_alloc_idx = null,
                                                .borrow_loc = self.diagLoc(),
                                                .is_opaque_composite = true,
                                            }};
                                            ret_borrows = try self.mergeThreadBorrowLists(ret_borrows, &fallback);
                                        }
                                        try self.inst_borrows.put(self.arena, inst, ret_borrows);
                                    }

                                    if (self.inZestContext() and report_errors) {
                                        const c_ns = calleeNamespace(self.zcu, call.callee);
                                        const c_name = calleeMethodName(self.zcu, call.callee);
                                        for (call.args) |arg| {
                                            const arg_ty = air.typeOf(arg, ip);
                                            var arg_borrows: std.ArrayList(ThreadBorrow) = .empty;
                                            try self.collectBorrowsFromRef(state, arg, arg_ty, null, &arg_borrows, 0);
                                            for (arg_borrows.items) |ab| {
                                                const sync_kind: SyncAccessKind = if (ab.lock_guarded_struct) |lgs_ip| blk: {
                                                    const info_opt = self.lock_guarded_cache.get(lgs_ip) orelse null;
                                                    if (info_opt) |info| {
                                                        const in_ns = c_ns != null and c_ns.? == info.namespace;
                                                        const is_spin_helper = if (c_name) |mn| info.isSpinlockHelperName(mn) else false;
                                                        if (in_ns and !is_spin_helper) break :blk .verified_lgs_method;
                                                    }
                                                    break :blk .none;
                                                } else if (ab.is_sync) .sync_type else .none;
                                                try self.checkParentAccessWithSyncKind(state, ab.place, sync_kind, ab.is_mut, false, report_errors);
                                            }
                                        }
                                    }
                                }
                            }
                        },
                    }
                },

                // Function exits
                .ret, .ret_safe => {
                    const ret_ty = air.typeOf(data.un_op, ip);
                    if (isThreadType(unwrapOptAndErr(ret_ty, self.zcu), self.zcu)) {
                        // Returning a Thread handle transfers handle responsibility to caller; still reject local stack refs!
                        const ret_tids = try self.collectThreadsFromRef(state, data.un_op);
                        if (ret_tids.len == 1 and !self.isRefThreadsConditional(state, data.un_op)) {
                            const tid = ret_tids[0];
                            if (tid < self.thread_metas.items.len and !self.thread_metas.items[tid].has_local_stack_borrow) {
                                deactivateThread(state, tid, true);
                            }
                        }
                    }
                    try self.checkExitStackEscapes(state, report_errors);
                    return .terminated;
                },
                .ret_load => {
                    const ptr = data.un_op;
                    const pty = air.typeOf(ptr, ip);
                    const pt = if (!isPoisonOrNone(pty) and pty.zigTypeTag(self.zcu) == .pointer) pty.childType(self.zcu) else pty;
                    try self.checkExitStackEscapes(state, report_errors);
                    for (self.getPlaces(ptr)) |pp| {
                        try self.checkParentAccessAgainstActive(state, pp, pt, false, false, report_errors);
                    }
                    if (isThreadType(unwrapOptAndErr(pt, self.zcu), self.zcu)) {
                        const ret_tids = try self.collectThreadsFromRef(state, ptr);
                        if (ret_tids.len == 1 and !self.isRefThreadsConditional(state, ptr)) {
                            const tid = ret_tids[0];
                            if (tid < self.thread_metas.items.len and !self.thread_metas.items[tid].has_local_stack_borrow) {
                                deactivateThread(state, tid, true);
                            }
                        }
                    }
                    return .terminated;
                },

                // Control flow
                .block => {
                    const blk = air.unwrapBlock(inst);
                    try self.block_joins.put(self.arena, inst, null);
                    try self.block_res_places.put(self.arena, inst, &.{});
                    try self.block_res_split_pair.put(self.arena, inst, null);
                    try self.block_res_nested_split_pairs.put(self.arena, inst, &.{});
                    try self.block_res_threads.put(self.arena, inst, &.{});
                    try self.block_res_thread_conditional.put(self.arena, inst, false);
                    try self.block_res_non_send_alloc.put(self.arena, inst, false);
                    try self.block_res_agg_elems.put(self.arena, inst, &.{});
                    try self.block_res_borrows.put(self.arena, inst, &.{});

                    _ = try self.analyzeBody(blk.body, state, report_errors);

                    const res_places = if (self.block_res_places.fetchRemove(inst)) |kv| kv.value else &.{};
                    const res_split = if (self.block_res_split_pair.fetchRemove(inst)) |kv| kv.value else null;
                    const res_nested_sp = if (self.block_res_nested_split_pairs.fetchRemove(inst)) |kv| kv.value else &.{};
                    const res_threads = if (self.block_res_threads.fetchRemove(inst)) |kv| kv.value else &.{};
                    const res_thread_cond = if (self.block_res_thread_conditional.fetchRemove(inst)) |kv| kv.value else false;
                    const res_ns = if (self.block_res_non_send_alloc.fetchRemove(inst)) |kv| kv.value else false;
                    const res_agg = if (self.block_res_agg_elems.fetchRemove(inst)) |kv| kv.value else &.{};
                    const res_borrows = if (self.block_res_borrows.fetchRemove(inst)) |kv| kv.value else &.{};
                    const join_opt = if (self.block_joins.fetchRemove(inst)) |kv| kv.value else null;
                    if (join_opt) |join_state| {
                        state.* = join_state;
                        try self.setInstPlaces(inst, res_places);
                        if (res_split) |rsp| try self.inst_split_pair.put(self.arena, inst, rsp);
                        if (res_nested_sp.len > 0) try self.inst_nested_split_pairs.put(self.arena, inst, res_nested_sp);
                        try self.setInstThreads(inst, res_threads);
                        if (res_thread_cond) try self.inst_thread_conditional.put(self.arena, inst, true);
                        if (res_ns) try self.inst_non_send_alloc.put(self.arena, inst, true);
                        if (res_agg.len > 0) try self.inst_agg_elems.put(self.arena, inst, res_agg);
                        if (res_borrows.len > 0) try self.inst_borrows.put(self.arena, inst, res_borrows);
                    } else {
                        return .terminated;
                    }
                },
                .dbg_inline_block => {
                    const dbg_blk = air.unwrapDbgBlock(inst);
                    const saved_nav = self.cur_nav;
                    const saved_dbg = self.cur_dbg;
                    const saved_is_zest = self.cur_is_zest;
                    const saved_zest_loc = self.zest_call_loc;
                    const saved_lgs_inline_ns = self.cur_lgs_inline_ns;
                    const inline_nav = self.zcu.funcInfo(dbg_blk.func).owner_nav;
                    const inline_is_zest = self.zcu.fileByIndex(self.zcu.navFileScopeIndex(inline_nav)).isZest();
                    if (saved_is_zest and !inline_is_zest) {
                        self.zest_call_loc = self.currentLoc();
                    }
                    if (funcNamespace(self.zcu, dbg_blk.func)) |inline_ns| {
                        const inline_name = ip.getNav(inline_nav).name.toSlice(ip);
                        var it = self.lock_guarded_cache.valueIterator();
                        while (it.next()) |info_opt_ptr| {
                            if (info_opt_ptr.*) |info| {
                                if (inline_ns == info.namespace and !info.isSpinlockHelperName(inline_name)) {
                                    self.cur_lgs_inline_ns = info.namespace;
                                    break;
                                }
                            }
                        }
                    }
                    self.cur_nav = inline_nav;
                    self.cur_dbg = null;
                    self.cur_is_zest = inline_is_zest;
                    defer {
                        self.cur_nav = saved_nav;
                        self.cur_dbg = saved_dbg;
                        self.cur_is_zest = saved_is_zest;
                        self.zest_call_loc = saved_zest_loc;
                        self.cur_lgs_inline_ns = saved_lgs_inline_ns;
                    }

                    try self.block_joins.put(self.arena, inst, null);
                    try self.block_res_places.put(self.arena, inst, &.{});
                    try self.block_res_split_pair.put(self.arena, inst, null);
                    try self.block_res_nested_split_pairs.put(self.arena, inst, &.{});
                    try self.block_res_threads.put(self.arena, inst, &.{});
                    try self.block_res_thread_conditional.put(self.arena, inst, false);
                    try self.block_res_non_send_alloc.put(self.arena, inst, false);
                    try self.block_res_agg_elems.put(self.arena, inst, &.{});
                    try self.block_res_borrows.put(self.arena, inst, &.{});

                    const exit = try self.analyzeBody(dbg_blk.body, state, report_errors);

                    const res_places = if (self.block_res_places.fetchRemove(inst)) |kv| kv.value else &.{};
                    const res_split = if (self.block_res_split_pair.fetchRemove(inst)) |kv| kv.value else null;
                    const res_nested_sp = if (self.block_res_nested_split_pairs.fetchRemove(inst)) |kv| kv.value else &.{};
                    const res_threads = if (self.block_res_threads.fetchRemove(inst)) |kv| kv.value else &.{};
                    const res_thread_cond = if (self.block_res_thread_conditional.fetchRemove(inst)) |kv| kv.value else false;
                    const res_ns = if (self.block_res_non_send_alloc.fetchRemove(inst)) |kv| kv.value else false;
                    const res_agg = if (self.block_res_agg_elems.fetchRemove(inst)) |kv| kv.value else &.{};
                    const res_borrows = if (self.block_res_borrows.fetchRemove(inst)) |kv| kv.value else &.{};
                    const join_opt = if (self.block_joins.fetchRemove(inst)) |kv| kv.value else null;
                    if (join_opt) |join_state| {
                        state.* = join_state;
                        try self.setInstPlaces(inst, res_places);
                        if (res_split) |rsp| try self.inst_split_pair.put(self.arena, inst, rsp);
                        if (res_nested_sp.len > 0) try self.inst_nested_split_pairs.put(self.arena, inst, res_nested_sp);
                        try self.setInstThreads(inst, res_threads);
                        if (res_thread_cond) try self.inst_thread_conditional.put(self.arena, inst, true);
                        if (res_ns) try self.inst_non_send_alloc.put(self.arena, inst, true);
                        if (res_agg.len > 0) try self.inst_agg_elems.put(self.arena, inst, res_agg);
                        if (res_borrows.len > 0) try self.inst_borrows.put(self.arena, inst, res_borrows);
                    } else if (exit == .terminated) {
                        return .terminated;
                    }
                },
                .@"try", .try_cold => {
                    const tr = air.unwrapTry(inst);
                    try self.setInstThreads(inst, self.getInstThreads(tr.error_union));
                    try self.setInstPlaces(inst, self.getPlaces(tr.error_union));
                    if (tr.error_union.toIndex()) |eui| {
                        if (self.inst_thread_conditional.get(eui) orelse false) try self.inst_thread_conditional.put(self.arena, inst, true);
                        if (self.inst_non_send_alloc.get(eui)) |ns| try self.inst_non_send_alloc.put(self.arena, inst, ns);
                        if (self.inst_agg_elems.get(eui)) |elems| try self.inst_agg_elems.put(self.arena, inst, elems);
                        if (self.inst_borrows.get(eui)) |ibs| try self.inst_borrows.put(self.arena, inst, ibs);
                        if (self.inst_split_pair.get(eui)) |sp| try self.inst_split_pair.put(self.arena, inst, sp);
                        if (self.inst_nested_split_pairs.get(eui)) |nsps| try self.inst_nested_split_pairs.put(self.arena, inst, nsps);
                    }

                    var err_state = try self.cloneState(state);
                    const spawn_tid = if (tr.error_union.toIndex()) |eui| self.inst_spawn_call.get(eui) else null;
                    if (spawn_tid) |tid| {
                        deactivateThread(&err_state, tid, true);
                    }
                    const saved_dbg = self.cur_dbg;
                    _ = try self.analyzeBody(tr.else_body, &err_state, report_errors);
                    self.cur_dbg = saved_dbg;
                },
                .try_ptr, .try_ptr_cold => {
                    const tp = air.unwrapTryPtr(inst);
                    const pty = air.typeOf(tp.error_union_ptr, ip);
                    const pt = if (!isPoisonOrNone(pty) and pty.zigTypeTag(self.zcu) == .pointer) pty.childType(self.zcu) else pty;
                    for (self.getPlaces(tp.error_union_ptr)) |pp| {
                        try self.checkParentAccessAgainstActive(state, pp, pt, false, false, report_errors);
                    }
                    try self.setInstPlaces(inst, self.getPlaces(tp.error_union_ptr));
                    var err_state = try self.cloneState(state);
                    const saved_dbg = self.cur_dbg;
                    _ = try self.analyzeBody(tp.else_body, &err_state, report_errors);
                    self.cur_dbg = saved_dbg;
                },
                .cond_br => {
                    const cb = air.unwrapCondBr(inst);
                    const saved_dbg = self.cur_dbg;
                    var then_state = try self.cloneState(state);
                    if (try self.identifyInactiveBranchThreads(state, cb.condition)) |info| {
                        for (info.tids) |tid| {
                            if (info.inactive_is_then) {
                                deactivateThread(&then_state, tid, true);
                            } else {
                                deactivateThread(state, tid, true);
                            }
                        }
                    }
                    _ = try self.analyzeBody(cb.then_body, &then_state, report_errors);
                    self.cur_dbg = saved_dbg;
                    _ = try self.analyzeBody(cb.else_body, state, report_errors);
                    return .terminated;
                },
                .switch_br => {
                    const sw = air.unwrapSwitch(inst);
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
                    var header_state = try self.cloneState(state);
                    const saved_joins = try self.saveBlockJoins();
                    const saved_dbg = self.cur_dbg;
                    const saved_epoch = self.cur_split_epoch;
                    defer self.cur_split_epoch = saved_epoch;

                    const max_iters: usize = 6;
                    var iter: usize = 0;
                    while (iter < max_iters) : (iter += 1) {
                        self.cur_split_epoch = saved_epoch *% 4 +% (if (iter == 0) @as(u64, 1) else 2);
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
                        const repeat_opt = if (self.loop_repeats.fetchRemove(inst)) |kv| kv.value else null;
                        if (repeat_opt) |repeat_state| {
                            if (!(try self.joinStateInto(&header_state, &repeat_state))) break;
                        } else break;
                    }

                    self.cur_split_epoch = saved_epoch *% 4 +% 3;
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
                .unreach, .trap => return .terminated,
                else => {},
            }
        }
        return .fallthrough;
    }
};

/// Runs Zest Pass 4 static data-race analysis on a single function's AIR.
pub fn checkFunc(
    zcu: *Zcu,
    func_index: InternPool.Index,
    air: *const Air,
    anal_unit: InternPool.AnalUnit,
) Zcu.SemaError!void {
    if (zcu.failed_analysis.contains(anal_unit)) return;

    const owner_nav = zcu.funcInfo(func_index).owner_nav;
    const file_idx = zcu.navFileScopeIndex(owner_nav);
    const file = zcu.fileByIndex(file_idx);
    if (!file.isZest()) return;

    var arena_impl: std.heap.ArenaAllocator = .init(zcu.gpa);
    defer arena_impl.deinit();

    var checker: Checker = .{
        .arena = arena_impl.allocator(),
        .zcu = zcu,
        .air = air,
        .anal_unit = anal_unit,
        .cur_nav = owner_nav,
        .cur_is_zest = true,
        .main_mod = file.mod,
    };
    try checker.prePass();
    var state = try checker.initState();
    _ = try checker.analyzeBody(air.getMainBody(), &state, true);
}
