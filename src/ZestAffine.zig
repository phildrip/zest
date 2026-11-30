//! Zest Pass 3: Affine ownership (~Copyable) — compile-time UAF, double-free, and leak checking over AIR.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Air = @import("Air.zig");
const InternPool = @import("InternPool.zig");
const Type = @import("Type.zig");
const Value = @import("Value.zig");
const Zcu = @import("Zcu.zig");
const ZestCheck = @import("ZestCheck.zig");
const DbgLoc = ZestCheck.DbgLoc;
const Note = ZestCheck.Note;

const ResId = u32;

const ResKind = enum {
    heap_alloc,
    array_list,
    arena,
};

const ResInfo = struct {
    kind: ResKind,
    alloc_loc: ?DbgLoc,
    var_name: ?[:0]const u8 = null,
    is_arena_backed: bool = false,
    owner_is_zest: bool = true,
    from_optional_call: bool = false,
};

const ResState = packed struct {
    unalloc: bool = false,
    alive: bool = false,
    freed: bool = false,
    transferred: bool = false,

    fn join(a: ResState, b: ResState) ResState {
        return .{
            .unalloc = a.unalloc or b.unalloc,
            .alive = a.alive or b.alive,
            .freed = a.freed or b.freed,
            .transferred = a.transferred or b.transferred,
        };
    }

    fn intersect(a: ResState, b: ResState) ResState {
        return .{
            .unalloc = a.unalloc and b.unalloc,
            .alive = a.alive and b.alive,
            .freed = a.freed and b.freed,
            .transferred = a.transferred and b.transferred,
        };
    }

    fn eql(a: ResState, b: ResState) bool {
        return a.unalloc == b.unalloc and
            a.alive == b.alive and
            a.freed == b.freed and
            a.transferred == b.transferred;
    }

    fn isEmpty(s: ResState) bool {
        return !s.unalloc and !s.alive and !s.freed and !s.transferred;
    }
};

const ResEntry = struct {
    state: ResState,
    alloc_loc: ?DbgLoc = null,
    free_loc: ?DbgLoc = null,
    free_epoch: u32 = 0,
    pending: bool = false,
};

const FieldPath = struct {
    indices: [8]u32 = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
    len: u8 = 0,
    truncated: bool = false,

    fn push(self: FieldPath, idx: u32) FieldPath {
        var next = self;
        if (next.len < next.indices.len) {
            next.indices[next.len] = idx;
            next.len += 1;
        } else {
            next.truncated = true;
        }
        return next;
    }

    fn eql(a: FieldPath, b: FieldPath) bool {
        if (a.len != b.len or a.truncated != b.truncated) return false;
        for (0..a.len) |i| {
            if (a.indices[i] != b.indices[i]) return false;
        }
        return true;
    }

    fn overlap(a: FieldPath, b: FieldPath) bool {
        const common = @min(a.len, b.len);
        for (0..common) |i| {
            if (a.indices[i] != b.indices[i]) return false;
        }
        return true;
    }

    fn isStrictPrefix(prefix: FieldPath, full: FieldPath) bool {
        if (prefix.truncated or prefix.len >= full.len) return false;
        for (0..prefix.len) |i| {
            if (prefix.indices[i] != full.indices[i]) return false;
        }
        return true;
    }

    fn stripPrefix(full: FieldPath, prefix_len: u8) FieldPath {
        var out: FieldPath = .{};
        if (prefix_len >= full.len) return out;
        const rem = full.len - prefix_len;
        for (0..rem) |i| {
            out.indices[i] = full.indices[prefix_len + i];
        }
        out.len = rem;
        out.truncated = full.truncated;
        return out;
    }
};

const SlotBinding = struct {
    path: FieldPath = .{},
    res_id: ResId,
    state: ResState,
    free_loc: ?DbgLoc = null,
    is_borrowed_view: bool = false,
    is_conditional: bool = false,
};

const EmbeddedContainer = struct {
    path: FieldPath,
    res_id: ResId,
    kind: ResKind,
};

const AllocSlotMeta = struct {
    inst: Air.Inst.Index,
    is_ret_ptr: bool,
    container_kind: ?ResKind,
    container_res: ?ResId,
    embedded_containers: []const EmbeddedContainer = &.{},
    var_name: ?[:0]const u8 = null,
    decl_loc: ?DbgLoc = null,
};

const ResRef = struct {
    res_id: ResId,
    from_slot: ?u32 = null,
    slot_path: ?FieldPath = null,
    is_borrowed_view: bool = false,
    is_conditional: bool = false,
    epoch_at_load: u32 = 0,
    has_epoch: bool = false,
};

const PtrOrigin = union(enum) {
    slot: struct {
        alloc_idx: u32,
        path: FieldPath,
        is_container_field: bool,
        is_slice_meta: bool,
    },
    heap: struct {
        refs: []const ResRef,
        path: FieldPath,
    },
    arg_or_global: void,
};

const PendingKind = enum {
    alloc_res,
    realloc_res,
    container_alloc,
    container_mut,
    to_owned_slice,
};

const PendingCall = struct {
    res_id: ?ResId,
    consumed: []const ResRef,
    kind: PendingKind,
    loc: DbgLoc,
    is_arena_backed: bool = false,
};

const CallResPair = struct {
    cur: ResId,
    prev: ResId,
};

const AnalysisState = struct {
    res: []ResEntry,
    slots: [][]const SlotBinding,
    heap_fields: [][]const SlotBinding,
    slot_arena_paths: [][]const FieldPath,
    slot_ptrs: []?PtrOrigin,
};

const ExitKind = enum {
    terminated,
    fallthrough,
};

const DbgPos = struct {
    line: u32,
    column: u32,
};

const CalleeMethod = enum {
    allocator_alloc,
    allocator_realloc,
    allocator_free,
    arena_init,
    arena_allocator,
    arena_deinit,
    arena_reset,
    list_init_managed,
    list_init_capacity,
    list_init_buffer,
    list_from_owned_slice,
    list_clone,
    list_deinit,
    list_to_owned_slice,
    list_clear_and_free,
    list_move_to_unmanaged,
    list_to_managed,
    list_alloc_mut,
    list_other,
    zest_alloc_helper,
    other,
};

const Checker = struct {
    arena: Allocator,
    zcu: *Zcu,
    air: *const Air,
    anal_unit: InternPool.AnalUnit,
    cur_nav: InternPool.Nav.Index,
    cur_dbg: ?DbgPos = null,
    cur_is_zest: bool,
    zest_call_loc: ?DbgLoc = null,
    known_err_inst: ?Air.Inst.Index = null,

    resources: std.ArrayList(ResInfo) = .empty,
    allocs: std.ArrayList(AllocSlotMeta) = .empty,
    alloc_indices: std.AutoHashMapUnmanaged(Air.Inst.Index, u32) = .empty,
    call_res_pairs: std.AutoHashMapUnmanaged(Air.Inst.Index, CallResPair) = .empty,
    pending_by_res: std.AutoHashMapUnmanaged(ResId, PendingCall) = .empty,

    // Per-SSA instruction provenance
    inst_res: std.AutoHashMapUnmanaged(Air.Inst.Index, []const ResRef) = .empty,
    inst_ptr: std.AutoHashMapUnmanaged(Air.Inst.Index, PtrOrigin) = .empty,
    inst_is_heap_ptr: std.AutoHashMapUnmanaged(Air.Inst.Index, bool) = .empty,
    inst_is_arena_alloc: std.AutoHashMapUnmanaged(Air.Inst.Index, bool) = .empty,
    inst_agg_elems: std.AutoHashMapUnmanaged(Air.Inst.Index, []const Air.Inst.Ref) = .empty,
    inst_loaded_bindings: std.AutoHashMapUnmanaged(Air.Inst.Index, []const SlotBinding) = .empty,
    pending_calls: std.AutoHashMapUnmanaged(Air.Inst.Index, PendingCall) = .empty,

    // Control-flow join tables
    block_joins: std.AutoHashMapUnmanaged(Air.Inst.Index, ?AnalysisState) = .empty,
    block_res_refs: std.AutoHashMapUnmanaged(Air.Inst.Index, []const ResRef) = .empty,
    block_res_ptr: std.AutoHashMapUnmanaged(Air.Inst.Index, ?PtrOrigin) = .empty,
    block_res_heap_ptr: std.AutoHashMapUnmanaged(Air.Inst.Index, bool) = .empty,
    block_res_arena: std.AutoHashMapUnmanaged(Air.Inst.Index, ?bool) = .empty,
    block_res_guaranteed_non_err: std.AutoHashMapUnmanaged(Air.Inst.Index, bool) = .empty,
    loop_repeats: std.AutoHashMapUnmanaged(Air.Inst.Index, ?AnalysisState) = .empty,

    fn currentLoc(self: *const Checker) DbgLoc {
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

    fn diagLoc(self: *const Checker) DbgLoc {
        if (self.cur_is_zest) return self.currentLoc();
        return self.zest_call_loc orelse self.currentLoc();
    }

    fn shouldTrackRes(self: *const Checker, rid: ResId) bool {
        return self.cur_is_zest or self.resources.items[rid].owner_is_zest;
    }

    // -----------------------------------------------------------------------
    // Type & callee classification helpers
    // -----------------------------------------------------------------------

    fn isStructNamed(ty: Type, zcu: *const Zcu, suffix: []const u8) bool {
        const ip = &zcu.intern_pool;
        if (ip.indexToKey(ty.toIntern()) != .struct_type) return false;
        const fqn = ip.loadStructType(ty.toIntern()).fqn.toSlice(ip);
        return std.mem.eql(u8, fqn, suffix) or
            (fqn.len > suffix.len and fqn[fqn.len - suffix.len - 1] == '.' and std.mem.endsWith(u8, fqn, suffix));
    }

    fn isMemAllocatorType(ty: Type, zcu: *const Zcu) bool {
        return isStructNamed(ty, zcu, "mem.Allocator");
    }

    fn isArenaAllocatorType(ty: Type, zcu: *const Zcu) bool {
        return isStructNamed(ty, zcu, "heap.ArenaAllocator");
    }

    fn isArrayListType(ty: Type, zcu: *const Zcu) bool {
        const ip = &zcu.intern_pool;
        if (ip.indexToKey(ty.toIntern()) != .struct_type) return false;
        const fqn = ip.loadStructType(ty.toIntern()).fqn.toSlice(ip);
        return std.mem.startsWith(u8, fqn, "array_list.Aligned(") or
            std.mem.startsWith(u8, fqn, "array_list.AlignedManaged(") or
            std.mem.indexOf(u8, fqn, ".array_list.Aligned(") != null or
            std.mem.indexOf(u8, fqn, ".array_list.AlignedManaged(") != null;
    }

    fn unwrapOptAndErr(ty: Type, zcu: *const Zcu) Type {
        var cur = ty;
        while (true) {
            switch (cur.zigTypeTag(zcu)) {
                .optional => cur = cur.optionalChild(zcu),
                .error_union => cur = cur.errorUnionPayload(zcu),
                else => return cur,
            }
        }
    }

    fn unwrapPtrOnce(ty: Type, zcu: *const Zcu) Type {
        const u = unwrapOptAndErr(ty, zcu);
        if (u.zigTypeTag(zcu) == .pointer and u.ptrSize(zcu) == .one) {
            return u.childType(zcu);
        }
        return u;
    }

    fn isTypedPtrOrSlice(ty: Type, zcu: *const Zcu) bool {
        const u = unwrapOptAndErr(ty, zcu);
        if (u.zigTypeTag(zcu) != .pointer) return false;
        const child = u.childType(zcu);
        const ctag = child.zigTypeTag(zcu);
        return ctag != .@"fn" and ctag != .@"opaque";
    }

    fn isGlobalPtrRef(self: *const Checker, ref: Air.Inst.Ref) bool {
        if (ref.toIndex() != null) {
            return if (self.getInstPtr(ref)) |po| po == .arg_or_global else false;
        }
        if (ref.toInterned()) |ip_idx| {
            return self.zcu.intern_pool.indexToKey(ip_idx) == .ptr;
        }
        return false;
    }

    fn resolveCalleeNav(zcu: *const Zcu, callee: Air.Inst.Ref) ?InternPool.Nav.Index {
        const ip = &zcu.intern_pool;
        const ip_idx = callee.toInterned() orelse return null;
        const nav = Value.fromInterned(ip_idx).pointerNav(zcu) orelse return null;
        const nav_obj = ip.getNav(nav);
        if (nav_obj.resolved) |r| {
            if (r.value != .none and ip.indexToKey(r.value) == .func) {
                const f = ip.indexToKey(r.value).func;
                if (f.generic_owner != .none) {
                    return ip.funcDeclInfo(f.generic_owner).owner_nav;
                }
            }
        }
        return nav;
    }

    fn classifyCallee(self: *const Checker, callee: Air.Inst.Ref, args: []const Air.Inst.Ref, ret_ty: Type) CalleeMethod {
        const zcu = self.zcu;
        const ip = &zcu.intern_pool;
        const nav = resolveCalleeNav(zcu, callee) orelse return .other;
        const nav_obj = ip.getNav(nav);
        const name = nav_obj.name.toSlice(ip);
        const fqn = nav_obj.fqn.toSlice(ip);
        const is_zest_callee = zcu.fileByIndex(zcu.navFileScopeIndex(nav)).isZest();

        if (!is_zest_callee) {
            if (args.len >= 1 and isMemAllocatorType(self.air.typeOf(args[0], ip), zcu) and
                std.mem.indexOf(u8, fqn, "mem.Allocator.") != null)
            {
                if (std.mem.eql(u8, name, "alloc") or
                    std.mem.eql(u8, name, "alignedAlloc") or
                    std.mem.eql(u8, name, "allocSentinel") or
                    std.mem.eql(u8, name, "allocWithOptions") or
                    std.mem.eql(u8, name, "allocWithOptionsRetAddr") or
                    std.mem.eql(u8, name, "allocBytesAligned") or
                    std.mem.eql(u8, name, "create") or
                    std.mem.eql(u8, name, "alignedCreate") or
                    std.mem.eql(u8, name, "dupe") or
                    std.mem.eql(u8, name, "dupeSentinel") or
                    std.mem.eql(u8, name, "dupeZ") or
                    std.mem.eql(u8, name, "print") or
                    std.mem.eql(u8, name, "printSentinel"))
                {
                    return .allocator_alloc;
                }
                if (std.mem.eql(u8, name, "realloc") or
                    std.mem.eql(u8, name, "reallocAdvanced") or
                    std.mem.eql(u8, name, "remap"))
                {
                    return .allocator_realloc;
                }
                if (std.mem.eql(u8, name, "free") or std.mem.eql(u8, name, "destroy")) {
                    return .allocator_free;
                }
            }

            if (std.mem.indexOf(u8, fqn, "heap.ArenaAllocator.") != null) {
                if (std.mem.eql(u8, name, "init")) return .arena_init;
                if (std.mem.eql(u8, name, "allocator")) return .arena_allocator;
                if (std.mem.eql(u8, name, "deinit")) return .arena_deinit;
                if (std.mem.eql(u8, name, "reset")) return .arena_reset;
            }
            if (std.mem.indexOf(u8, fqn, "ArenaAllocator.State") != null and std.mem.eql(u8, name, "promote")) {
                return .arena_init;
            }

            const is_list_method = std.mem.indexOf(u8, fqn, "array_list.Aligned") != null or
                (args.len >= 1 and isArrayListType(unwrapPtrOnce(self.air.typeOf(args[0], ip), zcu), zcu));
            if (is_list_method) {
                if (std.mem.eql(u8, name, "init")) return .list_init_managed;
                if (std.mem.eql(u8, name, "initCapacity")) return .list_init_capacity;
                if (std.mem.eql(u8, name, "initBuffer")) return .list_init_buffer;
                if (std.mem.eql(u8, name, "fromOwnedSlice") or std.mem.eql(u8, name, "fromOwnedSliceSentinel")) {
                    return .list_from_owned_slice;
                }
                if (std.mem.eql(u8, name, "clone")) return .list_clone;
                if (std.mem.eql(u8, name, "deinit")) return .list_deinit;
                if (std.mem.eql(u8, name, "toOwnedSlice") or
                    std.mem.eql(u8, name, "toOwnedSliceSentinel") or
                    std.mem.eql(u8, name, "toOwnedSliceAssert") or
                    std.mem.eql(u8, name, "toOwnedSliceSentinelAssert"))
                {
                    return .list_to_owned_slice;
                }
                if (std.mem.eql(u8, name, "clearAndFree")) return .list_clear_and_free;
                if (std.mem.eql(u8, name, "moveToUnmanaged")) return .list_move_to_unmanaged;
                if (std.mem.eql(u8, name, "toManaged")) return .list_to_managed;
                if (std.mem.eql(u8, name, "append") or
                    std.mem.eql(u8, name, "appendSlice") or
                    std.mem.eql(u8, name, "appendUnalignedSlice") or
                    std.mem.eql(u8, name, "appendNTimes") or
                    std.mem.eql(u8, name, "insert") or
                    std.mem.eql(u8, name, "insertSlice") or
                    std.mem.eql(u8, name, "addManyAt") or
                    std.mem.eql(u8, name, "addManyAsArray") or
                    std.mem.eql(u8, name, "addManyAsSlice") or
                    std.mem.eql(u8, name, "addOne") or
                    std.mem.eql(u8, name, "ensureTotalCapacity") or
                    std.mem.eql(u8, name, "ensureTotalCapacityPrecise") or
                    std.mem.eql(u8, name, "ensureUnusedCapacity") or
                    std.mem.eql(u8, name, "resize") or
                    std.mem.eql(u8, name, "replaceRange") or
                    std.mem.eql(u8, name, "print") or
                    std.mem.eql(u8, name, "shrinkAndFreePrecise") or
                    std.mem.eql(u8, name, "shrinkToLen") or
                    std.mem.eql(u8, name, "shrinkToLenSentinel"))
                {
                    return .list_alloc_mut;
                }
                return .list_other;
            }
        } else {
            if (isTypedPtrOrSlice(ret_ty, zcu)) {
                for (args) |arg| {
                    if (isMemAllocatorType(unwrapOptAndErr(self.air.typeOf(arg, ip), zcu), zcu)) {
                        return .zest_alloc_helper;
                    }
                }
            }
        }
        return .other;
    }

    // -----------------------------------------------------------------------
    // Pre-pass: register container alloc slots and call-site resource IDs
    // -----------------------------------------------------------------------

    fn runPrePass(self: *Checker) Allocator.Error!void {
        var pre_nav = self.cur_nav;
        var pre_dbg: ?DbgPos = null;
        try self.prePassBody(self.air.getMainBody(), &pre_nav, &pre_dbg, self.cur_is_zest);
    }

    fn allocResource(self: *Checker, info: ResInfo) Allocator.Error!ResId {
        const id: ResId = @intCast(self.resources.items.len);
        try self.resources.append(self.arena, info);
        return id;
    }

    fn collectEmbeddedContainers(
        self: *Checker,
        ty: Type,
        path: FieldPath,
        loc: DbgLoc,
        depth: u8,
        out: *std.ArrayList(EmbeddedContainer),
    ) Allocator.Error!void {
        if (depth >= 8) return;
        const zcu = self.zcu;
        if (isArrayListType(ty, zcu)) {
            if (path.len > 0) {
                const rid = try self.allocResource(.{ .kind = .array_list, .alloc_loc = loc, .owner_is_zest = true });
                try out.append(self.arena, .{ .path = path, .res_id = rid, .kind = .array_list });
            }
            return;
        }
        if (isArenaAllocatorType(ty, zcu)) {
            if (path.len > 0) {
                const rid = try self.allocResource(.{ .kind = .arena, .alloc_loc = loc, .owner_is_zest = true });
                try out.append(self.arena, .{ .path = path, .res_id = rid, .kind = .arena });
            }
            return;
        }
        if (ty.zigTypeTag(zcu) != .@"struct") return;
        if (ty.isTuple(zcu)) {
            const tuple = zcu.intern_pool.indexToKey(ty.toIntern()).tuple_type;
            for (tuple.types.get(&zcu.intern_pool), 0..) |fty_ip, fi| {
                try self.collectEmbeddedContainers(.fromInterned(fty_ip), path.push(@intCast(fi)), loc, depth + 1, out);
            }
            return;
        }
        const n = ty.structFieldCount(zcu);
        for (0..n) |fi| {
            try self.collectEmbeddedContainers(ty.fieldType(fi, zcu), path.push(@intCast(fi)), loc, depth + 1, out);
        }
    }

    fn prePassBody(
        self: *Checker,
        body: []const Air.Inst.Index,
        cur_nav: *InternPool.Nav.Index,
        cur_dbg: *?DbgPos,
        cur_is_zest: bool,
    ) Allocator.Error!void {
        const air = self.air;
        const tags = air.instructions.items(.tag);
        const datas = air.instructions.items(.data);
        const ip = &self.zcu.intern_pool;

        for (body) |inst| {
            const idx = @backingInt(inst);
            const tag = tags[idx];
            const data = datas[idx];

            switch (tag) {
                .dbg_stmt => {
                    cur_dbg.* = .{ .line = data.dbg_stmt.line, .column = data.dbg_stmt.column };
                },
                .alloc, .ret_ptr => {
                    const aidx: u32 = @intCast(self.allocs.items.len);
                    try self.alloc_indices.put(self.arena, inst, aidx);
                    const child_ty = air.typeOfIndex(inst, ip).childType(self.zcu);
                    const ckind: ?ResKind = if (isArrayListType(child_ty, self.zcu))
                        .array_list
                    else if (isArenaAllocatorType(child_ty, self.zcu))
                        .arena
                    else
                        null;
                    const loc: DbgLoc = if (cur_dbg.*) |d| .{
                        .nav = cur_nav.*,
                        .line = d.line,
                        .column = d.column,
                        .has_dbg = true,
                    } else .{
                        .nav = cur_nav.*,
                        .line = 0,
                        .column = 0,
                        .has_dbg = false,
                    };
                    const cres: ?ResId = if (cur_is_zest and ckind != null)
                        try self.allocResource(.{ .kind = ckind.?, .alloc_loc = loc, .owner_is_zest = true })
                    else
                        null;
                    var embedded: std.ArrayList(EmbeddedContainer) = .empty;
                    if (cur_is_zest and ckind == null) {
                        try self.collectEmbeddedContainers(child_ty, .{}, loc, 0, &embedded);
                    }
                    try self.allocs.append(self.arena, .{
                        .inst = inst,
                        .is_ret_ptr = tag == .ret_ptr,
                        .container_kind = ckind,
                        .container_res = cres,
                        .embedded_containers = embedded.items,
                        .decl_loc = loc,
                    });
                },
                .dbg_var_ptr => {
                    if (data.pl_op.operand.toIndex()) |alloc_inst| {
                        if (self.alloc_indices.get(alloc_inst)) |aidx| {
                            const nts: Air.NullTerminatedString = @enumFromInt(data.pl_op.payload);
                            const name = nts.toSlice(air.*);
                            self.allocs.items[aidx].var_name = name;
                            if (self.allocs.items[aidx].container_res) |rid| {
                                self.resources.items[rid].var_name = name;
                            }
                            for (self.allocs.items[aidx].embedded_containers) |ec| {
                                self.resources.items[ec.res_id].var_name = name;
                            }
                        }
                    }
                },
                .call, .call_always_tail, .call_never_tail, .call_never_inline => if (cur_is_zest) {
                    const call = air.unwrapCall(inst);
                    const ret_ty = air.typeOfIndex(inst, ip);
                    const method = self.classifyCallee(call.callee, call.args, ret_ty);
                    const rkind: ?ResKind = switch (method) {
                        .allocator_alloc, .allocator_realloc, .list_to_owned_slice, .zest_alloc_helper => .heap_alloc,
                        .arena_init => .arena,
                        .list_init_managed, .list_init_capacity, .list_from_owned_slice, .list_clone, .list_move_to_unmanaged, .list_to_managed => .array_list,
                        else => null,
                    };
                    if (rkind) |rk| {
                        const loc: DbgLoc = if (cur_dbg.*) |d| .{
                            .nav = cur_nav.*,
                            .line = d.line,
                            .column = d.column,
                            .has_dbg = true,
                        } else .{
                            .nav = cur_nav.*,
                            .line = 0,
                            .column = 0,
                            .has_dbg = false,
                        };
                        const cur_rid = try self.allocResource(.{ .kind = rk, .alloc_loc = loc, .owner_is_zest = true });
                        const prev_rid = try self.allocResource(.{ .kind = rk, .alloc_loc = loc, .owner_is_zest = true });
                        try self.call_res_pairs.put(self.arena, inst, .{ .cur = cur_rid, .prev = prev_rid });
                    }
                },
                .block, .loop => {
                    const blk = air.unwrapBlock(inst);
                    try self.prePassBody(blk.body, cur_nav, cur_dbg, cur_is_zest);
                },
                .dbg_inline_block => {
                    const dbg_blk = air.unwrapDbgBlock(inst);
                    const saved_nav = cur_nav.*;
                    const saved_dbg = cur_dbg.*;
                    const inline_nav = self.zcu.funcInfo(dbg_blk.func).owner_nav;
                    const inline_zest = self.zcu.fileByIndex(self.zcu.navFileScopeIndex(inline_nav)).isZest();
                    cur_nav.* = inline_nav;
                    cur_dbg.* = null;
                    try self.prePassBody(dbg_blk.body, cur_nav, cur_dbg, inline_zest);
                    cur_nav.* = saved_nav;
                    cur_dbg.* = saved_dbg;
                },
                .@"try", .try_cold => {
                    const tr = air.unwrapTry(inst);
                    try self.prePassBody(tr.else_body, cur_nav, cur_dbg, cur_is_zest);
                },
                .try_ptr, .try_ptr_cold => {
                    const tp = air.unwrapTryPtr(inst);
                    try self.prePassBody(tp.else_body, cur_nav, cur_dbg, cur_is_zest);
                },
                .cond_br => {
                    const cb = air.unwrapCondBr(inst);
                    const saved_dbg = cur_dbg.*;
                    try self.prePassBody(cb.then_body, cur_nav, cur_dbg, cur_is_zest);
                    cur_dbg.* = saved_dbg;
                    try self.prePassBody(cb.else_body, cur_nav, cur_dbg, cur_is_zest);
                },
                .switch_br, .loop_switch_br => {
                    const sw = air.unwrapSwitch(inst);
                    const saved_dbg = cur_dbg.*;
                    var it = sw.iterateCases();
                    while (it.next()) |c| {
                        cur_dbg.* = saved_dbg;
                        try self.prePassBody(c.body, cur_nav, cur_dbg, cur_is_zest);
                    }
                    const else_body = it.elseBody();
                    if (else_body.len > 0) {
                        cur_dbg.* = saved_dbg;
                        try self.prePassBody(else_body, cur_nav, cur_dbg, cur_is_zest);
                    }
                },
                else => {},
            }
        }
    }

    // -----------------------------------------------------------------------
    // State management & lattice operations
    // -----------------------------------------------------------------------

    fn initState(self: *Checker) Allocator.Error!AnalysisState {
        const res = try self.arena.alloc(ResEntry, self.resources.items.len);
        for (res, self.resources.items) |*entry, info| {
            entry.* = .{
                .state = .{ .unalloc = true },
                .alloc_loc = info.alloc_loc,
                .free_loc = null,
                .free_epoch = 0,
                .pending = false,
            };
        }
        const slots = try self.arena.alloc([]const SlotBinding, self.allocs.items.len);
        @memset(slots, &.{});
        const heap_fields = try self.arena.alloc([]const SlotBinding, self.resources.items.len);
        @memset(heap_fields, &.{});
        const slot_arena = try self.arena.alloc([]const FieldPath, self.allocs.items.len);
        @memset(slot_arena, &.{});
        const slot_ptrs = try self.arena.alloc(?PtrOrigin, self.allocs.items.len);
        @memset(slot_ptrs, null);
        return .{
            .res = res,
            .slots = slots,
            .heap_fields = heap_fields,
            .slot_arena_paths = slot_arena,
            .slot_ptrs = slot_ptrs,
        };
    }

    fn cloneState(self: *Checker, src: *const AnalysisState) Allocator.Error!AnalysisState {
        return .{
            .res = try self.arena.dupe(ResEntry, src.res),
            .slots = try self.arena.dupe([]const SlotBinding, src.slots),
            .heap_fields = try self.arena.dupe([]const SlotBinding, src.heap_fields),
            .slot_arena_paths = try self.arena.dupe([]const FieldPath, src.slot_arena_paths),
            .slot_ptrs = try self.arena.dupe(?PtrOrigin, src.slot_ptrs),
        };
    }

    fn mergeSlotBindings(
        self: *Checker,
        a: []const SlotBinding,
        b: []const SlotBinding,
        a_res: []const ResEntry,
        b_res: []const ResEntry,
    ) Allocator.Error!struct { list: []const SlotBinding, changed: bool } {
        if (a.len == 0 and b.len == 0) return .{ .list = &.{}, .changed = false };
        var list: std.ArrayList(SlotBinding) = .empty;
        var changed = false;
        for (a) |ae| {
            var item = ae;
            var in_b = false;
            for (b) |be| {
                if (ae.path.eql(be.path) and ae.res_id == be.res_id) {
                    in_b = true;
                    break;
                }
            }
            if (!in_b and !item.is_conditional and item.res_id < b_res.len and b_res[item.res_id].state.alive) {
                item.is_conditional = true;
                changed = true;
            }
            try list.append(self.arena, item);
        }
        for (b) |be| {
            var found = false;
            for (list.items) |*le| {
                if (le.path.eql(be.path) and le.res_id == be.res_id) {
                    const joined = le.state.join(be.state);
                    if (!joined.eql(le.state)) changed = true;
                    le.state = joined;
                    if (le.free_loc == null) le.free_loc = be.free_loc;
                    if (be.is_borrowed_view and !le.is_borrowed_view) {
                        le.is_borrowed_view = true;
                        changed = true;
                    }
                    if (be.is_conditional and !le.is_conditional) {
                        le.is_conditional = true;
                        changed = true;
                    }
                    found = true;
                    break;
                }
            }
            if (!found) {
                var item = be;
                if (!item.is_conditional and item.res_id < a_res.len and a_res[item.res_id].state.alive) {
                    item.is_conditional = true;
                }
                try list.append(self.arena, item);
                changed = true;
            }
        }
        return .{ .list = list.items, .changed = changed };
    }

    fn joinStateInto(self: *Checker, dst: *AnalysisState, src: *const AnalysisState) Allocator.Error!bool {
        var changed = false;
        // Join slot and heap-field bindings before merging dst.res so branch-local
        // liveness checks accurately see which resources were alive on the other branch.
        for (dst.slots, src.slots) |*ds, ss| {
            const m = try self.mergeSlotBindings(ds.*, ss, dst.res, src.res);
            if (m.changed) {
                ds.* = m.list;
                changed = true;
            }
        }
        for (dst.heap_fields, src.heap_fields) |*dh, sh| {
            const m = try self.mergeSlotBindings(dh.*, sh, dst.res, src.res);
            if (m.changed) {
                dh.* = m.list;
                changed = true;
            }
        }
        for (dst.res, src.res) |*d, s| {
            const joined = d.state.join(s.state);
            if (!joined.eql(d.state)) {
                d.state = joined;
                changed = true;
            }
            if (s.free_epoch > d.free_epoch) {
                d.free_epoch = s.free_epoch;
                changed = true;
            }
            if (s.pending and !d.pending) {
                d.pending = true;
                changed = true;
            }
            if (d.alloc_loc == null and s.alloc_loc != null) d.alloc_loc = s.alloc_loc;
            if (d.free_loc == null and s.free_loc != null) d.free_loc = s.free_loc;
        }
        for (dst.slot_arena_paths, src.slot_arena_paths) |*da, sa| {
            if (sa.len == 0) continue;
            var list: std.ArrayList(FieldPath) = .empty;
            try list.appendSlice(self.arena, da.*);
            var added = false;
            for (sa) |sp| {
                var has = false;
                for (list.items) |dp| {
                    if (dp.eql(sp)) {
                        has = true;
                        break;
                    }
                }
                if (!has) {
                    try list.append(self.arena, sp);
                    added = true;
                }
            }
            if (added) {
                da.* = list.items;
                changed = true;
            }
        }
        for (dst.slot_ptrs, src.slot_ptrs) |*dp, sp| {
            if (dp.* == null and sp != null) {
                dp.* = sp;
                changed = true;
            }
        }
        return changed;
    }

    fn widenState(dst: *AnalysisState, src: *const AnalysisState) void {
        for (dst.res, src.res) |*d, s| {
            if (!d.state.eql(s.state)) {
                d.state = d.state.join(s.state);
            }
            d.free_epoch = @max(d.free_epoch, s.free_epoch);
            d.pending = d.pending or s.pending;
        }
    }

    fn mergeBranchResRefs(
        self: *Checker,
        a: []const ResRef,
        a_untransferred_alive: []const ResId,
        b: []const ResRef,
        b_untransferred_alive: []const ResId,
    ) Allocator.Error![]const ResRef {
        if (a.len == 0 and b.len == 0) return &.{};
        var list: std.ArrayList(ResRef) = .empty;
        for (a) |ar| {
            var in_b = false;
            var cond = ar.is_conditional;
            for (b) |br_item| {
                if (br_item.res_id == ar.res_id) {
                    in_b = true;
                    cond = cond or br_item.is_conditional;
                    break;
                }
            }
            if (!in_b) {
                for (b_untransferred_alive) |bid| {
                    if (bid == ar.res_id) {
                        cond = true;
                        break;
                    }
                }
            }
            var item = ar;
            item.is_conditional = cond;
            try list.append(self.arena, item);
        }
        for (b) |br_item| {
            var found = false;
            for (list.items) |*le| {
                if (le.res_id == br_item.res_id) {
                    le.is_borrowed_view = le.is_borrowed_view and br_item.is_borrowed_view;
                    found = true;
                    break;
                }
            }
            if (!found) {
                var item = br_item;
                for (a_untransferred_alive) |aid| {
                    if (aid == br_item.res_id) {
                        item.is_conditional = true;
                        break;
                    }
                }
                try list.append(self.arena, item);
            }
        }
        return list.items;
    }

    fn mergeResRefSlices(self: *Checker, a: []const ResRef, b: []const ResRef) Allocator.Error![]const ResRef {
        if (a.len == 0) return b;
        if (b.len == 0) return a;
        var list: std.ArrayList(ResRef) = .empty;
        try list.appendSlice(self.arena, a);
        for (b) |br_item| {
            var found = false;
            for (list.items) |*le| {
                if (le.res_id == br_item.res_id and le.from_slot == br_item.from_slot) {
                    le.is_borrowed_view = le.is_borrowed_view and br_item.is_borrowed_view;
                    le.is_conditional = le.is_conditional or br_item.is_conditional;
                    found = true;
                    break;
                }
            }
            if (!found) try list.append(self.arena, br_item);
        }
        return list.items;
    }

    fn joinPtrOrigin(self: *Checker, a: ?PtrOrigin, b: ?PtrOrigin) Allocator.Error!?PtrOrigin {
        const ao = a orelse return b;
        const bo = b orelse return a;
        return switch (ao) {
            .heap => |ah| switch (bo) {
                .heap => |bh| .{ .heap = .{
                    .refs = try self.mergeResRefSlices(ah.refs, bh.refs),
                    .path = ah.path,
                } },
                else => ao,
            },
            .slot => ao,
            .arg_or_global => bo,
        };
    }

    fn getInstRes(self: *const Checker, ref: Air.Inst.Ref) []const ResRef {
        const inst = ref.toIndex() orelse return &.{};
        return self.inst_res.get(inst) orelse &.{};
    }

    fn setInstRes(self: *Checker, inst: Air.Inst.Index, refs: []const ResRef) Allocator.Error!void {
        if (refs.len > 0) try self.inst_res.put(self.arena, inst, refs);
    }

    fn getInstPtr(self: *const Checker, ref: Air.Inst.Ref) ?PtrOrigin {
        const inst = ref.toIndex() orelse return null;
        return self.inst_ptr.get(inst);
    }

    fn isHeapPtr(self: *const Checker, ref: Air.Inst.Ref) bool {
        const inst = ref.toIndex() orelse return false;
        return self.inst_is_heap_ptr.get(inst) orelse false;
    }

    fn isArenaAllocRef(self: *const Checker, ref: Air.Inst.Ref) bool {
        const inst = ref.toIndex() orelse return false;
        return self.inst_is_arena_alloc.get(inst) orelse false;
    }

    fn propagateMetadata(self: *Checker, dst: Air.Inst.Index, src_ref: Air.Inst.Ref) Allocator.Error!void {
        try self.setInstRes(dst, self.getInstRes(src_ref));
        if (self.getInstPtr(src_ref)) |p| try self.inst_ptr.put(self.arena, dst, p);
        if (self.isHeapPtr(src_ref)) try self.inst_is_heap_ptr.put(self.arena, dst, true);
        if (self.isArenaAllocRef(src_ref)) try self.inst_is_arena_alloc.put(self.arena, dst, true);
        if (src_ref.toIndex()) |src_inst| {
            if (self.inst_loaded_bindings.get(src_inst)) |lb| {
                try self.inst_loaded_bindings.put(self.arena, dst, lb);
            }
        }
    }

    fn effectiveState(state: *const AnalysisState, rr: ResRef) ResEntry {
        const global_entry = state.res[rr.res_id];
        if (rr.has_epoch and rr.epoch_at_load == global_entry.free_epoch) {
            if (rr.from_slot) |aidx| {
                if (aidx < state.slots.len) {
                    for (state.slots[aidx]) |sb| {
                        if (sb.res_id == rr.res_id and !sb.state.freed) {
                            const inter = global_entry.state.intersect(sb.state);
                            if (!inter.isEmpty()) {
                                return .{
                                    .state = inter,
                                    .alloc_loc = global_entry.alloc_loc,
                                    .free_loc = sb.free_loc orelse global_entry.free_loc,
                                    .free_epoch = global_entry.free_epoch,
                                    .pending = global_entry.pending,
                                };
                            }
                        }
                    }
                }
            }
        }
        return global_entry;
    }

    fn setResourceState(state: *AnalysisState, rid: ResId, new_state: ResState, alloc_loc: ?DbgLoc, free_loc: ?DbgLoc) void {
        state.res[rid].state = new_state;
        if (alloc_loc) |al| state.res[rid].alloc_loc = al;
        if (free_loc) |fl| state.res[rid].free_loc = fl;
    }

    fn updateBindingsForResource(
        self: *Checker,
        bindings_table: [][]const SlotBinding,
        rid: ResId,
        new_state: ResState,
        free_loc: ?DbgLoc,
    ) Allocator.Error!void {
        for (bindings_table) |*slice| {
            var any_match = false;
            for (slice.*) |sb| {
                if (sb.res_id == rid) {
                    any_match = true;
                    break;
                }
            }
            if (!any_match) continue;
            const updated = try self.arena.dupe(SlotBinding, slice.*);
            for (updated) |*sb| {
                if (sb.res_id == rid) {
                    sb.state = new_state;
                    if (free_loc) |fl| sb.free_loc = fl;
                }
            }
            slice.* = updated;
        }
    }

    fn updateAllForResource(self: *Checker, state: *AnalysisState, rid: ResId, new_state: ResState, free_loc: ?DbgLoc) Allocator.Error!void {
        try self.updateBindingsForResource(state.slots, rid, new_state, free_loc);
        try self.updateBindingsForResource(state.heap_fields, rid, new_state, free_loc);
    }

    fn markResourceFreed(self: *Checker, state: *AnalysisState, rid: ResId, free_loc: DbgLoc, conditional: bool) Allocator.Error!void {
        const next_state: ResState = if (conditional)
            state.res[rid].state.join(.{ .freed = true })
        else
            .{ .freed = true };
        setResourceState(state, rid, next_state, null, free_loc);
        state.res[rid].free_epoch += 1;
        state.res[rid].pending = false;
        try self.updateAllForResource(state, rid, next_state, free_loc);
    }

    fn markResourceResetUnalloc(self: *Checker, state: *AnalysisState, rid: ResId) Allocator.Error!void {
        const unalloc_state: ResState = .{ .unalloc = true };
        setResourceState(state, rid, unalloc_state, null, null);
        state.res[rid].pending = false;
        try self.updateAllForResource(state, rid, unalloc_state, null);
    }

    fn markResourceTransferred(self: *Checker, state: *AnalysisState, rid: ResId) Allocator.Error!void {
        try self.markResourceTransferredDepth(state, rid, 0);
    }

    fn markResourceTransferredDepth(self: *Checker, state: *AnalysisState, rid: ResId, depth: u8) Allocator.Error!void {
        if (depth >= 8) return;
        const tr_state: ResState = .{ .transferred = true };
        if (depth > 0 and state.res[rid].state.eql(tr_state) and !state.res[rid].pending) return;
        setResourceState(state, rid, tr_state, null, null);
        state.res[rid].pending = false;
        try self.updateAllForResource(state, rid, tr_state, null);
        if (rid < state.heap_fields.len) {
            for (state.heap_fields[rid]) |sb| {
                if (!sb.is_borrowed_view and !sb.is_conditional) {
                    try self.markResourceTransferredDepth(state, sb.res_id, depth + 1);
                }
            }
        }
    }

    fn checkHeapFieldsNotFreed(
        self: *const Checker,
        state: *const AnalysisState,
        rid: ResId,
        report_errors: bool,
        depth: u8,
    ) Zcu.SemaError!void {
        if (depth >= 8) return;
        if (rid >= state.heap_fields.len) return;
        for (state.heap_fields[rid]) |sb| {
            if (sb.is_borrowed_view) continue;
            const entry = effectiveState(state, .{ .res_id = sb.res_id });
            if (entry.state.freed) {
                if (report_errors and self.shouldTrackRes(sb.res_id)) {
                    return self.reportUaf(sb.res_id, entry);
                }
            }
            try self.checkHeapFieldsNotFreed(state, sb.res_id, report_errors, depth + 1);
        }
    }

    fn setBindingsAtPath(
        self: *Checker,
        state: *AnalysisState,
        bindings_ptr: *[]const SlotBinding,
        from_slot: ?u32,
        var_name: ?[:0]const u8,
        allow_overwrite_leak: bool,
        path: FieldPath,
        refs: []const ResRef,
        clear_existing_children: bool,
        report_errors: bool,
    ) Zcu.SemaError!void {
        if (report_errors and self.cur_is_zest and allow_overwrite_leak) {
            for (bindings_ptr.*) |sb| {
                if (sb.is_borrowed_view) continue;
                if (!path.overlap(sb.path)) continue;
                var same_res = false;
                for (refs) |rr| {
                    if (rr.res_id == sb.res_id) {
                        same_res = true;
                        break;
                    }
                }
                if (same_res) continue;

                const cur_entry = effectiveState(state, .{ .res_id = sb.res_id, .from_slot = from_slot });
                if (cur_entry.state.alive) {
                    const note: ?Note = if (cur_entry.alloc_loc) |al| .{
                        .src_loc = ZestCheck.resolveLoc(self.zcu, al),
                        .msg = "previous allocation created here",
                    } else null;
                    if (self.resources.items[sb.res_id].var_name) |vname| {
                        return ZestCheck.reportError(
                            self.zcu,
                            self.anal_unit,
                            ZestCheck.resolveLoc(self.zcu, self.diagLoc()),
                            note,
                            "zest.own.leak: overwriting '{s}' leaks previously allocated memory",
                            .{vname},
                        );
                    }
                    return ZestCheck.reportError(
                        self.zcu,
                        self.anal_unit,
                        ZestCheck.resolveLoc(self.zcu, self.diagLoc()),
                        note,
                        "zest.own.leak: overwriting owned variable leaks previously allocated memory",
                        .{},
                    );
                }
            }
        }

        var next_bindings: std.ArrayList(SlotBinding) = .empty;
        for (bindings_ptr.*) |sb| {
            const remove = if (clear_existing_children)
                path.overlap(sb.path)
            else
                sb.path.eql(path);
            if (!remove) {
                try next_bindings.append(self.arena, sb);
            }
        }
        for (refs) |rr| {
            const entry = state.res[rr.res_id];
            try next_bindings.append(self.arena, .{
                .path = path,
                .res_id = rr.res_id,
                .state = entry.state,
                .free_loc = entry.free_loc,
                .is_borrowed_view = rr.is_borrowed_view,
                .is_conditional = rr.is_conditional,
            });
            if (var_name) |vname| {
                if (self.resources.items[rr.res_id].var_name == null) {
                    self.resources.items[rr.res_id].var_name = vname;
                }
            }
        }
        bindings_ptr.* = next_bindings.items;
    }

    fn setSlotBinding(
        self: *Checker,
        state: *AnalysisState,
        aidx: u32,
        path: FieldPath,
        refs: []const ResRef,
        report_errors: bool,
    ) Zcu.SemaError!void {
        if (aidx >= state.slots.len) return;
        const meta = self.allocs.items[aidx];
        return self.setBindingsAtPath(
            state,
            &state.slots[aidx],
            aidx,
            meta.var_name,
            !meta.is_ret_ptr,
            path,
            refs,
            true,
            report_errors,
        );
    }

    // -----------------------------------------------------------------------
    // Diagnostics
    // -----------------------------------------------------------------------

    fn reportUaf(self: *const Checker, rid: ResId, entry: ResEntry) Zcu.SemaError {
        const note: ?Note = if (entry.free_loc) |fl| .{
            .src_loc = ZestCheck.resolveLoc(self.zcu, fl),
            .msg = "freed here",
        } else if (entry.alloc_loc) |al| .{
            .src_loc = ZestCheck.resolveLoc(self.zcu, al),
            .msg = "allocated here",
        } else null;

        if (self.resources.items[rid].var_name) |vname| {
            return ZestCheck.reportError(
                self.zcu,
                self.anal_unit,
                ZestCheck.resolveLoc(self.zcu, self.diagLoc()),
                note,
                "zest.own.use_after_free: use of '{s}' after free",
                .{vname},
            );
        }
        return ZestCheck.reportError(
            self.zcu,
            self.anal_unit,
            ZestCheck.resolveLoc(self.zcu, self.diagLoc()),
            note,
            "zest.own.use_after_free: use of memory after free",
            .{},
        );
    }

    fn reportDoubleFree(self: *const Checker, rid: ResId, entry: ResEntry) Zcu.SemaError {
        const note: ?Note = if (entry.free_loc) |fl| .{
            .src_loc = ZestCheck.resolveLoc(self.zcu, fl),
            .msg = "previously freed here",
        } else if (entry.alloc_loc) |al| .{
            .src_loc = ZestCheck.resolveLoc(self.zcu, al),
            .msg = "allocated here",
        } else null;

        if (self.resources.items[rid].var_name) |vname| {
            return ZestCheck.reportError(
                self.zcu,
                self.anal_unit,
                ZestCheck.resolveLoc(self.zcu, self.diagLoc()),
                note,
                "zest.own.double_free: double free of '{s}'",
                .{vname},
            );
        }
        return ZestCheck.reportError(
            self.zcu,
            self.anal_unit,
            ZestCheck.resolveLoc(self.zcu, self.diagLoc()),
            note,
            "zest.own.double_free: double free of allocated memory",
            .{},
        );
    }

    fn reportLeak(self: *const Checker, rid: ResId, entry: ResEntry, msg_loc: DbgLoc) Zcu.SemaError {
        const note: ?Note = if (entry.alloc_loc) |al| .{
            .src_loc = ZestCheck.resolveLoc(self.zcu, al),
            .msg = "allocation created here",
        } else null;

        if (self.resources.items[rid].var_name) |vname| {
            return ZestCheck.reportError(
                self.zcu,
                self.anal_unit,
                ZestCheck.resolveLoc(self.zcu, msg_loc),
                note,
                "zest.own.leak: '{s}' leaks allocated memory without being freed",
                .{vname},
            );
        }
        return ZestCheck.reportError(
            self.zcu,
            self.anal_unit,
            ZestCheck.resolveLoc(self.zcu, msg_loc),
            note,
            "zest.own.leak: allocated memory leaks without being freed",
            .{},
        );
    }

    fn checkResRefsNotFreed(self: *const Checker, state: *const AnalysisState, refs: []const ResRef, report_errors: bool) Zcu.SemaError!void {
        if (!report_errors) return;
        for (refs) |rr| {
            if (!self.shouldTrackRes(rr.res_id)) continue;
            const entry = effectiveState(state, rr);
            if (entry.state.freed) {
                return self.reportUaf(rr.res_id, entry);
            }
        }
    }

    fn checkPtrAccess(self: *const Checker, state: *const AnalysisState, ptr_ref: Air.Inst.Ref, report_errors: bool) Zcu.SemaError!void {
        if (!report_errors) return;
        if (self.isHeapPtr(ptr_ref)) {
            try self.checkResRefsNotFreed(state, self.getInstRes(ptr_ref), true);
        }
        if (self.getInstPtr(ptr_ref)) |po| {
            switch (po) {
                .heap => |hp| try self.checkResRefsNotFreed(state, hp.refs, true),
                .slot => |sp| {
                    if ((sp.is_container_field or sp.is_slice_meta) and sp.alloc_idx < state.slots.len) {
                        for (state.slots[sp.alloc_idx]) |sb| {
                            if (!sb.path.overlap(sp.path)) continue;
                            if (!self.shouldTrackRes(sb.res_id)) continue;
                            const entry = effectiveState(state, .{ .res_id = sb.res_id, .from_slot = sp.alloc_idx });
                            if (entry.state.freed) {
                                return self.reportUaf(sb.res_id, entry);
                            }
                        }
                    }
                },
                .arg_or_global => {},
            }
        }
    }

    fn checkRefUse(self: *const Checker, state: *const AnalysisState, ref: Air.Inst.Ref, report_errors: bool) Zcu.SemaError!void {
        if (!report_errors) return;
        try self.checkResRefsNotFreed(state, self.getInstRes(ref), true);
        if (self.getInstPtr(ref)) |po| {
            switch (po) {
                .heap => |hp| try self.checkResRefsNotFreed(state, hp.refs, true),
                .slot => |sp| {
                    if (sp.alloc_idx < state.slots.len) {
                        const is_c = sp.is_container_field or sp.is_slice_meta or
                            self.allocs.items[sp.alloc_idx].container_kind != null or
                            self.findEmbeddedContainer(sp.alloc_idx, sp.path) != null;
                        if (is_c) {
                            for (state.slots[sp.alloc_idx]) |sb| {
                                if (!sb.path.overlap(sp.path)) continue;
                                if (!self.shouldTrackRes(sb.res_id)) continue;
                                const entry = effectiveState(state, .{ .res_id = sb.res_id, .from_slot = sp.alloc_idx });
                                if (entry.state.freed) {
                                    return self.reportUaf(sb.res_id, entry);
                                }
                            }
                        }
                    }
                },
                .arg_or_global => {},
            }
        }
    }

    fn appendUniqueResRef(self: *Checker, out: *std.ArrayList(ResRef), rr: ResRef) Allocator.Error!void {
        for (out.items) |*existing| {
            if (existing.res_id == rr.res_id) {
                if (existing.from_slot == null) existing.from_slot = rr.from_slot;
                if (existing.slot_path == null) existing.slot_path = rr.slot_path;
                if (!existing.has_epoch and rr.has_epoch) {
                    existing.has_epoch = true;
                    existing.epoch_at_load = rr.epoch_at_load;
                }
                existing.is_borrowed_view = existing.is_borrowed_view and rr.is_borrowed_view;
                existing.is_conditional = existing.is_conditional or rr.is_conditional;
                return;
            }
        }
        try out.append(self.arena, rr);
    }

    fn collectArgResRefs(
        self: *Checker,
        state: *const AnalysisState,
        ref: Air.Inst.Ref,
        include_borrowed: bool,
        out: *std.ArrayList(ResRef),
    ) Allocator.Error!void {
        for (self.getInstRes(ref)) |rr| {
            if (include_borrowed or !rr.is_borrowed_view) try self.appendUniqueResRef(out, rr);
        }
        if (self.getInstPtr(ref)) |po| {
            switch (po) {
                .slot => |sp| {
                    if (sp.alloc_idx < state.slots.len) {
                        for (state.slots[sp.alloc_idx]) |sb| {
                            if (sp.path.overlap(sb.path) and (include_borrowed or !sb.is_borrowed_view)) {
                                try self.appendUniqueResRef(out, .{
                                    .res_id = sb.res_id,
                                    .from_slot = sp.alloc_idx,
                                    .slot_path = sb.path,
                                    .is_borrowed_view = sb.is_borrowed_view,
                                    .is_conditional = sb.is_conditional,
                                    .has_epoch = !sb.state.freed,
                                    .epoch_at_load = state.res[sb.res_id].free_epoch,
                                });
                            }
                        }
                    }
                },
                .heap => |hp| {
                    if (hp.path.len == 0) {
                        for (hp.refs) |rr| {
                            if (include_borrowed or !rr.is_borrowed_view) try self.appendUniqueResRef(out, rr);
                        }
                    } else {
                        for (hp.refs) |hrr| {
                            if (hrr.res_id < state.heap_fields.len) {
                                for (state.heap_fields[hrr.res_id]) |sb| {
                                    if (hp.path.overlap(sb.path) and (include_borrowed or !sb.is_borrowed_view)) {
                                        try self.appendUniqueResRef(out, .{
                                            .res_id = sb.res_id,
                                            .is_borrowed_view = sb.is_borrowed_view,
                                            .is_conditional = sb.is_conditional,
                                        });
                                    }
                                }
                            }
                        }
                    }
                },
                .arg_or_global => {},
            }
        }
    }

    fn freeResRefs(self: *Checker, state: *AnalysisState, refs: []const ResRef, report_errors: bool) Zcu.SemaError!void {
        const loc = self.diagLoc();
        for (refs) |rr| {
            if (rr.is_borrowed_view) continue;
            const entry = effectiveState(state, rr);
            if (entry.state.freed) {
                if (report_errors and self.shouldTrackRes(rr.res_id)) {
                    return self.reportDoubleFree(rr.res_id, entry);
                }
                continue;
            }
            try self.markResourceFreed(state, rr.res_id, loc, rr.is_conditional);
        }
    }

    fn checkLoopSiteLeak(
        self: *Checker,
        state: *AnalysisState,
        pair: CallResPair,
        loc: DbgLoc,
        skip_if_in_var_slot: bool,
        report_errors: bool,
    ) Zcu.SemaError!void {
        const prev = state.res[pair.cur];
        if (!prev.state.alive) return;

        // Check if cur is stored in a named `var` slot (ping-pong loop pattern).
        if (skip_if_in_var_slot) {
            var held_in_named_slot = false;
            for (state.slots, 0..) |slot_slice, aidx| {
                if (self.allocs.items[aidx].var_name == null) continue;
                for (slot_slice) |sb| {
                    if (sb.res_id == pair.cur and sb.state.alive) {
                        held_in_named_slot = true;
                        break;
                    }
                }
                if (held_in_named_slot) break;
            }
            if (held_in_named_slot) {
                // Shift previous iteration's resource to `pair.prev` so both live concurrently.
                state.res[pair.prev] = state.res[pair.cur];
                state.res[pair.cur] = .{
                    .state = .{ .unalloc = true },
                    .alloc_loc = loc,
                    .free_loc = null,
                    .free_epoch = state.res[pair.cur].free_epoch,
                    .pending = false,
                };
                try self.replaceResInBindings(state.slots, pair.cur, pair.prev);
                try self.replaceResInBindings(state.heap_fields, pair.cur, pair.prev);
                return;
            }
        }

        if (report_errors and self.cur_is_zest) {
            return self.reportLeak(pair.cur, prev, loc);
        }
    }

    fn replaceResInBindings(self: *Checker, table: [][]const SlotBinding, old_id: ResId, new_id: ResId) Allocator.Error!void {
        for (table) |*slice| {
            var any = false;
            for (slice.*) |sb| {
                if (sb.res_id == old_id) {
                    any = true;
                    break;
                }
            }
            if (!any) continue;
            const duped = try self.arena.dupe(SlotBinding, slice.*);
            for (duped) |*sb| {
                if (sb.res_id == old_id) sb.res_id = new_id;
            }
            slice.* = duped;
        }
    }

    fn activatePendingCall(
        self: *Checker,
        state: *AnalysisState,
        rid: ?ResId,
        pc: PendingCall,
    ) Allocator.Error!void {
        switch (pc.kind) {
            .alloc_res, .container_alloc => {
                if (rid) |id| {
                    if (!state.res[id].pending) return;
                    state.res[id].pending = false;
                    if (!pc.is_arena_backed) {
                        setResourceState(state, id, .{ .alive = true }, pc.loc, null);
                        try self.updateAllForResource(state, id, .{ .alive = true }, null);
                    }
                }
            },
            .realloc_res => {
                if (rid) |id| {
                    if (!state.res[id].pending) return;
                    state.res[id].pending = false;
                    for (pc.consumed) |rr| {
                        if (!rr.is_borrowed_view) {
                            try self.markResourceFreed(state, rr.res_id, pc.loc, rr.is_conditional);
                        }
                    }
                    if (!pc.is_arena_backed) {
                        setResourceState(state, id, .{ .alive = true }, pc.loc, null);
                        try self.updateAllForResource(state, id, .{ .alive = true }, null);
                    }
                }
            },
            .to_owned_slice => {
                if (rid) |id| {
                    if (!state.res[id].pending) return;
                    state.res[id].pending = false;
                    for (pc.consumed) |rr| {
                        try self.markResourceResetUnalloc(state, rr.res_id);
                    }
                    if (!pc.is_arena_backed) {
                        setResourceState(state, id, .{ .alive = true }, pc.loc, null);
                        try self.updateAllForResource(state, id, .{ .alive = true }, null);
                    }
                }
            },
            .container_mut => {
                if (pc.res_id) |cid| {
                    if (!state.res[cid].pending) return;
                    state.res[cid].pending = false;
                    if (!pc.is_arena_backed and !self.resources.items[cid].is_arena_backed) {
                        setResourceState(state, cid, .{ .alive = true }, state.res[cid].alloc_loc orelse pc.loc, null);
                        try self.updateAllForResource(state, cid, .{ .alive = true }, null);
                    }
                }
            },
        }
    }

    fn activatePending(self: *Checker, state: *AnalysisState, src_ref: Air.Inst.Ref) Allocator.Error!void {
        if (src_ref.toIndex()) |src_inst| {
            if (self.pending_calls.get(src_inst)) |pc| {
                try self.activatePendingCall(state, pc.res_id, pc);
            }
        }
        var refs: std.ArrayList(ResRef) = .empty;
        try self.collectArgResRefs(state, src_ref, false, &refs);
        for (refs.items) |rr| {
            if (state.res[rr.res_id].pending) {
                if (self.pending_by_res.get(rr.res_id)) |pc| {
                    try self.activatePendingCall(state, rr.res_id, pc);
                }
            }
        }
    }

    fn checkExitLeaks(
        self: *Checker,
        state: *AnalysisState,
        returned_refs: []const ResRef,
        is_err_return: bool,
        report_errors: bool,
    ) Zcu.SemaError!void {
        if (!is_err_return) {
            for (returned_refs) |rr| {
                if (rr.is_borrowed_view) continue;
                const entry = effectiveState(state, rr);
                if (entry.state.freed) {
                    if (report_errors and self.shouldTrackRes(rr.res_id)) {
                        return self.reportUaf(rr.res_id, entry);
                    }
                }
                if (!rr.is_conditional) {
                    try self.checkHeapFieldsNotFreed(state, rr.res_id, report_errors, 0);
                    try self.markResourceTransferred(state, rr.res_id);
                }
            }
        }

        if (!report_errors) return;
        const exit_loc = self.diagLoc();
        for (state.res, 0..) |entry, raw_rid| {
            if (entry.state.alive) {
                const rid: ResId = @intCast(raw_rid);
                if (!self.shouldTrackRes(rid)) continue;
                return self.reportLeak(rid, entry, exit_loc);
            }
        }
    }

    // -----------------------------------------------------------------------
    // Block join & loop fixed-point machinery
    // -----------------------------------------------------------------------

    fn mergeBlockJoin(
        self: *Checker,
        block_inst: Air.Inst.Index,
        state: *const AnalysisState,
        result_ref: Air.Inst.Ref,
    ) Allocator.Error!void {
        const slot = self.block_joins.getPtr(block_inst) orelse return;
        const res_refs = self.getInstRes(result_ref);
        const res_ptr = self.getInstPtr(result_ref);
        const res_heap = self.isHeapPtr(result_ref);
        const res_arena: ?bool = if (isMemAllocatorType(unwrapOptAndErr(self.air.typeOf(result_ref, &self.zcu.intern_pool), self.zcu), self.zcu))
            self.isArenaAllocRef(result_ref)
        else
            null;
        const res_non_err = self.isGuaranteedNonErrRef(result_ref);

        var cur_untransferred: std.ArrayList(ResId) = .empty;
        for (state.res, 0..) |entry, raw_rid| {
            if (!entry.state.alive) continue;
            const rid: ResId = @intCast(raw_rid);
            var in_res = false;
            for (res_refs) |rr| {
                if (rr.res_id == rid and !rr.is_borrowed_view) {
                    in_res = true;
                    break;
                }
            }
            if (!in_res) try cur_untransferred.append(self.arena, rid);
        }

        if (slot.*) |*existing| {
            var prev_untransferred: std.ArrayList(ResId) = .empty;
            const prev_refs = self.block_res_refs.get(block_inst) orelse &.{};
            for (existing.res, 0..) |entry, raw_rid| {
                if (!entry.state.alive) continue;
                const rid: ResId = @intCast(raw_rid);
                var in_prev = false;
                for (prev_refs) |rr| {
                    if (rr.res_id == rid and !rr.is_borrowed_view) {
                        in_prev = true;
                        break;
                    }
                }
                if (!in_prev) try prev_untransferred.append(self.arena, rid);
            }

            _ = try self.joinStateInto(existing, state);
            if (self.block_res_refs.getPtr(block_inst)) |rr_ptr| {
                rr_ptr.* = try self.mergeBranchResRefs(
                    rr_ptr.*,
                    prev_untransferred.items,
                    res_refs,
                    cur_untransferred.items,
                );
            }
            if (self.block_res_ptr.getPtr(block_inst)) |rp_ptr| {
                rp_ptr.* = try self.joinPtrOrigin(rp_ptr.*, res_ptr);
            }
            if (self.block_res_heap_ptr.getPtr(block_inst)) |rh_ptr| {
                rh_ptr.* = rh_ptr.* or res_heap;
            }
            if (self.block_res_arena.getPtr(block_inst)) |ra_ptr| {
                if (res_arena) |ra| {
                    ra_ptr.* = if (ra_ptr.*) |prev| (prev and ra) else ra;
                }
            }
            if (self.block_res_guaranteed_non_err.getPtr(block_inst)) |gne_ptr| {
                gne_ptr.* = gne_ptr.* and res_non_err;
            }
        } else {
            slot.* = try self.cloneState(state);
            try self.block_res_refs.put(self.arena, block_inst, res_refs);
            try self.block_res_ptr.put(self.arena, block_inst, res_ptr);
            try self.block_res_heap_ptr.put(self.arena, block_inst, res_heap);
            try self.block_res_arena.put(self.arena, block_inst, res_arena);
            try self.block_res_guaranteed_non_err.put(self.arena, block_inst, res_non_err);
        }
    }

    fn isGuaranteedNonErrRef(self: *const Checker, ref: Air.Inst.Ref) bool {
        if (ref.toInterned()) |ip_idx| {
            const ip = &self.zcu.intern_pool;
            if (ip.indexToKey(ip_idx) == .error_union) {
                return ip.indexToKey(ip_idx).error_union.val == .payload;
            }
            return false;
        }
        const inst = ref.toIndex() orelse return false;
        const tag = self.air.instructions.items(.tag)[@backingInt(inst)];
        if (tag == .wrap_errunion_payload) return true;
        if (tag == .block) {
            return self.block_res_guaranteed_non_err.get(inst) orelse false;
        }
        return false;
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
        res_refs: []const ResRef,
        res_ptr: ?PtrOrigin,
        res_heap: bool,
        res_arena: ?bool,
        res_non_err: bool,
    };

    fn saveBlockJoins(self: *Checker) Allocator.Error![]SavedBlockJoin {
        var list: std.ArrayList(SavedBlockJoin) = .empty;
        var it = self.block_joins.iterator();
        while (it.next()) |entry| {
            const inst = entry.key_ptr.*;
            try list.append(self.arena, .{
                .inst = inst,
                .state = if (entry.value_ptr.*) |*sv| try self.cloneState(sv) else null,
                .res_refs = self.block_res_refs.get(inst) orelse &.{},
                .res_ptr = self.block_res_ptr.get(inst) orelse null,
                .res_heap = self.block_res_heap_ptr.get(inst) orelse false,
                .res_arena = self.block_res_arena.get(inst) orelse null,
                .res_non_err = self.block_res_guaranteed_non_err.get(inst) orelse false,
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
            try self.block_res_refs.put(self.arena, sj.inst, sj.res_refs);
            try self.block_res_ptr.put(self.arena, sj.inst, sj.res_ptr);
            try self.block_res_heap_ptr.put(self.arena, sj.inst, sj.res_heap);
            try self.block_res_arena.put(self.arena, sj.inst, sj.res_arena);
            try self.block_res_guaranteed_non_err.put(self.arena, sj.inst, sj.res_non_err);
        }
    }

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

        var iter: usize = 0;
        const max_iters: usize = 8;
        while (iter < max_iters) : (iter += 1) {
            try self.restoreBlockJoins(saved_joins, true);
            self.cur_dbg = saved_dbg;
            try self.loop_repeats.put(self.arena, loop_inst, null);

            var iter_state = try self.cloneState(&header_state);
            _ = try self.analyzeBody(body, &iter_state, false);

            const repeat_opt = self.loop_repeats.fetchRemove(loop_inst).?.value;
            if (repeat_opt) |repeat_state| {
                if (!(try self.joinStateInto(&header_state, &repeat_state))) break;
                if (iter + 1 == max_iters) widenState(&header_state, &repeat_state);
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

    fn refineOptionalCondition(
        self: *Checker,
        cond_ref: Air.Inst.Ref,
        then_state: *AnalysisState,
        else_state: *AnalysisState,
    ) Allocator.Error!void {
        const cond_inst = cond_ref.toIndex() orelse return;
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        const tag = tags[@backingInt(cond_inst)];
        const is_non_null_branch = switch (tag) {
            .is_non_null, .is_non_null_ptr => true,
            .is_null, .is_null_ptr => false,
            else => return,
        };
        const opt_ref = datas[@backingInt(cond_inst)].un_op;
        const non_null_state = if (is_non_null_branch) then_state else else_state;
        const null_state = if (is_non_null_branch) else_state else then_state;

        try self.activatePending(non_null_state, opt_ref);

        var refs: std.ArrayList(ResRef) = .empty;
        try self.collectArgResRefs(null_state, opt_ref, false, &refs);
        for (refs.items) |rr| {
            const s = null_state.res[rr.res_id].state;
            const is_opt_alloc = self.resources.items[rr.res_id].from_optional_call;
            if ((s.unalloc or s.freed or is_opt_alloc) and s.alive and !s.transferred) {
                null_state.res[rr.res_id].state.alive = false;
            }
            if (rr.from_slot) |aidx| {
                if (aidx < null_state.slots.len) {
                    var kept: std.ArrayList(SlotBinding) = .empty;
                    for (null_state.slots[aidx]) |sb| {
                        const match_res = sb.res_id == rr.res_id;
                        const match_path = if (rr.slot_path) |sp| sp.overlap(sb.path) else true;
                        if (!(match_res and match_path)) {
                            try kept.append(self.arena, sb);
                        }
                    }
                    null_state.slots[aidx] = kept.items;
                }
            }
        }
    }

    fn isPopErrTraceCondBr(air: *const Air, cb: Air.UnwrappedCondBr) bool {
        const tags = air.instructions.items(.tag);
        var saw_err_trace = false;
        var saw_then_br = false;
        for (cb.then_body) |inst| {
            switch (tags[@backingInt(inst)]) {
                .dbg_stmt, .dbg_empty_stmt, .dbg_var_ptr, .dbg_var_val => {},
                .err_return_trace => saw_err_trace = true,
                .struct_field_ptr_index_0, .store, .store_safe => {},
                .br => saw_then_br = true,
                else => return false,
            }
        }
        if (!saw_err_trace or !saw_then_br) return false;
        var saw_else_br = false;
        for (cb.else_body) |inst| {
            switch (tags[@backingInt(inst)]) {
                .dbg_stmt, .dbg_empty_stmt, .dbg_var_ptr, .dbg_var_val => {},
                .br => saw_else_br = true,
                else => return false,
            }
        }
        return saw_else_br;
    }

    const ErrBranchInfo = struct {
        err_branch_is_then: bool,
        guaranteed_non_err: bool,
        eu_inst: ?Air.Inst.Index,
    };

    fn refineErrUnionCondition(
        self: *Checker,
        cond_ref: Air.Inst.Ref,
        then_state: *AnalysisState,
        else_state: *AnalysisState,
    ) Allocator.Error!?ErrBranchInfo {
        const cond_inst = cond_ref.toIndex() orelse return null;
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        const tag = tags[@backingInt(cond_inst)];
        const is_non_err_branch = switch (tag) {
            .is_non_err, .is_non_err_ptr => true,
            .is_err, .is_err_ptr => false,
            else => return null,
        };
        const eu_ref = datas[@backingInt(cond_inst)].un_op;
        const ok_state = if (is_non_err_branch) then_state else else_state;
        try self.activatePending(ok_state, eu_ref);
        return .{
            .err_branch_is_then = !is_non_err_branch,
            .guaranteed_non_err = self.isGuaranteedNonErrRef(eu_ref),
            .eu_inst = eu_ref.toIndex(),
        };
    }

    // -----------------------------------------------------------------------
    // Main AIR traversal
    // -----------------------------------------------------------------------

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

        for (body) |inst| {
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
                .dbg_var_val => {
                    const nts: Air.NullTerminatedString = @enumFromInt(data.pl_op.payload);
                    const name = nts.toSlice(air.*);
                    for (self.getInstRes(data.pl_op.operand)) |rr| {
                        if (self.resources.items[rr.res_id].var_name == null) {
                            self.resources.items[rr.res_id].var_name = name;
                        }
                    }
                },
                .dbg_var_ptr, .dbg_arg_inline, .dbg_empty_stmt => {},

                .arg => {
                    const ty = air.typeOfIndex(inst, ip);
                    if (ty.zigTypeTag(self.zcu) == .pointer) {
                        try self.inst_ptr.put(self.arena, inst, .arg_or_global);
                    }
                },
                .runtime_nav_ptr => {
                    try self.inst_ptr.put(self.arena, inst, .arg_or_global);
                },

                .alloc, .ret_ptr => {
                    const aidx = self.alloc_indices.get(inst).?;
                    const meta = self.allocs.items[aidx];
                    if (meta.container_res) |cid| {
                        if (report_errors and self.shouldTrackRes(cid) and state.res[cid].state.alive) {
                            return self.reportLeak(cid, state.res[cid], self.diagLoc());
                        }
                        state.res[cid] = .{
                            .state = .{ .unalloc = true },
                            .alloc_loc = meta.decl_loc,
                            .free_loc = null,
                            .free_epoch = state.res[cid].free_epoch,
                            .pending = false,
                        };
                    }
                    for (meta.embedded_containers) |ec| {
                        if (report_errors and self.shouldTrackRes(ec.res_id) and state.res[ec.res_id].state.alive) {
                            return self.reportLeak(ec.res_id, state.res[ec.res_id], self.diagLoc());
                        }
                        state.res[ec.res_id] = .{
                            .state = .{ .unalloc = true },
                            .alloc_loc = meta.decl_loc,
                            .free_loc = null,
                            .free_epoch = state.res[ec.res_id].free_epoch,
                            .pending = false,
                        };
                    }
                    state.slots[aidx] = &.{};
                    state.slot_arena_paths[aidx] = &.{};
                    state.slot_ptrs[aidx] = null;
                    try self.inst_ptr.put(self.arena, inst, .{
                        .slot = .{
                            .alloc_idx = aidx,
                            .path = .{},
                            .is_container_field = false,
                            .is_slice_meta = false,
                        },
                    });
                },

                // Pointer & value derivations
                .bit_cast,
                .ptr_cast,
                .addrspace_cast,
                .array_to_slice,
                .wrap_optional,
                .wrap_errunion_payload,
                .error_cast,
                => {
                    try self.propagateMetadata(inst, data.ty_op.operand);
                },
                .optional_payload,
                .unwrap_errunion_payload,
                .optional_payload_ptr,
                .unwrap_errunion_payload_ptr,
                => {
                    try self.propagateMetadata(inst, data.ty_op.operand);
                    try self.activatePending(state, data.ty_op.operand);
                },
                .optional_payload_ptr_set, .errunion_payload_ptr_set => {
                    try self.checkPtrAccess(state, data.ty_op.operand, report_errors);
                    try self.propagateMetadata(inst, data.ty_op.operand);
                },
                .unwrap_errunion_err_ptr => {
                    try self.checkPtrAccess(state, data.ty_op.operand, report_errors);
                    try self.propagateMetadata(inst, data.ty_op.operand);
                },
                .ptr_slice_ptr_ptr, .ptr_slice_len_ptr => {
                    try self.propagateMetadata(inst, data.ty_op.operand);
                    if (self.getInstPtr(data.ty_op.operand)) |po| {
                        if (po == .slot) {
                            var sp = po.slot;
                            sp.is_slice_meta = true;
                            try self.inst_ptr.put(self.arena, inst, .{ .slot = sp });
                        }
                    }
                },
                .struct_field_ptr_index_0,
                .struct_field_ptr_index_1,
                .struct_field_ptr_index_2,
                .struct_field_ptr_index_3,
                => {
                    const field_idx: u32 = switch (tag) {
                        .struct_field_ptr_index_0 => 0,
                        .struct_field_ptr_index_1 => 1,
                        .struct_field_ptr_index_2 => 2,
                        .struct_field_ptr_index_3 => 3,
                        else => unreachable,
                    };
                    try self.deriveStructFieldPtr(inst, data.ty_op.operand, field_idx);
                },
                .struct_field_ptr => {
                    const sf = air.extraData(Air.StructField, data.ty_pl.payload).data;
                    try self.deriveStructFieldPtr(inst, sf.struct_operand, sf.field_index);
                },
                .ptr_add, .ptr_sub, .slice, .ptr_elem_ptr, .slice_elem_ptr => {
                    const bin = air.extraData(Air.Bin, data.ty_pl.payload).data;
                    try self.checkRefUse(state, bin.lhs, report_errors);
                    try self.propagateMetadata(inst, bin.lhs);
                    if (self.getInstRes(bin.lhs).len > 0) {
                        try self.inst_is_heap_ptr.put(self.arena, inst, true);
                    }
                    if (tag == .ptr_elem_ptr) {
                        const base_ty = air.typeOf(bin.lhs, ip);
                        if (base_ty.zigTypeTag(self.zcu) == .pointer and
                            base_ty.childType(self.zcu).zigTypeTag(self.zcu) == .array)
                        {
                            if (bin.rhs.toInterned()) |idx_ip| {
                                if (!ip.isUndef(idx_ip) and ip.indexToKey(idx_ip) == .int) {
                                    const iv = Value.fromInterned(idx_ip).toUnsignedInt(self.zcu);
                                    if (iv <= std.math.maxInt(u32)) {
                                        try self.deriveStructFieldPtr(inst, bin.lhs, @intCast(iv));
                                    }
                                }
                            }
                        }
                    }
                },
                .slice_len => {
                    try self.checkRefUse(state, data.ty_op.operand, report_errors);
                },
                .slice_ptr => {
                    try self.checkRefUse(state, data.ty_op.operand, report_errors);
                    try self.propagateMetadata(inst, data.ty_op.operand);
                },
                .select => {
                    const bin = air.extraData(Air.Bin, data.pl_op.payload).data;
                    var alive_rids: std.ArrayList(ResId) = .empty;
                    for (state.res, 0..) |entry, raw_rid| {
                        if (entry.state.alive) try alive_rids.append(self.arena, @intCast(raw_rid));
                    }
                    const merged = try self.mergeBranchResRefs(
                        self.getInstRes(bin.lhs),
                        alive_rids.items,
                        self.getInstRes(bin.rhs),
                        alive_rids.items,
                    );
                    try self.setInstRes(inst, merged);
                    if (try self.joinPtrOrigin(self.getInstPtr(bin.lhs), self.getInstPtr(bin.rhs))) |po| {
                        try self.inst_ptr.put(self.arena, inst, po);
                    }
                    if (self.isHeapPtr(bin.lhs) or self.isHeapPtr(bin.rhs)) {
                        try self.inst_is_heap_ptr.put(self.arena, inst, true);
                    }
                    if (self.isArenaAllocRef(bin.lhs) and self.isArenaAllocRef(bin.rhs)) {
                        try self.inst_is_arena_alloc.put(self.arena, inst, true);
                    }
                },
                .aggregate_init => {
                    const agg_ty = data.ty_pl.ty;
                    const len = @as(usize, @intCast(agg_ty.arrayLen(self.zcu)));
                    const elems: []const Air.Inst.Ref = @ptrCast(air.extra.items[data.ty_pl.payload..][0..len]);
                    try self.inst_agg_elems.put(self.arena, inst, elems);
                    var acc: []const ResRef = &.{};
                    for (elems) |elem| {
                        acc = try self.mergeResRefSlices(acc, self.getInstRes(elem));
                    }
                    try self.setInstRes(inst, acc);
                },
                .union_init => {
                    const ui = air.extraData(Air.UnionInit, data.ty_pl.payload).data;
                    const single = try self.arena.alloc(Air.Inst.Ref, 1);
                    single[0] = ui.init;
                    try self.inst_agg_elems.put(self.arena, inst, single);
                    try self.setInstRes(inst, self.getInstRes(ui.init));
                },
                .splat => {
                    try self.setInstRes(inst, self.getInstRes(data.ty_op.operand));
                },
                .array_elem_val => {
                    const lhs = data.bin_op.lhs;
                    if (lhs.toIndex()) |agg_inst| {
                        if (self.inst_agg_elems.get(agg_inst)) |elems| {
                            if (data.bin_op.rhs.toInterned()) |idx_ip| {
                                if (!ip.isUndef(idx_ip)) {
                                    const iv = Value.fromInterned(idx_ip).toUnsignedInt(self.zcu);
                                    if (iv < elems.len) {
                                        try self.propagateMetadata(inst, elems[@intCast(iv)]);
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                    const lhs_refs = self.getInstRes(lhs);
                    try self.setInstRes(inst, lhs_refs);
                    if (lhs_refs.len > 0 and isTypedPtrOrSlice(air.typeOfIndex(inst, ip), self.zcu)) {
                        try self.inst_ptr.put(self.arena, inst, .{ .heap = .{ .refs = lhs_refs, .path = .{} } });
                        try self.inst_is_heap_ptr.put(self.arena, inst, true);
                    }
                },
                .agg_field_val => {
                    const sf = air.extraData(Air.StructField, data.ty_pl.payload).data;
                    if (sf.struct_operand.toIndex()) |agg_inst| {
                        if (self.inst_agg_elems.get(agg_inst)) |elems| {
                            if (sf.field_index < elems.len) {
                                try self.propagateMetadata(inst, elems[sf.field_index]);
                                continue;
                            }
                        }
                        if (self.inst_loaded_bindings.get(agg_inst)) |lbs| {
                            var matched_refs: std.ArrayList(ResRef) = .empty;
                            var sub_bindings: std.ArrayList(SlotBinding) = .empty;
                            for (lbs) |lb| {
                                if (lb.path.len > 0 and lb.path.indices[0] == sf.field_index) {
                                    const stripped = lb.path.stripPrefix(1);
                                    try matched_refs.append(self.arena, .{
                                        .res_id = lb.res_id,
                                        .is_borrowed_view = lb.is_borrowed_view,
                                        .is_conditional = lb.is_conditional,
                                    });
                                    if (stripped.len > 0) {
                                        var sb_copy = lb;
                                        sb_copy.path = stripped;
                                        try sub_bindings.append(self.arena, sb_copy);
                                    }
                                }
                            }
                            if (sub_bindings.items.len > 0) {
                                try self.inst_loaded_bindings.put(self.arena, inst, sub_bindings.items);
                            }
                            try self.setInstRes(inst, matched_refs.items);
                            if (matched_refs.items.len > 0 and isTypedPtrOrSlice(air.typeOfIndex(inst, ip), self.zcu)) {
                                try self.inst_ptr.put(self.arena, inst, .{ .heap = .{ .refs = matched_refs.items, .path = .{} } });
                                try self.inst_is_heap_ptr.put(self.arena, inst, true);
                            }
                            continue;
                        }
                    }
                    const op_refs = self.getInstRes(sf.struct_operand);
                    try self.setInstRes(inst, op_refs);
                    if (op_refs.len > 0 and isTypedPtrOrSlice(air.typeOfIndex(inst, ip), self.zcu)) {
                        try self.inst_ptr.put(self.arena, inst, .{ .heap = .{ .refs = op_refs, .path = .{} } });
                        try self.inst_is_heap_ptr.put(self.arena, inst, true);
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
                    try self.handleStore(state, data.bin_op.lhs, data.bin_op.rhs, report_errors);
                },
                .set_union_tag => {
                    try self.checkPtrAccess(state, data.bin_op.lhs, report_errors);
                },
                .memset, .memset_safe => {
                    try self.checkPtrAccess(state, data.bin_op.lhs, report_errors);
                },
                .memcpy, .memmove => {
                    try self.checkPtrAccess(state, data.bin_op.lhs, report_errors);
                    try self.checkPtrAccess(state, data.bin_op.rhs, report_errors);
                },

                // Memory reads
                .load, .atomic_load => {
                    const ptr = if (tag == .load) data.ty_op.operand else data.atomic_load.ptr;
                    try self.handleLoad(state, inst, ptr, report_errors);
                },
                .atomic_rmw => {
                    try self.checkPtrAccess(state, data.pl_op.operand, report_errors);
                },
                .cmpxchg_weak, .cmpxchg_strong => {
                    const cx = air.extraData(Air.Cmpxchg, data.ty_pl.payload).data;
                    try self.checkPtrAccess(state, cx.ptr, report_errors);
                },
                .slice_elem_val, .ptr_elem_val => {
                    try self.checkRefUse(state, data.bin_op.lhs, report_errors);
                },
                .is_null_ptr, .is_non_null_ptr, .is_err_ptr, .is_non_err_ptr => {
                    try self.checkPtrAccess(state, data.un_op, report_errors);
                },

                // Function calls
                .call, .call_always_tail, .call_never_tail, .call_never_inline => {
                    const call = air.unwrapCall(inst);
                    try self.handleCall(state, inst, call.callee, call.args, report_errors);
                },

                // Function returns
                .ret, .ret_safe => {
                    const is_known_err = self.known_err_inst != null and data.un_op.toIndex() == self.known_err_inst.?;
                    try self.checkExitLeaks(state, self.getInstRes(data.un_op), is_known_err, report_errors);
                    return .terminated;
                },
                .ret_load => {
                    const ptr = data.un_op;
                    var returned: std.ArrayList(ResRef) = .empty;
                    try self.collectArgResRefs(state, ptr, false, &returned);
                    try self.checkExitLeaks(state, returned.items, false, report_errors);
                    return .terminated;
                },

                // Control flow
                .block => {
                    const blk = air.unwrapBlock(inst);
                    try self.block_joins.put(self.arena, inst, null);
                    try self.block_res_refs.put(self.arena, inst, &.{});
                    try self.block_res_ptr.put(self.arena, inst, null);
                    try self.block_res_heap_ptr.put(self.arena, inst, false);
                    try self.block_res_arena.put(self.arena, inst, null);
                    try self.block_res_guaranteed_non_err.put(self.arena, inst, false);

                    _ = try self.analyzeBody(blk.body, state, report_errors);

                    const res_refs = self.block_res_refs.fetchRemove(inst).?.value;
                    const res_ptr = self.block_res_ptr.fetchRemove(inst).?.value;
                    const res_heap = self.block_res_heap_ptr.fetchRemove(inst).?.value;
                    const res_arena = self.block_res_arena.fetchRemove(inst).?.value;
                    _ = self.block_res_guaranteed_non_err.fetchRemove(inst);
                    const join_opt = self.block_joins.fetchRemove(inst).?.value;
                    if (join_opt) |join_state| {
                        state.* = join_state;
                        try self.setInstRes(inst, res_refs);
                        if (res_ptr) |rp| try self.inst_ptr.put(self.arena, inst, rp);
                        if (res_heap) try self.inst_is_heap_ptr.put(self.arena, inst, true);
                        if (res_arena == true) try self.inst_is_arena_alloc.put(self.arena, inst, true);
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
                    const inline_nav = self.zcu.funcInfo(dbg_blk.func).owner_nav;
                    const inline_is_zest = self.zcu.fileByIndex(self.zcu.navFileScopeIndex(inline_nav)).isZest();
                    if (saved_is_zest and !inline_is_zest) {
                        self.zest_call_loc = self.currentLoc();
                    }
                    self.cur_nav = inline_nav;
                    self.cur_dbg = null;
                    self.cur_is_zest = inline_is_zest;
                    defer {
                        self.cur_nav = saved_nav;
                        self.cur_dbg = saved_dbg;
                        self.cur_is_zest = saved_is_zest;
                        self.zest_call_loc = saved_zest_loc;
                    }

                    try self.block_joins.put(self.arena, inst, null);
                    try self.block_res_refs.put(self.arena, inst, &.{});
                    try self.block_res_ptr.put(self.arena, inst, null);
                    try self.block_res_heap_ptr.put(self.arena, inst, false);
                    try self.block_res_arena.put(self.arena, inst, null);
                    try self.block_res_guaranteed_non_err.put(self.arena, inst, false);

                    const exit = try self.analyzeBody(dbg_blk.body, state, report_errors);

                    const res_refs = self.block_res_refs.fetchRemove(inst).?.value;
                    const res_ptr = self.block_res_ptr.fetchRemove(inst).?.value;
                    const res_heap = self.block_res_heap_ptr.fetchRemove(inst).?.value;
                    const res_arena = self.block_res_arena.fetchRemove(inst).?.value;
                    _ = self.block_res_guaranteed_non_err.fetchRemove(inst);
                    const join_opt = self.block_joins.fetchRemove(inst).?.value;
                    if (join_opt) |join_state| {
                        state.* = join_state;
                        try self.setInstRes(inst, res_refs);
                        if (res_ptr) |rp| try self.inst_ptr.put(self.arena, inst, rp);
                        if (res_heap) try self.inst_is_heap_ptr.put(self.arena, inst, true);
                        if (res_arena == true) try self.inst_is_arena_alloc.put(self.arena, inst, true);
                    } else if (exit == .terminated) {
                        return .terminated;
                    }
                },
                .@"try", .try_cold => {
                    const tr = air.unwrapTry(inst);
                    try self.propagateMetadata(inst, tr.error_union);
                    var err_state = try self.cloneState(state);
                    const saved_dbg = self.cur_dbg;
                    _ = try self.analyzeBody(tr.else_body, &err_state, report_errors);
                    self.cur_dbg = saved_dbg;
                    try self.activatePending(state, tr.error_union);
                },
                .try_ptr, .try_ptr_cold => {
                    const tp = air.unwrapTryPtr(inst);
                    try self.checkPtrAccess(state, tp.error_union_ptr, report_errors);
                    try self.propagateMetadata(inst, tp.error_union_ptr);
                    var err_state = try self.cloneState(state);
                    const saved_dbg = self.cur_dbg;
                    _ = try self.analyzeBody(tp.else_body, &err_state, report_errors);
                    self.cur_dbg = saved_dbg;
                    try self.activatePending(state, tp.error_union_ptr);
                },
                .cond_br => {
                    const cb = air.unwrapCondBr(inst);
                    const saved_dbg = self.cur_dbg;
                    const saved_known_err = self.known_err_inst;
                    var then_state = try self.cloneState(state);
                    const is_pop_trace = isPopErrTraceCondBr(self.air, cb);
                    var err_info: ?ErrBranchInfo = null;
                    if (!is_pop_trace) {
                        try self.refineOptionalCondition(cb.condition, &then_state, state);
                        err_info = try self.refineErrUnionCondition(cb.condition, &then_state, state);
                    }

                    const skip_then = if (err_info) |ei| ei.guaranteed_non_err and ei.err_branch_is_then else false;
                    const skip_else = if (err_info) |ei| ei.guaranteed_non_err and !ei.err_branch_is_then else false;

                    if (!skip_then) {
                        self.known_err_inst = if (err_info != null and err_info.?.err_branch_is_then) err_info.?.eu_inst else saved_known_err;
                        _ = try self.analyzeBody(cb.then_body, &then_state, report_errors);
                    }
                    if (!skip_else) {
                        self.cur_dbg = saved_dbg;
                        self.known_err_inst = if (err_info != null and !err_info.?.err_branch_is_then) err_info.?.eu_inst else saved_known_err;
                        _ = try self.analyzeBody(cb.else_body, state, report_errors);
                    }
                    self.known_err_inst = saved_known_err;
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

                    var iter: usize = 0;
                    const max_iters: usize = 8;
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
                            if (!(try self.joinStateInto(&header_state, &repeat_state))) break;
                            if (iter + 1 == max_iters) widenState(&header_state, &repeat_state);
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
                .unreach, .trap => return .terminated,

                else => {},
            }
        }
        return .fallthrough;
    }

    fn findEmbeddedContainer(self: *const Checker, aidx: u32, path: FieldPath) ?EmbeddedContainer {
        if (aidx >= self.allocs.items.len) return null;
        for (self.allocs.items[aidx].embedded_containers) |ec| {
            if (ec.path.eql(path)) return ec;
        }
        return null;
    }

    fn isInsideContainer(self: *const Checker, aidx: u32, path: FieldPath) bool {
        if (aidx >= self.allocs.items.len) return false;
        if (self.allocs.items[aidx].container_kind != null) return true;
        for (self.allocs.items[aidx].embedded_containers) |ec| {
            if (ec.path.isStrictPrefix(path)) return true;
        }
        return false;
    }

    fn deriveStructFieldPtr(
        self: *Checker,
        inst: Air.Inst.Index,
        base_ref: Air.Inst.Ref,
        field_idx: u32,
    ) Allocator.Error!void {
        if (self.isHeapPtr(base_ref)) {
            if (self.getInstPtr(base_ref)) |po| {
                if (po == .heap) {
                    const hp = po.heap;
                    try self.inst_ptr.put(self.arena, inst, .{ .heap = .{
                        .refs = hp.refs,
                        .path = hp.path.push(field_idx),
                    } });
                    try self.inst_is_heap_ptr.put(self.arena, inst, true);
                    try self.setInstRes(inst, hp.refs);
                    return;
                }
            }
            const refs = self.getInstRes(base_ref);
            try self.inst_ptr.put(self.arena, inst, .{ .heap = .{
                .refs = refs,
                .path = (FieldPath{}).push(field_idx),
            } });
            try self.inst_is_heap_ptr.put(self.arena, inst, true);
            try self.setInstRes(inst, refs);
            return;
        }
        if (self.getInstPtr(base_ref)) |po| {
            switch (po) {
                .heap => |hp| {
                    try self.inst_ptr.put(self.arena, inst, .{ .heap = .{
                        .refs = hp.refs,
                        .path = hp.path.push(field_idx),
                    } });
                    try self.inst_is_heap_ptr.put(self.arena, inst, true);
                    try self.setInstRes(inst, hp.refs);
                },
                .slot => |sp| {
                    const next_path = if (sp.is_container_field or
                        (sp.alloc_idx < self.allocs.items.len and self.allocs.items[sp.alloc_idx].container_kind != null))
                        sp.path
                    else
                        sp.path.push(field_idx);
                    const is_container = sp.is_container_field or self.isInsideContainer(sp.alloc_idx, next_path);
                    try self.inst_ptr.put(self.arena, inst, .{
                        .slot = .{
                            .alloc_idx = sp.alloc_idx,
                            .path = next_path,
                            .is_container_field = is_container,
                            .is_slice_meta = sp.is_slice_meta,
                        },
                    });
                },
                .arg_or_global => {
                    try self.inst_ptr.put(self.arena, inst, .arg_or_global);
                },
            }
        } else if (self.isGlobalPtrRef(base_ref)) {
            try self.inst_ptr.put(self.arena, inst, .arg_or_global);
        }
    }

    fn bindAggregateIntoPath(
        self: *Checker,
        state: *AnalysisState,
        bindings_ptr: *[]const SlotBinding,
        from_slot: ?u32,
        var_name: ?[:0]const u8,
        allow_overwrite_leak: bool,
        aidx_opt: ?u32,
        path: FieldPath,
        rhs: Air.Inst.Ref,
        clear_first: bool,
        depth: u8,
        report_errors: bool,
    ) Zcu.SemaError!void {
        if (depth >= 8) return;
        const ip = &self.zcu.intern_pool;

        if (aidx_opt) |aidx| {
            if (self.isArenaAllocRef(rhs)) {
                try self.markSlotArenaPath(state, aidx, path);
            } else if (isMemAllocatorType(self.air.typeOf(rhs, ip), self.zcu)) {
                try self.clearSlotArenaPath(state, aidx, path);
            }
        }

        if (rhs.toIndex()) |rhs_inst| {
            if (self.inst_agg_elems.get(rhs_inst)) |elems| {
                if (clear_first) {
                    var all_refs: std.ArrayList(ResRef) = .empty;
                    for (self.getInstRes(rhs)) |rr| {
                        try all_refs.append(self.arena, rr);
                    }
                    try self.setBindingsAtPath(
                        state,
                        bindings_ptr,
                        from_slot,
                        var_name,
                        allow_overwrite_leak,
                        path,
                        all_refs.items,
                        true,
                        report_errors,
                    );
                    // Remove temporary whole-path entries so individual field paths are stored cleanly.
                    var kept: std.ArrayList(SlotBinding) = .empty;
                    for (bindings_ptr.*) |sb| {
                        if (!path.overlap(sb.path)) try kept.append(self.arena, sb);
                    }
                    bindings_ptr.* = kept.items;
                }
                for (elems, 0..) |el, fi| {
                    try self.bindAggregateIntoPath(
                        state,
                        bindings_ptr,
                        from_slot,
                        var_name,
                        false,
                        aidx_opt,
                        path.push(@intCast(fi)),
                        el,
                        false,
                        depth + 1,
                        report_errors,
                    );
                }
                return;
            }
            if (self.inst_loaded_bindings.get(rhs_inst)) |lbs| {
                if (clear_first) {
                    var all_refs: std.ArrayList(ResRef) = .empty;
                    for (lbs) |lb| try all_refs.append(self.arena, .{
                        .res_id = lb.res_id,
                        .is_borrowed_view = lb.is_borrowed_view,
                        .is_conditional = lb.is_conditional,
                    });
                    try self.setBindingsAtPath(
                        state,
                        bindings_ptr,
                        from_slot,
                        var_name,
                        allow_overwrite_leak,
                        path,
                        all_refs.items,
                        true,
                        report_errors,
                    );
                    var kept: std.ArrayList(SlotBinding) = .empty;
                    for (bindings_ptr.*) |sb| {
                        if (!path.overlap(sb.path)) try kept.append(self.arena, sb);
                    }
                    bindings_ptr.* = kept.items;
                }
                for (lbs) |lb| {
                    var target_path = path;
                    for (0..lb.path.len) |i| target_path = target_path.push(lb.path.indices[i]);
                    const single = [1]ResRef{.{
                        .res_id = lb.res_id,
                        .is_borrowed_view = lb.is_borrowed_view,
                        .is_conditional = lb.is_conditional,
                    }};
                    try self.setBindingsAtPath(state, bindings_ptr, from_slot, var_name, false, target_path, &single, false, false);
                }
                return;
            }
        }

        const rhs_refs = self.getInstRes(rhs);
        if (rhs_refs.len == 0) {
            if (aidx_opt) |aidx| {
                const container_id: ?ResId = if (path.len == 0)
                    self.allocs.items[aidx].container_res
                else if (self.findEmbeddedContainer(aidx, path)) |ec|
                    ec.res_id
                else
                    null;

                if (container_id) |cid| {
                    // Check if re-assigning `.empty` over an already-live container in this slot.
                    var already_bound = false;
                    for (bindings_ptr.*) |sb| {
                        if (sb.path.eql(path) and sb.res_id == cid) {
                            already_bound = true;
                            break;
                        }
                    }
                    if (already_bound) {
                        const cur_entry = effectiveState(state, .{ .res_id = cid, .from_slot = aidx });
                        if (report_errors and self.shouldTrackRes(cid) and cur_entry.state.alive) {
                            return self.reportLeak(cid, cur_entry, self.diagLoc());
                        }
                        try self.markResourceResetUnalloc(state, cid);
                    }
                    const c_ref = [1]ResRef{.{ .res_id = cid, .from_slot = aidx }};
                    try self.setBindingsAtPath(
                        state,
                        bindings_ptr,
                        from_slot,
                        var_name,
                        allow_overwrite_leak,
                        path,
                        &c_ref,
                        clear_first,
                        report_errors,
                    );
                    return;
                }
            }
        }

        try self.setBindingsAtPath(
            state,
            bindings_ptr,
            from_slot,
            var_name,
            allow_overwrite_leak,
            path,
            rhs_refs,
            clear_first,
            report_errors,
        );
    }

    fn markSlotArenaPath(self: *Checker, state: *AnalysisState, aidx: u32, path: FieldPath) Allocator.Error!void {
        if (aidx >= state.slot_arena_paths.len) return;
        for (state.slot_arena_paths[aidx]) |existing| {
            if (existing.eql(path)) return;
        }
        var list: std.ArrayList(FieldPath) = .empty;
        try list.appendSlice(self.arena, state.slot_arena_paths[aidx]);
        try list.append(self.arena, path);
        state.slot_arena_paths[aidx] = list.items;
    }

    fn clearSlotArenaPath(self: *Checker, state: *AnalysisState, aidx: u32, path: FieldPath) Allocator.Error!void {
        if (aidx >= state.slot_arena_paths.len) return;
        const old = state.slot_arena_paths[aidx];
        if (old.len == 0) return;
        var list: std.ArrayList(FieldPath) = .empty;
        for (old) |existing| {
            if (!path.overlap(existing)) try list.append(self.arena, existing);
        }
        state.slot_arena_paths[aidx] = list.items;
    }

    fn hasSlotArenaPath(state: *const AnalysisState, aidx: u32, path: FieldPath) bool {
        if (aidx >= state.slot_arena_paths.len) return false;
        for (state.slot_arena_paths[aidx]) |existing| {
            if (existing.eql(path)) return true;
        }
        return false;
    }

    fn handleStore(
        self: *Checker,
        state: *AnalysisState,
        lhs: Air.Inst.Ref,
        rhs: Air.Inst.Ref,
        report_errors: bool,
    ) Zcu.SemaError!void {
        const dst_opt = self.getInstPtr(lhs);
        if (dst_opt == null) {
            if (self.isGlobalPtrRef(lhs)) {
                try self.checkRefUse(state, rhs, report_errors);
                for (self.getInstRes(rhs)) |rr| {
                    if (!rr.is_borrowed_view and !rr.is_conditional) {
                        try self.checkHeapFieldsNotFreed(state, rr.res_id, report_errors, 0);
                        try self.markResourceTransferred(state, rr.res_id);
                    }
                }
            }
            return;
        }

        switch (dst_opt.?) {
            .heap => |hp| {
                try self.checkPtrAccess(state, lhs, report_errors);
                for (hp.refs) |hrr| {
                    if (hrr.res_id < state.heap_fields.len and hp.path.len > 0) {
                        try self.bindAggregateIntoPath(
                            state,
                            &state.heap_fields[hrr.res_id],
                            null,
                            self.resources.items[hrr.res_id].var_name,
                            true,
                            null,
                            hp.path,
                            rhs,
                            true,
                            0,
                            report_errors,
                        );
                    }
                }
            },
            .arg_or_global => {
                try self.checkRefUse(state, rhs, report_errors);
                for (self.getInstRes(rhs)) |rr| {
                    if (!rr.is_borrowed_view and !rr.is_conditional) {
                        try self.checkHeapFieldsNotFreed(state, rr.res_id, report_errors, 0);
                        try self.markResourceTransferred(state, rr.res_id);
                    }
                }
            },
            .slot => |sp| {
                if (sp.is_container_field or sp.is_slice_meta) {
                    try self.checkPtrAccess(state, lhs, report_errors);
                    return;
                }
                const aidx = sp.alloc_idx;
                if (aidx >= self.allocs.items.len) return;
                if (sp.path.len == 0) {
                    if (self.getInstPtr(rhs)) |rp| {
                        if (rp == .slot or rp == .arg_or_global) {
                            state.slot_ptrs[aidx] = rp;
                        } else {
                            state.slot_ptrs[aidx] = null;
                        }
                    } else if (self.isGlobalPtrRef(rhs)) {
                        state.slot_ptrs[aidx] = .arg_or_global;
                    } else {
                        state.slot_ptrs[aidx] = null;
                    }
                }
                const meta = self.allocs.items[aidx];
                try self.bindAggregateIntoPath(
                    state,
                    &state.slots[aidx],
                    aidx,
                    meta.var_name,
                    !meta.is_ret_ptr,
                    aidx,
                    sp.path,
                    rhs,
                    true,
                    0,
                    report_errors,
                );
            },
        }
    }

    fn handleLoad(
        self: *Checker,
        state: *const AnalysisState,
        inst: Air.Inst.Index,
        ptr: Air.Inst.Ref,
        report_errors: bool,
    ) Zcu.SemaError!void {
        const ip = &self.zcu.intern_pool;

        const src_ptr = self.getInstPtr(ptr) orelse {
            if (self.isHeapPtr(ptr)) {
                try self.checkPtrAccess(state, ptr, report_errors);
            }
            return;
        };

        switch (src_ptr) {
            .heap => |hp| {
                try self.checkPtrAccess(state, ptr, report_errors);
                if (hp.path.len > 0) {
                    var loaded_refs: std.ArrayList(ResRef) = .empty;
                    var has_heap_alloc = false;
                    for (hp.refs) |hrr| {
                        if (hrr.res_id < state.heap_fields.len) {
                            for (state.heap_fields[hrr.res_id]) |sb| {
                                if (hp.path.overlap(sb.path)) {
                                    try self.appendUniqueResRef(&loaded_refs, .{
                                        .res_id = sb.res_id,
                                        .is_borrowed_view = sb.is_borrowed_view,
                                        .is_conditional = sb.is_conditional,
                                    });
                                    if (self.resources.items[sb.res_id].kind == .heap_alloc) {
                                        has_heap_alloc = true;
                                    }
                                }
                            }
                        }
                    }
                    if (loaded_refs.items.len > 0) {
                        try self.setInstRes(inst, loaded_refs.items);
                        if (has_heap_alloc and isTypedPtrOrSlice(self.air.typeOfIndex(inst, ip), self.zcu)) {
                            try self.inst_ptr.put(self.arena, inst, .{ .heap = .{
                                .refs = loaded_refs.items,
                                .path = .{},
                            } });
                            try self.inst_is_heap_ptr.put(self.arena, inst, true);
                        }
                    }
                }
            },
            .arg_or_global => {},
            .slot => |sp| {
                const aidx = sp.alloc_idx;
                if (aidx >= state.slots.len) return;

                if (sp.is_container_field or sp.is_slice_meta) {
                    try self.checkPtrAccess(state, ptr, report_errors);
                    if (self.air.typeOfIndex(inst, ip).isSlice(self.zcu)) {
                        var view_refs: std.ArrayList(ResRef) = .empty;
                        for (state.slots[aidx]) |sb| {
                            if (!sb.path.overlap(sp.path)) continue;
                            if (self.resources.items[sb.res_id].kind != .array_list) continue;
                            try view_refs.append(self.arena, .{
                                .res_id = sb.res_id,
                                .from_slot = aidx,
                                .is_borrowed_view = true,
                                .has_epoch = !sb.state.freed,
                                .epoch_at_load = state.res[sb.res_id].free_epoch,
                            });
                        }
                        try self.setInstRes(inst, view_refs.items);
                        if (view_refs.items.len > 0) {
                            try self.inst_ptr.put(self.arena, inst, .{ .heap = .{
                                .refs = view_refs.items,
                                .path = .{},
                            } });
                            try self.inst_is_heap_ptr.put(self.arena, inst, true);
                        }
                    }
                    return;
                }

                if (hasSlotArenaPath(state, aidx, sp.path) and
                    isMemAllocatorType(self.air.typeOfIndex(inst, ip), self.zcu))
                {
                    try self.inst_is_arena_alloc.put(self.arena, inst, true);
                }

                var loaded_refs: std.ArrayList(ResRef) = .empty;
                var loaded_bindings: std.ArrayList(SlotBinding) = .empty;
                var has_heap_alloc = false;
                for (state.slots[aidx]) |sb| {
                    if (sp.path.overlap(sb.path)) {
                        try self.appendUniqueResRef(&loaded_refs, .{
                            .res_id = sb.res_id,
                            .from_slot = aidx,
                            .slot_path = sb.path,
                            .is_borrowed_view = sb.is_borrowed_view,
                            .is_conditional = sb.is_conditional,
                            .has_epoch = !sb.state.freed,
                            .epoch_at_load = state.res[sb.res_id].free_epoch,
                        });
                        if (sb.path.len > sp.path.len) {
                            var sub = sb;
                            sub.path = sb.path.stripPrefix(sp.path.len);
                            try loaded_bindings.append(self.arena, sub);
                        }
                        if (self.resources.items[sb.res_id].kind == .heap_alloc) {
                            has_heap_alloc = true;
                        }
                    }
                }
                if (loaded_bindings.items.len > 0) {
                    try self.inst_loaded_bindings.put(self.arena, inst, loaded_bindings.items);
                }
                if (loaded_refs.items.len > 0) {
                    try self.setInstRes(inst, loaded_refs.items);
                    const loaded_ty = self.air.typeOfIndex(inst, ip);
                    if (has_heap_alloc and isTypedPtrOrSlice(loaded_ty, self.zcu)) {
                        try self.inst_ptr.put(self.arena, inst, .{ .heap = .{
                            .refs = loaded_refs.items,
                            .path = .{},
                        } });
                        try self.inst_is_heap_ptr.put(self.arena, inst, true);
                    }
                } else if (sp.path.len == 0) {
                    if (state.slot_ptrs[aidx]) |saved_ptr| {
                        if (self.air.typeOfIndex(inst, ip).zigTypeTag(self.zcu) == .pointer) {
                            try self.inst_ptr.put(self.arena, inst, saved_ptr);
                        }
                    }
                }
            },
        }
    }

    fn ensureSlotContainerRes(self: *Checker, state: *AnalysisState, ref: Air.Inst.Ref) Allocator.Error!?ResId {
        if (self.getInstPtr(ref)) |po| {
            if (po == .slot) {
                const aidx = po.slot.alloc_idx;
                const path = po.slot.path;
                if (aidx < state.slots.len) {
                    for (state.slots[aidx]) |sb| {
                        if (sb.path.eql(path)) return sb.res_id;
                    }
                    const cid_opt: ?ResId = if (path.len == 0)
                        self.allocs.items[aidx].container_res
                    else if (self.findEmbeddedContainer(aidx, path)) |ec|
                        ec.res_id
                    else
                        null;
                    if (cid_opt) |cid| {
                        var list: std.ArrayList(SlotBinding) = .empty;
                        try list.appendSlice(self.arena, state.slots[aidx]);
                        try list.append(self.arena, .{
                            .path = path,
                            .res_id = cid,
                            .state = state.res[cid].state,
                            .free_loc = state.res[cid].free_loc,
                        });
                        state.slots[aidx] = list.items;
                        return cid;
                    }
                }
            }
        }
        const refs = self.getInstRes(ref);
        if (refs.len > 0) return refs[0].res_id;
        return null;
    }

    fn argsHaveArenaAllocator(self: *const Checker, args: []const Air.Inst.Ref) bool {
        const ip = &self.zcu.intern_pool;
        for (args) |arg| {
            if (isMemAllocatorType(unwrapOptAndErr(self.air.typeOf(arg, ip), self.zcu), self.zcu) and
                self.isArenaAllocRef(arg))
            {
                return true;
            }
        }
        return false;
    }

    fn registerPendingCall(
        self: *Checker,
        state: *AnalysisState,
        inst: Air.Inst.Index,
        rid: ResId,
        pc: PendingCall,
        activate_now: bool,
    ) Allocator.Error!void {
        state.res[rid].pending = true;
        try self.pending_calls.put(self.arena, inst, pc);
        try self.pending_by_res.put(self.arena, rid, pc);
        if (activate_now) {
            try self.activatePending(state, inst.toRef());
        }
    }

    fn handleCall(
        self: *Checker,
        state: *AnalysisState,
        inst: Air.Inst.Index,
        callee: Air.Inst.Ref,
        args: []const Air.Inst.Ref,
        report_errors: bool,
    ) Zcu.SemaError!void {
        const ip = &self.zcu.intern_pool;
        const ret_ty = self.air.typeOfIndex(inst, ip);
        const method = self.classifyCallee(callee, args, ret_ty);
        const loc = self.diagLoc();
        const ret_is_fallible = ret_ty.zigTypeTag(self.zcu) == .error_union or ret_ty.zigTypeTag(self.zcu) == .optional;
        const arena_backed = self.argsHaveArenaAllocator(args);

        switch (method) {
            .allocator_free => {
                if (args.len >= 1) try self.checkRefUse(state, args[0], report_errors);
                if (args.len >= 2) {
                    var free_refs: std.ArrayList(ResRef) = .empty;
                    try self.collectArgResRefs(state, args[1], false, &free_refs);
                    try self.freeResRefs(state, free_refs.items, report_errors);
                }
                return;
            },
            .arena_deinit, .list_deinit => {
                if (args.len >= 1) {
                    if (try self.ensureSlotContainerRes(state, args[0])) |cid| {
                        const arr = [1]ResRef{.{
                            .res_id = cid,
                            .from_slot = if (self.getInstPtr(args[0])) |po| (if (po == .slot) po.slot.alloc_idx else null) else null,
                        }};
                        try self.freeResRefs(state, &arr, report_errors);
                    }
                }
                return;
            },
            .arena_allocator => {
                if (args.len >= 1) {
                    if (try self.ensureSlotContainerRes(state, args[0])) |cid| {
                        const entry = effectiveState(state, .{ .res_id = cid });
                        if (entry.state.freed and report_errors and self.shouldTrackRes(cid)) {
                            return self.reportUaf(cid, entry);
                        }
                        if (self.shouldTrackRes(cid) and state.res[cid].state.unalloc and !state.res[cid].state.alive) {
                            setResourceState(state, cid, .{ .alive = true }, state.res[cid].alloc_loc orelse loc, null);
                            try self.updateAllForResource(state, cid, .{ .alive = true }, null);
                        }
                    } else {
                        try self.checkRefUse(state, args[0], report_errors);
                    }
                }
                try self.inst_is_arena_alloc.put(self.arena, inst, true);
                return;
            },
            .arena_reset => {
                if (args.len >= 1) {
                    try self.checkRefUse(state, args[0], report_errors);
                }
                return;
            },
            .allocator_alloc, .zest_alloc_helper => {
                for (args) |arg| try self.checkRefUse(state, arg, report_errors);
                if (!self.cur_is_zest) return;
                const pair = self.call_res_pairs.get(inst) orelse return;
                const rid = pair.cur;
                const payload_ty = if (ret_ty.zigTypeTag(self.zcu) == .error_union) ret_ty.errorUnionPayload(self.zcu) else ret_ty;
                self.resources.items[rid].from_optional_call = payload_ty.zigTypeTag(self.zcu) == .optional;
                const single = try self.arena.alloc(ResRef, 1);
                single[0] = .{ .res_id = rid };
                try self.setInstRes(inst, single);
                if (isTypedPtrOrSlice(ret_ty, self.zcu)) {
                    try self.inst_ptr.put(self.arena, inst, .{ .heap = .{ .refs = single, .path = .{} } });
                    try self.inst_is_heap_ptr.put(self.arena, inst, true);
                }
                if (arena_backed) return;
                try self.checkLoopSiteLeak(state, pair, loc, true, report_errors);
                try self.registerPendingCall(state, inst, rid, .{
                    .res_id = rid,
                    .consumed = &.{},
                    .kind = .alloc_res,
                    .loc = loc,
                    .is_arena_backed = false,
                }, !ret_is_fallible);
                return;
            },
            .allocator_realloc => {
                if (!self.cur_is_zest) return;
                var old_refs: std.ArrayList(ResRef) = .empty;
                if (args.len >= 2) {
                    try self.collectArgResRefs(state, args[1], false, &old_refs);
                    try self.checkResRefsNotFreed(state, old_refs.items, report_errors);
                }
                const pair = self.call_res_pairs.get(inst) orelse return;
                const rid = pair.cur;
                const single = try self.arena.alloc(ResRef, 1);
                single[0] = .{ .res_id = rid };
                try self.setInstRes(inst, single);
                if (isTypedPtrOrSlice(ret_ty, self.zcu)) {
                    try self.inst_ptr.put(self.arena, inst, .{ .heap = .{ .refs = single, .path = .{} } });
                    try self.inst_is_heap_ptr.put(self.arena, inst, true);
                }
                if (!arena_backed) {
                    var consumed_self = false;
                    for (old_refs.items) |rr| {
                        if (rr.res_id == rid) {
                            consumed_self = true;
                            break;
                        }
                    }
                    if (!consumed_self) {
                        try self.checkLoopSiteLeak(state, pair, loc, true, report_errors);
                    }
                }
                try self.registerPendingCall(state, inst, rid, .{
                    .res_id = rid,
                    .consumed = old_refs.items,
                    .kind = .realloc_res,
                    .loc = loc,
                    .is_arena_backed = arena_backed,
                }, !ret_is_fallible);
                return;
            },
            .arena_init => {
                if (!self.cur_is_zest) return;
                const pair = self.call_res_pairs.get(inst) orelse return;
                const rid = pair.cur;
                const single = try self.arena.alloc(ResRef, 1);
                single[0] = .{ .res_id = rid };
                try self.setInstRes(inst, single);
                try self.checkLoopSiteLeak(state, pair, loc, true, report_errors);
                try self.registerPendingCall(state, inst, rid, .{
                    .res_id = rid,
                    .consumed = &.{},
                    .kind = .container_alloc,
                    .loc = loc,
                    .is_arena_backed = false,
                }, true);
                return;
            },
            .list_init_managed => {
                if (!self.cur_is_zest) return;
                const pair = self.call_res_pairs.get(inst) orelse return;
                const rid = pair.cur;
                self.resources.items[rid].is_arena_backed = arena_backed;
                const single = try self.arena.alloc(ResRef, 1);
                single[0] = .{ .res_id = rid };
                try self.setInstRes(inst, single);
                return;
            },
            .list_init_capacity, .list_clone => {
                if (!self.cur_is_zest) return;
                if (method == .list_clone and args.len >= 1) {
                    try self.checkRefUse(state, args[0], report_errors);
                }
                const pair = self.call_res_pairs.get(inst) orelse return;
                const rid = pair.cur;
                self.resources.items[rid].is_arena_backed = arena_backed;
                const single = try self.arena.alloc(ResRef, 1);
                single[0] = .{ .res_id = rid };
                try self.setInstRes(inst, single);
                if (!arena_backed) {
                    try self.checkLoopSiteLeak(state, pair, loc, true, report_errors);
                    try self.registerPendingCall(state, inst, rid, .{
                        .res_id = rid,
                        .consumed = &.{},
                        .kind = .container_alloc,
                        .loc = loc,
                        .is_arena_backed = false,
                    }, !ret_is_fallible);
                }
                return;
            },
            .list_init_buffer => {
                return;
            },
            .list_from_owned_slice => {
                for (args) |arg| try self.checkRefUse(state, arg, report_errors);
                if (!self.cur_is_zest) return;
                for (args) |arg| {
                    for (self.getInstRes(arg)) |rr| {
                        if (!rr.is_borrowed_view and !rr.is_conditional) {
                            try self.checkHeapFieldsNotFreed(state, rr.res_id, report_errors, 0);
                            try self.markResourceTransferred(state, rr.res_id);
                        }
                    }
                }
                const pair = self.call_res_pairs.get(inst) orelse return;
                const rid = pair.cur;
                const single = try self.arena.alloc(ResRef, 1);
                single[0] = .{ .res_id = rid };
                try self.setInstRes(inst, single);
                if (!arena_backed) {
                    try self.checkLoopSiteLeak(state, pair, loc, true, report_errors);
                }
                try self.registerPendingCall(state, inst, rid, .{
                    .res_id = rid,
                    .consumed = &.{},
                    .kind = .container_alloc,
                    .loc = loc,
                    .is_arena_backed = arena_backed,
                }, true);
                return;
            },
            .list_to_owned_slice => {
                var cid_opt: ?ResId = null;
                var list_arena_backed = arena_backed;
                if (args.len >= 1) {
                    if (try self.ensureSlotContainerRes(state, args[0])) |cid| {
                        const entry = effectiveState(state, .{ .res_id = cid });
                        if (entry.state.freed and report_errors and self.shouldTrackRes(cid)) {
                            return self.reportUaf(cid, entry);
                        }
                        if (self.resources.items[cid].is_arena_backed) list_arena_backed = true;
                        cid_opt = cid;
                    }
                }
                if (!self.cur_is_zest) return;
                const pair = self.call_res_pairs.get(inst) orelse return;
                const rid = pair.cur;
                const single = try self.arena.alloc(ResRef, 1);
                single[0] = .{ .res_id = rid };
                try self.setInstRes(inst, single);
                if (isTypedPtrOrSlice(ret_ty, self.zcu)) {
                    try self.inst_ptr.put(self.arena, inst, .{ .heap = .{ .refs = single, .path = .{} } });
                    try self.inst_is_heap_ptr.put(self.arena, inst, true);
                }
                const consumed = if (cid_opt) |cid| blk: {
                    const arr = try self.arena.alloc(ResRef, 1);
                    arr[0] = .{ .res_id = cid };
                    break :blk arr;
                } else &.{};
                if (!list_arena_backed) {
                    try self.checkLoopSiteLeak(state, pair, loc, true, report_errors);
                }
                try self.registerPendingCall(state, inst, rid, .{
                    .res_id = rid,
                    .consumed = consumed,
                    .kind = .to_owned_slice,
                    .loc = loc,
                    .is_arena_backed = list_arena_backed,
                }, !ret_is_fallible);
                return;
            },
            .list_clear_and_free => {
                if (args.len >= 1) {
                    if (try self.ensureSlotContainerRes(state, args[0])) |cid| {
                        const entry = effectiveState(state, .{ .res_id = cid });
                        if (entry.state.freed and report_errors and self.shouldTrackRes(cid)) {
                            return self.reportUaf(cid, entry);
                        }
                        try self.markResourceResetUnalloc(state, cid);
                    }
                }
                return;
            },
            .list_move_to_unmanaged, .list_to_managed => {
                if (!self.cur_is_zest) return;
                var was_alive = false;
                var list_arena_backed = arena_backed;
                if (args.len >= 1) {
                    if (try self.ensureSlotContainerRes(state, args[0])) |cid| {
                        const entry = effectiveState(state, .{ .res_id = cid });
                        if (entry.state.freed and report_errors) {
                            return self.reportUaf(cid, entry);
                        }
                        was_alive = entry.state.alive;
                        if (self.resources.items[cid].is_arena_backed) list_arena_backed = true;
                        try self.markResourceResetUnalloc(state, cid);
                    }
                }
                const pair = self.call_res_pairs.get(inst) orelse return;
                const rid = pair.cur;
                self.resources.items[rid].is_arena_backed = list_arena_backed;
                const single = try self.arena.alloc(ResRef, 1);
                single[0] = .{ .res_id = rid };
                try self.setInstRes(inst, single);
                if (was_alive and !list_arena_backed) {
                    setResourceState(state, rid, .{ .alive = true }, loc, null);
                }
                return;
            },
            .list_alloc_mut => {
                if (args.len >= 1) {
                    for (args[1..]) |arg| try self.checkRefUse(state, arg, report_errors);
                    if (try self.ensureSlotContainerRes(state, args[0])) |cid| {
                        const entry = effectiveState(state, .{ .res_id = cid });
                        if (entry.state.freed and report_errors and self.shouldTrackRes(cid)) {
                            return self.reportUaf(cid, entry);
                        }
                        if (self.shouldTrackRes(cid) and !arena_backed and !self.resources.items[cid].is_arena_backed) {
                            const pc: PendingCall = .{
                                .res_id = cid,
                                .consumed = &.{},
                                .kind = .container_mut,
                                .loc = loc,
                                .is_arena_backed = false,
                            };
                            state.res[cid].pending = true;
                            try self.pending_calls.put(self.arena, inst, pc);
                            try self.pending_by_res.put(self.arena, cid, pc);
                            if (!ret_is_fallible) {
                                try self.activatePending(state, inst.toRef());
                            }
                        }
                    }
                }
                return;
            },
            .list_other, .other => {
                for (args) |arg| {
                    try self.checkRefUse(state, arg, report_errors);
                }
            },
        }
    }
};

pub fn checkFunc(
    zcu: *Zcu,
    func_index: InternPool.Index,
    air: *const Air,
    anal_unit: InternPool.AnalUnit,
) Zcu.SemaError!void {
    if (zcu.failed_analysis.contains(anal_unit)) return;

    const owner_nav = zcu.funcInfo(func_index).owner_nav;
    const is_zest = zcu.fileByIndex(zcu.navFileScopeIndex(owner_nav)).isZest();
    if (!is_zest) return;

    var arena_impl: std.heap.ArenaAllocator = .init(zcu.gpa);
    defer arena_impl.deinit();
    const arena = arena_impl.allocator();

    var checker: Checker = .{
        .arena = arena,
        .zcu = zcu,
        .air = air,
        .anal_unit = anal_unit,
        .cur_nav = owner_nav,
        .cur_is_zest = is_zest,
    };

    try checker.runPrePass();
    var state = try checker.initState();
    _ = try checker.analyzeBody(air.getMainBody(), &state, true);
}
