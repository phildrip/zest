//! Zest Pass 3: Affine ownership (~Copyable) — compile-time UAF, double-free, and leak checking over AIR.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Air = @import("Air.zig");
const InternPool = @import("InternPool.zig");
const Type = @import("Type.zig");
const Value = @import("Value.zig");
const Zcu = @import("Zcu.zig");
const Zir = std.zig.Zir;
const ZestCommon = @import("ZestCommon.zig");
const DbgLoc = ZestCommon.DbgLoc;
const Note = ZestCommon.Note;

const ResId = u32;

const ResKind = enum {
    heap_alloc,
    array_list,
    multi_array_list,
    hash_map,
    arena,

    fn isContainer(self: ResKind) bool {
        return self != .heap_alloc;
    }
};

const ResInfo = struct {
    kind: ResKind,
    alloc_loc: ?DbgLoc,
    var_name: ?[:0]const u8 = null,
    is_arena_backed: bool = false,
    arena_res: ?ResId = null,
    owner_is_zest: bool = true,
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
    arena_epoch: u32 = 0,
    arena_epoch_at_load: u32 = 0,
    arena_reset_loc: ?DbgLoc = null,
    pending: bool = false,
    transferred_to_arg: bool = false,
    freed_via_idempotent_deinit: bool = false,
    freed_in_wildcard_loop: bool = false,
};

const FieldPath = struct {
    indices: [8]u32 = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
    len: u8 = 0,
    wildcard_mask: u8 = 0,
    truncated: bool = false,

    fn push(self: FieldPath, idx: u32) FieldPath {
        var next = self;
        if (next.len < next.indices.len) {
            const bit = @as(u8, 1) << @intCast(next.len);
            next.wildcard_mask &= ~bit;
            next.indices[next.len] = idx;
            next.len += 1;
        } else {
            next.truncated = true;
        }
        return next;
    }

    fn pushWildcard(self: FieldPath) FieldPath {
        var next = self;
        if (next.len < next.indices.len) {
            const bit = @as(u8, 1) << @intCast(next.len);
            next.wildcard_mask |= bit;
            next.indices[next.len] = 0;
            next.len += 1;
        } else {
            next.truncated = true;
        }
        return next;
    }

    fn isWildcardAt(self: FieldPath, i: usize) bool {
        if (i >= self.indices.len) return true;
        return (self.wildcard_mask & (@as(u8, 1) << @intCast(i))) != 0;
    }

    fn hasWildcard(self: FieldPath) bool {
        return self.wildcard_mask != 0 or self.truncated;
    }

    fn eql(a: FieldPath, b: FieldPath) bool {
        if (a.len != b.len or a.truncated != b.truncated) return false;
        for (0..a.len) |i| {
            const aw = a.isWildcardAt(i);
            const bw = b.isWildcardAt(i);
            if (aw != bw) return false;
            if (!aw and a.indices[i] != b.indices[i]) return false;
        }
        return true;
    }

    fn overlap(a: FieldPath, b: FieldPath) bool {
        const common = @min(a.len, b.len);
        for (0..common) |i| {
            if (a.isWildcardAt(i) or b.isWildcardAt(i)) continue;
            if (a.indices[i] != b.indices[i]) return false;
        }
        return true;
    }

    fn isStrictPrefix(prefix: FieldPath, full: FieldPath) bool {
        if (prefix.truncated or prefix.len >= full.len) return false;
        for (0..prefix.len) |i| {
            if (prefix.isWildcardAt(i) or full.isWildcardAt(i)) continue;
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
            if (full.isWildcardAt(prefix_len + i)) {
                out.wildcard_mask |= (@as(u8, 1) << @intCast(i));
            }
        }
        out.len = rem;
        out.truncated = full.truncated;
        return out;
    }

    fn appendPath(self: FieldPath, suffix: FieldPath) FieldPath {
        var out = self;
        for (0..suffix.len) |i| {
            if (suffix.isWildcardAt(i)) {
                out = out.pushWildcard();
            } else {
                out = out.push(suffix.indices[i]);
            }
        }
        if (suffix.truncated) out.truncated = true;
        return out;
    }

    fn replaceLastStepWithWildcard(self: FieldPath) FieldPath {
        if (self.len == 0) return self.pushWildcard();
        var next = self;
        const idx = next.len - 1;
        next.wildcard_mask |= (@as(u8, 1) << @intCast(idx));
        next.indices[idx] = 0;
        return next;
    }

    fn endsWithWildcard(self: FieldPath) bool {
        return self.len > 0 and self.isWildcardAt(self.len - 1);
    }
};

const SlotBinding = struct {
    path: FieldPath = .{},
    res_id: ResId,
    state: ResState,
    free_loc: ?DbgLoc = null,
    is_borrowed_view: bool = false,
    is_conditional: bool = false,
    is_arena_borrow: bool = false,
    arena_epoch_at_load: u32 = 0,
    from_partial_select: bool = false,
    from_optional_call: bool = false,

    fn toResRef(
        sb: SlotBinding,
        from_slot: ?u32,
        slot_path: ?FieldPath,
        from_global: bool,
        has_epoch: bool,
        epoch_at_load: u32,
    ) ResRef {
        return .{
            .res_id = sb.res_id,
            .from_slot = from_slot,
            .slot_path = slot_path,
            .is_borrowed_view = sb.is_borrowed_view,
            .is_conditional = sb.is_conditional,
            .epoch_at_load = epoch_at_load,
            .has_epoch = has_epoch,
            .is_arena_borrow = sb.is_arena_borrow,
            .arena_epoch_at_load = sb.arena_epoch_at_load,
            .from_global = from_global,
            .from_partial_select = sb.from_partial_select,
            .from_optional_call = sb.from_optional_call,
        };
    }
};

const SlotPtrBinding = struct {
    path: FieldPath = .{},
    ptrs: []const PtrOrigin,
};

const SlotArenaBinding = struct {
    path: FieldPath = .{},
    arena_res: ?ResId = null,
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
    is_arena_borrow: bool = false,
    arena_epoch_at_load: u32 = 0,
    from_global: bool = false,
    from_partial_select: bool = false,
    from_wildcard_elem: bool = false,
    from_optional_call: bool = false,
};

const PtrOrigin = union(enum) {
    slot: struct {
        alloc_idx: u32,
        path: FieldPath,
        is_container_field: bool,
        is_slice_meta: bool,
        is_slice_len: bool = false,
        container_field_idx: ?u32 = null,
    },
    heap: struct {
        refs: []const ResRef,
        path: FieldPath,
    },
    global: struct {
        nav: InternPool.Nav.Index,
        path: FieldPath,
    },
    arg: void,

    fn eql(a: PtrOrigin, b: PtrOrigin) bool {
        return switch (a) {
            .arg => b == .arg,
            .global => |ag| b == .global and ag.nav == b.global.nav and ag.path.eql(b.global.path),
            .slot => |as| b == .slot and
                as.alloc_idx == b.slot.alloc_idx and
                as.path.eql(b.slot.path) and
                as.is_container_field == b.slot.is_container_field and
                as.is_slice_meta == b.slot.is_slice_meta and
                as.is_slice_len == b.slot.is_slice_len and
                as.container_field_idx == b.slot.container_field_idx,
            .heap => |ah| blk: {
                if (b != .heap) break :blk false;
                const bh = b.heap;
                if (!ah.path.eql(bh.path) or ah.refs.len != bh.refs.len) break :blk false;
                for (ah.refs, bh.refs) |ar, br| {
                    if (ar.res_id != br.res_id or
                        ar.is_borrowed_view != br.is_borrowed_view or
                        ar.is_conditional != br.is_conditional or
                        ar.is_arena_borrow != br.is_arena_borrow or
                        ar.arena_epoch_at_load != br.arena_epoch_at_load or
                        ar.from_global != br.from_global or
                        ar.from_slot != br.from_slot or
                        ar.has_epoch != br.has_epoch or
                        ar.epoch_at_load != br.epoch_at_load)
                    {
                        break :blk false;
                    }
                }
                break :blk true;
            },
        };
    }
};

const PendingKind = enum {
    alloc_res,
    realloc_res,
    container_alloc,
    container_mut,
    to_owned_slice,
    helper_call,
};

const PendingHelperAlloc = struct {
    res_id: ResId,
    is_conditional: bool = false,
};

const ContainerStoreKind = enum { elem, slice_of_elems, none };

const PendingCall = struct {
    res_id: ?ResId,
    consumed: []const ResRef,
    kind: PendingKind,
    loc: DbgLoc,
    is_arena_backed: bool = false,
    helper_allocs: []const PendingHelperAlloc = &.{},
    reset_pair: ?CallResPair = null,
    reset_slot_ptrs: []const PtrOrigin = &.{},
    pending_elem_container: ?Air.Inst.Ref = null,
    pending_elem_args: []const Air.Inst.Ref = &.{},
    pending_elem_store_kind: ContainerStoreKind = .none,
    pending_elem_report: bool = false,
};

const CallResPair = struct {
    cur: ResId,
    prev: ResId,
};

const HelperCallRes = struct {
    ret_allocs: []const CallResPair = &.{},
    ret_heap_fields: []const CallResPair = &.{},
    out_param_allocs: []const CallResPair = &.{},
};

const ZirParamFree = struct {
    param_idx: u16,
    path: FieldPath = .{},
    is_guarded: bool = false,
    is_comptime_guarded: bool = false,
};

const ZirParamMut = struct {
    param_idx: u16,
    path: FieldPath = .{},
};

const ZirParamTransfer = struct {
    param_idx: u16,
    dst_param_idx: ?u16 = null,
};

const ZirParamAlloc = struct {
    param_idx: u16,
    path: FieldPath = .{},
    kind: ResKind = .heap_alloc,
    arena_param: ?u16 = null,
    is_conditional: bool = false,
};

const ZirRetHeapField = struct {
    ret_alloc_idx: u32,
    path: FieldPath,
    kind: ResKind = .heap_alloc,
    is_conditional: bool = false,
};

const ZirRetAlloc = struct {
    path: FieldPath = .{},
    kind: ResKind = .heap_alloc,
    is_heap_ptr: bool = false,
    arena_param: ?u16 = null,
    is_conditional: bool = false,
};

const ZirCalleeSummary = struct {
    freed_params: []const ZirParamFree = &.{},
    mut_params: []const ZirParamMut = &.{},
    transferred_params: []const ZirParamTransfer = &.{},
    out_param_allocs: []const ZirParamAlloc = &.{},
    ret_allocs: []const ZirRetAlloc = &.{},
    ret_heap_fields: []const ZirRetHeapField = &.{},
    is_idempotent_deinit: bool = false,
};

const AnalysisState = struct {
    res: []ResEntry,
    slots: [][]const SlotBinding,
    heap_fields: [][]const SlotBinding,
    global_bindings: [][]const SlotBinding,
    slot_arena_bindings: [][]const SlotArenaBinding,
    slot_ptrs: [][]const SlotPtrBinding,
    heap_ptrs: [][]const SlotPtrBinding,
    global_ptrs: [][]const SlotPtrBinding,
};

const InstVal = struct {
    res: []const ResRef = &.{},
    ptrs: []const PtrOrigin = &.{},
    is_heap_ptr: bool = false,
    is_sliced_view: bool = false,
    is_elem_ptr: bool = false,
    is_arena_alloc: ?bool = null,
    arena_res: ?ResId = null,
    guaranteed_non_err: bool = false,
    agg_elems: []const Air.Inst.Ref = &.{},
    loaded_bindings: []const SlotBinding = &.{},
    loaded_ptr_bindings: []const SlotPtrBinding = &.{},
    loaded_arena_bindings: []const SlotArenaBinding = &.{},

    fn isEmpty(v: InstVal) bool {
        return v.res.len == 0 and
            v.ptrs.len == 0 and
            !v.is_heap_ptr and
            !v.is_sliced_view and
            !v.is_elem_ptr and
            v.is_arena_alloc == null and
            v.arena_res == null and
            !v.guaranteed_non_err and
            v.agg_elems.len == 0 and
            v.loaded_bindings.len == 0 and
            v.loaded_ptr_bindings.len == 0 and
            v.loaded_arena_bindings.len == 0;
    }
};

const BlockJoin = struct {
    state: ?AnalysisState = null,
    res: InstVal = .{},
};

const ExitKind = enum {
    terminated,
    fallthrough,
};

const DbgPos = ZestCommon.DbgPos;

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
    list_mut_noalloc,
    list_view_ret,
    list_pop_remove,
    list_other,
    mal_init_capacity,
    mal_clone,
    mal_deinit,
    mal_to_owned_slice,
    mal_clear_and_free,
    mal_alloc_mut,
    mal_mut_noalloc,
    mal_items,
    mal_slice,
    mal_slice_deinit,
    mal_slice_to_mal,
    mal_other,
    hm_init,
    hm_clone,
    hm_deinit,
    hm_clear_and_free,
    hm_move,
    hm_alloc_mut,
    hm_mut_noalloc,
    hm_view_ret,
    hm_fetch_remove,
    hm_other,
    pool_insert,
    pool_get,
    pool_get_mut,
    pool_remove,
    pool_len,
    zest_callee,
    indirect_call,
    other,
};

const InlineAllocKind = enum { alloc, free, realloc, helper };

const Checker = struct {
    arena: Allocator,
    zcu: *Zcu,
    air: *const Air,
    anal_unit: InternPool.AnalUnit,
    cur_nav: InternPool.Nav.Index,
    cur_dbg: ?DbgPos = null,
    cur_is_zest: bool,
    enclosing_is_zest: bool,
    cur_inline_alloc_kind: ?InlineAllocKind = null,
    zest_call_loc: ?DbgLoc = null,
    known_err_inst: ?Air.Inst.Index = null,

    resources: std.ArrayList(ResInfo) = .empty,
    allocs: std.ArrayList(AllocSlotMeta) = .empty,
    alloc_indices: std.AutoHashMapUnmanaged(Air.Inst.Index, u32) = .empty,
    globals: std.ArrayList(InternPool.Nav.Index) = .empty,
    global_indices: std.AutoHashMapUnmanaged(InternPool.Nav.Index, u32) = .empty,
    call_res_pairs: std.AutoHashMapUnmanaged(Air.Inst.Index, CallResPair) = .empty,
    reset_res_pairs: std.AutoHashMapUnmanaged(Air.Inst.Index, CallResPair) = .empty,
    heap_embedded_containers: std.AutoHashMapUnmanaged(ResId, []const EmbeddedContainer) = .empty,
    global_embedded_containers: std.AutoHashMapUnmanaged(u32, []const EmbeddedContainer) = .empty,
    can_contain_container_cache: std.AutoHashMapUnmanaged(InternPool.Index, bool) = .empty,
    helper_call_res: std.AutoHashMapUnmanaged(Air.Inst.Index, HelperCallRes) = .empty,
    zir_summaries: std.AutoHashMapUnmanaged(InternPool.Index, ?ZirCalleeSummary) = .empty,
    pending_by_res: std.AutoHashMapUnmanaged(ResId, PendingCall) = .empty,

    // Per-SSA instruction provenance
    inst_vals: std.AutoHashMapUnmanaged(Air.Inst.Index, InstVal) = .empty,
    pending_calls: std.AutoHashMapUnmanaged(Air.Inst.Index, PendingCall) = .empty,

    // Control-flow join tables
    block_joins: std.AutoHashMapUnmanaged(Air.Inst.Index, BlockJoin) = .empty,
    loop_repeats: std.AutoHashMapUnmanaged(Air.Inst.Index, ?AnalysisState) = .empty,

    fn currentLoc(self: *const Checker) DbgLoc {
        return ZestCommon.makeDbgLoc(self.cur_nav, self.cur_dbg);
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

    const isMemAllocatorType = ZestCommon.isMemAllocatorType;
    const isArenaAllocatorType = ZestCommon.isArenaAllocatorType;
    const isArrayListType = ZestCommon.isArrayListStruct;
    const isMultiArrayListType = ZestCommon.isMultiArrayListStruct;
    const isMultiArrayListSliceType = ZestCommon.isMultiArrayListSliceStruct;
    const isHashMapType = ZestCommon.isHashMapStruct;
    const isPoolType = ZestCommon.isPoolStruct;
    const unwrapOptAndErr = ZestCommon.unwrapOptAndErr;
    const isTypedPtrOrSlice = ZestCommon.isTypedPtrOrSlice;
    const resolveCalleeNav = ZestCommon.resolveOrigCalleeNav;

    fn unwrapPtrOnce(ty: Type, zcu: *const Zcu) Type {
        const u = unwrapOptAndErr(ty, zcu);
        if (ZestCommon.isPoisonOrNone(u)) return u;
        if (u.zigTypeTag(zcu) == .pointer and u.ptrSize(zcu) == .one) {
            return u.childType(zcu);
        }
        return u;
    }

    fn unwrapSliceElemType(ty: Type, zcu: *Zcu) ?Type {
        const u = unwrapOptAndErr(ty, zcu);
        if (ZestCommon.isPoisonOrNone(u)) return null;
        if (u.zigTypeTag(zcu) == .pointer) {
            if (u.ptrSize(zcu) == .slice or u.ptrSize(zcu) == .many) {
                return u.childType(zcu);
            }
            if (u.ptrSize(zcu) == .one) {
                const c = u.childType(zcu);
                if (c.zigTypeTag(zcu) == .array or c.zigTypeTag(zcu) == .vector) {
                    return c.childType(zcu);
                }
            }
        } else if (u.zigTypeTag(zcu) == .array or u.zigTypeTag(zcu) == .vector) {
            return u.childType(zcu);
        }
        return null;
    }

    fn typeCanContainPtrs(ty: Type, zcu: *Zcu, depth: u8) bool {
        if (depth >= 8) return true;
        if (ZestCommon.isPoisonOrNone(ty)) return false;
        const ip = &zcu.intern_pool;
        return switch (ty.zigTypeTag(zcu)) {
            .pointer => true,
            .optional => typeCanContainPtrs(ty.optionalChild(zcu), zcu, depth + 1),
            .error_union => typeCanContainPtrs(ty.errorUnionPayload(zcu), zcu, depth + 1),
            .array, .vector => typeCanContainPtrs(ty.childType(zcu), zcu, depth + 1),
            .@"struct" => {
                const st = ip.loadStructType(ty.toIntern());
                if (!st.want_layout or !ZestCommon.structFieldsAreResolved(st, ip)) return true;
                for (st.field_types.get(ip)) |ft_ip| {
                    if (typeCanContainPtrs(Type.fromInterned(ft_ip), zcu, depth + 1)) return true;
                }
                return false;
            },
            .@"union" => {
                const un = ip.loadUnionType(ty.toIntern());
                if (!ZestCommon.unionFieldsAreResolved(un, ip)) return true;
                for (un.field_types.get(ip)) |ft_ip| {
                    if (typeCanContainPtrs(Type.fromInterned(ft_ip), zcu, depth + 1)) return true;
                }
                return false;
            },
            else => false,
        };
    }

    fn containerStoreKindForCallee(zcu: *Zcu, callee: Air.Inst.Ref) ContainerStoreKind {
        const nav = resolveCalleeNav(zcu, callee) orelse return .elem;
        const name = zcu.intern_pool.getNav(nav).name.toSlice(&zcu.intern_pool);
        if (std.mem.eql(u8, name, "print") or
            std.mem.startsWith(u8, name, "ensure") or
            std.mem.eql(u8, name, "resize") or
            std.mem.startsWith(u8, name, "shrink") or
            std.mem.eql(u8, name, "setCapacity"))
        {
            return .none;
        }
        if (std.mem.startsWith(u8, name, "appendSlice") or
            std.mem.startsWith(u8, name, "appendUnalignedSlice") or
            std.mem.startsWith(u8, name, "insertSlice") or
            std.mem.startsWith(u8, name, "replaceRange"))
        {
            return .slice_of_elems;
        }
        return .elem;
    }

    fn isTrackedContainerType(ty: Type, zcu: *Zcu) bool {
        return isArrayListType(ty, zcu) or
            isMultiArrayListType(ty, zcu) or
            isHashMapType(ty, zcu) or
            isArenaAllocatorType(ty, zcu);
    }

    fn containerKindForType(ty: Type, zcu: *Zcu) ?ResKind {
        if (isArrayListType(ty, zcu)) return .array_list;
        if (isMultiArrayListType(ty, zcu)) return .multi_array_list;
        if (isHashMapType(ty, zcu)) return .hash_map;
        if (isArenaAllocatorType(ty, zcu)) return .arena;
        return null;
    }

    fn getGlobalNav(self: *const Checker, ref: Air.Inst.Ref) ?InternPool.Nav.Index {
        if (ref.toIndex() != null) {
            for (self.getInstPtrs(ref)) |po| {
                if (po == .global) return po.global.nav;
            }
            return null;
        }
        if (ref.toInterned()) |ip_idx| {
            const ip = &self.zcu.intern_pool;
            if (ip.indexToKey(ip_idx) == .ptr) {
                return Value.fromInterned(ip_idx).pointerNav(self.zcu);
            }
        }
        return null;
    }

    fn isGlobalPtrRef(self: *const Checker, ref: Air.Inst.Ref) bool {
        return self.getGlobalNav(ref) != null;
    }

    fn isStdAllocatorAllocName(name: []const u8) bool {
        return std.mem.eql(u8, name, "alloc") or
            std.mem.eql(u8, name, "alignedAlloc") or
            std.mem.eql(u8, name, "allocSentinel") or
            std.mem.eql(u8, name, "allocWithOptions") or
            std.mem.eql(u8, name, "allocWithOptionsRetAddr") or
            std.mem.eql(u8, name, "allocAdvancedWithRetAddr") or
            std.mem.eql(u8, name, "allocBytesAligned") or
            std.mem.eql(u8, name, "allocWithSizeAndAlignment") or
            std.mem.eql(u8, name, "rawAlloc") or
            std.mem.eql(u8, name, "create") or
            std.mem.eql(u8, name, "createAdvancedWithRetAddr") or
            std.mem.eql(u8, name, "alignedCreate") or
            std.mem.eql(u8, name, "dupe") or
            std.mem.eql(u8, name, "dupeSentinel") or
            std.mem.eql(u8, name, "dupeZ") or
            std.mem.eql(u8, name, "print") or
            std.mem.eql(u8, name, "printSentinel");
    }

    fn isStdAllocatorFreeName(name: []const u8) bool {
        return std.mem.eql(u8, name, "free") or
            std.mem.eql(u8, name, "destroy") or
            std.mem.eql(u8, name, "rawFree");
    }

    fn isStdAllocatorReallocName(name: []const u8) bool {
        return std.mem.eql(u8, name, "realloc") or
            std.mem.eql(u8, name, "reallocAdvanced") or
            std.mem.eql(u8, name, "remap") or
            std.mem.eql(u8, name, "rawRemap");
    }

    fn isStdFmtOrMemAllocFqn(fqn: []const u8) bool {
        return std.mem.eql(u8, fqn, "fmt.allocPrint") or
            std.mem.endsWith(u8, fqn, ".fmt.allocPrint") or
            std.mem.eql(u8, fqn, "fmt.allocPrintSentinel") or
            std.mem.endsWith(u8, fqn, ".fmt.allocPrintSentinel") or
            std.mem.eql(u8, fqn, "mem.concat") or
            std.mem.endsWith(u8, fqn, ".mem.concat") or
            std.mem.eql(u8, fqn, "mem.concatWithSentinel") or
            std.mem.endsWith(u8, fqn, ".mem.concatWithSentinel") or
            std.mem.eql(u8, fqn, "mem.concatMaybeSentinel") or
            std.mem.endsWith(u8, fqn, ".mem.concatMaybeSentinel") or
            std.mem.eql(u8, fqn, "mem.join") or
            std.mem.endsWith(u8, fqn, ".mem.join") or
            std.mem.eql(u8, fqn, "mem.joinZ") or
            std.mem.endsWith(u8, fqn, ".mem.joinZ");
    }

    fn isStdAllocatorInlineNav(zcu: *Zcu, nav: InternPool.Nav.Index) bool {
        if (!ZestCommon.isStdModNav(zcu, nav)) return false;
        const ip = &zcu.intern_pool;
        const nav_obj = ip.getNav(nav);
        const fqn = nav_obj.fqn.toSlice(ip);
        if (std.mem.indexOf(u8, fqn, "mem.Allocator.") == null) return false;
        const name = nav_obj.name.toSlice(ip);
        return isStdAllocatorAllocName(name) or isStdAllocatorFreeName(name) or isStdAllocatorReallocName(name);
    }

    fn inlineAllocKindForNav(zcu: *Zcu, nav: InternPool.Nav.Index) ?InlineAllocKind {
        if (!isStdAllocatorInlineNav(zcu, nav)) return null;
        const ip = &zcu.intern_pool;
        const name = ip.getNav(nav).name.toSlice(ip);
        if (std.mem.eql(u8, name, "rawFree")) return .free;
        if (std.mem.eql(u8, name, "rawAlloc")) return .alloc;
        if (std.mem.eql(u8, name, "rawRemap")) return .realloc;
        return .helper;
    }

    fn adjustInlineAllocMethod(
        self: *const Checker,
        raw_method: CalleeMethod,
        args: []const Air.Inst.Ref,
        ret_ty: Type,
    ) CalleeMethod {
        if (raw_method != .indirect_call and raw_method != .other) return raw_method;
        const ik = self.cur_inline_alloc_kind orelse return raw_method;
        if (args.len != 4) return raw_method;
        return switch (ik) {
            .free => .allocator_free,
            .alloc => if (isTypedPtrOrSlice(ret_ty, self.zcu)) .allocator_alloc else raw_method,
            .realloc => if (isTypedPtrOrSlice(ret_ty, self.zcu)) .allocator_realloc else raw_method,
            .helper => raw_method,
        };
    }

    fn classifyCallee(self: *const Checker, callee: Air.Inst.Ref, args: []const Air.Inst.Ref, ret_ty: Type) CalleeMethod {
        const zcu = self.zcu;
        const ip = &zcu.intern_pool;
        const nav = resolveCalleeNav(zcu, callee) orelse return .indirect_call;
        const nav_obj = ip.getNav(nav);
        const name = nav_obj.name.toSlice(ip);
        const fqn = nav_obj.fqn.toSlice(ip);
        const is_std_nav = ZestCommon.isStdModNav(zcu, nav);

        if (is_std_nav) {
            if (args.len >= 1 and isMemAllocatorType(self.air.typeOf(args[0], ip), zcu)) {
                if (std.mem.indexOf(u8, fqn, "mem.Allocator.") != null) {
                    if (isStdAllocatorAllocName(name)) return .allocator_alloc;
                    if (isStdAllocatorReallocName(name)) return .allocator_realloc;
                    if (isStdAllocatorFreeName(name)) return .allocator_free;
                }
                if (isStdFmtOrMemAllocFqn(fqn)) return .allocator_alloc;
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

            switch (ZestCommon.classifyPoolNav(zcu, self.air, nav, args)) {
                .insert => return .pool_insert,
                .get => return .pool_get,
                .get_mut => return .pool_get_mut,
                .remove => return .pool_remove,
                .none => {},
            }
            if (args.len >= 1 and std.mem.eql(u8, name, "len")) {
                const rty = unwrapPtrOnce(self.air.typeOf(args[0], ip), zcu);
                if (isPoolType(rty, zcu)) return .pool_len;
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
                if (std.mem.eql(u8, name, "allocatedSlice") or
                    std.mem.eql(u8, name, "unusedCapacitySlice") or
                    std.mem.eql(u8, name, "lastPtr") or
                    std.mem.eql(u8, name, "getLastOrNull"))
                {
                    return .list_view_ret;
                }
                if (std.mem.eql(u8, name, "pop") or
                    std.mem.eql(u8, name, "swapRemove") or
                    std.mem.eql(u8, name, "orderedRemove"))
                {
                    return .list_pop_remove;
                }
                if (std.mem.eql(u8, name, "appendAssumeCapacity") or
                    std.mem.eql(u8, name, "appendBounded") or
                    std.mem.eql(u8, name, "appendSliceAssumeCapacity") or
                    std.mem.eql(u8, name, "appendSliceBounded") or
                    std.mem.eql(u8, name, "appendUnalignedSliceAssumeCapacity") or
                    std.mem.eql(u8, name, "appendUnalignedSliceBounded") or
                    std.mem.eql(u8, name, "appendNTimesAssumeCapacity") or
                    std.mem.eql(u8, name, "appendNTimesBounded") or
                    std.mem.eql(u8, name, "insertAssumeCapacity") or
                    std.mem.eql(u8, name, "insertBounded") or
                    std.mem.eql(u8, name, "insertSliceAssumeCapacity") or
                    std.mem.eql(u8, name, "insertSliceBounded") or
                    std.mem.eql(u8, name, "addOneAssumeCapacity") or
                    std.mem.eql(u8, name, "addOneBounded") or
                    std.mem.eql(u8, name, "addManyAtAssumeCapacity") or
                    std.mem.eql(u8, name, "addManyAtBounded") or
                    std.mem.eql(u8, name, "addManyAsArrayAssumeCapacity") or
                    std.mem.eql(u8, name, "addManyAsArrayBounded") or
                    std.mem.eql(u8, name, "addManyAsSliceAssumeCapacity") or
                    std.mem.eql(u8, name, "addManyAsSliceBounded") or
                    std.mem.eql(u8, name, "replaceRangeAssumeCapacity") or
                    std.mem.eql(u8, name, "replaceRangeBounded"))
                {
                    return .list_mut_noalloc;
                }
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
                    std.mem.eql(u8, name, "shrinkAndFree") or
                    std.mem.eql(u8, name, "shrinkAndFreePrecise") or
                    std.mem.eql(u8, name, "shrinkToLen") or
                    std.mem.eql(u8, name, "shrinkToLenSentinel"))
                {
                    return .list_alloc_mut;
                }
                return .list_other;
            }

            if (ZestCommon.fqnMatchesPrefix(fqn, "multi_array_list.MultiArrayList(")) {
                const is_mal_slice_recv = args.len >= 1 and isMultiArrayListSliceType(unwrapPtrOnce(self.air.typeOf(args[0], ip), zcu), zcu);
                if (is_mal_slice_recv) {
                    if (std.mem.eql(u8, name, "deinit")) return .mal_slice_deinit;
                    if (std.mem.eql(u8, name, "toMultiArrayList")) return .mal_slice_to_mal;
                    if (std.mem.eql(u8, name, "items") or std.mem.eql(u8, name, "subslice")) return .mal_items;
                    return .mal_other;
                }
                if (std.mem.eql(u8, name, "initCapacity")) return .mal_init_capacity;
                if (std.mem.eql(u8, name, "clone")) return .mal_clone;
                if (std.mem.eql(u8, name, "deinit")) return .mal_deinit;
                if (std.mem.eql(u8, name, "toOwnedSlice")) return .mal_to_owned_slice;
                if (std.mem.eql(u8, name, "clearAndFree")) return .mal_clear_and_free;
                if (std.mem.eql(u8, name, "items")) return .mal_items;
                if (std.mem.eql(u8, name, "slice")) return .mal_slice;
                if (std.mem.eql(u8, name, "appendAssumeCapacity") or
                    std.mem.eql(u8, name, "appendBounded") or
                    std.mem.eql(u8, name, "addOneAssumeCapacity") or
                    std.mem.eql(u8, name, "addOneBounded") or
                    std.mem.eql(u8, name, "insertAssumeCapacity") or
                    std.mem.eql(u8, name, "insertBounded") or
                    std.mem.eql(u8, name, "set"))
                {
                    return .mal_mut_noalloc;
                }
                if (std.mem.eql(u8, name, "append") or
                    std.mem.eql(u8, name, "addOne") or
                    std.mem.eql(u8, name, "insert") or
                    std.mem.eql(u8, name, "resize") or
                    std.mem.eql(u8, name, "shrinkAndFree") or
                    std.mem.eql(u8, name, "ensureTotalCapacity") or
                    std.mem.eql(u8, name, "ensureUnusedCapacity") or
                    std.mem.eql(u8, name, "setCapacity"))
                {
                    return .mal_alloc_mut;
                }
                return .mal_other;
            }

            if (ZestCommon.fqnMatchesPrefix(fqn, "hash_map.HashMap(") or
                ZestCommon.fqnMatchesPrefix(fqn, "hash_map.HashMapUnmanaged("))
            {
                if (std.mem.eql(u8, name, "init") or std.mem.eql(u8, name, "initContext")) return .hm_init;
                if (std.mem.eql(u8, name, "clone") or std.mem.eql(u8, name, "cloneContext")) return .hm_clone;
                if (std.mem.eql(u8, name, "deinit")) return .hm_deinit;
                if (std.mem.eql(u8, name, "clearAndFree")) return .hm_clear_and_free;
                if (std.mem.eql(u8, name, "move")) return .hm_move;
                if (std.mem.eql(u8, name, "getPtr") or
                    std.mem.eql(u8, name, "getPtrContext") or
                    std.mem.eql(u8, name, "getPtrAdapted") or
                    std.mem.eql(u8, name, "getKeyPtr") or
                    std.mem.eql(u8, name, "getKeyPtrContext") or
                    std.mem.eql(u8, name, "getKeyPtrAdapted") or
                    std.mem.eql(u8, name, "getEntry") or
                    std.mem.eql(u8, name, "getEntryContext") or
                    std.mem.eql(u8, name, "getEntryAdapted") or
                    std.mem.eql(u8, name, "iterator") or
                    std.mem.eql(u8, name, "keyIterator") or
                    std.mem.eql(u8, name, "valueIterator"))
                {
                    return .hm_view_ret;
                }
                if (std.mem.eql(u8, name, "fetchRemove") or
                    std.mem.eql(u8, name, "fetchRemoveContext") or
                    std.mem.eql(u8, name, "fetchRemoveAdapted"))
                {
                    return .hm_fetch_remove;
                }
                if (std.mem.eql(u8, name, "putAssumeCapacity") or
                    std.mem.eql(u8, name, "putAssumeCapacityContext") or
                    std.mem.eql(u8, name, "putAssumeCapacityNoClobber") or
                    std.mem.eql(u8, name, "putAssumeCapacityNoClobberContext") or
                    std.mem.eql(u8, name, "fetchPutAssumeCapacity") or
                    std.mem.eql(u8, name, "fetchPutAssumeCapacityContext") or
                    std.mem.eql(u8, name, "getOrPutAssumeCapacity") or
                    std.mem.eql(u8, name, "getOrPutAssumeCapacityContext") or
                    std.mem.eql(u8, name, "getOrPutAssumeCapacityAdapted"))
                {
                    return .hm_mut_noalloc;
                }
                if (std.mem.eql(u8, name, "put") or
                    std.mem.eql(u8, name, "putContext") or
                    std.mem.eql(u8, name, "putNoClobber") or
                    std.mem.eql(u8, name, "putNoClobberContext") or
                    std.mem.eql(u8, name, "fetchPut") or
                    std.mem.eql(u8, name, "fetchPutContext") or
                    std.mem.eql(u8, name, "getOrPut") or
                    std.mem.eql(u8, name, "getOrPutContext") or
                    std.mem.eql(u8, name, "getOrPutAdapted") or
                    std.mem.eql(u8, name, "getOrPutContextAdapted") or
                    std.mem.eql(u8, name, "getOrPutValue") or
                    std.mem.eql(u8, name, "getOrPutValueContext") or
                    std.mem.eql(u8, name, "ensureTotalCapacity") or
                    std.mem.eql(u8, name, "ensureTotalCapacityContext") or
                    std.mem.eql(u8, name, "ensureUnusedCapacity") or
                    std.mem.eql(u8, name, "ensureUnusedCapacityContext"))
                {
                    return .hm_alloc_mut;
                }
                return .hm_other;
            }
            _ = ret_ty;
            return .other;
        }
        return .zest_callee;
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

    fn registerGlobalNav(
        self: *Checker,
        nav: InternPool.Nav.Index,
        val_ty: ?Type,
        loc: DbgLoc,
    ) Allocator.Error!u32 {
        const gop = try self.global_indices.getOrPut(self.arena, nav);
        if (!gop.found_existing) {
            const idx: u32 = @intCast(self.globals.items.len);
            try self.globals.append(self.arena, nav);
            gop.value_ptr.* = idx;
        }
        const gidx = gop.value_ptr.*;
        if (val_ty) |vty| {
            if (!self.global_embedded_containers.contains(gidx) and !ZestCommon.isPoisonOrNone(vty)) {
                if (try self.typeCanContainContainer(vty, 0)) {
                    var embedded: std.ArrayList(EmbeddedContainer) = .empty;
                    try self.collectEmbeddedContainers(vty, .{}, loc, 0, &embedded);
                    try self.global_embedded_containers.put(self.arena, gidx, embedded.items);
                }
            }
        }
        return gidx;
    }

    fn registerGlobalRef(self: *Checker, ref: Air.Inst.Ref, loc: DbgLoc) Allocator.Error!void {
        const ip_idx = ref.toInterned() orelse return;
        const ip = &self.zcu.intern_pool;
        if (ip.indexToKey(ip_idx) == .ptr) {
            if (Value.fromInterned(ip_idx).pointerNav(self.zcu)) |nav| {
                const ptr_ty = self.air.typeOf(ref, ip);
                const val_ty: ?Type = if (!ZestCommon.isPoisonOrNone(ptr_ty) and ptr_ty.zigTypeTag(self.zcu) == .pointer)
                    ptr_ty.childType(self.zcu)
                else
                    null;
                _ = try self.registerGlobalNav(nav, val_ty, loc);
            }
        }
    }

    fn typeCanContainContainer(self: *Checker, ty: Type, depth: u8) Allocator.Error!bool {
        if (depth >= 32) return false;
        const zcu = self.zcu;
        if (ZestCommon.isPoisonOrNone(ty)) return false;
        if (containerKindForType(ty, zcu) != null) return true;
        if (self.can_contain_container_cache.get(ty.toIntern())) |cached| return cached;

        const ip = &zcu.intern_pool;
        const res = switch (ty.zigTypeTag(zcu)) {
            .optional => try self.typeCanContainContainer(ty.optionalChild(zcu), depth + 1),
            .error_union => try self.typeCanContainContainer(ty.errorUnionPayload(zcu), depth + 1),
            .array => blk: {
                if (ty.arrayLen(zcu) == 0) break :blk false;
                break :blk try self.typeCanContainContainer(ty.childType(zcu), depth + 1);
            },
            .@"union" => blk: {
                const un = ip.loadUnionType(ty.toIntern());
                if (un.layout == .@"packed" or !ZestCommon.unionFieldsAreResolved(un, ip)) break :blk false;
                for (un.field_types.get(ip)) |fty_ip| {
                    if (try self.typeCanContainContainer(.fromInterned(fty_ip), depth + 1)) break :blk true;
                }
                break :blk false;
            },
            .@"struct" => blk: {
                if (ty.isTuple(zcu)) {
                    const tuple = ip.indexToKey(ty.toIntern()).tuple_type;
                    for (tuple.types.get(ip)) |fty_ip| {
                        if (try self.typeCanContainContainer(.fromInterned(fty_ip), depth + 1)) break :blk true;
                    }
                    break :blk false;
                }
                const st = ip.loadStructType(ty.toIntern());
                if (st.layout == .@"packed" or !ZestCommon.structFieldsAreResolved(st, ip)) break :blk false;
                const n = ty.structFieldCount(zcu);
                for (0..n) |fi| {
                    if (try self.typeCanContainContainer(ty.fieldType(fi, zcu), depth + 1)) break :blk true;
                }
                break :blk false;
            },
            else => false,
        };
        try self.can_contain_container_cache.put(self.arena, ty.toIntern(), res);
        return res;
    }

    fn collectEmbeddedContainers(
        self: *Checker,
        ty: Type,
        path: FieldPath,
        loc: DbgLoc,
        depth: u8,
        out: *std.ArrayList(EmbeddedContainer),
    ) Allocator.Error!void {
        if (depth >= 32 or path.truncated) return;
        const zcu = self.zcu;
        if (ZestCommon.isPoisonOrNone(ty)) return;
        if (!(try self.typeCanContainContainer(ty, depth))) return;

        if (containerKindForType(ty, zcu)) |rk| {
            const rid = try self.allocResource(.{ .kind = rk, .alloc_loc = loc, .owner_is_zest = true });
            try out.append(self.arena, .{ .path = path, .res_id = rid, .kind = rk });
            return;
        }

        const ip = &zcu.intern_pool;
        switch (ty.zigTypeTag(zcu)) {
            .optional => try self.collectEmbeddedContainers(ty.optionalChild(zcu), path, loc, depth + 1, out),
            .error_union => try self.collectEmbeddedContainers(ty.errorUnionPayload(zcu), path, loc, depth + 1, out),
            .array => {
                const len = ty.arrayLen(zcu);
                const elem_ty = ty.childType(zcu);
                if (len == 0) return;
                if (len <= 32) {
                    for (0..@intCast(len)) |i| {
                        try self.collectEmbeddedContainers(elem_ty, path.push(@intCast(i)), loc, depth + 1, out);
                    }
                } else {
                    try self.collectEmbeddedContainers(elem_ty, path.pushWildcard(), loc, depth + 1, out);
                }
            },
            .@"union" => {
                const un = ip.loadUnionType(ty.toIntern());
                if (un.layout == .@"packed" or !ZestCommon.unionFieldsAreResolved(un, ip)) return;
                for (un.field_types.get(ip)) |fty_ip| {
                    try self.collectEmbeddedContainers(.fromInterned(fty_ip), path, loc, depth + 1, out);
                }
            },
            .@"struct" => {
                if (ty.isTuple(zcu)) {
                    const tuple = ip.indexToKey(ty.toIntern()).tuple_type;
                    for (tuple.types.get(ip), 0..) |fty_ip, fi| {
                        try self.collectEmbeddedContainers(.fromInterned(fty_ip), path.push(@intCast(fi)), loc, depth + 1, out);
                    }
                    return;
                }
                const st = ip.loadStructType(ty.toIntern());
                if (st.layout == .@"packed" or !ZestCommon.structFieldsAreResolved(st, ip)) return;
                const n = ty.structFieldCount(zcu);
                for (0..n) |fi| {
                    try self.collectEmbeddedContainers(ty.fieldType(fi, zcu), path.push(@intCast(fi)), loc, depth + 1, out);
                }
            },
            else => {},
        }
    }

    fn collectHeapEmbeddedForRes(self: *Checker, rid: ResId, ret_ty: Type, loc: DbgLoc) Allocator.Error!void {
        const u = unwrapOptAndErr(ret_ty, self.zcu);
        if (ZestCommon.isPoisonOrNone(u) or u.zigTypeTag(self.zcu) != .pointer) return;
        const child_ty = u.childType(self.zcu);
        if (!(try self.typeCanContainContainer(child_ty, 0))) return;
        const base_path: FieldPath = if (u.ptrSize(self.zcu) == .one) .{} else (FieldPath{}).pushWildcard();
        var embedded: std.ArrayList(EmbeddedContainer) = .empty;
        try self.collectEmbeddedContainers(child_ty, base_path, loc, 0, &embedded);
        if (embedded.items.len > 0) {
            try self.heap_embedded_containers.put(self.arena, rid, embedded.items);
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
            const cur_loc: DbgLoc = ZestCommon.makeDbgLoc(cur_nav.*, cur_dbg.*);

            switch (tag) {
                .dbg_stmt => {
                    cur_dbg.* = .{ .line = data.dbg_stmt.line, .column = data.dbg_stmt.column };
                },
                .runtime_nav_ptr => {
                    const ptr_ty = air.typeOfIndex(inst, ip);
                    const val_ty: ?Type = if (!ZestCommon.isPoisonOrNone(ptr_ty) and ptr_ty.zigTypeTag(self.zcu) == .pointer)
                        ptr_ty.childType(self.zcu)
                    else
                        null;
                    _ = try self.registerGlobalNav(data.ty_nav.nav, val_ty, cur_loc);
                },
                .alloc, .ret_ptr => {
                    const aidx: u32 = @intCast(self.allocs.items.len);
                    try self.alloc_indices.put(self.arena, inst, aidx);
                    const child_ty = air.typeOfIndex(inst, ip).childType(self.zcu);
                    const ckind = containerKindForType(child_ty, self.zcu);
                    const loc: DbgLoc = cur_loc;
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
                .store,
                .store_safe,
                .atomic_store_unordered,
                .atomic_store_monotonic,
                .atomic_store_release,
                .atomic_store_seq_cst,
                .array_elem_val,
                .ptr_elem_val,
                .slice_elem_val,
                => {
                    try self.registerGlobalRef(data.bin_op.lhs, cur_loc);
                    try self.registerGlobalRef(data.bin_op.rhs, cur_loc);
                },
                .load,
                .bit_cast,
                .ptr_cast,
                .addrspace_cast,
                .array_to_slice,
                .wrap_optional,
                .wrap_errunion_payload,
                .error_cast,
                .optional_payload,
                .unwrap_errunion_payload,
                .optional_payload_ptr,
                .unwrap_errunion_payload_ptr,
                .splat,
                .slice_ptr,
                => {
                    try self.registerGlobalRef(data.ty_op.operand, cur_loc);
                },
                .ret, .ret_safe, .ret_load => {
                    try self.registerGlobalRef(data.un_op, cur_loc);
                },
                .atomic_load => {
                    try self.registerGlobalRef(data.atomic_load.ptr, cur_loc);
                },
                .struct_field_ptr_index_0,
                .struct_field_ptr_index_1,
                .struct_field_ptr_index_2,
                .struct_field_ptr_index_3,
                => {
                    try self.registerGlobalRef(data.ty_op.operand, cur_loc);
                },
                .struct_field_ptr => {
                    const sf = air.extraData(Air.StructField, data.ty_pl.payload).data;
                    try self.registerGlobalRef(sf.struct_operand, cur_loc);
                },
                .select => {
                    const bin = air.extraData(Air.Bin, data.pl_op.payload).data;
                    try self.registerGlobalRef(bin.lhs, cur_loc);
                    try self.registerGlobalRef(bin.rhs, cur_loc);
                },
                .br => {
                    try self.registerGlobalRef(data.br.operand, cur_loc);
                },
                .ptr_add, .ptr_sub, .slice, .ptr_elem_ptr, .slice_elem_ptr => {
                    const bin = air.extraData(Air.Bin, data.ty_pl.payload).data;
                    try self.registerGlobalRef(bin.lhs, cur_loc);
                },
                .aggregate_init => {
                    const agg_ty = data.ty_pl.ty;
                    const len = @as(usize, @intCast(agg_ty.arrayLen(self.zcu)));
                    const elems: []const Air.Inst.Ref = @ptrCast(air.extra.items[data.ty_pl.payload..][0..len]);
                    for (elems) |el| try self.registerGlobalRef(el, cur_loc);
                },
                .union_init => {
                    const ui = air.extraData(Air.UnionInit, data.ty_pl.payload).data;
                    try self.registerGlobalRef(ui.init, cur_loc);
                },
                .call, .call_always_tail, .call_never_tail, .call_never_inline => {
                    const call = air.unwrapCall(inst);
                    for (call.args) |arg| try self.registerGlobalRef(arg, cur_loc);
                    if (!cur_is_zest) continue;
                    const ret_ty = air.typeOfIndex(inst, ip);
                    const method = self.adjustInlineAllocMethod(self.classifyCallee(call.callee, call.args, ret_ty), call.args, ret_ty);
                    const loc: DbgLoc = cur_loc;

                    const rkind: ?ResKind = switch (method) {
                        .allocator_alloc, .allocator_realloc, .list_to_owned_slice => .heap_alloc,
                        .arena_init => .arena,
                        .list_init_managed, .list_init_capacity, .list_from_owned_slice, .list_clone, .list_move_to_unmanaged, .list_to_managed => .array_list,
                        .mal_init_capacity, .mal_clone, .mal_to_owned_slice, .mal_slice_to_mal => .multi_array_list,
                        .hm_init, .hm_clone, .hm_move => .hash_map,
                        .indirect_call => blk: {
                            if (!isTypedPtrOrSlice(ret_ty, self.zcu)) break :blk null;
                            for (call.args) |arg| {
                                if (isMemAllocatorType(unwrapOptAndErr(air.typeOf(arg, ip), self.zcu), self.zcu)) {
                                    break :blk .heap_alloc;
                                }
                            }
                            break :blk null;
                        },
                        else => null,
                    };
                    if (rkind) |rk| {
                        const cur_rid = try self.allocResource(.{ .kind = rk, .alloc_loc = loc, .owner_is_zest = true });
                        const prev_rid = try self.allocResource(.{ .kind = rk, .alloc_loc = loc, .owner_is_zest = true });
                        if (rk == .heap_alloc and (method == .allocator_alloc or method == .allocator_realloc or method == .indirect_call)) {
                            try self.collectHeapEmbeddedForRes(cur_rid, ret_ty, loc);
                            try self.collectHeapEmbeddedForRes(prev_rid, ret_ty, loc);
                        }
                        try self.call_res_pairs.put(self.arena, inst, .{ .cur = cur_rid, .prev = prev_rid });
                    }
                    const reset_kind: ?ResKind = switch (method) {
                        .list_clear_and_free, .list_to_owned_slice, .list_move_to_unmanaged, .list_to_managed => .array_list,
                        .mal_clear_and_free, .mal_to_owned_slice => .multi_array_list,
                        .hm_clear_and_free, .hm_move => .hash_map,
                        else => null,
                    };
                    if (reset_kind) |rk| {
                        const cur_rid = try self.allocResource(.{ .kind = rk, .alloc_loc = loc, .owner_is_zest = true });
                        const prev_rid = try self.allocResource(.{ .kind = rk, .alloc_loc = loc, .owner_is_zest = true });
                        try self.reset_res_pairs.put(self.arena, inst, .{ .cur = cur_rid, .prev = prev_rid });
                    }
                    if (method == .zest_callee) {
                        if (self.getOrSummarizeCallee(call.callee, call.args, ret_ty)) |sum| {
                            if (sum.ret_allocs.len > 0 or sum.ret_heap_fields.len > 0 or sum.out_param_allocs.len > 0) {
                                var ret_pairs: std.ArrayList(CallResPair) = .empty;
                                for (sum.ret_allocs) |ra| {
                                    const cur_rid = try self.allocResource(.{ .kind = ra.kind, .alloc_loc = loc, .owner_is_zest = true });
                                    const prev_rid = try self.allocResource(.{ .kind = ra.kind, .alloc_loc = loc, .owner_is_zest = true });
                                    try ret_pairs.append(self.arena, .{ .cur = cur_rid, .prev = prev_rid });
                                }
                                var hf_pairs: std.ArrayList(CallResPair) = .empty;
                                for (sum.ret_heap_fields) |hf| {
                                    const cur_rid = try self.allocResource(.{ .kind = hf.kind, .alloc_loc = loc, .owner_is_zest = true });
                                    const prev_rid = try self.allocResource(.{ .kind = hf.kind, .alloc_loc = loc, .owner_is_zest = true });
                                    try hf_pairs.append(self.arena, .{ .cur = cur_rid, .prev = prev_rid });
                                }
                                var out_pairs: std.ArrayList(CallResPair) = .empty;
                                for (sum.out_param_allocs) |oa| {
                                    const cur_rid = try self.allocResource(.{ .kind = oa.kind, .alloc_loc = loc, .owner_is_zest = true });
                                    const prev_rid = try self.allocResource(.{ .kind = oa.kind, .alloc_loc = loc, .owner_is_zest = true });
                                    try out_pairs.append(self.arena, .{ .cur = cur_rid, .prev = prev_rid });
                                }
                                try self.helper_call_res.put(self.arena, inst, .{
                                    .ret_allocs = ret_pairs.items,
                                    .ret_heap_fields = hf_pairs.items,
                                    .out_param_allocs = out_pairs.items,
                                });
                            }
                        }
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
                    const saved_inline_kind = self.cur_inline_alloc_kind;
                    const inline_nav = self.zcu.funcInfo(dbg_blk.func).owner_nav;
                    const inline_kind = if (cur_is_zest) inlineAllocKindForNav(self.zcu, inline_nav) else null;
                    const inline_zest = self.zcu.fileByIndex(self.zcu.navFileScopeIndex(inline_nav)).isZest() or
                        inline_kind != null;
                    cur_nav.* = inline_nav;
                    cur_dbg.* = null;
                    self.cur_inline_alloc_kind = inline_kind;
                    defer self.cur_inline_alloc_kind = saved_inline_kind;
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
                .arena_epoch = 0,
                .arena_reset_loc = null,
                .pending = false,
            };
        }
        const slots = try self.arena.alloc([]const SlotBinding, self.allocs.items.len);
        @memset(slots, &.{});
        const heap_fields = try self.arena.alloc([]const SlotBinding, self.resources.items.len);
        @memset(heap_fields, &.{});
        const global_bindings = try self.arena.alloc([]const SlotBinding, self.globals.items.len);
        @memset(global_bindings, &.{});
        const slot_arena = try self.arena.alloc([]const SlotArenaBinding, self.allocs.items.len);
        @memset(slot_arena, &.{});
        const slot_ptrs = try self.arena.alloc([]const SlotPtrBinding, self.allocs.items.len);
        @memset(slot_ptrs, &.{});
        const heap_ptrs = try self.arena.alloc([]const SlotPtrBinding, self.resources.items.len);
        @memset(heap_ptrs, &.{});
        const global_ptrs = try self.arena.alloc([]const SlotPtrBinding, self.globals.items.len);
        @memset(global_ptrs, &.{});
        return .{
            .res = res,
            .slots = slots,
            .heap_fields = heap_fields,
            .global_bindings = global_bindings,
            .slot_arena_bindings = slot_arena,
            .slot_ptrs = slot_ptrs,
            .heap_ptrs = heap_ptrs,
            .global_ptrs = global_ptrs,
        };
    }

    fn cloneState(self: *Checker, src: *const AnalysisState) Allocator.Error!AnalysisState {
        return .{
            .res = try self.arena.dupe(ResEntry, src.res),
            .slots = try self.arena.dupe([]const SlotBinding, src.slots),
            .heap_fields = try self.arena.dupe([]const SlotBinding, src.heap_fields),
            .global_bindings = try self.arena.dupe([]const SlotBinding, src.global_bindings),
            .slot_arena_bindings = try self.arena.dupe([]const SlotArenaBinding, src.slot_arena_bindings),
            .slot_ptrs = try self.arena.dupe([]const SlotPtrBinding, src.slot_ptrs),
            .heap_ptrs = try self.arena.dupe([]const SlotPtrBinding, src.heap_ptrs),
            .global_ptrs = try self.arena.dupe([]const SlotPtrBinding, src.global_ptrs),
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
            if (!in_b and item.res_id < b_res.len and b_res[item.res_id].state.alive) {
                if (!item.is_conditional) {
                    item.is_conditional = true;
                    changed = true;
                }
                if (!item.from_partial_select) {
                    item.from_partial_select = true;
                    changed = true;
                }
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
                    if (be.from_partial_select and !le.from_partial_select) {
                        le.from_partial_select = true;
                        changed = true;
                    }
                    if (be.from_optional_call and !le.from_optional_call) {
                        le.from_optional_call = true;
                        changed = true;
                    }
                    if (be.is_arena_borrow) {
                        if (!le.is_arena_borrow) {
                            le.is_arena_borrow = true;
                            le.arena_epoch_at_load = be.arena_epoch_at_load;
                            changed = true;
                        } else if (be.arena_epoch_at_load < le.arena_epoch_at_load) {
                            le.arena_epoch_at_load = be.arena_epoch_at_load;
                            changed = true;
                        }
                    }
                    found = true;
                    break;
                }
            }
            if (!found) {
                var item = be;
                if (item.res_id < a_res.len and a_res[item.res_id].state.alive) {
                    if (!item.is_conditional) item.is_conditional = true;
                    if (!item.from_partial_select) item.from_partial_select = true;
                }
                try list.append(self.arena, item);
                changed = true;
            }
        }
        return .{ .list = list.items, .changed = changed };
    }

    fn mergePtrOriginSlices(self: *Checker, a: []const PtrOrigin, b: []const PtrOrigin) Allocator.Error![]const PtrOrigin {
        if (a.len == 0) return b;
        if (b.len == 0) return a;
        var list: std.ArrayList(PtrOrigin) = .empty;
        try list.appendSlice(self.arena, a);
        for (b) |bo| {
            var merged = false;
            for (list.items) |*ao| {
                if (ao.* == .heap and bo == .heap and ao.heap.path.eql(bo.heap.path)) {
                    ao.heap.refs = try self.mergeResRefSlices(ao.heap.refs, bo.heap.refs);
                    merged = true;
                    break;
                }
                if (PtrOrigin.eql(ao.*, bo)) {
                    merged = true;
                    break;
                }
            }
            if (!merged) try list.append(self.arena, bo);
        }
        return list.items;
    }

    fn mergeSlotPtrBindings(
        self: *Checker,
        a: []const SlotPtrBinding,
        b: []const SlotPtrBinding,
    ) Allocator.Error!struct { list: []const SlotPtrBinding, changed: bool } {
        if (a.len == 0 and b.len == 0) return .{ .list = &.{}, .changed = false };
        if (b.len == 0) return .{ .list = a, .changed = false };
        var list: std.ArrayList(SlotPtrBinding) = .empty;
        try list.appendSlice(self.arena, a);
        var changed = false;
        for (b) |be| {
            var found = false;
            for (list.items) |*le| {
                if (le.path.eql(be.path)) {
                    const merged = try self.mergePtrOriginSlices(le.ptrs, be.ptrs);
                    if (merged.len != le.ptrs.len or !ptrOriginSlicesEql(merged, le.ptrs)) {
                        le.ptrs = merged;
                        changed = true;
                    }
                    found = true;
                    break;
                }
            }
            if (!found) {
                try list.append(self.arena, be);
                changed = true;
            }
        }
        return .{ .list = list.items, .changed = changed };
    }

    fn ptrOriginSlicesEql(a: []const PtrOrigin, b: []const PtrOrigin) bool {
        if (a.len != b.len) return false;
        for (a, b) |x, y| {
            if (!PtrOrigin.eql(x, y)) return false;
        }
        return true;
    }

    fn mergeSlotArenaBindings(
        self: *Checker,
        a: []const SlotArenaBinding,
        b: []const SlotArenaBinding,
    ) Allocator.Error!struct { list: []const SlotArenaBinding, changed: bool } {
        if (b.len == 0) return .{ .list = a, .changed = false };
        var list: std.ArrayList(SlotArenaBinding) = .empty;
        try list.appendSlice(self.arena, a);
        var changed = false;
        for (b) |sb| {
            var found = false;
            for (list.items) |*db| {
                if (db.path.eql(sb.path)) {
                    if (db.arena_res == null and sb.arena_res != null) {
                        db.arena_res = sb.arena_res;
                        changed = true;
                    }
                    found = true;
                    break;
                }
            }
            if (!found) {
                try list.append(self.arena, sb);
                changed = true;
            }
        }
        return .{ .list = list.items, .changed = changed };
    }

    fn joinStateInto(self: *Checker, dst: *AnalysisState, src: *const AnalysisState) Allocator.Error!bool {
        var changed = false;
        // Join slot, heap-field, and global bindings before merging dst.res so branch-local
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
        for (dst.global_bindings, src.global_bindings) |*dg, sg| {
            const m = try self.mergeSlotBindings(dg.*, sg, dst.res, src.res);
            if (m.changed) {
                dg.* = m.list;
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
                if (d.free_epoch == 0) changed = true;
                d.free_epoch = s.free_epoch;
            }
            if (s.arena_epoch > d.arena_epoch) {
                if (d.arena_epoch == 0) changed = true;
                d.arena_epoch = s.arena_epoch;
            }
            if (s.pending and !d.pending) {
                d.pending = true;
                changed = true;
            }
            if (s.transferred_to_arg and !d.transferred_to_arg) {
                d.transferred_to_arg = true;
                changed = true;
            }
            if (!s.freed_in_wildcard_loop and d.freed_in_wildcard_loop) {
                d.freed_in_wildcard_loop = false;
                changed = true;
            }
            if (d.alloc_loc == null and s.alloc_loc != null) d.alloc_loc = s.alloc_loc;
            if (d.free_loc == null and s.free_loc != null) d.free_loc = s.free_loc;
            if (d.arena_reset_loc == null and s.arena_reset_loc != null) d.arena_reset_loc = s.arena_reset_loc;
        }
        for (dst.slot_arena_bindings, src.slot_arena_bindings) |*da, sa| {
            const m = try self.mergeSlotArenaBindings(da.*, sa);
            if (m.changed) {
                da.* = m.list;
                changed = true;
            }
        }
        for (dst.slot_ptrs, src.slot_ptrs) |*dp, sp| {
            const m = try self.mergeSlotPtrBindings(dp.*, sp);
            if (m.changed) {
                dp.* = m.list;
                changed = true;
            }
        }
        for (dst.heap_ptrs, src.heap_ptrs) |*dp, sp| {
            const m = try self.mergeSlotPtrBindings(dp.*, sp);
            if (m.changed) {
                dp.* = m.list;
                changed = true;
            }
        }
        for (dst.global_ptrs, src.global_ptrs) |*dp, sp| {
            const m = try self.mergeSlotPtrBindings(dp.*, sp);
            if (m.changed) {
                dp.* = m.list;
                changed = true;
            }
        }
        return changed;
    }

    fn widenState(self: *Checker, dst: *AnalysisState, src: *const AnalysisState) Allocator.Error!void {
        _ = try self.joinStateInto(dst, src);
        for (dst.res, src.res) |*d, s| {
            d.state = d.state.join(s.state);
            d.free_epoch = @max(d.free_epoch, s.free_epoch);
            d.arena_epoch = @max(d.arena_epoch, s.arena_epoch);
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
            var partial = ar.from_partial_select;
            for (b) |br_item| {
                if (br_item.res_id == ar.res_id) {
                    in_b = true;
                    cond = cond or br_item.is_conditional;
                    partial = partial or br_item.from_partial_select;
                    break;
                }
            }
            if (!in_b) {
                for (b_untransferred_alive) |bid| {
                    if (bid == ar.res_id) {
                        cond = true;
                        partial = true;
                        break;
                    }
                }
            }
            var item = ar;
            item.is_conditional = cond;
            item.from_partial_select = partial;
            try list.append(self.arena, item);
        }
        for (b) |br_item| {
            var found = false;
            for (list.items) |*le| {
                if (le.res_id == br_item.res_id) {
                    le.is_borrowed_view = le.is_borrowed_view and br_item.is_borrowed_view;
                    le.from_partial_select = le.from_partial_select or br_item.from_partial_select;
                    le.from_wildcard_elem = le.from_wildcard_elem or br_item.from_wildcard_elem;
                    le.from_optional_call = le.from_optional_call or br_item.from_optional_call;
                    if (br_item.is_arena_borrow) {
                        if (!le.is_arena_borrow) {
                            le.is_arena_borrow = true;
                            le.arena_epoch_at_load = br_item.arena_epoch_at_load;
                        } else if (br_item.arena_epoch_at_load < le.arena_epoch_at_load) {
                            le.arena_epoch_at_load = br_item.arena_epoch_at_load;
                        }
                    }
                    le.from_global = le.from_global and br_item.from_global;
                    found = true;
                    break;
                }
            }
            if (!found) {
                var item = br_item;
                for (a_untransferred_alive) |aid| {
                    if (aid == br_item.res_id) {
                        item.is_conditional = true;
                        item.from_partial_select = true;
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
                    le.from_partial_select = le.from_partial_select or br_item.from_partial_select;
                    le.from_wildcard_elem = le.from_wildcard_elem or br_item.from_wildcard_elem;
                    le.from_optional_call = le.from_optional_call or br_item.from_optional_call;
                    if (br_item.is_arena_borrow) {
                        if (!le.is_arena_borrow) {
                            le.is_arena_borrow = true;
                            le.arena_epoch_at_load = br_item.arena_epoch_at_load;
                        } else if (br_item.arena_epoch_at_load < le.arena_epoch_at_load) {
                            le.arena_epoch_at_load = br_item.arena_epoch_at_load;
                        }
                    }
                    le.from_global = le.from_global and br_item.from_global;
                    found = true;
                    break;
                }
            }
            if (!found) try list.append(self.arena, br_item);
        }
        return list.items;
    }

    fn getInstVal(self: *const Checker, ref: Air.Inst.Ref) InstVal {
        const inst = ref.toIndex() orelse return .{};
        return self.inst_vals.get(inst) orelse .{};
    }

    fn effectiveVal(self: *Checker, ref: Air.Inst.Ref) Allocator.Error!InstVal {
        var val = self.getInstVal(ref);
        if (val.ptrs.len == 0) {
            if (self.getGlobalNav(ref)) |gnav| {
                const single = try self.arena.alloc(PtrOrigin, 1);
                single[0] = .{ .global = .{ .nav = gnav, .path = .{} } };
                val.ptrs = single;
            }
        }
        return val;
    }

    fn effectivePtrs(self: *Checker, ref: Air.Inst.Ref) Allocator.Error![]const PtrOrigin {
        const ptrs = self.getInstPtrs(ref);
        if (ptrs.len > 0) return ptrs;
        if (self.getGlobalNav(ref)) |gnav| {
            const single = try self.arena.alloc(PtrOrigin, 1);
            single[0] = .{ .global = .{ .nav = gnav, .path = .{} } };
            return single;
        }
        return &.{};
    }

    fn getOrCreateInstVal(self: *Checker, inst: Air.Inst.Index) Allocator.Error!*InstVal {
        const gop = try self.inst_vals.getOrPut(self.arena, inst);
        if (!gop.found_existing) gop.value_ptr.* = .{};
        return gop.value_ptr;
    }

    fn setInstVal(self: *Checker, inst: Air.Inst.Index, val: InstVal) Allocator.Error!void {
        var next = val;
        if (next.is_arena_alloc == false) next.is_arena_alloc = null;
        if (!next.isEmpty()) {
            try self.inst_vals.put(self.arena, inst, next);
        } else {
            _ = self.inst_vals.remove(inst);
        }
    }

    fn getInstRes(self: *const Checker, ref: Air.Inst.Ref) []const ResRef {
        return self.getInstVal(ref).res;
    }

    fn setInstRes(self: *Checker, inst: Air.Inst.Index, refs: []const ResRef) Allocator.Error!void {
        if (refs.len > 0) (try self.getOrCreateInstVal(inst)).res = refs;
    }

    fn setInstHeapVal(self: *Checker, inst: Air.Inst.Index, refs: []const ResRef, is_ptr: bool) Allocator.Error!void {
        if (refs.len == 0) return;
        const v = try self.getOrCreateInstVal(inst);
        v.res = refs;
        if (is_ptr) {
            const single = try self.arena.alloc(PtrOrigin, 1);
            single[0] = .{ .heap = .{ .refs = refs, .path = .{} } };
            v.ptrs = single;
            v.is_heap_ptr = true;
        }
    }

    fn getInstPtrs(self: *const Checker, ref: Air.Inst.Ref) []const PtrOrigin {
        return self.getInstVal(ref).ptrs;
    }

    fn setSinglePtrOrigin(self: *Checker, inst: Air.Inst.Index, po: PtrOrigin) Allocator.Error!void {
        const single = try self.arena.alloc(PtrOrigin, 1);
        single[0] = po;
        (try self.getOrCreateInstVal(inst)).ptrs = single;
    }

    fn isHeapPtr(self: *const Checker, ref: Air.Inst.Ref) bool {
        return self.getInstVal(ref).is_heap_ptr;
    }

    fn isArenaAllocRef(self: *const Checker, ref: Air.Inst.Ref) bool {
        return self.getInstVal(ref).is_arena_alloc == true;
    }

    fn inheritedMetadata(self: *Checker, src_ref: Air.Inst.Ref) Allocator.Error!InstVal {
        var val = try self.effectiveVal(src_ref);
        val.agg_elems = &.{};
        val.guaranteed_non_err = false;
        return val;
    }

    fn propagateMetadata(self: *Checker, dst: Air.Inst.Index, src_ref: Air.Inst.Ref) Allocator.Error!void {
        try self.setInstVal(dst, try self.inheritedMetadata(src_ref));
    }

    fn effectiveState(state: *const AnalysisState, rr: ResRef) ResEntry {
        const global_entry = state.res[rr.res_id];
        if (rr.is_arena_borrow) {
            if (global_entry.state.freed) {
                return .{
                    .state = .{ .freed = true },
                    .alloc_loc = global_entry.alloc_loc,
                    .free_loc = global_entry.free_loc,
                    .free_epoch = global_entry.free_epoch,
                    .arena_epoch = global_entry.arena_epoch,
                    .arena_reset_loc = global_entry.arena_reset_loc,
                    .pending = false,
                };
            }
            if (rr.arena_epoch_at_load < global_entry.arena_epoch) {
                return .{
                    .state = .{ .freed = true },
                    .alloc_loc = global_entry.alloc_loc,
                    .free_loc = global_entry.arena_reset_loc orelse global_entry.free_loc,
                    .free_epoch = global_entry.free_epoch,
                    .arena_epoch = global_entry.arena_epoch,
                    .arena_reset_loc = global_entry.arena_reset_loc,
                    .pending = false,
                };
            }
            return .{
                .state = .{ .alive = true },
                .alloc_loc = global_entry.alloc_loc,
                .free_loc = null,
                .free_epoch = global_entry.free_epoch,
                .arena_epoch = global_entry.arena_epoch,
                .arena_reset_loc = global_entry.arena_reset_loc,
                .pending = false,
            };
        }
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
                                    .transferred_to_arg = global_entry.transferred_to_arg,
                                    .freed_via_idempotent_deinit = global_entry.freed_via_idempotent_deinit,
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
        if (new_state.alive and !new_state.freed) state.res[rid].freed_in_wildcard_loop = false;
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
                if (sb.res_id == rid and !sb.is_arena_borrow) {
                    any_match = true;
                    break;
                }
            }
            if (!any_match) continue;
            const updated = try self.arena.dupe(SlotBinding, slice.*);
            for (updated) |*sb| {
                if (sb.res_id == rid and !sb.is_arena_borrow) {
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
        try self.updateBindingsForResource(state.global_bindings, rid, new_state, free_loc);
    }

    fn markResourceFreed(self: *Checker, state: *AnalysisState, rid: ResId, free_loc: DbgLoc, conditional: bool) Allocator.Error!void {
        const next_state: ResState = if (conditional)
            state.res[rid].state.join(.{ .freed = true })
        else
            .{ .freed = true };
        setResourceState(state, rid, next_state, null, free_loc);
        state.res[rid].free_epoch += 1;
        state.res[rid].pending = false;
        state.res[rid].freed_via_idempotent_deinit = false;
        if (!conditional) {
            state.res[rid].transferred_to_arg = false;
            state.res[rid].freed_in_wildcard_loop = false;
        }
        try self.updateAllForResource(state, rid, next_state, free_loc);
    }

    fn markResourceResetUnalloc(self: *Checker, state: *AnalysisState, rid: ResId) Allocator.Error!void {
        const unalloc_state: ResState = .{ .unalloc = true };
        setResourceState(state, rid, unalloc_state, null, null);
        state.res[rid].pending = false;
        state.res[rid].transferred_to_arg = false;
        state.res[rid].freed_via_idempotent_deinit = false;
        state.res[rid].freed_in_wildcard_loop = false;
        try self.updateAllForResource(state, rid, unalloc_state, null);
    }

    fn markSingleResourceTransferred(self: *Checker, state: *AnalysisState, rid: ResId) Allocator.Error!void {
        const tr_state: ResState = .{ .transferred = true };
        setResourceState(state, rid, tr_state, null, null);
        state.res[rid].pending = false;
        state.res[rid].transferred_to_arg = false;
        state.res[rid].freed_via_idempotent_deinit = false;
        state.res[rid].freed_in_wildcard_loop = false;
        try self.updateAllForResource(state, rid, tr_state, null);
    }

    fn moveContainerElements(self: *Checker, state: *AnalysisState, src_rid: ResId, dst_rid: ResId) Allocator.Error!void {
        if (src_rid == dst_rid) return;
        if (src_rid < state.heap_fields.len and dst_rid < state.heap_fields.len) {
            if (state.heap_fields[src_rid].len > 0) {
                const m = try self.mergeSlotBindings(state.heap_fields[dst_rid], state.heap_fields[src_rid], state.res, state.res);
                state.heap_fields[dst_rid] = m.list;
                state.heap_fields[src_rid] = &.{};
            }
            if (state.heap_ptrs[src_rid].len > 0) {
                const mp = try self.mergeSlotPtrBindings(state.heap_ptrs[dst_rid], state.heap_ptrs[src_rid]);
                state.heap_ptrs[dst_rid] = mp.list;
                state.heap_ptrs[src_rid] = &.{};
            }
        }
    }

    fn markResourceTransferred(self: *Checker, state: *AnalysisState, rid: ResId) Allocator.Error!void {
        try self.markResourceTransferredEx(state, rid, false, 0);
    }

    fn markResourceTransferredToArg(self: *Checker, state: *AnalysisState, rid: ResId) Allocator.Error!void {
        try self.markResourceTransferredEx(state, rid, true, 0);
    }

    fn markResourceTransferredEx(self: *Checker, state: *AnalysisState, rid: ResId, to_arg: bool, depth: u8) Allocator.Error!void {
        if (depth >= 16) return;
        const tr_state: ResState = .{ .transferred = true };
        if (depth > 0 and state.res[rid].state.eql(tr_state) and !state.res[rid].pending) return;
        setResourceState(state, rid, tr_state, null, null);
        state.res[rid].pending = false;
        if (to_arg) {
            state.res[rid].transferred_to_arg = true;
        } else {
            state.res[rid].transferred_to_arg = false;
        }
        try self.updateAllForResource(state, rid, tr_state, null);
        if (rid < state.heap_fields.len) {
            for (state.heap_fields[rid]) |sb| {
                if (!sb.is_borrowed_view and !sb.is_conditional) {
                    try self.markResourceTransferredEx(state, sb.res_id, to_arg, depth + 1);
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
        if (depth >= 16) return;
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
                if ((cur_entry.state.alive or cur_entry.pending) and !cur_entry.state.freed and !cur_entry.state.transferred) {
                    const note: ?Note = if (cur_entry.alloc_loc) |al| .{
                        .src_loc = ZestCommon.resolveLoc(self.zcu, al),
                        .msg = "previous allocation created here",
                    } else null;
                    if (self.resources.items[sb.res_id].var_name) |vname| {
                        return ZestCommon.reportError(
                            self.zcu,
                            self.anal_unit,
                            ZestCommon.resolveLoc(self.zcu, self.diagLoc()),
                            note,
                            "zest.own.leak: overwriting '{s}' leaks previously allocated memory",
                            .{vname},
                        );
                    }
                    return ZestCommon.reportError(
                        self.zcu,
                        self.anal_unit,
                        ZestCommon.resolveLoc(self.zcu, self.diagLoc()),
                        note,
                        "zest.own.leak: overwriting owned variable leaks previously allocated memory",
                        .{},
                    );
                }
            }
        }

        var next_bindings: std.ArrayList(SlotBinding) = .empty;
        for (bindings_ptr.*) |sb| {
            const remove = if (path.hasWildcard())
                false
            else if (clear_existing_children)
                path.overlap(sb.path) and !sb.path.hasWildcard()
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
                .is_arena_borrow = rr.is_arena_borrow,
                .arena_epoch_at_load = rr.arena_epoch_at_load,
                .from_partial_select = rr.from_partial_select,
                .from_optional_call = rr.from_optional_call,
            });
            if (var_name) |vname| {
                if (self.resources.items[rr.res_id].var_name == null) {
                    self.resources.items[rr.res_id].var_name = vname;
                }
            }
        }
        bindings_ptr.* = next_bindings.items;
    }

    fn setPtrBindingsAtPath(
        self: *Checker,
        bindings_ptr: *[]const SlotPtrBinding,
        path: FieldPath,
        ptrs: []const PtrOrigin,
        clear_existing_children: bool,
    ) Allocator.Error!void {
        var next_bindings: std.ArrayList(SlotPtrBinding) = .empty;
        var merged_wildcard: []const PtrOrigin = ptrs;
        for (bindings_ptr.*) |sb| {
            if (path.hasWildcard() and sb.path.eql(path)) {
                merged_wildcard = try self.mergePtrOriginSlices(merged_wildcard, sb.ptrs);
                continue;
            }
            const remove = if (path.hasWildcard())
                false
            else if (clear_existing_children)
                path.overlap(sb.path) and !sb.path.hasWildcard()
            else
                sb.path.eql(path);
            if (!remove) {
                try next_bindings.append(self.arena, sb);
            }
        }
        if (merged_wildcard.len > 0) {
            try next_bindings.append(self.arena, .{
                .path = path,
                .ptrs = merged_wildcard,
            });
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
            .src_loc = ZestCommon.resolveLoc(self.zcu, fl),
            .msg = "freed here",
        } else if (entry.alloc_loc) |al| .{
            .src_loc = ZestCommon.resolveLoc(self.zcu, al),
            .msg = "allocated here",
        } else null;

        if (self.resources.items[rid].var_name) |vname| {
            return ZestCommon.reportError(
                self.zcu,
                self.anal_unit,
                ZestCommon.resolveLoc(self.zcu, self.diagLoc()),
                note,
                "zest.own.use_after_free: use of '{s}' after free",
                .{vname},
            );
        }
        return ZestCommon.reportError(
            self.zcu,
            self.anal_unit,
            ZestCommon.resolveLoc(self.zcu, self.diagLoc()),
            note,
            "zest.own.use_after_free: use of memory after free",
            .{},
        );
    }

    fn reportDoubleFree(self: *const Checker, rid: ResId, entry: ResEntry) Zcu.SemaError {
        const note: ?Note = if (entry.free_loc) |fl| .{
            .src_loc = ZestCommon.resolveLoc(self.zcu, fl),
            .msg = "previously freed here",
        } else if (entry.alloc_loc) |al| .{
            .src_loc = ZestCommon.resolveLoc(self.zcu, al),
            .msg = "allocated here",
        } else null;

        if (self.resources.items[rid].var_name) |vname| {
            return ZestCommon.reportError(
                self.zcu,
                self.anal_unit,
                ZestCommon.resolveLoc(self.zcu, self.diagLoc()),
                note,
                "zest.own.double_free: double free of '{s}'",
                .{vname},
            );
        }
        return ZestCommon.reportError(
            self.zcu,
            self.anal_unit,
            ZestCommon.resolveLoc(self.zcu, self.diagLoc()),
            note,
            "zest.own.double_free: double free of allocated memory",
            .{},
        );
    }

    fn reportLeak(self: *const Checker, rid: ResId, entry: ResEntry, msg_loc: DbgLoc) Zcu.SemaError {
        const note: ?Note = if (entry.alloc_loc) |al| .{
            .src_loc = ZestCommon.resolveLoc(self.zcu, al),
            .msg = "allocation created here",
        } else null;

        if (self.resources.items[rid].var_name) |vname| {
            return ZestCommon.reportError(
                self.zcu,
                self.anal_unit,
                ZestCommon.resolveLoc(self.zcu, msg_loc),
                note,
                "zest.own.leak: '{s}' leaks allocated memory without being freed",
                .{vname},
            );
        }
        return ZestCommon.reportError(
            self.zcu,
            self.anal_unit,
            ZestCommon.resolveLoc(self.zcu, msg_loc),
            note,
            "zest.own.leak: allocated memory leaks without being freed",
            .{},
        );
    }

    fn isDeadAfterFreeOrTransfer(entry: ResEntry, from_global: bool, is_borrowed_view: bool) bool {
        if (entry.state.freed) return true;
        return entry.state.transferred and !entry.state.alive and !entry.state.unalloc and
            !from_global and !is_borrowed_view and !entry.transferred_to_arg;
    }

    fn checkResRefsNotFreed(self: *const Checker, state: *const AnalysisState, refs: []const ResRef, report_errors: bool) Zcu.SemaError!void {
        if (!report_errors) return;
        for (refs) |rr| {
            if (!self.shouldTrackRes(rr.res_id)) continue;
            const entry = effectiveState(state, rr);
            if (isDeadAfterFreeOrTransfer(entry, rr.from_global, rr.is_borrowed_view)) {
                return self.reportUaf(rr.res_id, entry);
            }
        }
    }

    fn checkPtrAccess(self: *const Checker, state: *const AnalysisState, ptr_ref: Air.Inst.Ref, report_errors: bool) Zcu.SemaError!void {
        if (!report_errors) return;
        if (self.isHeapPtr(ptr_ref)) {
            try self.checkResRefsNotFreed(state, self.getInstRes(ptr_ref), true);
        }
        for (self.getInstPtrs(ptr_ref)) |po| {
            switch (po) {
                .heap => |hp| try self.checkResRefsNotFreed(state, hp.refs, true),
                .slot => |sp| {
                    if ((sp.is_container_field or sp.is_slice_meta) and sp.alloc_idx < state.slots.len) {
                        for (state.slots[sp.alloc_idx]) |sb| {
                            if (!sb.path.overlap(sp.path)) continue;
                            if (!self.shouldTrackRes(sb.res_id)) continue;
                            const entry = effectiveState(state, .{
                                .res_id = sb.res_id,
                                .from_slot = sp.alloc_idx,
                                .slot_path = sb.path,
                                .is_borrowed_view = sb.is_borrowed_view,
                                .is_arena_borrow = sb.is_arena_borrow,
                                .arena_epoch_at_load = sb.arena_epoch_at_load,
                            });
                            if (isDeadAfterFreeOrTransfer(entry, false, sb.is_borrowed_view)) {
                                return self.reportUaf(sb.res_id, entry);
                            }
                        }
                    }
                },
                .global => |gp| {
                    if (self.global_indices.get(gp.nav)) |gidx| {
                        for (state.global_bindings[gidx]) |sb| {
                            if (!sb.path.overlap(gp.path)) continue;
                            if (!self.shouldTrackRes(sb.res_id)) continue;
                            const entry = effectiveState(state, .{
                                .res_id = sb.res_id,
                                .from_global = true,
                                .is_borrowed_view = sb.is_borrowed_view,
                                .is_arena_borrow = sb.is_arena_borrow,
                                .arena_epoch_at_load = sb.arena_epoch_at_load,
                            });
                            if (isDeadAfterFreeOrTransfer(entry, true, sb.is_borrowed_view)) {
                                return self.reportUaf(sb.res_id, entry);
                            }
                        }
                    }
                },
                .arg => {},
            }
        }
    }

    fn checkRefUse(self: *const Checker, state: *const AnalysisState, ref: Air.Inst.Ref, report_errors: bool) Zcu.SemaError!void {
        if (!report_errors) return;
        try self.checkResRefsNotFreed(state, self.getInstRes(ref), true);
        for (self.getInstPtrs(ref)) |po| {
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
                                const entry = effectiveState(state, .{
                                    .res_id = sb.res_id,
                                    .from_slot = sp.alloc_idx,
                                    .slot_path = sb.path,
                                    .is_borrowed_view = sb.is_borrowed_view,
                                    .is_arena_borrow = sb.is_arena_borrow,
                                    .arena_epoch_at_load = sb.arena_epoch_at_load,
                                });
                                if (isDeadAfterFreeOrTransfer(entry, false, sb.is_borrowed_view)) {
                                    return self.reportUaf(sb.res_id, entry);
                                }
                            }
                        }
                    }
                },
                .global => |gp| {
                    if (self.global_indices.get(gp.nav)) |gidx| {
                        for (state.global_bindings[gidx]) |sb| {
                            if (!sb.path.overlap(gp.path)) continue;
                            if (!self.shouldTrackRes(sb.res_id)) continue;
                            const entry = effectiveState(state, .{
                                .res_id = sb.res_id,
                                .from_global = true,
                                .is_borrowed_view = sb.is_borrowed_view,
                                .is_arena_borrow = sb.is_arena_borrow,
                                .arena_epoch_at_load = sb.arena_epoch_at_load,
                            });
                            if (isDeadAfterFreeOrTransfer(entry, true, sb.is_borrowed_view)) {
                                return self.reportUaf(sb.res_id, entry);
                            }
                        }
                    }
                },
                .arg => {},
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
                if (rr.is_arena_borrow) {
                    if (!existing.is_arena_borrow) {
                        existing.is_arena_borrow = true;
                        existing.arena_epoch_at_load = rr.arena_epoch_at_load;
                    } else if (rr.arena_epoch_at_load < existing.arena_epoch_at_load) {
                        existing.arena_epoch_at_load = rr.arena_epoch_at_load;
                    }
                }
                existing.from_global = existing.from_global and rr.from_global;
                existing.from_partial_select = existing.from_partial_select or rr.from_partial_select;
                existing.from_wildcard_elem = existing.from_wildcard_elem or rr.from_wildcard_elem;
                existing.from_optional_call = existing.from_optional_call or rr.from_optional_call;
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
        for (try self.effectivePtrs(ref)) |po| {
            switch (po) {
                .slot => |sp| {
                    if (sp.alloc_idx < state.slots.len) {
                        for (state.slots[sp.alloc_idx]) |sb| {
                            if (sp.path.overlap(sb.path) and (include_borrowed or !sb.is_borrowed_view)) {
                                try self.appendUniqueResRef(out, sb.toResRef(
                                    sp.alloc_idx,
                                    sb.path,
                                    false,
                                    !sb.state.freed,
                                    state.res[sb.res_id].free_epoch,
                                ));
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
                                        try self.appendUniqueResRef(out, sb.toResRef(null, null, false, false, 0));
                                    }
                                }
                            }
                        }
                    }
                },
                .global => |gp| {
                    if (self.global_indices.get(gp.nav)) |gidx| {
                        for (state.global_bindings[gidx]) |sb| {
                            if (gp.path.overlap(sb.path) and (include_borrowed or !sb.is_borrowed_view)) {
                                try self.appendUniqueResRef(out, sb.toResRef(null, null, true, false, 0));
                            }
                        }
                    }
                },
                .arg => {},
            }
        }
    }

    fn dbgLocEql(a: DbgLoc, b: DbgLoc) bool {
        return a.nav == b.nav and a.has_dbg == b.has_dbg and a.line == b.line and a.column == b.column;
    }

    fn freeResRefs(
        self: *Checker,
        state: *AnalysisState,
        refs: []const ResRef,
        is_arena_alloc_free: bool,
        report_errors: bool,
    ) Zcu.SemaError!void {
        const loc = self.diagLoc();
        for (refs) |rr| {
            const entry = effectiveState(state, rr);
            if (rr.is_borrowed_view) {
                if (rr.is_arena_borrow and is_arena_alloc_free) {
                    if (entry.state.freed and report_errors and self.shouldTrackRes(rr.res_id)) {
                        return self.reportUaf(rr.res_id, entry);
                    }
                    continue;
                }
                if (report_errors and self.shouldTrackRes(rr.res_id)) {
                    return self.reportDoubleFree(rr.res_id, entry);
                }
                continue;
            }
            if (entry.state.freed) {
                if (rr.from_wildcard_elem and (entry.state.alive or entry.state.transferred) and
                    self.loop_repeats.count() > 0 and
                    entry.free_loc != null and dbgLocEql(entry.free_loc.?, loc))
                {
                    continue;
                }
                if (report_errors and self.shouldTrackRes(rr.res_id)) {
                    return self.reportDoubleFree(rr.res_id, entry);
                }
                continue;
            }
            if (entry.state.transferred and !entry.state.alive and !entry.state.unalloc and !rr.from_global and !entry.transferred_to_arg) {
                if (report_errors and self.shouldTrackRes(rr.res_id)) {
                    return self.reportDoubleFree(rr.res_id, entry);
                }
                continue;
            }
            try self.markResourceFreed(state, rr.res_id, loc, rr.from_partial_select or rr.from_wildcard_elem);
            if (rr.from_wildcard_elem and self.loop_repeats.count() > 0) {
                state.res[rr.res_id].freed_in_wildcard_loop = true;
            }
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
        if (!prev.state.alive and !prev.pending) return;

        // Check if cur is stored in a named `var` slot (ping-pong loop pattern) or transferred into heap_fields / global_bindings.
        if (skip_if_in_var_slot) {
            var held_in_named_slot = false;
            for (state.slots, 0..) |slot_slice, aidx| {
                if (self.allocs.items[aidx].var_name == null) continue;
                for (slot_slice) |sb| {
                    if (sb.res_id == pair.cur and !sb.is_borrowed_view and (sb.state.alive or prev.pending)) {
                        held_in_named_slot = true;
                        break;
                    }
                }
                if (held_in_named_slot) break;
            }
            var held_in_heap_or_global = false;
            for (state.heap_fields) |slice| {
                for (slice) |sb| {
                    if (sb.res_id == pair.cur and !sb.is_borrowed_view and (sb.state.alive or prev.pending)) {
                        held_in_heap_or_global = true;
                        break;
                    }
                }
                if (held_in_heap_or_global) break;
            }
            if (!held_in_heap_or_global) {
                for (state.global_bindings) |slice| {
                    for (slice) |sb| {
                        if (sb.res_id == pair.cur and !sb.is_borrowed_view and (sb.state.alive or prev.pending)) {
                            held_in_heap_or_global = true;
                            break;
                        }
                    }
                    if (held_in_heap_or_global) break;
                }
            }
            if (held_in_named_slot or held_in_heap_or_global) {
                // Never clobber `pair.prev` in-place while `pair.prev` is still alive/pending in another binding.
                if (state.res[pair.prev].state.alive or state.res[pair.prev].pending) {
                    if (held_in_heap_or_global) {
                        // Fold pair.cur into pair.prev before resetting pair.cur so heap/global bindings never point to an .unalloc resource.
                        state.res[pair.prev].state = state.res[pair.prev].state.join(state.res[pair.cur].state);
                        if (state.res[pair.cur].pending) state.res[pair.prev].pending = true;
                        try self.replaceResInBindings(state.slots, pair.cur, pair.prev);
                        try self.replaceResInBindings(state.heap_fields, pair.cur, pair.prev);
                        try self.replaceResInBindings(state.global_bindings, pair.cur, pair.prev);
                        state.res[pair.cur] = .{
                            .state = .{ .unalloc = true },
                            .alloc_loc = loc,
                            .free_loc = null,
                            .free_epoch = state.res[pair.cur].free_epoch,
                            .arena_epoch = state.res[pair.cur].arena_epoch,
                            .pending = false,
                        };
                        return;
                    }
                } else {
                    // Shift previous iteration's resource to `pair.prev` so both live concurrently.
                    state.res[pair.prev] = state.res[pair.cur];
                    state.res[pair.cur] = .{
                        .state = .{ .unalloc = true },
                        .alloc_loc = loc,
                        .free_loc = null,
                        .free_epoch = state.res[pair.cur].free_epoch,
                        .arena_epoch = state.res[pair.cur].arena_epoch,
                        .pending = false,
                    };
                    if (pair.cur < state.heap_fields.len and pair.prev < state.heap_fields.len) {
                        state.heap_fields[pair.prev] = state.heap_fields[pair.cur];
                        state.heap_fields[pair.cur] = &.{};
                        state.heap_ptrs[pair.prev] = state.heap_ptrs[pair.cur];
                        state.heap_ptrs[pair.cur] = &.{};
                    }
                    try self.replaceResInBindings(state.slots, pair.cur, pair.prev);
                    try self.replaceResInBindings(state.heap_fields, pair.cur, pair.prev);
                    try self.replaceResInBindings(state.global_bindings, pair.cur, pair.prev);
                    return;
                }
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
    ) Zcu.SemaError!void {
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
                            try self.markResourceFreed(state, rr.res_id, pc.loc, rr.from_partial_select or rr.from_wildcard_elem);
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
                    if (pc.consumed.len > 0) {
                        self.rebindSlotContainer(
                            state,
                            pc.reset_slot_ptrs,
                            pc.consumed[0].res_id,
                            pc.reset_pair,
                            true,
                            id,
                            pc.loc,
                        ) catch {};
                        for (pc.consumed[1..]) |rr| {
                            try self.moveContainerElements(state, rr.res_id, id);
                            try self.markSingleResourceTransferred(state, rr.res_id);
                        }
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
                    if (!pc.is_arena_backed) {
                        setResourceState(state, cid, .{ .alive = true }, state.res[cid].alloc_loc orelse pc.loc, null);
                        try self.updateAllForResource(state, cid, .{ .alive = true }, null);
                    }
                }
                if (pc.pending_elem_store_kind != .none) {
                    if (pc.pending_elem_container) |cre| {
                        const ip = &self.zcu.intern_pool;
                        for (pc.pending_elem_args) |arg| {
                            if (!isMemAllocatorType(self.air.typeOf(arg, ip), self.zcu)) {
                                try self.bindContainerStoredElem(state, cre, arg, pc.pending_elem_store_kind, pc.pending_elem_report);
                            }
                        }
                    }
                }
            },
            .helper_call => {
                for (pc.helper_allocs) |ha| {
                    if (!state.res[ha.res_id].pending) continue;
                    state.res[ha.res_id].pending = false;
                    const next_s: ResState = if (ha.is_conditional) .{ .alive = true, .unalloc = true } else .{ .alive = true };
                    setResourceState(state, ha.res_id, next_s, pc.loc, null);
                    try self.updateAllForResource(state, ha.res_id, next_s, null);
                }
            },
        }
    }

    fn activatePending(self: *Checker, state: *AnalysisState, src_ref: Air.Inst.Ref) Zcu.SemaError!void {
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

    fn clearPending(self: *Checker, state: *AnalysisState, src_ref: Air.Inst.Ref) Allocator.Error!void {
        if (src_ref.toIndex()) |src_inst| {
            if (self.pending_calls.get(src_inst)) |pc| {
                if (pc.res_id) |id| state.res[id].pending = false;
                for (pc.helper_allocs) |ha| state.res[ha.res_id].pending = false;
            }
        }
        var refs: std.ArrayList(ResRef) = .empty;
        try self.collectArgResRefs(state, src_ref, false, &refs);
        for (refs.items) |rr| {
            state.res[rr.res_id].pending = false;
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
            const effectively_alive = entry.state.alive and !(entry.state.freed and entry.freed_in_wildcard_loop);
            if (effectively_alive or entry.pending) {
                const rid: ResId = @intCast(raw_rid);
                if (!self.shouldTrackRes(rid)) continue;
                return self.reportLeak(rid, entry, exit_loc);
            }
        }
    }

    // -----------------------------------------------------------------------
    // Block join & loop fixed-point machinery
    // -----------------------------------------------------------------------

    fn initBlockJoin(self: *Checker, inst: Air.Inst.Index) Allocator.Error!void {
        try self.block_joins.put(self.arena, inst, .{});
    }

    fn finishBlockJoin(self: *Checker, inst: Air.Inst.Index, state: *AnalysisState) Allocator.Error!bool {
        const join = self.block_joins.fetchRemove(inst).?.value;
        const join_state = join.state orelse return false;
        state.* = join_state;
        // If an inlined std.mem.Allocator helper returning !T joined an activated normal path and a cleared error path,
        // re-arm its PendingCall on `inst` so the caller's `try`/`catch` cleans up the error path cleanly.
        const ret_ty = self.air.typeOfIndex(inst, &self.zcu.intern_pool);
        if (!ZestCommon.isPoisonOrNone(ret_ty)) {
            const rtag = ret_ty.zigTypeTag(self.zcu);
            if (rtag == .error_union or rtag == .optional) {
                for (join.res.res) |rr| {
                    const re = state.res[rr.res_id];
                    if (re.state.alive and re.state.unalloc and !re.state.freed and !re.pending) {
                        if (self.pending_by_res.get(rr.res_id)) |pc| {
                            state.res[rr.res_id].state = .{ .unalloc = true };
                            state.res[rr.res_id].pending = true;
                            try self.updateAllForResource(state, rr.res_id, .{ .unalloc = true }, null);
                            try self.pending_calls.put(self.arena, inst, pc);
                        }
                    }
                }
            }
        }
        try self.setInstVal(inst, join.res);
        return true;
    }

    fn collectUntransferredAlive(
        self: *Checker,
        state: *const AnalysisState,
        refs: []const ResRef,
    ) Allocator.Error![]const ResId {
        var list: std.ArrayList(ResId) = .empty;
        for (state.res, 0..) |entry, raw_rid| {
            if (!entry.state.alive) continue;
            const rid: ResId = @intCast(raw_rid);
            var in_res = false;
            for (refs) |rr| {
                if (rr.res_id == rid and !rr.is_borrowed_view) {
                    in_res = true;
                    break;
                }
            }
            if (!in_res) try list.append(self.arena, rid);
        }
        return list.items;
    }

    fn mergeBlockJoin(
        self: *Checker,
        block_inst: Air.Inst.Index,
        state: *const AnalysisState,
        result_ref: Air.Inst.Ref,
    ) Allocator.Error!void {
        const join = self.block_joins.getPtr(block_inst) orelse return;
        const src = try self.effectiveVal(result_ref);
        const res_arena: ?bool = if (isMemAllocatorType(unwrapOptAndErr(self.air.typeOf(result_ref, &self.zcu.intern_pool), self.zcu), self.zcu))
            src.is_arena_alloc == true
        else
            null;
        const res_non_err = self.isGuaranteedNonErrRef(result_ref);

        if (join.state) |*existing| {
            const cur_untransferred = try self.collectUntransferredAlive(state, src.res);
            const prev_untransferred = try self.collectUntransferredAlive(existing, join.res.res);
            const m_lb = try self.mergeSlotBindings(join.res.loaded_bindings, src.loaded_bindings, existing.res, state.res);
            _ = try self.joinStateInto(existing, state);
            join.res.res = try self.mergeBranchResRefs(
                join.res.res,
                prev_untransferred,
                src.res,
                cur_untransferred,
            );
            join.res.ptrs = try self.mergePtrOriginSlices(join.res.ptrs, src.ptrs);
            join.res.is_heap_ptr = join.res.is_heap_ptr or src.is_heap_ptr;
            join.res.is_sliced_view = join.res.is_sliced_view or src.is_sliced_view;
            if (res_arena) |ra| {
                const prev_ok = join.res.is_arena_alloc == true;
                join.res.is_arena_alloc = prev_ok and ra;
                if (!(prev_ok and ra) or join.res.arena_res != src.arena_res) {
                    join.res.arena_res = null;
                }
            }
            join.res.guaranteed_non_err = join.res.guaranteed_non_err and res_non_err;
            join.res.loaded_bindings = m_lb.list;
            const m_lpb = try self.mergeSlotPtrBindings(join.res.loaded_ptr_bindings, src.loaded_ptr_bindings);
            join.res.loaded_ptr_bindings = m_lpb.list;
            const m_lab = try self.mergeSlotArenaBindings(join.res.loaded_arena_bindings, src.loaded_arena_bindings);
            join.res.loaded_arena_bindings = m_lab.list;
        } else {
            join.state = try self.cloneState(state);
            join.res = .{
                .res = src.res,
                .ptrs = src.ptrs,
                .is_heap_ptr = src.is_heap_ptr,
                .is_sliced_view = src.is_sliced_view,
                .is_arena_alloc = res_arena,
                .arena_res = src.arena_res,
                .guaranteed_non_err = res_non_err,
                .loaded_bindings = src.loaded_bindings,
                .loaded_ptr_bindings = src.loaded_ptr_bindings,
                .loaded_arena_bindings = src.loaded_arena_bindings,
            };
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
        return switch (tag) {
            .wrap_errunion_payload => true,
            .block, .dbg_inline_block, .select, .error_cast => self.getInstVal(ref).guaranteed_non_err,
            else => false,
        };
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
        join: BlockJoin,
    };

    fn saveBlockJoins(self: *Checker) Allocator.Error![]SavedBlockJoin {
        var list: std.ArrayList(SavedBlockJoin) = .empty;
        var it = self.block_joins.iterator();
        while (it.next()) |entry| {
            var join = entry.value_ptr.*;
            if (join.state) |*sv| join.state = try self.cloneState(sv);
            try list.append(self.arena, .{
                .inst = entry.key_ptr.*,
                .join = join,
            });
        }
        return list.items;
    }

    fn restoreBlockJoins(self: *Checker, saved: []const SavedBlockJoin, clone_values: bool) Allocator.Error!void {
        for (saved) |sj| {
            var join = sj.join;
            if (clone_values) {
                if (join.state) |*sv| join.state = try self.cloneState(sv);
            }
            self.block_joins.putAssumeCapacity(sj.inst, join);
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
        const max_iters: usize = 256;
        while (iter < max_iters) : (iter += 1) {
            try self.restoreBlockJoins(saved_joins, true);
            self.cur_dbg = saved_dbg;
            try self.loop_repeats.put(self.arena, loop_inst, null);

            var iter_state = try self.cloneState(&header_state);
            _ = try self.analyzeBody(body, &iter_state, false);

            const repeat_opt = self.loop_repeats.fetchRemove(loop_inst).?.value;
            if (repeat_opt) |repeat_state| {
                const changed = try self.joinStateInto(&header_state, &repeat_state);
                for (header_state.res, repeat_state.res) |*d, s| {
                    if (s.freed_in_wildcard_loop) d.freed_in_wildcard_loop = true;
                }
                if (!changed) break;
                if (iter + 1 == max_iters) try self.widenState(&header_state, &repeat_state);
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

    fn hasOtherLiveBinding(state: *const AnalysisState, rid: ResId) bool {
        for (state.slots) |slice| {
            for (slice) |sb| {
                if (sb.res_id == rid and !sb.is_borrowed_view and !sb.state.freed) return true;
            }
        }
        for (state.heap_fields) |slice| {
            for (slice) |sb| {
                if (sb.res_id == rid and !sb.is_borrowed_view and !sb.state.freed) return true;
            }
        }
        for (state.global_bindings) |slice| {
            for (slice) |sb| {
                if (sb.res_id == rid and !sb.is_borrowed_view and !sb.state.freed) return true;
            }
        }
        return false;
    }

    fn optRefDirectlyReadsSlot(self: *const Checker, ref: Air.Inst.Ref, target_aidx: u32) bool {
        var cur = ref;
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        var steps: usize = 0;
        while (steps < 16) : (steps += 1) {
            const inst = cur.toIndex() orelse return false;
            const idx = @backingInt(inst);
            switch (tags[idx]) {
                .alloc => return self.alloc_indices.get(inst) == target_aidx,
                .load,
                .bit_cast,
                .ptr_cast,
                .addrspace_cast,
                .optional_payload,
                .optional_payload_ptr,
                .unwrap_errunion_payload,
                .unwrap_errunion_payload_ptr,
                .struct_field_ptr_index_0,
                .struct_field_ptr_index_1,
                .struct_field_ptr_index_2,
                .struct_field_ptr_index_3,
                => cur = datas[idx].ty_op.operand,
                .struct_field_ptr => {
                    const sf = self.air.extraData(Air.StructField, datas[idx].ty_pl.payload).data;
                    cur = sf.struct_operand;
                },
                else => return false,
            }
        }
        return false;
    }

    fn refineOptionalCondition(
        self: *Checker,
        cond_ref: Air.Inst.Ref,
        then_state: *AnalysisState,
        else_state: *AnalysisState,
    ) Zcu.SemaError!void {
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
        try self.clearPending(null_state, opt_ref);

        var refs: std.ArrayList(ResRef) = .empty;
        try self.collectArgResRefs(null_state, opt_ref, false, &refs);
        for (refs.items) |rr| {
            var reachable_via_unfreed_null = false;
            if (rr.from_slot) |aidx| {
                if (aidx < non_null_state.slots.len and self.optRefDirectlyReadsSlot(opt_ref, aidx)) {
                    const updated = try self.arena.dupe(SlotBinding, non_null_state.slots[aidx]);
                    for (updated) |*sb| {
                        const match_res = sb.res_id == rr.res_id;
                        const match_path = if (rr.slot_path) |sp|
                            (if (sp.hasWildcard()) sp.overlap(sb.path) else ((sp.eql(sb.path) or sp.isStrictPrefix(sb.path)) and !sb.path.hasWildcard()))
                        else
                            true;
                        if (match_res and match_path) {
                            sb.from_optional_call = false;
                        }
                    }
                    non_null_state.slots[aidx] = updated;
                }
                if (aidx < null_state.slots.len and self.optRefDirectlyReadsSlot(opt_ref, aidx)) {
                    var kept: std.ArrayList(SlotBinding) = .empty;
                    for (null_state.slots[aidx]) |sb| {
                        const match_res = sb.res_id == rr.res_id;
                        const match_path = if (rr.slot_path) |sp|
                            (if (sp.hasWildcard()) sp.overlap(sb.path) else ((sp.eql(sb.path) or sp.isStrictPrefix(sb.path)) and !sb.path.hasWildcard()))
                        else
                            true;
                        if (match_res and match_path) {
                            if (sb.from_partial_select) reachable_via_unfreed_null = true;
                        } else {
                            try kept.append(self.arena, sb);
                        }
                    }
                    null_state.slots[aidx] = kept.items;
                }
            }
            const s = null_state.res[rr.res_id].state;
            const is_opt_alloc = rr.from_optional_call and !reachable_via_unfreed_null;
            const sole_holder = !hasOtherLiveBinding(null_state, rr.res_id) and !rr.from_partial_select and !reachable_via_unfreed_null;
            if (sole_holder and (s.unalloc or s.freed or is_opt_alloc) and s.alive and !s.transferred) {
                null_state.res[rr.res_id].state.alive = false;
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
    ) Zcu.SemaError!?ErrBranchInfo {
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
        const err_state = if (is_non_err_branch) else_state else then_state;
        try self.activatePending(ok_state, eu_ref);
        try self.clearPending(err_state, eu_ref);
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
                        try self.setSinglePtrOrigin(inst, .arg);
                    }
                },
                .runtime_nav_ptr => {
                    try self.setSinglePtrOrigin(inst, .{ .global = .{ .nav = data.ty_nav.nav, .path = .{} } });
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
                            .arena_epoch = state.res[cid].arena_epoch,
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
                            .arena_epoch = state.res[ec.res_id].arena_epoch,
                            .pending = false,
                        };
                    }
                    state.slots[aidx] = &.{};
                    state.slot_arena_bindings[aidx] = &.{};
                    state.slot_ptrs[aidx] = &.{};
                    try self.setSinglePtrOrigin(inst, .{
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
                => {
                    try self.propagateMetadata(inst, data.ty_op.operand);
                },
                .error_cast => {
                    var val = try self.inheritedMetadata(data.ty_op.operand);
                    val.guaranteed_non_err = self.isGuaranteedNonErrRef(data.ty_op.operand);
                    try self.setInstVal(inst, val);
                },
                .optional_payload,
                .optional_payload_ptr,
                => {
                    var val = try self.inheritedMetadata(data.ty_op.operand);
                    if (val.res.len > 0) {
                        const duped = try self.arena.dupe(ResRef, val.res);
                        for (duped) |*rr| rr.from_optional_call = false;
                        val.res = duped;
                    }
                    if (val.loaded_bindings.len > 0) {
                        const duped_lb = try self.arena.dupe(SlotBinding, val.loaded_bindings);
                        for (duped_lb) |*lb| lb.from_optional_call = false;
                        val.loaded_bindings = duped_lb;
                    }
                    if (val.ptrs.len > 0) {
                        const duped_p = try self.arena.dupe(PtrOrigin, val.ptrs);
                        for (duped_p) |*po| {
                            if (po.* == .heap and po.heap.refs.len > 0) {
                                const hr = try self.arena.dupe(ResRef, po.heap.refs);
                                for (hr) |*rr| rr.from_optional_call = false;
                                po.heap.refs = hr;
                            }
                        }
                        val.ptrs = duped_p;
                    }
                    try self.setInstVal(inst, val);
                    try self.activatePending(state, data.ty_op.operand);
                },
                .unwrap_errunion_payload,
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
                    var val = try self.inheritedMetadata(data.ty_op.operand);
                    if (val.ptrs.len > 0) {
                        const updated = try self.arena.dupe(PtrOrigin, val.ptrs);
                        for (updated) |*po| {
                            if (po.* == .slot) {
                                po.slot.is_slice_meta = true;
                                po.slot.is_slice_len = (tag == .ptr_slice_len_ptr);
                            }
                        }
                        val.ptrs = updated;
                    }
                    try self.setInstVal(inst, val);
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
                    var val = try self.inheritedMetadata(bin.lhs);
                    if (val.res.len > 0) val.is_heap_ptr = true;
                    const was_sliced = val.is_sliced_view;
                    const was_elem = val.is_elem_ptr;
                    if (tag == .slice or tag == .ptr_add or tag == .ptr_sub) {
                        val.is_sliced_view = true;
                        val.is_elem_ptr = false;
                        try self.setInstVal(inst, val);
                        if (!was_sliced) {
                            if (val.ptrs.len > 0 or (val.is_heap_ptr and val.res.len > 0) or self.getGlobalNav(bin.lhs) != null) {
                                try self.deriveElemPtr(inst, bin.lhs, 0, true, was_elem);
                            }
                        }
                    } else if (tag == .slice_elem_ptr) {
                        val.is_sliced_view = false;
                        val.is_elem_ptr = true;
                        try self.setInstVal(inst, val);
                        if (!was_sliced) {
                            if (ZestCommon.getConstU64(self.zcu, bin.rhs)) |iv| {
                                if (iv <= std.math.maxInt(u32)) {
                                    try self.deriveElemPtr(inst, bin.lhs, @intCast(iv), false, false);
                                } else {
                                    try self.deriveElemPtr(inst, bin.lhs, 0, true, false);
                                }
                            } else {
                                try self.deriveElemPtr(inst, bin.lhs, 0, true, false);
                            }
                        }
                    } else if (tag == .ptr_elem_ptr) {
                        const base_ty = air.typeOf(bin.lhs, ip);
                        if (base_ty.zigTypeTag(self.zcu) == .pointer and
                            (base_ty.childType(self.zcu).zigTypeTag(self.zcu) == .array or
                                base_ty.ptrSize(self.zcu) == .many or
                                base_ty.ptrSize(self.zcu) == .c))
                        {
                            val.is_sliced_view = false;
                            val.is_elem_ptr = true;
                            try self.setInstVal(inst, val);
                            if (!was_sliced) {
                                const replace_last = was_elem and (base_ty.ptrSize(self.zcu) == .many or base_ty.ptrSize(self.zcu) == .c);
                                if (replace_last) {
                                    try self.deriveElemPtr(inst, bin.lhs, 0, true, true);
                                } else if (ZestCommon.getConstU64(self.zcu, bin.rhs)) |iv| {
                                    if (iv <= std.math.maxInt(u32)) {
                                        try self.deriveElemPtr(inst, bin.lhs, @intCast(iv), false, false);
                                    } else {
                                        try self.deriveElemPtr(inst, bin.lhs, 0, true, false);
                                    }
                                } else {
                                    try self.deriveElemPtr(inst, bin.lhs, 0, true, false);
                                }
                            }
                        } else {
                            try self.setInstVal(inst, val);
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
                    const lhs = try self.effectiveVal(bin.lhs);
                    const rhs = try self.effectiveVal(bin.rhs);
                    var alive_rids: std.ArrayList(ResId) = .empty;
                    for (state.res, 0..) |entry, raw_rid| {
                        if (entry.state.alive) try alive_rids.append(self.arena, @intCast(raw_rid));
                    }
                    const merged_res = try self.arena.dupe(ResRef, try self.mergeBranchResRefs(lhs.res, alive_rids.items, rhs.res, alive_rids.items));
                    for (merged_res) |*rr| {
                        var in_l = false;
                        for (lhs.res) |lr| {
                            if (lr.res_id == rr.res_id) {
                                in_l = true;
                                break;
                            }
                        }
                        var in_r = false;
                        for (rhs.res) |r_item| {
                            if (r_item.res_id == rr.res_id) {
                                in_r = true;
                                break;
                            }
                        }
                        if (in_l != in_r) rr.from_partial_select = true;
                    }
                    const mb = try self.mergeSlotBindings(lhs.loaded_bindings, rhs.loaded_bindings, state.res, state.res);
                    const mp = try self.mergeSlotPtrBindings(lhs.loaded_ptr_bindings, rhs.loaded_ptr_bindings);
                    const ma = try self.mergeSlotArenaBindings(lhs.loaded_arena_bindings, rhs.loaded_arena_bindings);
                    const both_arena = lhs.is_arena_alloc == true and rhs.is_arena_alloc == true;
                    try self.setInstVal(inst, .{
                        .res = merged_res,
                        .ptrs = try self.mergePtrOriginSlices(lhs.ptrs, rhs.ptrs),
                        .is_heap_ptr = lhs.is_heap_ptr or rhs.is_heap_ptr,
                        .is_sliced_view = lhs.is_sliced_view or rhs.is_sliced_view,
                        .is_elem_ptr = lhs.is_elem_ptr or rhs.is_elem_ptr,
                        .is_arena_alloc = if (both_arena) true else null,
                        .arena_res = if (both_arena and lhs.arena_res == rhs.arena_res) lhs.arena_res else null,
                        .guaranteed_non_err = self.isGuaranteedNonErrRef(bin.lhs) and self.isGuaranteedNonErrRef(bin.rhs),
                        .loaded_bindings = mb.list,
                        .loaded_ptr_bindings = mp.list,
                        .loaded_arena_bindings = ma.list,
                    });
                },
                .aggregate_init => {
                    const agg_ty = data.ty_pl.ty;
                    const len = @as(usize, @intCast(agg_ty.arrayLen(self.zcu)));
                    const elems: []const Air.Inst.Ref = @ptrCast(air.extra.items[data.ty_pl.payload..][0..len]);
                    var acc: []const ResRef = &.{};
                    var lb_list: std.ArrayList(SlotBinding) = .empty;
                    var lpb_list: std.ArrayList(SlotPtrBinding) = .empty;
                    var lab_list: std.ArrayList(SlotArenaBinding) = .empty;
                    for (elems, 0..) |elem, ei| {
                        const ev = try self.effectiveVal(elem);
                        acc = try self.mergeResRefSlices(acc, ev.res);
                        const prefix = (FieldPath{}).push(@intCast(ei));
                        try self.appendAggregateElemBindings(state, ev, prefix, &lb_list, &lpb_list, &lab_list);
                    }
                    try self.setInstVal(inst, .{
                        .res = acc,
                        .agg_elems = elems,
                        .loaded_bindings = lb_list.items,
                        .loaded_ptr_bindings = lpb_list.items,
                        .loaded_arena_bindings = lab_list.items,
                    });
                },
                .union_init => {
                    const ui = air.extraData(Air.UnionInit, data.ty_pl.payload).data;
                    const init_v = try self.effectiveVal(ui.init);
                    var lb_list: std.ArrayList(SlotBinding) = .empty;
                    var lpb_list: std.ArrayList(SlotPtrBinding) = .empty;
                    var lab_list: std.ArrayList(SlotArenaBinding) = .empty;
                    const prefix = (FieldPath{}).push(ui.field_index);
                    try self.appendAggregateElemBindings(state, init_v, prefix, &lb_list, &lpb_list, &lab_list);
                    try self.setInstVal(inst, .{
                        .res = init_v.res,
                        .loaded_bindings = lb_list.items,
                        .loaded_ptr_bindings = lpb_list.items,
                        .loaded_arena_bindings = lab_list.items,
                    });
                },
                .splat => {
                    const op_v = try self.effectiveVal(data.ty_op.operand);
                    var lb_list: std.ArrayList(SlotBinding) = .empty;
                    var lpb_list: std.ArrayList(SlotPtrBinding) = .empty;
                    var lab_list: std.ArrayList(SlotArenaBinding) = .empty;
                    const prefix = (FieldPath{}).pushWildcard();
                    try self.appendAggregateElemBindings(state, op_v, prefix, &lb_list, &lpb_list, &lab_list);
                    try self.setInstVal(inst, .{
                        .res = op_v.res,
                        .loaded_bindings = lb_list.items,
                        .loaded_ptr_bindings = lpb_list.items,
                        .loaded_arena_bindings = lab_list.items,
                    });
                },
                .array_elem_val => {
                    const lhs = data.bin_op.lhs;
                    const lhs_val = self.getInstVal(lhs);
                    if (lhs_val.agg_elems.len > 0) {
                        if (data.bin_op.rhs.toInterned()) |idx_ip| {
                            if (!ip.isUndef(idx_ip)) {
                                const iv = Value.fromInterned(idx_ip).toUnsignedInt(self.zcu);
                                if (iv < lhs_val.agg_elems.len) {
                                    try self.propagateMetadata(inst, lhs_val.agg_elems[@intCast(iv)]);
                                    continue;
                                }
                            }
                        }
                    }
                    if (lhs_val.loaded_bindings.len > 0 or lhs_val.loaded_ptr_bindings.len > 0) {
                        const const_idx = ZestCommon.getConstU64(self.zcu, data.bin_op.rhs);
                        var matched_refs: std.ArrayList(ResRef) = .empty;
                        var sub_bindings: std.ArrayList(SlotBinding) = .empty;
                        for (lhs_val.loaded_bindings) |lb| {
                            const match = lb.path.len > 0 and (lb.path.isWildcardAt(0) or const_idx == null or lb.path.indices[0] == const_idx.?);
                            if (match) {
                                const stripped = lb.path.stripPrefix(1);
                                try self.appendUniqueResRef(&matched_refs, lb.toResRef(null, null, false, false, 0));
                                if (stripped.len > 0) {
                                    var sb_copy = lb;
                                    sb_copy.path = stripped;
                                    try sub_bindings.append(self.arena, sb_copy);
                                }
                            }
                        }
                        var matched_ptrs: []const PtrOrigin = &.{};
                        var sub_ptrs: std.ArrayList(SlotPtrBinding) = .empty;
                        for (lhs_val.loaded_ptr_bindings) |lpb| {
                            const match = lpb.path.len > 0 and (lpb.path.isWildcardAt(0) or const_idx == null or lpb.path.indices[0] == const_idx.?);
                            if (match) {
                                const stripped = lpb.path.stripPrefix(1);
                                if (stripped.len == 0) {
                                    matched_ptrs = try self.mergePtrOriginSlices(matched_ptrs, lpb.ptrs);
                                } else {
                                    try sub_ptrs.append(self.arena, .{ .path = stripped, .ptrs = lpb.ptrs });
                                }
                            }
                        }
                        const refs = if (matched_refs.items.len > 0) matched_refs.items else lhs_val.res;
                        const is_ptr = refs.len > 0 and isTypedPtrOrSlice(air.typeOfIndex(inst, ip), self.zcu);
                        if (is_ptr) {
                            const single = try self.arena.alloc(PtrOrigin, 1);
                            single[0] = .{ .heap = .{ .refs = refs, .path = .{} } };
                            matched_ptrs = try self.mergePtrOriginSlices(matched_ptrs, single);
                        }
                        try self.setInstVal(inst, .{
                            .res = refs,
                            .ptrs = matched_ptrs,
                            .is_heap_ptr = is_ptr,
                            .loaded_bindings = sub_bindings.items,
                            .loaded_ptr_bindings = sub_ptrs.items,
                        });
                        continue;
                    }
                    try self.setInstHeapVal(inst, lhs_val.res, isTypedPtrOrSlice(air.typeOfIndex(inst, ip), self.zcu));
                },
                .agg_field_val => {
                    const sf = air.extraData(Air.StructField, data.ty_pl.payload).data;
                    const agg_val = self.getInstVal(sf.struct_operand);
                    if (agg_val.agg_elems.len > 0 and sf.field_index < agg_val.agg_elems.len) {
                        try self.propagateMetadata(inst, agg_val.agg_elems[sf.field_index]);
                        continue;
                    }
                    if (agg_val.loaded_bindings.len > 0 or agg_val.loaded_ptr_bindings.len > 0 or agg_val.loaded_arena_bindings.len > 0) {
                        var matched_refs: std.ArrayList(ResRef) = .empty;
                        var sub_bindings: std.ArrayList(SlotBinding) = .empty;
                        for (agg_val.loaded_bindings) |lb| {
                            if (lb.path.len > 0 and (lb.path.isWildcardAt(0) or lb.path.indices[0] == sf.field_index)) {
                                const stripped = lb.path.stripPrefix(1);
                                try self.appendUniqueResRef(&matched_refs, lb.toResRef(null, null, false, false, 0));
                                if (stripped.len > 0) {
                                    var sb_copy = lb;
                                    sb_copy.path = stripped;
                                    try sub_bindings.append(self.arena, sb_copy);
                                }
                            }
                        }
                        var matched_ptrs: []const PtrOrigin = &.{};
                        var sub_ptrs: std.ArrayList(SlotPtrBinding) = .empty;
                        for (agg_val.loaded_ptr_bindings) |lpb| {
                            if (lpb.path.len > 0 and (lpb.path.isWildcardAt(0) or lpb.path.indices[0] == sf.field_index)) {
                                const stripped = lpb.path.stripPrefix(1);
                                if (stripped.len == 0) {
                                    matched_ptrs = try self.mergePtrOriginSlices(matched_ptrs, lpb.ptrs);
                                } else {
                                    try sub_ptrs.append(self.arena, .{ .path = stripped, .ptrs = lpb.ptrs });
                                }
                            }
                        }
                        var is_arena: ?bool = null;
                        var arena_res: ?ResId = null;
                        var sub_arenas: std.ArrayList(SlotArenaBinding) = .empty;
                        for (agg_val.loaded_arena_bindings) |lab| {
                            if (lab.path.len > 0 and (lab.path.isWildcardAt(0) or lab.path.indices[0] == sf.field_index)) {
                                const stripped = lab.path.stripPrefix(1);
                                if (stripped.len == 0) {
                                    is_arena = true;
                                    arena_res = lab.arena_res;
                                } else {
                                    try sub_arenas.append(self.arena, .{ .path = stripped, .arena_res = lab.arena_res });
                                }
                            }
                        }
                        const refs = matched_refs.items;
                        const is_ptr = refs.len > 0 and isTypedPtrOrSlice(air.typeOfIndex(inst, ip), self.zcu);
                        if (is_ptr) {
                            const single = try self.arena.alloc(PtrOrigin, 1);
                            single[0] = .{ .heap = .{ .refs = refs, .path = .{} } };
                            matched_ptrs = try self.mergePtrOriginSlices(matched_ptrs, single);
                        }
                        try self.setInstVal(inst, .{
                            .res = refs,
                            .ptrs = matched_ptrs,
                            .is_heap_ptr = is_ptr,
                            .is_arena_alloc = is_arena,
                            .arena_res = arena_res,
                            .loaded_bindings = sub_bindings.items,
                            .loaded_ptr_bindings = sub_ptrs.items,
                            .loaded_arena_bindings = sub_arenas.items,
                        });
                        continue;
                    }
                    try self.setInstHeapVal(inst, agg_val.res, isTypedPtrOrSlice(air.typeOfIndex(inst, ip), self.zcu));
                },

                // Memory writes
                .store,
                .store_safe,
                .atomic_store_unordered,
                .atomic_store_monotonic,
                .atomic_store_release,
                .atomic_store_seq_cst,
                => {
                    try self.handleStore(state, inst, data.bin_op.lhs, data.bin_op.rhs, report_errors);
                },
                .set_union_tag => {
                    try self.checkPtrAccess(state, data.bin_op.lhs, report_errors);
                },
                .memset, .memset_safe => {
                    try self.checkPtrAccess(state, data.bin_op.lhs, report_errors);
                    try self.checkRefUse(state, data.bin_op.rhs, report_errors);
                    try self.handleMemset(state, data.bin_op.lhs, data.bin_op.rhs, report_errors);
                },
                .memcpy, .memmove => {
                    try self.checkPtrAccess(state, data.bin_op.lhs, report_errors);
                    try self.checkPtrAccess(state, data.bin_op.rhs, report_errors);
                    try self.checkRefUse(state, data.bin_op.rhs, report_errors);
                    try self.handleMemcpy(state, data.bin_op.lhs, data.bin_op.rhs, report_errors);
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
                    const bin = data.bin_op;
                    try self.checkRefUse(state, bin.lhs, report_errors);
                    const lhs_val = try self.effectiveVal(bin.lhs);
                    const elem_ty = air.typeOfIndex(inst, ip);
                    const is_ptr_tag = unwrapOptAndErr(elem_ty, self.zcu).zigTypeTag(self.zcu) == .pointer;
                    const const_idx = ZestCommon.getConstU64(self.zcu, bin.rhs);
                    const is_dyn = const_idx == null or lhs_val.is_sliced_view;
                    var out_refs: std.ArrayList(ResRef) = .empty;
                    var out_bindings: std.ArrayList(SlotBinding) = .empty;
                    var out_ptrs: []const PtrOrigin = &.{};
                    var out_ptr_bindings: std.ArrayList(SlotPtrBinding) = .empty;
                    var out_arena_bindings: std.ArrayList(SlotArenaBinding) = .empty;
                    var any_arena = false;
                    var all_arena = true;
                    var common_arena_res: ?ResId = null;
                    var first_arena = true;

                    for (lhs_val.ptrs) |po| {
                        switch (po) {
                            .heap => |hp| {
                                all_arena = false;
                                const elem_path = if (lhs_val.is_sliced_view)
                                    hp.path
                                else if (is_dyn)
                                    hp.path.pushWildcard()
                                else if (const_idx.? <= std.math.maxInt(u32))
                                    hp.path.push(@intCast(const_idx.?))
                                else
                                    hp.path.pushWildcard();
                                for (hp.refs) |hrr| {
                                    if (hrr.res_id >= state.heap_fields.len) continue;
                                    for (state.heap_fields[hrr.res_id]) |sb| {
                                        if (elem_path.overlap(sb.path)) {
                                            var rr = sb.toResRef(null, null, false, false, 0);
                                            rr.is_conditional = rr.is_conditional or is_dyn;
                                            rr.from_wildcard_elem = is_dyn or sb.path.hasWildcard();
                                            try self.appendUniqueResRef(&out_refs, rr);
                                            if (sb.path.len > elem_path.len) {
                                                var sub = sb;
                                                sub.path = sb.path.stripPrefix(elem_path.len);
                                                sub.is_conditional = sub.is_conditional or is_dyn;
                                                try out_bindings.append(self.arena, sub);
                                            }
                                        }
                                    }
                                    for (state.heap_ptrs[hrr.res_id]) |hpb| {
                                        if (elem_path.overlap(hpb.path)) {
                                            if (hpb.path.len <= elem_path.len) {
                                                if (is_ptr_tag) out_ptrs = try self.mergePtrOriginSlices(out_ptrs, hpb.ptrs);
                                            } else {
                                                try out_ptr_bindings.append(self.arena, .{
                                                    .path = hpb.path.stripPrefix(elem_path.len),
                                                    .ptrs = hpb.ptrs,
                                                });
                                            }
                                        }
                                    }
                                }
                            },
                            .slot => |sp| {
                                if (sp.alloc_idx < state.slots.len) {
                                    const elem_path = if (lhs_val.is_sliced_view)
                                        sp.path
                                    else if (is_dyn)
                                        sp.path.pushWildcard()
                                    else if (const_idx.? <= std.math.maxInt(u32))
                                        sp.path.push(@intCast(const_idx.?))
                                    else
                                        sp.path.pushWildcard();
                                    if (findSlotArenaBinding(state, sp.alloc_idx, elem_path)) |ab| {
                                        if (isMemAllocatorType(elem_ty, self.zcu)) {
                                            any_arena = true;
                                            if (first_arena) {
                                                common_arena_res = ab.arena_res;
                                                first_arena = false;
                                            } else if (common_arena_res != ab.arena_res) {
                                                common_arena_res = null;
                                            }
                                        } else {
                                            all_arena = false;
                                        }
                                    } else {
                                        all_arena = false;
                                    }
                                    for (state.slot_arena_bindings[sp.alloc_idx]) |ab| {
                                        if (elem_path.overlap(ab.path) and ab.path.len > elem_path.len) {
                                            try out_arena_bindings.append(self.arena, .{
                                                .path = ab.path.stripPrefix(elem_path.len),
                                                .arena_res = ab.arena_res,
                                            });
                                        }
                                    }
                                    for (state.slots[sp.alloc_idx]) |sb| {
                                        if (elem_path.overlap(sb.path)) {
                                            var rr = sb.toResRef(null, null, false, false, 0);
                                            rr.is_conditional = rr.is_conditional or is_dyn;
                                            rr.from_wildcard_elem = is_dyn or sb.path.hasWildcard();
                                            try self.appendUniqueResRef(&out_refs, rr);
                                            if (sb.path.len > elem_path.len) {
                                                var sub = sb;
                                                sub.path = sb.path.stripPrefix(elem_path.len);
                                                sub.is_conditional = sub.is_conditional or is_dyn;
                                                try out_bindings.append(self.arena, sub);
                                            }
                                        }
                                    }
                                    for (state.slot_ptrs[sp.alloc_idx]) |spb| {
                                        if (elem_path.overlap(spb.path)) {
                                            if (spb.path.len <= elem_path.len) {
                                                if (is_ptr_tag) out_ptrs = try self.mergePtrOriginSlices(out_ptrs, spb.ptrs);
                                            } else {
                                                try out_ptr_bindings.append(self.arena, .{
                                                    .path = spb.path.stripPrefix(elem_path.len),
                                                    .ptrs = spb.ptrs,
                                                });
                                            }
                                        }
                                    }
                                } else {
                                    all_arena = false;
                                }
                            },
                            .global => |gp| {
                                all_arena = false;
                                if (self.global_indices.get(gp.nav)) |gidx| {
                                    const elem_path = if (lhs_val.is_sliced_view)
                                        gp.path
                                    else if (is_dyn)
                                        gp.path.pushWildcard()
                                    else if (const_idx.? <= std.math.maxInt(u32))
                                        gp.path.push(@intCast(const_idx.?))
                                    else
                                        gp.path.pushWildcard();
                                    for (state.global_bindings[gidx]) |sb| {
                                        if (elem_path.overlap(sb.path)) {
                                            var rr = sb.toResRef(null, null, true, false, 0);
                                            rr.is_conditional = rr.is_conditional or is_dyn;
                                            rr.from_wildcard_elem = is_dyn or sb.path.hasWildcard();
                                            try self.appendUniqueResRef(&out_refs, rr);
                                            if (sb.path.len > elem_path.len) {
                                                var sub = sb;
                                                sub.path = sb.path.stripPrefix(elem_path.len);
                                                sub.is_conditional = sub.is_conditional or is_dyn;
                                                try out_bindings.append(self.arena, sub);
                                            }
                                        }
                                    }
                                    for (state.global_ptrs[gidx]) |gpb| {
                                        if (elem_path.overlap(gpb.path)) {
                                            if (gpb.path.len <= elem_path.len) {
                                                if (is_ptr_tag) out_ptrs = try self.mergePtrOriginSlices(out_ptrs, gpb.ptrs);
                                            } else {
                                                try out_ptr_bindings.append(self.arena, .{
                                                    .path = gpb.path.stripPrefix(elem_path.len),
                                                    .ptrs = gpb.ptrs,
                                                });
                                            }
                                        }
                                    }
                                }
                            },
                            .arg => {
                                all_arena = false;
                            },
                        }
                    }
                    if (lhs_val.ptrs.len == 0) {
                        for (lhs_val.res) |hrr| {
                            if (hrr.res_id >= state.heap_fields.len or !self.resources.items[hrr.res_id].kind.isContainer()) continue;
                            all_arena = false;
                            const elem_path = (FieldPath{}).pushWildcard();
                            for (state.heap_fields[hrr.res_id]) |sb| {
                                if (elem_path.overlap(sb.path)) {
                                    var rr = sb.toResRef(null, null, false, false, 0);
                                    rr.is_conditional = rr.is_conditional or is_dyn;
                                    rr.from_wildcard_elem = is_dyn or sb.path.hasWildcard();
                                    try self.appendUniqueResRef(&out_refs, rr);
                                    if (sb.path.len > elem_path.len) {
                                        var sub = sb;
                                        sub.path = sb.path.stripPrefix(elem_path.len);
                                        sub.is_conditional = sub.is_conditional or is_dyn;
                                        try out_bindings.append(self.arena, sub);
                                    }
                                }
                            }
                            for (state.heap_ptrs[hrr.res_id]) |hpb| {
                                if (elem_path.overlap(hpb.path)) {
                                    if (hpb.path.len <= elem_path.len) {
                                        if (is_ptr_tag) out_ptrs = try self.mergePtrOriginSlices(out_ptrs, hpb.ptrs);
                                    } else {
                                        try out_ptr_bindings.append(self.arena, .{
                                            .path = hpb.path.stripPrefix(elem_path.len),
                                            .ptrs = hpb.ptrs,
                                        });
                                    }
                                }
                            }
                        }
                    }
                    if (out_refs.items.len > 0 or out_ptrs.len > 0 or out_bindings.items.len > 0 or out_ptr_bindings.items.len > 0 or out_arena_bindings.items.len > 0 or (any_arena and all_arena)) {
                        const is_ptr = out_refs.items.len > 0 and isTypedPtrOrSlice(elem_ty, self.zcu);
                        if (is_ptr) {
                            const single = try self.arena.alloc(PtrOrigin, 1);
                            single[0] = .{ .heap = .{ .refs = out_refs.items, .path = .{} } };
                            out_ptrs = try self.mergePtrOriginSlices(out_ptrs, single);
                        }
                        try self.setInstVal(inst, .{
                            .res = out_refs.items,
                            .ptrs = out_ptrs,
                            .is_heap_ptr = is_ptr,
                            .is_arena_alloc = if (any_arena and all_arena) true else null,
                            .arena_res = if (any_arena and all_arena) common_arena_res else null,
                            .loaded_bindings = out_bindings.items,
                            .loaded_ptr_bindings = out_ptr_bindings.items,
                            .loaded_arena_bindings = out_arena_bindings.items,
                        });
                    }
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
                    const is_known_err = self.known_err_inst != null and ptr.toIndex() == self.known_err_inst.?;
                    var returned: std.ArrayList(ResRef) = .empty;
                    try self.collectArgResRefs(state, ptr, false, &returned);
                    try self.checkExitLeaks(state, returned.items, is_known_err, report_errors);
                    return .terminated;
                },

                // Control flow
                .block => {
                    const blk = air.unwrapBlock(inst);
                    try self.initBlockJoin(inst);
                    _ = try self.analyzeBody(blk.body, state, report_errors);
                    if (!try self.finishBlockJoin(inst, state)) {
                        return .terminated;
                    }
                },
                .dbg_inline_block => {
                    const dbg_blk = air.unwrapDbgBlock(inst);
                    const saved_nav = self.cur_nav;
                    const saved_dbg = self.cur_dbg;
                    const saved_is_zest = self.cur_is_zest;
                    const saved_zest_loc = self.zest_call_loc;
                    const saved_inline_kind = self.cur_inline_alloc_kind;
                    const inline_nav = self.zcu.funcInfo(dbg_blk.func).owner_nav;
                    const inline_nav_obj = ip.getNav(inline_nav);
                    const inline_name = inline_nav_obj.name.toSlice(ip);
                    const is_std_alloc_inline = saved_is_zest and isStdAllocatorInlineNav(self.zcu, inline_nav);
                    const inline_is_zest = self.zcu.fileByIndex(self.zcu.navFileScopeIndex(inline_nav)).isZest() or is_std_alloc_inline;
                    if (saved_is_zest and !self.zcu.fileByIndex(self.zcu.navFileScopeIndex(inline_nav)).isZest()) {
                        self.zest_call_loc = self.currentLoc();
                    }
                    self.cur_nav = inline_nav;
                    self.cur_dbg = null;
                    self.cur_is_zest = inline_is_zest;
                    self.cur_inline_alloc_kind = if (is_std_alloc_inline) blk: {
                        if (std.mem.eql(u8, inline_name, "rawFree")) break :blk .free;
                        if (std.mem.eql(u8, inline_name, "rawAlloc")) break :blk .alloc;
                        if (std.mem.eql(u8, inline_name, "rawRemap")) break :blk .realloc;
                        break :blk .helper;
                    } else null;
                    defer {
                        self.cur_nav = saved_nav;
                        self.cur_dbg = saved_dbg;
                        self.cur_is_zest = saved_is_zest;
                        self.zest_call_loc = saved_zest_loc;
                        self.cur_inline_alloc_kind = saved_inline_kind;
                    }

                    try self.initBlockJoin(inst);
                    const exit = try self.analyzeBody(dbg_blk.body, state, report_errors);
                    if (!(try self.finishBlockJoin(inst, state)) and exit == .terminated) {
                        return .terminated;
                    }
                },
                .@"try", .try_cold => {
                    const tr = air.unwrapTry(inst);
                    try self.propagateMetadata(inst, tr.error_union);
                    var err_state = try self.cloneState(state);
                    try self.clearPending(&err_state, tr.error_union);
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
                    try self.clearPending(&err_state, tp.error_union_ptr);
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
                    const max_iters: usize = 256;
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
                            const changed = try self.joinStateInto(&header_state, &repeat_state);
                            for (header_state.res, repeat_state.res) |*d, s| {
                                if (s.freed_in_wildcard_loop) d.freed_in_wildcard_loop = true;
                            }
                            if (!changed) break;
                            if (iter + 1 == max_iters) try self.widenState(&header_state, &repeat_state);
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

    fn findAnyEmbeddedContainerAt(self: *const Checker, aidx: u32, path: FieldPath) ?EmbeddedContainer {
        if (aidx >= self.allocs.items.len) return null;
        for (self.allocs.items[aidx].embedded_containers) |ec| {
            if (ec.path.overlap(path) and ec.path.len == path.len) return ec;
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

    fn appendAggregateElemBindings(
        self: *Checker,
        state: *const AnalysisState,
        ev: InstVal,
        prefix: FieldPath,
        lb_list: *std.ArrayList(SlotBinding),
        lpb_list: *std.ArrayList(SlotPtrBinding),
        lab_list: *std.ArrayList(SlotArenaBinding),
    ) Allocator.Error!void {
        for (ev.res) |rr| {
            const e = state.res[rr.res_id];
            try lb_list.append(self.arena, .{
                .path = prefix,
                .res_id = rr.res_id,
                .state = e.state,
                .free_loc = e.free_loc,
                .is_borrowed_view = rr.is_borrowed_view,
                .is_conditional = rr.is_conditional,
                .is_arena_borrow = rr.is_arena_borrow,
                .arena_epoch_at_load = rr.arena_epoch_at_load,
                .from_partial_select = rr.from_partial_select,
                .from_optional_call = rr.from_optional_call,
            });
        }
        for (ev.loaded_bindings) |sub| {
            var copy = sub;
            copy.path = prefix.appendPath(sub.path);
            try lb_list.append(self.arena, copy);
        }
        if (ev.ptrs.len > 0) {
            try lpb_list.append(self.arena, .{ .path = prefix, .ptrs = ev.ptrs });
        }
        for (ev.loaded_ptr_bindings) |sub| {
            try lpb_list.append(self.arena, .{ .path = prefix.appendPath(sub.path), .ptrs = sub.ptrs });
        }
        if (ev.is_arena_alloc == true) {
            try lab_list.append(self.arena, .{ .path = prefix, .arena_res = ev.arena_res });
        }
        for (ev.loaded_arena_bindings) |sub| {
            try lab_list.append(self.arena, .{ .path = prefix.appendPath(sub.path), .arena_res = sub.arena_res });
        }
    }

    fn deriveElemPtr(
        self: *Checker,
        inst: Air.Inst.Index,
        base_ref: Air.Inst.Ref,
        elem_idx: u32,
        is_wildcard: bool,
        replace_last: bool,
    ) Allocator.Error!void {
        const base = try self.effectiveVal(base_ref);
        var out_ptrs: std.ArrayList(PtrOrigin) = .empty;
        if (base.ptrs.len > 0) {
            for (base.ptrs) |po| {
                switch (po) {
                    .heap => |hp| {
                        const next_path = if (replace_last)
                            hp.path.replaceLastStepWithWildcard()
                        else if (is_wildcard)
                            hp.path.pushWildcard()
                        else
                            hp.path.push(elem_idx);
                        try out_ptrs.append(self.arena, .{ .heap = .{ .refs = hp.refs, .path = next_path } });
                    },
                    .slot => |sp| {
                        const next_path = if (replace_last)
                            sp.path.replaceLastStepWithWildcard()
                        else if (is_wildcard)
                            sp.path.pushWildcard()
                        else
                            sp.path.push(elem_idx);
                        const is_container = sp.is_container_field or self.isInsideContainer(sp.alloc_idx, next_path);
                        try out_ptrs.append(self.arena, .{
                            .slot = .{
                                .alloc_idx = sp.alloc_idx,
                                .path = next_path,
                                .is_container_field = is_container,
                                .is_slice_meta = sp.is_slice_meta,
                                .is_slice_len = sp.is_slice_len,
                                .container_field_idx = sp.container_field_idx,
                            },
                        });
                    },
                    .global => |gp| {
                        const next_path = if (replace_last)
                            gp.path.replaceLastStepWithWildcard()
                        else if (is_wildcard)
                            gp.path.pushWildcard()
                        else
                            gp.path.push(elem_idx);
                        try out_ptrs.append(self.arena, .{ .global = .{ .nav = gp.nav, .path = next_path } });
                    },
                    .arg => try out_ptrs.append(self.arena, .arg),
                }
            }
        } else if (base.is_heap_ptr and base.res.len > 0) {
            const next_path = if (is_wildcard or replace_last) (FieldPath{}).pushWildcard() else (FieldPath{}).push(elem_idx);
            try out_ptrs.append(self.arena, .{ .heap = .{ .refs = base.res, .path = next_path } });
        } else if (self.getGlobalNav(base_ref)) |gnav| {
            const next_path = if (is_wildcard or replace_last) (FieldPath{}).pushWildcard() else (FieldPath{}).push(elem_idx);
            try out_ptrs.append(self.arena, .{ .global = .{ .nav = gnav, .path = next_path } });
        }
        if (out_ptrs.items.len > 0) {
            const v = try self.getOrCreateInstVal(inst);
            v.ptrs = out_ptrs.items;
            if (base.is_heap_ptr) {
                v.is_heap_ptr = true;
                v.res = base.res;
            }
        }
    }

    fn deriveStructFieldPtr(
        self: *Checker,
        inst: Air.Inst.Index,
        base_ref: Air.Inst.Ref,
        field_idx: u32,
    ) Allocator.Error!void {
        const base = self.getInstVal(base_ref);
        var out_ptrs: std.ArrayList(PtrOrigin) = .empty;
        if (base.ptrs.len > 0) {
            for (base.ptrs) |po| {
                switch (po) {
                    .heap => |hp| {
                        try out_ptrs.append(self.arena, .{ .heap = .{ .refs = hp.refs, .path = hp.path.push(field_idx) } });
                    },
                    .slot => |sp| {
                        const at_container = sp.is_container_field or
                            (sp.alloc_idx < self.allocs.items.len and self.allocs.items[sp.alloc_idx].container_kind != null) or
                            self.findEmbeddedContainer(sp.alloc_idx, sp.path) != null;
                        const next_path = if (at_container) sp.path else sp.path.push(field_idx);
                        const is_container = at_container or self.isInsideContainer(sp.alloc_idx, next_path);
                        const cf_idx: ?u32 = if (at_container) (sp.container_field_idx orelse field_idx) else null;
                        try out_ptrs.append(self.arena, .{
                            .slot = .{
                                .alloc_idx = sp.alloc_idx,
                                .path = next_path,
                                .is_container_field = is_container,
                                .is_slice_meta = sp.is_slice_meta,
                                .is_slice_len = sp.is_slice_len,
                                .container_field_idx = cf_idx,
                            },
                        });
                    },
                    .global => |gp| {
                        try out_ptrs.append(self.arena, .{ .global = .{ .nav = gp.nav, .path = gp.path.push(field_idx) } });
                    },
                    .arg => try out_ptrs.append(self.arena, .arg),
                }
            }
        } else if (base.is_heap_ptr and base.res.len > 0) {
            try out_ptrs.append(self.arena, .{ .heap = .{ .refs = base.res, .path = (FieldPath{}).push(field_idx) } });
        } else if (self.getGlobalNav(base_ref)) |gnav| {
            try out_ptrs.append(self.arena, .{ .global = .{ .nav = gnav, .path = (FieldPath{}).push(field_idx) } });
        }
        if (out_ptrs.items.len > 0) {
            const v = try self.getOrCreateInstVal(inst);
            v.ptrs = out_ptrs.items;
            if (base.is_heap_ptr) {
                v.is_heap_ptr = true;
                v.res = base.res;
            }
        }
    }

    fn bindAggregateIntoPath(
        self: *Checker,
        state: *AnalysisState,
        bindings_ptr: *[]const SlotBinding,
        ptr_bindings_ptr: *[]const SlotPtrBinding,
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
        if (depth >= 16) return;
        const ip = &self.zcu.intern_pool;

        const rhs_val = self.getInstVal(rhs);
        if (aidx_opt) |aidx| {
            if (rhs_val.is_arena_alloc == true) {
                try self.markSlotArenaBinding(state, aidx, path, rhs_val.arena_res);
            } else if (isMemAllocatorType(self.air.typeOf(rhs, ip), self.zcu)) {
                try self.clearSlotArenaBinding(state, aidx, path);
            }
        }

        if (rhs_val.agg_elems.len > 0) {
            const elems = rhs_val.agg_elems;
            if (clear_first) {
                var all_refs: std.ArrayList(ResRef) = .empty;
                for (rhs_val.res) |rr| {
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
                try self.setPtrBindingsAtPath(ptr_bindings_ptr, path, &.{}, true);
            }
            for (elems, 0..) |el, fi| {
                try self.bindAggregateIntoPath(
                    state,
                    bindings_ptr,
                    ptr_bindings_ptr,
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
        if (rhs_val.loaded_bindings.len > 0 or rhs_val.loaded_ptr_bindings.len > 0 or rhs_val.loaded_arena_bindings.len > 0) {
            const lbs = rhs_val.loaded_bindings;
            if (clear_first) {
                var all_refs: std.ArrayList(ResRef) = .empty;
                for (lbs) |lb| try all_refs.append(self.arena, lb.toResRef(null, null, false, false, 0));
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
                try self.setPtrBindingsAtPath(ptr_bindings_ptr, path, &.{}, true);
            }
            for (lbs) |lb| {
                const target_path = path.appendPath(lb.path);
                const single = [1]ResRef{lb.toResRef(null, null, false, false, 0)};
                try self.setBindingsAtPath(state, bindings_ptr, from_slot, var_name, false, target_path, &single, false, false);
            }
            for (rhs_val.loaded_ptr_bindings) |lpb| {
                const target_path = path.appendPath(lpb.path);
                try self.setPtrBindingsAtPath(ptr_bindings_ptr, target_path, lpb.ptrs, false);
            }
            if (aidx_opt) |aidx| {
                for (rhs_val.loaded_arena_bindings) |lab| {
                    try self.markSlotArenaBinding(state, aidx, path.appendPath(lab.path), lab.arena_res);
                }
            }
            return;
        }

        // Propagate pointer origins stored at this path.
        var store_ptrs: std.ArrayList(PtrOrigin) = .empty;
        for (rhs_val.ptrs) |rp| {
            if (rp == .slot or rp == .arg or rp == .global or (rp == .heap and rp.heap.path.len > 0)) {
                try store_ptrs.append(self.arena, rp);
            }
        }
        if (store_ptrs.items.len == 0) {
            if (self.getGlobalNav(rhs)) |gnav| {
                try store_ptrs.append(self.arena, .{ .global = .{ .nav = gnav, .path = .{} } });
            }
        }
        try self.setPtrBindingsAtPath(ptr_bindings_ptr, path, store_ptrs.items, clear_first);

        const rhs_refs = rhs_val.res;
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
                        if (report_errors and self.shouldTrackRes(cid) and (cur_entry.state.alive or cur_entry.pending) and !cur_entry.state.freed) {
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

    fn markSlotArenaBinding(self: *Checker, state: *AnalysisState, aidx: u32, path: FieldPath, arena_res: ?ResId) Allocator.Error!void {
        if (aidx >= state.slot_arena_bindings.len) return;
        var list: std.ArrayList(SlotArenaBinding) = .empty;
        for (state.slot_arena_bindings[aidx]) |existing| {
            if (!existing.path.eql(path)) try list.append(self.arena, existing);
        }
        try list.append(self.arena, .{ .path = path, .arena_res = arena_res });
        state.slot_arena_bindings[aidx] = list.items;
    }

    fn clearSlotArenaBinding(self: *Checker, state: *AnalysisState, aidx: u32, path: FieldPath) Allocator.Error!void {
        if (aidx >= state.slot_arena_bindings.len) return;
        const old = state.slot_arena_bindings[aidx];
        if (old.len == 0) return;
        var list: std.ArrayList(SlotArenaBinding) = .empty;
        for (old) |existing| {
            if (!path.overlap(existing.path)) try list.append(self.arena, existing);
        }
        state.slot_arena_bindings[aidx] = list.items;
    }

    fn findSlotArenaBinding(state: *const AnalysisState, aidx: u32, path: FieldPath) ?SlotArenaBinding {
        if (aidx >= state.slot_arena_bindings.len) return null;
        for (state.slot_arena_bindings[aidx]) |existing| {
            if (existing.path.eql(path)) return existing;
        }
        return null;
    }

    fn checkSliceOrContainerMetaMutation(
        self: *const Checker,
        state: *const AnalysisState,
        sp: @FieldType(PtrOrigin, "slot"),
        report_errors: bool,
    ) Zcu.SemaError!void {
        if (!report_errors or !self.cur_is_zest) return;
        if (sp.alloc_idx >= state.slots.len) return;
        if (sp.is_slice_meta and !sp.is_container_field) {
            for (state.slots[sp.alloc_idx]) |sb| {
                if (sb.is_borrowed_view) continue;
                if (!sb.path.overlap(sp.path)) continue;
                if (self.resources.items[sb.res_id].kind != .heap_alloc) continue;
                const entry = effectiveState(state, .{ .res_id = sb.res_id, .from_slot = sp.alloc_idx });
                if ((entry.state.alive or entry.pending) and !entry.state.freed) {
                    const note: ?Note = if (entry.alloc_loc) |al| .{
                        .src_loc = ZestCommon.resolveLoc(self.zcu, al),
                        .msg = "allocation created here",
                    } else null;
                    return ZestCommon.reportError(
                        self.zcu,
                        self.anal_unit,
                        ZestCommon.resolveLoc(self.zcu, self.diagLoc()),
                        note,
                        "zest.own.leak: mutating slice metadata on owned allocation risks leaking memory",
                        .{},
                    );
                }
            }
        }
        if (sp.is_container_field and !(sp.is_slice_len and sp.container_field_idx == 0)) {
            const ckind = if (sp.path.len == 0)
                self.allocs.items[sp.alloc_idx].container_kind
            else if (self.findAnyEmbeddedContainerAt(sp.alloc_idx, sp.path)) |ec|
                ec.kind
            else
                null;
            if (ckind) |rk| {
                if (rk == .array_list or rk == .multi_array_list or rk == .hash_map) {
                    return ZestCommon.reportError(
                        self.zcu,
                        self.anal_unit,
                        ZestCommon.resolveLoc(self.zcu, self.diagLoc()),
                        null,
                        "zest.own.leak: directly mutating container allocation metadata is forbidden",
                        .{},
                    );
                }
            }
        }
    }

    fn handleStore(
        self: *Checker,
        state: *AnalysisState,
        store_inst: Air.Inst.Index,
        lhs: Air.Inst.Ref,
        rhs: Air.Inst.Ref,
        report_errors: bool,
    ) Zcu.SemaError!void {
        const dst_ptrs = self.getInstPtrs(lhs);
        if (dst_ptrs.len == 0) {
            if (self.getGlobalNav(lhs)) |gnav| {
                try self.storeToGlobal(state, gnav, .{}, rhs, report_errors);
            }
            return;
        }

        const single_dst = dst_ptrs.len == 1;
        for (dst_ptrs) |dst| {
            switch (dst) {
                .heap => |hp| {
                    try self.checkPtrAccess(state, lhs, report_errors);
                    try self.checkRefUse(state, rhs, report_errors);
                    const allow_leak = single_dst and !hp.path.hasWildcard();
                    const clear_first = single_dst and !hp.path.hasWildcard();
                    for (hp.refs) |hrr| {
                        if (hrr.res_id < state.heap_fields.len) {
                            try self.bindAggregateIntoPath(
                                state,
                                &state.heap_fields[hrr.res_id],
                                &state.heap_ptrs[hrr.res_id],
                                null,
                                self.resources.items[hrr.res_id].var_name,
                                allow_leak,
                                null,
                                hp.path,
                                rhs,
                                clear_first,
                                0,
                                report_errors,
                            );
                        }
                    }
                },
                .global => |gp| {
                    try self.storeToGlobal(state, gp.nav, gp.path, rhs, report_errors);
                },
                .arg => {
                    try self.checkRefUse(state, rhs, report_errors);
                    for (self.getInstRes(rhs)) |rr| {
                        if (!rr.is_borrowed_view and !rr.is_conditional) {
                            try self.checkHeapFieldsNotFreed(state, rr.res_id, report_errors, 0);
                            try self.markResourceTransferredToArg(state, rr.res_id);
                        }
                    }
                },
                .slot => |sp| {
                    if (sp.is_container_field or sp.is_slice_meta) {
                        try self.checkPtrAccess(state, lhs, report_errors);
                        try self.checkSliceOrContainerMetaMutation(state, sp, report_errors);
                        continue;
                    }
                    const aidx = sp.alloc_idx;
                    if (aidx >= self.allocs.items.len) continue;
                    const meta = self.allocs.items[aidx];
                    const allow_leak = single_dst and !meta.is_ret_ptr and !sp.path.hasWildcard();
                    const clear_first = single_dst and !sp.path.hasWildcard();
                    _ = store_inst;
                    try self.bindAggregateIntoPath(
                        state,
                        &state.slots[aidx],
                        &state.slot_ptrs[aidx],
                        aidx,
                        meta.var_name,
                        allow_leak,
                        aidx,
                        sp.path,
                        rhs,
                        clear_first,
                        0,
                        report_errors,
                    );
                },
            }
        }
    }

    fn storeToGlobal(
        self: *Checker,
        state: *AnalysisState,
        gnav: InternPool.Nav.Index,
        path: FieldPath,
        rhs: Air.Inst.Ref,
        report_errors: bool,
    ) Zcu.SemaError!void {
        try self.checkRefUse(state, rhs, report_errors);
        const rhs_refs = self.getInstRes(rhs);
        if (self.global_indices.get(gnav)) |gidx| {
            if (report_errors and self.cur_is_zest and !path.hasWildcard()) {
                for (state.global_bindings[gidx]) |sb| {
                    if (sb.is_borrowed_view) continue;
                    if (!path.overlap(sb.path)) continue;
                    var same_res = false;
                    for (rhs_refs) |rr| {
                        if (rr.res_id == sb.res_id) {
                            same_res = true;
                            break;
                        }
                    }
                    if (same_res) continue;
                    const cur_entry = effectiveState(state, .{ .res_id = sb.res_id, .from_global = true });
                    if ((cur_entry.state.transferred or cur_entry.state.alive or cur_entry.pending) and !cur_entry.state.freed) {
                        const note: ?Note = if (cur_entry.alloc_loc) |al| .{
                            .src_loc = ZestCommon.resolveLoc(self.zcu, al),
                            .msg = "previous allocation created here",
                        } else null;
                        return ZestCommon.reportError(
                            self.zcu,
                            self.anal_unit,
                            ZestCommon.resolveLoc(self.zcu, self.diagLoc()),
                            note,
                            "zest.own.leak: overwriting global pointer leaks previously allocated memory",
                            .{},
                        );
                    }
                }
            }
        }
        for (rhs_refs) |rr| {
            if (!rr.is_borrowed_view and !rr.is_conditional) {
                try self.checkHeapFieldsNotFreed(state, rr.res_id, report_errors, 0);
                try self.markResourceTransferred(state, rr.res_id);
            }
        }
        if (self.global_indices.get(gnav)) |gidx| {
            try self.bindAggregateIntoPath(
                state,
                &state.global_bindings[gidx],
                &state.global_ptrs[gidx],
                null,
                null,
                false,
                null,
                path,
                rhs,
                !path.hasWildcard(),
                0,
                false,
            );
        }
    }

    fn replaceFirstStepWithWildcard(path: FieldPath) FieldPath {
        var out = path;
        if (out.len == 0) return out.pushWildcard();
        out.wildcard_mask |= @as(u8, 1) << 0;
        out.indices[0] = 0;
        return out;
    }

    fn handleMemset(
        self: *Checker,
        state: *AnalysisState,
        lhs: Air.Inst.Ref,
        rhs: Air.Inst.Ref,
        report_errors: bool,
    ) Zcu.SemaError!void {
        const rhs_val = self.getInstVal(rhs);
        const has_rhs_meta = !(rhs_val.res.len == 0 and rhs_val.ptrs.len == 0 and rhs_val.agg_elems.len == 0 and rhs_val.loaded_bindings.len == 0);
        for (self.getInstPtrs(lhs)) |dst| {
            switch (dst) {
                .heap => |hp| {
                    if (!has_rhs_meta) continue;
                    const elem_path = if (hp.path.hasWildcard()) hp.path else hp.path.pushWildcard();
                    for (hp.refs) |hrr| {
                        if (hrr.res_id < state.heap_fields.len) {
                            try self.bindAggregateIntoPath(state, &state.heap_fields[hrr.res_id], &state.heap_ptrs[hrr.res_id], null, self.resources.items[hrr.res_id].var_name, false, null, elem_path, rhs, false, 0, report_errors);
                        }
                    }
                },
                .slot => |sp| {
                    if (sp.alloc_idx < state.slots.len and !sp.is_container_field and !sp.is_slice_meta) {
                        if (!has_rhs_meta) {
                            if (!sp.path.hasWildcard()) {
                                try self.setBindingsAtPath(state, &state.slots[sp.alloc_idx], sp.alloc_idx, self.allocs.items[sp.alloc_idx].var_name, true, sp.path, &.{}, true, report_errors);
                                try self.setPtrBindingsAtPath(&state.slot_ptrs[sp.alloc_idx], sp.path, &.{}, true);
                            }
                            continue;
                        }
                        const elem_path = if (sp.path.hasWildcard()) sp.path else sp.path.pushWildcard();
                        try self.bindAggregateIntoPath(state, &state.slots[sp.alloc_idx], &state.slot_ptrs[sp.alloc_idx], sp.alloc_idx, self.allocs.items[sp.alloc_idx].var_name, false, sp.alloc_idx, elem_path, rhs, false, 0, report_errors);
                    }
                },
                else => {},
            }
        }
    }

    fn handleMemcpy(
        self: *Checker,
        state: *AnalysisState,
        lhs: Air.Inst.Ref,
        rhs: Air.Inst.Ref,
        report_errors: bool,
    ) Zcu.SemaError!void {
        const ip = &self.zcu.intern_pool;
        const lhs_ty = self.air.typeOf(lhs, ip);
        if (!ZestCommon.isPoisonOrNone(lhs_ty) and lhs_ty.zigTypeTag(self.zcu) == .pointer) {
            const child = lhs_ty.childType(self.zcu);
            if (!ZestCommon.typeCanContainPtrOrSlice(child, self.zcu, 0, .{ .allow_opaque = true, .max_depth = 32 })) {
                return;
            }
        }

        const rhs_val = try self.effectiveVal(rhs);
        const lhs_val = try self.effectiveVal(lhs);
        const need_rhs_wild = (rhs_val.is_sliced_view or lhs_val.is_sliced_view) and !rhs_val.is_sliced_view;

        var copied_bindings: std.ArrayList(SlotBinding) = .empty;
        var copied_ptrs: std.ArrayList(SlotPtrBinding) = .empty;
        for (rhs_val.ptrs) |src| {
            switch (src) {
                .slot => |sp| {
                    if (sp.alloc_idx >= state.slots.len) continue;
                    for (state.slots[sp.alloc_idx]) |sb| {
                        if (!sp.path.overlap(sb.path)) continue;
                        var rel = sb.path.stripPrefix(sp.path.len);
                        if (need_rhs_wild and !sp.path.endsWithWildcard()) rel = replaceFirstStepWithWildcard(rel);
                        var item = sb;
                        item.path = rel;
                        try copied_bindings.append(self.arena, item);
                    }
                    for (state.slot_ptrs[sp.alloc_idx]) |spb| {
                        if (!sp.path.overlap(spb.path)) continue;
                        var rel = spb.path.stripPrefix(sp.path.len);
                        if (need_rhs_wild and !sp.path.endsWithWildcard()) rel = replaceFirstStepWithWildcard(rel);
                        try copied_ptrs.append(self.arena, .{ .path = rel, .ptrs = spb.ptrs });
                    }
                },
                .heap => |hp| {
                    for (hp.refs) |hrr| {
                        if (hrr.res_id >= state.heap_fields.len) continue;
                        for (state.heap_fields[hrr.res_id]) |sb| {
                            if (!hp.path.overlap(sb.path)) continue;
                            var rel = sb.path.stripPrefix(hp.path.len);
                            if (need_rhs_wild and !hp.path.endsWithWildcard()) rel = replaceFirstStepWithWildcard(rel);
                            var item = sb;
                            item.path = rel;
                            try copied_bindings.append(self.arena, item);
                        }
                        for (state.heap_ptrs[hrr.res_id]) |hpb| {
                            if (!hp.path.overlap(hpb.path)) continue;
                            var rel = hpb.path.stripPrefix(hp.path.len);
                            if (need_rhs_wild and !hp.path.endsWithWildcard()) rel = replaceFirstStepWithWildcard(rel);
                            try copied_ptrs.append(self.arena, .{ .path = rel, .ptrs = hpb.ptrs });
                        }
                    }
                },
                .global => |gp| {
                    if (self.global_indices.get(gp.nav)) |gidx| {
                        for (state.global_bindings[gidx]) |sb| {
                            if (!gp.path.overlap(sb.path)) continue;
                            var rel = sb.path.stripPrefix(gp.path.len);
                            if (need_rhs_wild and !gp.path.endsWithWildcard()) rel = replaceFirstStepWithWildcard(rel);
                            var item = sb;
                            item.path = rel;
                            try copied_bindings.append(self.arena, item);
                        }
                        for (state.global_ptrs[gidx]) |gpb| {
                            if (!gp.path.overlap(gpb.path)) continue;
                            var rel = gpb.path.stripPrefix(gp.path.len);
                            if (need_rhs_wild and !gp.path.endsWithWildcard()) rel = replaceFirstStepWithWildcard(rel);
                            try copied_ptrs.append(self.arena, .{ .path = rel, .ptrs = gpb.ptrs });
                        }
                    }
                },
                .arg => {},
            }
        }
        if (copied_bindings.items.len == 0 and copied_ptrs.items.len == 0) return;

        for (lhs_val.ptrs) |dst| {
            switch (dst) {
                .slot => |sp| {
                    if (sp.alloc_idx >= state.slots.len or sp.is_container_field or sp.is_slice_meta) continue;
                    const dst_ty = self.air.typeOf(lhs, ip);
                    const is_slice_dst = !ZestCommon.isPoisonOrNone(dst_ty) and dst_ty.isSlice(self.zcu);
                    for (copied_bindings.items) |cb| {
                        const tpath = if (is_slice_dst and !sp.path.endsWithWildcard() and cb.path.len == 0) sp.path.pushWildcard() else sp.path.appendPath(cb.path);
                        const single = [1]ResRef{cb.toResRef(null, null, false, false, 0)};
                        try self.setBindingsAtPath(state, &state.slots[sp.alloc_idx], sp.alloc_idx, self.allocs.items[sp.alloc_idx].var_name, false, tpath, &single, false, report_errors);
                    }
                    for (copied_ptrs.items) |cpb| {
                        const tpath = if (is_slice_dst and !sp.path.endsWithWildcard() and cpb.path.len == 0) sp.path.pushWildcard() else sp.path.appendPath(cpb.path);
                        try self.setPtrBindingsAtPath(&state.slot_ptrs[sp.alloc_idx], tpath, cpb.ptrs, false);
                    }
                },
                .heap => |hp| {
                    for (hp.refs) |hrr| {
                        if (hrr.res_id >= state.heap_fields.len) continue;
                        for (copied_bindings.items) |cb| {
                            const tpath = if (hp.path.len == 0 and cb.path.len == 0) (FieldPath{}).pushWildcard() else hp.path.appendPath(cb.path);
                            const single = [1]ResRef{cb.toResRef(null, null, false, false, 0)};
                            try self.setBindingsAtPath(state, &state.heap_fields[hrr.res_id], null, self.resources.items[hrr.res_id].var_name, false, tpath, &single, false, report_errors);
                        }
                        for (copied_ptrs.items) |cpb| {
                            const tpath = if (hp.path.len == 0 and cpb.path.len == 0) (FieldPath{}).pushWildcard() else hp.path.appendPath(cpb.path);
                            try self.setPtrBindingsAtPath(&state.heap_ptrs[hrr.res_id], tpath, cpb.ptrs, false);
                        }
                    }
                },
                .global => |gp| {
                    const gidx = self.global_indices.get(gp.nav) orelse continue;
                    for (copied_bindings.items) |cb| {
                        if (!cb.is_borrowed_view and !cb.is_conditional) {
                            try self.checkHeapFieldsNotFreed(state, cb.res_id, report_errors, 0);
                            try self.markResourceTransferred(state, cb.res_id);
                        }
                        const tpath = if (gp.path.len == 0 and cb.path.len == 0) (FieldPath{}).pushWildcard() else gp.path.appendPath(cb.path);
                        const single = [1]ResRef{cb.toResRef(null, null, false, false, 0)};
                        try self.setBindingsAtPath(state, &state.global_bindings[gidx], null, null, false, tpath, &single, false, report_errors);
                    }
                    for (copied_ptrs.items) |cpb| {
                        const tpath = if (gp.path.len == 0 and cpb.path.len == 0) (FieldPath{}).pushWildcard() else gp.path.appendPath(cpb.path);
                        try self.setPtrBindingsAtPath(&state.global_ptrs[gidx], tpath, cpb.ptrs, false);
                    }
                },
                .arg => {
                    for (copied_bindings.items) |cb| {
                        if (!cb.is_borrowed_view and !cb.is_conditional) {
                            try self.checkHeapFieldsNotFreed(state, cb.res_id, report_errors, 0);
                            try self.markResourceTransferredToArg(state, cb.res_id);
                        }
                    }
                },
            }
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

        const ptr_val = try self.effectiveVal(ptr);
        const src_ptrs = ptr_val.ptrs;
        if (src_ptrs.len == 0) {
            if (ptr_val.is_heap_ptr) {
                try self.checkPtrAccess(state, ptr, report_errors);
            }
            return;
        }

        const loaded_ty = self.air.typeOfIndex(inst, ip);
        const can_be_ptr = isTypedPtrOrSlice(loaded_ty, self.zcu);
        const unwrapped_loaded = unwrapOptAndErr(loaded_ty, self.zcu);
        const is_ptr_tag = !ZestCommon.isPoisonOrNone(unwrapped_loaded) and unwrapped_loaded.zigTypeTag(self.zcu) == .pointer;

        var loaded_refs: std.ArrayList(ResRef) = .empty;
        var loaded_bindings: std.ArrayList(SlotBinding) = .empty;
        var loaded_ptrs: []const PtrOrigin = &.{};
        var loaded_ptr_bindings: std.ArrayList(SlotPtrBinding) = .empty;
        var loaded_arena_bindings: std.ArrayList(SlotArenaBinding) = .empty;
        var has_heap_alloc = false;
        var all_arena = true;
        var any_arena = false;
        var common_arena_res: ?ResId = null;
        var first_arena = true;
        var loaded_sliced_view = false;

        try self.checkPtrAccess(state, ptr, report_errors);

        for (src_ptrs) |src_ptr| {
            switch (src_ptr) {
                .heap => |hp| {
                    for (hp.refs) |hrr| {
                        if (hrr.res_id < state.heap_fields.len) {
                            for (state.heap_fields[hrr.res_id]) |sb| {
                                if (hp.path.overlap(sb.path)) {
                                    var rr = sb.toResRef(null, null, false, false, 0);
                                    rr.from_wildcard_elem = hp.path.hasWildcard() or sb.path.hasWildcard();
                                    try self.appendUniqueResRef(&loaded_refs, rr);
                                    if (sb.path.len > hp.path.len) {
                                        var sub = sb;
                                        sub.path = sb.path.stripPrefix(hp.path.len);
                                        try loaded_bindings.append(self.arena, sub);
                                    }
                                    if (self.resources.items[sb.res_id].kind == .heap_alloc) {
                                        has_heap_alloc = true;
                                    }
                                }
                            }
                            for (state.heap_ptrs[hrr.res_id]) |hpb| {
                                if (hp.path.overlap(hpb.path)) {
                                    if (hpb.path.len <= hp.path.len) {
                                        if (is_ptr_tag) loaded_ptrs = try self.mergePtrOriginSlices(loaded_ptrs, hpb.ptrs);
                                    } else {
                                        try loaded_ptr_bindings.append(self.arena, .{
                                            .path = hpb.path.stripPrefix(hp.path.len),
                                            .ptrs = hpb.ptrs,
                                        });
                                    }
                                }
                            }
                        }
                    }
                    all_arena = false;
                },
                .arg => {
                    all_arena = false;
                },
                .global => |gp| {
                    all_arena = false;
                    if (self.global_indices.get(gp.nav)) |gidx| {
                        for (state.global_bindings[gidx]) |sb| {
                            if (gp.path.overlap(sb.path)) {
                                var rr = sb.toResRef(null, null, true, false, 0);
                                rr.from_wildcard_elem = gp.path.hasWildcard() or sb.path.hasWildcard();
                                try self.appendUniqueResRef(&loaded_refs, rr);
                                if (sb.path.len > gp.path.len) {
                                    var sub = sb;
                                    sub.path = sb.path.stripPrefix(gp.path.len);
                                    try loaded_bindings.append(self.arena, sub);
                                }
                                if (self.resources.items[sb.res_id].kind == .heap_alloc) {
                                    has_heap_alloc = true;
                                }
                            }
                        }
                        for (state.global_ptrs[gidx]) |gpb| {
                            if (gp.path.overlap(gpb.path)) {
                                if (gpb.path.len <= gp.path.len) {
                                    if (is_ptr_tag) loaded_ptrs = try self.mergePtrOriginSlices(loaded_ptrs, gpb.ptrs);
                                } else {
                                    try loaded_ptr_bindings.append(self.arena, .{
                                        .path = gpb.path.stripPrefix(gp.path.len),
                                        .ptrs = gpb.ptrs,
                                    });
                                }
                            }
                        }
                    }
                },
                .slot => |sp| {
                    const aidx = sp.alloc_idx;
                    if (aidx >= state.slots.len) {
                        all_arena = false;
                        continue;
                    }
                    if (sp.is_container_field or sp.is_slice_meta) {
                        all_arena = false;
                        const is_slice_or_many = loaded_ty.isSlice(self.zcu) or
                            (is_ptr_tag and (unwrapped_loaded.ptrSize(self.zcu) == .many or unwrapped_loaded.ptrSize(self.zcu) == .c));
                        if (!sp.is_slice_len and is_slice_or_many) {
                            for (state.slots[aidx]) |sb| {
                                if (!sb.path.overlap(sp.path)) continue;
                                const rk = self.resources.items[sb.res_id].kind;
                                if (!rk.isContainer() and rk != .heap_alloc) continue;
                                var rr = sb.toResRef(aidx, null, false, !sb.state.freed, state.res[sb.res_id].free_epoch);
                                rr.is_borrowed_view = true;
                                try self.appendUniqueResRef(&loaded_refs, rr);
                                has_heap_alloc = true;
                            }
                            if (is_ptr_tag) {
                                for (state.slot_ptrs[aidx]) |spb| {
                                    if (sp.path.overlap(spb.path) and spb.path.len <= sp.path.len) {
                                        loaded_ptrs = try self.mergePtrOriginSlices(loaded_ptrs, spb.ptrs);
                                    }
                                }
                                for (loaded_ptrs) |po| {
                                    const p_wild = switch (po) {
                                        .slot => |s| s.path.endsWithWildcard(),
                                        .heap => |h| h.path.endsWithWildcard(),
                                        .global => |g| g.path.endsWithWildcard(),
                                        .arg => false,
                                    };
                                    if (p_wild) loaded_sliced_view = true;
                                }
                            }
                        }
                        continue;
                    }

                    if (findSlotArenaBinding(state, aidx, sp.path)) |ab| {
                        if (isMemAllocatorType(loaded_ty, self.zcu)) {
                            any_arena = true;
                            if (first_arena) {
                                common_arena_res = ab.arena_res;
                                first_arena = false;
                            } else if (common_arena_res != ab.arena_res) {
                                common_arena_res = null;
                            }
                        } else {
                            all_arena = false;
                        }
                    } else {
                        all_arena = false;
                    }
                    for (state.slot_arena_bindings[aidx]) |ab| {
                        if (sp.path.overlap(ab.path) and ab.path.len > sp.path.len) {
                            try loaded_arena_bindings.append(self.arena, .{
                                .path = ab.path.stripPrefix(sp.path.len),
                                .arena_res = ab.arena_res,
                            });
                        }
                    }

                    for (state.slots[aidx]) |sb| {
                        if (sp.path.overlap(sb.path)) {
                            var rr = sb.toResRef(
                                aidx,
                                sb.path,
                                false,
                                !sb.state.freed,
                                state.res[sb.res_id].free_epoch,
                            );
                            rr.from_wildcard_elem = sp.path.hasWildcard() or sb.path.hasWildcard();
                            try self.appendUniqueResRef(&loaded_refs, rr);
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
                    for (state.slot_ptrs[aidx]) |spb| {
                        if (sp.path.overlap(spb.path)) {
                            if (spb.path.len <= sp.path.len) {
                                if (is_ptr_tag) loaded_ptrs = try self.mergePtrOriginSlices(loaded_ptrs, spb.ptrs);
                            } else {
                                try loaded_ptr_bindings.append(self.arena, .{
                                    .path = spb.path.stripPrefix(sp.path.len),
                                    .ptrs = spb.ptrs,
                                });
                            }
                        }
                    }
                },
            }
        }

        var next: InstVal = .{};
        if (any_arena and all_arena) {
            next.is_arena_alloc = true;
            next.arena_res = common_arena_res;
        }
        next.is_sliced_view = loaded_sliced_view;
        next.loaded_bindings = loaded_bindings.items;
        next.loaded_ptr_bindings = loaded_ptr_bindings.items;
        next.loaded_arena_bindings = loaded_arena_bindings.items;
        if (loaded_refs.items.len > 0) {
            next.res = loaded_refs.items;
            if (has_heap_alloc and can_be_ptr) {
                const single = try self.arena.alloc(PtrOrigin, 1);
                single[0] = .{ .heap = .{ .refs = loaded_refs.items, .path = .{} } };
                loaded_ptrs = try self.mergePtrOriginSlices(loaded_ptrs, single);
                next.is_heap_ptr = true;
            }
        }
        next.ptrs = loaded_ptrs;
        try self.setInstVal(inst, next);
    }

    const SlotResLookup = struct {
        res_id: ResId,
        from_slot: ?u32 = null,
        slot_path: ?FieldPath = null,
        is_borrowed_view: bool = false,
        is_conditional: bool = false,
        has_epoch: bool = false,
        epoch_at_load: u32 = 0,
        from_global: bool = false,
        from_partial_select: bool = false,

        fn toRef(self: SlotResLookup) ResRef {
            return .{
                .res_id = self.res_id,
                .from_slot = self.from_slot,
                .slot_path = self.slot_path,
                .is_borrowed_view = self.is_borrowed_view,
                .is_conditional = self.is_conditional,
                .has_epoch = self.has_epoch,
                .epoch_at_load = self.epoch_at_load,
                .from_global = self.from_global,
                .from_partial_select = self.from_partial_select,
            };
        }
    };

    fn ensureSlotContainerRes(self: *Checker, state: *AnalysisState, ref: Air.Inst.Ref) Allocator.Error!?SlotResLookup {
        for (try self.effectivePtrs(ref)) |po| {
            switch (po) {
                .slot => |sp| {
                    const aidx = sp.alloc_idx;
                    const path = sp.path;
                    if (aidx < state.slots.len) {
                        const is_concrete = !path.hasWildcard();
                        for (state.slots[aidx]) |sb| {
                            if (!self.resources.items[sb.res_id].kind.isContainer()) continue;
                            const match = if (is_concrete)
                                (sb.path.eql(path) or (sb.path.hasWildcard() and sb.path.overlap(path) and self.findEmbeddedContainer(aidx, path) == null))
                            else
                                sb.path.overlap(path);
                            if (match) {
                                return .{
                                    .res_id = sb.res_id,
                                    .from_slot = aidx,
                                    .slot_path = sb.path,
                                    .is_borrowed_view = sb.is_borrowed_view,
                                    .is_conditional = sb.is_conditional,
                                    .has_epoch = !sb.state.freed,
                                    .epoch_at_load = state.res[sb.res_id].free_epoch,
                                    .from_partial_select = sb.from_partial_select,
                                };
                            }
                        }
                        var first_res: ?SlotResLookup = null;
                        if (path.len == 0 and self.allocs.items[aidx].container_res != null) {
                            const cid = self.allocs.items[aidx].container_res.?;
                            var list: std.ArrayList(SlotBinding) = .empty;
                            try list.appendSlice(self.arena, state.slots[aidx]);
                            try list.append(self.arena, .{
                                .path = path,
                                .res_id = cid,
                                .state = state.res[cid].state,
                                .free_loc = state.res[cid].free_loc,
                            });
                            state.slots[aidx] = list.items;
                            first_res = .{
                                .res_id = cid,
                                .from_slot = aidx,
                                .slot_path = path,
                                .has_epoch = !state.res[cid].state.freed,
                                .epoch_at_load = state.res[cid].free_epoch,
                            };
                        } else {
                            var list: std.ArrayList(SlotBinding) = .empty;
                            try list.appendSlice(self.arena, state.slots[aidx]);
                            var bound_any = false;
                            for (self.allocs.items[aidx].embedded_containers) |ec| {
                                if (ec.path.overlap(path) and ec.path.len == path.len) {
                                    var already = false;
                                    for (list.items) |sb| {
                                        if (sb.path.eql(ec.path) and sb.res_id == ec.res_id) {
                                            already = true;
                                            break;
                                        }
                                    }
                                    if (!already) {
                                        try list.append(self.arena, .{
                                            .path = ec.path,
                                            .res_id = ec.res_id,
                                            .state = state.res[ec.res_id].state,
                                            .free_loc = state.res[ec.res_id].free_loc,
                                        });
                                        bound_any = true;
                                    }
                                    if (first_res == null) {
                                        first_res = .{
                                            .res_id = ec.res_id,
                                            .from_slot = aidx,
                                            .slot_path = ec.path,
                                            .has_epoch = !state.res[ec.res_id].state.freed,
                                            .epoch_at_load = state.res[ec.res_id].free_epoch,
                                        };
                                    }
                                    if (is_concrete) break;
                                }
                            }
                            if (bound_any) state.slots[aidx] = list.items;
                        }
                        if (first_res) |fr| return fr;
                    }
                },
                .heap => |hp| {
                    for (hp.refs) |hrr| {
                        if (hrr.res_id >= state.heap_fields.len) continue;
                        const is_concrete = !hp.path.hasWildcard();
                        for (state.heap_fields[hrr.res_id]) |sb| {
                            if (!self.resources.items[sb.res_id].kind.isContainer()) continue;
                            const match = if (is_concrete) sb.path.eql(hp.path) else sb.path.overlap(hp.path);
                            if (match) {
                                return .{
                                    .res_id = sb.res_id,
                                    .slot_path = sb.path,
                                    .is_borrowed_view = sb.is_borrowed_view or hrr.is_borrowed_view,
                                    .is_conditional = sb.is_conditional or hrr.is_conditional,
                                    .has_epoch = !sb.state.freed,
                                    .epoch_at_load = state.res[sb.res_id].free_epoch,
                                    .from_partial_select = sb.from_partial_select,
                                };
                            }
                        }
                        if (self.heap_embedded_containers.get(hrr.res_id)) |ecs| {
                            var list: std.ArrayList(SlotBinding) = .empty;
                            try list.appendSlice(self.arena, state.heap_fields[hrr.res_id]);
                            var bound_any = false;
                            var first_res: ?SlotResLookup = null;
                            for (ecs) |ec| {
                                if (ec.path.overlap(hp.path) and ec.path.len == hp.path.len) {
                                    try list.append(self.arena, .{
                                        .path = ec.path,
                                        .res_id = ec.res_id,
                                        .state = state.res[ec.res_id].state,
                                        .free_loc = state.res[ec.res_id].free_loc,
                                    });
                                    bound_any = true;
                                    if (first_res == null) {
                                        first_res = .{
                                            .res_id = ec.res_id,
                                            .slot_path = ec.path,
                                            .is_borrowed_view = hrr.is_borrowed_view,
                                            .is_conditional = hrr.is_conditional,
                                            .has_epoch = !state.res[ec.res_id].state.freed,
                                            .epoch_at_load = state.res[ec.res_id].free_epoch,
                                        };
                                    }
                                    if (is_concrete) break;
                                }
                            }
                            if (bound_any) state.heap_fields[hrr.res_id] = list.items;
                            if (first_res) |fr| return fr;
                        }
                    }
                },
                .global => |gp| {
                    if (self.global_indices.get(gp.nav)) |gidx| {
                        const is_concrete = !gp.path.hasWildcard();
                        for (state.global_bindings[gidx]) |sb| {
                            if (!self.resources.items[sb.res_id].kind.isContainer()) continue;
                            const match = if (is_concrete) sb.path.eql(gp.path) else sb.path.overlap(gp.path);
                            if (match) {
                                return .{
                                    .res_id = sb.res_id,
                                    .slot_path = sb.path,
                                    .is_borrowed_view = sb.is_borrowed_view,
                                    .is_conditional = sb.is_conditional,
                                    .has_epoch = !sb.state.freed,
                                    .epoch_at_load = state.res[sb.res_id].free_epoch,
                                    .from_global = true,
                                    .from_partial_select = sb.from_partial_select,
                                };
                            }
                        }
                        if (self.global_embedded_containers.get(gidx)) |ecs| {
                            var list: std.ArrayList(SlotBinding) = .empty;
                            try list.appendSlice(self.arena, state.global_bindings[gidx]);
                            var bound_any = false;
                            var first_res: ?SlotResLookup = null;
                            for (ecs) |ec| {
                                if (ec.path.overlap(gp.path) and ec.path.len == gp.path.len) {
                                    state.res[ec.res_id].state = .{ .transferred = true };
                                    try list.append(self.arena, .{
                                        .path = ec.path,
                                        .res_id = ec.res_id,
                                        .state = .{ .transferred = true },
                                        .free_loc = state.res[ec.res_id].free_loc,
                                    });
                                    bound_any = true;
                                    if (first_res == null) {
                                        first_res = .{
                                            .res_id = ec.res_id,
                                            .slot_path = ec.path,
                                            .has_epoch = !state.res[ec.res_id].state.freed,
                                            .epoch_at_load = state.res[ec.res_id].free_epoch,
                                            .from_global = true,
                                        };
                                    }
                                    if (is_concrete) break;
                                }
                            }
                            if (bound_any) state.global_bindings[gidx] = list.items;
                            if (first_res) |fr| return fr;
                        }
                    }
                },
                .arg => {},
            }
        }
        const refs = self.getInstRes(ref);
        if (refs.len > 0) {
            const rr = refs[0];
            if (self.resources.items[rr.res_id].kind.isContainer()) {
                return .{
                    .res_id = rr.res_id,
                    .from_slot = rr.from_slot,
                    .slot_path = rr.slot_path,
                    .is_borrowed_view = rr.is_borrowed_view,
                    .is_conditional = rr.is_conditional,
                    .has_epoch = rr.has_epoch,
                    .epoch_at_load = rr.epoch_at_load,
                    .from_global = rr.from_global,
                    .from_partial_select = rr.from_partial_select,
                };
            }
        }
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

    fn argsArenaRes(self: *const Checker, args: []const Air.Inst.Ref) ?ResId {
        const ip = &self.zcu.intern_pool;
        for (args) |arg| {
            if (isMemAllocatorType(unwrapOptAndErr(self.air.typeOf(arg, ip), self.zcu), self.zcu) and
                self.isArenaAllocRef(arg))
            {
                return self.getInstVal(arg).arena_res;
            }
        }
        return null;
    }

    fn argsHaveNonArenaAllocator(self: *const Checker, args: []const Air.Inst.Ref) bool {
        const ip = &self.zcu.intern_pool;
        for (args) |arg| {
            if (isMemAllocatorType(unwrapOptAndErr(self.air.typeOf(arg, ip), self.zcu), self.zcu) and
                !self.isArenaAllocRef(arg))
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
    ) Zcu.SemaError!void {
        state.res[rid].pending = true;
        try self.pending_calls.put(self.arena, inst, pc);
        try self.pending_by_res.put(self.arena, rid, pc);
        if (activate_now) {
            try self.activatePending(state, inst.toRef());
        }
    }

    fn makeBorrowedArenaRef(state: *const AnalysisState, arena_cid: ResId) ResRef {
        return .{
            .res_id = arena_cid,
            .is_borrowed_view = true,
            .is_arena_borrow = true,
            .arena_epoch_at_load = state.res[arena_cid].arena_epoch,
        };
    }

    fn makeBorrowedContainerRef(state: *const AnalysisState, lk: SlotResLookup) ResRef {
        return .{
            .res_id = lk.res_id,
            .from_slot = lk.from_slot,
            .slot_path = lk.slot_path,
            .is_borrowed_view = true,
            .is_conditional = lk.is_conditional,
            .has_epoch = !state.res[lk.res_id].state.freed,
            .epoch_at_load = state.res[lk.res_id].free_epoch,
            .from_global = lk.from_global,
            .from_partial_select = lk.from_partial_select,
        };
    }

    const ArenaSourceInfo = struct {
        is_arena: bool = false,
        arena_res: ?ResId = null,
    };

    fn resolveArenaRefSource(self: *const Checker, state: *const AnalysisState, ref: Air.Inst.Ref) ArenaSourceInfo {
        var cur = ref;
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        var steps: usize = 0;
        while (steps < 16) : (steps += 1) {
            const v = self.getInstVal(cur);
            if (v.is_arena_alloc == true) {
                return .{ .is_arena = true, .arena_res = v.arena_res };
            }
            for (v.ptrs) |po| {
                switch (po) {
                    .slot => |sp| {
                        if (sp.alloc_idx < state.slot_arena_bindings.len) {
                            if (findSlotArenaBinding(state, sp.alloc_idx, sp.path)) |ab| {
                                return .{ .is_arena = true, .arena_res = ab.arena_res };
                            }
                            if (sp.alloc_idx < self.allocs.items.len and self.allocs.items[sp.alloc_idx].container_kind == .arena) {
                                return .{ .is_arena = true, .arena_res = self.allocs.items[sp.alloc_idx].container_res };
                            }
                        }
                    },
                    else => {},
                }
            }
            const cinst = cur.toIndex() orelse break;
            const cidx = @backingInt(cinst);
            switch (tags[cidx]) {
                .agg_field_val => {
                    const sf = self.air.extraData(Air.StructField, datas[cidx].ty_pl.payload).data;
                    cur = sf.struct_operand;
                },
                .load => cur = datas[cidx].ty_op.operand,
                .atomic_load => cur = datas[cidx].atomic_load.ptr,
                .struct_field_ptr_index_0,
                .struct_field_ptr_index_1,
                .struct_field_ptr_index_2,
                .struct_field_ptr_index_3,
                .bit_cast,
                .ptr_cast,
                .addrspace_cast,
                => cur = datas[cidx].ty_op.operand,
                .struct_field_ptr => {
                    const sf = self.air.extraData(Air.StructField, datas[cidx].ty_pl.payload).data;
                    cur = sf.struct_operand;
                },
                else => break,
            }
        }
        return .{};
    }

    fn detectArenaSource(
        self: *const Checker,
        state: *const AnalysisState,
        callee: Air.Inst.Ref,
        args: []const Air.Inst.Ref,
    ) ArenaSourceInfo {
        const ip = &self.zcu.intern_pool;
        for (args) |arg| {
            if (isMemAllocatorType(unwrapOptAndErr(self.air.typeOf(arg, ip), self.zcu), self.zcu) and
                self.isArenaAllocRef(arg))
            {
                return .{ .is_arena = true, .arena_res = self.getInstVal(arg).arena_res };
            }
        }
        if (args.len >= 1) {
            const from_arg0 = self.resolveArenaRefSource(state, args[0]);
            if (from_arg0.is_arena) return from_arg0;
        }
        if (self.cur_inline_alloc_kind != null) {
            if (resolveCalleeNav(self.zcu, callee)) |cnav| {
                const cfqn = ip.getNav(cnav).fqn.toSlice(ip);
                if (std.mem.indexOf(u8, cfqn, "ArenaAllocator.") != null) {
                    return .{ .is_arena = true, .arena_res = null };
                }
            }
        }
        return .{};
    }

    fn rebindSlotContainer(
        self: *Checker,
        state: *AnalysisState,
        ptrs: []const PtrOrigin,
        old_cid: ResId,
        fresh_pair: ?CallResPair,
        mark_transferred: bool,
        dst_rid: ?ResId,
        loc: DbgLoc,
    ) Zcu.SemaError!void {
        var actual_old = old_cid;
        if (fresh_pair) |fp| {
            if (old_cid == fp.cur) {
                state.res[fp.prev] = state.res[fp.cur];
                state.res[fp.cur] = .{
                    .state = .{ .unalloc = true },
                    .alloc_loc = loc,
                    .free_loc = null,
                    .free_epoch = state.res[fp.cur].free_epoch,
                    .arena_epoch = state.res[fp.cur].arena_epoch,
                    .pending = false,
                };
                if (fp.cur < state.heap_fields.len and fp.prev < state.heap_fields.len) {
                    state.heap_fields[fp.prev] = state.heap_fields[fp.cur];
                    state.heap_fields[fp.cur] = &.{};
                    state.heap_ptrs[fp.prev] = state.heap_ptrs[fp.cur];
                    state.heap_ptrs[fp.cur] = &.{};
                }
                try self.replaceResInBindings(state.slots, fp.cur, fp.prev);
                try self.replaceResInBindings(state.heap_fields, fp.cur, fp.prev);
                try self.replaceResInBindings(state.global_bindings, fp.cur, fp.prev);
                actual_old = fp.prev;
            }
        }
        if (mark_transferred) {
            if (dst_rid) |did| {
                try self.moveContainerElements(state, actual_old, did);
                try self.markSingleResourceTransferred(state, actual_old);
            } else {
                try self.markResourceTransferred(state, actual_old);
            }
        } else {
            try self.markResourceFreed(state, actual_old, loc, false);
        }
        if (fresh_pair) |fp| {
            const fresh_cid = fp.cur;
            state.res[fresh_cid] = .{
                .state = .{ .unalloc = true },
                .alloc_loc = loc,
                .free_loc = null,
                .free_epoch = state.res[fresh_cid].free_epoch,
                .arena_epoch = state.res[fresh_cid].arena_epoch,
                .arena_epoch_at_load = state.res[actual_old].arena_epoch_at_load,
                .pending = false,
            };
            self.resources.items[fresh_cid].var_name = self.resources.items[actual_old].var_name;
            self.resources.items[fresh_cid].is_arena_backed = self.resources.items[actual_old].is_arena_backed;
            self.resources.items[fresh_cid].arena_res = self.resources.items[actual_old].arena_res;
            for (ptrs) |po| {
                switch (po) {
                    .slot => |sp| {
                        const aidx = sp.alloc_idx;
                        if (aidx < state.slots.len) {
                            const c_ref = [1]ResRef{.{ .res_id = fresh_cid, .from_slot = aidx, .slot_path = sp.path }};
                            try self.setBindingsAtPath(state, &state.slots[aidx], aidx, self.allocs.items[aidx].var_name, false, sp.path, &c_ref, true, false);
                        }
                    },
                    .heap => |hp| {
                        for (hp.refs) |hrr| {
                            if (hrr.res_id < state.heap_fields.len) {
                                const c_ref = [1]ResRef{.{ .res_id = fresh_cid, .slot_path = hp.path }};
                                try self.setBindingsAtPath(state, &state.heap_fields[hrr.res_id], null, self.resources.items[hrr.res_id].var_name, false, hp.path, &c_ref, true, false);
                            }
                        }
                    },
                    .global => |gp| {
                        if (self.global_indices.get(gp.nav)) |gidx| {
                            state.res[fresh_cid].state = .{ .transferred = true };
                            const c_ref = [1]ResRef{.{ .res_id = fresh_cid, .slot_path = gp.path, .from_global = true }};
                            try self.setBindingsAtPath(state, &state.global_bindings[gidx], null, null, false, gp.path, &c_ref, true, false);
                        }
                    },
                    .arg => {},
                }
            }
        }
    }

    fn bindContainerStoredElem(
        self: *Checker,
        state: *AnalysisState,
        container_ref: Air.Inst.Ref,
        elem_arg: Air.Inst.Ref,
        store_kind: ContainerStoreKind,
        report_errors: bool,
    ) Zcu.SemaError!void {
        if (store_kind == .none) return;
        const ip = &self.zcu.intern_pool;
        const arg_ty = self.air.typeOf(elem_arg, ip);
        if (store_kind == .slice_of_elems) {
            const elem_ty = unwrapSliceElemType(arg_ty, self.zcu) orelse return;
            if (!typeCanContainPtrs(elem_ty, self.zcu, 0)) return;
        } else {
            if (!typeCanContainPtrs(arg_ty, self.zcu, 0)) return;
        }
        const elem_val = self.getInstVal(elem_arg);
        if (elem_val.res.len == 0 and elem_val.ptrs.len == 0 and elem_val.agg_elems.len == 0 and elem_val.loaded_bindings.len == 0) {
            return;
        }
        if (store_kind == .slice_of_elems) {
            // For `appendSlice`/`replaceRange` over owned elements (e.g. `[]*u32`), only transfer elements, not the outer slice buffer itself.
            for (elem_val.agg_elems) |sub_elem| {
                try self.bindContainerStoredElem(state, container_ref, sub_elem, .elem, report_errors);
            }
            for (elem_val.loaded_bindings) |lb| {
                if (lb.is_borrowed_view or lb.is_conditional) continue;
                for (self.getInstPtrs(container_ref)) |po| {
                    if (po == .arg) {
                        try self.checkHeapFieldsNotFreed(state, lb.res_id, report_errors, 0);
                        try self.markResourceTransferredToArg(state, lb.res_id);
                    }
                }
            }
            return;
        }
        if (try self.ensureSlotContainerRes(state, container_ref)) |lk| {
            const cid = lk.res_id;
            const info = self.resources.items[cid];
            if (info.kind.isContainer()) {
                if (cid < state.heap_fields.len) {
                    try self.bindAggregateIntoPath(
                        state,
                        &state.heap_fields[cid],
                        &state.heap_ptrs[cid],
                        null,
                        info.var_name,
                        false,
                        null,
                        (FieldPath{}).pushWildcard(),
                        elem_arg,
                        false,
                        0,
                        report_errors,
                    );
                    return;
                }
            }
        }
        // Stack Pool or non-container slot
        const is_pool = isPoolType(unwrapPtrOnce(self.air.typeOf(container_ref, ip), self.zcu), self.zcu);
        for (try self.effectivePtrs(container_ref)) |po| {
            switch (po) {
                .slot => |sp| {
                    if (sp.alloc_idx < state.slots.len) {
                        const store_path = if (is_pool) sp.path.push(0).pushWildcard().push(3) else sp.path.pushWildcard();
                        try self.bindAggregateIntoPath(
                            state,
                            &state.slots[sp.alloc_idx],
                            &state.slot_ptrs[sp.alloc_idx],
                            sp.alloc_idx,
                            self.allocs.items[sp.alloc_idx].var_name,
                            false,
                            sp.alloc_idx,
                            store_path,
                            elem_arg,
                            false,
                            0,
                            report_errors,
                        );
                    }
                },
                .heap => |hp| {
                    const store_path = if (is_pool) hp.path.push(0).pushWildcard().push(3) else hp.path.pushWildcard();
                    for (hp.refs) |hrr| {
                        if (hrr.res_id < state.heap_fields.len) {
                            try self.bindAggregateIntoPath(
                                state,
                                &state.heap_fields[hrr.res_id],
                                &state.heap_ptrs[hrr.res_id],
                                null,
                                self.resources.items[hrr.res_id].var_name,
                                false,
                                null,
                                store_path,
                                elem_arg,
                                false,
                                0,
                                report_errors,
                            );
                        }
                    }
                },
                .global => |gp| {
                    const store_path = if (is_pool) gp.path.push(0).pushWildcard().push(3) else gp.path.pushWildcard();
                    try self.storeToGlobal(state, gp.nav, store_path, elem_arg, report_errors);
                },
                .arg => {
                    try self.checkRefUse(state, elem_arg, report_errors);
                    for (self.getInstRes(elem_arg)) |rr| {
                        if (!rr.is_borrowed_view and !rr.is_conditional) {
                            try self.checkHeapFieldsNotFreed(state, rr.res_id, report_errors, 0);
                            try self.markResourceTransferredToArg(state, rr.res_id);
                        }
                    }
                    for (elem_val.loaded_bindings) |lb| {
                        if (!lb.is_borrowed_view and !lb.is_conditional) {
                            try self.checkHeapFieldsNotFreed(state, lb.res_id, report_errors, 0);
                            try self.markResourceTransferredToArg(state, lb.res_id);
                        }
                    }
                },
            }
        }
    }

    fn attachPoolViewRet(
        self: *Checker,
        state: *AnalysisState,
        inst: Air.Inst.Index,
        recv_ref: Air.Inst.Ref,
        ret_ty: Type,
    ) Allocator.Error!void {
        _ = state;
        const recv_ptrs = try self.effectivePtrs(recv_ref);
        var out_ptrs: std.ArrayList(PtrOrigin) = .empty;
        var view_refs: std.ArrayList(ResRef) = .empty;
        var has_heap = false;
        for (recv_ptrs) |po| {
            switch (po) {
                .slot => |sp| {
                    try out_ptrs.append(self.arena, .{
                        .slot = .{
                            .alloc_idx = sp.alloc_idx,
                            .path = sp.path.push(0).pushWildcard().push(3),
                            .is_container_field = false,
                            .is_slice_meta = false,
                        },
                    });
                },
                .heap => |hp| {
                    has_heap = true;
                    var borrowed: std.ArrayList(ResRef) = .empty;
                    for (hp.refs) |hrr| {
                        var b = hrr;
                        b.is_borrowed_view = true;
                        try borrowed.append(self.arena, b);
                        try self.appendUniqueResRef(&view_refs, b);
                    }
                    try out_ptrs.append(self.arena, .{
                        .heap = .{ .refs = borrowed.items, .path = hp.path.push(0).pushWildcard().push(3) },
                    });
                },
                .global => |gp| {
                    try out_ptrs.append(self.arena, .{ .global = .{ .nav = gp.nav, .path = gp.path.push(0).pushWildcard().push(3) } });
                },
                .arg => try out_ptrs.append(self.arena, .arg),
            }
        }
        if (out_ptrs.items.len > 0 or view_refs.items.len > 0) {
            const v = try self.getOrCreateInstVal(inst);
            v.ptrs = out_ptrs.items;
            v.res = view_refs.items;
            v.is_heap_ptr = has_heap and isTypedPtrOrSlice(ret_ty, self.zcu);
        }
    }

    fn attachContainerBorrowedView(
        self: *Checker,
        state: *AnalysisState,
        inst: Air.Inst.Index,
        recv_ref: Air.Inst.Ref,
        ret_ty: Type,
    ) Allocator.Error!void {
        if (try self.ensureSlotContainerRes(state, recv_ref)) |lk| {
            const single = try self.arena.alloc(ResRef, 1);
            const info = self.resources.items[lk.res_id];
            if (info.is_arena_backed and info.arena_res != null and state.res[lk.res_id].arena_epoch_at_load < state.res[info.arena_res.?].arena_epoch) {
                single[0] = .{
                    .res_id = info.arena_res.?,
                    .is_borrowed_view = true,
                    .is_arena_borrow = true,
                    .arena_epoch_at_load = state.res[lk.res_id].arena_epoch_at_load,
                };
            } else {
                single[0] = makeBorrowedContainerRef(state, lk);
            }
            try self.setInstHeapVal(inst, single, isTypedPtrOrSlice(ret_ty, self.zcu));
        }
    }

    fn isTrackedContainerPtrArg(self: *const Checker, arg: Air.Inst.Ref) bool {
        const ip = &self.zcu.intern_pool;
        const ty = unwrapOptAndErr(self.air.typeOf(arg, ip), self.zcu);
        if (ZestCommon.isPoisonOrNone(ty) or ty.zigTypeTag(self.zcu) != .pointer) return false;
        if (!ty.ptrIsMutable(self.zcu)) return false;
        const child = ty.childType(self.zcu);
        return isTrackedContainerType(child, self.zcu);
    }

    fn applyContainerAllocMut(
        self: *Checker,
        state: *AnalysisState,
        inst: Air.Inst.Index,
        args: []const Air.Inst.Ref,
        arena_info: ArenaSourceInfo,
        ret_is_fallible: bool,
        loc: DbgLoc,
        report_errors: bool,
    ) Zcu.SemaError!void {
        if (args.len < 1) return;
        for (args[1..]) |arg| try self.checkRefUse(state, arg, report_errors);
        if (try self.ensureSlotContainerRes(state, args[0])) |lk| {
            const cid = lk.res_id;
            const entry = effectiveState(state, lk.toRef());
            if (isDeadAfterFreeOrTransfer(entry, lk.from_global, lk.is_borrowed_view) and report_errors and self.shouldTrackRes(cid)) {
                return self.reportUaf(cid, entry);
            }
            const has_non_arena = self.argsHaveNonArenaAllocator(args);
            if (arena_info.is_arena) {
                self.resources.items[cid].is_arena_backed = true;
                if (arena_info.arena_res) |acid| {
                    self.resources.items[cid].arena_res = acid;
                    state.res[cid].arena_epoch_at_load = state.res[acid].arena_epoch;
                }
            }
            const skip_arena = arena_info.is_arena or (!has_non_arena and self.resources.items[cid].is_arena_backed) or lk.from_global;
            if (self.shouldTrackRes(cid) and !skip_arena) {
                if (has_non_arena and self.resources.items[cid].is_arena_backed) {
                    self.resources.items[cid].is_arena_backed = false;
                    self.resources.items[cid].arena_res = null;
                }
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

    fn applyZirSummaryAtCall(
        self: *Checker,
        state: *AnalysisState,
        inst: Air.Inst.Index,
        args: []const Air.Inst.Ref,
        ret_ty: Type,
        sum: ZirCalleeSummary,
        arena_backed: bool,
        ret_is_fallible: bool,
        loc: DbgLoc,
        report_errors: bool,
    ) Zcu.SemaError!void {
        const ip = &self.zcu.intern_pool;

        // 1. Apply parameter container mutations (e.g. populateGallery(&next_arena)).
        // Run before parameter frees so a `deinit()` helper that also mutates/clears containers doesn't self-UAF.
        for (sum.mut_params) |mp| {
            if (mp.param_idx >= args.len) continue;
            var freed_here = false;
            for (sum.freed_params) |fp| {
                if (fp.param_idx == mp.param_idx and fp.path.overlap(mp.path)) {
                    freed_here = true;
                    break;
                }
            }
            const arg = args[mp.param_idx];
            for (try self.effectivePtrs(arg)) |po| {
                switch (po) {
                    .slot => |sp| {
                        const target_path = sp.path.appendPath(mp.path);
                        if (sp.alloc_idx >= state.slots.len) continue;
                        var cid_opt: ?ResId = null;
                        for (state.slots[sp.alloc_idx]) |sb| {
                            if (target_path.overlap(sb.path) and self.resources.items[sb.res_id].kind.isContainer()) {
                                cid_opt = sb.res_id;
                                break;
                            }
                        }
                        if (cid_opt == null) {
                            if (target_path.len == 0) {
                                cid_opt = self.allocs.items[sp.alloc_idx].container_res;
                            } else if (self.findAnyEmbeddedContainerAt(sp.alloc_idx, target_path)) |ec| {
                                cid_opt = ec.res_id;
                            }
                        }
                        if (cid_opt) |cid| {
                            const entry = effectiveState(state, .{
                                .res_id = cid,
                                .from_slot = sp.alloc_idx,
                                .slot_path = target_path,
                                .has_epoch = !state.res[cid].state.freed,
                                .epoch_at_load = state.res[cid].free_epoch,
                            });
                            if (entry.state.freed) {
                                if (sum.is_idempotent_deinit and mp.param_idx == 0 and entry.freed_via_idempotent_deinit) continue;
                                if (report_errors and self.shouldTrackRes(cid)) {
                                    return self.reportUaf(cid, entry);
                                }
                                continue;
                            }
                            if (!freed_here and !arena_backed and !self.resources.items[cid].is_arena_backed and self.shouldTrackRes(cid)) {
                                if (!ret_is_fallible) {
                                    setResourceState(state, cid, .{ .alive = true }, state.res[cid].alloc_loc orelse loc, null);
                                    try self.updateAllForResource(state, cid, .{ .alive = true }, null);
                                }
                            }
                        }
                    },
                    .heap => |hp| {
                        const target_path = hp.path.appendPath(mp.path);
                        for (hp.refs) |hrr| {
                            if (hrr.res_id >= state.heap_fields.len) continue;
                            for (state.heap_fields[hrr.res_id]) |sb| {
                                if (target_path.overlap(sb.path) and self.resources.items[sb.res_id].kind.isContainer()) {
                                    const entry = effectiveState(state, .{ .res_id = sb.res_id });
                                    if (entry.state.freed) {
                                        if (sum.is_idempotent_deinit and mp.param_idx == 0 and entry.freed_via_idempotent_deinit) continue;
                                        if (report_errors and self.shouldTrackRes(sb.res_id)) {
                                            return self.reportUaf(sb.res_id, entry);
                                        }
                                        continue;
                                    }
                                    if (!freed_here and !arena_backed and !self.resources.items[sb.res_id].is_arena_backed and self.shouldTrackRes(sb.res_id)) {
                                        if (!ret_is_fallible) {
                                            setResourceState(state, sb.res_id, .{ .alive = true }, state.res[sb.res_id].alloc_loc orelse loc, null);
                                            try self.updateAllForResource(state, sb.res_id, .{ .alive = true }, null);
                                        }
                                    }
                                }
                            }
                        }
                    },
                    .global => |gp| {
                        const target_path = gp.path.appendPath(mp.path);
                        if (self.global_indices.get(gp.nav)) |gidx| {
                            for (state.global_bindings[gidx]) |sb| {
                                if (target_path.overlap(sb.path) and self.resources.items[sb.res_id].kind.isContainer()) {
                                    const entry = effectiveState(state, .{ .res_id = sb.res_id, .from_global = true });
                                    if (entry.state.freed) {
                                        if (sum.is_idempotent_deinit and mp.param_idx == 0 and entry.freed_via_idempotent_deinit) continue;
                                        if (report_errors and self.shouldTrackRes(sb.res_id)) {
                                            return self.reportUaf(sb.res_id, entry);
                                        }
                                    }
                                }
                            }
                        }
                    },
                    .arg => {},
                }
            }
        }

        // 2. Apply parameter frees (guarded/idempotent deinit tolerates repeated deinit calls).
        for (sum.freed_params) |fp| {
            if (fp.param_idx >= args.len) continue;
            const arg = args[fp.param_idx];
            var free_refs: std.ArrayList(ResRef) = .empty;
            if (fp.path.len == 0) {
                try self.collectArgResRefs(state, arg, false, &free_refs);
            } else {
                for (try self.effectivePtrs(arg)) |po| {
                    switch (po) {
                        .slot => |sp| {
                            const target_path = sp.path.appendPath(fp.path);
                            if (sp.alloc_idx < state.slots.len) {
                                for (state.slots[sp.alloc_idx]) |sb| {
                                    if (target_path.overlap(sb.path) and !sb.is_borrowed_view) {
                                        try self.appendUniqueResRef(&free_refs, sb.toResRef(
                                            sp.alloc_idx,
                                            sb.path,
                                            false,
                                            !sb.state.freed,
                                            state.res[sb.res_id].free_epoch,
                                        ));
                                    }
                                }
                                if (self.findAnyEmbeddedContainerAt(sp.alloc_idx, target_path)) |ec| {
                                    var replaced = false;
                                    for (state.slots[sp.alloc_idx]) |sb| {
                                        if (sb.path.eql(ec.path) and sb.res_id != ec.res_id and !sb.is_borrowed_view) {
                                            replaced = true;
                                            break;
                                        }
                                    }
                                    if (!replaced) {
                                        try self.appendUniqueResRef(&free_refs, .{
                                            .res_id = ec.res_id,
                                            .from_slot = sp.alloc_idx,
                                            .slot_path = ec.path,
                                            .has_epoch = !state.res[ec.res_id].state.freed,
                                            .epoch_at_load = state.res[ec.res_id].free_epoch,
                                        });
                                    }
                                }
                            }
                        },
                        .heap => |hp| {
                            const target_path = hp.path.appendPath(fp.path);
                            for (hp.refs) |hrr| {
                                if (hrr.res_id < state.heap_fields.len) {
                                    for (state.heap_fields[hrr.res_id]) |sb| {
                                        if (target_path.overlap(sb.path) and !sb.is_borrowed_view) {
                                            try self.appendUniqueResRef(&free_refs, sb.toResRef(null, null, false, false, 0));
                                        }
                                    }
                                }
                            }
                        },
                        .global => |gp| {
                            const target_path = gp.path.appendPath(fp.path);
                            if (self.global_indices.get(gp.nav)) |gidx| {
                                for (state.global_bindings[gidx]) |sb| {
                                    if (target_path.overlap(sb.path) and !sb.is_borrowed_view) {
                                        try self.appendUniqueResRef(&free_refs, sb.toResRef(null, null, true, false, 0));
                                    }
                                }
                                if (self.global_embedded_containers.get(gidx)) |ecs| {
                                    for (ecs) |ec| {
                                        if (ec.path.overlap(target_path) and ec.path.len == target_path.len) {
                                            var replaced = false;
                                            for (state.global_bindings[gidx]) |sb| {
                                                if (sb.path.eql(ec.path) and sb.res_id != ec.res_id and !sb.is_borrowed_view) {
                                                    replaced = true;
                                                    break;
                                                }
                                            }
                                            if (!replaced) {
                                                try self.appendUniqueResRef(&free_refs, .{
                                                    .res_id = ec.res_id,
                                                    .slot_path = ec.path,
                                                    .from_global = true,
                                                    .has_epoch = !state.res[ec.res_id].state.freed,
                                                    .epoch_at_load = state.res[ec.res_id].free_epoch,
                                                });
                                            }
                                        }
                                    }
                                }
                            }
                        },
                        .arg => {},
                    }
                }
                // Handle by-value struct arguments (`fp.path.len > 0` without pointer).
                for (self.getInstVal(arg).loaded_bindings) |lb| {
                    if (fp.path.overlap(lb.path) and !lb.is_borrowed_view) {
                        try self.appendUniqueResRef(&free_refs, lb.toResRef(null, null, false, false, 0));
                    }
                }
            }
            for (free_refs.items) |rr| {
                const entry = effectiveState(state, rr);
                if (entry.state.freed) {
                    if (sum.is_idempotent_deinit and fp.param_idx == 0 and entry.freed_via_idempotent_deinit) continue;
                    if (report_errors and self.shouldTrackRes(rr.res_id)) {
                        return self.reportDoubleFree(rr.res_id, entry);
                    }
                    continue;
                }
                if (entry.state.transferred and !entry.state.alive and !entry.state.unalloc and !rr.from_global and !entry.transferred_to_arg) {
                    if (report_errors and self.shouldTrackRes(rr.res_id)) {
                        return self.reportDoubleFree(rr.res_id, entry);
                    }
                    continue;
                }
                const is_idem_p0 = sum.is_idempotent_deinit and fp.param_idx == 0;
                if (fp.is_comptime_guarded) {
                    try self.markResourceTransferredToArg(state, rr.res_id);
                    continue;
                }
                try self.markResourceFreed(state, rr.res_id, loc, rr.from_partial_select or rr.from_wildcard_elem or (fp.is_guarded and !is_idem_p0));
                if (is_idem_p0) {
                    state.res[rr.res_id].freed_via_idempotent_deinit = true;
                }
            }
        }

        for (sum.transferred_params) |tp| {
            if (tp.param_idx >= args.len) continue;
            const src_arg = args[tp.param_idx];
            if (tp.dst_param_idx) |dst_idx| {
                if (dst_idx < args.len and self.isTrackedContainerPtrArg(args[dst_idx])) {
                    try self.bindContainerStoredElem(state, args[dst_idx], src_arg, .elem, report_errors);
                    continue;
                }
            }
            try self.checkRefUse(state, src_arg, report_errors);
            for (self.getInstRes(src_arg)) |rr| {
                if (!rr.is_borrowed_view and !rr.is_conditional) {
                    try self.checkHeapFieldsNotFreed(state, rr.res_id, report_errors, 0);
                    try self.markResourceTransferredToArg(state, rr.res_id);
                }
            }
        }

        const hcr = self.helper_call_res.get(inst) orelse return;
        if (!self.cur_is_zest) return;

        var pending_allocs: std.ArrayList(PendingHelperAlloc) = .empty;

        // 3. Apply out-parameter allocations (e.g. allocInto(alloc, &ptr)).
        for (sum.out_param_allocs, 0..) |oa, oi| {
            if (oi >= hcr.out_param_allocs.len or oa.param_idx >= args.len) continue;
            const pair = hcr.out_param_allocs[oi];
            const rid = pair.cur;
            const out_arg = args[oa.param_idx];
            const is_arena = if (oa.arena_param) |ap| (ap < args.len and self.isArenaAllocRef(args[ap])) else arena_backed;
            const arena_cid = if (oa.arena_param) |ap| (if (ap < args.len) self.getInstVal(args[ap]).arena_res else null) else self.argsArenaRes(args);
            if (is_arena) {
                if (arena_cid) |acid| {
                    const bref = [1]ResRef{makeBorrowedArenaRef(state, acid)};
                    for (self.getInstPtrs(out_arg)) |po| {
                        switch (po) {
                            .slot => |sp| if (sp.alloc_idx < state.slots.len) {
                                try self.setBindingsAtPath(state, &state.slots[sp.alloc_idx], sp.alloc_idx, self.allocs.items[sp.alloc_idx].var_name, !self.allocs.items[sp.alloc_idx].is_ret_ptr, sp.path.appendPath(oa.path), &bref, true, report_errors);
                            },
                            .heap => |hp| for (hp.refs) |hrr| {
                                if (hrr.res_id < state.heap_fields.len) {
                                    try self.setBindingsAtPath(state, &state.heap_fields[hrr.res_id], null, self.resources.items[hrr.res_id].var_name, true, hp.path.appendPath(oa.path), &bref, true, report_errors);
                                }
                            },
                            else => {},
                        }
                    }
                }
                continue;
            }
            try self.checkLoopSiteLeak(state, pair, loc, true, report_errors);
            const rref = [1]ResRef{.{ .res_id = rid, .is_conditional = oa.is_conditional }};
            for (self.getInstPtrs(out_arg)) |po| {
                switch (po) {
                    .slot => |sp| if (sp.alloc_idx < state.slots.len) {
                        try self.setBindingsAtPath(state, &state.slots[sp.alloc_idx], sp.alloc_idx, self.allocs.items[sp.alloc_idx].var_name, !self.allocs.items[sp.alloc_idx].is_ret_ptr, sp.path.appendPath(oa.path), &rref, true, report_errors);
                    },
                    .heap => |hp| for (hp.refs) |hrr| {
                        if (hrr.res_id < state.heap_fields.len) {
                            try self.setBindingsAtPath(state, &state.heap_fields[hrr.res_id], null, self.resources.items[hrr.res_id].var_name, true, hp.path.appendPath(oa.path), &rref, true, report_errors);
                        }
                    },
                    else => {},
                }
            }
            state.res[rid].pending = true;
            try pending_allocs.append(self.arena, .{ .res_id = rid, .is_conditional = oa.is_conditional });
        }

        // 4. Apply returned value/pointer allocations.
        var ret_refs: std.ArrayList(ResRef) = .empty;
        var ret_bindings: std.ArrayList(SlotBinding) = .empty;
        var has_root_ptr = false;
        const payload_ty = if (ret_ty.zigTypeTag(self.zcu) == .error_union) ret_ty.errorUnionPayload(self.zcu) else ret_ty;
        const ret_is_opt = payload_ty.zigTypeTag(self.zcu) == .optional;

        for (sum.ret_allocs, 0..) |ra, ri| {
            if (ri >= hcr.ret_allocs.len) continue;
            const pair = hcr.ret_allocs[ri];
            const rid = pair.cur;
            const is_arena = if (ra.arena_param) |ap| (ap < args.len and self.isArenaAllocRef(args[ap])) else arena_backed;
            const arena_cid = if (ra.arena_param) |ap| (if (ap < args.len) self.getInstVal(args[ap]).arena_res else null) else self.argsArenaRes(args);
            if (is_arena) {
                if (arena_cid) |acid| {
                    const bref = makeBorrowedArenaRef(state, acid);
                    try self.appendUniqueResRef(&ret_refs, bref);
                    if (ra.path.len > 0) {
                        try ret_bindings.append(self.arena, .{
                            .path = ra.path,
                            .res_id = acid,
                            .state = state.res[acid].state,
                            .is_borrowed_view = true,
                            .is_arena_borrow = true,
                            .arena_epoch_at_load = state.res[acid].arena_epoch,
                        });
                    }
                    if (ra.path.len == 0 and ra.is_heap_ptr) has_root_ptr = true;
                }
                continue;
            }
            const is_opt_ret = ra.path.len == 0 and ret_is_opt;
            try self.checkLoopSiteLeak(state, pair, loc, true, report_errors);
            state.res[rid].pending = true;
            try pending_allocs.append(self.arena, .{ .res_id = rid, .is_conditional = ra.is_conditional });

            const rr: ResRef = .{ .res_id = rid, .is_conditional = ra.is_conditional, .from_optional_call = is_opt_ret };
            try self.appendUniqueResRef(&ret_refs, rr);
            if (ra.path.len > 0) {
                try ret_bindings.append(self.arena, .{
                    .path = ra.path,
                    .res_id = rid,
                    .state = state.res[rid].state,
                    .is_conditional = ra.is_conditional,
                    .from_optional_call = is_opt_ret,
                });
            } else if (ra.is_heap_ptr) {
                has_root_ptr = true;
            }

            for (sum.ret_heap_fields, 0..) |hf, hi| {
                if (hf.ret_alloc_idx != ri or hi >= hcr.ret_heap_fields.len) continue;
                const hf_pair = hcr.ret_heap_fields[hi];
                const hf_rid = hf_pair.cur;
                try self.checkLoopSiteLeak(state, hf_pair, loc, true, report_errors);
                state.res[hf_rid].pending = true;
                try pending_allocs.append(self.arena, .{ .res_id = hf_rid, .is_conditional = hf.is_conditional });
                if (rid < state.heap_fields.len) {
                    const hf_rr = [1]ResRef{.{ .res_id = hf_rid, .is_conditional = hf.is_conditional }};
                    try self.setBindingsAtPath(state, &state.heap_fields[rid], null, null, false, hf.path, &hf_rr, true, false);
                }
            }
        }

        if (ret_refs.items.len > 0) {
            const v = try self.getOrCreateInstVal(inst);
            v.res = ret_refs.items;
            v.loaded_bindings = ret_bindings.items;
            if (has_root_ptr and isTypedPtrOrSlice(ret_ty, self.zcu)) {
                const single = try self.arena.alloc(PtrOrigin, 1);
                single[0] = .{ .heap = .{ .refs = ret_refs.items, .path = .{} } };
                v.ptrs = single;
                v.is_heap_ptr = true;
            }
        }

        if (pending_allocs.items.len > 0) {
            const pc: PendingCall = .{
                .res_id = null,
                .consumed = &.{},
                .kind = .helper_call,
                .loc = loc,
                .is_arena_backed = false,
                .helper_allocs = pending_allocs.items,
            };
            try self.pending_calls.put(self.arena, inst, pc);
            for (pending_allocs.items) |ha| {
                try self.pending_by_res.put(self.arena, ha.res_id, pc);
            }
            if (!ret_is_fallible) {
                try self.activatePending(state, inst.toRef());
            }
        }
        _ = ip;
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
        const method = self.adjustInlineAllocMethod(self.classifyCallee(callee, args, ret_ty), args, ret_ty);
        const loc = self.diagLoc();
        const ret_is_fallible = ret_ty.zigTypeTag(self.zcu) == .error_union or ret_ty.zigTypeTag(self.zcu) == .optional;
        const arena_info = self.detectArenaSource(state, callee, args);
        const arena_backed = arena_info.is_arena;

        switch (method) {
            .allocator_free => {
                if (args.len >= 1) try self.checkRefUse(state, args[0], report_errors);
                if (args.len >= 2) {
                    var free_refs: std.ArrayList(ResRef) = .empty;
                    try self.collectArgResRefs(state, args[1], true, &free_refs);
                    try self.freeResRefs(state, free_refs.items, arena_backed, report_errors);
                }
                return;
            },
            .arena_deinit, .list_deinit, .mal_deinit, .mal_slice_deinit, .hm_deinit => {
                if (args.len >= 1) {
                    if (try self.ensureSlotContainerRes(state, args[0])) |lk| {
                        var arr = [1]ResRef{lk.toRef()};
                        arr[0].is_borrowed_view = if (method == .mal_slice_deinit) false else lk.is_borrowed_view;
                        try self.freeResRefs(state, &arr, false, report_errors);
                    }
                }
                return;
            },
            .arena_allocator => {
                var arena_cid_opt: ?ResId = null;
                if (args.len >= 1) {
                    if (try self.ensureSlotContainerRes(state, args[0])) |lk| {
                        const cid = lk.res_id;
                        arena_cid_opt = cid;
                        const entry = effectiveState(state, lk.toRef());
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
                const v = try self.getOrCreateInstVal(inst);
                v.is_arena_alloc = true;
                v.arena_res = arena_cid_opt;
                return;
            },
            .arena_reset => {
                if (args.len >= 1) {
                    if (try self.ensureSlotContainerRes(state, args[0])) |lk| {
                        const entry = effectiveState(state, lk.toRef());
                        if (entry.state.freed and report_errors and self.shouldTrackRes(lk.res_id)) {
                            return self.reportUaf(lk.res_id, entry);
                        }
                        state.res[lk.res_id].arena_epoch += 1;
                        state.res[lk.res_id].arena_reset_loc = loc;
                    } else {
                        try self.checkRefUse(state, args[0], report_errors);
                    }
                }
                return;
            },
            .allocator_alloc => {
                for (args) |arg| try self.checkRefUse(state, arg, report_errors);
                if (!self.cur_is_zest) return;
                if (arena_backed) {
                    if (arena_info.arena_res) |acid| {
                        const single = try self.arena.alloc(ResRef, 1);
                        single[0] = makeBorrowedArenaRef(state, acid);
                        try self.setInstHeapVal(inst, single, isTypedPtrOrSlice(ret_ty, self.zcu));
                    }
                    return;
                }
                const pair = self.call_res_pairs.get(inst) orelse return;
                const rid = pair.cur;
                const payload_ty = if (ret_ty.zigTypeTag(self.zcu) == .error_union) ret_ty.errorUnionPayload(self.zcu) else ret_ty;
                const single = try self.arena.alloc(ResRef, 1);
                single[0] = .{ .res_id = rid, .from_optional_call = (payload_ty.zigTypeTag(self.zcu) == .optional) };
                try self.setInstHeapVal(inst, single, isTypedPtrOrSlice(ret_ty, self.zcu));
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
                if (arena_backed) {
                    if (arena_info.arena_res) |acid| {
                        const single = try self.arena.alloc(ResRef, 1);
                        single[0] = makeBorrowedArenaRef(state, acid);
                        try self.setInstHeapVal(inst, single, isTypedPtrOrSlice(ret_ty, self.zcu));
                    }
                    return;
                }
                const pair = self.call_res_pairs.get(inst) orelse return;
                const rid = pair.cur;
                const single = try self.arena.alloc(ResRef, 1);
                single[0] = .{ .res_id = rid };
                try self.setInstHeapVal(inst, single, isTypedPtrOrSlice(ret_ty, self.zcu));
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
                try self.registerPendingCall(state, inst, rid, .{
                    .res_id = rid,
                    .consumed = old_refs.items,
                    .kind = .realloc_res,
                    .loc = loc,
                    .is_arena_backed = false,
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
            .list_init_managed, .hm_init => {
                if (!self.cur_is_zest) return;
                const pair = self.call_res_pairs.get(inst) orelse return;
                const rid = pair.cur;
                self.resources.items[rid].is_arena_backed = arena_backed;
                if (arena_info.arena_res) |acid| {
                    self.resources.items[rid].arena_res = acid;
                    state.res[rid].arena_epoch_at_load = state.res[acid].arena_epoch;
                }
                const single = try self.arena.alloc(ResRef, 1);
                single[0] = .{ .res_id = rid };
                try self.setInstRes(inst, single);
                return;
            },
            .list_init_capacity, .list_clone, .mal_init_capacity, .mal_clone, .hm_clone => {
                if (!self.cur_is_zest) return;
                var clone_arena = arena_backed;
                var clone_arena_res = arena_info.arena_res;
                if ((method == .list_clone or method == .mal_clone or method == .hm_clone) and args.len >= 1) {
                    try self.checkRefUse(state, args[0], report_errors);
                    if (!clone_arena and !self.argsHaveNonArenaAllocator(args)) {
                        if (try self.ensureSlotContainerRes(state, args[0])) |src_lk| {
                            if (self.resources.items[src_lk.res_id].is_arena_backed) {
                                clone_arena = true;
                                clone_arena_res = self.resources.items[src_lk.res_id].arena_res;
                            }
                        }
                    }
                }
                const pair = self.call_res_pairs.get(inst) orelse return;
                const rid = pair.cur;
                self.resources.items[rid].is_arena_backed = clone_arena;
                if (clone_arena_res) |acid| {
                    self.resources.items[rid].arena_res = acid;
                    state.res[rid].arena_epoch_at_load = state.res[acid].arena_epoch;
                }
                const single = try self.arena.alloc(ResRef, 1);
                single[0] = .{ .res_id = rid };
                try self.setInstRes(inst, single);
                if (!clone_arena) {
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
                const pair = self.call_res_pairs.get(inst) orelse return;
                const rid = pair.cur;
                for (args) |arg| {
                    for (self.getInstRes(arg)) |rr| {
                        if (!rr.is_borrowed_view and !rr.is_conditional) {
                            try self.checkHeapFieldsNotFreed(state, rr.res_id, report_errors, 0);
                            try self.moveContainerElements(state, rr.res_id, rid);
                            try self.markSingleResourceTransferred(state, rr.res_id);
                        }
                    }
                }
                self.resources.items[rid].is_arena_backed = arena_backed;
                if (arena_info.arena_res) |acid| {
                    self.resources.items[rid].arena_res = acid;
                    state.res[rid].arena_epoch_at_load = state.res[acid].arena_epoch;
                }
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
            .list_to_owned_slice, .mal_to_owned_slice => {
                if (!self.cur_is_zest) {
                    if (args.len >= 1) {
                        if (try self.ensureSlotContainerRes(state, args[0])) |lk| {
                            if (!ret_is_fallible) {
                                try self.rebindSlotContainer(state, try self.effectivePtrs(args[0]), lk.res_id, self.reset_res_pairs.get(inst), true, null, loc);
                            }
                        }
                    }
                    return;
                }
                const pair = self.call_res_pairs.get(inst) orelse return;
                const rid = pair.cur;
                var cid_opt: ?ResId = null;
                var list_arena_backed = arena_backed;
                var list_arena_res = arena_info.arena_res;
                const arg0_ptrs = if (args.len >= 1) try self.effectivePtrs(args[0]) else &.{};
                if (args.len >= 1) {
                    if (try self.ensureSlotContainerRes(state, args[0])) |lk| {
                        const cid = lk.res_id;
                        const entry = effectiveState(state, lk.toRef());
                        if (entry.state.freed and report_errors and self.shouldTrackRes(cid)) {
                            return self.reportUaf(cid, entry);
                        }
                        if (self.resources.items[cid].is_arena_backed) {
                            list_arena_backed = true;
                            if (list_arena_res == null) list_arena_res = self.resources.items[cid].arena_res;
                        }
                        cid_opt = cid;
                        if (!ret_is_fallible) {
                            try self.rebindSlotContainer(state, arg0_ptrs, cid, self.reset_res_pairs.get(inst), true, rid, loc);
                        }
                    }
                }
                self.resources.items[rid].is_arena_backed = list_arena_backed;
                if (list_arena_res) |acid| {
                    self.resources.items[rid].arena_res = acid;
                    state.res[rid].arena_epoch_at_load = state.res[acid].arena_epoch;
                }
                const single = try self.arena.alloc(ResRef, 1);
                single[0] = .{ .res_id = rid };
                try self.setInstHeapVal(inst, single, isTypedPtrOrSlice(ret_ty, self.zcu));
                const consumed = if (ret_is_fallible and cid_opt != null) blk: {
                    const arr = try self.arena.alloc(ResRef, 1);
                    arr[0] = .{ .res_id = cid_opt.? };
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
                    .reset_pair = if (ret_is_fallible) self.reset_res_pairs.get(inst) else null,
                    .reset_slot_ptrs = if (ret_is_fallible) arg0_ptrs else &.{},
                }, !ret_is_fallible);
                return;
            },
            .list_clear_and_free, .mal_clear_and_free, .hm_clear_and_free => {
                if (args.len >= 1) {
                    if (try self.ensureSlotContainerRes(state, args[0])) |lk| {
                        const cid = lk.res_id;
                        const entry = effectiveState(state, lk.toRef());
                        if (entry.state.freed and report_errors and self.shouldTrackRes(cid)) {
                            return self.reportUaf(cid, entry);
                        }
                        try self.rebindSlotContainer(state, try self.effectivePtrs(args[0]), cid, self.reset_res_pairs.get(inst), false, null, loc);
                    }
                }
                return;
            },
            .list_move_to_unmanaged, .list_to_managed, .hm_move, .mal_slice_to_mal => {
                if (!self.cur_is_zest) return;
                const pair = self.call_res_pairs.get(inst) orelse return;
                const rid = pair.cur;
                var was_alive = false;
                var list_arena_backed = arena_backed;
                var list_arena_res = arena_info.arena_res;
                if (args.len >= 1) {
                    if (try self.ensureSlotContainerRes(state, args[0])) |lk| {
                        const cid = lk.res_id;
                        const entry = effectiveState(state, lk.toRef());
                        if (entry.state.freed and report_errors) {
                            return self.reportUaf(cid, entry);
                        }
                        was_alive = entry.state.alive;
                        if (self.resources.items[cid].is_arena_backed) {
                            list_arena_backed = true;
                            if (list_arena_res == null) list_arena_res = self.resources.items[cid].arena_res;
                        }
                        try self.rebindSlotContainer(state, try self.effectivePtrs(args[0]), cid, self.reset_res_pairs.get(inst), true, rid, loc);
                    }
                }
                self.resources.items[rid].is_arena_backed = list_arena_backed;
                if (list_arena_res) |acid| {
                    self.resources.items[rid].arena_res = acid;
                    state.res[rid].arena_epoch_at_load = state.res[acid].arena_epoch;
                }
                const single = try self.arena.alloc(ResRef, 1);
                single[0] = .{ .res_id = rid };
                try self.setInstRes(inst, single);
                if (was_alive and !list_arena_backed) {
                    setResourceState(state, rid, .{ .alive = true }, loc, null);
                }
                return;
            },
            .list_alloc_mut, .mal_alloc_mut, .hm_alloc_mut => {
                try self.applyContainerAllocMut(state, inst, args, arena_info, ret_is_fallible, loc, report_errors);
                const store_kind = containerStoreKindForCallee(self.zcu, callee);
                if (args.len >= 2 and store_kind != .none) {
                    if (ret_is_fallible) {
                        const duped_args = try self.arena.dupe(Air.Inst.Ref, args[1..]);
                        if (self.pending_calls.getPtr(inst)) |pc| {
                            pc.pending_elem_container = args[0];
                            pc.pending_elem_args = duped_args;
                            pc.pending_elem_store_kind = store_kind;
                            pc.pending_elem_report = report_errors;
                        } else {
                            try self.pending_calls.put(self.arena, inst, .{
                                .res_id = null,
                                .consumed = &.{},
                                .kind = .container_mut,
                                .loc = loc,
                                .is_arena_backed = true,
                                .pending_elem_container = args[0],
                                .pending_elem_args = duped_args,
                                .pending_elem_store_kind = store_kind,
                                .pending_elem_report = report_errors,
                            });
                        }
                    } else {
                        // Store element/value pointer bindings if present in trailing args.
                        for (args[1..]) |arg| {
                            if (!isMemAllocatorType(self.air.typeOf(arg, ip), self.zcu)) {
                                try self.bindContainerStoredElem(state, args[0], arg, store_kind, report_errors);
                            }
                        }
                    }
                }
                return;
            },
            .list_mut_noalloc, .mal_mut_noalloc, .hm_mut_noalloc => {
                if (args.len >= 1) {
                    for (args[1..]) |arg| try self.checkRefUse(state, arg, report_errors);
                    if (try self.ensureSlotContainerRes(state, args[0])) |lk| {
                        const entry = effectiveState(state, lk.toRef());
                        if (entry.state.freed and report_errors and self.shouldTrackRes(lk.res_id)) {
                            return self.reportUaf(lk.res_id, entry);
                        }
                    }
                    const store_kind = containerStoreKindForCallee(self.zcu, callee);
                    if (store_kind != .none) {
                        for (args[1..]) |arg| {
                            try self.bindContainerStoredElem(state, args[0], arg, store_kind, report_errors);
                        }
                    }
                }
                return;
            },
            .mal_slice => {
                if (args.len >= 1) {
                    try self.checkRefUse(state, args[0], report_errors);
                    if (self.cur_is_zest) {
                        if (try self.ensureSlotContainerRes(state, args[0])) |lk| {
                            const single = try self.arena.alloc(ResRef, 1);
                            single[0] = lk.toRef();
                            single[0].is_borrowed_view = true;
                            try self.setInstRes(inst, single);
                        }
                    }
                }
                return;
            },
            .list_view_ret, .mal_items, .hm_view_ret => {
                if (args.len >= 1) {
                    try self.checkRefUse(state, args[0], report_errors);
                    if (self.cur_is_zest) {
                        try self.attachContainerBorrowedView(state, inst, args[0], ret_ty);
                    }
                }
                return;
            },
            .list_pop_remove, .hm_fetch_remove => {
                if (args.len >= 1) {
                    try self.checkRefUse(state, args[0], report_errors);
                    if (isTypedPtrOrSlice(ret_ty, self.zcu) or typeCanContainPtrs(ret_ty, self.zcu, 0)) {
                        if (try self.ensureSlotContainerRes(state, args[0])) |lk| {
                            if (lk.res_id < state.heap_fields.len) {
                                var refs: std.ArrayList(ResRef) = .empty;
                                var lbs: std.ArrayList(SlotBinding) = .empty;
                                const is_multi = state.heap_fields[lk.res_id].len > 1 or
                                    (state.heap_fields[lk.res_id].len == 1 and state.heap_fields[lk.res_id][0].path.hasWildcard());
                                for (state.heap_fields[lk.res_id]) |sb| {
                                    var rr = sb.toResRef(null, null, false, false, 0);
                                    rr.is_conditional = true;
                                    rr.from_wildcard_elem = is_multi;
                                    try self.appendUniqueResRef(&refs, rr);
                                    var sb_copy = sb;
                                    sb_copy.is_conditional = true;
                                    try lbs.append(self.arena, sb_copy);
                                }
                                const v = try self.getOrCreateInstVal(inst);
                                v.res = refs.items;
                                if (method == .hm_fetch_remove) {
                                    v.loaded_bindings = lbs.items;
                                    v.loaded_ptr_bindings = state.heap_ptrs[lk.res_id];
                                }
                                if (refs.items.len > 0 and isTypedPtrOrSlice(ret_ty, self.zcu)) {
                                    const single = try self.arena.alloc(PtrOrigin, 1);
                                    single[0] = .{ .heap = .{ .refs = refs.items, .path = .{} } };
                                    v.ptrs = single;
                                    v.is_heap_ptr = true;
                                }
                            }
                        }
                    }
                }
                return;
            },
            .pool_insert => {
                if (args.len >= 1) try self.checkRefUse(state, args[0], report_errors);
                if (args.len >= 2) {
                    try self.checkRefUse(state, args[1], report_errors);
                    try self.bindContainerStoredElem(state, args[0], args[1], .elem, report_errors);
                }
                return;
            },
            .pool_get, .pool_get_mut => {
                if (args.len >= 1) {
                    try self.checkRefUse(state, args[0], report_errors);
                    if (self.cur_is_zest) {
                        try self.attachPoolViewRet(state, inst, args[0], ret_ty);
                    }
                }
                return;
            },
            .pool_remove, .pool_len => {
                if (args.len >= 1) try self.checkRefUse(state, args[0], report_errors);
                return;
            },
            .zest_callee => {
                for (args) |arg| try self.checkRefUse(state, arg, report_errors);
                if (!self.cur_is_zest) return;
                if (self.getOrSummarizeCallee(callee, args, ret_ty)) |sum| {
                    try self.applyZirSummaryAtCall(state, inst, args, ret_ty, sum, arena_backed, ret_is_fallible, loc, report_errors);
                }
                return;
            },
            .indirect_call => {
                for (args) |arg| try self.checkRefUse(state, arg, report_errors);
                if (!self.cur_is_zest) return;
                const has_alloc_arg = blk: {
                    for (args) |arg| {
                        if (isMemAllocatorType(unwrapOptAndErr(self.air.typeOf(arg, ip), self.zcu), self.zcu)) {
                            break :blk true;
                        }
                    }
                    break :blk false;
                };
                if (args.len >= 1) {
                    const recv_ty = unwrapPtrOnce(self.air.typeOf(args[0], ip), self.zcu);
                    if (isPoolType(recv_ty, self.zcu) and isTypedPtrOrSlice(ret_ty, self.zcu)) {
                        try self.attachPoolViewRet(state, inst, args[0], ret_ty);
                        return;
                    }
                }
                const is_void_ret = ret_ty.zigTypeTag(self.zcu) == .void;
                // Conservative invalidation when passing mutable owned containers or owned pointers + Allocator to indirect fn ptrs.
                for (args) |arg| {
                    if (self.isTrackedContainerPtrArg(arg)) {
                        if (try self.ensureSlotContainerRes(state, arg)) |lk| {
                            if (is_void_ret) {
                                var arr = [1]ResRef{lk.toRef()};
                                arr[0].is_borrowed_view = lk.is_borrowed_view;
                                try self.freeResRefs(state, &arr, false, report_errors);
                            } else {
                                const entry = effectiveState(state, lk.toRef());
                                if (isDeadAfterFreeOrTransfer(entry, lk.from_global, lk.is_borrowed_view) and report_errors and self.shouldTrackRes(lk.res_id)) {
                                    return self.reportUaf(lk.res_id, entry);
                                }
                                if (!arena_backed and !self.resources.items[lk.res_id].is_arena_backed and self.shouldTrackRes(lk.res_id)) {
                                    setResourceState(state, lk.res_id, .{ .alive = true }, state.res[lk.res_id].alloc_loc orelse loc, null);
                                    try self.updateAllForResource(state, lk.res_id, .{ .alive = true }, null);
                                }
                            }
                        }
                    }
                }
                if (has_alloc_arg) {
                    if (isTypedPtrOrSlice(ret_ty, self.zcu)) {
                        if (arena_backed) {
                            if (arena_info.arena_res orelse self.argsArenaRes(args)) |acid| {
                                const single = try self.arena.alloc(ResRef, 1);
                                single[0] = makeBorrowedArenaRef(state, acid);
                                try self.setInstHeapVal(inst, single, true);
                            }
                            return;
                        }
                        if (self.call_res_pairs.get(inst)) |pair| {
                            const rid = pair.cur;
                            const single = try self.arena.alloc(ResRef, 1);
                            single[0] = .{ .res_id = rid };
                            try self.setInstHeapVal(inst, single, true);
                            try self.checkLoopSiteLeak(state, pair, loc, true, report_errors);
                            try self.registerPendingCall(state, inst, rid, .{
                                .res_id = rid,
                                .consumed = &.{},
                                .kind = .alloc_res,
                                .loc = loc,
                                .is_arena_backed = false,
                            }, !ret_is_fallible);
                        }
                    } else if (is_void_ret) {
                        for (args) |arg| {
                            if (self.isTrackedContainerPtrArg(arg)) continue;
                            if (isMemAllocatorType(unwrapOptAndErr(self.air.typeOf(arg, ip), self.zcu), self.zcu)) continue;
                            var refs: std.ArrayList(ResRef) = .empty;
                            try self.collectArgResRefs(state, arg, false, &refs);
                            if (refs.items.len > 0) {
                                try self.freeResRefs(state, refs.items, arena_backed, report_errors);
                            }
                        }
                    }
                }
                return;
            },
            .list_other, .mal_other, .hm_other, .other => {
                for (args) |arg| {
                    try self.checkRefUse(state, arg, report_errors);
                }
            },
        }
    }

    // -----------------------------------------------------------------------
    // ZIR interprocedural callee summarization
    // -----------------------------------------------------------------------

    fn funcNamespace(zcu: *const Zcu, func_ip: InternPool.Index) ?Zcu.Namespace.Index {
        const ip = &zcu.intern_pool;
        const func_info = zcu.funcInfo(func_ip);
        const nav_obj = ip.getNav(func_info.owner_nav);
        if (nav_obj.analysis) |a| return a.namespace;
        if (func_info.generic_owner != .none) {
            const go_nav = ip.funcDeclInfo(func_info.generic_owner).owner_nav;
            if (ip.getNav(go_nav).analysis) |a| return a.namespace;
        }
        return null;
    }

    fn lookupNavInNamespaceChain(zcu: *Zcu, start_ns: Zcu.Namespace.Index, name: []const u8) ?InternPool.Nav.Index {
        const ip = &zcu.intern_pool;
        var cur_ns: ?Zcu.Namespace.Index = start_ns;
        var guard: usize = 0;
        while (cur_ns) |ns_idx| : (guard += 1) {
            if (guard >= 32) break;
            const ns = zcu.namespacePtr(ns_idx);
            for (ns.pub_decls.keys()) |nav| {
                if (std.mem.eql(u8, ip.getNav(nav).name.toSlice(ip), name)) return nav;
            }
            for (ns.priv_decls.keys()) |nav| {
                if (std.mem.eql(u8, ip.getNav(nav).name.toSlice(ip), name)) return nav;
            }
            cur_ns = ns.parent.unwrap();
        }
        return null;
    }

    fn lookupNavInType(zcu: *Zcu, ty: Type, name: []const u8) ?InternPool.Nav.Index {
        if (ZestCommon.isPoisonOrNone(ty)) return null;
        const ns_idx = ty.getNamespace(zcu).unwrap() orelse return null;
        const ip = &zcu.intern_pool;
        const ns = zcu.namespacePtr(ns_idx);
        for (ns.pub_decls.keys()) |nav| {
            if (std.mem.eql(u8, ip.getNav(nav).name.toSlice(ip), name)) return nav;
        }
        for (ns.priv_decls.keys()) |nav| {
            if (std.mem.eql(u8, ip.getNav(nav).name.toSlice(ip), name)) return nav;
        }
        return null;
    }

    const ZirAllocObj = struct {
        id: u32,
        kind: ResKind,
        is_heap_ptr: bool,
        arena_param: ?u16 = null,
        freed_on_normal: bool = false,
        freed_conditionally: bool = false,
        is_conditional: bool = false,
        mutated: bool = false,
    };

    const ZirVal = struct {
        ty: ?Type = null,
        ns_ty: ?Type = null,
        nav: ?InternPool.Nav.Index = null,
        param_idx: ?u16 = null,
        slot_inst: ?Zir.Inst.Index = null,
        path: FieldPath = .{},
        is_param_ptr: bool = false,
        alloc_id: ?u32 = null,
        is_alloc_ptr: bool = false,
        is_allocator_param: ?u16 = null,
        is_arena_alloc: bool = false,
        is_ret_ptr: bool = false,
        is_bool_guard_flag: bool = false,
        bool_guard_param: ?u16 = null,
        bool_guard_path: FieldPath = .{},
        self_field_guard_param: ?u16 = null,
        self_field_guard_path: FieldPath = .{},
        is_comptime_param: bool = false,
    };

    const ZirAnonField = struct {
        anon_inst: Zir.Inst.Index,
        fname: []const u8,
        init_ref: Zir.Inst.Ref,
        init_val: ZirVal,
    };

    const ZirSlotEntry = struct {
        slot_inst: Zir.Inst.Index,
        path: FieldPath,
        val: ZirVal,
    };

    const ZirHeapFieldEntry = struct {
        alloc_id: u32,
        path: FieldPath,
        child_alloc_id: u32,
        kind: ResKind,
        is_conditional: bool = false,
    };

    const ZirCtx = struct {
        arena: Allocator,
        zcu: *Zcu,
        zir: *const Zir,
        cur_ns: ?Zcu.Namespace.Index,
        ret_ty: ?Type,
        param_tys: []const ?Type,
        depth: u8,
        vals: std.AutoHashMapUnmanaged(Zir.Inst.Index, ZirVal) = .empty,
        mut_slots: std.AutoHashMapUnmanaged(Zir.Inst.Index, void) = .empty,
        slot_entries: std.ArrayList(ZirSlotEntry) = .empty,
        anon_fields: std.ArrayList(ZirAnonField) = .empty,
        ret_entries: std.ArrayList(ZirSlotEntry) = .empty,
        allocs: std.ArrayList(ZirAllocObj) = .empty,
        heap_entries: std.ArrayList(ZirHeapFieldEntry) = .empty,
        freed_params: std.ArrayList(ZirParamFree) = .empty,
        mut_params: std.ArrayList(ZirParamMut) = .empty,
        transferred_params: std.ArrayList(ZirParamTransfer) = .empty,
        out_param_allocs: std.ArrayList(ZirParamAlloc) = .empty,
        ret_allocs: std.ArrayList(ZirRetAlloc) = .empty,
        ret_heap_fields: std.ArrayList(ZirRetHeapField) = .empty,
        is_idempotent_deinit: bool = false,
        is_deinit_fn: bool = false,
        unconditional_deinit_field: ?FieldPath = null,
        candidate_guard_path: ?FieldPath = null,
        wrote_guard_flag: bool = false,
        in_guarded_branch: bool = false,
        after_early_return: bool = false,
        in_comptime_branch: bool = false,
        saw_ret_normal: bool = false,
        visited_funcs: *std.AutoHashMapUnmanaged(InternPool.Index, void),

        fn effectiveGuarded(self: *const ZirCtx) bool {
            return self.in_guarded_branch or self.after_early_return;
        }

        fn getVal(self: *const ZirCtx, ref: Zir.Inst.Ref) ZirVal {
            const inst = ref.toIndex() orelse return .{};
            return self.vals.get(inst) orelse .{};
        }

        fn putVal(self: *ZirCtx, inst: Zir.Inst.Index, val: ZirVal) bool {
            self.vals.put(self.arena, inst, val) catch return false;
            return true;
        }

        fn unwrapValType(self: *const ZirCtx, ty: ?Type) ?Type {
            const t = ty orelse return null;
            const u = unwrapOptAndErr(t, self.zcu);
            return if (ZestCommon.isPoisonOrNone(u)) null else u;
        }

        fn resolveStructField(self: *const ZirCtx, struct_ty: ?Type, fname: []const u8) ?struct { idx: u32, ty: Type } {
            const u = self.unwrapValType(struct_ty) orelse return null;
            const elem_ty = if (u.zigTypeTag(self.zcu) == .pointer and u.ptrSize(self.zcu) == .one)
                (self.unwrapValType(u.childType(self.zcu)) orelse return null)
            else
                u;
            if (elem_ty.zigTypeTag(self.zcu) != .@"struct") return null;
            if (elem_ty.isTuple(self.zcu)) return null;
            const ip = &self.zcu.intern_pool;
            const st = ip.loadStructType(elem_ty.toIntern());
            if (!st.want_layout or !ZestCommon.structFieldsAreResolved(st, ip)) return null;
            const n = elem_ty.structFieldCount(self.zcu);
            for (0..n) |fi| {
                const fn_str = (elem_ty.structFieldName(fi, self.zcu).unwrap() orelse continue).toSlice(ip);
                if (std.mem.eql(u8, fn_str, fname)) {
                    return .{ .idx = @intCast(fi), .ty = elem_ty.fieldType(fi, self.zcu) };
                }
            }
            return null;
        }

        fn newAlloc(self: *ZirCtx, kind: ResKind, is_heap_ptr: bool, arena_param: ?u16) ?u32 {
            const id: u32 = @intCast(self.allocs.items.len);
            self.allocs.append(self.arena, .{
                .id = id,
                .kind = kind,
                .is_heap_ptr = is_heap_ptr,
                .arena_param = arena_param,
            }) catch return null;
            return id;
        }

        fn recordParamFree(self: *ZirCtx, pidx: u16, path: FieldPath, guarded: bool) void {
            var eff_guarded = guarded;
            if (pidx == 0) {
                if (self.unconditional_deinit_field) |udf| {
                    if (udf.eql(path)) eff_guarded = false;
                }
            }
            for (self.freed_params.items) |*fp| {
                if (fp.param_idx == pidx and fp.path.eql(path)) {
                    fp.is_guarded = fp.is_guarded and eff_guarded;
                    fp.is_comptime_guarded = fp.is_comptime_guarded and self.in_comptime_branch;
                    return;
                }
            }
            self.freed_params.append(self.arena, .{
                .param_idx = pidx,
                .path = path,
                .is_guarded = eff_guarded,
                .is_comptime_guarded = self.in_comptime_branch,
            }) catch {};
        }

        fn isEmptyVoidBody(self: *const ZirCtx, body: []const Zir.Inst.Index) bool {
            if (body.len == 0) return true;
            const tags = self.zir.instructions.items(.tag);
            for (body) |bi| {
                switch (tags[@backingInt(bi)]) {
                    .dbg_stmt, .dbg_var_ptr, .dbg_var_val, .@"break", .break_inline => {},
                    else => return false,
                }
            }
            return true;
        }

        fn recordParamMut(self: *ZirCtx, pidx: u16, path: FieldPath) void {
            for (self.mut_params.items) |mp| {
                if (mp.param_idx == pidx and mp.path.eql(path)) return;
            }
            self.mut_params.append(self.arena, .{ .param_idx = pidx, .path = path }) catch {};
        }

        fn markSlotMut(self: *ZirCtx, val: ZirVal) void {
            if (val.slot_inst) |si| {
                self.mut_slots.put(self.arena, si, {}) catch {};
            }
        }

        fn recordParamTransfer(self: *ZirCtx, pidx: u16, dst_pidx: ?u16) void {
            for (self.transferred_params.items) |tp| {
                if (tp.param_idx == pidx and tp.dst_param_idx == dst_pidx) return;
            }
            self.transferred_params.append(self.arena, .{ .param_idx = pidx, .dst_param_idx = dst_pidx }) catch {};
        }

        fn isContainerElemStoreMethod(name: []const u8) bool {
            return std.mem.startsWith(u8, name, "append") or
                std.mem.startsWith(u8, name, "insert") or
                std.mem.eql(u8, name, "put") or
                std.mem.eql(u8, name, "putNoClobber") or
                std.mem.eql(u8, name, "set");
        }

        fn recordOutAlloc(self: *ZirCtx, pidx: u16, path: FieldPath, kind: ResKind, arena_param: ?u16) void {
            self.out_param_allocs.append(self.arena, .{
                .param_idx = pidx,
                .path = path,
                .kind = kind,
                .arena_param = arena_param,
                .is_conditional = self.effectiveGuarded(),
            }) catch {};
        }

        fn recordReturnVal(self: *ZirCtx, val: ZirVal, base_path: FieldPath, conditional: bool) void {
            if (self.unwrapValType(self.ret_ty)) |rty| {
                if (!typeCanContainPtrs(rty, self.zcu, 0)) return;
            }
            if (val.alloc_id) |aid| {
                const ao = self.allocs.items[aid];
                if (!ao.freed_on_normal and (ao.kind == .heap_alloc or ao.mutated)) {
                    const ra_idx: u32 = @intCast(self.ret_allocs.items.len);
                    const is_cond = conditional or ao.is_conditional;
                    self.ret_allocs.append(self.arena, .{
                        .path = base_path,
                        .kind = ao.kind,
                        .is_heap_ptr = ao.is_heap_ptr,
                        .arena_param = ao.arena_param,
                        .is_conditional = is_cond,
                    }) catch {};
                    for (self.heap_entries.items) |he| {
                        if (he.alloc_id == aid) {
                            const child = self.allocs.items[he.child_alloc_id];
                            if (!child.freed_on_normal) {
                                self.ret_heap_fields.append(self.arena, .{
                                    .ret_alloc_idx = ra_idx,
                                    .path = he.path,
                                    .kind = he.kind,
                                    .is_conditional = he.is_conditional or is_cond,
                                }) catch {};
                            }
                        }
                    }
                }
            }
        }

        fn setSlotField(self: *ZirCtx, slot_inst: Zir.Inst.Index, path: FieldPath, val: ZirVal) void {
            if (val.is_ret_ptr) return;
            for (self.slot_entries.items) |*se| {
                if (se.slot_inst == slot_inst and se.path.eql(path)) {
                    se.val = val;
                    return;
                }
            }
            self.slot_entries.append(self.arena, .{ .slot_inst = slot_inst, .path = path, .val = val }) catch {};
        }

        fn setRetField(self: *ZirCtx, slot_inst: Zir.Inst.Index, path: FieldPath, val: ZirVal) void {
            for (self.ret_entries.items) |*re| {
                if (re.slot_inst == slot_inst and re.path.eql(path)) {
                    re.val = val;
                    return;
                }
            }
            self.ret_entries.append(self.arena, .{ .slot_inst = slot_inst, .path = path, .val = val }) catch {};
        }

        fn markFreeTarget(self: *ZirCtx, target: ZirVal) void {
            const guarded = self.effectiveGuarded();
            if (target.param_idx) |pidx| {
                self.recordParamFree(pidx, target.path, guarded);
            }
            if (target.alloc_id) |aid| {
                if (target.path.len == 0) {
                    if (guarded) {
                        self.allocs.items[aid].freed_conditionally = true;
                    } else {
                        self.allocs.items[aid].freed_on_normal = true;
                    }
                } else {
                    for (self.heap_entries.items) |he| {
                        if (he.alloc_id == aid and he.path.overlap(target.path)) {
                            if (guarded) {
                                self.allocs.items[he.child_alloc_id].freed_conditionally = true;
                            } else {
                                self.allocs.items[he.child_alloc_id].freed_on_normal = true;
                            }
                        }
                    }
                }
            }
        }

        fn resolveNavType(self: *const ZirCtx, nav: InternPool.Nav.Index) ?Type {
            const ip = &self.zcu.intern_pool;
            const resolved = ip.getNav(nav).resolved orelse return null;
            if (resolved.value == .none) return null;
            const k = ip.indexToKey(resolved.value);
            if (k == .simple_value or k == .int or k == .func) return null;
            const val = Value.fromInterned(resolved.value);
            if (val.typeOf(self.zcu).zigTypeTag(self.zcu) == .type) {
                return val.toType();
            }
            return null;
        }

        fn resolveNavFunc(self: *const ZirCtx, nav: InternPool.Nav.Index) ?InternPool.Index {
            const ip = &self.zcu.intern_pool;
            const resolved = ip.getNav(nav).resolved orelse return null;
            if (resolved.value == .none) return null;
            if (ip.indexToKey(resolved.value) == .func) return resolved.value;
            return null;
        }

        fn bodyEndsInErrOrUnreach(self: *const ZirCtx, body: []const Zir.Inst.Index) bool {
            if (body.len == 0) return false;
            const tags = self.zir.instructions.items(.tag);
            const last = body[body.len - 1];
            return switch (tags[@backingInt(last)]) {
                .ret_err_value, .@"unreachable" => true,
                else => false,
            };
        }

        fn bodyEndsInVoidRet(self: *const ZirCtx, body: []const Zir.Inst.Index) bool {
            if (body.len == 0) return false;
            const tags = self.zir.instructions.items(.tag);
            const last = body[body.len - 1];
            return switch (tags[@backingInt(last)]) {
                .ret_node, .ret_implicit, .ret_load => true,
                else => false,
            };
        }

        fn applyNavCall(self: *ZirCtx, inst: Zir.Inst.Index, nav: InternPool.Nav.Index, args: []const ZirVal) bool {
            const ip = &self.zcu.intern_pool;
            const nav_obj = ip.getNav(nav);
            const name = nav_obj.name.toSlice(ip);
            const fqn = nav_obj.fqn.toSlice(ip);

            if (ZestCommon.isStdModNav(self.zcu, nav)) {
                if (args.len >= 1 and args[0].is_allocator_param != null) {
                    if (isStdAllocatorAllocName(name) or isStdFmtOrMemAllocFqn(fqn)) {
                        const aid = self.newAlloc(.heap_alloc, true, args[0].is_allocator_param) orelse return false;
                        return self.putVal(inst, .{ .alloc_id = aid, .is_alloc_ptr = true });
                    }
                    if (isStdAllocatorFreeName(name) and args.len >= 2) {
                        self.markFreeTarget(args[1]);
                        return true;
                    }
                }
                if (args.len >= 1 and ZestCommon.fqnMatchesPrefix(fqn, "heap.ArenaAllocator.")) {
                    if (std.mem.eql(u8, name, "deinit")) {
                        self.markFreeTarget(args[0]);
                        return true;
                    }
                    if (std.mem.eql(u8, name, "allocator")) {
                        return self.putVal(inst, .{ .is_arena_alloc = true, .is_allocator_param = args[0].param_idx });
                    }
                }
                if (ZestCommon.fqnMatchesPrefix(fqn, "array_list.Aligned(") or
                    ZestCommon.fqnMatchesPrefix(fqn, "array_list.AlignedManaged(") or
                    ZestCommon.fqnMatchesPrefix(fqn, "multi_array_list.MultiArrayList(") or
                    ZestCommon.fqnMatchesPrefix(fqn, "hash_map.HashMap(") or
                    ZestCommon.fqnMatchesPrefix(fqn, "hash_map.HashMapUnmanaged("))
                {
                    const rk: ResKind = if (ZestCommon.fqnMatchesPrefix(fqn, "multi_array_list.MultiArrayList("))
                        .multi_array_list
                    else if (ZestCommon.fqnMatchesPrefix(fqn, "hash_map."))
                        .hash_map
                    else
                        .array_list;
                    if (std.mem.eql(u8, name, "deinit") or std.mem.eql(u8, name, "clearAndFree")) {
                        if (args.len >= 1) self.markFreeTarget(args[0]);
                        return true;
                    }
                    if (std.mem.eql(u8, name, "initCapacity") or std.mem.eql(u8, name, "clone")) {
                        const ap: ?u16 = if (args.len >= 1) args[0].is_allocator_param else null;
                        const aid = self.newAlloc(rk, false, ap) orelse return false;
                        self.allocs.items[aid].mutated = true;
                        return self.putVal(inst, .{ .alloc_id = aid });
                    }
                    if (std.mem.eql(u8, name, "init")) {
                        return true;
                    }
                    if (args.len >= 1) {
                        if (args[0].param_idx) |pidx| self.recordParamMut(pidx, args[0].path);
                        if (args[0].alloc_id) |aid| self.allocs.items[aid].mutated = true;
                        self.markSlotMut(args[0]);
                        if (args.len >= 2 and isContainerElemStoreMethod(name)) {
                            for (args[1..]) |av| {
                                if (av.is_allocator_param != null) continue;
                                if (av.param_idx) |sp| self.recordParamTransfer(sp, args[0].param_idx);
                            }
                        }
                    }
                    return true;
                }
            }

            const fn_ip = self.resolveNavFunc(nav) orelse return true;
            if (self.depth >= 3 or self.visited_funcs.contains(fn_ip)) return true;

            var arg_tys: std.ArrayList(?Type) = .empty;
            for (args) |av| {
                arg_tys.append(self.arena, av.ty) catch return false;
            }
            const f_info = self.zcu.funcInfo(fn_ip);
            const fn_ty = self.zcu.intern_pool.typeOf(fn_ip);
            const sub_ret_ty: ?Type = if (!ZestCommon.isPoisonOrNone(.fromInterned(fn_ty)) and Type.fromInterned(fn_ty).zigTypeTag(self.zcu) == .@"fn")
                Type.fromInterned(fn_ty).fnReturnType(self.zcu)
            else
                null;
            const resolved = f_info.zir_body_inst.resolveFull(ip) orelse return true;
            const sub_zir = &(self.zcu.fileByIndex(resolved.file).zir orelse return true);
            const sub_sum = summarizeZirFuncBody(
                self.arena,
                self.zcu,
                sub_zir,
                resolved.inst,
                funcNamespace(self.zcu, fn_ip),
                arg_tys.items,
                sub_ret_ty,
                self.depth + 1,
                self.visited_funcs,
                fn_ip,
            ) orelse return true;

            for (sub_sum.freed_params) |fp| {
                if (fp.param_idx < args.len) {
                    var tgt = args[fp.param_idx];
                    tgt.path = tgt.path.appendPath(fp.path);
                    self.markFreeTarget(tgt);
                }
            }
            for (sub_sum.mut_params) |mp| {
                if (mp.param_idx < args.len) {
                    const a = args[mp.param_idx];
                    if (a.param_idx) |pidx| self.recordParamMut(pidx, a.path.appendPath(mp.path));
                    if (a.alloc_id) |aid| self.allocs.items[aid].mutated = true;
                    self.markSlotMut(a);
                }
            }
            for (sub_sum.transferred_params) |tp| {
                if (tp.param_idx < args.len) {
                    const a = args[tp.param_idx];
                    if (a.param_idx) |sp| {
                        const dp: ?u16 = if (tp.dst_param_idx) |didx| (if (didx < args.len) args[didx].param_idx else null) else null;
                        self.recordParamTransfer(sp, dp);
                    }
                }
            }
            for (sub_sum.out_param_allocs) |oa| {
                if (oa.param_idx < args.len) {
                    const a = args[oa.param_idx];
                    const ap: ?u16 = if (oa.arena_param) |ap_idx| (if (ap_idx < args.len) args[ap_idx].is_allocator_param else null) else null;
                    if (a.param_idx) |pidx| {
                        self.recordOutAlloc(pidx, a.path.appendPath(oa.path), oa.kind, ap);
                    }
                }
            }
            if (sub_sum.ret_allocs.len == 1 and sub_sum.ret_allocs[0].path.len == 0) {
                const ra = sub_sum.ret_allocs[0];
                const ap: ?u16 = if (ra.arena_param) |ap_idx| (if (ap_idx < args.len) args[ap_idx].is_allocator_param else null) else null;
                const aid = self.newAlloc(ra.kind, ra.is_heap_ptr, ap) orelse return false;
                self.allocs.items[aid].mutated = true;
                return self.putVal(inst, .{ .alloc_id = aid, .is_alloc_ptr = ra.is_heap_ptr, .ty = sub_ret_ty });
            } else if (sub_sum.ret_allocs.len > 0) {
                // Multi-field returned struct from nested constructor (e.g. ImageAtlas.init).
                const container_aid = self.newAlloc(.heap_alloc, false, null) orelse return false;
                for (sub_sum.ret_allocs) |ra| {
                    const ap: ?u16 = if (ra.arena_param) |ap_idx| (if (ap_idx < args.len) args[ap_idx].is_allocator_param else null) else null;
                    const child_aid = self.newAlloc(ra.kind, ra.is_heap_ptr, ap) orelse return false;
                    self.allocs.items[child_aid].mutated = true;
                    self.heap_entries.append(self.arena, .{
                        .alloc_id = container_aid,
                        .path = ra.path,
                        .child_alloc_id = child_aid,
                        .kind = ra.kind,
                        .is_conditional = ra.is_conditional,
                    }) catch {};
                }
                // Also record directly on inst via slot_entries using inst as virtual slot.
                for (sub_sum.ret_allocs) |ra| {
                    const ap: ?u16 = if (ra.arena_param) |ap_idx| (if (ap_idx < args.len) args[ap_idx].is_allocator_param else null) else null;
                    const child_aid = self.newAlloc(ra.kind, ra.is_heap_ptr, ap) orelse return false;
                    self.allocs.items[child_aid].mutated = true;
                    self.setSlotField(inst, ra.path, .{ .alloc_id = child_aid, .is_alloc_ptr = ra.is_heap_ptr });
                }
                return self.putVal(inst, .{ .ty = sub_ret_ty, .is_ret_ptr = false, .param_idx = null, .alloc_id = null });
            }
            return true;
        }

        fn resolveBaseSlot(self: *const ZirCtx, start_inst: Zir.Inst.Index) Zir.Inst.Index {
            const tags = self.zir.instructions.items(.tag);
            const datas = self.zir.instructions.items(.data);
            var cur = start_inst;
            var hops: usize = 0;
            while (hops < 16) : (hops += 1) {
                const cidx = @backingInt(cur);
                switch (tags[cidx]) {
                    .field_ptr, .struct_init_field_ptr => {
                        const fe = self.zir.extraData(Zir.Inst.Field, datas[cidx].pl_node.payload_index).data;
                        cur = fe.lhs.toIndex() orelse break;
                    },
                    .make_ptr_const, .resolve_inferred_alloc => {
                        cur = datas[cidx].un_node.operand.toIndex() orelse break;
                    },
                    .ref => {
                        cur = datas[cidx].un_tok.operand.toIndex() orelse break;
                    },
                    .as_node, .as_shift_operand => {
                        const ae = self.zir.extraData(Zir.Inst.As, datas[cidx].pl_node.payload_index).data;
                        cur = ae.operand.toIndex() orelse break;
                    },
                    .extended => switch (datas[cidx].extended.opcode) {
                        .ptr_cast_full => {
                            const be = self.zir.extraData(Zir.Inst.BinNode, datas[cidx].extended.operand).data;
                            cur = be.rhs.toIndex() orelse break;
                        },
                        .ptr_cast_no_dest => {
                            const ue = self.zir.extraData(Zir.Inst.UnNode, datas[cidx].extended.operand).data;
                            cur = ue.operand.toIndex() orelse break;
                        },
                        else => break,
                    },
                    else => break,
                }
            }
            return cur;
        }

        fn copySlotEntries(self: *ZirCtx, src_inst: Zir.Inst.Index, dst_inst: Zir.Inst.Index, prefix: FieldPath) void {
            const n = self.slot_entries.items.len;
            for (0..n) |i| {
                const se = self.slot_entries.items[i];
                if (se.slot_inst == src_inst) {
                    if (prefix.len == 0) {
                        self.setSlotField(dst_inst, se.path, se.val);
                    } else if (se.path.eql(prefix) or prefix.isStrictPrefix(se.path)) {
                        self.setSlotField(dst_inst, se.path.stripPrefix(prefix.len), se.val);
                    }
                }
            }
        }

        fn resolveAnonIntoSlot(
            self: *ZirCtx,
            slot_inst: Zir.Inst.Index,
            base_path: FieldPath,
            val_ref: Zir.Inst.Ref,
            target_ty: ?Type,
            depth: u8,
        ) void {
            if (depth >= 8) return;
            const src_inst = val_ref.toIndex() orelse return;
            const sty = self.unwrapValType(target_ty);
            const n_anon = self.anon_fields.items.len;
            var matched_any = false;
            if (sty) |st| {
                for (0..n_anon) |i| {
                    const af = self.anon_fields.items[i];
                    if (af.anon_inst != src_inst) continue;
                    matched_any = true;
                    if (self.resolveStructField(st, af.fname)) |finfo| {
                        const fpath = base_path.push(finfo.idx);
                        self.setSlotField(slot_inst, fpath, af.init_val);
                        self.resolveAnonIntoSlot(slot_inst, fpath, af.init_ref, finfo.ty, depth + 1);
                    }
                }
            }
            if (!matched_any) {
                const n_entries = self.slot_entries.items.len;
                for (0..n_entries) |i| {
                    const se = self.slot_entries.items[i];
                    if (se.slot_inst == src_inst) {
                        self.setSlotField(slot_inst, base_path.appendPath(se.path), se.val);
                    }
                }
            }
        }

        fn recordReturnAnonFromRef(
            self: *ZirCtx,
            val_ref: Zir.Inst.Ref,
            base_path: FieldPath,
            target_ty: ?Type,
            conditional: bool,
            depth: u8,
        ) bool {
            if (depth >= 8) return false;
            const src_inst = val_ref.toIndex() orelse return false;
            const sty = self.unwrapValType(target_ty) orelse return false;
            const n_anon = self.anon_fields.items.len;
            var matched_any = false;
            for (0..n_anon) |i| {
                const af = self.anon_fields.items[i];
                if (af.anon_inst != src_inst) continue;
                matched_any = true;
                if (self.resolveStructField(sty, af.fname)) |finfo| {
                    const fpath = base_path.push(finfo.idx);
                    self.recordReturnVal(af.init_val, fpath, conditional);
                    if (!self.recordReturnAnonFromRef(af.init_ref, fpath, finfo.ty, conditional, depth + 1)) {
                        if (af.init_ref.toIndex()) |ri| {
                            for (self.slot_entries.items) |se| {
                                if (se.slot_inst == ri) {
                                    self.recordReturnVal(se.val, fpath.appendPath(se.path), conditional);
                                }
                            }
                        }
                    }
                }
            }
            return matched_any;
        }

        fn isPopErrTraceZirCondBr(self: *const ZirCtx, cond_ref: Zir.Inst.Ref, then_body: []const Zir.Inst.Index, else_body: []const Zir.Inst.Index) bool {
            const cond_inst = cond_ref.toIndex() orelse return false;
            const tags = self.zir.instructions.items(.tag);
            if (tags[@backingInt(cond_inst)] != .ret_is_non_err) return false;
            return self.bodyEndsInVoidRet(then_body) and (self.bodyEndsInVoidRet(else_body) or self.bodyEndsInErrOrUnreach(else_body));
        }

        fn walkArgBody(self: *ZirCtx, body: []const Zir.Inst.Index) ?ZirVal {
            if (!self.walkBody(body)) return null;
            if (body.len == 0) return .{};
            const last = body[body.len - 1];
            const tags = self.zir.instructions.items(.tag);
            const datas = self.zir.instructions.items(.data);
            if (tags[@backingInt(last)] == .break_inline or tags[@backingInt(last)] == .@"break") {
                return self.getVal(datas[@backingInt(last)].@"break".operand);
            }
            return self.getVal(last.toRef());
        }

        fn walkBody(self: *ZirCtx, body: []const Zir.Inst.Index) bool {
            const tags = self.zir.instructions.items(.tag);
            const datas = self.zir.instructions.items(.data);
            for (body) |inst| {
                const idx = @backingInt(inst);
                const tag = tags[idx];
                const data = datas[idx];
                switch (tag) {
                    .dbg_stmt,
                    .dbg_var_ptr,
                    .dbg_var_val,
                    .save_err_ret_index,
                    .restore_err_ret_index_unconditional,
                    .restore_err_ret_index_fn_entry,
                    .check_comptime_control_flow,
                    .repeat,
                    .repeat_inline,
                    .ret_err_value,
                    .@"unreachable",
                    .ret_type,
                    => {},

                    .ret_ptr => {
                        const rty = self.unwrapValType(self.ret_ty);
                        _ = self.putVal(inst, .{ .ty = rty, .is_ret_ptr = true });
                    },

                    .decl_val, .decl_ref => {
                        const str_idx = data.str_tok.start;
                        const name = self.zir.nullTerminatedString(str_idx);
                        if (self.cur_ns) |ns| {
                            if (lookupNavInNamespaceChain(self.zcu, ns, name)) |nav| {
                                _ = self.putVal(inst, .{
                                    .nav = nav,
                                    .ns_ty = self.resolveNavType(nav),
                                });
                            }
                        }
                    },

                    .extended => switch (data.extended.opcode) {
                        .this => {
                            if (self.cur_ns) |ns| {
                                const nty: ?Type = blk: {
                                    const ip = &self.zcu.intern_pool;
                                    const owner_ty = self.zcu.namespacePtr(ns).owner_type;
                                    _ = ip;
                                    break :blk if (owner_ty != .none) Type.fromInterned(owner_ty) else null;
                                };
                                _ = self.putVal(inst, .{ .ns_ty = nty });
                            }
                        },
                        .ptr_cast_full => {
                            const extra = self.zir.extraData(Zir.Inst.BinNode, data.extended.operand).data;
                            _ = self.putVal(inst, self.getVal(extra.rhs));
                        },
                        .ptr_cast_no_dest => {
                            const extra = self.zir.extraData(Zir.Inst.UnNode, data.extended.operand).data;
                            _ = self.putVal(inst, self.getVal(extra.operand));
                        },
                        else => {},
                    },

                    .as_node, .as_shift_operand => {
                        const extra = self.zir.extraData(Zir.Inst.As, data.pl_node.payload_index).data;
                        _ = self.putVal(inst, self.getVal(extra.operand));
                    },

                    .alloc, .alloc_mut => {
                        const tv = self.getVal(data.un_node.operand);
                        _ = self.putVal(inst, .{ .ty = tv.ns_ty orelse tv.ty, .slot_inst = inst });
                    },

                    .alloc_inferred, .alloc_inferred_mut => {
                        _ = self.putVal(inst, .{ .slot_inst = inst });
                    },

                    .resolve_inferred_alloc, .make_ptr_const => {
                        _ = self.putVal(inst, self.getVal(data.un_node.operand));
                        if (data.un_node.operand.toIndex()) |op_inst| {
                            self.copySlotEntries(op_inst, inst, .{});
                        }
                    },

                    .bool_not => {
                        const op_v = self.getVal(data.un_node.operand);
                        if (op_v.is_comptime_param) {
                            _ = self.putVal(inst, .{ .is_comptime_param = true });
                        }
                    },

                    .cmp_eq, .cmp_neq, .cmp_lt, .cmp_lte, .cmp_gt, .cmp_gte => {
                        const extra = self.zir.extraData(Zir.Inst.Bin, data.pl_node.payload_index).data;
                        const lv = self.getVal(extra.lhs);
                        const rv = self.getVal(extra.rhs);
                        var out: ZirVal = .{};
                        var any = false;
                        if (lv.is_comptime_param or rv.is_comptime_param) {
                            out.is_comptime_param = true;
                            any = true;
                        }
                        if (tag == .cmp_gt or tag == .cmp_neq) {
                            if (lv.param_idx == 0 and lv.path.len > 0 and (extra.rhs == .zero or extra.rhs == .null_value)) {
                                out.self_field_guard_param = 0;
                                out.self_field_guard_path = lv.path;
                                any = true;
                            } else if (rv.param_idx == 0 and rv.path.len > 0 and (extra.lhs == .zero or extra.lhs == .null_value)) {
                                out.self_field_guard_param = 0;
                                out.self_field_guard_path = rv.path;
                                any = true;
                            }
                        }
                        if (any) _ = self.putVal(inst, out);
                    },

                    .indexable_ptr_len => {
                        _ = self.putVal(inst, self.getVal(data.un_node.operand));
                    },

                    .is_non_null, .is_non_null_ptr => {
                        const op_v = self.getVal(data.un_node.operand);
                        if (op_v.param_idx == 0 and op_v.path.len > 0) {
                            var out = op_v;
                            out.self_field_guard_param = 0;
                            out.self_field_guard_path = op_v.path;
                            _ = self.putVal(inst, out);
                        }
                    },

                    .validate_const,
                    .opt_eu_base_ptr_init,
                    .ensure_result_used,
                    .ensure_result_non_error,
                    .ensure_err_union_payload_void,
                    .optional_payload_safe,
                    .optional_payload_unsafe,
                    .optional_payload_safe_ptr,
                    .optional_payload_unsafe_ptr,
                    .err_union_payload_unsafe,
                    .err_union_payload_unsafe_ptr,
                    => {
                        _ = self.putVal(inst, self.getVal(data.un_node.operand));
                    },

                    .ref => {
                        const op_v = self.getVal(data.un_tok.operand);
                        _ = self.putVal(inst, op_v);
                    },

                    .load => {
                        const ptr_v = self.getVal(data.un_node.operand);
                        if (ptr_v.is_ret_ptr) {
                            var lv = ptr_v;
                            lv.is_ret_ptr = false;
                            _ = self.putVal(inst, lv);
                        } else if (ptr_v.param_idx != null and ptr_v.is_param_ptr) {
                            var lv = ptr_v;
                            lv.is_param_ptr = false;
                            if (lv.ty) |t| {
                                if (self.unwrapValType(t)) |u| {
                                    if (u.zigTypeTag(self.zcu) == .pointer and u.ptrSize(self.zcu) == .one) {
                                        lv.ty = u.childType(self.zcu);
                                    }
                                }
                            }
                            if (lv.path.len == 0) {
                                if (self.unwrapValType(lv.ty)) |lt| {
                                    if (isMemAllocatorType(lt, self.zcu)) {
                                        lv.is_allocator_param = ptr_v.param_idx;
                                    }
                                }
                            }
                            _ = self.putVal(inst, lv);
                        } else if (data.un_node.operand.toIndex()) |slot_inst| {
                            // Loading from local slot: check slot_entries.
                            const base_slot = self.resolveBaseSlot(slot_inst);
                            var found_exact: ?ZirVal = null;
                            for (self.slot_entries.items) |se| {
                                if (se.slot_inst == base_slot and se.path.eql(ptr_v.path)) {
                                    found_exact = se.val;
                                    break;
                                }
                            }
                            if (found_exact) |fv| {
                                var out_v = fv;
                                if (ptr_v.path.len == 0 and out_v.slot_inst == null) out_v.slot_inst = base_slot;
                                _ = self.putVal(inst, out_v);
                                if (fv.alloc_id == null) {
                                    self.copySlotEntries(base_slot, inst, ptr_v.path);
                                }
                            } else {
                                var out_v = ptr_v;
                                if (ptr_v.path.len == 0 and out_v.slot_inst == null) out_v.slot_inst = base_slot;
                                _ = self.putVal(inst, out_v);
                                self.copySlotEntries(base_slot, inst, ptr_v.path);
                            }
                        }
                    },

                    .field_ptr, .field_ptr_load, .struct_init_field_ptr => {
                        const extra = self.zir.extraData(Zir.Inst.Field, data.pl_node.payload_index).data;
                        const fname = self.zir.nullTerminatedString(extra.field_name_start);
                        const lhs_v = self.getVal(extra.lhs);
                        if (lhs_v.ty == null and lhs_v.ns_ty != null) {
                            if (lookupNavInType(self.zcu, lhs_v.ns_ty.?, fname)) |nav| {
                                _ = self.putVal(inst, .{
                                    .nav = nav,
                                    .ns_ty = self.resolveNavType(nav),
                                });
                                continue;
                            }
                        }
                        var next = lhs_v;
                        if (lhs_v.ty) |lty| {
                            if (self.resolveStructField(lty, fname)) |finfo| {
                                next.path = lhs_v.path.push(finfo.idx);
                                next.ty = finfo.ty;
                                if (self.unwrapValType(finfo.ty)) |ft| {
                                    if (ft.zigTypeTag(self.zcu) == .bool and lhs_v.param_idx != null) {
                                        next.is_bool_guard_flag = true;
                                        next.bool_guard_param = lhs_v.param_idx;
                                        next.bool_guard_path = next.path;
                                    }
                                    if (isMemAllocatorType(ft, self.zcu) and lhs_v.param_idx != null) {
                                        next.is_allocator_param = lhs_v.param_idx;
                                    }
                                }
                            }
                        }
                        if (tag == .field_ptr_load) {
                            if (extra.lhs.toIndex()) |slot_inst| {
                                const base_slot = self.resolveBaseSlot(slot_inst);
                                for (self.slot_entries.items) |se| {
                                    if (se.slot_inst == base_slot and se.path.eql(next.path)) {
                                        next = se.val;
                                        break;
                                    }
                                }
                            }
                            next.is_param_ptr = false;
                        }
                        _ = self.putVal(inst, next);
                    },

                    .store_node, .store_to_inferred_ptr => {
                        const extra = self.zir.extraData(Zir.Inst.Bin, data.pl_node.payload_index).data;
                        const lhs_v = self.getVal(extra.lhs);
                        const rhs_v = self.getVal(extra.rhs);
                        if (lhs_v.is_ret_ptr) {
                            if (extra.lhs.toIndex()) |ri| {
                                self.setRetField(ri, lhs_v.path, rhs_v);
                            }
                            if (rhs_v.alloc_id != null) {
                                self.recordReturnVal(rhs_v, lhs_v.path, self.effectiveGuarded());
                            }
                            if (!self.recordReturnAnonFromRef(extra.rhs, lhs_v.path, lhs_v.ty, self.effectiveGuarded(), 0)) {
                                if (extra.rhs.toIndex()) |rhs_inst| {
                                    for (self.slot_entries.items) |se| {
                                        if (se.slot_inst == rhs_inst) {
                                            self.recordReturnVal(se.val, lhs_v.path.appendPath(se.path), self.effectiveGuarded());
                                        }
                                    }
                                }
                            }
                        } else if (lhs_v.param_idx) |pidx| {
                            if (pidx == 0 and !self.in_guarded_branch and extra.rhs == .bool_true) {
                                if (self.candidate_guard_path) |cgp| {
                                    if (cgp.eql(lhs_v.path)) self.wrote_guard_flag = true;
                                }
                            }
                            const is_mut_slot = if (rhs_v.slot_inst) |rsi| self.mut_slots.contains(rsi) else if (extra.rhs.toIndex()) |ri| self.mut_slots.contains(self.resolveBaseSlot(ri)) else false;
                            if (rhs_v.alloc_id) |aid| {
                                const ao = self.allocs.items[aid];
                                if (!ao.freed_on_normal) {
                                    var replaced_freed = false;
                                    for (self.freed_params.items, 0..) |fp, fpi| {
                                        if (fp.param_idx == pidx and fp.path.eql(lhs_v.path)) {
                                            _ = self.freed_params.orderedRemove(fpi);
                                            replaced_freed = true;
                                            break;
                                        }
                                    }
                                    if (!replaced_freed) {
                                        self.recordOutAlloc(pidx, lhs_v.path, ao.kind, ao.arena_param);
                                    }
                                    self.allocs.items[aid].freed_on_normal = true;
                                }
                            } else if (is_mut_slot) {
                                for (self.freed_params.items, 0..) |fp, fpi| {
                                    if (fp.param_idx == pidx and fp.path.eql(lhs_v.path)) {
                                        _ = self.freed_params.orderedRemove(fpi);
                                        break;
                                    }
                                }
                            } else if (rhs_v.param_idx) |sp| {
                                if (sp != pidx) self.recordParamTransfer(sp, pidx);
                            }
                            if (extra.rhs.toIndex()) |rhs_inst| {
                                for (self.slot_entries.items) |se| {
                                    if (se.slot_inst == rhs_inst) {
                                        if (se.val.param_idx) |sp| {
                                            if (sp != pidx) self.recordParamTransfer(sp, pidx);
                                        }
                                    }
                                }
                            }
                        } else if (lhs_v.alloc_id) |aid| {
                            if (rhs_v.alloc_id) |child_aid| {
                                const cao = self.allocs.items[child_aid];
                                self.heap_entries.append(self.arena, .{
                                    .alloc_id = aid,
                                    .path = lhs_v.path,
                                    .child_alloc_id = child_aid,
                                    .kind = cao.kind,
                                    .is_conditional = self.effectiveGuarded(),
                                }) catch {};
                            }
                        } else if (extra.lhs.toIndex()) |slot_inst| {
                            const base_slot = self.resolveBaseSlot(slot_inst);
                            const base_path = lhs_v.path;
                            if (base_path.len == 0 and base_slot == slot_inst and lhs_v.ty == null and rhs_v.ty != null) {
                                var updated = lhs_v;
                                updated.ty = rhs_v.ty;
                                updated.slot_inst = base_slot;
                                _ = self.putVal(base_slot, updated);
                            }
                            if (rhs_v.alloc_id != null) {
                                self.mut_slots.put(self.arena, base_slot, {}) catch {};
                            }
                            self.setSlotField(base_slot, base_path, rhs_v);
                            self.resolveAnonIntoSlot(base_slot, base_path, extra.rhs, lhs_v.ty, 0);
                        }
                    },

                    .struct_init, .struct_init_ref => {
                        const extra = self.zir.extraData(Zir.Inst.StructInit, data.pl_node.payload_index);
                        const items: []const Zir.Inst.StructInit.Item = @ptrCast(self.zir.extra[extra.end..][0 .. extra.data.fields_len * 2]);
                        var sty: ?Type = null;
                        for (items) |item| {
                            if (tags[@backingInt(item.field_type)] != .struct_init_field_type) continue;
                            const ft = self.zir.extraData(Zir.Inst.FieldType, datas[@backingInt(item.field_type)].pl_node.payload_index).data;
                            const item_sty = self.getVal(ft.container_type).ns_ty orelse self.unwrapValType(self.ret_ty);
                            if (sty == null) sty = item_sty;
                            const iv = self.getVal(item.init);
                            const fname = self.zir.nullTerminatedString(ft.name_start);
                            if (self.resolveStructField(item_sty, fname)) |finfo| {
                                const fpath = (FieldPath{}).push(finfo.idx);
                                self.setSlotField(inst, fpath, iv);
                                self.resolveAnonIntoSlot(inst, fpath, item.init, finfo.ty, 0);
                            }
                        }
                        _ = self.putVal(inst, .{ .ty = sty orelse self.unwrapValType(self.ret_ty) });
                    },

                    .struct_init_anon => {
                        const extra = self.zir.extraData(Zir.Inst.StructInitAnon, data.pl_node.payload_index);
                        const items: []const Zir.Inst.StructInitAnon.Item = @ptrCast(self.zir.extra[extra.end..][0 .. extra.data.fields_len * 2]);
                        const sty = self.unwrapValType(self.ret_ty);
                        for (items) |item| {
                            const iv = self.getVal(item.init);
                            const fname = self.zir.nullTerminatedString(item.field_name);
                            self.anon_fields.append(self.arena, .{
                                .anon_inst = inst,
                                .fname = fname,
                                .init_ref = item.init,
                                .init_val = iv,
                            }) catch {};
                            if (self.resolveStructField(sty, fname)) |finfo| {
                                const fpath = (FieldPath{}).push(finfo.idx);
                                self.setSlotField(inst, fpath, iv);
                                self.resolveAnonIntoSlot(inst, fpath, item.init, finfo.ty, 0);
                            }
                        }
                        _ = self.putVal(inst, .{ .ty = sty });
                    },

                    .field_call => {
                        const extra = self.zir.extraData(Zir.Inst.FieldCall, data.pl_node.payload_index);
                        const args_len = extra.data.flags.args_len;
                        const args_body: []const Zir.Inst.Index = @ptrCast(self.zir.extra[extra.end..]);
                        var arg_vals: std.ArrayList(ZirVal) = .empty;
                        const obj_v = self.getVal(extra.data.obj_ptr);
                        const mname = self.zir.nullTerminatedString(extra.data.field_name_start);

                        var is_static_ns_call = false;
                        var target_nav: ?InternPool.Nav.Index = null;
                        if (obj_v.ns_ty) |nty| {
                            is_static_ns_call = true;
                            target_nav = lookupNavInType(self.zcu, nty, mname);
                        } else if (obj_v.ty) |oty| {
                            if (self.unwrapValType(oty)) |u| {
                                const elem_ty = if (u.zigTypeTag(self.zcu) == .pointer) u.childType(self.zcu) else u;
                                target_nav = lookupNavInType(self.zcu, elem_ty, mname);
                            }
                        }

                        if (!is_static_ns_call) {
                            arg_vals.append(self.arena, obj_v) catch return false;
                        }
                        var arg_start: u32 = args_len;
                        for (0..args_len) |ai| {
                            const arg_end: u32 = @backingInt(args_body[ai]);
                            const arg_body = args_body[arg_start..arg_end];
                            const av = self.walkArgBody(arg_body) orelse return false;
                            arg_vals.append(self.arena, av) catch return false;
                            arg_start = arg_end;
                        }

                        if (obj_v.is_allocator_param != null) {
                            if (isStdAllocatorAllocName(mname)) {
                                const aid = self.newAlloc(.heap_alloc, true, obj_v.is_allocator_param) orelse return false;
                                _ = self.putVal(inst, .{ .alloc_id = aid, .is_alloc_ptr = true });
                            } else if (isStdAllocatorFreeName(mname) and arg_vals.items.len >= 2) {
                                self.markFreeTarget(arg_vals.items[1]);
                            }
                        } else if (target_nav) |tnav| {
                            _ = self.applyNavCall(inst, tnav, arg_vals.items);
                        } else if (obj_v.slot_inst != null and (std.mem.startsWith(u8, mname, "ensure") or isContainerElemStoreMethod(mname))) {
                            self.markSlotMut(obj_v);
                        } else if (obj_v.param_idx) |pidx| {
                            // Heuristic for std container methods if ty wasn't resolved.
                            if (std.mem.eql(u8, mname, "deinit") or std.mem.eql(u8, mname, "clearAndFree")) {
                                self.recordParamFree(pidx, obj_v.path, self.effectiveGuarded());
                            } else if (std.mem.eql(u8, mname, "append") or std.mem.eql(u8, mname, "put") or std.mem.eql(u8, mname, "ensureTotalCapacity") or isContainerElemStoreMethod(mname)) {
                                self.recordParamMut(pidx, obj_v.path);
                                if (isContainerElemStoreMethod(mname) and arg_vals.items.len >= 2) {
                                    for (arg_vals.items[1..]) |av| {
                                        if (av.is_allocator_param != null) continue;
                                        if (av.param_idx) |sp| {
                                            if (sp != pidx) self.recordParamTransfer(sp, pidx);
                                        }
                                    }
                                }
                            }
                        }
                    },

                    .call => {
                        const extra = self.zir.extraData(Zir.Inst.Call, data.pl_node.payload_index);
                        const callee_v = self.getVal(extra.data.callee);
                        const args_len = extra.data.flags.args_len;
                        const args_body: []const Zir.Inst.Index = @ptrCast(self.zir.extra[extra.end..]);
                        var arg_vals: std.ArrayList(ZirVal) = .empty;
                        var arg_start: u32 = args_len;
                        for (0..args_len) |ai| {
                            const arg_end: u32 = @backingInt(args_body[ai]);
                            const arg_body = args_body[arg_start..arg_end];
                            const av = self.walkArgBody(arg_body) orelse return false;
                            arg_vals.append(self.arena, av) catch return false;
                            arg_start = arg_end;
                        }
                        if (callee_v.nav) |cnav| {
                            _ = self.applyNavCall(inst, cnav, arg_vals.items);
                        }
                    },

                    .@"defer" => {
                        const df = data.@"defer";
                        const defer_body = self.zir.bodySlice(df.index, df.len);
                        _ = self.walkBody(defer_body);
                    },

                    .block, .block_inline, .loop => {
                        const extra = self.zir.extraData(Zir.Inst.Block, data.pl_node.payload_index);
                        const sub_body = self.zir.bodySlice(extra.end, extra.data.body_len);
                        _ = self.walkBody(sub_body);
                    },

                    .@"break", .break_inline => {
                        const extra = self.zir.extraData(Zir.Inst.Break, data.@"break".payload_index).data;
                        const op_v = self.getVal(data.@"break".operand);
                        if (self.vals.get(extra.block_inst)) |prev_v| {
                            if (prev_v.alloc_id != null and op_v.alloc_id == null) {
                                self.allocs.items[prev_v.alloc_id.?].is_conditional = true;
                            } else if (op_v.alloc_id != null and prev_v.alloc_id == null) {
                                const nv = op_v;
                                self.allocs.items[nv.alloc_id.?].is_conditional = true;
                                _ = self.putVal(extra.block_inst, nv);
                            } else {
                                _ = self.putVal(extra.block_inst, op_v);
                            }
                        } else {
                            _ = self.putVal(extra.block_inst, op_v);
                        }
                    },

                    .condbr, .condbr_inline => {
                        const extra = self.zir.extraData(Zir.Inst.CondBr, data.pl_node.payload_index);
                        const then_body = self.zir.bodySlice(extra.end, extra.data.then_body_len);
                        const else_body = self.zir.bodySlice(extra.end + then_body.len, extra.data.else_body_len);
                        if (self.isPopErrTraceZirCondBr(extra.data.condition, then_body, else_body)) {
                            _ = self.walkBody(then_body);
                            continue;
                        }
                        const cond_v = self.getVal(extra.data.condition);
                        if (!self.effectiveGuarded() and cond_v.is_bool_guard_flag and cond_v.bool_guard_param == 0 and self.bodyEndsInVoidRet(then_body) and !self.saw_ret_normal) {
                            self.candidate_guard_path = cond_v.bool_guard_path;
                        }
                        const then_exits_normal = self.bodyEndsInVoidRet(then_body);
                        const else_exits_normal = self.bodyEndsInVoidRet(else_body);
                        const saved_guarded = self.in_guarded_branch;
                        const saved_comptime = self.in_comptime_branch;
                        const saved_udf = self.unconditional_deinit_field;
                        self.in_guarded_branch = true;
                        if (cond_v.is_comptime_param) self.in_comptime_branch = true;
                        if (self.is_deinit_fn and !saved_guarded and !self.after_early_return and
                            cond_v.self_field_guard_param == 0 and self.isEmptyVoidBody(else_body))
                        {
                            self.unconditional_deinit_field = cond_v.self_field_guard_path;
                        }
                        if (!self.bodyEndsInErrOrUnreach(then_body)) {
                            _ = self.walkBody(then_body);
                        }
                        self.unconditional_deinit_field = saved_udf;
                        if (!self.bodyEndsInErrOrUnreach(else_body)) {
                            _ = self.walkBody(else_body);
                        }
                        self.in_guarded_branch = saved_guarded;
                        self.in_comptime_branch = saved_comptime;
                        if (then_exits_normal != else_exits_normal) {
                            self.after_early_return = true;
                        }
                    },

                    .@"try", .try_ptr => {
                        const extra = self.zir.extraData(Zir.Inst.Try, data.pl_node.payload_index);
                        _ = self.putVal(inst, self.getVal(extra.data.operand));
                        if (extra.data.operand.toIndex()) |op_inst| {
                            self.copySlotEntries(op_inst, inst, .{});
                        }
                        // Skip err_body on normal return path (errdefer cleanup only runs on error).
                    },

                    .switch_block, .switch_block_ref, .switch_block_err_union => {
                        const sw = self.zir.getSwitchBlock(inst);
                        const cond_v = self.getVal(sw.main_operand);
                        const saved_guarded = self.in_guarded_branch;
                        const saved_comptime = self.in_comptime_branch;
                        self.in_guarded_branch = true;
                        if (cond_v.is_comptime_param) self.in_comptime_branch = true;
                        if (sw.non_err_case) |ne| {
                            if (!self.bodyEndsInErrOrUnreach(ne.body)) _ = self.walkBody(ne.body);
                        }
                        if (sw.else_case) |ec| {
                            if (!self.bodyEndsInErrOrUnreach(ec.body)) _ = self.walkBody(ec.body);
                        }
                        var extra_index = sw.end;
                        var it = sw.iterateCases();
                        while (it.next()) |c| {
                            const prong_body = self.zir.bodySlice(extra_index, c.prong_info.body_len);
                            extra_index += prong_body.len;
                            for (c.item_infos) |ii| {
                                if (ii.kind == .body_len) extra_index += ii.data;
                            }
                            for (c.range_infos) |ri| {
                                if (ri[0].kind == .body_len) extra_index += ri[0].data;
                                if (ri[1].kind == .body_len) extra_index += ri[1].data;
                            }
                            if (!self.bodyEndsInErrOrUnreach(prong_body)) _ = self.walkBody(prong_body);
                        }
                        self.in_guarded_branch = saved_guarded;
                        self.in_comptime_branch = saved_comptime;
                    },

                    .ret_node => {
                        self.saw_ret_normal = true;
                        const rv = self.getVal(data.un_node.operand);
                        self.recordReturnVal(rv, .{}, self.effectiveGuarded());
                        if (!self.recordReturnAnonFromRef(data.un_node.operand, .{}, self.ret_ty, self.effectiveGuarded(), 0)) {
                            if (data.un_node.operand.toIndex()) |ri| {
                                for (self.slot_entries.items) |se| {
                                    if (se.slot_inst == ri) {
                                        self.recordReturnVal(se.val, se.path, self.effectiveGuarded());
                                    }
                                }
                            }
                        }
                    },

                    .ret_implicit => {
                        self.saw_ret_normal = true;
                        const rv = self.getVal(data.un_tok.operand);
                        self.recordReturnVal(rv, .{}, self.effectiveGuarded());
                        if (!self.recordReturnAnonFromRef(data.un_tok.operand, .{}, self.ret_ty, self.effectiveGuarded(), 0)) {
                            if (data.un_tok.operand.toIndex()) |ri| {
                                for (self.slot_entries.items) |se| {
                                    if (se.slot_inst == ri) {
                                        self.recordReturnVal(se.val, se.path, self.effectiveGuarded());
                                    }
                                }
                            }
                        }
                    },

                    .ret_load => {
                        self.saw_ret_normal = true;
                        const rv = self.getVal(data.un_node.operand);
                        self.recordReturnVal(rv, .{}, self.effectiveGuarded());
                        if (!self.recordReturnAnonFromRef(data.un_node.operand, .{}, self.ret_ty, self.effectiveGuarded(), 0)) {
                            if (data.un_node.operand.toIndex()) |ri| {
                                const base_ri = self.resolveBaseSlot(ri);
                                for (self.slot_entries.items) |se| {
                                    if (se.slot_inst == base_ri) {
                                        self.recordReturnVal(se.val, se.path, self.effectiveGuarded());
                                    }
                                }
                            }
                        }
                    },

                    else => {},
                }
            }
            return true;
        }
    };

    fn summarizeZirFuncBody(
        arena: Allocator,
        zcu: *Zcu,
        zir: *const Zir,
        fn_inst: Zir.Inst.Index,
        cur_ns: ?Zcu.Namespace.Index,
        param_tys: []const ?Type,
        ret_ty: ?Type,
        depth: u8,
        visited_funcs: *std.AutoHashMapUnmanaged(InternPool.Index, void),
        func_ip: InternPool.Index,
    ) ?ZirCalleeSummary {
        if (depth >= 4) return null;
        if (visited_funcs.contains(func_ip)) return null;
        visited_funcs.put(arena, func_ip, {}) catch return null;
        defer _ = visited_funcs.remove(func_ip);

        const fn_zir_info = zir.getFnInfo(fn_inst);
        const tags = zir.instructions.items(.tag);
        const fn_name = zcu.intern_pool.getNav(zcu.funcInfo(func_ip).owner_nav).name.toSlice(&zcu.intern_pool);
        var ctx: ZirCtx = .{
            .arena = arena,
            .zcu = zcu,
            .zir = zir,
            .cur_ns = cur_ns,
            .ret_ty = ret_ty,
            .param_tys = param_tys,
            .depth = depth,
            .is_deinit_fn = std.mem.eql(u8, fn_name, "deinit") or std.mem.startsWith(u8, fn_name, "deinit_"),
            .visited_funcs = visited_funcs,
        };
        var pidx: u16 = 0;
        for (fn_zir_info.param_body) |pinst| {
            switch (tags[@backingInt(pinst)]) {
                .param, .param_anytype => {
                    const pty: ?Type = if (pidx < param_tys.len) param_tys[pidx] else null;
                    const u: ?Type = if (pty) |t| unwrapOptAndErr(t, zcu) else null;
                    const is_alloc = if (u) |ut| !ZestCommon.isPoisonOrNone(ut) and isMemAllocatorType(ut, zcu) else false;
                    const is_ptr = if (u) |ut| !ZestCommon.isPoisonOrNone(ut) and ut.zigTypeTag(zcu) == .pointer else false;
                    _ = ctx.putVal(pinst, .{
                        .ty = pty,
                        .param_idx = pidx,
                        .is_param_ptr = is_ptr,
                        .is_allocator_param = if (is_alloc) pidx else null,
                    });
                    pidx += 1;
                },
                .param_comptime, .param_anytype_comptime => {
                    _ = ctx.putVal(pinst, .{ .is_comptime_param = true });
                },
                else => {},
            }
        }
        _ = ctx.walkBody(fn_zir_info.body);
        var has_p0_free = false;
        for (ctx.freed_params.items) |fp| {
            if (fp.param_idx == 0) {
                has_p0_free = true;
                break;
            }
        }
        return .{
            .freed_params = ctx.freed_params.items,
            .mut_params = ctx.mut_params.items,
            .transferred_params = ctx.transferred_params.items,
            .out_param_allocs = ctx.out_param_allocs.items,
            .ret_allocs = ctx.ret_allocs.items,
            .ret_heap_fields = ctx.ret_heap_fields.items,
            .is_idempotent_deinit = ctx.wrote_guard_flag and has_p0_free,
        };
    }

    fn getOrSummarizeCallee(
        self: *Checker,
        callee: Air.Inst.Ref,
        args: []const Air.Inst.Ref,
        ret_ty: Type,
    ) ?ZirCalleeSummary {
        const ip = &self.zcu.intern_pool;
        const callee_ip = callee.toInterned() orelse return null;
        const func_index: InternPool.Index = switch (ip.indexToKey(callee_ip)) {
            .func => callee_ip,
            else => blk: {
                const nav = Value.fromInterned(callee_ip).pointerNav(self.zcu) orelse
                    (resolveCalleeNav(self.zcu, callee) orelse return null);
                const resolved = ip.getNav(nav).resolved orelse return null;
                if (resolved.value == .none or ip.indexToKey(resolved.value) != .func) return null;
                break :blk resolved.value;
            },
        };
        if (self.zir_summaries.get(func_index)) |cached| return cached;

        const f_info = self.zcu.funcInfo(func_index);
        const resolved = f_info.zir_body_inst.resolveFull(ip) orelse {
            self.zir_summaries.put(self.arena, func_index, null) catch {};
            return null;
        };
        const file = self.zcu.fileByIndex(resolved.file);
        const zir = &(file.zir orelse {
            self.zir_summaries.put(self.arena, func_index, null) catch {};
            return null;
        });
        var arg_tys: std.ArrayList(?Type) = .empty;
        for (args) |a| {
            arg_tys.append(self.arena, self.air.typeOf(a, ip)) catch return null;
        }
        var visited: std.AutoHashMapUnmanaged(InternPool.Index, void) = .empty;
        const sum = summarizeZirFuncBody(
            self.arena,
            self.zcu,
            zir,
            resolved.inst,
            funcNamespace(self.zcu, func_index),
            arg_tys.items,
            ret_ty,
            0,
            &visited,
            func_index,
        );
        self.zir_summaries.put(self.arena, func_index, sum) catch {};
        return sum;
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
        .enclosing_is_zest = is_zest,
    };

    try checker.runPrePass();
    var state = try checker.initState();
    _ = try checker.analyzeBody(air.getMainBody(), &state, true);
}
