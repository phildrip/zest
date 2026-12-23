//! AIR-level small function inlining and inline cache management for ZestOpt.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const Air = @import("../Air.zig");
const InternPool = @import("../InternPool.zig");
const Type = @import("../Type.zig");
const Value = @import("../Value.zig");
const Zcu = @import("../Zcu.zig");
const air_walk = @import("air_walk.zig");
const fold = @import("fold.zig");

// ============================================================================
// AIR-Level Small Function Inlining
// ============================================================================

const MAX_TINY_INLINE_INSTS: usize = 32;
const MAX_INLINE_INSTS: usize = 96;
const MAX_LOOP_ERR_INLINE_INSTS: usize = 128;
const MAX_LOOP_INLINE_INSTS: usize = 240;
const MAX_CONST_ARG_INLINE_INSTS: usize = 768;
const MAX_SAFE_CONST_ARG_HOT_INSTS: usize = 1280;
const MAX_RAW_CONST_ARG_INSTS: usize = 2400;
const MAX_INLINE_DEPTH: usize = 12;
const MAX_TINY_LEAF_EXTRA_DEPTH: usize = 4;
const MAX_INLINE_GROWTH: usize = 5120;
const MAX_TINY_GROWTH: usize = 1024;
const MAX_TRIVIAL_LEAF_INSTS: usize = 16;
const MAX_TRIVIAL_LEAF_INLINES: usize = 512;
const MAX_PREPARE_DEPTH: u32 = 14;

threadlocal var prepare_depth: u32 = 0;

pub const CachedAir = struct {
    air: Air,
    /// Number of non-debug AIR instructions in `air` (excludes `dbg_*` which are stripped on inline).
    non_dbg_len: u32,
    /// Number of non-debug AIR instructions outside cold/unlikely/unreachable arms.
    /// Allows const-scalar / const-length-slice specialization (e.g. `Wyhash.hash` in
    /// `ReleaseSafe`) without relaxing general/local-alloc inlining budgets.
    hot_non_dbg_len: u32,
    /// Number of arguments at a `.call` site (`fn_info.param_types.len`, including OPV params).
    call_arg_count: u32,
    /// For each `.arg` instruction in `air` (non-OPV params in order), its index into `call.args`.
    arg_param_indices: []u32,
    /// Expected type for each `.arg` instruction in `air` (parallel to `arg_param_indices`).
    arg_types: []InternPool.Index,
    ret_ty: InternPool.Index,
    /// If `ret_ty` is a one-possible-value type (e.g. `void`, `struct {}`), that interned value.
    ret_opv: ?InternPool.Index,
    /// True if the callee contains any indirect call (e.g. `Allocator.vtable.alloc`/`free`).
    has_indirect_call: bool,
    /// True if the callee contains any call or bulk memory op (direct, indirect, memcpy/memmove/memset).
    has_any_call: bool,
    /// True if the callee contains any non-noreturn call or bulk memory op in a non-cold path.
    has_hot_call: bool,
    /// True if the callee contains any loop (`.loop` or `.loop_switch_br`).
    has_loop: bool,
    /// True if `ret_ty` is an error union (e.g. `Allocator.Error!void`).
    is_error_union_ret: bool,
    /// Deduplicated direct callees invoked in non-cold paths of this function.
    direct_callees: []InternPool.Index,

    fn deinit(self: *CachedAir, gpa: Allocator) void {
        self.air.deinit(gpa);
        gpa.free(self.arg_param_indices);
        gpa.free(self.arg_types);
        gpa.free(self.direct_callees);
        gpa.destroy(self);
    }
};

pub const CacheEntry = union(enum) {
    inlineable: *const CachedAir,
    /// Non-inlineable callee that contains an indirect call or `@returnAddress()`
    /// (e.g. `std.mem.Allocator.alignedAlloc`, `free`, `remap`).
    opaque_alloc,
    not_inlineable,
};

pub const DeferredCodegen = struct {
    func_index: InternPool.Index,
    air: Air,
};

pub const InlineCache = struct {
    mutex: std.Io.Mutex,
    entries: std.AutoHashMapUnmanaged(InternPool.Index, CacheEntry),
    /// Per-function bitmask (bits 0..31) of AIR `.arg` indices proven `nocapture`
    /// (address never stored to memory, returned, cast to int, or passed to a capturing call).
    param_nocapture: std.AutoHashMapUnmanaged(InternPool.Nav.Index, u32),
    all_allocs: std.ArrayListUnmanaged(*CachedAir),
    /// Functions analyzed while `zcu.analysis_in_progress` was non-empty (e.g. inferred error set
    /// functions triggered mid-Sema). Their inline-cache preparation & codegen dispatch is deferred
    /// until `analysis_in_progress` returns to 0 on the Sema thread.
    deferred_codegen: std.ArrayListUnmanaged(DeferredCodegen),

    pub const empty: InlineCache = .{
        .mutex = .init,
        .entries = .empty,
        .param_nocapture = .empty,
        .all_allocs = .empty,
        .deferred_codegen = .empty,
    };

    pub fn deinit(self: *InlineCache, gpa: Allocator) void {
        for (self.all_allocs.items) |entry| {
            entry.deinit(gpa);
        }
        self.all_allocs.deinit(gpa);
        self.entries.deinit(gpa);
        self.param_nocapture.deinit(gpa);
        for (self.deferred_codegen.items) |*entry| {
            entry.air.deinit(gpa);
        }
        self.deferred_codegen.deinit(gpa);
    }

    pub fn getParamNoCapture(self: *InlineCache, io: std.Io, nav: InternPool.Nav.Index) u32 {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        return self.param_nocapture.get(nav) orelse 0;
    }

    pub fn putParamNoCapture(self: *InlineCache, io: std.Io, gpa: Allocator, nav: InternPool.Nav.Index, mask: u32) Allocator.Error!void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        if (mask == 0) {
            _ = self.param_nocapture.remove(nav);
        } else {
            try self.param_nocapture.put(gpa, nav, mask);
        }
    }

    pub fn contains(self: *InlineCache, io: std.Io, func_index: InternPool.Index) bool {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        return self.entries.contains(func_index);
    }

    pub fn getEntry(self: *InlineCache, io: std.Io, func_index: InternPool.Index) ?CacheEntry {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        return self.entries.get(func_index);
    }

    pub fn get(self: *InlineCache, io: std.Io, func_index: InternPool.Index) ?*const CachedAir {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        const entry = self.entries.get(func_index) orelse return null;
        return switch (entry) {
            .inlineable => |c| c,
            .opaque_alloc, .not_inlineable => null,
        };
    }

    pub fn put(self: *InlineCache, io: std.Io, gpa: Allocator, func_index: InternPool.Index, entry: CacheEntry) Allocator.Error!void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        switch (entry) {
            .inlineable => |c| try self.all_allocs.append(gpa, @constCast(c)),
            .opaque_alloc, .not_inlineable => {},
        }
        try self.entries.put(gpa, func_index, entry);
    }
};

/// Caches `func_index`'s AIR in `zcu.zest_inline_cache` if eligible (Step 1 of `prepareInlineCache`).
/// Safe to call even while `zcu.analysis_in_progress` is non-empty.
pub fn cacheFuncAir(pt: Zcu.PerThread, func_index: InternPool.Index, air: *const Air) Zcu.SemaError!void {
    const zcu = pt.zcu;
    const gpa = zcu.gpa;
    const io = zcu.comp.io;

    const func = zcu.funcInfo(func_index);
    const mod = zcu.fileByIndex(zcu.navFileScopeIndex(func.owner_nav)).mod orelse return;
    if (mod.optimize_mode == .debug) return;

    if (!zcu.zest_inline_cache.contains(io, func_index)) {
        const entry = try classifyAndCloneCalleeAir(pt, func_index, air);
        try zcu.zest_inline_cache.put(io, gpa, func_index, entry);
    }
}

fn collectLiveAirInsts(
    gpa: Allocator,
    air: *const Air,
    body: []const Air.Inst.Index,
    out: *std.ArrayListUnmanaged(Air.Inst.Index),
) Allocator.Error!void {
    const tags = air.instructions.items(.tag);
    for (body) |inst| {
        try out.append(gpa, inst);
        switch (tags[@backingInt(inst)]) {
            .block, .loop => try collectLiveAirInsts(gpa, air, air.unwrapBlock(inst).body, out),
            .dbg_inline_block => try collectLiveAirInsts(gpa, air, air.unwrapDbgBlock(inst).body, out),
            .cond_br => {
                const cb = air.unwrapCondBr(inst);
                try collectLiveAirInsts(gpa, air, cb.then_body, out);
                try collectLiveAirInsts(gpa, air, cb.else_body, out);
            },
            .switch_br, .loop_switch_br => {
                const sw = air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| try collectLiveAirInsts(gpa, air, case.body, out);
                const eb = it.elseBody();
                if (eb.len > 0) try collectLiveAirInsts(gpa, air, eb, out);
            },
            .@"try", .try_cold => try collectLiveAirInsts(gpa, air, air.unwrapTry(inst).else_body, out),
            .try_ptr, .try_ptr_cold => try collectLiveAirInsts(gpa, air, air.unwrapTryPtr(inst).else_body, out),
            else => {},
        }
    }
}

/// Conservatively computes a 32-bit `nocapture` mask over AIR `.arg` indices (0..31).
/// Bit `k` is 1 ONLY if argument `k` (and every pointer derived from it) is never stored
/// into memory, returned, converted to an integer/bitcast, or passed to a call whose
/// corresponding parameter is not already proven `nocapture`.
fn computeParamNoCapture(zcu: *Zcu, air: *const Air) Allocator.Error!u32 {
    const gpa = zcu.gpa;
    const ip = &zcu.intern_pool;
    const io = zcu.comp.io;
    const n = air.instructions.len;
    if (n == 0 or n > 4096) return 0;

    const tags = air.instructions.items(.tag);
    const datas = air.instructions.items(.data);

    // Walk only live instructions reachable from `air.getMainBody()`, skipping any
    // dead/abandoned Sema slots whose union payload in `datas` may be undefined.
    var live_insts: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer live_insts.deinit(gpa);
    try live_insts.ensureTotalCapacity(gpa, n);
    try collectLiveAirInsts(gpa, air, air.getMainBody(), &live_insts);

    const isPtrLikeType = struct {
        fn check(z: *Zcu, ty: Type) bool {
            return switch (ty.zigTypeTag(z)) {
                .pointer => true,
                .optional => ty.optionalChild(z).zigTypeTag(z) == .pointer,
                else => false,
            };
        }
    }.check;

    // Identify local `.alloc` slots (plus direct pointer-to-pointer `.ptr_cast` aliases
    // like `*const *T` created by Sema) whose address never escapes and that are only ever
    // accessed via pointer-typed `.load`/`.atomic_load` and `.store`/`.store_safe`.
    // Storing a param pointer into such a local slot propagates `origin` through the slot
    // to every pointer `.load` from it instead of immediately capturing!
    const alloc_root = try gpa.alloc(u32, n);
    defer gpa.free(alloc_root);
    const no_root: u32 = std.math.maxInt(u32);
    @memset(alloc_root, no_root);
    for (live_insts.items) |inst| {
        const i = @backingInt(inst);
        switch (tags[i]) {
            .alloc => alloc_root[i] = i,
            .ptr_cast => {
                const dst_ty = datas[i].ty_op.ty;
                const valid_ptr_alias = fold.isPlainPtr(zcu, dst_ty) and
                    dst_ty.ptrSize(zcu) == .one and
                    isPtrLikeType(zcu, dst_ty.childType(zcu));
                if (valid_ptr_alias) {
                    if (datas[i].ty_op.operand.toIndexAllowNone()) |op_idx| {
                        alloc_root[i] = alloc_root[@backingInt(op_idx)];
                    }
                }
            },
            else => {},
        }
    }

    const alloc_escaped = try gpa.alloc(bool, n);
    defer gpa.free(alloc_escaped);
    @memset(alloc_escaped, false);
    {
        var air_copy = air.*;
        var esc_ctx: struct { root: []const u32, escaped: []bool } = .{
            .root = alloc_root,
            .escaped = alloc_escaped,
        };
        const markRef = struct {
            fn cb(c: *@TypeOf(esc_ctx), ref_ptr: *Air.Inst.Ref) void {
                if (ref_ptr.*.toIndexAllowNone()) |idx| {
                    const r = c.root[@backingInt(idx)];
                    if (r != std.math.maxInt(u32)) c.escaped[r] = true;
                }
            }
        }.cb;
        for (live_insts.items) |inst| {
            const i = @backingInt(inst);
            switch (tags[i]) {
                .dbg_var_ptr, .dbg_stmt, .dbg_empty_stmt, .dbg_var_val, .dbg_arg_inline => {},
                .ptr_cast => {
                    // Type-punning casts (e.g. `*const usize` of `&local`) escape the slot!
                    if (alloc_root[i] == no_root) {
                        air_walk.forEachOperandAir(zcu, &air_copy, inst, &esc_ctx, markRef);
                    }
                },
                .load => {
                    const load_ty = datas[i].ty_op.ty;
                    if (!isPtrLikeType(zcu, load_ty)) {
                        air_walk.forEachOperandAir(zcu, &air_copy, inst, &esc_ctx, markRef);
                    }
                },
                .atomic_load => {
                    const load_ty = air.typeOfIndex(inst, ip);
                    if (!isPtrLikeType(zcu, load_ty)) {
                        air_walk.forEachOperandAir(zcu, &air_copy, inst, &esc_ctx, markRef);
                    }
                },
                .store, .store_safe => {
                    if (datas[i].bin_op.rhs.toIndexAllowNone()) |r_idx| {
                        const r = alloc_root[@backingInt(r_idx)];
                        if (r != no_root) alloc_escaped[r] = true;
                    }
                },
                else => air_walk.forEachOperandAir(zcu, &air_copy, inst, &esc_ctx, markRef),
            }
        }
    }

    const origin = try gpa.alloc(u32, n);
    defer gpa.free(origin);
    @memset(origin, 0);

    var arg_count: u32 = 0;
    var all_args_mask: u32 = 0;
    for (air.getMainBody()) |inst| {
        const i = @backingInt(inst);
        if (tags[i] != .arg) break;
        const arg_ty = datas[i].arg.ty;
        if (!arg_ty.hasRuntimeBits(zcu)) continue;
        if (arg_count < 32) {
            const is_ptr_like = switch (arg_ty.zigTypeTag(zcu)) {
                .pointer => true,
                .optional => arg_ty.optionalChild(zcu).zigTypeTag(zcu) == .pointer,
                else => false,
            };
            if (is_ptr_like) {
                const bit: u32 = @as(u32, 1) << @intCast(arg_count);
                origin[i] = bit;
                all_args_mask |= bit;
            }
        }
        arg_count += 1;
    }
    if (all_args_mask == 0) return 0;

    const refMask = struct {
        inline fn get(orig: []const u32, ref: Air.Inst.Ref) u32 {
            if (ref.toIndexAllowNone()) |idx| return orig[@backingInt(idx)];
            return 0;
        }
    }.get;

    // Fixpoint propagation of pointer derivation masks (converges in 1-4 iterations).
    var round: usize = 0;
    var converged = false;
    while (round < 8) : (round += 1) {
        var changed = false;
        for (live_insts.items) |inst| {
            const i = @backingInt(inst);
            switch (tags[i]) {
                .store, .store_safe => {
                    if (datas[i].bin_op.lhs.toIndexAllowNone()) |lhs_idx| {
                        const root = alloc_root[@backingInt(lhs_idx)];
                        if (root != no_root and !alloc_escaped[root]) {
                            const rm = refMask(origin, datas[i].bin_op.rhs);
                            if ((origin[root] | rm) != origin[root]) {
                                origin[root] |= rm;
                                changed = true;
                            }
                        }
                    }
                    continue;
                },
                .br => {
                    const bi = @backingInt(datas[i].br.block_inst);
                    const bm = refMask(origin, datas[i].br.operand);
                    if ((origin[bi] | bm) != origin[bi]) {
                        origin[bi] |= bm;
                        changed = true;
                    }
                    continue;
                },
                else => {},
            }
            const m: u32 = switch (tags[i]) {
                .arg => origin[i],
                .load => blk_ld: {
                    if (datas[i].ty_op.operand.toIndexAllowNone()) |ptr_idx| {
                        const root = alloc_root[@backingInt(ptr_idx)];
                        if (root != no_root and !alloc_escaped[root]) break :blk_ld origin[root];
                    }
                    break :blk_ld 0;
                },
                .atomic_load => blk_ald: {
                    if (datas[i].atomic_load.ptr.toIndexAllowNone()) |ptr_idx| {
                        const root = alloc_root[@backingInt(ptr_idx)];
                        if (root != no_root and !alloc_escaped[root]) break :blk_ald origin[root];
                    }
                    break :blk_ald 0;
                },
                .struct_field_ptr_index_0,
                .struct_field_ptr_index_1,
                .struct_field_ptr_index_2,
                .struct_field_ptr_index_3,
                .ptr_cast,
                .optional_payload_ptr,
                .optional_payload_ptr_set,
                .unwrap_errunion_payload_ptr,
                .errunion_payload_ptr_set,
                .ptr_slice_ptr_ptr,
                .ptr_slice_len_ptr,
                .slice_ptr,
                .array_to_slice,
                .optional_payload,
                .wrap_optional,
                .unwrap_errunion_payload,
                => refMask(origin, datas[i].ty_op.operand),
                .@"try", .try_cold => refMask(origin, datas[i].pl_op.operand),
                .struct_field_ptr, .agg_field_val => refMask(origin, air.extraData(Air.StructField, datas[i].ty_pl.payload).data.struct_operand),
                .field_parent_ptr => refMask(origin, air.extraData(Air.FieldParentPtr, datas[i].ty_pl.payload).data.field_ptr),
                .ptr_add,
                .ptr_sub,
                .ptr_elem_ptr,
                .slice_elem_ptr,
                .slice,
                => refMask(origin, air.extraData(Air.Bin, datas[i].ty_pl.payload).data.lhs),
                .try_ptr, .try_ptr_cold => refMask(origin, air.unwrapTryPtr(@fromBackingInt(@as(u32, @intCast(i)))).error_union_ptr),
                else => 0,
            };
            if ((origin[i] | m) != origin[i]) {
                origin[i] |= m;
                changed = true;
            }
        }
        if (!changed) {
            converged = true;
            break;
        }
    }
    if (!converged) return 0;

    var captured: u32 = 0;
    for (live_insts.items) |inst| {
        const i = @backingInt(inst);
        switch (tags[i]) {
            .arg,
            .alloc,
            .ret_ptr,
            .dbg_stmt,
            .dbg_empty_stmt,
            .dbg_var_val,
            .dbg_var_ptr,
            .dbg_arg_inline,
            .prefetch,
            .trap,
            .unreach,
            .breakpoint,
            .block,
            .dbg_inline_block,
            .loop,
            .repeat,
            .cond_br,
            .switch_br,
            .loop_switch_br,
            .err_return_trace,
            .set_err_return_trace,
            .save_err_return_trace_index,
            .struct_field_ptr_index_0,
            .struct_field_ptr_index_1,
            .struct_field_ptr_index_2,
            .struct_field_ptr_index_3,
            .struct_field_ptr,
            .field_parent_ptr,
            .ptr_add,
            .ptr_sub,
            .ptr_elem_ptr,
            .slice_elem_ptr,
            .ptr_cast,
            .optional_payload_ptr,
            .optional_payload_ptr_set,
            .unwrap_errunion_payload_ptr,
            .errunion_payload_ptr_set,
            .ptr_slice_ptr_ptr,
            .ptr_slice_len_ptr,
            .slice_ptr,
            .slice_len,
            .array_to_slice,
            .optional_payload,
            .wrap_optional,
            .load,
            .atomic_load,
            .is_null,
            .is_non_null,
            .is_null_ptr,
            .is_non_null_ptr,
            .is_err,
            .is_non_err,
            .is_err_ptr,
            .is_non_err_ptr,
            .unwrap_errunion_err,
            .unwrap_errunion_err_ptr,
            .try_ptr,
            .try_ptr_cold,
            .@"try",
            .try_cold,
            .unwrap_errunion_payload,
            .agg_field_val,
            .ptr_elem_val,
            .slice_elem_val,
            .memcpy,
            .memmove,
            => {},
            .cmp_eq,
            .cmp_eq_optimized,
            .cmp_neq,
            .cmp_neq_optimized,
            .cmp_lt,
            .cmp_lt_optimized,
            .cmp_lte,
            .cmp_lte_optimized,
            .cmp_gt,
            .cmp_gt_optimized,
            .cmp_gte,
            .cmp_gte_optimized,
            => {
                // Comparing pointers leaks their runtime address/identity (can synthesize an alias).
                captured |= refMask(origin, datas[i].bin_op.lhs) | refMask(origin, datas[i].bin_op.rhs);
            },
            .store,
            .store_safe,
            => {
                // Storing into a non-escaped local `.alloc` propagates origin to its loads
                // (handled in the fixpoint loop above) instead of immediately capturing!
                const is_local_slot = if (datas[i].bin_op.lhs.toIndexAllowNone()) |lhs_idx| blk_ls: {
                    const root = alloc_root[@backingInt(lhs_idx)];
                    break :blk_ls root != no_root and !alloc_escaped[root];
                } else false;
                if (!is_local_slot) {
                    captured |= refMask(origin, datas[i].bin_op.rhs);
                }
            },
            .atomic_store_unordered,
            .atomic_store_monotonic,
            .atomic_store_release,
            .atomic_store_seq_cst,
            .memset,
            .memset_safe,
            .set_union_tag,
            => {
                // Destination pointer (lhs) does not capture; stored value (rhs) DOES capture!
                captured |= refMask(origin, datas[i].bin_op.rhs);
            },
            .slice => {
                // `len` is not a pointer; `ptr` was propagated into `origin[i]`, so only downstream uses decide capture.
                captured |= refMask(origin, air.extraData(Air.Bin, datas[i].ty_pl.payload).data.rhs);
            },
            .call, .call_never_tail, .call_never_inline => {
                const unwrapped = air.unwrapCall(inst);
                const direct_nav: ?InternPool.Nav.Index = if (unwrapped.callee.toInterned()) |c_ip| switch (ip.indexToKey(c_ip)) {
                    .func => |f| f.owner_nav,
                    .@"extern" => |e| e.owner_nav,
                    .ptr => |p| if (p.byte_offset == 0 and p.base_addr == .nav) p.base_addr.nav else null,
                    else => null,
                } else null;
                const callee_nc: u32 = if (direct_nav) |nav|
                    zcu.zest_inline_cache.getParamNoCapture(io, nav)
                else
                    0;
                // Only count runtime-sized args matching callee `.arg` indices.
                var rt_arg_idx: u32 = 0;
                for (unwrapped.args) |arg_ref| {
                    const arg_ty = air.typeOf(arg_ref, ip);
                    if (!arg_ty.hasRuntimeBits(zcu)) continue;
                    const am = refMask(origin, arg_ref);
                    if (am != 0) {
                        const is_nc = rt_arg_idx < 32 and ((callee_nc & (@as(u32, 1) << @intCast(rt_arg_idx))) != 0);
                        if (!is_nc) captured |= am;
                    }
                    rt_arg_idx += 1;
                }
            },
            .ret, .ret_safe, .ret_load => {
                captured |= refMask(origin, datas[i].un_op);
            },
            .br => {},
            .switch_dispatch => {
                captured |= refMask(origin, datas[i].br.operand);
            },
            .int_from_ptr, .bit_cast, .bit_cast_safe, .wrap_errunion_payload => {
                captured |= refMask(origin, datas[i].ty_op.operand);
            },
            .aggregate_init => {
                const ty_pl = datas[i].ty_pl;
                const agg_ty = ty_pl.ty;
                const count: usize = switch (agg_ty.zigTypeTag(zcu)) {
                    .@"struct" => agg_ty.structFieldCount(zcu),
                    .array => @intCast(agg_ty.arrayLen(zcu)),
                    .vector => @intCast(agg_ty.vectorLen(zcu)),
                    else => 0,
                };
                if (count > 0) {
                    const elems: []const Air.Inst.Ref = @ptrCast(air.extra.items[ty_pl.payload..][0..count]);
                    for (elems) |e| captured |= refMask(origin, e);
                } else {
                    return 0;
                }
            },
            .union_init => {
                const extra = air.extraData(Air.UnionInit, datas[i].ty_pl.payload).data;
                captured |= refMask(origin, extra.init);
            },
            else => {
                // Non-pointer arithmetic/cast ops: capture any operand carrying param provenance
                // (prevents provenance drop via punned ints / ptr_from_int), and fail-closed on
                // any unrecognized opcode.
                switch (tags[i]) {
                    .add, .add_wrap, .add_safe, .add_optimized, .sub, .sub_wrap, .sub_safe, .sub_optimized, .mul, .mul_wrap, .mul_safe, .mul_optimized, .div_float, .div_float_optimized, .div_trunc, .div_trunc_optimized, .div_floor, .div_floor_optimized, .div_ceil, .div_ceil_optimized, .div_exact, .div_exact_optimized, .rem, .rem_optimized, .mod, .mod_optimized, .bit_and, .bit_or, .xor, .shl, .shl_exact, .shr, .shr_exact, .min, .max, .add_sat, .sub_sat, .mul_sat, .shl_sat, .not, .abs, .clz, .ctz, .popcount, .bit_reverse, .int_cast, .int_cast_safe, .trunc, .ptr_from_int, .float_from_int, .int_from_float, .int_from_float_optimized, .fpext, .fptrunc, .get_union_tag, .error_cast, .wrap_errunion_err, .neg, .neg_optimized, .sqrt, .byte_swap, .is_named_enum_value, .add_with_overflow, .sub_with_overflow, .mul_with_overflow, .shl_with_overflow, .reduce, .reduce_optimized => {
                        var air_copy = air.*;
                        var cap_ctx: struct { orig: []const u32, cap: *u32 } = .{
                            .orig = origin,
                            .cap = &captured,
                        };
                        const capRef = struct {
                            fn cb(c: *@TypeOf(cap_ctx), ref_ptr: *Air.Inst.Ref) void {
                                if (ref_ptr.*.toIndexAllowNone()) |idx| {
                                    c.cap.* |= c.orig[@backingInt(idx)];
                                }
                            }
                        }.cb;
                        air_walk.forEachOperandAir(zcu, &air_copy, inst, &cap_ctx, capRef);
                    },
                    else => return 0,
                }
            },
        }
    }

    return all_args_mask & ~captured;
}

/// Called on the Sema thread in `Zcu.PerThread.analyzeFuncBody` (or `flushDeferredZestCodegen`)
/// before dispatching codegen.
/// 1. Caches `func_index`'s AIR if it is a small inlineable candidate.
/// 2. Eagerly ensures direct small candidate callees are analyzed so their AIR is in the cache
///    before this caller's codegen worker runs.
pub fn prepareInlineCache(pt: Zcu.PerThread, func_index: InternPool.Index, air: *const Air) Zcu.SemaError!void {
    const zcu = pt.zcu;
    const gpa = zcu.gpa;
    const io = zcu.comp.io;

    const func = zcu.funcInfo(func_index);
    const mod = zcu.fileByIndex(zcu.navFileScopeIndex(func.owner_nav)).mod orelse return;
    if (mod.optimize_mode == .debug) return;

    // Step 1: Cache `func_index` itself if eligible (or record `null` sentinel so we don't re-check).
    try cacheFuncAir(pt, func_index, air);

    // Step 2: Eagerly analyze direct callees if we are not nested inside an in-progress Sema
    // dependency chain and within the recursion cap.
    if (zcu.analysis_in_progress.count() == 0 and prepare_depth < MAX_PREPARE_DEPTH) {
        prepare_depth += 1;
        defer prepare_depth -= 1;

        var callees: std.ArrayListUnmanaged(InternPool.Index) = .empty;
        defer callees.deinit(gpa);
        try collectDirectCallTargets(zcu, func_index, air, air.getMainBody(), &callees);

        for (callees.items) |callee_func_index| {
            if (zcu.zest_inline_cache.contains(io, callee_func_index)) continue;
            if (zcu.analysis_in_progress.contains(.wrap(.{ .func = callee_func_index }))) continue;

            pt.ensureFuncBodyUpToDate(callee_func_index, null) catch |err| switch (err) {
                error.AnalysisFail => continue,
                error.OutOfMemory => return error.OutOfMemory,
                error.Canceled => return error.Canceled,
            };
        }
    }

    // Step 3: Always recompute and update conservative bottom-up `nocapture` param mask
    // so incremental re-analysis never leaves a stale non-zero mask behind.
    const nc_mask = try computeParamNoCapture(zcu, air);
    try zcu.zest_inline_cache.putParamNoCapture(io, gpa, func.owner_nav, nc_mask);
}

fn isCandidateCalleeFunc(zcu: *Zcu, callee_func_index: InternPool.Index) bool {
    const ip = &zcu.intern_pool;
    const key = ip.indexToKey(callee_func_index);
    if (key != .func) return false;
    const f = key.func;
    if (f.ty != f.uncoerced_ty) return false;
    const ty_key = ip.indexToKey(f.ty);
    if (ty_key != .func_type) return false;
    const fn_info = ty_key.func_type;
    if (fn_info.cc != .auto) return false;
    if (fn_info.is_var_args) return false;
    if (fn_info.is_noinline) return false;
    if (fn_info.return_type == .noreturn_type) return false;
    const callee_mod = zcu.fileByIndex(zcu.navFileScopeIndex(f.owner_nav)).mod orelse return false;
    if (callee_mod.optimize_mode == .debug) return false;
    return true;
}

fn collectDirectCallTargets(
    zcu: *Zcu,
    self_func: InternPool.Index,
    air: *const Air,
    body: []const Air.Inst.Index,
    out: *std.ArrayListUnmanaged(InternPool.Index),
) Allocator.Error!void {
    const ip = &zcu.intern_pool;
    const tags = air.instructions.items(.tag);
    for (body) |inst| {
        switch (tags[@backingInt(inst)]) {
            .call => {
                const call = air.unwrapCall(inst);
                if (call.callee.toInterned()) |ip_idx| {
                    if (ip_idx != self_func and isCandidateCalleeFunc(zcu, ip_idx)) {
                        var dup = false;
                        for (out.items) |existing| {
                            if (existing == ip_idx) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) try out.append(zcu.gpa, ip_idx);
                    }
                }
            },
            .block, .loop => try collectDirectCallTargets(zcu, self_func, air, air.unwrapBlock(inst).body, out),
            .dbg_inline_block => try collectDirectCallTargets(zcu, self_func, air, air.unwrapDbgBlock(inst).body, out),
            .cond_br => {
                const cb = air.unwrapCondBr(inst);
                try collectDirectCallTargets(zcu, self_func, air, cb.then_body, out);
                try collectDirectCallTargets(zcu, self_func, air, cb.else_body, out);
            },
            .switch_br, .loop_switch_br => {
                const sw = air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| try collectDirectCallTargets(zcu, self_func, air, case.body, out);
                const eb = it.elseBody();
                if (eb.len > 0) try collectDirectCallTargets(zcu, self_func, air, eb, out);
            },
            .@"try", .try_cold => try collectDirectCallTargets(zcu, self_func, air, air.unwrapTry(inst).else_body, out),
            .try_ptr, .try_ptr_cold => try collectDirectCallTargets(zcu, self_func, air, air.unwrapTryPtr(inst).else_body, out),
            else => {},
        }
    }
    _ = ip;
}

pub fn isTagCloneableForInline(tag: Air.Inst.Tag) bool {
    return switch (tag) {
        // Forbidden / frame-dependent / exotic payloads we skip inlining:
        .err_return_trace,
        .save_err_return_trace_index,
        .set_err_return_trace,
        .ret_addr,
        .frame_addr,
        .c_va_start,
        .c_va_arg,
        .c_va_copy,
        .c_va_end,
        .call_always_tail,
        .assembly,
        .cmpxchg_strong,
        .cmpxchg_weak,
        .atomic_rmw,
        .shuffle_one,
        .shuffle_two,
        .cmp_vector,
        .cmp_vector_optimized,
        .reduce,
        .reduce_optimized,
        .array_to_vector,
        .legalize_compiler_rt_call,
        .inferred_alloc,
        .inferred_alloc_comptime,
        => false,
        else => true,
    };
}

fn bodyEndsInUnreach(tags: []const Air.Inst.Tag, body: []const Air.Inst.Index) bool {
    return body.len > 0 and tags[@backingInt(body[body.len - 1])] == .unreach;
}

/// Returns true if an interned constant is `undefined` or contains an `undefined`
/// active payload/field. Inactive optional `null` and error-union error payloads are
/// excluded so normal error/null-returning helpers stay inlineable.
fn internedContainsUndefValue(ip: *const InternPool, idx: InternPool.Index, depth: u8) bool {
    if (ip.isUndef(idx)) return true;
    if (depth == 0) return true;
    return switch (ip.indexToKey(idx)) {
        .undef => true,
        .bitpack => |bp| internedContainsUndefValue(ip, bp.backing_int_val, depth - 1),
        .opt => |o| if (o.val == .none) false else internedContainsUndefValue(ip, o.val, depth - 1),
        .error_union => |eu| switch (eu.val) {
            .err_name => false,
            .payload => |p| internedContainsUndefValue(ip, p, depth - 1),
        },
        .slice => |s| ip.isUndef(s.ptr) or ip.isUndef(s.len),
        .un => |u| (u.tag != .none and ip.isUndef(u.tag)) or internedContainsUndefValue(ip, u.val, depth - 1),
        .aggregate => |agg| switch (agg.storage) {
            .bytes => false,
            .elems => |elems| blk: {
                for (elems) |e| {
                    if (internedContainsUndefValue(ip, e, depth - 1)) break :blk true;
                }
                break :blk false;
            },
            .repeated_elem => |e| internedContainsUndefValue(ip, e, depth - 1),
        },
        else => false,
    };
}

/// Returns true if any `.br` in `body` targeting `target_blk` yields an operand that
/// may contain `undefined`.
fn bodyHasUndefBrTo(
    zcu: *const Zcu,
    air: *const Air,
    body: []const Air.Inst.Index,
    target_blk: Air.Inst.Index,
    depth: u8,
) bool {
    const tags = air.instructions.items(.tag);
    const datas = air.instructions.items(.data);
    for (body) |inst| {
        const bi = @backingInt(inst);
        switch (tags[bi]) {
            .br => {
                const br = datas[bi].br;
                if (br.block_inst == target_blk and retSafeOperandMayContainUndef(zcu, air, br.operand, depth)) {
                    return true;
                }
            },
            .block, .loop => if (bodyHasUndefBrTo(zcu, air, air.unwrapBlock(inst).body, target_blk, depth)) return true,
            .dbg_inline_block => if (bodyHasUndefBrTo(zcu, air, air.unwrapDbgBlock(inst).body, target_blk, depth)) return true,
            .cond_br => {
                const cb = air.unwrapCondBr(inst);
                if (bodyHasUndefBrTo(zcu, air, cb.then_body, target_blk, depth)) return true;
                if (bodyHasUndefBrTo(zcu, air, cb.else_body, target_blk, depth)) return true;
            },
            .switch_br, .loop_switch_br => {
                const sw = air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    if (bodyHasUndefBrTo(zcu, air, case.body, target_blk, depth)) return true;
                }
                const eb = it.elseBody();
                if (eb.len > 0 and bodyHasUndefBrTo(zcu, air, eb, target_blk, depth)) return true;
            },
            .@"try", .try_cold => if (bodyHasUndefBrTo(zcu, air, air.unwrapTry(inst).else_body, target_blk, depth)) return true,
            .try_ptr, .try_ptr_cold => if (bodyHasUndefBrTo(zcu, air, air.unwrapTryPtr(inst).else_body, target_blk, depth)) return true,
            else => {},
        }
    }
    return false;
}

/// Returns true if `ref` (the operand of a callee `.ret_safe`) is or may directly produce
/// an `undefined` value. Because inlining lowers `.ret_safe` to `.br` (which has no `0xaa`
/// safety-poisoning semantics), such callees must not be inlined so their `ret_safe`
/// materializes `0xaa` bytes even when the caller has runtime safety disabled.
fn retSafeOperandMayContainUndef(zcu: *const Zcu, air: *const Air, ref: Air.Inst.Ref, depth: u8) bool {
    const ip = &zcu.intern_pool;
    if (ref.toInterned()) |rip| return internedContainsUndefValue(ip, rip, 4);
    if (depth == 0) return true;
    const idx = ref.toIndexAllowNone() orelse return false;
    const bi = @backingInt(idx);
    const tag = air.instructions.items(.tag)[bi];
    const data = air.instructions.items(.data)[bi];
    return switch (tag) {
        .aggregate_init => blk: {
            const ty_pl = data.ty_pl;
            const elem_count: usize = switch (ty_pl.ty.zigTypeTag(zcu)) {
                .@"struct" => ty_pl.ty.structFieldCount(zcu),
                .array => @intCast(ty_pl.ty.arrayLen(zcu)),
                .vector => @intCast(ty_pl.ty.vectorLen(zcu)),
                else => break :blk true,
            };
            const elems: []const Air.Inst.Ref = @ptrCast(air.extra.items[ty_pl.payload..][0..elem_count]);
            for (elems) |e| {
                if (retSafeOperandMayContainUndef(zcu, air, e, depth - 1)) break :blk true;
            }
            break :blk false;
        },
        .slice => blk: {
            const extra = air.extraData(Air.Bin, data.ty_pl.payload).data;
            break :blk retSafeOperandMayContainUndef(zcu, air, extra.lhs, depth - 1) or
                retSafeOperandMayContainUndef(zcu, air, extra.rhs, depth - 1);
        },
        .union_init => retSafeOperandMayContainUndef(zcu, air, air.extraData(Air.UnionInit, data.ty_pl.payload).data.init, depth - 1),
        .splat, .wrap_optional, .wrap_errunion_payload, .bit_cast, .bit_cast_safe => retSafeOperandMayContainUndef(zcu, air, data.ty_op.operand, depth - 1),
        .block => bodyHasUndefBrTo(zcu, air, air.unwrapBlock(idx).body, idx, depth - 1),
        .dbg_inline_block => bodyHasUndefBrTo(zcu, air, air.unwrapDbgBlock(idx).body, idx, depth - 1),
        else => false,
    };
}

fn checkBodyInlineable(
    gpa: Allocator,
    zcu: *const Zcu,
    air: *const Air,
    body: []const Air.Inst.Index,
    self_func: InternPool.Index,
    in_cold: bool,
    hot_non_dbg_len: *usize,
    arg_count: *usize,
    ret_count: *usize,
    has_indirect_call: *bool,
    has_any_call: *bool,
    has_hot_call: *bool,
    has_loop: *bool,
    direct_callees: *std.ArrayListUnmanaged(InternPool.Index),
) Allocator.Error!bool {
    const ip = &zcu.intern_pool;
    const tags = air.instructions.items(.tag);
    const datas = air.instructions.items(.data);
    for (body) |inst| {
        const tag = tags[@backingInt(inst)];
        if (!isTagCloneableForInline(tag)) return false;
        if (!in_cold) {
            switch (tag) {
                .dbg_stmt, .dbg_empty_stmt, .dbg_var_val, .dbg_var_ptr, .dbg_arg_inline => {},
                else => hot_non_dbg_len.* += 1,
            }
        }
        switch (tag) {
            .arg => arg_count.* += 1,
            .ret, .ret_load => ret_count.* += 1,
            .ret_safe => {
                if (retSafeOperandMayContainUndef(zcu, air, datas[@backingInt(inst)].un_op, 4)) return false;
                ret_count.* += 1;
            },
            .memcpy, .memmove, .memset, .memset_safe => {
                has_any_call.* = true;
                if (!in_cold) has_hot_call.* = true;
            },
            .call, .call_never_tail, .call_never_inline => {
                has_any_call.* = true;
                const call = air.unwrapCall(inst);
                if (call.callee.toInterned()) |ip_idx| {
                    if (ip_idx == self_func) return false; // direct recursion
                    if (!in_cold) {
                        var is_noreturn = false;
                        if (ip.indexToKey(ip_idx) == .func) {
                            const fty = ip.indexToKey(ip.indexToKey(ip_idx).func.ty);
                            if (fty == .func_type and fty.func_type.return_type == .noreturn_type) {
                                is_noreturn = true;
                            }
                        }
                        if (!is_noreturn) has_hot_call.* = true;
                        var dup = false;
                        for (direct_callees.items) |existing| {
                            if (existing == ip_idx) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) try direct_callees.append(gpa, ip_idx);
                    }
                } else {
                    has_indirect_call.* = true;
                    if (!in_cold) has_hot_call.* = true;
                }
            },
            .block => {
                if (!try checkBodyInlineable(gpa, zcu, air, air.unwrapBlock(inst).body, self_func, in_cold, hot_non_dbg_len, arg_count, ret_count, has_indirect_call, has_any_call, has_hot_call, has_loop, direct_callees)) return false;
            },
            .loop => {
                has_loop.* = true;
                if (!try checkBodyInlineable(gpa, zcu, air, air.unwrapBlock(inst).body, self_func, in_cold, hot_non_dbg_len, arg_count, ret_count, has_indirect_call, has_any_call, has_hot_call, has_loop, direct_callees)) return false;
            },
            .dbg_inline_block => {
                if (!try checkBodyInlineable(gpa, zcu, air, air.unwrapDbgBlock(inst).body, self_func, in_cold, hot_non_dbg_len, arg_count, ret_count, has_indirect_call, has_any_call, has_hot_call, has_loop, direct_callees)) return false;
            },
            .cond_br => {
                const header = air.extraData(Air.CondBr, datas[@backingInt(inst)].pl_op.payload).data;
                const cb = air.unwrapCondBr(inst);
                var then_cold = in_cold or header.branch_hints.true == .unlikely or header.branch_hints.true == .cold or
                    header.branch_hints.false == .likely or bodyEndsInUnreach(tags, cb.then_body);
                var else_cold = in_cold or header.branch_hints.false == .unlikely or header.branch_hints.false == .cold or
                    header.branch_hints.true == .likely or bodyEndsInUnreach(tags, cb.else_body);
                if (cb.condition.toIndexAllowNone()) |cond_idx| {
                    switch (tags[@backingInt(cond_idx)]) {
                        .is_err, .is_err_ptr => then_cold = true,
                        .is_non_err, .is_non_err_ptr => else_cold = true,
                        else => {},
                    }
                }
                if (!try checkBodyInlineable(gpa, zcu, air, cb.then_body, self_func, then_cold, hot_non_dbg_len, arg_count, ret_count, has_indirect_call, has_any_call, has_hot_call, has_loop, direct_callees)) return false;
                if (!try checkBodyInlineable(gpa, zcu, air, cb.else_body, self_func, else_cold, hot_non_dbg_len, arg_count, ret_count, has_indirect_call, has_any_call, has_hot_call, has_loop, direct_callees)) return false;
            },
            .switch_br, .loop_switch_br => {
                if (tag == .loop_switch_br) has_loop.* = true;
                const sw = air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    if (!try checkBodyInlineable(gpa, zcu, air, case.body, self_func, in_cold, hot_non_dbg_len, arg_count, ret_count, has_indirect_call, has_any_call, has_hot_call, has_loop, direct_callees)) return false;
                }
                const eb = it.elseBody();
                if (eb.len > 0 and !try checkBodyInlineable(gpa, zcu, air, eb, self_func, in_cold, hot_non_dbg_len, arg_count, ret_count, has_indirect_call, has_any_call, has_hot_call, has_loop, direct_callees)) return false;
            },
            .@"try", .try_cold => {
                if (!try checkBodyInlineable(gpa, zcu, air, air.unwrapTry(inst).else_body, self_func, true, hot_non_dbg_len, arg_count, ret_count, has_indirect_call, has_any_call, has_hot_call, has_loop, direct_callees)) return false;
            },
            .try_ptr, .try_ptr_cold => {
                if (!try checkBodyInlineable(gpa, zcu, air, air.unwrapTryPtr(inst).else_body, self_func, true, hot_non_dbg_len, arg_count, ret_count, has_indirect_call, has_any_call, has_hot_call, has_loop, direct_callees)) return false;
            },
            else => {},
        }
    }
    return true;
}

fn classifyAndCloneCalleeAir(pt: Zcu.PerThread, func_index: InternPool.Index, air: *const Air) Zcu.SemaError!CacheEntry {
    const zcu = pt.zcu;
    if (air.instructions.len == 0) return .not_inlineable;

    var non_dbg_len: usize = 0;
    var has_alloc_marker = false;
    const scan_tags = air.instructions.items(.tag);
    for (scan_tags, 0..) |t, idx| {
        switch (t) {
            .dbg_stmt, .dbg_empty_stmt, .dbg_var_val, .dbg_var_ptr, .dbg_arg_inline => {},
            .ret_addr => {
                non_dbg_len += 1;
                has_alloc_marker = true;
            },
            .call, .call_never_tail, .call_never_inline => {
                non_dbg_len += 1;
                const call = air.unwrapCall(@fromBackingInt(@as(u32, @intCast(idx))));
                if (call.callee.toInterned() == null) has_alloc_marker = true;
            },
            else => non_dbg_len += 1,
        }
    }
    const reject_entry: CacheEntry = if (has_alloc_marker) .opaque_alloc else .not_inlineable;

    if (!isCandidateCalleeFunc(zcu, func_index)) return reject_entry;
    if (non_dbg_len == 0 or non_dbg_len > MAX_RAW_CONST_ARG_INSTS) return reject_entry;

    const gpa = zcu.gpa;
    const ip = &zcu.intern_pool;
    var hot_non_dbg_len: usize = 0;
    var arg_count: usize = 0;
    var ret_count: usize = 0;
    var has_indirect_call = false;
    var has_any_call = false;
    var has_hot_call = false;
    var has_loop = false;
    var direct_callees_list: std.ArrayListUnmanaged(InternPool.Index) = .empty;
    defer direct_callees_list.deinit(gpa);
    if (!try checkBodyInlineable(gpa, zcu, air, air.getMainBody(), func_index, false, &hot_non_dbg_len, &arg_count, &ret_count, &has_indirect_call, &has_any_call, &has_hot_call, &has_loop, &direct_callees_list)) return reject_entry;
    if (non_dbg_len > MAX_CONST_ARG_INLINE_INSTS and hot_non_dbg_len > MAX_SAFE_CONST_ARG_HOT_INSTS) return reject_entry;
    // A non-noreturn `.block` MUST be targeted by at least one `.br` (from a callee `.ret`/`.ret_safe`/`.ret_load`),
    // otherwise `Air.Liveness` rejects it as an unterminated block. Skip callees whose body never returns
    // (e.g. `std.process.cleanExit` in Release mode, which has return type `void` but ends in `exit(0)`).
    if (ret_count == 0) return reject_entry;

    const fn_info = ip.indexToKey(ip.indexToKey(func_index).func.ty).func_type;
    const param_types = fn_info.param_types.get(ip);

    // Count non-OPV (non-one-possible-value) parameters. `PerThread.analyzeFuncBody` emits `.arg`
    // instructions only for non-OPV params, whereas `.call` sites pass all `param_types.len` args.
    var non_opv_count: usize = 0;
    for (param_types) |pt_ip| {
        const pty: Type = .fromInterned(pt_ip);
        if (pty.isGenericPoison()) return reject_entry;
        if (pty.classify(zcu) != .one_possible_value) {
            non_opv_count += 1;
        }
    }
    if (arg_count != non_opv_count) return reject_entry;

    const ret_type: Type = .fromInterned(fn_info.return_type);
    if (ret_type.isGenericPoison()) return reject_entry;
    const ret_opv: ?InternPool.Index = if (ret_type.classify(zcu) == .one_possible_value)
        (if (try ret_type.onePossibleValue(pt)) |v| v.toIntern() else return reject_entry)
    else
        null;

    const arg_param_indices = try gpa.alloc(u32, arg_count);
    errdefer gpa.free(arg_param_indices);
    const arg_types = try gpa.alloc(InternPool.Index, arg_count);
    errdefer gpa.free(arg_types);

    var mapped_k: usize = 0;
    for (param_types, 0..) |pt_ip, param_i| {
        const pty: Type = .fromInterned(pt_ip);
        if (pty.classify(zcu) != .one_possible_value) {
            arg_param_indices[mapped_k] = @intCast(param_i);
            arg_types[mapped_k] = pt_ip;
            mapped_k += 1;
        }
    }

    // Verify `.arg` instructions in main body match the expected non-OPV parameter types in order.
    var next_arg: usize = 0;
    const tags = air.instructions.items(.tag);
    const datas = air.instructions.items(.data);
    for (air.getMainBody()) |inst| {
        if (tags[@backingInt(inst)] == .arg) {
            if (next_arg >= arg_count or datas[@backingInt(inst)].arg.ty.toIntern() != arg_types[next_arg]) {
                gpa.free(arg_param_indices);
                gpa.free(arg_types);
                return reject_entry;
            }
            next_arg += 1;
        }
    }
    if (next_arg != arg_count) {
        gpa.free(arg_param_indices);
        gpa.free(arg_types);
        return reject_entry;
    }

    const direct_callees = try direct_callees_list.toOwnedSlice(gpa);
    errdefer gpa.free(direct_callees);

    // Clone `air.instructions` and `air.extra`.
    var cloned_insts: std.MultiArrayList(Air.Inst) = .empty;
    errdefer cloned_insts.deinit(gpa);
    try cloned_insts.ensureTotalCapacity(gpa, air.instructions.len);
    for (0..air.instructions.len) |i| {
        cloned_insts.appendAssumeCapacity(.{
            .tag = tags[i],
            .data = datas[i],
        });
    }

    var cloned_extra: std.ArrayList(u32) = .empty;
    errdefer cloned_extra.deinit(gpa);
    try cloned_extra.appendSlice(gpa, air.extra.items);

    const entry = try gpa.create(CachedAir);
    entry.* = .{
        .air = .{
            .instructions = cloned_insts.slice(),
            .extra = cloned_extra,
        },
        .non_dbg_len = @intCast(non_dbg_len),
        .hot_non_dbg_len = @intCast(hot_non_dbg_len),
        .call_arg_count = @intCast(param_types.len),
        .arg_param_indices = arg_param_indices,
        .arg_types = arg_types,
        .ret_ty = fn_info.return_type,
        .ret_opv = ret_opv,
        .has_indirect_call = has_indirect_call,
        .has_any_call = has_any_call,
        .has_hot_call = has_hot_call,
        .has_loop = has_loop,
        .is_error_union_ret = ret_type.zigTypeTag(zcu) == .error_union,
        .direct_callees = direct_callees,
    };
    return .{ .inlineable = entry };
}

/// Runs on the codegen thread before `air.legalize` and `ZestOpt.optimize`.
/// Replaces direct `.call`s to small cached callees with inlined `.block`s.
/// Uses 2-phase hot-before-cold inlining:
/// - Phase 1: in-loop calls (non-cold) + tiny callees (`<= MAX_TINY_INLINE_INSTS`) anywhere.
/// - Phase 2: remaining non-loop calls with whatever budget remains.
pub fn inlineSmallCalls(pt: Zcu.PerThread, func_index: InternPool.Index, air: *Air) Allocator.Error!void {
    const zcu = pt.zcu;
    const gpa = zcu.gpa;

    var ctx: InlineCtx = .{
        .zcu = zcu,
        .gpa = gpa,
        .air = air,
        .air_instructions = air.instructions.toMultiArrayList(),
        .remaining_budget = MAX_INLINE_GROWTH,
        .remaining_tiny_budget = MAX_TINY_GROWTH,
        .remaining_trivial_inlines = MAX_TRIVIAL_LEAF_INLINES,
        .stack = undefined,
    };
    ctx.stack[0] = func_index;
    defer {
        air.instructions = ctx.air_instructions.slice();
    }

    // Phase 1: Hot loops + tiny callees (e.g. `debug.assert`, `capacity`, `header`, `keys`, `isFree`, `isUsed`).
    try ctx.inlineBody(ctx.air.getMainBody(), 0, false, false, true);

    // Phase 2: Remaining non-loop calls with whatever budget remains.
    ctx.air.instructions = ctx.air_instructions.slice();
    try ctx.inlineBody(ctx.air.getMainBody(), 0, false, false, false);
}

const InlineCtx = struct {
    zcu: *Zcu,
    gpa: Allocator,
    air: *Air,
    air_instructions: std.MultiArrayList(Air.Inst),
    remaining_budget: usize,
    remaining_tiny_budget: usize,
    remaining_trivial_inlines: usize,
    stack: [MAX_INLINE_DEPTH + MAX_TINY_LEAF_EXTRA_DEPTH + 1]InternPool.Index,

    fn inStack(ctx: *const InlineCtx, depth: usize, func_index: InternPool.Index) bool {
        for (ctx.stack[0 .. depth + 1]) |f| {
            if (f == func_index) return true;
        }
        return false;
    }

    /// Returns true if `ref` is a compile-time constant scalar (int/enum/bool) or a slice
    /// with a compile-time-known length (interned slice, `array_to_slice`, or `.slice` with
    /// constant length, optionally wrapped in `ptr_cast`/`bit_cast`).
    fn isConstScalarOrSliceLenArg(ctx: *const InlineCtx, ref: Air.Inst.Ref) bool {
        const zcu = ctx.zcu;
        const ip = &zcu.intern_pool;
        var cur = ref;
        var steps: u32 = 0;
        while (steps < 4) : (steps += 1) {
            if (cur.toInterned()) |ip_idx| {
                if (ip_idx == .undef or ip_idx == .unreachable_value or ip.isUndef(ip_idx)) return false;
                if (ip_idx == .bool_true or ip_idx == .bool_false) return true;
                return switch (ip.indexToKey(ip_idx)) {
                    .int, .enum_tag, .slice => true,
                    else => false,
                };
            }
            const idx = cur.toIndexAllowNone() orelse return false;
            const tag = ctx.air.instructions.items(.tag)[@backingInt(idx)];
            switch (tag) {
                .array_to_slice => return true,
                .slice => {
                    const extra = ctx.air.extraData(Air.Bin, ctx.air.instructions.items(.data)[@backingInt(idx)].ty_pl.payload).data;
                    const len_ip = extra.rhs.toInterned() orelse return false;
                    return len_ip != .undef and len_ip != .unreachable_value and !ip.isUndef(len_ip);
                },
                .ptr_cast, .bit_cast => {
                    const ty_op = ctx.air.instructions.items(.data)[@backingInt(idx)].ty_op;
                    const dst_ty = ty_op.ty;
                    const src_ty = ctx.air.typeOf(ty_op.operand, ip);
                    if (dst_ty.zigTypeTag(zcu) == .pointer and dst_ty.ptrSize(zcu) == .slice and
                        src_ty.zigTypeTag(zcu) == .pointer and src_ty.ptrSize(zcu) == .slice and
                        dst_ty.childType(zcu).toIntern() == src_ty.childType(zcu).toIntern())
                    {
                        cur = ty_op.operand;
                        continue;
                    }
                    return false;
                },
                else => return false,
            }
        }
        return false;
    }

    fn isLocalAllocPtrArg(ctx: *const InlineCtx, ref: Air.Inst.Ref) bool {
        var cur = ref;
        var hops: usize = 0;
        while (hops < 4) : (hops += 1) {
            const idx = cur.toIndexAllowNone() orelse return false;
            const bi = @backingInt(idx);
            const tag = ctx.air.instructions.items(.tag)[bi];
            switch (tag) {
                .alloc => return true,
                .ptr_cast,
                .struct_field_ptr_index_0,
                .struct_field_ptr_index_1,
                .struct_field_ptr_index_2,
                .struct_field_ptr_index_3,
                => cur = ctx.air.instructions.items(.data)[bi].ty_op.operand,
                .struct_field_ptr => {
                    const extra = ctx.air.extraData(Air.StructField, ctx.air.instructions.items(.data)[bi].ty_pl.payload).data;
                    cur = extra.struct_operand;
                },
                else => return false,
            }
        }
        return false;
    }

    /// Returns true if `cached` directly or transitively (within `max_hops`) calls an indirect
    /// call or opaque allocator/free function (e.g. `Allocator.alignedAlloc`, `free`, `remap`).
    fn callsAllocOrIndirect(ctx: *const InlineCtx, cached: *const CachedAir, max_hops: u8) bool {
        if (cached.has_indirect_call) return true;
        if (max_hops == 0) return false;
        const io = ctx.zcu.comp.io;
        const ip = &ctx.zcu.intern_pool;
        for (cached.direct_callees) |callee_ip| {
            // Noreturn helpers (e.g. `std.debug.panic*` calling `@returnAddress()`) are
            // safety/abort paths, never allocator wrappers.
            if (ip.indexToKey(callee_ip) == .func) {
                const fty = ip.indexToKey(ip.indexToKey(callee_ip).func.ty);
                if (fty == .func_type and fty.func_type.return_type == .noreturn_type) continue;
            }
            const entry = ctx.zcu.zest_inline_cache.getEntry(io, callee_ip) orelse continue;
            switch (entry) {
                .opaque_alloc => return true,
                .not_inlineable => {},
                .inlineable => |sub| {
                    if (ctx.callsAllocOrIndirect(sub, max_hops - 1)) return true;
                },
            }
        }
        return false;
    }

    fn inlineBody(
        ctx: *InlineCtx,
        body: []const Air.Inst.Index,
        depth: usize,
        in_loop: bool,
        in_cold: bool,
        hot_phase: bool,
    ) Allocator.Error!void {
        // Copy body indices because inlining appends to `air.extra` and may reallocate it.
        const body_copy = try ctx.gpa.dupe(Air.Inst.Index, body);
        defer ctx.gpa.free(body_copy);

        const io = ctx.zcu.comp.io;
        const ip = &ctx.zcu.intern_pool;

        for (body_copy) |inst| {
            ctx.air.instructions = ctx.air_instructions.slice();
            const tag = ctx.air.instructions.items(.tag)[@backingInt(inst)];
            switch (tag) {
                .call => {
                    if (depth >= MAX_INLINE_DEPTH + MAX_TINY_LEAF_EXTRA_DEPTH) continue;
                    const call = ctx.air.unwrapCall(inst);
                    const callee_func_index = call.callee.toInterned() orelse continue;
                    if (ctx.inStack(depth, callee_func_index)) continue;

                    const cached = ctx.zcu.zest_inline_cache.get(io, callee_func_index) orelse continue;
                    const is_tiny = cached.non_dbg_len <= MAX_TINY_INLINE_INSTS;
                    // Truly tiny leaf helpers (`<= 16` non-debug AIR insts, zero calls, zero loops —
                    // e.g. `HashMap.header`, `SafetyLock.lock`/`unlock`, pointer/field accessors) can
                    // never trigger recursive expansion, so they bypass `MAX_INLINE_GROWTH` /
                    // `MAX_TINY_GROWTH` (with a small bounded extra depth cap and `MAX_TRIVIAL_LEAF_INLINES`
                    // safety cap, still respecting recursion guards and `noinline`).
                    const is_trivial_leaf = !cached.has_loop and !cached.has_any_call and
                        cached.non_dbg_len <= MAX_TRIVIAL_LEAF_INSTS;
                    if (depth >= MAX_INLINE_DEPTH and !is_trivial_leaf) continue;
                    if (call.args.len != cached.call_arg_count) continue;
                    if (ctx.air.typeOfIndex(inst, ip).toIntern() != cached.ret_ty) continue;

                    // Phase 1 (`hot_phase == true`): inline in-loop calls and tiny callees first.
                    // Phase 2 (`hot_phase == false`): inline remaining non-loop calls.
                    if (hot_phase and !in_loop and !is_tiny) continue;

                    // Cold-path & indirect-call / cold-growth filter:
                    // - Inside cold/error/unlikely paths, only inline tiny callees.
                    // - Never inline non-tiny callees containing indirect calls (e.g. Allocator.vtable.*)
                    //   or direct allocator/free wrappers (e.g. `IndexHeader.alloc`, `IndexHeader.free`).
                    if (in_cold and !is_tiny) continue;
                    if (!is_tiny and ctx.callsAllocOrIndirect(cached, 1)) continue;

                    // Error-union-returning callees with loops, transitive cold allocation/growth
                    // (e.g. `ArrayHashMap.ensureTotalCapacityContext` -> `IndexHeader.alloc` ->
                    // `gpa.alignedAlloc`), or larger than the error-union limit are slow-path
                    // allocation/growth/IO helpers: keep them out-of-line so hot loops stay small
                    // while straight-line fast-path wrappers (`put`, `getOrPut`) AND pure leaf
                    // error-returning parsers/decoders (`!has_hot_call and !has_indirect_call`,
                    // e.g. `parseString`, `parseNumber`, `expectLiteral`) still inline!
                    const is_pure_leaf = !cached.has_hot_call and !cached.has_indirect_call;
                    if (cached.is_error_union_ret and !is_tiny) {
                        if (is_pure_leaf) {
                            const leaf_err_limit: usize = if (in_loop) 256 else 448;
                            if (cached.hot_non_dbg_len > leaf_err_limit or cached.non_dbg_len > 800) continue;
                        } else {
                            const err_limit: usize = if (in_loop) MAX_LOOP_ERR_INLINE_INSTS else MAX_INLINE_INSTS;
                            if (cached.has_loop or cached.non_dbg_len > err_limit or ctx.callsAllocOrIndirect(cached, 2)) continue;
                        }
                    }

                    // Tiered inlining budget:
                    // - `<= MAX_INLINE_INSTS` (96): always inline (in non-cold paths).
                    // - `<= 160` for non-error-returning leaf-like helpers (e.g. `Lexer.skipWs`),
                    //   so callers become leaf functions and keep `self` in registers!
                    // - `<= 256/448` (hot insts) for pure leaf error-returning helpers (`parseString`/`parseNumber`/`expectLiteral`).
                    // - `<= MAX_LOOP_INLINE_INSTS` (240): inline inside loops or with any const/const-len-slice arg.
                    // - `<= MAX_CONST_ARG_INLINE_INSTS` (768): inline non-error-returning callees when a const
                    //   scalar or const-length slice arg is passed (unlocks constant-condition dead-branch folding,
                    //   e.g. `Wyhash.hash` short path).
                    const base_limit: usize = if (in_loop)
                        (if (cached.is_error_union_ret)
                            (if (is_pure_leaf) 256 else MAX_LOOP_ERR_INLINE_INSTS)
                        else
                            MAX_LOOP_INLINE_INSTS)
                    else if (!cached.is_error_union_ret and !cached.has_indirect_call)
                        160
                    else if (is_pure_leaf)
                        448
                    else
                        MAX_INLINE_INSTS;
                    var has_const_scalar_or_slice_len = false;
                    for (cached.arg_param_indices) |param_idx| {
                        if (ctx.isConstScalarOrSliceLenArg(call.args[param_idx])) {
                            has_const_scalar_or_slice_len = true;
                            break;
                        }
                    }

                    const eff_len: usize = if (is_pure_leaf and cached.is_error_union_ret and cached.non_dbg_len <= 800)
                        cached.hot_non_dbg_len
                    else
                        cached.non_dbg_len;
                    const is_const_spec = eff_len > base_limit;
                    if (is_const_spec) {
                        var allow_const_spec = has_const_scalar_or_slice_len and
                            (cached.non_dbg_len <= MAX_CONST_ARG_INLINE_INSTS or
                                (!cached.is_error_union_ret and !cached.has_indirect_call and cached.hot_non_dbg_len <= MAX_SAFE_CONST_ARG_HOT_INSTS));
                        if (!allow_const_spec and cached.non_dbg_len <= MAX_CONST_ARG_INLINE_INSTS) {
                            for (cached.arg_param_indices) |param_idx| {
                                const arg_ref = call.args[param_idx];
                                if (cached.non_dbg_len <= MAX_LOOP_INLINE_INSTS and arg_ref.toInterned() != null) {
                                    allow_const_spec = true;
                                    break;
                                }
                                if (!cached.is_error_union_ret and !cached.has_indirect_call and
                                    cached.non_dbg_len <= MAX_CONST_ARG_INLINE_INSTS and ctx.isLocalAllocPtrArg(arg_ref))
                                {
                                    allow_const_spec = true;
                                    break;
                                }
                            }
                        }
                        if (!allow_const_spec) continue;
                    }

                    const budget_cost: usize = if (is_trivial_leaf)
                        0
                    else if (has_const_scalar_or_slice_len)
                        @min(cached.non_dbg_len, 48)
                    else if (is_const_spec)
                        @min(cached.non_dbg_len, 192)
                    else
                        cached.non_dbg_len;
                    if (is_trivial_leaf) {
                        if (ctx.remaining_trivial_inlines == 0) continue;
                    } else if (is_tiny) {
                        if (budget_cost > ctx.remaining_budget and cached.non_dbg_len > ctx.remaining_tiny_budget) continue;
                    } else {
                        if (budget_cost > ctx.remaining_budget) continue;
                    }

                    var types_ok = true;
                    for (cached.arg_param_indices, cached.arg_types) |param_idx, expected_ty| {
                        if (ctx.air.typeOf(call.args[param_idx], ip).toIntern() != expected_ty) {
                            types_ok = false;
                            break;
                        }
                    }
                    if (!types_ok) continue;

                    const args_copy = try ctx.gpa.dupe(Air.Inst.Ref, call.args);
                    defer ctx.gpa.free(args_copy);

                    try ctx.spliceCallee(inst, args_copy, cached);
                    if (is_trivial_leaf) {
                        ctx.remaining_trivial_inlines -= 1;
                    } else if (budget_cost <= ctx.remaining_budget) {
                        ctx.remaining_budget -= budget_cost;
                    } else {
                        ctx.remaining_tiny_budget -= cached.non_dbg_len;
                    }

                    // Recurse into the newly inlined `.block` body for nested inlining (A -> B -> C).
                    ctx.air.instructions = ctx.air_instructions.slice();
                    ctx.stack[depth + 1] = callee_func_index;
                    try ctx.inlineBody(ctx.air.unwrapBlock(inst).body, depth + 1, in_loop, in_cold, hot_phase);
                },
                .block => try ctx.inlineBody(ctx.air.unwrapBlock(inst).body, depth, in_loop, in_cold, hot_phase),
                .loop => try ctx.inlineBody(ctx.air.unwrapBlock(inst).body, depth, true, in_cold, hot_phase),
                .dbg_inline_block => try ctx.inlineBody(ctx.air.unwrapDbgBlock(inst).body, depth, in_loop, in_cold, hot_phase),
                .cond_br => {
                    const header = ctx.air.extraData(Air.CondBr, ctx.air.instructions.items(.data)[@backingInt(inst)].pl_op.payload).data;
                    var then_cold = in_cold or header.branch_hints.true == .unlikely or header.branch_hints.true == .cold;
                    var else_cold = in_cold or header.branch_hints.false == .unlikely or header.branch_hints.false == .cold;
                    const cb = ctx.air.unwrapCondBr(inst);
                    if (cb.condition.toIndexAllowNone()) |cond_idx| {
                        switch (ctx.air.instructions.items(.tag)[@backingInt(cond_idx)]) {
                            .is_err, .is_err_ptr => then_cold = true,
                            .is_non_err, .is_non_err_ptr => else_cold = true,
                            else => {},
                        }
                    }
                    const else_copy = try ctx.gpa.dupe(Air.Inst.Index, cb.else_body);
                    defer ctx.gpa.free(else_copy);
                    try ctx.inlineBody(cb.then_body, depth, in_loop, then_cold, hot_phase);
                    try ctx.inlineBody(else_copy, depth, in_loop, else_cold, hot_phase);
                },
                .switch_br, .loop_switch_br => {
                    const next_in_loop = in_loop or (tag == .loop_switch_br);
                    const sw = ctx.air.unwrapSwitch(inst);
                    var bodies: std.ArrayListUnmanaged([]Air.Inst.Index) = .empty;
                    defer {
                        for (bodies.items) |b| ctx.gpa.free(b);
                        bodies.deinit(ctx.gpa);
                    }
                    var it = sw.iterateCases();
                    while (it.next()) |case| {
                        try bodies.append(ctx.gpa, try ctx.gpa.dupe(Air.Inst.Index, case.body));
                    }
                    const eb = it.elseBody();
                    if (eb.len > 0) {
                        try bodies.append(ctx.gpa, try ctx.gpa.dupe(Air.Inst.Index, eb));
                    }
                    for (bodies.items) |b| {
                        try ctx.inlineBody(b, depth, next_in_loop, in_cold, hot_phase);
                    }
                },
                .@"try", .try_cold => try ctx.inlineBody(ctx.air.unwrapTry(inst).else_body, depth, in_loop, true, hot_phase),
                .try_ptr, .try_ptr_cold => try ctx.inlineBody(ctx.air.unwrapTryPtr(inst).else_body, depth, in_loop, true, hot_phase),
                else => {},
            }
        }
    }

    fn spliceCallee(
        ctx: *InlineCtx,
        call_inst: Air.Inst.Index,
        call_args: []const Air.Inst.Ref,
        cached: *const CachedAir,
    ) Allocator.Error!void {
        const inst_map = try ctx.gpa.alloc(Air.Inst.Ref, cached.air.instructions.len);
        defer ctx.gpa.free(inst_map);
        @memset(inst_map, .none);

        // Pass 1: Pre-allocate fresh caller instruction indices for every reachable callee inst.
        var next_arg: usize = 0;
        try ctx.allocForCalleeBody(&cached.air, cached.air.getMainBody(), call_args, cached.arg_param_indices, &next_arg, inst_map);

        // Pass 2: Clone and remap all instructions and control-flow bodies.
        const new_block_payload = try ctx.cloneBodyAsBlock(cached, cached.air.getMainBody(), call_inst, inst_map);

        // Overwrite `call_inst` in-place with `.block`.
        ctx.air_instructions.items(.tag)[@backingInt(call_inst)] = .block;
        ctx.air_instructions.items(.data)[@backingInt(call_inst)] = .{
            .ty_pl = .{
                .ty = Type.fromInterned(cached.ret_ty),
                .payload = new_block_payload,
            },
        };
        ctx.air.instructions = ctx.air_instructions.slice();
    }

    fn allocForCalleeBody(
        ctx: *InlineCtx,
        callee_air: *const Air,
        body: []const Air.Inst.Index,
        call_args: []const Air.Inst.Ref,
        arg_param_indices: []const u32,
        next_arg: *usize,
        inst_map: []Air.Inst.Ref,
    ) Allocator.Error!void {
        const ctags = callee_air.instructions.items(.tag);
        for (body) |cinst| {
            const ci = @backingInt(cinst);
            const ctag = ctags[ci];
            switch (ctag) {
                .arg => {
                    const param_idx = arg_param_indices[next_arg.*];
                    inst_map[ci] = call_args[param_idx];
                    next_arg.* += 1;
                },
                .dbg_stmt, .dbg_empty_stmt, .dbg_var_val, .dbg_var_ptr, .dbg_arg_inline => {
                    inst_map[ci] = .none;
                },
                else => {
                    const new_idx: Air.Inst.Index = @fromBackingInt(@as(u32, @intCast(ctx.air_instructions.len)));
                    try ctx.air_instructions.append(ctx.gpa, .{
                        .tag = switch (ctag) {
                            .ret, .ret_safe, .ret_load => .br,
                            .ret_ptr => .alloc,
                            .dbg_inline_block => .block,
                            else => ctag,
                        },
                        .data = undefined,
                    });
                    inst_map[ci] = new_idx.toRef();

                    switch (ctag) {
                        .block, .loop => try ctx.allocForCalleeBody(callee_air, callee_air.unwrapBlock(cinst).body, call_args, arg_param_indices, next_arg, inst_map),
                        .dbg_inline_block => try ctx.allocForCalleeBody(callee_air, callee_air.unwrapDbgBlock(cinst).body, call_args, arg_param_indices, next_arg, inst_map),
                        .cond_br => {
                            const cb = callee_air.unwrapCondBr(cinst);
                            try ctx.allocForCalleeBody(callee_air, cb.then_body, call_args, arg_param_indices, next_arg, inst_map);
                            try ctx.allocForCalleeBody(callee_air, cb.else_body, call_args, arg_param_indices, next_arg, inst_map);
                        },
                        .switch_br, .loop_switch_br => {
                            const sw = callee_air.unwrapSwitch(cinst);
                            var it = sw.iterateCases();
                            while (it.next()) |case| {
                                try ctx.allocForCalleeBody(callee_air, case.body, call_args, arg_param_indices, next_arg, inst_map);
                            }
                            const eb = it.elseBody();
                            if (eb.len > 0) try ctx.allocForCalleeBody(callee_air, eb, call_args, arg_param_indices, next_arg, inst_map);
                        },
                        .@"try", .try_cold => try ctx.allocForCalleeBody(callee_air, callee_air.unwrapTry(cinst).else_body, call_args, arg_param_indices, next_arg, inst_map),
                        .try_ptr, .try_ptr_cold => try ctx.allocForCalleeBody(callee_air, callee_air.unwrapTryPtr(cinst).else_body, call_args, arg_param_indices, next_arg, inst_map),
                        else => {},
                    }
                },
            }
        }
    }

    fn remapRef(inst_map: []const Air.Inst.Ref, ref: Air.Inst.Ref) Air.Inst.Ref {
        const idx = ref.toIndexAllowNone() orelse return ref;
        const mapped = inst_map[@backingInt(idx)];
        assert(mapped != .none);
        return mapped;
    }

    fn remapIdx(inst_map: []const Air.Inst.Ref, idx: Air.Inst.Index) Air.Inst.Index {
        const mapped = inst_map[@backingInt(idx)];
        return mapped.toIndex().?;
    }

    fn appendBlockExtra(ctx: *InlineCtx, body: []const Air.Inst.Index) Allocator.Error!u32 {
        const start: u32 = @intCast(ctx.air.extra.items.len);
        try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 1 + body.len);
        ctx.air.extra.appendAssumeCapacity(@intCast(body.len));
        ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(body));
        return start;
    }

    fn cloneBody(
        ctx: *InlineCtx,
        cached: *const CachedAir,
        body: []const Air.Inst.Index,
        call_inst: Air.Inst.Index,
        inst_map: []const Air.Inst.Ref,
        out: *std.ArrayListUnmanaged(Air.Inst.Index),
    ) Allocator.Error!void {
        const callee_air = &cached.air;
        const ctags = callee_air.instructions.items(.tag);
        const cdatas = callee_air.instructions.items(.data);
        for (body) |cinst| {
            const ci = @backingInt(cinst);
            const ctag = ctags[ci];
            switch (ctag) {
                .arg, .dbg_stmt, .dbg_empty_stmt, .dbg_var_val, .dbg_var_ptr, .dbg_arg_inline => continue,
                .ret_load => {
                    const mapped_ptr = remapRef(inst_map, cdatas[ci].un_op);
                    const br_val: Air.Inst.Ref = if (cached.ret_opv) |opv|
                        Air.internedToRef(opv)
                    else blk: {
                        const load_idx: Air.Inst.Index = @fromBackingInt(@as(u32, @intCast(ctx.air_instructions.len)));
                        try ctx.air_instructions.append(ctx.gpa, .{
                            .tag = .load,
                            .data = .{ .ty_op = .{
                                .ty = Type.fromInterned(cached.ret_ty),
                                .operand = mapped_ptr,
                            } },
                        });
                        try out.append(ctx.gpa, load_idx);
                        break :blk load_idx.toRef();
                    };
                    const br_idx = inst_map[ci].toIndex().?;
                    ctx.air_instructions.items(.data)[@backingInt(br_idx)] = .{ .br = .{
                        .block_inst = call_inst,
                        .operand = br_val,
                    } };
                    try out.append(ctx.gpa, br_idx);
                    continue;
                },
                else => {},
            }
            const new_idx = inst_map[ci].toIndex().?;
            const new_data = try ctx.cloneInstData(cached, cinst, call_inst, inst_map);
            ctx.air_instructions.items(.data)[@backingInt(new_idx)] = new_data;
            try out.append(ctx.gpa, new_idx);
        }
    }

    fn cloneBodyAsBlock(
        ctx: *InlineCtx,
        cached: *const CachedAir,
        body: []const Air.Inst.Index,
        call_inst: Air.Inst.Index,
        inst_map: []const Air.Inst.Ref,
    ) Allocator.Error!u32 {
        var new_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer new_body.deinit(ctx.gpa);
        try ctx.cloneBody(cached, body, call_inst, inst_map, &new_body);
        return try ctx.appendBlockExtra(new_body.items);
    }

    fn cloneInstData(
        ctx: *InlineCtx,
        cached: *const CachedAir,
        cinst: Air.Inst.Index,
        call_inst: Air.Inst.Index,
        inst_map: []const Air.Inst.Ref,
    ) Allocator.Error!Air.Inst.Data {
        const callee_air = &cached.air;
        const ip = &ctx.zcu.intern_pool;
        const ctag = callee_air.instructions.items(.tag)[@backingInt(cinst)];
        const cdata = callee_air.instructions.items(.data)[@backingInt(cinst)];

        switch (ctag) {
            .ret, .ret_safe => {
                return .{ .br = .{
                    .block_inst = call_inst,
                    .operand = remapRef(inst_map, cdata.un_op),
                } };
            },

            .br, .switch_dispatch => {
                return .{ .br = .{
                    .block_inst = remapIdx(inst_map, cdata.br.block_inst),
                    .operand = remapRef(inst_map, cdata.br.operand),
                } };
            },

            .repeat => {
                return .{ .repeat = .{
                    .loop_inst = remapIdx(inst_map, cdata.repeat.loop_inst),
                } };
            },

            .block, .loop => {
                const payload = try ctx.cloneBodyAsBlock(cached, callee_air.unwrapBlock(cinst).body, call_inst, inst_map);
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = payload } };
            },

            .dbg_inline_block => {
                const payload = try ctx.cloneBodyAsBlock(cached, callee_air.unwrapDbgBlock(cinst).body, call_inst, inst_map);
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = payload } };
            },

            .@"try", .try_cold => {
                const payload = try ctx.cloneBodyAsBlock(cached, callee_air.unwrapTry(cinst).else_body, call_inst, inst_map);
                return .{ .pl_op = .{
                    .operand = remapRef(inst_map, cdata.pl_op.operand),
                    .payload = payload,
                } };
            },

            .try_ptr, .try_ptr_cold => {
                const tr = callee_air.unwrapTryPtr(cinst);
                var new_else: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                defer new_else.deinit(ctx.gpa);
                try ctx.cloneBody(cached, tr.else_body, call_inst, inst_map, &new_else);

                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 2 + new_else.items.len);
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, tr.error_union_ptr)));
                ctx.air.extra.appendAssumeCapacity(@intCast(new_else.items.len));
                ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(new_else.items));
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
            },

            .cond_br => {
                const header = callee_air.extraData(Air.CondBr, cdata.pl_op.payload);
                const cb = callee_air.unwrapCondBr(cinst);
                var new_then: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                defer new_then.deinit(ctx.gpa);
                try ctx.cloneBody(cached, cb.then_body, call_inst, inst_map, &new_then);

                var new_else: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                defer new_else.deinit(ctx.gpa);
                try ctx.cloneBody(cached, cb.else_body, call_inst, inst_map, &new_else);

                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 3 + new_then.items.len + new_else.items.len);
                ctx.air.extra.appendAssumeCapacity(@intCast(new_then.items.len));
                ctx.air.extra.appendAssumeCapacity(@intCast(new_else.items.len));
                ctx.air.extra.appendAssumeCapacity(@bitCast(header.data.branch_hints));
                ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(new_then.items));
                ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(new_else.items));
                return .{ .pl_op = .{
                    .operand = remapRef(inst_map, cdata.pl_op.operand),
                    .payload = start,
                } };
            },

            .switch_br, .loop_switch_br => {
                const sw = callee_air.unwrapSwitch(cinst);
                const cases_len = sw.cases_len;
                const hint_bag_count = @divCeil(cases_len + 1, 10);
                const hints = callee_air.extra.items[sw.branch_hints_start..][0..hint_bag_count];

                const BuiltCase = struct {
                    items: []const Air.Inst.Ref,
                    ranges: []const [2]Air.Inst.Ref,
                    body: std.ArrayListUnmanaged(Air.Inst.Index),
                };
                const built_cases = try ctx.gpa.alloc(BuiltCase, cases_len);
                var built_count: usize = 0;
                defer {
                    for (built_cases[0..built_count]) |*bc| bc.body.deinit(ctx.gpa);
                    ctx.gpa.free(built_cases);
                }

                var it = sw.iterateCases();
                while (it.next()) |case| {
                    var nb: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                    errdefer nb.deinit(ctx.gpa);
                    try ctx.cloneBody(cached, case.body, call_inst, inst_map, &nb);
                    built_cases[built_count] = .{
                        .items = case.items,
                        .ranges = case.ranges,
                        .body = nb,
                    };
                    built_count += 1;
                }

                var new_else: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                defer new_else.deinit(ctx.gpa);
                const eb = it.elseBody();
                if (eb.len > 0) {
                    try ctx.cloneBody(cached, eb, call_inst, inst_map, &new_else);
                }

                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.append(ctx.gpa, cases_len);
                try ctx.air.extra.append(ctx.gpa, @intCast(new_else.items.len));
                try ctx.air.extra.appendSlice(ctx.gpa, hints);
                for (built_cases) |bc| {
                    try ctx.air.extra.append(ctx.gpa, @intCast(bc.items.len));
                    try ctx.air.extra.append(ctx.gpa, @intCast(bc.ranges.len));
                    try ctx.air.extra.append(ctx.gpa, @intCast(bc.body.items.len));
                    for (bc.items) |item| {
                        try ctx.air.extra.append(ctx.gpa, @backingInt(remapRef(inst_map, item)));
                    }
                    for (bc.ranges) |r| {
                        try ctx.air.extra.append(ctx.gpa, @backingInt(remapRef(inst_map, r[0])));
                        try ctx.air.extra.append(ctx.gpa, @backingInt(remapRef(inst_map, r[1])));
                    }
                    try ctx.air.extra.appendSlice(ctx.gpa, @ptrCast(bc.body.items));
                }
                try ctx.air.extra.appendSlice(ctx.gpa, @ptrCast(new_else.items));
                return .{ .pl_op = .{
                    .operand = remapRef(inst_map, cdata.pl_op.operand),
                    .payload = start,
                } };
            },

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
            .div_exact,
            .div_exact_optimized,
            .div_ceil,
            .div_ceil_optimized,
            .rem,
            .rem_optimized,
            .mod,
            .mod_optimized,
            .bit_and,
            .bit_or,
            .xor,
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
            .store,
            .store_safe,
            .array_elem_val,
            .slice_elem_val,
            .ptr_elem_val,
            .shl,
            .shl_exact,
            .shl_sat,
            .shr,
            .shr_exact,
            .atomic_store_unordered,
            .atomic_store_monotonic,
            .atomic_store_release,
            .atomic_store_seq_cst,
            .set_union_tag,
            .min,
            .max,
            .memset,
            .memset_safe,
            .memcpy,
            .memmove,
            .legalize_vec_elem_val,
            => {
                return .{ .bin_op = .{
                    .lhs = remapRef(inst_map, cdata.bin_op.lhs),
                    .rhs = remapRef(inst_map, cdata.bin_op.rhs),
                } };
            },

            .not,
            .bit_cast,
            .bit_cast_safe,
            .ptr_cast,
            .ptr_from_int,
            .int_from_ptr,
            .error_cast,
            .error_from_int,
            .int_from_error,
            .union_from_enum,
            .load,
            .fpext,
            .fptrunc,
            .int_cast,
            .int_cast_safe,
            .trunc,
            .optional_payload,
            .optional_payload_ptr,
            .optional_payload_ptr_set,
            .errunion_payload_ptr_set,
            .wrap_optional,
            .unwrap_errunion_payload,
            .unwrap_errunion_err,
            .unwrap_errunion_payload_ptr,
            .unwrap_errunion_err_ptr,
            .wrap_errunion_payload,
            .wrap_errunion_err,
            .slice_ptr,
            .slice_len,
            .ptr_slice_len_ptr,
            .ptr_slice_ptr_ptr,
            .struct_field_ptr_index_0,
            .struct_field_ptr_index_1,
            .struct_field_ptr_index_2,
            .struct_field_ptr_index_3,
            .array_to_slice,
            .array_to_vector,
            .int_from_float,
            .int_from_float_optimized,
            .int_from_float_safe,
            .int_from_float_optimized_safe,
            .float_from_int,
            .get_union_tag,
            .clz,
            .ctz,
            .popcount,
            .byte_swap,
            .bit_reverse,
            .splat,
            .error_set_has_value,
            .addrspace_cast,
            .abs,
            => {
                return .{ .ty_op = .{
                    .ty = cdata.ty_op.ty,
                    .operand = remapRef(inst_map, cdata.ty_op.operand),
                } };
            },

            .is_null,
            .is_non_null,
            .is_null_ptr,
            .is_non_null_ptr,
            .is_err,
            .is_non_err,
            .is_err_ptr,
            .is_non_err_ptr,
            .is_named_enum_value,
            .tag_name,
            .error_name,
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
            .neg,
            .neg_optimized,
            .cmp_lte_errors_len,
            => {
                return .{ .un_op = remapRef(inst_map, cdata.un_op) };
            },

            .alloc,
            .ret_ptr,
            .breakpoint,
            .wasm_memory_size,
            .runtime_nav_ptr,
            .work_item_id,
            .work_group_size,
            .work_group_id,
            .trap,
            .unreach,
            => return cdata,

            .add_with_overflow,
            .sub_with_overflow,
            .mul_with_overflow,
            .shl_with_overflow,
            .ptr_add,
            .ptr_sub,
            .ptr_elem_ptr,
            .slice_elem_ptr,
            .slice,
            => {
                const bin = callee_air.extraData(Air.Bin, cdata.ty_pl.payload).data;
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 2);
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, bin.lhs)));
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, bin.rhs)));
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
            },

            .select, .mul_add, .legalize_vec_store_elem => {
                const bin = callee_air.extraData(Air.Bin, cdata.pl_op.payload).data;
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 2);
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, bin.lhs)));
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, bin.rhs)));
                return .{ .pl_op = .{
                    .operand = remapRef(inst_map, cdata.pl_op.operand),
                    .payload = start,
                } };
            },

            .call, .call_never_tail, .call_never_inline => {
                const call = callee_air.unwrapCall(cinst);
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 1 + call.args.len);
                ctx.air.extra.appendAssumeCapacity(@intCast(call.args.len));
                for (call.args) |arg_ref| {
                    ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, arg_ref)));
                }
                return .{ .pl_op = .{
                    .operand = remapRef(inst_map, cdata.pl_op.operand),
                    .payload = start,
                } };
            },

            .cmp_vector, .cmp_vector_optimized => {
                const old_p = cdata.ty_pl.payload;
                const lhs: Air.Inst.Ref = @fromBackingInt(callee_air.extra.items[old_p]);
                const rhs: Air.Inst.Ref = @fromBackingInt(callee_air.extra.items[old_p + 1]);
                const op_raw: u32 = callee_air.extra.items[old_p + 2];
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 3);
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, lhs)));
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, rhs)));
                ctx.air.extra.appendAssumeCapacity(op_raw);
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
            },

            .aggregate_init => {
                const len = @as(usize, @intCast(cdata.ty_pl.ty.arrayLenIp(ip)));
                const elems: []const Air.Inst.Ref = @ptrCast(callee_air.extra.items[cdata.ty_pl.payload..][0..len]);
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, len);
                for (elems) |e| {
                    ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, e)));
                }
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
            },

            .union_init => {
                const old_p = cdata.ty_pl.payload;
                const field_index = callee_air.extra.items[old_p];
                const init_ref: Air.Inst.Ref = @fromBackingInt(callee_air.extra.items[old_p + 1]);
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 2);
                ctx.air.extra.appendAssumeCapacity(field_index);
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, init_ref)));
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
            },

            .struct_field_ptr, .agg_field_val, .spirv_runtime_array_len, .field_parent_ptr => {
                const old_p = cdata.ty_pl.payload;
                const op_ref: Air.Inst.Ref = @fromBackingInt(callee_air.extra.items[old_p]);
                const field_index = callee_air.extra.items[old_p + 1];
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 2);
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, op_ref)));
                ctx.air.extra.appendAssumeCapacity(field_index);
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
            },

            .reduce, .reduce_optimized => {
                return .{ .reduce = .{
                    .operand = remapRef(inst_map, cdata.reduce.operand),
                    .operation = cdata.reduce.operation,
                } };
            },

            .prefetch => {
                var pf = cdata.prefetch;
                pf.ptr = remapRef(inst_map, pf.ptr);
                return .{ .prefetch = pf };
            },

            .atomic_load => {
                var al = cdata.atomic_load;
                al.ptr = remapRef(inst_map, al.ptr);
                return .{ .atomic_load = al };
            },

            .wasm_memory_grow => {
                return .{ .pl_op = .{
                    .operand = remapRef(inst_map, cdata.pl_op.operand),
                    .payload = cdata.pl_op.payload,
                } };
            },

            else => unreachable, // Excluded by `isTagCloneableForInline` or skipped above.
        }
    }
};
