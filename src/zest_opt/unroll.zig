//! Pure-AIR counted-loop unrolling (full unroll for small constant trips, 4x otherwise) for ZestOpt.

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
const inline_pass = @import("inline.zig");

// ============================================================================
// Pure-AIR 4x Counted-Loop Unrolling (runs before forwardBody + DSE + LICM)
// ============================================================================

const UNROLL_FACTOR: usize = 4;
const MAX_FULL_UNROLL_TRIPS: u64 = 8;
const MAX_FULL_UNROLL_TOTAL_INSTS: usize = 256;
const MAX_UNROLL_BODY_INSTS: usize = 64;
const MAX_SPLIT_REDUCTIONS: usize = 2;

pub fn unrollCountedLoops(pt: Zcu.PerThread, air: *Air, full_unroll_only: bool) Allocator.Error!void {
    const zcu = pt.zcu;
    const gpa = zcu.gpa;
    const orig_len = air.instructions.len;
    if (orig_len == 0) return;

    // Fast pre-check: skip bitset allocations, escape analysis, and body walks on
    // loop-free functions (the vast majority of small helpers and test wrappers).
    var has_loop = false;
    for (air.instructions.items(.tag)) |tag| {
        if (tag == .loop) {
            has_loop = true;
            break;
        }
    }
    if (!has_loop) return;

    var counter_allocs = try std.DynamicBitSetUnmanaged.initEmpty(gpa, orig_len);
    defer counter_allocs.deinit(gpa);

    var reduction_allocs = try std.DynamicBitSetUnmanaged.initEmpty(gpa, orig_len);
    defer reduction_allocs.deinit(gpa);

    var slice_allocs = try std.DynamicBitSetUnmanaged.initEmpty(gpa, orig_len);
    defer slice_allocs.deinit(gpa);

    var uctx: UnrollCtx = .{
        .pt = pt,
        .zcu = zcu,
        .gpa = gpa,
        .air = air,
        .air_instructions = air.instructions.toMultiArrayList(),
        .counter_allocs = counter_allocs,
        .reduction_allocs = reduction_allocs,
        .slice_allocs = slice_allocs,
        .const_alias_of = .empty,
        .slice_len_ptr_of = .empty,
        .full_unroll_only = full_unroll_only,
    };
    defer {
        air.instructions = uctx.air_instructions.slice();
        uctx.const_alias_of.deinit(gpa);
        uctx.slice_len_ptr_of.deinit(gpa);
    }

    // Step 1: Identify non-escaped unsigned 32-bit / 64-bit integer `.alloc`s and slice `.alloc`s.
    try uctx.findCounterAllocs();

    // Step 2: Walk the main body and unroll canonical inner counted loops
    // (full unrolling for small constant trip counts 1..8, 4x unrolling otherwise).
    var known_init: std.AutoHashMapUnmanaged(Air.Inst.Index, u64) = .empty;
    defer known_init.deinit(gpa);
    try uctx.visitBody(air.getMainBody(), &known_init);
}

const UnrollCtx = struct {
    pt: Zcu.PerThread,
    zcu: *Zcu,
    gpa: Allocator,
    air: *Air,
    air_instructions: std.MultiArrayList(Air.Inst),
    counter_allocs: std.DynamicBitSetUnmanaged,
    reduction_allocs: std.DynamicBitSetUnmanaged,
    slice_allocs: std.DynamicBitSetUnmanaged,
    const_alias_of: std.AutoHashMapUnmanaged(Air.Inst.Index, Air.Inst.Index),
    slice_len_ptr_of: std.AutoHashMapUnmanaged(Air.Inst.Index, Air.Inst.Index),
    full_unroll_only: bool = false,

    fn findCounterAllocs(uctx: *UnrollCtx) Allocator.Error!void {
        const zcu = uctx.zcu;
        const tags = uctx.air.instructions.items(.tag);
        const datas = uctx.air.instructions.items(.data);

        for (tags, 0..) |tag, i| {
            if (tag == .alloc) {
                const ptr_ty = datas[i].ty;
                if (ptr_ty.zigTypeTag(zcu) == .pointer and
                    ptr_ty.ptrSize(zcu) == .one and
                    !ptr_ty.isVolatilePtr(zcu))
                {
                    const child_ty = ptr_ty.childType(zcu);
                    if (child_ty.zigTypeTag(zcu) == .int) {
                        const info = child_ty.intInfo(zcu);
                        if (info.signedness == .unsigned and (info.bits == 32 or info.bits == 64)) {
                            uctx.counter_allocs.set(i);
                        }
                        if (info.bits == 8 or info.bits == 16 or info.bits == 32 or info.bits == 64) {
                            uctx.reduction_allocs.set(i);
                        }
                    } else if (child_ty.zigTypeTag(zcu) == .pointer and child_ty.ptrSize(zcu) == .slice) {
                        uctx.slice_allocs.set(i);
                    }
                }
            }
        }
        try uctx.scanCounterEscapes(uctx.air.getMainBody());
    }

    fn markCounterEscaped(uctx: *UnrollCtx, ref: Air.Inst.Ref) void {
        const idx = ref.toIndexAllowNone() orelse return;
        const raw = @backingInt(idx);
        if (raw < uctx.counter_allocs.bit_length) {
            uctx.counter_allocs.unset(raw);
            uctx.reduction_allocs.unset(raw);
            uctx.slice_allocs.unset(raw);
        }
        if (uctx.const_alias_of.get(idx)) |alloc_idx| {
            if (@backingInt(alloc_idx) < uctx.counter_allocs.bit_length) {
                uctx.counter_allocs.unset(@backingInt(alloc_idx));
                uctx.reduction_allocs.unset(@backingInt(alloc_idx));
                uctx.slice_allocs.unset(@backingInt(alloc_idx));
            }
        }
        if (uctx.slice_len_ptr_of.get(idx)) |alloc_idx| {
            if (@backingInt(alloc_idx) < uctx.slice_allocs.bit_length) {
                uctx.slice_allocs.unset(@backingInt(alloc_idx));
            }
        }
    }

    fn markCounterEscapedCb(uctx: *UnrollCtx, ref_ptr: *Air.Inst.Ref) void {
        uctx.markCounterEscaped(ref_ptr.*);
    }

    fn scanCounterEscapes(uctx: *UnrollCtx, body: []const Air.Inst.Index) Allocator.Error!void {
        const zcu = uctx.zcu;
        const tags = uctx.air.instructions.items(.tag);
        const datas = uctx.air.instructions.items(.data);

        for (body) |inst| {
            switch (tags[@backingInt(inst)]) {
                .store, .store_safe => {
                    const bin = datas[@backingInt(inst)].bin_op;
                    uctx.markCounterEscaped(bin.rhs);
                    if (bin.lhs.toIndexAllowNone()) |lhs_idx| {
                        if (uctx.const_alias_of.get(lhs_idx)) |alloc_idx| {
                            uctx.counter_allocs.unset(@backingInt(alloc_idx));
                            uctx.reduction_allocs.unset(@backingInt(alloc_idx));
                            uctx.slice_allocs.unset(@backingInt(alloc_idx));
                        }
                        if (uctx.slice_len_ptr_of.get(lhs_idx)) |alloc_idx| {
                            uctx.slice_allocs.unset(@backingInt(alloc_idx));
                        }
                    }
                },
                .load, .dbg_var_ptr => {},
                .ptr_cast => {
                    const ty_op = datas[@backingInt(inst)].ty_op;
                    if (ty_op.operand.toIndexAllowNone()) |op_idx| {
                        const base: ?Air.Inst.Index = if (@backingInt(op_idx) < uctx.counter_allocs.bit_length and
                            (uctx.counter_allocs.isSet(@backingInt(op_idx)) or
                                uctx.reduction_allocs.isSet(@backingInt(op_idx)) or
                                uctx.slice_allocs.isSet(@backingInt(op_idx))))
                            op_idx
                        else
                            uctx.const_alias_of.get(op_idx);
                        if (base) |alloc_idx| {
                            const alloc_ptr_ty = datas[@backingInt(alloc_idx)].ty;
                            if (fold.isPlainPtr(zcu, ty_op.ty) and
                                ty_op.ty.ptrSize(zcu) == .one and
                                ty_op.ty.isConstPtr(zcu) and
                                !ty_op.ty.isVolatilePtr(zcu) and
                                ty_op.ty.childType(zcu).toIntern() == alloc_ptr_ty.childType(zcu).toIntern())
                            {
                                try uctx.const_alias_of.put(uctx.gpa, inst, alloc_idx);
                                continue;
                            }
                        }
                    }
                    uctx.markCounterEscaped(ty_op.operand);
                },
                .ptr_slice_len_ptr => {
                    const ty_op = datas[@backingInt(inst)].ty_op;
                    if (ty_op.operand.toIndexAllowNone()) |op_idx| {
                        const base: ?Air.Inst.Index = if (@backingInt(op_idx) < uctx.slice_allocs.bit_length and uctx.slice_allocs.isSet(@backingInt(op_idx)))
                            op_idx
                        else
                            uctx.const_alias_of.get(op_idx);
                        if (base) |alloc_idx| {
                            if (ty_op.ty.zigTypeTag(zcu) == .pointer and
                                ty_op.ty.ptrSize(zcu) == .one and
                                ty_op.ty.isConstPtr(zcu) and
                                !ty_op.ty.isVolatilePtr(zcu))
                            {
                                try uctx.slice_len_ptr_of.put(uctx.gpa, inst, alloc_idx);
                                continue;
                            }
                        }
                    }
                    uctx.markCounterEscaped(ty_op.operand);
                },
                .block, .loop => try uctx.scanCounterEscapes(uctx.air.unwrapBlock(inst).body),
                .dbg_inline_block => try uctx.scanCounterEscapes(uctx.air.unwrapDbgBlock(inst).body),
                .cond_br => {
                    const cb = uctx.air.unwrapCondBr(inst);
                    uctx.markCounterEscaped(cb.condition);
                    try uctx.scanCounterEscapes(cb.then_body);
                    try uctx.scanCounterEscapes(cb.else_body);
                },
                .switch_br, .loop_switch_br => {
                    const sw = uctx.air.unwrapSwitch(inst);
                    uctx.markCounterEscaped(sw.operand);
                    var it = sw.iterateCases();
                    while (it.next()) |case| try uctx.scanCounterEscapes(case.body);
                    const eb = it.elseBody();
                    if (eb.len > 0) try uctx.scanCounterEscapes(eb);
                },
                .@"try", .try_cold => {
                    const tr = uctx.air.unwrapTry(inst);
                    uctx.markCounterEscaped(tr.error_union);
                    try uctx.scanCounterEscapes(tr.else_body);
                },
                .try_ptr, .try_ptr_cold => {
                    const tr = uctx.air.unwrapTryPtr(inst);
                    uctx.markCounterEscaped(tr.error_union_ptr);
                    try uctx.scanCounterEscapes(tr.else_body);
                },
                else => {
                    air_walk.forEachOperandAir(zcu, uctx.air, inst, uctx, markCounterEscapedCb);
                },
            }
        }
    }

    fn resolveCounterAlloc(uctx: *const UnrollCtx, ref: Air.Inst.Ref) ?Air.Inst.Index {
        const idx = ref.toIndexAllowNone() orelse return null;
        const raw = @backingInt(idx);
        if (raw < uctx.counter_allocs.bit_length and uctx.counter_allocs.isSet(raw)) return idx;
        if (uctx.const_alias_of.get(idx)) |alloc_idx| {
            if (@backingInt(alloc_idx) < uctx.counter_allocs.bit_length and uctx.counter_allocs.isSet(@backingInt(alloc_idx))) {
                return alloc_idx;
            }
        }
        return null;
    }

    fn resolveReductionAlloc(uctx: *const UnrollCtx, ref: Air.Inst.Ref) ?Air.Inst.Index {
        const idx = ref.toIndexAllowNone() orelse return null;
        const raw = @backingInt(idx);
        if (raw < uctx.reduction_allocs.bit_length and uctx.reduction_allocs.isSet(raw)) return idx;
        if (uctx.const_alias_of.get(idx)) |alloc_idx| {
            if (@backingInt(alloc_idx) < uctx.reduction_allocs.bit_length and uctx.reduction_allocs.isSet(@backingInt(alloc_idx))) {
                return alloc_idx;
            }
        }
        return null;
    }

    const ReductionInfo = struct {
        alloc: Air.Inst.Index,
        elem_ty: Type,
        op_tag: Air.Inst.Tag,
        acc_load: Air.Inst.Index,
        red_op: Air.Inst.Index,
        acc_store: Air.Inst.Index,
        alias_inst: ?Air.Inst.Index,
        rhs_ref: Air.Inst.Ref,
    };

    const RedVerifyCtx = struct {
        uctx: *const UnrollCtx,
        acc: Air.Inst.Index,
        acc_load: Air.Inst.Index,
        red_op: Air.Inst.Index,
        acc_store: Air.Inst.Index,
        alias_inst: ?Air.Inst.Index,
        cur_inst: Air.Inst.Index = undefined,
        ok: bool = true,

        fn checkOperandCb(self: *RedVerifyCtx, ref_ptr: *Air.Inst.Ref) void {
            if (!self.ok) return;
            const ref = ref_ptr.*;
            const idx = ref.toIndexAllowNone() orelse return;
            const cur = self.cur_inst;
            const cur_tag = self.uctx.air.instructions.items(.tag)[@backingInt(cur)];
            if (cur_tag == .dbg_var_val or cur_tag == .dbg_var_ptr or cur_tag == .dbg_arg_inline) return;

            if (self.uctx.resolveReductionAlloc(ref)) |resolved| {
                if (resolved == self.acc) {
                    if (cur == self.acc_store and ref == self.acc.toRef()) return;
                    if (cur == self.acc_load) return;
                    if (self.alias_inst) |a| {
                        if (cur == a) return;
                    }
                    self.ok = false;
                    return;
                }
            }
            if (idx == self.acc_load) {
                if (cur != self.red_op) self.ok = false;
                return;
            }
            if (idx == self.red_op) {
                if (cur != self.acc_store) self.ok = false;
                return;
            }
            if (self.alias_inst) |a| {
                if (idx == a and cur != self.acc_load) {
                    self.ok = false;
                    return;
                }
            }
        }

        fn scanBody(self: *RedVerifyCtx, body: []const Air.Inst.Index) void {
            if (!self.ok) return;
            const zcu = self.uctx.zcu;
            const tags = self.uctx.air.instructions.items(.tag);
            for (body) |inst| {
                self.cur_inst = inst;
                air_walk.forEachOperandAir(zcu, self.uctx.air, inst, self, checkOperandCb);
                if (!self.ok) return;
                switch (tags[@backingInt(inst)]) {
                    .block => self.scanBody(self.uctx.air.unwrapBlock(inst).body),
                    .dbg_inline_block => self.scanBody(self.uctx.air.unwrapDbgBlock(inst).body),
                    .cond_br => {
                        const cb = self.uctx.air.unwrapCondBr(inst);
                        self.scanBody(cb.then_body);
                        self.scanBody(cb.else_body);
                    },
                    .switch_br => {
                        const sw = self.uctx.air.unwrapSwitch(inst);
                        var it = sw.iterateCases();
                        while (it.next()) |case| self.scanBody(case.body);
                        const eb = it.elseBody();
                        if (eb.len > 0) self.scanBody(eb);
                    },
                    else => {},
                }
                if (!self.ok) return;
            }
        }
    };

    fn detectReductions(
        uctx: *const UnrollCtx,
        i_alloc: Air.Inst.Index,
        header_insts: []const Air.Inst.Index,
        iter_body: []const Air.Inst.Index,
        out: *[MAX_SPLIT_REDUCTIONS]ReductionInfo,
    ) usize {
        const zcu = uctx.zcu;
        const ip = &zcu.intern_pool;
        const tags = uctx.air.instructions.items(.tag);
        const datas = uctx.air.instructions.items(.data);
        var count: usize = 0;

        for (iter_body) |inst| {
            if (count >= MAX_SPLIT_REDUCTIONS) break;
            const tag = tags[@backingInt(inst)];
            if (tag != .store and tag != .store_safe) continue;
            const store_bin = datas[@backingInt(inst)].bin_op;
            const acc = store_bin.lhs.toIndexAllowNone() orelse continue;
            const acc_raw = @backingInt(acc);
            if (acc == i_alloc) continue;
            if (acc_raw >= uctx.reduction_allocs.bit_length or !uctx.reduction_allocs.isSet(acc_raw)) continue;
            if (sliceContains(iter_body, acc)) continue;

            // Avoid duplicate entries for the same accumulator.
            var dup = false;
            for (out[0..count]) |existing| {
                if (existing.alloc == acc) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;

            const red_op = store_bin.rhs.toIndexAllowNone() orelse continue;
            if (!sliceContains(iter_body, red_op)) continue;
            const op_tag = tags[@backingInt(red_op)];
            switch (op_tag) {
                .add_wrap, .xor, .bit_or, .bit_and => {},
                else => continue,
            }

            const ptr_ty = datas[acc_raw].ty;
            const elem_ty = ptr_ty.childType(zcu);
            if (uctx.air.typeOf(red_op.toRef(), ip).toIntern() != elem_ty.toIntern()) continue;

            const op_bin = datas[@backingInt(red_op)].bin_op;
            if (op_bin.lhs == op_bin.rhs) continue;

            var acc_load_opt: ?Air.Inst.Index = null;
            var alias_opt: ?Air.Inst.Index = null;
            var rhs_ref: Air.Inst.Ref = .none;
            for ([2]struct { cand: Air.Inst.Ref, other: Air.Inst.Ref }{
                .{ .cand = op_bin.lhs, .other = op_bin.rhs },
                .{ .cand = op_bin.rhs, .other = op_bin.lhs },
            }) |pair| {
                const cand_idx = pair.cand.toIndexAllowNone() orelse continue;
                if (!sliceContains(iter_body, cand_idx)) continue;
                if (tags[@backingInt(cand_idx)] != .load) continue;
                const load_op = datas[@backingInt(cand_idx)].ty_op.operand;
                if (load_op == acc.toRef()) {
                    acc_load_opt = cand_idx;
                    alias_opt = null;
                    rhs_ref = pair.other;
                    break;
                } else if (load_op.toIndexAllowNone()) |alias_idx| {
                    if (sliceContains(iter_body, alias_idx) and
                        tags[@backingInt(alias_idx)] == .ptr_cast and
                        datas[@backingInt(alias_idx)].ty_op.operand == acc.toRef())
                    {
                        acc_load_opt = cand_idx;
                        alias_opt = alias_idx;
                        rhs_ref = pair.other;
                        break;
                    }
                }
            }
            const acc_load = acc_load_opt orelse continue;

            // Verify `acc` is not referenced in `header_insts` and that `acc`, `acc_load`,
            // `red_op`, and optional `alias_opt` have no other uses anywhere in `iter_body`.
            var vctx: RedVerifyCtx = .{
                .uctx = uctx,
                .acc = acc,
                .acc_load = acc_load,
                .red_op = red_op,
                .acc_store = inst,
                .alias_inst = alias_opt,
            };
            vctx.scanBody(header_insts);
            vctx.scanBody(iter_body);
            if (!vctx.ok) continue;

            out[count] = .{
                .alloc = acc,
                .elem_ty = elem_ty,
                .op_tag = op_tag,
                .acc_load = acc_load,
                .red_op = red_op,
                .acc_store = inst,
                .alias_inst = alias_opt,
                .rhs_ref = rhs_ref,
            };
            count += 1;
        }
        return count;
    }

    const VecReductionInfo = struct {
        red: ReductionInfo,
        /// Base slice or many/c-pointer source:
        /// - If `base_alloc != null`: load from this loop-invariant `.alloc` (e.g. `*[]const T` or `*[*]const T`).
        /// - Else: use `base_ref` directly (defined outside the loop).
        base_alloc: ?Air.Inst.Index,
        base_ref: Air.Inst.Ref,
        base_ty: Type,
    };

    fn isLoopIndexRef(
        uctx: *const UnrollCtx,
        ref: Air.Inst.Ref,
        i_alloc: Air.Inst.Index,
        header_insts: []const Air.Inst.Index,
        iter_body: []const Air.Inst.Index,
    ) bool {
        const idx = ref.toIndexAllowNone() orelse return false;
        const tags = uctx.air.instructions.items(.tag);
        const datas = uctx.air.instructions.items(.data);
        var cur = idx;
        var depth: u32 = 0;
        while (depth < 4) : (depth += 1) {
            if (!sliceContains(header_insts, cur) and !sliceContains(iter_body, cur)) return false;
            switch (tags[@backingInt(cur)]) {
                .load => {
                    const op = datas[@backingInt(cur)].ty_op.operand;
                    if (op == i_alloc.toRef()) return true;
                    if (op.toIndexAllowNone()) |alias_idx| {
                        if (uctx.const_alias_of.get(alias_idx) == i_alloc) return true;
                    }
                    return false;
                },
                .bit_cast, .int_cast => {
                    cur = datas[@backingInt(cur)].ty_op.operand.toIndexAllowNone() orelse return false;
                },
                else => return false,
            }
        }
        return false;
    }

    fn isSimpleElementwiseStoreLoop(
        uctx: *const UnrollCtx,
        i_alloc: Air.Inst.Index,
        inc_store: Air.Inst.Index,
        iter_body: []const Air.Inst.Index,
    ) bool {
        _ = i_alloc;
        const zcu = uctx.zcu;
        const ip = &zcu.intern_pool;
        const tags = uctx.air.instructions.items(.tag);
        const datas = uctx.air.instructions.items(.data);
        var data_stores: usize = 0;
        for (iter_body) |inst| {
            if (inst == inc_store) continue;
            const tag = tags[@backingInt(inst)];
            switch (tag) {
                .cond_br, .switch_br, .loop_switch_br, .block, .dbg_inline_block, .call, .call_always_tail, .call_never_tail, .call_never_inline => return false,
                .store, .store_safe => {
                    const bin = datas[@backingInt(inst)].bin_op;
                    const vty = uctx.air.typeOf(bin.rhs, ip);
                    const ok_ty = switch (vty.zigTypeTag(zcu)) {
                        .int => blk: {
                            const b = vty.intInfo(zcu).bits;
                            break :blk b == 8 or b == 16 or b == 32 or b == 64;
                        },
                        .float => blk: {
                            const b = vty.floatBits(zcu.getTarget());
                            break :blk b == 32 or b == 64;
                        },
                        else => false,
                    };
                    if (!ok_ty) return false;
                    data_stores += 1;
                    if (data_stores > 1) return false;
                },
                else => {},
            }
        }
        return data_stores == 1;
    }

    fn bodyHasNoStoresOrCalls(uctx: *const UnrollCtx, body: []const Air.Inst.Index) bool {
        const tags = uctx.air.instructions.items(.tag);
        for (body) |inst| {
            switch (tags[@backingInt(inst)]) {
                .store,
                .store_safe,
                .call,
                .call_always_tail,
                .call_never_tail,
                .call_never_inline,
                .loop,
                .switch_br,
                .loop_switch_br,
                => return false,
                .block => if (!uctx.bodyHasNoStoresOrCalls(uctx.air.unwrapBlock(inst).body)) return false,
                .dbg_inline_block => if (!uctx.bodyHasNoStoresOrCalls(uctx.air.unwrapDbgBlock(inst).body)) return false,
                .cond_br => {
                    const cb = uctx.air.unwrapCondBr(inst);
                    if (!uctx.bodyHasNoStoresOrCalls(cb.then_body)) return false;
                    if (!uctx.bodyHasNoStoresOrCalls(cb.else_body)) return false;
                },
                else => {},
            }
        }
        return true;
    }

    fn condTestsByteLoad(uctx: *const UnrollCtx, cond_ref: Air.Inst.Ref, byte_load: Air.Inst.Index, depth: u8) bool {
        if (depth >= 6) return false;
        const idx = cond_ref.toIndexAllowNone() orelse return false;
        const tags = uctx.air.instructions.items(.tag);
        const datas = uctx.air.instructions.items(.data);
        switch (tags[@backingInt(idx)]) {
            .cmp_eq, .cmp_eq_optimized, .cmp_neq, .cmp_neq_optimized, .cmp_lt, .cmp_lt_optimized, .cmp_lte, .cmp_lte_optimized, .cmp_gt, .cmp_gt_optimized, .cmp_gte, .cmp_gte_optimized => {
                const bin = datas[@backingInt(idx)].bin_op;
                return bin.lhs.toIndexAllowNone() == byte_load or bin.rhs.toIndexAllowNone() == byte_load;
            },
            .not => return uctx.condTestsByteLoad(datas[@backingInt(idx)].ty_op.operand, byte_load, depth + 1),
            .bit_or, .bit_and => {
                const bin = datas[@backingInt(idx)].bin_op;
                return uctx.condTestsByteLoad(bin.lhs, byte_load, depth + 1) or
                    uctx.condTestsByteLoad(bin.rhs, byte_load, depth + 1);
            },
            .block => {
                const blk_body = uctx.air.unwrapBlock(idx).body;
                if (!uctx.bodyHasNoStoresOrCalls(blk_body)) return false;
                for (blk_body) |bi| {
                    if (tags[@backingInt(bi)] == .cond_br) {
                        const cb = uctx.air.unwrapCondBr(bi);
                        if (uctx.condTestsByteLoad(cb.condition, byte_load, depth + 1)) return true;
                    }
                }
                return false;
            },
            else => return false,
        }
    }

    const FastArmScanState = struct {
        byte_load: ?Air.Inst.Index = null,
        guard_cb: ?Air.Inst.Index = null,
        ok: bool = true,
    };

    fn scanFastArmBody(
        uctx: *const UnrollCtx,
        inc_store: Air.Inst.Index,
        body: []const Air.Inst.Index,
        state: *FastArmScanState,
        depth: u8,
    ) void {
        if (!state.ok or depth >= 4) {
            state.ok = false;
            return;
        }
        const zcu = uctx.zcu;
        const ip = &zcu.intern_pool;
        const tags = uctx.air.instructions.items(.tag);
        const datas = uctx.air.instructions.items(.data);

        for (body) |inst| {
            if (!state.ok) return;
            if (inst == inc_store) continue;
            switch (tags[@backingInt(inst)]) {
                .store,
                .store_safe,
                .call,
                .call_always_tail,
                .call_never_tail,
                .call_never_inline,
                .switch_br,
                .loop_switch_br,
                .loop,
                => {
                    state.ok = false;
                    return;
                },
                .slice_elem_val, .ptr_elem_val => {
                    const ty = uctx.air.typeOfIndex(inst, ip);
                    if (ty.zigTypeTag(zcu) == .int and ty.intInfo(zcu).bits == 8 and ty.intInfo(zcu).signedness == .unsigned) {
                        if (state.byte_load != null) {
                            state.ok = false;
                            return;
                        }
                        state.byte_load = inst;
                    }
                },
                .load => {
                    const ty = uctx.air.typeOfIndex(inst, ip);
                    if (ty.zigTypeTag(zcu) == .int and ty.intInfo(zcu).bits == 8 and ty.intInfo(zcu).signedness == .unsigned) {
                        const ptr_idx = datas[@backingInt(inst)].ty_op.operand.toIndexAllowNone();
                        if (ptr_idx != null and tags[@backingInt(ptr_idx.?)] != .alloc) {
                            if (state.byte_load != null) {
                                state.ok = false;
                                return;
                            }
                            state.byte_load = inst;
                        }
                    }
                },
                .cond_br => {
                    if (state.guard_cb != null) {
                        state.ok = false;
                        return;
                    }
                    state.guard_cb = inst;
                },
                .block => {
                    const blk_ty = uctx.air.typeOfIndex(inst, ip);
                    const bbody = uctx.air.unwrapBlock(inst).body;
                    // Pure value-producing blocks (e.g. `bool` short-circuit `or`/`and` blocks)
                    // are inspected via `condTestsByteLoad`; void statement blocks (e.g. Zig's
                    // `continue` block and `if` block) are walked directly.
                    if (blk_ty.toIntern() == .void_type) {
                        uctx.scanFastArmBody(inc_store, bbody, state, depth + 1);
                    } else if (!uctx.bodyHasNoStoresOrCalls(bbody)) {
                        state.ok = false;
                        return;
                    }
                },
                .dbg_inline_block => {
                    const blk_ty = uctx.air.typeOfIndex(inst, ip);
                    const bbody = uctx.air.unwrapDbgBlock(inst).body;
                    if (blk_ty.toIntern() == .void_type) {
                        uctx.scanFastArmBody(inc_store, bbody, state, depth + 1);
                    } else if (!uctx.bodyHasNoStoresOrCalls(bbody)) {
                        state.ok = false;
                        return;
                    }
                },
                else => {},
            }
        }
    }

    /// Returns true when `iter_body` is a stride-1 `u8` byte-scanning loop with a pure
    /// fast arm (no top-level stores other than `inc_store`, a single `u8` element load,
    /// and a branch guard comparing that `u8` load where at least one arm has zero stores
    /// or calls — e.g. `scanLines`, `memchr`, `countJsonEscapes`).
    ///
    /// Why: Leaving such loops un-unrolled at AIR level lets `zest_ssa/vec_loop.zig`'s
    /// `vectorizeFastArmLoop` vectorize the full loop into 16B/32B `vmovemask` + `ctz`
    /// SIMD chunks instead of unrolling the main loop 4x scalar.
    fn isFastArmByteScanLoop(
        uctx: *const UnrollCtx,
        inc_store: Air.Inst.Index,
        iter_body: []const Air.Inst.Index,
    ) bool {
        var state: FastArmScanState = .{};
        uctx.scanFastArmBody(inc_store, iter_body, &state, 0);
        if (!state.ok) return false;
        const bl = state.byte_load orelse return false;
        const gcb = state.guard_cb orelse return false;
        const cb = uctx.air.unwrapCondBr(gcb);
        if (!uctx.condTestsByteLoad(cb.condition, bl, 0)) return false;
        return uctx.bodyHasNoStoresOrCalls(cb.then_body) or uctx.bodyHasNoStoresOrCalls(cb.else_body);
    }

    fn detectVecReduction(
        uctx: *const UnrollCtx,
        i_alloc: Air.Inst.Index,
        inc_store: Air.Inst.Index,
        header_insts: []const Air.Inst.Index,
        iter_body: []const Air.Inst.Index,
        red: ReductionInfo,
    ) ?VecReductionInfo {
        const zcu = uctx.zcu;
        const ip = &zcu.intern_pool;
        const target = zcu.getTarget();
        const ssa_enabled = if (zcu.comp.environ_map.get("ZEST_SSA")) |v|
            !std.mem.eql(u8, v, "0")
        else
            true;
        const is_aarch64_neon = target.cpu.arch == .aarch64 and
            target.cpu.has(.aarch64, .fp_armv8) and
            target.cpu.has(.aarch64, .neon);
        // Only treat AArch64 NEON integer reductions as vectorizable when ZestSSA
        // is active, so `ZEST_SSA=0` never enters the x86-oriented AIR vector path.
        if (target.cpu.arch != .x86_64 and !(ssa_enabled and is_aarch64_neon)) return null;

        const elem_ty = red.elem_ty;
        if (elem_ty.zigTypeTag(zcu) != .int) return null;
        const elem_bits = elem_ty.intInfo(zcu).bits;
        if (is_aarch64_neon) {
            if (elem_bits != 8 and elem_bits != 16 and elem_bits != 32 and elem_bits != 64) return null;
        } else if (elem_bits == 64) {
            if (!target.cpu.has(.x86, .avx2)) return null;
        } else if (elem_bits == 32) {
            if (!target.cpu.has(.x86, .sse2)) return null;
        } else return null;

        const tags = uctx.air.instructions.items(.tag);
        const datas = uctx.air.instructions.items(.data);

        // Verify `iter_body` has NO side effects or control flow other than `red.acc_store` and `inc_store`.
        for (iter_body) |inst| {
            if (inst == red.acc_store or inst == inc_store) continue;
            switch (tags[@backingInt(inst)]) {
                .dbg_stmt,
                .dbg_empty_stmt,
                .dbg_var_ptr,
                .dbg_var_val,
                .dbg_arg_inline,
                .load,
                .ptr_cast,
                .bit_cast,
                .int_cast,
                .slice_ptr,
                .slice_len,
                .ptr_slice_ptr_ptr,
                .ptr_slice_len_ptr,
                .slice_elem_val,
                .ptr_elem_val,
                .slice_elem_ptr,
                .ptr_elem_ptr,
                .ptr_add,
                .add,
                .add_optimized,
                .add_wrap,
                .xor,
                .bit_or,
                .bit_and,
                => {},
                else => return null,
            }
        }

        // Match `red.rhs_ref` as a contiguous stride-1 load `base[i]`.
        const rhs_idx = red.rhs_ref.toIndexAllowNone() orelse return null;
        if (!sliceContains(iter_body, rhs_idx)) return null;

        var raw_base_ref: Air.Inst.Ref = .none;
        var idx_ref: Air.Inst.Ref = .none;
        switch (tags[@backingInt(rhs_idx)]) {
            .slice_elem_val, .ptr_elem_val => {
                const bin = datas[@backingInt(rhs_idx)].bin_op;
                raw_base_ref = bin.lhs;
                idx_ref = bin.rhs;
            },
            .load => {
                const ptr_idx = datas[@backingInt(rhs_idx)].ty_op.operand.toIndexAllowNone() orelse return null;
                if (!sliceContains(iter_body, ptr_idx)) return null;
                switch (tags[@backingInt(ptr_idx)]) {
                    .slice_elem_ptr, .ptr_elem_ptr, .ptr_add => {
                        const extra = uctx.air.extraData(Air.Bin, datas[@backingInt(ptr_idx)].ty_pl.payload).data;
                        raw_base_ref = extra.lhs;
                        idx_ref = extra.rhs;
                    },
                    else => return null,
                }
            },
            else => return null,
        }

        if (!uctx.isLoopIndexRef(idx_ref, i_alloc, header_insts, iter_body)) return null;

        // Verify `raw_base_ref` is a loop-invariant slice or many/c pointer to `elem_ty` (non-volatile).
        var base_alloc: ?Air.Inst.Index = null;
        var base_ref: Air.Inst.Ref = raw_base_ref;
        if (raw_base_ref.toIndexAllowNone()) |bidx| {
            if (sliceContains(header_insts, bidx) or sliceContains(iter_body, bidx)) {
                if (tags[@backingInt(bidx)] == .load) {
                    const op = datas[@backingInt(bidx)].ty_op.operand;
                    const op_idx = op.toIndexAllowNone() orelse return null;
                    const resolved_alloc: ?Air.Inst.Index = blk: {
                        const raw = @backingInt(op_idx);
                        if (raw < uctx.slice_allocs.bit_length and uctx.slice_allocs.isSet(raw)) break :blk op_idx;
                        if (uctx.const_alias_of.get(op_idx)) |a| {
                            if (@backingInt(a) < uctx.slice_allocs.bit_length and uctx.slice_allocs.isSet(@backingInt(a))) break :blk a;
                        }
                        break :blk null;
                    };
                    const sa = resolved_alloc orelse return null;
                    if (sliceContains(header_insts, sa) or sliceContains(iter_body, sa)) return null;
                    base_alloc = sa;
                    base_ref = .none;
                } else return null;
            }
        }

        const base_ty: Type = if (base_alloc) |sa|
            datas[@backingInt(sa)].ty.childType(zcu)
        else
            uctx.air.typeOf(base_ref, ip);

        if (base_ty.zigTypeTag(zcu) != .pointer) return null;
        if (base_ty.isVolatilePtr(zcu)) return null;
        const psize = base_ty.ptrSize(zcu);
        if (psize != .slice and psize != .many and psize != .c) return null;
        if (base_ty.childType(zcu).toIntern() != elem_ty.toIntern()) return null;

        return .{
            .red = red,
            .base_alloc = base_alloc,
            .base_ref = base_ref,
            .base_ty = base_ty,
        };
    }

    fn isSkippedReductionInst(reds: []const ReductionInfo, inst: Air.Inst.Index) bool {
        for (reds) |r| {
            if (inst == r.acc_load or inst == r.red_op or inst == r.acc_store) return true;
            if (r.alias_inst) |a| {
                if (inst == a) return true;
            }
        }
        return false;
    }

    fn visitBody(
        uctx: *UnrollCtx,
        body: []const Air.Inst.Index,
        known_init: *std.AutoHashMapUnmanaged(Air.Inst.Index, u64),
    ) Allocator.Error!void {
        const body_copy = try uctx.gpa.dupe(Air.Inst.Index, body);
        defer uctx.gpa.free(body_copy);

        for (body_copy) |inst| {
            uctx.air.instructions = uctx.air_instructions.slice();
            const tag = uctx.air.instructions.items(.tag)[@backingInt(inst)];
            switch (tag) {
                .store, .store_safe => {
                    const bin = uctx.air.instructions.items(.data)[@backingInt(inst)].bin_op;
                    if (uctx.resolveCounterAlloc(bin.lhs)) |a| {
                        if (fold.getConstU64(uctx.zcu, bin.rhs)) |val| {
                            try known_init.put(uctx.gpa, a, val);
                        } else {
                            _ = known_init.remove(a);
                        }
                    }
                },
                .block => {
                    if (try uctx.tryUnrollBlockLoop(inst, known_init)) {
                        known_init.clearRetainingCapacity();
                        continue;
                    }
                    uctx.air.instructions = uctx.air_instructions.slice();
                    var child_known = try known_init.clone(uctx.gpa);
                    defer child_known.deinit(uctx.gpa);
                    try uctx.visitBody(uctx.air.unwrapBlock(inst).body, &child_known);
                    known_init.clearRetainingCapacity();
                },
                .loop => {
                    var child_known: std.AutoHashMapUnmanaged(Air.Inst.Index, u64) = .empty;
                    defer child_known.deinit(uctx.gpa);
                    try uctx.visitBody(uctx.air.unwrapBlock(inst).body, &child_known);
                    known_init.clearRetainingCapacity();
                },
                .dbg_inline_block => {
                    var child_known = try known_init.clone(uctx.gpa);
                    defer child_known.deinit(uctx.gpa);
                    try uctx.visitBody(uctx.air.unwrapDbgBlock(inst).body, &child_known);
                    known_init.clearRetainingCapacity();
                },
                .cond_br => {
                    const cb = uctx.air.unwrapCondBr(inst);
                    const else_copy = try uctx.gpa.dupe(Air.Inst.Index, cb.else_body);
                    defer uctx.gpa.free(else_copy);
                    var then_known: std.AutoHashMapUnmanaged(Air.Inst.Index, u64) = .empty;
                    defer then_known.deinit(uctx.gpa);
                    try uctx.visitBody(cb.then_body, &then_known);
                    var else_known: std.AutoHashMapUnmanaged(Air.Inst.Index, u64) = .empty;
                    defer else_known.deinit(uctx.gpa);
                    try uctx.visitBody(else_copy, &else_known);
                    known_init.clearRetainingCapacity();
                },
                .switch_br, .loop_switch_br => {
                    const sw = uctx.air.unwrapSwitch(inst);
                    var bodies: std.ArrayListUnmanaged([]Air.Inst.Index) = .empty;
                    defer {
                        for (bodies.items) |b| uctx.gpa.free(b);
                        bodies.deinit(uctx.gpa);
                    }
                    var it = sw.iterateCases();
                    while (it.next()) |case| {
                        try bodies.append(uctx.gpa, try uctx.gpa.dupe(Air.Inst.Index, case.body));
                    }
                    const eb = it.elseBody();
                    if (eb.len > 0) try bodies.append(uctx.gpa, try uctx.gpa.dupe(Air.Inst.Index, eb));
                    for (bodies.items) |b| {
                        var case_known: std.AutoHashMapUnmanaged(Air.Inst.Index, u64) = .empty;
                        defer case_known.deinit(uctx.gpa);
                        try uctx.visitBody(b, &case_known);
                    }
                    known_init.clearRetainingCapacity();
                },
                .@"try", .try_cold => {
                    var else_known: std.AutoHashMapUnmanaged(Air.Inst.Index, u64) = .empty;
                    defer else_known.deinit(uctx.gpa);
                    try uctx.visitBody(uctx.air.unwrapTry(inst).else_body, &else_known);
                    known_init.clearRetainingCapacity();
                },
                .try_ptr, .try_ptr_cold => {
                    var else_known: std.AutoHashMapUnmanaged(Air.Inst.Index, u64) = .empty;
                    defer else_known.deinit(uctx.gpa);
                    try uctx.visitBody(uctx.air.unwrapTryPtr(inst).else_body, &else_known);
                    known_init.clearRetainingCapacity();
                },
                else => {},
            }
        }
    }

    fn isDbgNoop(tag: Air.Inst.Tag) bool {
        return tag == .dbg_stmt or tag == .dbg_empty_stmt;
    }

    fn isPureHeaderOp(tag: Air.Inst.Tag) bool {
        return switch (tag) {
            .slice_len, .agg_field_val, .int_cast, .trunc, .bit_cast, .ptr_cast => true,
            else => false,
        };
    }

    fn sliceContains(slice: []const Air.Inst.Index, target: Air.Inst.Index) bool {
        for (slice) |item| {
            if (item == target) return true;
        }
        return false;
    }

    const ValidateCtx = struct {
        uctx: *UnrollCtx,
        i_alloc: Air.Inst.Index,
        bound_slice_alloc: ?Air.Inst.Index,
        inc_store: Air.Inst.Index,
        header_forbidden: []const Air.Inst.Index,
        internal_blocks: *std.ArrayListUnmanaged(Air.Inst.Index),
        allow_noreturn_calls: bool = false,
        inst_count: usize = 0,
        ok: bool = true,
    };

    fn validateOperandCb(vctx: *ValidateCtx, ref_ptr: *Air.Inst.Ref) void {
        if (!vctx.ok) return;
        const idx = ref_ptr.*.toIndexAllowNone() orelse return;
        if (sliceContains(vctx.header_forbidden, idx)) {
            vctx.ok = false;
        }
    }

    fn validateIterBody(vctx: *ValidateCtx, body: []const Air.Inst.Index) Allocator.Error!void {
        if (!vctx.ok) return;
        const uctx = vctx.uctx;
        const tags = uctx.air.instructions.items(.tag);
        const datas = uctx.air.instructions.items(.data);

        for (body) |inst| {
            const tag = tags[@backingInt(inst)];
            if (!inline_pass.isTagCloneableForInline(tag)) {
                vctx.ok = false;
                return;
            }
            if (!isDbgNoop(tag) and tag != .dbg_var_val and tag != .dbg_var_ptr and tag != .dbg_arg_inline) {
                vctx.inst_count += 1;
                if (vctx.inst_count > MAX_UNROLL_BODY_INSTS) {
                    vctx.ok = false;
                    return;
                }
            }
            switch (tag) {
                .call => {
                    if (vctx.allow_noreturn_calls) {
                        const callee_ref = datas[@backingInt(inst)].pl_op.operand;
                        const callee_ty = uctx.air.typeOf(callee_ref, &uctx.zcu.intern_pool);
                        if (callee_ty.zigTypeTag(uctx.zcu) == .@"fn" and
                            callee_ty.fnReturnType(uctx.zcu).toIntern() == .noreturn_type)
                        {
                            air_walk.forEachOperandAir(uctx.zcu, uctx.air, inst, vctx, validateOperandCb);
                            if (!vctx.ok) return;
                            continue;
                        }
                    }
                    vctx.ok = false;
                    return;
                },
                .loop,
                .loop_switch_br,
                .repeat,
                .call_always_tail,
                .call_never_tail,
                .call_never_inline,
                .ret,
                .ret_safe,
                .ret_load,
                .@"try",
                .try_cold,
                .try_ptr,
                .try_ptr_cold,
                => {
                    vctx.ok = false;
                    return;
                },
                .store, .store_safe => {
                    const bin = datas[@backingInt(inst)].bin_op;
                    if (inst != vctx.inc_store) {
                        if (uctx.resolveCounterAlloc(bin.lhs)) |a| {
                            if (a == vctx.i_alloc) {
                                vctx.ok = false;
                                return;
                            }
                        }
                    }
                    if (vctx.bound_slice_alloc) |bsa| {
                        if (bin.lhs == bsa.toRef()) {
                            vctx.ok = false;
                            return;
                        }
                    }
                    air_walk.forEachOperandAir(uctx.zcu, uctx.air, inst, vctx, validateOperandCb);
                },
                .br => {
                    const br = datas[@backingInt(inst)].br;
                    if (!sliceContains(vctx.internal_blocks.items, br.block_inst)) {
                        vctx.ok = false;
                        return;
                    }
                    air_walk.forEachOperandAir(uctx.zcu, uctx.air, inst, vctx, validateOperandCb);
                },
                .block => {
                    try vctx.internal_blocks.append(uctx.gpa, inst);
                    try validateIterBody(vctx, uctx.air.unwrapBlock(inst).body);
                },
                .dbg_inline_block => {
                    try vctx.internal_blocks.append(uctx.gpa, inst);
                    try validateIterBody(vctx, uctx.air.unwrapDbgBlock(inst).body);
                },
                .cond_br => {
                    air_walk.forEachOperandAir(uctx.zcu, uctx.air, inst, vctx, validateOperandCb);
                    const cb = uctx.air.unwrapCondBr(inst);
                    try validateIterBody(vctx, cb.then_body);
                    try validateIterBody(vctx, cb.else_body);
                },
                .switch_br => {
                    air_walk.forEachOperandAir(uctx.zcu, uctx.air, inst, vctx, validateOperandCb);
                    const sw = uctx.air.unwrapSwitch(inst);
                    var it = sw.iterateCases();
                    while (it.next()) |case| {
                        try validateIterBody(vctx, case.body);
                    }
                    const eb = it.elseBody();
                    if (eb.len > 0) try validateIterBody(vctx, eb);
                },
                else => {
                    air_walk.forEachOperandAir(uctx.zcu, uctx.air, inst, vctx, validateOperandCb);
                },
            }
            if (!vctx.ok) return;
        }
    }

    fn isSameWidthUnsignedBitCast(zcu: *const Zcu, src_ty: Type, dst_ty: Type) bool {
        if (src_ty.toIntern() == dst_ty.toIntern()) return true;
        if (src_ty.zigTypeTag(zcu) == .int and dst_ty.zigTypeTag(zcu) == .int) {
            const s = src_ty.intInfo(zcu);
            const d = dst_ty.intInfo(zcu);
            return s.signedness == .unsigned and d.signedness == .unsigned and s.bits == d.bits;
        }
        return false;
    }

    fn unwrapIdentityBitCast(uctx: *const UnrollCtx, ref: Air.Inst.Ref) Air.Inst.Ref {
        var cur = ref;
        const ip = &uctx.zcu.intern_pool;
        while (cur.toIndexAllowNone()) |idx| {
            if (uctx.air.instructions.items(.tag)[@backingInt(idx)] == .bit_cast) {
                const ty_op = uctx.air.instructions.items(.data)[@backingInt(idx)].ty_op;
                if (isSameWidthUnsignedBitCast(uctx.zcu, uctx.air.typeOf(ty_op.operand, ip), ty_op.ty)) {
                    cur = ty_op.operand;
                    continue;
                }
            }
            break;
        }
        return cur;
    }

    fn tryUnrollBlockLoop(
        uctx: *UnrollCtx,
        outer_blk: Air.Inst.Index,
        known_init: *const std.AutoHashMapUnmanaged(Air.Inst.Index, u64),
    ) Allocator.Error!bool {
        const zcu = uctx.zcu;
        const ip = &zcu.intern_pool;
        uctx.air.instructions = uctx.air_instructions.slice();
        const tags = uctx.air.instructions.items(.tag);
        const datas = uctx.air.instructions.items(.data);

        // `outer_blk` must be `block(void, { [dbg]*, lp })`.
        if (datas[@backingInt(outer_blk)].ty_pl.ty.toIntern() != .void_type) return false;
        const outer_body = uctx.air.unwrapBlock(outer_blk).body;
        var lp_opt: ?Air.Inst.Index = null;
        for (outer_body) |inst| {
            const t = tags[@backingInt(inst)];
            if (isDbgNoop(t)) continue;
            if (lp_opt != null or t != .loop) return false;
            lp_opt = inst;
        }
        const lp = lp_opt orelse return false;

        // Inspect `lp`'s body:
        // - Form 1: `[dbg]*, cond_blk, [dbg]*, repeat(lp)`
        // - Form 2: `header..., cond_br`
        // - Form 3 (canonical Zig `for` loop): `[pre_header...], cond_blk, [post_inc...], repeat(lp)`
        const lp_body = uctx.air.unwrapBlock(lp).body;
        var cond_blk_opt: ?Air.Inst.Index = null;
        var header_insts_buf: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer header_insts_buf.deinit(uctx.gpa);
        var post_inc_insts: []const Air.Inst.Index = &.{};
        var cb_inst: Air.Inst.Index = undefined;

        {
            // Check if `lp_body` ends with `repeat(lp)` and contains a single void `cond_blk`.
            var last_non_dbg_pos: ?usize = null;
            var idx_scan = lp_body.len;
            while (idx_scan > 0) {
                idx_scan -= 1;
                if (!isDbgNoop(tags[@backingInt(lp_body[idx_scan])])) {
                    last_non_dbg_pos = idx_scan;
                    break;
                }
            }
            const ends_with_repeat = if (last_non_dbg_pos) |pos|
                tags[@backingInt(lp_body[pos])] == .repeat and
                    datas[@backingInt(lp_body[pos])].repeat.loop_inst == lp
            else
                false;

            var found_form1_or_3 = false;
            if (ends_with_repeat) {
                const repeat_pos = last_non_dbg_pos.?;
                var blk_pos_opt: ?usize = null;
                var multi_blk = false;
                for (lp_body[0..repeat_pos], 0..) |inst, pos| {
                    if (tags[@backingInt(inst)] == .block and
                        datas[@backingInt(inst)].ty_pl.ty.toIntern() == .void_type)
                    {
                        if (blk_pos_opt != null) {
                            multi_blk = true;
                            break;
                        }
                        blk_pos_opt = pos;
                    }
                }
                if (!multi_blk) {
                    if (blk_pos_opt) |blk_pos| {
                        const cond_blk = lp_body[blk_pos];
                        const cond_body = uctx.air.unwrapBlock(cond_blk).body;
                        if (cond_body.len >= 2 and tags[@backingInt(cond_body[cond_body.len - 1])] == .cond_br) {
                            cond_blk_opt = cond_blk;
                            try header_insts_buf.appendSlice(uctx.gpa, lp_body[0..blk_pos]);
                            try header_insts_buf.appendSlice(uctx.gpa, cond_body[0 .. cond_body.len - 1]);
                            post_inc_insts = lp_body[blk_pos + 1 .. repeat_pos];
                            cb_inst = cond_body[cond_body.len - 1];
                            found_form1_or_3 = true;
                        }
                    }
                }
            }

            if (!found_form1_or_3) {
                if (lp_body.len >= 2 and tags[@backingInt(lp_body[lp_body.len - 1])] == .cond_br) {
                    try header_insts_buf.appendSlice(uctx.gpa, lp_body[0 .. lp_body.len - 1]);
                    cb_inst = lp_body[lp_body.len - 1];
                } else {
                    return false;
                }
            }
        }

        const header_insts = header_insts_buf.items;
        if (header_insts.len == 0 or header_insts.len > 16) return false;
        const cb = uctx.air.unwrapCondBr(cb_inst);

        // Verify `else_body` is `[dbg]*, br(outer_blk, void)`.
        {
            var found_exit = false;
            for (cb.else_body) |inst| {
                const t = tags[@backingInt(inst)];
                if (isDbgNoop(t)) continue;
                if (found_exit or t != .br) return false;
                const br = datas[@backingInt(inst)].br;
                if (br.block_inst != outer_blk or br.operand != .void_value) return false;
                found_exit = true;
            }
            if (!found_exit) return false;
        }

        // Verify `then_body` ends with `br(cond_blk, void)` (Form 1) or `repeat(lp)` (Form 2).
        if (cb.then_body.len < 2) return false;
        const then_last = cb.then_body[cb.then_body.len - 1];
        if (cond_blk_opt) |cond_blk| {
            if (tags[@backingInt(then_last)] != .br) return false;
            const br = datas[@backingInt(then_last)].br;
            if (br.block_inst != cond_blk or br.operand != .void_value) return false;
        } else {
            if (tags[@backingInt(then_last)] != .repeat) return false;
            if (datas[@backingInt(then_last)].repeat.loop_inst != lp) return false;
        }

        // Verify condition is `cmp_lt(load(i_alloc), bound)`.
        const cond_idx = cb.condition.toIndexAllowNone() orelse return false;
        if (!sliceContains(header_insts, cond_idx)) return false;
        const cond_tag = tags[@backingInt(cond_idx)];
        if (cond_tag != .cmp_lt and cond_tag != .cmp_lt_optimized) return false;

        const cmp_bin = datas[@backingInt(cond_idx)].bin_op;
        const i_val_ref = uctx.unwrapIdentityBitCast(cmp_bin.lhs);
        const i_val_idx = i_val_ref.toIndexAllowNone() orelse return false;
        if (!sliceContains(header_insts, i_val_idx)) return false;
        if (tags[@backingInt(i_val_idx)] != .load) return false;

        const i_alloc = uctx.resolveCounterAlloc(datas[@backingInt(i_val_idx)].ty_op.operand) orelse return false;
        const counter_ty = datas[@backingInt(i_alloc)].ty.childType(zcu);
        const bound_ref = cmp_bin.rhs;
        const bound_ty = uctx.air.typeOf(bound_ref, ip);
        if (!isSameWidthUnsignedBitCast(zcu, counter_ty, bound_ty)) return false;

        // Check whether this loop has a small compile-time constant trip count (1..8)
        // with a known constant initial value for `i_alloc` — eligible for full unrolling!
        const const_full_unroll: ?struct { init_val: u64, trip_count: usize } = blk: {
            const bound_val = fold.getConstU64(zcu, bound_ref) orelse break :blk null;
            const init_val = known_init.get(i_alloc) orelse break :blk null;
            if (init_val > bound_val) break :blk null;
            const trips = bound_val - init_val;
            if (trips == 0 or trips > MAX_FULL_UNROLL_TRIPS) break :blk null;
            break :blk .{ .init_val = init_val, .trip_count = @intCast(trips) };
        };

        // Classify `header_insts` into `bound_setup` (pure loop-invariant ops) vs `header_forbidden`
        // (cond_idx, i_alloc ptr_cast, and — for 4x unrolling — i_val + identity bit_casts of i_val).
        // For full constant-trip-count unrolling, `i_val` and its identity bit_casts are substituted
        // with per-iteration compile-time constants (`init_val + k`), so `iter_body` may freely use them!
        var bound_setup: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer bound_setup.deinit(uctx.gpa);
        var header_forbidden: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer header_forbidden.deinit(uctx.gpa);
        var i_val_casts: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer i_val_casts.deinit(uctx.gpa);
        var bound_slice_alloc: ?Air.Inst.Index = null;

        for (header_insts) |h| {
            const ht = tags[@backingInt(h)];
            if (isDbgNoop(ht)) continue;
            if (h == cond_idx) {
                try header_forbidden.append(uctx.gpa, h);
                continue;
            }
            if (h == i_val_idx) {
                if (const_full_unroll == null) try header_forbidden.append(uctx.gpa, h);
                continue;
            }
            if (ht == .bit_cast and uctx.unwrapIdentityBitCast(h.toRef()) == i_val_ref) {
                try i_val_casts.append(uctx.gpa, h);
                if (const_full_unroll == null) try header_forbidden.append(uctx.gpa, h);
                continue;
            }
            if (ht == .ptr_cast) {
                if (uctx.resolveCounterAlloc(h.toRef())) |a| {
                    if (a == i_alloc) {
                        try header_forbidden.append(uctx.gpa, h);
                        continue;
                    }
                }
            }
            if (ht == .ptr_slice_len_ptr) {
                if (uctx.slice_len_ptr_of.get(h)) |s_alloc| {
                    if (@backingInt(s_alloc) < uctx.slice_allocs.bit_length and uctx.slice_allocs.isSet(@backingInt(s_alloc))) {
                        if (bound_slice_alloc != null and bound_slice_alloc.? != s_alloc) return false;
                        bound_slice_alloc = s_alloc;
                        try bound_setup.append(uctx.gpa, h);
                        continue;
                    }
                }
            }
            if (ht == .load) {
                if (datas[@backingInt(h)].ty_op.operand.toIndexAllowNone()) |op_idx| {
                    if (uctx.slice_len_ptr_of.get(op_idx)) |s_alloc| {
                        if (@backingInt(s_alloc) < uctx.slice_allocs.bit_length and uctx.slice_allocs.isSet(@backingInt(s_alloc))) {
                            if (bound_slice_alloc != null and bound_slice_alloc.? != s_alloc) return false;
                            bound_slice_alloc = s_alloc;
                            try bound_setup.append(uctx.gpa, h);
                            continue;
                        }
                    }
                }
            }
            if (isPureHeaderOp(ht)) {
                const op_ref: Air.Inst.Ref = switch (ht) {
                    .agg_field_val => uctx.air.extraData(Air.StructField, datas[@backingInt(h)].ty_pl.payload).data.struct_operand,
                    else => datas[@backingInt(h)].ty_op.operand,
                };
                if (op_ref.toIndexAllowNone()) |op_idx| {
                    if (sliceContains(header_insts, op_idx) and !sliceContains(bound_setup.items, op_idx)) {
                        return false;
                    }
                }
                try bound_setup.append(uctx.gpa, h);
                continue;
            }
            return false;
        }
        if (bound_ref.toIndexAllowNone()) |b_idx| {
            if (sliceContains(header_forbidden.items, b_idx)) return false;
        }

        // Build `iter_body` = `then_body[0 .. len - 1]` ++ `post_inc_insts`, and verify it ends
        // with `store(i_alloc, add/add_wrap(load(i_alloc), 1))`.
        var iter_body_buf: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer iter_body_buf.deinit(uctx.gpa);
        try iter_body_buf.appendSlice(uctx.gpa, cb.then_body[0 .. cb.then_body.len - 1]);
        try iter_body_buf.appendSlice(uctx.gpa, post_inc_insts);
        const iter_body = iter_body_buf.items;
        var inc_store_opt: ?Air.Inst.Index = null;
        var ri = iter_body.len;
        while (ri > 0) {
            ri -= 1;
            const inst = iter_body[ri];
            if (isDbgNoop(tags[@backingInt(inst)])) continue;
            inc_store_opt = inst;
            break;
        }
        const inc_store = inc_store_opt orelse return false;
        const inc_store_tag = tags[@backingInt(inc_store)];
        if (inc_store_tag != .store and inc_store_tag != .store_safe) return false;
        const store_bin = datas[@backingInt(inc_store)].bin_op;
        if (store_bin.lhs != i_alloc.toRef()) return false;

        const inc_add = store_bin.rhs.toIndexAllowNone() orelse return false;
        const inc_add_tag = tags[@backingInt(inc_add)];
        if (inc_add_tag != .add and inc_add_tag != .add_wrap) return false;
        const add_bin = datas[@backingInt(inc_add)].bin_op;
        const i_cur_raw: Air.Inst.Ref = if (fold.getConstU64(zcu, add_bin.rhs) == @as(?u64, 1))
            add_bin.lhs
        else if (fold.getConstU64(zcu, add_bin.lhs) == @as(?u64, 1))
            add_bin.rhs
        else
            return false;
        const i_cur_idx = uctx.unwrapIdentityBitCast(i_cur_raw).toIndexAllowNone() orelse return false;
        if (tags[@backingInt(i_cur_idx)] != .load) return false;
        const i_cur_alloc = uctx.resolveCounterAlloc(datas[@backingInt(i_cur_idx)].ty_op.operand) orelse return false;
        if (i_cur_alloc != i_alloc) return false;

        if (uctx.full_unroll_only and const_full_unroll == null) return false;

        // Validate the full `iter_body` recursively.
        var internal_blocks: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer internal_blocks.deinit(uctx.gpa);
        var vctx: ValidateCtx = .{
            .uctx = uctx,
            .i_alloc = i_alloc,
            .bound_slice_alloc = bound_slice_alloc,
            .inc_store = inc_store,
            .header_forbidden = header_forbidden.items,
            .internal_blocks = &internal_blocks,
            .allow_noreturn_calls = const_full_unroll != null,
        };
        try validateIterBody(&vctx, iter_body);
        if (!vctx.ok) return false;

        // Snapshot `iter_body` before mutating `air_instructions` / `air.extra`!
        const iter_body_copy = try uctx.gpa.dupe(Air.Inst.Index, iter_body);
        defer uctx.gpa.free(iter_body_copy);

        // ====================================================================
        // Fast path: Full constant-trip-count unrolling (1..8 iterations)
        // Eliminates the `.loop` completely and substitutes `i_val` with `init_val + k`!
        // ====================================================================
        if (const_full_unroll) |full| {
            if (vctx.inst_count * full.trip_count > MAX_FULL_UNROLL_TOTAL_INSTS) return false;

            const orig_inst_len = uctx.air_instructions.len;
            const base_map = try uctx.gpa.alloc(Air.Inst.Ref, orig_inst_len);
            defer uctx.gpa.free(base_map);
            @memset(base_map, .none);

            var new_outer_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer new_outer_body.deinit(uctx.gpa);

            for (bound_setup.items) |h| {
                const new_h = try uctx.appendInst(uctx.air_instructions.items(.tag)[@backingInt(h)], undefined);
                base_map[@backingInt(h)] = new_h.toRef();
                const new_data = try uctx.cloneInstData(h, base_map, &.{}, null, undefined, null);
                uctx.air_instructions.items(.data)[@backingInt(new_h)] = new_data;
                try new_outer_body.append(uctx.gpa, new_h);
            }

            const copy_map = try uctx.gpa.alloc(Air.Inst.Ref, orig_inst_len);
            defer uctx.gpa.free(copy_map);

            for (0..full.trip_count) |iter| {
                @memcpy(copy_map, base_map);
                const iter_val = full.init_val + iter;
                copy_map[@backingInt(i_val_idx)] = try uctx.pt.intRef(counter_ty, iter_val);
                for (i_val_casts.items) |bc_idx| {
                    const bc_ty = uctx.air_instructions.items(.data)[@backingInt(bc_idx)].ty_op.ty;
                    copy_map[@backingInt(bc_idx)] = try uctx.pt.intRef(bc_ty, iter_val);
                }
                try uctx.allocForBody(iter_body_copy, copy_map);
                uctx.air.instructions = uctx.air_instructions.slice();
                try uctx.cloneBody(iter_body_copy, copy_map, &new_outer_body);
            }

            const exit_br = try uctx.appendInst(.br, .{ .br = .{ .block_inst = outer_blk, .operand = .void_value } });
            try new_outer_body.append(uctx.gpa, exit_br);

            const new_outer_payload = try uctx.appendBlockExtra(new_outer_body.items);
            uctx.air_instructions.items(.data)[@backingInt(outer_blk)].ty_pl.payload = new_outer_payload;
            uctx.air.instructions = uctx.air_instructions.slice();
            return true;
        }

        // ====================================================================
        // Emit the 4x Unrolled Main Loop + Guard + Original Scalar Tail Loop!
        // ====================================================================
        var reds: [MAX_SPLIT_REDUCTIONS]ReductionInfo = undefined;
        const num_reds = uctx.detectReductions(i_alloc, header_insts, iter_body_copy, &reds);

        const vec_red_opt: ?VecReductionInfo = if (num_reds == 1)
            uctx.detectVecReduction(i_alloc, inc_store, header_insts, iter_body_copy, reds[0])
        else
            null;

        // When ZestSSA is active on x86_64 or AArch64 NEON, leave vectorizable reductions
        // and simple branchless elementwise store maps un-unrolled at AIR level so
        // `zest_ssa/vec_loop.zig` can emit full 4x-unrolled vector loops after `range` & `licm`.
        const ssa_enabled = if (zcu.comp.environ_map.get("ZEST_SSA")) |v|
            !std.mem.eql(u8, v, "0")
        else
            true;
        const target = zcu.getTarget();
        const is_aarch64_neon = target.cpu.arch == .aarch64 and
            target.cpu.has(.aarch64, .fp_armv8) and
            target.cpu.has(.aarch64, .neon);
        if (ssa_enabled and (target.cpu.arch == .x86_64 or is_aarch64_neon)) {
            if (vec_red_opt != null) return false;
            if (num_reds == 0 and uctx.isSimpleElementwiseStoreLoop(i_alloc, inc_store, iter_body_copy)) {
                return false;
            }
            if (uctx.isFastArmByteScanLoop(inc_store, iter_body_copy)) {
                return false;
            }
        }

        const orig_inst_len = uctx.air_instructions.len;
        const base_map = try uctx.gpa.alloc(Air.Inst.Ref, orig_inst_len);
        defer uctx.gpa.free(base_map);
        @memset(base_map, .none);

        var new_outer_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer new_outer_body.deinit(uctx.gpa);

        // 1. Clone any pure loop-invariant `bound_setup` instructions before `guard_blk`.
        for (bound_setup.items) |h| {
            const new_h = try uctx.appendInst(uctx.air_instructions.items(.tag)[@backingInt(h)], undefined);
            base_map[@backingInt(h)] = new_h.toRef();
            const new_data = try uctx.cloneInstData(h, base_map, &.{}, null, undefined, null);
            uctx.air_instructions.items(.data)[@backingInt(new_h)] = new_data;
            try new_outer_body.append(uctx.gpa, new_h);
        }
        const pre_bound_ref = remapRefKeepOuter(base_map, bound_ref);

        // 2. `const_4`, `const_3`, `has_4 = cmp_gte(pre_bound_ref, 4)`.
        const const_4 = try uctx.pt.intRef(bound_ty, @as(u64, UNROLL_FACTOR));
        const const_3 = try uctx.pt.intRef(bound_ty, @as(u64, UNROLL_FACTOR - 1));

        const has_4_idx = try uctx.appendInst(.cmp_gte, .{ .bin_op = .{ .lhs = pre_bound_ref, .rhs = const_4 } });
        try new_outer_body.append(uctx.gpa, has_4_idx);

        // 3. Allocate structural instructions for the guard block & unrolled loop.
        const guard_blk = try uctx.appendInst(.block, .{ .ty_pl = .{ .ty = .void, .payload = undefined } });
        const guard_cb = try uctx.appendInst(.cond_br, undefined);
        const guard_else_br = try uctx.appendInst(.br, .{ .br = .{ .block_inst = guard_blk, .operand = .void_value } });

        const limit_idx = try uctx.appendInst(.sub, .{ .bin_op = .{ .lhs = pre_bound_ref, .rhs = const_3 } });
        const unroll_lp = try uctx.appendInst(.loop, .{ .ty_pl = .{ .ty = .noreturn, .payload = undefined } });
        const unroll_cond_blk = try uctx.appendInst(.block, .{ .ty_pl = .{ .ty = .void, .payload = undefined } });
        const ui_idx = try uctx.appendInst(.load, .{ .ty_op = .{ .ty = counter_ty, .operand = i_alloc.toRef() } });
        const ui_cast_opt: ?Air.Inst.Index = if (counter_ty.toIntern() != bound_ty.toIntern())
            try uctx.appendInst(.bit_cast, .{ .ty_op = .{ .ty = bound_ty, .operand = ui_idx.toRef() } })
        else
            null;
        const ui_cmp_ref = if (ui_cast_opt) |c| c.toRef() else ui_idx.toRef();
        const ucond_idx = try uctx.appendInst(.cmp_lt, .{ .bin_op = .{ .lhs = ui_cmp_ref, .rhs = limit_idx.toRef() } });
        const unroll_cb = try uctx.appendInst(.cond_br, undefined);
        const unroll_cont_br = try uctx.appendInst(.br, .{ .br = .{ .block_inst = unroll_cond_blk, .operand = .void_value } });
        const unroll_exit_br = try uctx.appendInst(.br, .{ .br = .{ .block_inst = guard_blk, .operand = .void_value } });
        const unroll_rep = try uctx.appendInst(.repeat, .{ .repeat = .{ .loop_inst = unroll_lp } });

        // 4. Either emit a SIMD `@Vector(4, T)` reduction main loop, or clone `iter_body_copy` 4 times.
        var unroll_then_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer unroll_then_body.deinit(uctx.gpa);
        var unroll_exit_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer unroll_exit_body.deinit(uctx.gpa);
        var guard_then_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer guard_then_body.deinit(uctx.gpa);

        if (vec_red_opt) |vred| {
            const elem_ty = vred.red.elem_ty;
            const elem_info = elem_ty.intInfo(zcu);
            const vec_ty = try uctx.pt.vectorType(.{ .len = 4, .child = elem_ty.toIntern() });
            const vec_alloc_ptr_ty = try uctx.pt.ptrType(.{
                .child = vec_ty.toIntern(),
                .flags = .{ .size = .one },
            });
            const vec_load_ptr_ty = try uctx.pt.ptrType(.{
                .child = vec_ty.toIntern(),
                .flags = .{ .size = .one, .is_const = true, .alignment = .@"1" },
            });

            const identity_ref: Air.Inst.Ref = switch (vred.red.op_tag) {
                .add_wrap, .xor, .bit_or => try uctx.pt.intRef(elem_ty, 0),
                .bit_and => if (elem_info.signedness == .signed)
                    try uctx.pt.intRef(elem_ty, @as(i64, -1))
                else if (elem_info.bits == 64)
                    try uctx.pt.intRef(elem_ty, std.math.maxInt(u64))
                else
                    try uctx.pt.intRef(elem_ty, std.math.maxInt(u32)),
                else => unreachable,
            };
            const reduce_op: std.lang.ReduceOp = switch (vred.red.op_tag) {
                .add_wrap => .Add,
                .xor => .Xor,
                .bit_or => .Or,
                .bit_and => .And,
                else => unreachable,
            };

            const vec_acc_alloc = try uctx.appendInst(.alloc, .{ .ty = vec_alloc_ptr_ty });
            try new_outer_body.append(uctx.gpa, vec_acc_alloc);

            const splat_init = try uctx.appendInst(.splat, .{ .ty_op = .{ .ty = vec_ty, .operand = identity_ref } });
            const init_st = try uctx.appendInst(.store, .{ .bin_op = .{ .lhs = vec_acc_alloc.toRef(), .rhs = splat_init.toRef() } });
            try guard_then_body.appendSlice(uctx.gpa, &.{ splat_init, init_st, limit_idx });

            // Compute loop-invariant base many-pointer once before `unroll_lp`!
            var base_many_ref: Air.Inst.Ref = undefined;
            var base_many_ty: Type = undefined;
            if (vred.base_ty.ptrSize(zcu) == .slice) {
                const slice_val_ref: Air.Inst.Ref = if (vred.base_alloc) |sa| blk: {
                    const s_ld = try uctx.appendInst(.load, .{ .ty_op = .{ .ty = vred.base_ty, .operand = sa.toRef() } });
                    try guard_then_body.append(uctx.gpa, s_ld);
                    break :blk s_ld.toRef();
                } else remapRefKeepOuter(base_map, vred.base_ref);

                const pinfo = vred.base_ty.ptrInfo(zcu);
                base_many_ty = try uctx.pt.ptrType(.{
                    .child = elem_ty.toIntern(),
                    .flags = .{
                        .size = .many,
                        .is_const = pinfo.flags.is_const,
                        .alignment = pinfo.flags.alignment,
                    },
                });
                const sp_inst = try uctx.appendInst(.slice_ptr, .{ .ty_op = .{ .ty = base_many_ty, .operand = slice_val_ref } });
                try guard_then_body.append(uctx.gpa, sp_inst);
                base_many_ref = sp_inst.toRef();
            } else {
                base_many_ty = vred.base_ty;
                base_many_ref = if (vred.base_alloc) |sa| blk: {
                    const p_ld = try uctx.appendInst(.load, .{ .ty_op = .{ .ty = vred.base_ty, .operand = sa.toRef() } });
                    try guard_then_body.append(uctx.gpa, p_ld);
                    break :blk p_ld.toRef();
                } else remapRefKeepOuter(base_map, vred.base_ref);
            }
            try guard_then_body.append(uctx.gpa, unroll_lp);

            // Vectorized loop body: load 4 contiguous elements, fold into `vec_acc_alloc`, advance `i += 4`.
            const idx_usize_ref: Air.Inst.Ref = if (counter_ty.toIntern() != .usize_type) blk: {
                const ic = try uctx.appendInst(.int_cast, .{ .ty_op = .{ .ty = Type.usize, .operand = ui_idx.toRef() } });
                try unroll_then_body.append(uctx.gpa, ic);
                break :blk ic.toRef();
            } else ui_idx.toRef();

            const ep_payload: u32 = @intCast(uctx.air.extra.items.len);
            try uctx.air.extra.appendSlice(uctx.gpa, &.{ @backingInt(base_many_ref), @backingInt(idx_usize_ref) });
            const ep_inst = try uctx.appendInst(.ptr_add, .{ .ty_pl = .{ .ty = base_many_ty, .payload = ep_payload } });
            const vp_inst = try uctx.appendInst(.ptr_cast, .{ .ty_op = .{ .ty = vec_load_ptr_ty, .operand = ep_inst.toRef() } });
            const vval_inst = try uctx.appendInst(.load, .{ .ty_op = .{ .ty = vec_ty, .operand = vp_inst.toRef() } });
            const vacc_inst = try uctx.appendInst(.load, .{ .ty_op = .{ .ty = vec_ty, .operand = vec_acc_alloc.toRef() } });
            const vnext_inst = try uctx.appendInst(vred.red.op_tag, .{ .bin_op = .{ .lhs = vacc_inst.toRef(), .rhs = vval_inst.toRef() } });
            const vst_inst = try uctx.appendInst(.store, .{ .bin_op = .{ .lhs = vec_acc_alloc.toRef(), .rhs = vnext_inst.toRef() } });
            const const_4_ctr = try uctx.pt.intRef(counter_ty, @as(u64, UNROLL_FACTOR));
            const i_next = try uctx.appendInst(.add_wrap, .{ .bin_op = .{ .lhs = ui_idx.toRef(), .rhs = const_4_ctr } });
            const i_st = try uctx.appendInst(.store, .{ .bin_op = .{ .lhs = i_alloc.toRef(), .rhs = i_next.toRef() } });
            try unroll_then_body.appendSlice(uctx.gpa, &.{
                ep_inst, vp_inst, vval_inst, vacc_inst, vnext_inst, vst_inst, i_next, i_st, unroll_cont_br,
            });

            // Loop exit: horizontal reduce `vec_acc_alloc` into `vred.red.alloc`!
            const vfinal = try uctx.appendInst(.load, .{ .ty_op = .{ .ty = vec_ty, .operand = vec_acc_alloc.toRef() } });
            const hred = try uctx.appendInst(.reduce, .{ .reduce = .{ .operand = vfinal.toRef(), .operation = reduce_op } });
            const cur_acc = try uctx.appendInst(.load, .{ .ty_op = .{ .ty = elem_ty, .operand = vred.red.alloc.toRef() } });
            const new_acc = try uctx.appendInst(vred.red.op_tag, .{ .bin_op = .{ .lhs = cur_acc.toRef(), .rhs = hred.toRef() } });
            const acc_st = try uctx.appendInst(.store, .{ .bin_op = .{ .lhs = vred.red.alloc.toRef(), .rhs = new_acc.toRef() } });
            try unroll_exit_body.appendSlice(uctx.gpa, &.{ vfinal, hred, cur_acc, new_acc, acc_st, unroll_exit_br });
        } else {
            const copy_map = try uctx.gpa.alloc(Air.Inst.Ref, orig_inst_len);
            defer uctx.gpa.free(copy_map);

            const active_reds = reds[0..num_reds];
            var lane_rhs: [MAX_SPLIT_REDUCTIONS][UNROLL_FACTOR]Air.Inst.Ref = undefined;

            for (0..UNROLL_FACTOR) |lane| {
                @memcpy(copy_map, base_map);
                const lane_i_ref: Air.Inst.Ref = if (lane == 0)
                    ui_idx.toRef()
                else blk: {
                    const k_ref = try uctx.pt.intRef(counter_ty, @as(u64, lane));
                    const ik = try uctx.appendInst(.add_wrap, .{ .bin_op = .{ .lhs = ui_idx.toRef(), .rhs = k_ref } });
                    try unroll_then_body.append(uctx.gpa, ik);
                    break :blk ik.toRef();
                };
                try uctx.allocForBodySkipping(iter_body_copy, copy_map, active_reds, i_alloc, counter_ty, inc_store, lane_i_ref);
                uctx.air.instructions = uctx.air_instructions.slice();
                try uctx.cloneBodySkipping(iter_body_copy, copy_map, &unroll_then_body, active_reds, i_alloc, counter_ty, inc_store);
                for (active_reds, 0..) |red, r_i| {
                    lane_rhs[r_i][lane] = remapRefKeepOuter(copy_map, red.rhs_ref);
                }
            }

            const const_4_ctr = try uctx.pt.intRef(counter_ty, @as(u64, UNROLL_FACTOR));
            const i_next = try uctx.appendInst(.add_wrap, .{ .bin_op = .{ .lhs = ui_idx.toRef(), .rhs = const_4_ctr } });
            const i_st = try uctx.appendInst(.store, .{ .bin_op = .{ .lhs = i_alloc.toRef(), .rhs = i_next.toRef() } });
            try unroll_then_body.appendSlice(uctx.gpa, &.{ i_next, i_st });

            for (active_reds, 0..) |red, r_i| {
                const t01 = try uctx.appendInst(red.op_tag, .{ .bin_op = .{ .lhs = lane_rhs[r_i][0], .rhs = lane_rhs[r_i][1] } });
                const t23 = try uctx.appendInst(red.op_tag, .{ .bin_op = .{ .lhs = lane_rhs[r_i][2], .rhs = lane_rhs[r_i][3] } });
                const t0123 = try uctx.appendInst(red.op_tag, .{ .bin_op = .{ .lhs = t01.toRef(), .rhs = t23.toRef() } });
                const cur = try uctx.appendInst(.load, .{ .ty_op = .{ .ty = red.elem_ty, .operand = red.alloc.toRef() } });
                const next = try uctx.appendInst(red.op_tag, .{ .bin_op = .{ .lhs = cur.toRef(), .rhs = t0123.toRef() } });
                const st = try uctx.appendInst(.store, .{ .bin_op = .{ .lhs = red.alloc.toRef(), .rhs = next.toRef() } });
                try unroll_then_body.appendSlice(uctx.gpa, &.{ t01, t23, t0123, cur, next, st });
            }
            try unroll_then_body.append(uctx.gpa, unroll_cont_br);
            try unroll_exit_body.append(uctx.gpa, unroll_exit_br);
            try guard_then_body.appendSlice(uctx.gpa, &.{ limit_idx, unroll_lp });
        }

        // 5. Wire up all extra payloads!
        const unroll_cb_payload = try uctx.appendCondBrExtra(unroll_then_body.items, unroll_exit_body.items);
        uctx.air_instructions.items(.data)[@backingInt(unroll_cb)] = .{
            .pl_op = .{ .operand = ucond_idx.toRef(), .payload = unroll_cb_payload },
        };

        const unroll_cond_payload = if (ui_cast_opt) |c|
            try uctx.appendBlockExtra(&.{ ui_idx, c, ucond_idx, unroll_cb })
        else
            try uctx.appendBlockExtra(&.{ ui_idx, ucond_idx, unroll_cb });
        uctx.air_instructions.items(.data)[@backingInt(unroll_cond_blk)].ty_pl.payload = unroll_cond_payload;

        const unroll_lp_payload = try uctx.appendBlockExtra(&.{ unroll_cond_blk, unroll_rep });
        uctx.air_instructions.items(.data)[@backingInt(unroll_lp)].ty_pl.payload = unroll_lp_payload;

        const guard_cb_payload = try uctx.appendCondBrExtra(guard_then_body.items, &.{guard_else_br});
        uctx.air_instructions.items(.data)[@backingInt(guard_cb)] = .{
            .pl_op = .{ .operand = has_4_idx.toRef(), .payload = guard_cb_payload },
        };

        const guard_blk_payload = try uctx.appendBlockExtra(&.{guard_cb});
        uctx.air_instructions.items(.data)[@backingInt(guard_blk)].ty_pl.payload = guard_blk_payload;

        try new_outer_body.append(uctx.gpa, guard_blk);
        try new_outer_body.append(uctx.gpa, lp); // Original scalar tail loop!

        const new_outer_payload = try uctx.appendBlockExtra(new_outer_body.items);
        uctx.air_instructions.items(.data)[@backingInt(outer_blk)].ty_pl.payload = new_outer_payload;
        uctx.air.instructions = uctx.air_instructions.slice();
        return true;
    }

    fn appendInst(uctx: *UnrollCtx, tag: Air.Inst.Tag, data: Air.Inst.Data) Allocator.Error!Air.Inst.Index {
        const idx: Air.Inst.Index = @fromBackingInt(@as(u32, @intCast(uctx.air_instructions.len)));
        try uctx.air_instructions.append(uctx.gpa, .{ .tag = tag, .data = data });
        uctx.air.instructions = uctx.air_instructions.slice();
        return idx;
    }

    fn appendBlockExtra(uctx: *UnrollCtx, body: []const Air.Inst.Index) Allocator.Error!u32 {
        const start: u32 = @intCast(uctx.air.extra.items.len);
        try uctx.air.extra.ensureUnusedCapacity(uctx.gpa, 1 + body.len);
        uctx.air.extra.appendAssumeCapacity(@intCast(body.len));
        uctx.air.extra.appendSliceAssumeCapacity(@ptrCast(body));
        return start;
    }

    fn appendCondBrExtra(
        uctx: *UnrollCtx,
        then_body: []const Air.Inst.Index,
        else_body: []const Air.Inst.Index,
    ) Allocator.Error!u32 {
        const start: u32 = @intCast(uctx.air.extra.items.len);
        try uctx.air.extra.ensureUnusedCapacity(uctx.gpa, 3 + then_body.len + else_body.len);
        uctx.air.extra.appendAssumeCapacity(@intCast(then_body.len));
        uctx.air.extra.appendAssumeCapacity(@intCast(else_body.len));
        uctx.air.extra.appendAssumeCapacity(@bitCast(Air.CondBr.BranchHints{}));
        uctx.air.extra.appendSliceAssumeCapacity(@ptrCast(then_body));
        uctx.air.extra.appendSliceAssumeCapacity(@ptrCast(else_body));
        return start;
    }

    fn remapRefKeepOuter(inst_map: []const Air.Inst.Ref, ref: Air.Inst.Ref) Air.Inst.Ref {
        const idx = ref.toIndexAllowNone() orelse return ref;
        const raw = @backingInt(idx);
        if (raw >= inst_map.len) return ref;
        const mapped = inst_map[raw];
        return if (mapped == .none) ref else mapped;
    }

    fn remapIdxKeepOuter(inst_map: []const Air.Inst.Ref, idx: Air.Inst.Index) Air.Inst.Index {
        const raw = @backingInt(idx);
        if (raw >= inst_map.len) return idx;
        const mapped = inst_map[raw];
        return if (mapped == .none) idx else mapped.toIndex().?;
    }

    fn allocForBody(
        uctx: *UnrollCtx,
        body: []const Air.Inst.Index,
        inst_map: []Air.Inst.Ref,
    ) Allocator.Error!void {
        return uctx.allocForBodySkipping(body, inst_map, &.{}, null, undefined, null, .none);
    }

    fn allocForBodySkipping(
        uctx: *UnrollCtx,
        body: []const Air.Inst.Index,
        inst_map: []Air.Inst.Ref,
        skip_reds: []const ReductionInfo,
        sub_i_alloc: ?Air.Inst.Index,
        sub_i_ty: Type,
        skip_inc_store: ?Air.Inst.Index,
        lane_i_ref: Air.Inst.Ref,
    ) Allocator.Error!void {
        for (body) |cinst| {
            const ci = @backingInt(cinst);
            if (isSkippedReductionInst(skip_reds, cinst) or (skip_inc_store != null and cinst == skip_inc_store.?)) {
                inst_map[ci] = .none;
                continue;
            }
            const ctag = uctx.air_instructions.items(.tag)[ci];
            if (sub_i_alloc) |ia| {
                if (ctag == .load) {
                    const ty_op = uctx.air_instructions.items(.data)[ci].ty_op;
                    if (ty_op.ty.toIntern() == sub_i_ty.toIntern() and uctx.resolveCounterAlloc(ty_op.operand) == ia) {
                        inst_map[ci] = lane_i_ref;
                        continue;
                    }
                }
            }
            switch (ctag) {
                .dbg_stmt => if (!uctx.full_unroll_only) {
                    inst_map[ci] = .none;
                    continue;
                },
                .dbg_empty_stmt, .dbg_var_val, .dbg_var_ptr, .dbg_arg_inline => {
                    inst_map[ci] = .none;
                    continue;
                },
                else => {},
            }
            const new_tag: Air.Inst.Tag = if (ctag == .dbg_inline_block and !uctx.full_unroll_only) .block else ctag;
            const new_idx = try uctx.appendInst(new_tag, undefined);
            inst_map[ci] = new_idx.toRef();
            uctx.air.instructions = uctx.air_instructions.slice();
            switch (ctag) {
                .block => try uctx.allocForBodySkipping(uctx.air.unwrapBlock(cinst).body, inst_map, skip_reds, sub_i_alloc, sub_i_ty, skip_inc_store, lane_i_ref),
                .dbg_inline_block => try uctx.allocForBodySkipping(uctx.air.unwrapDbgBlock(cinst).body, inst_map, skip_reds, sub_i_alloc, sub_i_ty, skip_inc_store, lane_i_ref),
                .cond_br => {
                    const cb = uctx.air.unwrapCondBr(cinst);
                    try uctx.allocForBodySkipping(cb.then_body, inst_map, skip_reds, sub_i_alloc, sub_i_ty, skip_inc_store, lane_i_ref);
                    try uctx.allocForBodySkipping(cb.else_body, inst_map, skip_reds, sub_i_alloc, sub_i_ty, skip_inc_store, lane_i_ref);
                },
                .switch_br => {
                    const sw = uctx.air.unwrapSwitch(cinst);
                    var it = sw.iterateCases();
                    while (it.next()) |case| try uctx.allocForBodySkipping(case.body, inst_map, skip_reds, sub_i_alloc, sub_i_ty, skip_inc_store, lane_i_ref);
                    const eb = it.elseBody();
                    if (eb.len > 0) try uctx.allocForBodySkipping(eb, inst_map, skip_reds, sub_i_alloc, sub_i_ty, skip_inc_store, lane_i_ref);
                },
                else => {},
            }
        }
    }

    fn cloneBody(
        uctx: *UnrollCtx,
        body: []const Air.Inst.Index,
        inst_map: []const Air.Inst.Ref,
        out: *std.ArrayListUnmanaged(Air.Inst.Index),
    ) Allocator.Error!void {
        return uctx.cloneBodySkipping(body, inst_map, out, &.{}, null, undefined, null);
    }

    fn cloneBodySkipping(
        uctx: *UnrollCtx,
        body: []const Air.Inst.Index,
        inst_map: []const Air.Inst.Ref,
        out: *std.ArrayListUnmanaged(Air.Inst.Index),
        skip_reds: []const ReductionInfo,
        sub_i_alloc: ?Air.Inst.Index,
        sub_i_ty: Type,
        skip_inc_store: ?Air.Inst.Index,
    ) Allocator.Error!void {
        const body_copy = try uctx.gpa.dupe(Air.Inst.Index, body);
        defer uctx.gpa.free(body_copy);

        for (body_copy) |cinst| {
            if (isSkippedReductionInst(skip_reds, cinst) or (skip_inc_store != null and cinst == skip_inc_store.?)) continue;
            const ci = @backingInt(cinst);
            const ctag = uctx.air_instructions.items(.tag)[ci];
            if (sub_i_alloc) |ia| {
                if (ctag == .load) {
                    const ty_op = uctx.air_instructions.items(.data)[ci].ty_op;
                    if (ty_op.ty.toIntern() == sub_i_ty.toIntern() and uctx.resolveCounterAlloc(ty_op.operand) == ia) {
                        continue;
                    }
                }
            }
            switch (ctag) {
                .dbg_stmt => if (!uctx.full_unroll_only) continue,
                .dbg_empty_stmt, .dbg_var_val, .dbg_var_ptr, .dbg_arg_inline => continue,
                else => {},
            }
            const new_idx = inst_map[ci].toIndex().?;
            const new_data = try uctx.cloneInstData(cinst, inst_map, skip_reds, sub_i_alloc, sub_i_ty, skip_inc_store);
            uctx.air_instructions.items(.data)[@backingInt(new_idx)] = new_data;
            try out.append(uctx.gpa, new_idx);
        }
    }

    fn cloneInstData(
        uctx: *UnrollCtx,
        cinst: Air.Inst.Index,
        inst_map: []const Air.Inst.Ref,
        skip_reds: []const ReductionInfo,
        sub_i_alloc: ?Air.Inst.Index,
        sub_i_ty: Type,
        skip_inc_store: ?Air.Inst.Index,
    ) Allocator.Error!Air.Inst.Data {
        const ip = &uctx.zcu.intern_pool;
        const ctag = uctx.air_instructions.items(.tag)[@backingInt(cinst)];
        const cdata = uctx.air_instructions.items(.data)[@backingInt(cinst)];

        switch (ctag) {
            .br, .switch_dispatch => {
                return .{ .br = .{
                    .block_inst = remapIdxKeepOuter(inst_map, cdata.br.block_inst),
                    .operand = remapRefKeepOuter(inst_map, cdata.br.operand),
                } };
            },
            .block => {
                var nb: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                defer nb.deinit(uctx.gpa);
                try uctx.cloneBodySkipping(uctx.air.unwrapBlock(cinst).body, inst_map, &nb, skip_reds, sub_i_alloc, sub_i_ty, skip_inc_store);
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = try uctx.appendBlockExtra(nb.items) } };
            },
            .dbg_inline_block => {
                const orig_func = uctx.air.extraData(Air.DbgInlineBlock, cdata.ty_pl.payload).data.func;
                var nb: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                defer nb.deinit(uctx.gpa);
                try uctx.cloneBodySkipping(uctx.air.unwrapDbgBlock(cinst).body, inst_map, &nb, skip_reds, sub_i_alloc, sub_i_ty, skip_inc_store);
                if (uctx.full_unroll_only) {
                    const start: u32 = @intCast(uctx.air.extra.items.len);
                    try uctx.air.extra.ensureUnusedCapacity(uctx.gpa, 2 + nb.items.len);
                    uctx.air.extra.appendAssumeCapacity(@backingInt(orig_func));
                    uctx.air.extra.appendAssumeCapacity(@intCast(nb.items.len));
                    uctx.air.extra.appendSliceAssumeCapacity(@ptrCast(nb.items));
                    return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
                }
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = try uctx.appendBlockExtra(nb.items) } };
            },
            .call => {
                const pl_op = cdata.pl_op;
                const extra = uctx.air.extraData(Air.Call, pl_op.payload);
                const args_len = extra.data.args_len;
                const args_copy = try uctx.gpa.dupe(Air.Inst.Ref, @ptrCast(uctx.air.extra.items[extra.end..][0..args_len]));
                defer uctx.gpa.free(args_copy);
                const start: u32 = @intCast(uctx.air.extra.items.len);
                try uctx.air.extra.ensureUnusedCapacity(uctx.gpa, 1 + args_len);
                uctx.air.extra.appendAssumeCapacity(args_len);
                for (args_copy) |arg| {
                    uctx.air.extra.appendAssumeCapacity(@backingInt(remapRefKeepOuter(inst_map, arg)));
                }
                return .{ .pl_op = .{
                    .operand = remapRefKeepOuter(inst_map, pl_op.operand),
                    .payload = start,
                } };
            },
            .cond_br => {
                const header = uctx.air.extraData(Air.CondBr, cdata.pl_op.payload);
                const hints = header.data.branch_hints;
                const cb = uctx.air.unwrapCondBr(cinst);
                const else_copy = try uctx.gpa.dupe(Air.Inst.Index, cb.else_body);
                defer uctx.gpa.free(else_copy);

                var new_then: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                defer new_then.deinit(uctx.gpa);
                try uctx.cloneBodySkipping(cb.then_body, inst_map, &new_then, skip_reds, sub_i_alloc, sub_i_ty, skip_inc_store);

                var new_else: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                defer new_else.deinit(uctx.gpa);
                try uctx.cloneBodySkipping(else_copy, inst_map, &new_else, skip_reds, sub_i_alloc, sub_i_ty, skip_inc_store);

                const start: u32 = @intCast(uctx.air.extra.items.len);
                try uctx.air.extra.ensureUnusedCapacity(uctx.gpa, 3 + new_then.items.len + new_else.items.len);
                uctx.air.extra.appendAssumeCapacity(@intCast(new_then.items.len));
                uctx.air.extra.appendAssumeCapacity(@intCast(new_else.items.len));
                uctx.air.extra.appendAssumeCapacity(@bitCast(hints));
                uctx.air.extra.appendSliceAssumeCapacity(@ptrCast(new_then.items));
                uctx.air.extra.appendSliceAssumeCapacity(@ptrCast(new_else.items));
                return .{ .pl_op = .{
                    .operand = remapRefKeepOuter(inst_map, cdata.pl_op.operand),
                    .payload = start,
                } };
            },
            .switch_br => {
                const sw = uctx.air.unwrapSwitch(cinst);
                const cases_len = sw.cases_len;
                const hint_bag_count = @divCeil(cases_len + 1, 10);
                const hints_copy = try uctx.gpa.dupe(u32, uctx.air.extra.items[sw.branch_hints_start..][0..hint_bag_count]);
                defer uctx.gpa.free(hints_copy);

                const SavedCase = struct {
                    items: []Air.Inst.Ref,
                    ranges: [][2]Air.Inst.Ref,
                    body: []Air.Inst.Index,
                };
                const saved = try uctx.gpa.alloc(SavedCase, cases_len);
                var saved_n: usize = 0;
                defer {
                    for (saved[0..saved_n]) |sc| {
                        uctx.gpa.free(sc.items);
                        uctx.gpa.free(sc.ranges);
                        uctx.gpa.free(sc.body);
                    }
                    uctx.gpa.free(saved);
                }
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    const ic = try uctx.gpa.dupe(Air.Inst.Ref, case.items);
                    errdefer uctx.gpa.free(ic);
                    const rc = try uctx.gpa.dupe([2]Air.Inst.Ref, case.ranges);
                    errdefer uctx.gpa.free(rc);
                    const bc = try uctx.gpa.dupe(Air.Inst.Index, case.body);
                    saved[saved_n] = .{ .items = ic, .ranges = rc, .body = bc };
                    saved_n += 1;
                }
                const else_copy = try uctx.gpa.dupe(Air.Inst.Index, it.elseBody());
                defer uctx.gpa.free(else_copy);

                const built_bodies = try uctx.gpa.alloc(std.ArrayListUnmanaged(Air.Inst.Index), cases_len);
                var built_n: usize = 0;
                defer {
                    for (built_bodies[0..built_n]) |*b| b.deinit(uctx.gpa);
                    uctx.gpa.free(built_bodies);
                }
                for (saved) |sc| {
                    var nb: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                    errdefer nb.deinit(uctx.gpa);
                    try uctx.cloneBodySkipping(sc.body, inst_map, &nb, skip_reds, sub_i_alloc, sub_i_ty, skip_inc_store);
                    built_bodies[built_n] = nb;
                    built_n += 1;
                }
                var new_else: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                defer new_else.deinit(uctx.gpa);
                if (else_copy.len > 0) try uctx.cloneBodySkipping(else_copy, inst_map, &new_else, skip_reds, sub_i_alloc, sub_i_ty, skip_inc_store);

                const start: u32 = @intCast(uctx.air.extra.items.len);
                try uctx.air.extra.append(uctx.gpa, cases_len);
                try uctx.air.extra.append(uctx.gpa, @intCast(new_else.items.len));
                try uctx.air.extra.appendSlice(uctx.gpa, hints_copy);
                for (saved, built_bodies) |sc, nb| {
                    try uctx.air.extra.append(uctx.gpa, @intCast(sc.items.len));
                    try uctx.air.extra.append(uctx.gpa, @intCast(sc.ranges.len));
                    try uctx.air.extra.append(uctx.gpa, @intCast(nb.items.len));
                    for (sc.items) |item| {
                        try uctx.air.extra.append(uctx.gpa, @backingInt(remapRefKeepOuter(inst_map, item)));
                    }
                    for (sc.ranges) |r| {
                        try uctx.air.extra.append(uctx.gpa, @backingInt(remapRefKeepOuter(inst_map, r[0])));
                        try uctx.air.extra.append(uctx.gpa, @backingInt(remapRefKeepOuter(inst_map, r[1])));
                    }
                    try uctx.air.extra.appendSlice(uctx.gpa, @ptrCast(nb.items));
                }
                try uctx.air.extra.appendSlice(uctx.gpa, @ptrCast(new_else.items));
                return .{ .pl_op = .{
                    .operand = remapRefKeepOuter(inst_map, cdata.pl_op.operand),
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
                    .lhs = remapRefKeepOuter(inst_map, cdata.bin_op.lhs),
                    .rhs = remapRefKeepOuter(inst_map, cdata.bin_op.rhs),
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
                    .operand = remapRefKeepOuter(inst_map, cdata.ty_op.operand),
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
                return .{ .un_op = remapRefKeepOuter(inst_map, cdata.un_op) };
            },

            .alloc,
            .ret_ptr,
            .breakpoint,
            .dbg_stmt,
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
                const bin = uctx.air.extraData(Air.Bin, cdata.ty_pl.payload).data;
                const start: u32 = @intCast(uctx.air.extra.items.len);
                try uctx.air.extra.ensureUnusedCapacity(uctx.gpa, 2);
                uctx.air.extra.appendAssumeCapacity(@backingInt(remapRefKeepOuter(inst_map, bin.lhs)));
                uctx.air.extra.appendAssumeCapacity(@backingInt(remapRefKeepOuter(inst_map, bin.rhs)));
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
            },

            .select, .mul_add, .legalize_vec_store_elem => {
                const bin = uctx.air.extraData(Air.Bin, cdata.pl_op.payload).data;
                const start: u32 = @intCast(uctx.air.extra.items.len);
                try uctx.air.extra.ensureUnusedCapacity(uctx.gpa, 2);
                uctx.air.extra.appendAssumeCapacity(@backingInt(remapRefKeepOuter(inst_map, bin.lhs)));
                uctx.air.extra.appendAssumeCapacity(@backingInt(remapRefKeepOuter(inst_map, bin.rhs)));
                return .{ .pl_op = .{
                    .operand = remapRefKeepOuter(inst_map, cdata.pl_op.operand),
                    .payload = start,
                } };
            },

            .aggregate_init => {
                const len = @as(usize, @intCast(cdata.ty_pl.ty.arrayLenIp(ip)));
                const elems_copy = try uctx.gpa.dupe(Air.Inst.Ref, @ptrCast(uctx.air.extra.items[cdata.ty_pl.payload..][0..len]));
                defer uctx.gpa.free(elems_copy);
                const start: u32 = @intCast(uctx.air.extra.items.len);
                try uctx.air.extra.ensureUnusedCapacity(uctx.gpa, len);
                for (elems_copy) |e| {
                    uctx.air.extra.appendAssumeCapacity(@backingInt(remapRefKeepOuter(inst_map, e)));
                }
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
            },

            .union_init => {
                const old_p = cdata.ty_pl.payload;
                const field_index = uctx.air.extra.items[old_p];
                const init_ref: Air.Inst.Ref = @fromBackingInt(uctx.air.extra.items[old_p + 1]);
                const start: u32 = @intCast(uctx.air.extra.items.len);
                try uctx.air.extra.ensureUnusedCapacity(uctx.gpa, 2);
                uctx.air.extra.appendAssumeCapacity(field_index);
                uctx.air.extra.appendAssumeCapacity(@backingInt(remapRefKeepOuter(inst_map, init_ref)));
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
            },

            .struct_field_ptr, .agg_field_val, .spirv_runtime_array_len, .field_parent_ptr => {
                const old_p = cdata.ty_pl.payload;
                const op_ref: Air.Inst.Ref = @fromBackingInt(uctx.air.extra.items[old_p]);
                const field_index = uctx.air.extra.items[old_p + 1];
                const start: u32 = @intCast(uctx.air.extra.items.len);
                try uctx.air.extra.ensureUnusedCapacity(uctx.gpa, 2);
                uctx.air.extra.appendAssumeCapacity(@backingInt(remapRefKeepOuter(inst_map, op_ref)));
                uctx.air.extra.appendAssumeCapacity(field_index);
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
            },

            .prefetch => {
                var pf = cdata.prefetch;
                pf.ptr = remapRefKeepOuter(inst_map, pf.ptr);
                return .{ .prefetch = pf };
            },

            .atomic_load => {
                var al = cdata.atomic_load;
                al.ptr = remapRefKeepOuter(inst_map, al.ptr);
                return .{ .atomic_load = al };
            },

            .wasm_memory_grow => {
                return .{ .pl_op = .{
                    .operand = remapRefKeepOuter(inst_map, cdata.pl_op.operand),
                    .payload = cdata.pl_op.payload,
                } };
            },

            else => unreachable,
        }
    }
};
