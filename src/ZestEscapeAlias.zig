//! Zest Pass 2: Escape analysis (~Escapable lifetimes) and mutable aliasing / borrow checking.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Air = @import("Air.zig");
const InternPool = @import("InternPool.zig");
const Type = @import("Type.zig");
const Value = @import("Value.zig");
const Zcu = @import("Zcu.zig");
const Zir = std.zig.Zir;
const ZestCommon = @import("ZestCommon.zig");
const ZestPlace = @import("ZestPlace.zig");
const DbgLoc = ZestCommon.DbgLoc;
const Note = ZestCommon.Note;
const SliceRange = ZestCommon.SliceRange;

const EscapeKind = ZestPlace.EscapeKind;
const EscapeSource = ZestPlace.EscapeSource;
const SplitPair = ZestPlace.SplitPair;
const Projection = ZestPlace.Projection;
const ProjPath = ZestPlace.ProjPath;
const StoredPlace = ZestPlace.StoredPlace;
const StoredSplitPair = ZestPlace.StoredSplitPair;
const Place = ZestPlace.Place;
const Borrow = ZestPlace.Borrow;
const OpaquePlace = ZestPlace.OpaquePlace;
const AllocState = ZestPlace.AllocState;
const AnalysisState = ZestPlace.AnalysisState;
const VisitedAlloc = ZestPlace.VisitedAlloc;
const StoredPathMatch = ZestPlace.StoredPathMatch;

const AllocKind = enum {
    local_var,
    temporary,
    arena,
};

const AllocInfo = struct {
    inst: Air.Inst.Index,
    is_ret_ptr: bool,
    scope_depth: u32,
    kind: AllocKind,
    has_dbg_name: bool,
    var_name: ?[:0]const u8,
    decl_loc: ?DbgLoc,
};

const ScopeKind = enum {
    main,
    block,
    loop,
    arm,
};

const ScopeFrame = struct {
    kind: ScopeKind,
    inst: ?Air.Inst.Index,
    start_pos: u32,
    end_pos: u32,
    container_end_pos: u32,
    never_resumes_parent: bool,
};

const ExitKind = enum {
    terminated,
    fallthrough,
};

const InstVal = struct {
    escape: []const EscapeSource = &.{},
    places: []const Place = &.{},
    opaque_field_places: []const OpaquePlace = &.{},
    split_pair: ?SplitPair = null,
    nested_split_pairs: []const StoredSplitPair = &.{},
    field_borrows: []const Borrow = &.{},
    out_slice_paths: []const ProjPath = &.{},
    arg_ptr: bool = false,
    global_ptr: ?InternPool.Nav.Index = null,
    borrow_parent: ?Air.Inst.Index = null,
    spill_parents: []const Air.Inst.Index = &.{},
    alloc_borrow_src: ?u32 = null,
    alloc_borrow_srcs: []const u32 = &.{},
    agg_elems: []const Air.Inst.Ref = &.{},

    fn isEmpty(self: InstVal) bool {
        return self.escape.len == 0 and
            self.places.len == 0 and
            self.opaque_field_places.len == 0 and
            self.split_pair == null and
            self.nested_split_pairs.len == 0 and
            self.field_borrows.len == 0 and
            self.out_slice_paths.len == 0 and
            !self.arg_ptr and
            self.global_ptr == null and
            self.borrow_parent == null and
            self.spill_parents.len == 0 and
            self.alloc_borrow_src == null and
            self.alloc_borrow_srcs.len == 0 and
            self.agg_elems.len == 0;
    }
};

const InlineArgUse = struct {
    use_pos: u32,
    blk_end: u32,
    callsite_loc: DbgLoc,
    param_name: [:0]const u8,
};

const BlockJoin = struct {
    state: ?AnalysisState = null,
    res: InstVal = .{},
    has_borrow: bool = false,
};

const DbgPos = ZestCommon.DbgPos;

const Checker = struct {
    arena: Allocator,
    zcu: *Zcu,
    air: *const Air,
    anal_unit: InternPool.AnalUnit,
    cur_nav: InternPool.Nav.Index,
    cur_dbg: ?DbgPos = null,
    cur_is_zest: bool,
    caller_is_zest: bool = false,
    skip_inline_container_borrows: bool = false,
    cur_body: []const Air.Inst.Index = &.{},

    allocs: std.ArrayList(AllocInfo) = .empty,
    alloc_indices: std.AutoHashMapUnmanaged(Air.Inst.Index, u32) = .empty,

    // Pre-pass CFG & liveness tables indexed by `@backingInt(inst)`
    inst_pos: []u32 = &.{},
    inst_end: []u32 = &.{},
    inst_dbg: []DbgLoc = &.{},
    pos_to_inst: []Air.Inst.Index = &.{},
    use_offsets: []u32 = &.{},
    use_counts: []u32 = &.{},
    use_positions: []u32 = &.{},
    next_pos: u32 = 1,
    inline_arg_uses: std.AutoHashMapUnmanaged(Air.Inst.Index, std.ArrayListUnmanaged(InlineArgUse)) = .empty,

    // Per-SSA value tracked properties
    inst_vals: std.AutoHashMapUnmanaged(Air.Inst.Index, InstVal) = .empty,
    dbg_val_named_insts: std.AutoHashMapUnmanaged(Air.Inst.Index, void) = .empty,
    readonly_mal_insts: std.AutoHashMapUnmanaged(Air.Inst.Index, void) = .empty,

    // Block/loop join state for flow-sensitive escape & borrow propagation
    block_joins: std.AutoHashMapUnmanaged(Air.Inst.Index, BlockJoin) = .empty,
    loop_repeats: std.AutoHashMapUnmanaged(Air.Inst.Index, ?AnalysisState) = .empty,
    cur_split_epoch: u64 = 0,

    scope_stack: std.ArrayList(ScopeFrame) = .empty,

    fn isAliasCheckActive(self: *const Checker) bool {
        return (self.cur_is_zest or self.caller_is_zest) and !self.skip_inline_container_borrows;
    }

    fn currentLoc(self: *const Checker) DbgLoc {
        return ZestCommon.makeDbgLoc(self.cur_nav, self.cur_dbg);
    }

    fn allocToLoc(self: *const Checker, alloc_idx: u32) ?Note {
        if (alloc_idx >= self.allocs.items.len) return null;
        const info = self.allocs.items[alloc_idx];
        const dl = info.decl_loc orelse return null;
        const msg: []const u8 = switch (info.kind) {
            .arena => "local ArenaAllocator declared here",
            .temporary => "temporary value created here",
            .local_var => "local variable declared here",
        };
        return .{
            .src_loc = ZestCommon.resolveLoc(self.zcu, dl),
            .msg = msg,
        };
    }

    // -----------------------------------------------------------------------
    // Pre-pass: assign preorder positions, scope depths, alloc metadata, uses
    // -----------------------------------------------------------------------

    fn runPrePass(self: *Checker) Allocator.Error!void {
        const n = self.air.instructions.len;
        self.inst_pos = try self.arena.alloc(u32, n);
        self.inst_end = try self.arena.alloc(u32, n);
        self.inst_dbg = try self.arena.alloc(DbgLoc, n);
        self.use_counts = try self.arena.alloc(u32, n);
        @memset(self.inst_pos, 0);
        @memset(self.inst_end, 0);
        @memset(self.inst_dbg, ZestCommon.makeDbgLoc(self.cur_nav, null));
        @memset(self.use_counts, 0);

        // Pass 1: positions, allocs, scope depths, and operand use counts
        var pre_dbg: ?DbgPos = null;
        var pre_nav = self.cur_nav;
        _ = try self.prePassBody(self.air.getMainBody(), 1, &pre_nav, &pre_dbg, true);

        // Build CSR offsets for use positions
        self.use_offsets = try self.arena.alloc(u32, n + 1);
        var total_uses: u32 = 0;
        for (self.use_counts, 0..) |cnt, i| {
            self.use_offsets[i] = total_uses;
            total_uses += cnt;
        }
        self.use_offsets[n] = total_uses;
        self.use_positions = try self.arena.alloc(u32, total_uses);
        self.pos_to_inst = try self.arena.alloc(Air.Inst.Index, self.next_pos);
        if (self.pos_to_inst.len > 0) self.pos_to_inst[0] = @enumFromInt(0);
        @memset(self.use_counts, 0);

        // Pass 2: fill use positions
        _ = try self.prePassBody(self.air.getMainBody(), 1, &pre_nav, &pre_dbg, false);
    }

    fn recordUse(self: *Checker, ref: Air.Inst.Ref, use_pos: u32, count_only: bool) void {
        const def_inst = ref.toIndex() orelse return;
        const idx = @backingInt(def_inst);
        if (idx >= self.use_counts.len) return;
        if (count_only) {
            self.use_counts[idx] += 1;
        } else {
            const slot = self.use_offsets[idx] + self.use_counts[idx];
            self.use_counts[idx] += 1;
            self.use_positions[slot] = use_pos;
        }
    }

    fn prePassBody(
        self: *Checker,
        body: []const Air.Inst.Index,
        scope_depth: u32,
        cur_nav: *InternPool.Nav.Index,
        cur_dbg: *?DbgPos,
        count_only: bool,
    ) Allocator.Error!u32 {
        const air = self.air;
        const tags = air.instructions.items(.tag);
        const datas = air.instructions.items(.data);
        const ip = &self.zcu.intern_pool;

        var max_pos: u32 = if (self.next_pos > 0) self.next_pos - 1 else 0;

        for (body) |inst| {
            const idx = @backingInt(inst);
            const tag = tags[idx];
            const data = datas[idx];
            const pos = if (count_only) blk: {
                const p = self.next_pos;
                self.next_pos += 1;
                self.inst_pos[idx] = p;
                self.inst_dbg[idx] = ZestCommon.makeDbgLoc(cur_nav.*, cur_dbg.*);
                break :blk p;
            } else blk: {
                const p = self.inst_pos[idx];
                if (p < self.pos_to_inst.len) self.pos_to_inst[p] = inst;
                break :blk p;
            };

            var end_pos = pos;

            switch (tag) {
                .dbg_stmt => if (count_only) {
                    cur_dbg.* = .{ .line = data.dbg_stmt.line, .column = data.dbg_stmt.column };
                },
                .dbg_var_ptr => if (count_only) {
                    if (data.pl_op.operand.toIndex()) |alloc_inst| {
                        if (self.alloc_indices.get(alloc_inst)) |aidx| {
                            const nts: Air.NullTerminatedString = @enumFromInt(data.pl_op.payload);
                            self.allocs.items[aidx].has_dbg_name = true;
                            self.allocs.items[aidx].var_name = nts.toSlice(air.*);
                        }
                    }
                },
                .dbg_var_val => if (count_only) {
                    if (data.pl_op.operand.toIndex()) |val_inst| {
                        try self.dbg_val_named_insts.put(self.arena, val_inst, {});
                    }
                },
                .dbg_arg_inline => {
                    // Metadata only — do not count as a runtime use for NLL.
                },
                .alloc, .ret_ptr => if (count_only) {
                    const aidx: u32 = @intCast(self.allocs.items.len);
                    try self.alloc_indices.put(self.arena, inst, aidx);
                    const ptr_ty = air.typeOfIndex(inst, ip);
                    const child_ty = ptr_ty.childType(self.zcu);
                    const kind: AllocKind = if (typeContainsArenaAllocator(child_ty, self.zcu))
                        .arena
                    else
                        .local_var;
                    const loc: ?DbgLoc = ZestCommon.makeDbgLoc(cur_nav.*, cur_dbg.*);
                    try self.allocs.append(self.arena, .{
                        .inst = inst,
                        .is_ret_ptr = tag == .ret_ptr,
                        .scope_depth = scope_depth,
                        .kind = kind,
                        .has_dbg_name = false,
                        .var_name = null,
                        .decl_loc = loc,
                    });
                },
                .store, .store_safe => {
                    if (count_only) {
                        // Mark alloc initialized from a call result (not ArenaAllocator/ArrayList) as temporary.
                        if (data.bin_op.lhs.toIndex()) |lhs_inst| {
                            if (self.alloc_indices.get(lhs_inst)) |aidx| {
                                if (data.bin_op.rhs.toIndex()) |rhs_inst| {
                                    const rtag = tags[@backingInt(rhs_inst)];
                                    if ((rtag == .call or rtag == .call_always_tail or rtag == .call_never_tail or rtag == .call_never_inline) and
                                        self.allocs.items[aidx].kind == .local_var)
                                    {
                                        const child_ty = air.typeOfIndex(lhs_inst, ip).childType(self.zcu);
                                        if (child_ty.zigTypeTag(self.zcu) == .array) {
                                            self.allocs.items[aidx].kind = .temporary;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    self.recordUse(data.bin_op.lhs, pos, count_only);
                    self.recordUse(data.bin_op.rhs, pos, count_only);
                },
                .block => {
                    const blk = air.unwrapBlock(inst);
                    const saved_dbg = cur_dbg.*;
                    const sub_end = try self.prePassBody(blk.body, scope_depth + 1, cur_nav, cur_dbg, count_only);
                    cur_dbg.* = saved_dbg;
                    end_pos = @max(end_pos, sub_end);
                },
                .loop => {
                    const blk = air.unwrapBlock(inst);
                    const saved_dbg = cur_dbg.*;
                    const sub_end = try self.prePassBody(blk.body, scope_depth + 1, cur_nav, cur_dbg, count_only);
                    cur_dbg.* = saved_dbg;
                    end_pos = @max(end_pos, sub_end);
                },
                .dbg_inline_block => {
                    const dbg_blk = air.unwrapDbgBlock(inst);
                    if (!count_only) {
                        const callsite_loc = self.inst_dbg[idx];
                        const blk_end = self.inst_end[idx];
                        for (dbg_blk.body) |sub_inst| {
                            const sidx = @backingInt(sub_inst);
                            if (tags[sidx] != .dbg_arg_inline) continue;
                            if (datas[sidx].pl_op.operand.toIndex()) |arg_inst| {
                                const nts: Air.NullTerminatedString = @enumFromInt(datas[sidx].pl_op.payload);
                                const gop = try self.inline_arg_uses.getOrPut(self.arena, arg_inst);
                                if (!gop.found_existing) gop.value_ptr.* = .empty;
                                try gop.value_ptr.append(self.arena, .{
                                    .use_pos = pos,
                                    .blk_end = blk_end,
                                    .callsite_loc = callsite_loc,
                                    .param_name = nts.toSlice(air.*),
                                });
                            }
                        }
                    }
                    const saved_nav = cur_nav.*;
                    const saved_dbg = cur_dbg.*;
                    cur_nav.* = self.zcu.funcInfo(dbg_blk.func).owner_nav;
                    cur_dbg.* = null;
                    const sub_end = try self.prePassBody(dbg_blk.body, scope_depth + 1, cur_nav, cur_dbg, count_only);
                    cur_nav.* = saved_nav;
                    cur_dbg.* = saved_dbg;
                    end_pos = @max(end_pos, sub_end);
                },
                .cond_br => {
                    const cb = air.unwrapCondBr(inst);
                    self.recordUse(cb.condition, pos, count_only);
                    const saved_dbg = cur_dbg.*;
                    const e1 = try self.prePassBody(cb.then_body, scope_depth + 1, cur_nav, cur_dbg, count_only);
                    cur_dbg.* = saved_dbg;
                    const e2 = try self.prePassBody(cb.else_body, scope_depth + 1, cur_nav, cur_dbg, count_only);
                    end_pos = @max(end_pos, @max(e1, e2));
                },
                .switch_br, .loop_switch_br => {
                    const sw = air.unwrapSwitch(inst);
                    self.recordUse(sw.operand, pos, count_only);
                    const saved_dbg = cur_dbg.*;
                    var it = sw.iterateCases();
                    while (it.next()) |c| {
                        cur_dbg.* = saved_dbg;
                        const ce = try self.prePassBody(c.body, scope_depth + 1, cur_nav, cur_dbg, count_only);
                        end_pos = @max(end_pos, ce);
                    }
                    const else_body = it.elseBody();
                    if (else_body.len > 0) {
                        cur_dbg.* = saved_dbg;
                        const ee = try self.prePassBody(else_body, scope_depth + 1, cur_nav, cur_dbg, count_only);
                        end_pos = @max(end_pos, ee);
                    }
                },
                .@"try", .try_cold => {
                    const tr = air.unwrapTry(inst);
                    self.recordUse(tr.error_union, pos, count_only);
                    const saved_dbg = cur_dbg.*;
                    const ee = try self.prePassBody(tr.else_body, scope_depth + 1, cur_nav, cur_dbg, count_only);
                    cur_dbg.* = saved_dbg;
                    end_pos = @max(end_pos, ee);
                },
                .try_ptr, .try_ptr_cold => {
                    const tp = air.unwrapTryPtr(inst);
                    self.recordUse(tp.error_union_ptr, pos, count_only);
                    const saved_dbg = cur_dbg.*;
                    const ee = try self.prePassBody(tp.else_body, scope_depth + 1, cur_nav, cur_dbg, count_only);
                    cur_dbg.* = saved_dbg;
                    end_pos = @max(end_pos, ee);
                },
                else => self.recordInstructionOperandUses(inst, pos, count_only),
            }

            if (count_only) {
                self.inst_end[idx] = end_pos;
            }
            max_pos = @max(max_pos, end_pos);
        }
        return max_pos;
    }

    fn recordInstructionOperandUses(self: *Checker, inst: Air.Inst.Index, pos: u32, count_only: bool) void {
        const air = self.air;
        const idx = @backingInt(inst);
        const tag = air.instructions.items(.tag)[idx];
        const data = air.instructions.items(.data)[idx];

        switch (tag) {
            .arg,
            .alloc,
            .ret_ptr,
            .inferred_alloc,
            .inferred_alloc_comptime,
            .trap,
            .breakpoint,
            .ret_addr,
            .frame_addr,
            .unreach,
            .dbg_stmt,
            .dbg_empty_stmt,
            .dbg_var_ptr,
            .dbg_var_val,
            .dbg_arg_inline,
            .err_return_trace,
            .save_err_return_trace_index,
            .runtime_nav_ptr,
            .c_va_start,
            .wasm_memory_size,
            .work_item_id,
            .work_group_size,
            .work_group_id,
            .block,
            .loop,
            .dbg_inline_block,
            .cond_br,
            .switch_br,
            .loop_switch_br,
            .@"try",
            .try_cold,
            .try_ptr,
            .try_ptr_cold,
            .repeat,
            => {},

            .br, .switch_dispatch => self.recordUse(data.br.operand, pos, count_only),

            .ret,
            .ret_safe,
            .ret_load,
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
            .set_err_return_trace,
            .c_va_end,
            => self.recordUse(data.un_op, pos, count_only),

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
            .fptrunc,
            .fpext,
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
            .float_from_int,
            .splat,
            .int_from_float,
            .int_from_float_optimized,
            .int_from_float_safe,
            .int_from_float_optimized_safe,
            .get_union_tag,
            .clz,
            .ctz,
            .popcount,
            .byte_swap,
            .bit_reverse,
            .abs,
            .error_set_has_value,
            .addrspace_cast,
            .c_va_arg,
            .c_va_copy,
            => self.recordUse(data.ty_op.operand, pos, count_only),

            .add,
            .add_optimized,
            .add_safe,
            .add_wrap,
            .add_sat,
            .sub,
            .sub_optimized,
            .sub_safe,
            .sub_wrap,
            .sub_sat,
            .mul,
            .mul_optimized,
            .mul_safe,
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
            .store,
            .store_safe,
            .atomic_store_unordered,
            .atomic_store_monotonic,
            .atomic_store_release,
            .atomic_store_seq_cst,
            .array_elem_val,
            .slice_elem_val,
            .ptr_elem_val,
            .set_union_tag,
            .memcpy,
            .memmove,
            .memset,
            .memset_safe,
            .legalize_vec_elem_val,
            => {
                self.recordUse(data.bin_op.lhs, pos, count_only);
                self.recordUse(data.bin_op.rhs, pos, count_only);
            },

            .slice,
            .slice_elem_ptr,
            .ptr_elem_ptr,
            .ptr_add,
            .ptr_sub,
            .add_with_overflow,
            .sub_with_overflow,
            .mul_with_overflow,
            .shl_with_overflow,
            => {
                const bin = air.extraData(Air.Bin, data.ty_pl.payload).data;
                self.recordUse(bin.lhs, pos, count_only);
                self.recordUse(bin.rhs, pos, count_only);
            },
            .struct_field_ptr, .agg_field_val, .spirv_runtime_array_len => {
                const sf = air.extraData(Air.StructField, data.ty_pl.payload).data;
                self.recordUse(sf.struct_operand, pos, count_only);
            },
            .union_init => {
                const ui = air.extraData(Air.UnionInit, data.ty_pl.payload).data;
                self.recordUse(ui.init, pos, count_only);
            },
            .aggregate_init => {
                const len = @as(usize, @intCast(data.ty_pl.ty.arrayLen(self.zcu)));
                const elems: []const Air.Inst.Ref = @ptrCast(air.extra.items[data.ty_pl.payload..][0..len]);
                for (elems) |elem| self.recordUse(elem, pos, count_only);
            },
            .call, .call_always_tail, .call_never_tail, .call_never_inline => {
                const call = air.unwrapCall(inst);
                self.recordUse(call.callee, pos, count_only);
                for (call.args) |arg| self.recordUse(arg, pos, count_only);
            },
            .select => {
                self.recordUse(data.pl_op.operand, pos, count_only);
                const bin = air.extraData(Air.Bin, data.pl_op.payload).data;
                self.recordUse(bin.lhs, pos, count_only);
                self.recordUse(bin.rhs, pos, count_only);
            },
            .mul_add => {
                self.recordUse(data.pl_op.operand, pos, count_only);
                const bin = air.extraData(Air.Bin, data.pl_op.payload).data;
                self.recordUse(bin.lhs, pos, count_only);
                self.recordUse(bin.rhs, pos, count_only);
            },
            .atomic_load => self.recordUse(data.atomic_load.ptr, pos, count_only),
            .prefetch => self.recordUse(data.prefetch.ptr, pos, count_only),
            .atomic_rmw => {
                self.recordUse(data.pl_op.operand, pos, count_only);
                const rmw = air.extraData(Air.AtomicRmw, data.pl_op.payload).data;
                self.recordUse(rmw.operand, pos, count_only);
            },
            .cmpxchg_weak, .cmpxchg_strong => {
                const cx = air.extraData(Air.Cmpxchg, data.ty_pl.payload).data;
                self.recordUse(cx.ptr, pos, count_only);
                self.recordUse(cx.expected_value, pos, count_only);
                self.recordUse(cx.new_value, pos, count_only);
            },
            .cmp_vector, .cmp_vector_optimized => {
                const vc = air.extraData(Air.VectorCmp, data.ty_pl.payload).data;
                self.recordUse(vc.lhs, pos, count_only);
                self.recordUse(vc.rhs, pos, count_only);
            },
            .field_parent_ptr => {
                const fp = air.extraData(Air.FieldParentPtr, data.ty_pl.payload).data;
                self.recordUse(fp.field_ptr, pos, count_only);
            },
            .wasm_memory_grow => self.recordUse(data.pl_op.operand, pos, count_only),
            .shuffle_one => {
                const sh = air.unwrapShuffleOne(self.zcu, inst);
                self.recordUse(sh.operand, pos, count_only);
            },
            .shuffle_two => {
                const sh = air.unwrapShuffleTwo(self.zcu, inst);
                self.recordUse(sh.operand_a, pos, count_only);
                self.recordUse(sh.operand_b, pos, count_only);
            },
            .assembly => {
                const ua = air.unwrapAsm(inst);
                for (ua.outputs) |o| if (o != .none) self.recordUse(o, pos, count_only);
                for (ua.inputs) |i| self.recordUse(i, pos, count_only);
            },
            .reduce, .reduce_optimized => self.recordUse(data.reduce.operand, pos, count_only),
            .legalize_vec_store_elem => {
                self.recordUse(data.pl_op.operand, pos, count_only);
                const bin = air.extraData(Air.Bin, data.pl_op.payload).data;
                self.recordUse(bin.lhs, pos, count_only);
                self.recordUse(bin.rhs, pos, count_only);
            },
            .legalize_compiler_rt_call => {
                const rt = air.unwrapCompilerRtCall(inst);
                for (rt.args) |arg| self.recordUse(arg, pos, count_only);
            },
        }
    }

    /// Returns true if `def_inst` is used at any reachable point strictly after `cur_pos`
    /// (or anywhere inside an enclosing loop if `def_inst` was defined outside that loop).
    fn isLiveInFuture(self: *const Checker, def_inst: Air.Inst.Index, cur_pos: u32) bool {
        const idx = @backingInt(def_inst);
        if (idx >= self.use_offsets.len - 1) return false;
        const start = self.use_offsets[idx];
        const end = self.use_offsets[idx + 1];
        if (start == end) return false;
        const uses = self.use_positions[start..end];
        const def_pos = self.inst_pos[idx];

        var lo: u32 = cur_pos + 1;
        var i: usize = self.scope_stack.items.len;
        while (i > 0) {
            i -= 1;
            const frame = self.scope_stack.items[i];
            if (frame.kind == .loop and def_pos < frame.start_pos) {
                for (uses) |upos| {
                    if (upos >= frame.start_pos and upos <= frame.end_pos) return true;
                }
            } else {
                for (uses) |upos| {
                    if (upos >= lo and upos <= frame.end_pos) return true;
                }
            }
            if (frame.never_resumes_parent) break;
            lo = frame.container_end_pos + 1;
        }
        return false;
    }

    /// Returns true if all uses of `inst` are solely compiler-internal accesses
    /// (loads, slice header reads, null/err checks, or unnamed field/unwrap ptrs
    /// whose own uses are solely compiler-internal accesses).
    fn usesAreCompilerSpillAccessOnly(self: *const Checker, inst: Air.Inst.Index, depth: u8) bool {
        if (depth >= 4) return false;
        const idx = @backingInt(inst);
        if (idx >= self.use_offsets.len - 1) return false;
        const start = self.use_offsets[idx];
        const end = self.use_offsets[idx + 1];
        if (start == end) return false;
        const tags = self.air.instructions.items(.tag);
        for (self.use_positions[start..end]) |upos| {
            if (upos == 0 or upos >= self.pos_to_inst.len) return false;
            const u_inst = self.pos_to_inst[upos];
            const utag = tags[@backingInt(u_inst)];
            switch (utag) {
                .load,
                .atomic_load,
                .slice_len,
                .slice_ptr,
                .is_null,
                .is_non_null,
                .is_null_ptr,
                .is_non_null_ptr,
                .is_err,
                .is_non_err,
                .is_err_ptr,
                .is_non_err_ptr,
                => {},
                .ptr_slice_len_ptr,
                .ptr_slice_ptr_ptr,
                .struct_field_ptr_index_0,
                .struct_field_ptr_index_1,
                .struct_field_ptr_index_2,
                .struct_field_ptr_index_3,
                .struct_field_ptr,
                .optional_payload_ptr,
                .unwrap_errunion_payload_ptr,
                .unwrap_errunion_err_ptr,
                => {
                    if (self.dbg_val_named_insts.contains(u_inst)) return false;
                    if (!self.usesAreCompilerSpillAccessOnly(u_inst, depth + 1)) return false;
                },
                else => return false,
            }
        }
        return true;
    }

    /// Shared check for an unnamed compiler spill cast `*const ChildTy` of `spill_aidx`
    /// whose uses are solely compiler-internal accesses. Returns the unwrapped child
    /// type on match, or `null` otherwise.
    fn isUnnamedSpillCastCore(
        self: *const Checker,
        cast_inst: Air.Inst.Index,
        raw_res_ty: Type,
        spill_aidx: u32,
    ) ?Type {
        if (self.dbg_val_named_insts.contains(cast_inst)) return null;
        if (spill_aidx >= self.allocs.items.len or self.allocs.items[spill_aidx].has_dbg_name) return null;
        if (isPoisonOrNone(raw_res_ty)) return null;
        const res_ty = unwrapOptAndErr(raw_res_ty, self.zcu);
        if (isPoisonOrNone(res_ty) or res_ty.zigTypeTag(self.zcu) != .pointer or res_ty.ptrSize(self.zcu) != .one) return null;
        if (res_ty.ptrIsMutable(self.zcu)) return null;
        const raw_alloc_ptr_ty = self.air.typeOfIndex(self.allocs.items[spill_aidx].inst, &self.zcu.intern_pool);
        if (isPoisonOrNone(raw_alloc_ptr_ty)) return null;
        const alloc_ptr_ty = unwrapOptAndErr(raw_alloc_ptr_ty, self.zcu);
        if (isPoisonOrNone(alloc_ptr_ty) or alloc_ptr_ty.zigTypeTag(self.zcu) != .pointer) return null;
        const child_ty = res_ty.childType(self.zcu);
        if (child_ty.toIntern() != alloc_ptr_ty.childType(self.zcu).toIntern()) return null;
        if (!self.usesAreCompilerSpillAccessOnly(cast_inst, 0)) return null;
        return child_ty;
    }

    /// Returns true when `cast_inst` is an unnamed Zig Sema prologue spill cast
    /// (`ptr_cast(*const ParamTy, %spill)`) of raw `.arg` parameter borrows,
    /// used exclusively for compiler-internal accesses rather than user borrows.
    fn isUnnamedSameTypeCompilerSpillCast(self: *const Checker, cast_inst: Air.Inst.Index) bool {
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        switch (tags[@backingInt(cast_inst)]) {
            .ptr_cast, .bit_cast, .addrspace_cast => {},
            else => return false,
        }
        const op = datas[@backingInt(cast_inst)].ty_op.operand;
        const op_inst = op.toIndex() orelse return false;
        const spill_aidx = self.alloc_indices.get(op_inst) orelse return false;
        const ip = &self.zcu.intern_pool;
        const child_ty = self.isUnnamedSpillCastCore(cast_inst, self.air.typeOfIndex(cast_inst, ip), spill_aidx) orelse return false;
        return isTypedPtrOrSlice(child_ty, self.zcu);
    }

    fn isUnnamedCompilerParamSpillCast(
        self: *const Checker,
        cast_inst: Air.Inst.Index,
        res_ty: Type,
        spill_aidx: u32,
        stored_borrows: []const Borrow,
    ) bool {
        if (stored_borrows.len == 0) return false;
        const tags = self.air.instructions.items(.tag);
        for (stored_borrows) |sb| {
            if (sb.place.root != .param or
                sb.place.projs.len != 0 or
                sb.place.splits.len != 0 or
                sb.stored_projs.len != 0 or
                sb.is_opaque_composite)
            {
                return false;
            }
            const p_inst = sb.parent_inst orelse return false;
            if (tags[@backingInt(p_inst)] != .arg) return false;
        }
        return self.isUnnamedSpillCastCore(cast_inst, res_ty, spill_aidx) != null;
    }

    fn isAliasCheckOnly(self: *const Checker, inst: Air.Inst.Index, depth: u8) bool {
        if (depth >= 16) return false;
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        const tag = tags[@backingInt(inst)];
        switch (tag) {
            .cmp_gte, .cmp_lte, .cmp_lt, .cmp_gt, .cmp_eq, .cmp_neq, .slice_len => return true,
            .ptr_cast, .ptr_add, .slice_ptr => {
                if (tag == .ptr_cast) {
                    const ty = datas[@backingInt(inst)].ty_op.ty;
                    if (ty.zigTypeTag(self.zcu) != .pointer or ty.ptrSize(self.zcu) != .many) return false;
                }
                const idx = @backingInt(inst);
                if (idx >= self.use_offsets.len - 1) return false;
                const start = self.use_offsets[idx];
                const end = self.use_offsets[idx + 1];
                if (start == end) return false;
                for (self.use_positions[start..end]) |upos| {
                    if (upos == 0 or upos >= self.pos_to_inst.len) return false;
                    if (!self.isAliasCheckOnly(self.pos_to_inst[upos], depth + 1)) return false;
                }
                return true;
            },
            else => return false,
        }
    }

    fn isUsedOnlyForMemcpyOrMemmove(self: *const Checker, inst: Air.Inst.Index, depth: u8) bool {
        if (depth >= 4) return false;
        const idx = @backingInt(inst);
        if (idx >= self.use_offsets.len - 1) return false;
        const start = self.use_offsets[idx];
        const end = self.use_offsets[idx + 1];
        if (start == end) return false;

        const tags = self.air.instructions.items(.tag);
        var saw_copy = false;

        for (self.use_positions[start..end]) |upos| {
            if (upos == 0 or upos >= self.pos_to_inst.len) return false;
            const u_inst = self.pos_to_inst[upos];
            const utag = tags[@backingInt(u_inst)];
            switch (utag) {
                .memcpy, .memmove => saw_copy = true,
                .array_to_slice, .slice_ptr, .ptr_cast => {
                    if (self.isUsedOnlyForMemcpyOrMemmove(u_inst, depth + 1)) {
                        saw_copy = true;
                    } else if (!self.isAliasCheckOnly(u_inst, depth + 1)) {
                        return false;
                    }
                },
                else => {
                    if (!self.isAliasCheckOnly(u_inst, depth + 1)) return false;
                },
            }
        }
        return saw_copy;
    }

    fn mergeCopyOverlapTarget(target_call: *?Air.Inst.Index, cand: Air.Inst.Index) bool {
        if (target_call.*) |prev| return prev == cand;
        target_call.* = cand;
        return true;
    }

    fn checkCopyOverlapUseChain(
        self: *const Checker,
        u_inst: Air.Inst.Index,
        depth: u8,
        target_call: *?Air.Inst.Index,
        allow_alias_check: bool,
    ) bool {
        if (self.usedOnlyAsCopyOverlapSource(u_inst, depth + 1)) |tc| {
            return mergeCopyOverlapTarget(target_call, tc);
        }
        return allow_alias_check and self.isAliasCheckOnly(u_inst, depth + 1);
    }

    fn usedOnlyAsCopyOverlapSource(self: *const Checker, inst: Air.Inst.Index, depth: u8) ?Air.Inst.Index {
        if (depth >= 16) return null;
        if (self.dbg_val_named_insts.contains(inst)) return null;
        const idx = @backingInt(inst);
        if (idx >= self.use_offsets.len - 1) return null;
        const start = self.use_offsets[idx];
        const end = self.use_offsets[idx + 1];
        if (start == end) return null;

        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        const cur_ref = inst.toRef();
        var target_call: ?Air.Inst.Index = null;

        for (self.use_positions[start..end]) |upos| {
            if (upos == 0 or upos >= self.pos_to_inst.len) return null;
            const u_inst = self.pos_to_inst[upos];
            const utag = tags[@backingInt(u_inst)];
            const udata = datas[@backingInt(u_inst)];
            switch (utag) {
                .call, .call_always_tail, .call_never_tail, .call_never_inline => {
                    const call = self.air.unwrapCall(u_inst);
                    if (call.callee == cur_ref) return null;
                    if (!self.isStdMemCopyOverlapSafeCall(call.callee, call.args)) return null;
                    if (call.args.len < 2 or call.args[1] != cur_ref or call.args[0] == cur_ref) return null;
                    for (call.args[2..]) |arg| {
                        if (arg == cur_ref) return null;
                    }
                    if (!mergeCopyOverlapTarget(&target_call, u_inst)) return null;
                },
                .load, .atomic_load => {
                    const u_ptr = if (utag == .load) udata.ty_op.operand else udata.atomic_load.ptr;
                    if (u_ptr != cur_ref) return null;
                    if (!self.checkCopyOverlapUseChain(u_inst, depth, &target_call, false)) return null;
                },
                .array_to_slice,
                .slice_ptr,
                .ptr_cast,
                .bit_cast,
                .addrspace_cast,
                .struct_field_ptr_index_0,
                .struct_field_ptr_index_1,
                .struct_field_ptr_index_2,
                .struct_field_ptr_index_3,
                => {
                    if (udata.ty_op.operand != cur_ref) return null;
                    if (!self.checkCopyOverlapUseChain(u_inst, depth, &target_call, true)) return null;
                },
                .struct_field_ptr => {
                    const sf = self.air.extraData(Air.StructField, udata.ty_pl.payload).data;
                    if (sf.struct_operand != cur_ref) return null;
                    if (!self.checkCopyOverlapUseChain(u_inst, depth, &target_call, true)) return null;
                },
                .slice, .slice_elem_ptr, .ptr_elem_ptr, .ptr_add, .ptr_sub => {
                    const bin = self.air.extraData(Air.Bin, udata.ty_pl.payload).data;
                    if (bin.lhs != cur_ref or bin.rhs == cur_ref) return null;
                    if (!self.checkCopyOverlapUseChain(u_inst, depth, &target_call, true)) return null;
                },
                else => {
                    if (!self.isAliasCheckOnly(u_inst, depth + 1)) return null;
                },
            }
        }
        return target_call;
    }

    fn isImmediateArrayToSliceCallArg(self: *const Checker, cur_pos: u32) bool {
        if (cur_pos == 0 or cur_pos >= self.pos_to_inst.len) return false;
        const cur_inst = self.pos_to_inst[cur_pos];
        const tags = self.air.instructions.items(.tag);
        if (tags[@backingInt(cur_inst)] != .array_to_slice) return false;
        const idx = @backingInt(cur_inst);
        if (idx >= self.use_offsets.len - 1) return false;
        const start = self.use_offsets[idx];
        const end = self.use_offsets[idx + 1];
        if (end - start != 1) return false;
        const upos = self.use_positions[start];
        if (upos <= cur_pos or upos >= self.pos_to_inst.len) return false;
        const u_inst = self.pos_to_inst[upos];
        return switch (tags[@backingInt(u_inst)]) {
            .call, .call_always_tail, .call_never_tail, .call_never_inline => true,
            else => false,
        };
    }

    fn isImmediateLoad(self: *const Checker, inst: Air.Inst.Index, cur_pos: u32) bool {
        const idx = @backingInt(inst);
        if (idx >= self.use_offsets.len - 1) return false;
        const start = self.use_offsets[idx];
        const end = self.use_offsets[idx + 1];
        if (end - start != 1) return false;
        const upos = self.use_positions[start];
        if (upos != cur_pos + 1 or upos >= self.pos_to_inst.len) return false;
        const utag = self.air.instructions.items(.tag)[@backingInt(self.pos_to_inst[upos])];
        return utag == .load or utag == .atomic_load;
    }

    fn bodyAlwaysAborts(self: *const Checker, body: []const Air.Inst.Index, depth: u8) bool {
        if (body.len == 0 or depth >= 8) return false;
        const tags = self.air.instructions.items(.tag);
        const last = body[body.len - 1];
        return switch (tags[@backingInt(last)]) {
            .unreach, .trap => true,
            .cond_br => blk: {
                const cb = self.air.unwrapCondBr(last);
                break :blk self.bodyAlwaysAborts(cb.then_body, depth + 1) and
                    self.bodyAlwaysAborts(cb.else_body, depth + 1);
            },
            else => false,
        };
    }

    fn isSafetyCheckBlock(self: *const Checker, block_inst: Air.Inst.Index) bool {
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        if (tags[@backingInt(block_inst)] != .block) return false;
        const blk = self.air.unwrapBlock(block_inst);
        if (blk.body.len != 1) return false;
        const inner = blk.body[0];
        if (tags[@backingInt(inner)] != .cond_br) return false;
        const cb = self.air.unwrapCondBr(inner);
        const then_is_br = cb.then_body.len == 1 and
            tags[@backingInt(cb.then_body[0])] == .br and
            datas[@backingInt(cb.then_body[0])].br.block_inst == block_inst;
        const else_is_br = cb.else_body.len == 1 and
            tags[@backingInt(cb.else_body[0])] == .br and
            datas[@backingInt(cb.else_body[0])].br.block_inst == block_inst;
        if (then_is_br and self.bodyAlwaysAborts(cb.else_body, 0)) return true;
        if (else_is_br and self.bodyAlwaysAborts(cb.then_body, 0)) return true;
        return false;
    }

    fn isPureImmediateLoadInterveningTag(tag: Air.Inst.Tag) bool {
        return switch (tag) {
            .dbg_stmt,
            .dbg_empty_stmt,
            .dbg_var_val,
            .dbg_var_ptr,
            .dbg_arg_inline,
            .add,
            .add_safe,
            .add_optimized,
            .add_wrap,
            .add_sat,
            .add_with_overflow,
            .sub,
            .sub_safe,
            .sub_optimized,
            .sub_wrap,
            .sub_sat,
            .sub_with_overflow,
            .mul,
            .mul_safe,
            .mul_optimized,
            .mul_wrap,
            .mul_sat,
            .mul_with_overflow,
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
            .max,
            .min,
            .mul_add,
            .bit_and,
            .bit_or,
            .shr,
            .shr_exact,
            .shl,
            .shl_exact,
            .shl_sat,
            .shl_with_overflow,
            .xor,
            .not,
            .clz,
            .ctz,
            .popcount,
            .byte_swap,
            .bit_reverse,
            .sqrt,
            .sin,
            .cos,
            .tan,
            .exp,
            .exp2,
            .log,
            .log2,
            .log10,
            .abs,
            .floor,
            .ceil,
            .round,
            .trunc_float,
            .neg,
            .neg_optimized,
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
            .cmp_vector,
            .cmp_vector_optimized,
            .cmp_lte_errors_len,
            .bit_cast,
            .bit_cast_safe,
            .ptr_cast,
            .addrspace_cast,
            .int_cast,
            .int_cast_safe,
            .trunc,
            .fptrunc,
            .fpext,
            .int_from_float,
            .int_from_float_optimized,
            .int_from_float_safe,
            .int_from_float_optimized_safe,
            .float_from_int,
            .error_cast,
            .error_from_int,
            .int_from_error,
            .union_from_enum,
            .int_from_ptr,
            .is_null,
            .is_non_null,
            .is_null_ptr,
            .is_non_null_ptr,
            .is_err,
            .is_non_err,
            .is_err_ptr,
            .is_non_err_ptr,
            .is_named_enum_value,
            .error_set_has_value,
            .optional_payload,
            .optional_payload_ptr,
            .unwrap_errunion_payload,
            .unwrap_errunion_err,
            .unwrap_errunion_payload_ptr,
            .unwrap_errunion_err_ptr,
            .wrap_optional,
            .wrap_errunion_payload,
            .wrap_errunion_err,
            .agg_field_val,
            .array_elem_val,
            .slice_len,
            .slice_ptr,
            .slice_elem_val,
            .ptr_elem_val,
            .get_union_tag,
            .select,
            .aggregate_init,
            .union_init,
            .splat,
            .reduce,
            .reduce_optimized,
            .shuffle_one,
            .shuffle_two,
            .array_to_slice,
            .array_to_vector,
            .struct_field_ptr_index_0,
            .struct_field_ptr_index_1,
            .struct_field_ptr_index_2,
            .struct_field_ptr_index_3,
            .struct_field_ptr,
            .ptr_elem_ptr,
            .slice_elem_ptr,
            .ptr_add,
            .ptr_sub,
            .load,
            .atomic_load,
            => true,
            else => false,
        };
    }

    /// Returns the instruction position of `cur`'s single runtime use if `cur` is unnamed
    /// and only pure intervening instructions or safety-check blocks appear between `pos` and that use.
    fn singleImmediateChainUsePos(self: *const Checker, cur: Air.Inst.Index, pos: u32) ?u32 {
        if (self.dbg_val_named_insts.contains(cur)) return null;
        const idx = @backingInt(cur);
        if (idx >= self.use_offsets.len - 1) return null;
        const start = self.use_offsets[idx];
        const end = self.use_offsets[idx + 1];
        if (end - start != 1) return null;
        const upos = self.use_positions[start];
        if (upos <= pos or upos >= self.pos_to_inst.len) return null;
        const tags = self.air.instructions.items(.tag);
        var p = pos + 1;
        while (p < upos) {
            const mid_inst = self.pos_to_inst[p];
            const mid_tag = tags[@backingInt(mid_inst)];
            if (mid_tag == .block and self.isSafetyCheckBlock(mid_inst)) {
                const end_p = self.inst_end[@backingInt(mid_inst)];
                if (end_p < p or end_p >= upos) return null;
                p = end_p + 1;
                continue;
            }
            if (!isPureImmediateLoadInterveningTag(mid_tag)) return null;
            switch (mid_tag) {
                .struct_field_ptr_index_0,
                .struct_field_ptr_index_1,
                .struct_field_ptr_index_2,
                .struct_field_ptr_index_3,
                .struct_field_ptr,
                .ptr_elem_ptr,
                .slice_elem_ptr,
                .ptr_add,
                .ptr_sub,
                => {
                    if (self.isLiveInFuture(mid_inst, upos)) return null;
                },
                else => {},
            }
            p += 1;
        }
        return upos;
    }

    fn isImmediateLoadChain(self: *const Checker, inst: Air.Inst.Index, cur_pos: u32) bool {
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        var cur = inst;
        var pos = cur_pos;
        var depth: usize = 0;
        while (depth < 64) : (depth += 1) {
            const upos = self.singleImmediateChainUsePos(cur, pos) orelse return false;
            const u_inst = self.pos_to_inst[upos];
            const utag = tags[@backingInt(u_inst)];
            const udata = datas[@backingInt(u_inst)];
            const cur_ref = cur.toRef();
            switch (utag) {
                .load, .atomic_load => return true,
                .struct_field_ptr_index_0,
                .struct_field_ptr_index_1,
                .struct_field_ptr_index_2,
                .struct_field_ptr_index_3,
                .struct_field_ptr,
                .bit_cast,
                .bit_cast_safe,
                .ptr_cast,
                .addrspace_cast,
                => {
                    cur = u_inst;
                    pos = upos;
                },
                .ptr_elem_ptr, .slice_elem_ptr, .ptr_add, .ptr_sub => {
                    const bin = self.air.extraData(Air.Bin, udata.ty_pl.payload).data;
                    if (bin.lhs != cur_ref) return false;
                    cur = u_inst;
                    pos = upos;
                },
                else => return false,
            }
        }
        return false;
    }

    /// Narrow immediate load chain used on `.load` so loading a `*const Struct`
    /// pointer from a spill right before `struct_field_ptr` -> `.load` does not emit
    /// an intermediate outer-struct borrow, while slice element loads keep their borrow.
    fn isImmediateStructFieldLoadChain(self: *const Checker, inst: Air.Inst.Index, cur_pos: u32) bool {
        const raw_ty = self.air.typeOfIndex(inst, &self.zcu.intern_pool);
        if (isPoisonOrNone(raw_ty)) return false;
        const u_ty = unwrapOptAndErr(raw_ty, self.zcu);
        if (isPoisonOrNone(u_ty) or u_ty.zigTypeTag(self.zcu) != .pointer or u_ty.ptrSize(self.zcu) != .one) return false;

        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        var cur = inst;
        var pos = cur_pos;
        var saw_field_ptr = false;
        var depth: usize = 0;
        while (depth < 64) : (depth += 1) {
            const upos = self.singleImmediateChainUsePos(cur, pos) orelse return false;
            const u_inst = self.pos_to_inst[upos];
            const utag = tags[@backingInt(u_inst)];
            const udata = datas[@backingInt(u_inst)];
            const cur_ref = cur.toRef();
            switch (utag) {
                .load, .atomic_load => return saw_field_ptr,
                .struct_field_ptr_index_0,
                .struct_field_ptr_index_1,
                .struct_field_ptr_index_2,
                .struct_field_ptr_index_3,
                => {
                    if (udata.ty_op.operand != cur_ref) return false;
                    saw_field_ptr = true;
                    cur = u_inst;
                    pos = upos;
                },
                .bit_cast,
                .bit_cast_safe,
                .ptr_cast,
                .addrspace_cast,
                => {
                    if (udata.ty_op.operand != cur_ref) return false;
                    cur = u_inst;
                    pos = upos;
                },
                .struct_field_ptr => {
                    if (self.air.extraData(Air.StructField, udata.ty_pl.payload).data.struct_operand != cur_ref) return false;
                    saw_field_ptr = true;
                    cur = u_inst;
                    pos = upos;
                },
                .ptr_elem_ptr, .slice_elem_ptr, .ptr_add, .ptr_sub => {
                    if (!saw_field_ptr) return false;
                    const bin = self.air.extraData(Air.Bin, udata.ty_pl.payload).data;
                    if (bin.lhs != cur_ref) return false;
                    cur = u_inst;
                    pos = upos;
                },
                else => return false,
            }
        }
        return false;
    }

    fn isUnnamedSingleAllocImmediateLoadChain(
        self: *const Checker,
        inst: Air.Inst.Index,
        ptr_places: []const Place,
        cur_pos: u32,
    ) bool {
        if (self.dbg_val_named_insts.contains(inst)) return false;
        if (ptr_places.len == 0) return false;
        for (ptr_places) |pp| {
            if (pp.root != .local_alloc or pp.projs.len != 0 or pp.root.local_alloc >= self.allocs.items.len) return false;
            if (self.allocs.items[pp.root.local_alloc].has_dbg_name) return false;
        }
        return self.isImmediateLoadChain(inst, cur_pos);
    }

    fn isStoredOnlyIntoLocalAlloc(self: *const Checker, inst: Air.Inst.Index) bool {
        const idx = @backingInt(inst);
        if (idx >= self.use_offsets.len - 1) return false;
        const start = self.use_offsets[idx];
        const end = self.use_offsets[idx + 1];
        if (end - start != 1) return false;
        const upos = self.use_positions[start];
        if (upos == 0 or upos >= self.pos_to_inst.len) return false;
        const u_inst = self.pos_to_inst[upos];
        const utag = self.air.instructions.items(.tag)[@backingInt(u_inst)];
        if (utag != .store and utag != .store_safe) return false;
        const bin = self.air.instructions.items(.data)[@backingInt(u_inst)].bin_op;
        if (bin.rhs != inst.toRef()) return false;
        const lhs_inst = bin.lhs.toIndex() orelse return false;
        const aidx = self.alloc_indices.get(lhs_inst) orelse return false;
        if (aidx >= self.allocs.items.len) return false;
        const info = self.allocs.items[aidx];
        return !info.is_ret_ptr and info.has_dbg_name;
    }

    /// Returns true when a mutable intermediate pointer/slice flows along a pure single-use
    /// derivation chain directly into a non-many immutable pointer/slice (`*const`/`[]const`)
    /// whose pointee cannot contain mutable pointers or slices.
    fn isImmediateReadOnlyCoercionChain(self: *const Checker, inst: Air.Inst.Index, cur_pos: u32) bool {
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        var cur = inst;
        var pos = cur_pos;
        var depth: usize = 0;
        while (depth < 64) : (depth += 1) {
            const upos = self.singleImmediateChainUsePos(cur, pos) orelse return false;
            const u_inst = self.pos_to_inst[upos];
            const utag = tags[@backingInt(u_inst)];
            const udata = datas[@backingInt(u_inst)];
            const cur_ref = cur.toRef();
            const is_chain_op = switch (utag) {
                .struct_field_ptr_index_0,
                .struct_field_ptr_index_1,
                .struct_field_ptr_index_2,
                .struct_field_ptr_index_3,
                => udata.ty_op.operand == cur_ref,
                .struct_field_ptr => self.air.extraData(Air.StructField, udata.ty_pl.payload).data.struct_operand == cur_ref,
                .ptr_elem_ptr, .slice_elem_ptr, .ptr_add, .ptr_sub, .slice => blk: {
                    const bin = self.air.extraData(Air.Bin, udata.ty_pl.payload).data;
                    break :blk bin.lhs == cur_ref;
                },
                .slice_ptr, .bit_cast, .ptr_cast, .addrspace_cast, .array_to_slice => udata.ty_op.operand == cur_ref,
                else => false,
            };
            if (!is_chain_op) return false;

            const ures_ty = self.air.typeOfIndex(u_inst, &self.zcu.intern_pool);
            if (!isTypedPtrOrSlice(ures_ty, self.zcu)) return false;
            const unwrapped_ures = unwrapOptAndErr(ures_ty, self.zcu);
            if (!isMutablePtrOrSlice(ures_ty, self.zcu)) {
                if (!self.ptrTypeForcesReadonly(ures_ty)) return false;
                if (unwrapped_ures.ptrSize(self.zcu) != .many and
                    utag != .ptr_add and utag != .ptr_sub and utag != .slice_ptr)
                {
                    return true;
                }
            }
            cur = u_inst;
            pos = upos;
        }
        return false;
    }

    fn isReadOnlySliceVal(self: *const Checker, inst: Air.Inst.Index, depth: u8) bool {
        if (depth >= 4) return false;
        const idx = @backingInt(inst);
        if (idx >= self.use_offsets.len - 1) return false;
        const start = self.use_offsets[idx];
        const end = self.use_offsets[idx + 1];
        if (start == end) return false;
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        for (self.use_positions[start..end]) |upos| {
            if (upos == 0 or upos >= self.pos_to_inst.len) return false;
            const u_inst = self.pos_to_inst[upos];
            const utag = tags[@backingInt(u_inst)];
            switch (utag) {
                .slice_len, .slice_elem_val, .ptr_elem_val => {},
                .cmp_lt, .cmp_lte, .cmp_gt, .cmp_gte, .cmp_eq, .cmp_neq => {},
                .slice_elem_ptr, .ptr_elem_ptr => {
                    if (!self.isImmediateLoadChain(u_inst, upos)) return false;
                },
                .slice_ptr, .ptr_add, .ptr_sub, .ptr_cast, .bit_cast => {
                    if (utag == .ptr_cast and datas[@backingInt(u_inst)].ty_op.ty.zigTypeTag(self.zcu) != .pointer) return false;
                    if (!self.isReadOnlySliceVal(u_inst, depth + 1)) return false;
                },
                else => return false,
            }
        }
        return true;
    }

    fn isReadOnlyBorrowSpill(self: *const Checker, spill_inst: Air.Inst.Index, origin_inst: Air.Inst.Index) bool {
        const tags = self.air.instructions.items(.tag);
        const otag = tags[@backingInt(origin_inst)];
        switch (otag) {
            .call, .call_always_tail, .call_never_tail, .call_never_inline, .load, .atomic_load => {},
            else => return false,
        }
        const idx = @backingInt(spill_inst);
        if (idx >= self.use_offsets.len - 1) return false;
        const start = self.use_offsets[idx];
        const end = self.use_offsets[idx + 1];
        if (start == end) return false;
        for (self.use_positions[start..end]) |upos| {
            if (upos == 0 or upos >= self.pos_to_inst.len) return false;
            const u_inst = self.pos_to_inst[upos];
            const utag = tags[@backingInt(u_inst)];
            if (utag != .load and utag != .atomic_load) return false;
            if (!self.isReadOnlySliceVal(u_inst, 0)) return false;
        }
        return true;
    }

    const UseWalkState = struct {
        map: std.AutoHashMapUnmanaged(Air.Inst.Index, bool) = .empty,

        const max_visits: usize = 512;

        const EnterResult = union(enum) {
            enter,
            already_done,
            reject,
        };

        fn deinit(self: *UseWalkState, allocator: Allocator) void {
            self.map.deinit(allocator);
        }

        fn begin(self: *UseWalkState, allocator: Allocator, inst: Air.Inst.Index) EnterResult {
            if (self.map.get(inst)) |done| {
                return if (done) .already_done else .reject;
            }
            if (self.map.count() >= max_visits) return .reject;
            self.map.put(allocator, inst, false) catch return .reject;
            return .enter;
        }

        fn finish(self: *UseWalkState, inst: Air.Inst.Index) void {
            self.map.putAssumeCapacity(inst, true);
        }
    };

    const SpillWalkKind = enum { slice_val, mal_slice_val };

    fn instUsesAfterDef(self: *const Checker, inst: Air.Inst.Index) ?[]const u32 {
        const idx = @backingInt(inst);
        if (idx >= self.use_offsets.len - 1) return null;
        const start = self.use_offsets[idx];
        const end = self.use_offsets[idx + 1];
        const def_pos = self.inst_pos[idx];
        const positions = self.use_positions[start..end];
        for (positions) |upos| {
            if (upos == 0 or upos >= self.pos_to_inst.len or upos <= def_pos) return null;
        }
        return positions;
    }

    fn isMalSliceHeaderField(self: *const Checker, ty: Type, field_idx: u32) bool {
        const u = unwrapOptAndErr(ty, self.zcu);
        if (!isMultiArrayListSliceStruct(u, self.zcu)) return false;
        if (field_idx >= u.structFieldCount(self.zcu)) return false;
        const fname = (u.structFieldName(field_idx, self.zcu).unwrap() orelse return false).toSlice(&self.zcu.intern_pool);
        return std.mem.eql(u8, fname, "len") or std.mem.eql(u8, fname, "capacity");
    }

    fn isPtrScalarLoadOnly(
        self: *const Checker,
        ptr_inst: Air.Inst.Index,
        visited: *UseWalkState,
        depth: u8,
    ) bool {
        if (depth >= 16) return false;
        switch (visited.begin(self.arena, ptr_inst)) {
            .already_done => return true,
            .reject => return false,
            .enter => {},
        }
        const use_positions = self.instUsesAfterDef(ptr_inst) orelse return false;
        const cur_ref = ptr_inst.toRef();
        const ip = &self.zcu.intern_pool;
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        for (use_positions) |upos| {
            const u_inst = self.pos_to_inst[upos];
            const utag = tags[@backingInt(u_inst)];
            const udata = datas[@backingInt(u_inst)];
            switch (utag) {
                .load, .atomic_load => {
                    if (typeCanContainPtrOrSlice(self.air.typeOfIndex(u_inst, ip), self.zcu)) return false;
                },
                .is_null_ptr, .is_non_null_ptr, .is_err_ptr, .is_non_err_ptr => {},
                .ptr_cast, .bit_cast, .bit_cast_safe, .addrspace_cast => {
                    if (udata.ty_op.operand != cur_ref) return false;
                    const ures_ty = self.air.typeOfIndex(u_inst, ip);
                    if (!isTypedPtrOrSlice(ures_ty, self.zcu) or isMutablePtrOrSlice(ures_ty, self.zcu)) return false;
                    if (!self.isPtrScalarLoadOnly(u_inst, visited, depth + 1)) return false;
                },
                else => return false,
            }
        }
        visited.finish(ptr_inst);
        return true;
    }

    fn isConstSpillPtrReadOnly(
        self: *const Checker,
        ptr_inst: Air.Inst.Index,
        spill_ty: Type,
        kind: SpillWalkKind,
        visited: *UseWalkState,
        depth: u8,
    ) bool {
        if (depth >= 16) return false;
        switch (visited.begin(self.arena, ptr_inst)) {
            .already_done => return true,
            .reject => return false,
            .enter => {},
        }
        const use_positions = self.instUsesAfterDef(ptr_inst) orelse return false;
        const ptr_ty = unwrapOptAndErr(self.air.typeOfIndex(ptr_inst, &self.zcu.intern_pool), self.zcu);
        const ptr_matches_spill = !isPoisonOrNone(ptr_ty) and
            ptr_ty.zigTypeTag(self.zcu) == .pointer and
            ptr_ty.childType(self.zcu).toIntern() == spill_ty.toIntern();
        const cur_ref = ptr_inst.toRef();
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        for (use_positions) |upos| {
            const u_inst = self.pos_to_inst[upos];
            const utag = tags[@backingInt(u_inst)];
            const udata = datas[@backingInt(u_inst)];
            switch (utag) {
                .load, .atomic_load => {
                    const ok = switch (kind) {
                        .slice_val => self.isSliceResultReadOnlyWalk(u_inst, visited, depth + 1),
                        .mal_slice_val => self.isMultiArrayListSliceResultReadOnlyWalk(u_inst, visited, depth + 1),
                    };
                    if (!ok) return false;
                },
                .is_null_ptr, .is_non_null_ptr, .is_err_ptr, .is_non_err_ptr => {},
                .ptr_slice_len_ptr => {
                    if (kind != .slice_val or udata.ty_op.operand != cur_ref) return false;
                    if (!self.isPtrScalarLoadOnly(u_inst, visited, depth + 1)) return false;
                },
                .struct_field_ptr_index_1, .struct_field_ptr_index_2 => {
                    if (kind != .mal_slice_val or udata.ty_op.operand != cur_ref) return false;
                    if (!ptr_matches_spill) return false;
                    const fidx: u32 = if (utag == .struct_field_ptr_index_1) 1 else 2;
                    if (!self.isMalSliceHeaderField(spill_ty, fidx)) return false;
                    if (!self.isPtrScalarLoadOnly(u_inst, visited, depth + 1)) return false;
                },
                .struct_field_ptr => {
                    if (kind != .mal_slice_val) return false;
                    const sf = self.air.extraData(Air.StructField, udata.ty_pl.payload).data;
                    if (sf.struct_operand != cur_ref) return false;
                    if (!ptr_matches_spill) return false;
                    if (!self.isMalSliceHeaderField(spill_ty, sf.field_index)) return false;
                    if (!self.isPtrScalarLoadOnly(u_inst, visited, depth + 1)) return false;
                },
                else => return false,
            }
        }
        visited.finish(ptr_inst);
        return true;
    }

    fn isUnnamedSpillAllocReadOnly(
        self: *const Checker,
        alloc_inst: Air.Inst.Index,
        store_inst: Air.Inst.Index,
        kind: SpillWalkKind,
        visited: *UseWalkState,
        depth: u8,
    ) bool {
        if (depth >= 16) return false;
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        if (tags[@backingInt(alloc_inst)] != .alloc) return false;
        const aidx = self.alloc_indices.get(alloc_inst) orelse return false;
        if (aidx >= self.allocs.items.len or self.allocs.items[aidx].has_dbg_name) return false;
        switch (visited.begin(self.arena, alloc_inst)) {
            .already_done => return true,
            .reject => return false,
            .enter => {},
        }
        const use_positions = self.instUsesAfterDef(alloc_inst) orelse return false;
        const alloc_ref = alloc_inst.toRef();
        const alloc_ptr_ty = unwrapOptAndErr(self.air.typeOfIndex(alloc_inst, &self.zcu.intern_pool), self.zcu);
        if (isPoisonOrNone(alloc_ptr_ty) or alloc_ptr_ty.zigTypeTag(self.zcu) != .pointer) return false;
        const spill_ty = alloc_ptr_ty.childType(self.zcu);

        for (use_positions) |upos| {
            const u_inst = self.pos_to_inst[upos];
            if (u_inst == store_inst) continue;
            const utag = tags[@backingInt(u_inst)];
            const udata = datas[@backingInt(u_inst)];
            switch (utag) {
                .load, .atomic_load => {
                    const ok = switch (kind) {
                        .slice_val => self.isSliceResultReadOnlyWalk(u_inst, visited, depth + 1),
                        .mal_slice_val => self.isMultiArrayListSliceResultReadOnlyWalk(u_inst, visited, depth + 1),
                    };
                    if (!ok) return false;
                },
                .ptr_cast, .bit_cast, .bit_cast_safe, .addrspace_cast => {
                    if (udata.ty_op.operand != alloc_ref) return false;
                    const ures_ty = self.air.typeOfIndex(u_inst, &self.zcu.intern_pool);
                    const u_unwrapped = unwrapOptAndErr(ures_ty, self.zcu);
                    if (!isTypedPtrOrSlice(ures_ty, self.zcu) or
                        isMutablePtrOrSlice(ures_ty, self.zcu) or
                        u_unwrapped.ptrSize(self.zcu) != .one or
                        u_unwrapped.childType(self.zcu).toIntern() != spill_ty.toIntern())
                    {
                        return false;
                    }
                    if (!self.isConstSpillPtrReadOnly(u_inst, spill_ty, kind, visited, depth + 1)) return false;
                },
                else => return false,
            }
        }
        visited.finish(alloc_inst);
        return true;
    }

    fn isSliceResultReadOnly(self: *const Checker, slice_inst: Air.Inst.Index) bool {
        var visited: UseWalkState = .{};
        defer visited.deinit(self.arena);
        return self.isSliceResultReadOnlyWalk(slice_inst, &visited, 0);
    }

    fn isUnnamedSliceFieldPtrReadOnly(self: *const Checker, ptr_inst: Air.Inst.Index) bool {
        if (self.dbg_val_named_insts.contains(ptr_inst)) return false;
        const ip = &self.zcu.intern_pool;
        const raw_ptr_ty = self.air.typeOfIndex(ptr_inst, ip);
        if (isPoisonOrNone(raw_ptr_ty)) return false;
        const ptr_ty = unwrapOptAndErr(raw_ptr_ty, self.zcu);
        if (isPoisonOrNone(ptr_ty) or ptr_ty.zigTypeTag(self.zcu) != .pointer or ptr_ty.ptrSize(self.zcu) != .one) return false;
        if (!ptr_ty.childType(self.zcu).isSlice(self.zcu)) return false;

        const use_positions = self.instUsesAfterDef(ptr_inst) orelse return false;
        if (use_positions.len == 0) return false;
        const cur_ref = ptr_inst.toRef();
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        var visited: UseWalkState = .{};
        defer visited.deinit(self.arena);

        for (use_positions) |upos| {
            const u_inst = self.pos_to_inst[upos];
            const utag = tags[@backingInt(u_inst)];
            const udata = datas[@backingInt(u_inst)];
            switch (utag) {
                .ptr_slice_len_ptr => {
                    if (udata.ty_op.operand != cur_ref) return false;
                    if (!self.isPtrScalarLoadOnly(u_inst, &visited, 0)) return false;
                },
                .load, .atomic_load => {
                    const u_ptr = if (utag == .load) udata.ty_op.operand else udata.atomic_load.ptr;
                    if (u_ptr != cur_ref) return false;
                    if (!self.isSliceResultReadOnlyWalk(u_inst, &visited, 0)) return false;
                },
                else => return false,
            }
        }
        return true;
    }

    fn isSliceResultReadOnlyWalk(
        self: *const Checker,
        cur: Air.Inst.Index,
        visited: *UseWalkState,
        depth: u8,
    ) bool {
        if (depth >= 16) return false;
        switch (visited.begin(self.arena, cur)) {
            .already_done => return true,
            .reject => return false,
            .enter => {},
        }
        const use_positions = self.instUsesAfterDef(cur) orelse return false;
        const cur_ref = cur.toRef();
        const ip = &self.zcu.intern_pool;
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);

        for (use_positions) |upos| {
            const u_inst = self.pos_to_inst[upos];
            const utag = tags[@backingInt(u_inst)];
            const udata = datas[@backingInt(u_inst)];
            switch (utag) {
                .slice_len,
                .is_null,
                .is_non_null,
                .is_err,
                .is_non_err,
                .is_null_ptr,
                .is_non_null_ptr,
                .is_err_ptr,
                .is_non_err_ptr,
                => {},
                .load, .atomic_load => {
                    if (typeCanContainMutablePtrOrSlice(self.air.typeOfIndex(u_inst, ip), self.zcu)) return false;
                },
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
                => {},
                .slice_elem_val, .ptr_elem_val => {
                    if (udata.bin_op.lhs != cur_ref or udata.bin_op.rhs == cur_ref) return false;
                    if (typeCanContainMutablePtrOrSlice(self.air.typeOfIndex(u_inst, ip), self.zcu)) return false;
                },
                .memcpy, .memmove => {
                    if (udata.bin_op.rhs != cur_ref or udata.bin_op.lhs == cur_ref) return false;
                    const raw_cur_ty = self.air.typeOf(cur_ref, ip);
                    if (isPoisonOrNone(raw_cur_ty)) return false;
                    const cur_ty = unwrapOptAndErr(raw_cur_ty, self.zcu);
                    if (isPoisonOrNone(cur_ty) or cur_ty.zigTypeTag(self.zcu) != .pointer) return false;
                    if (typeCanContainMutablePtrOrSlice(cur_ty.childType(self.zcu), self.zcu)) return false;
                },
                .store, .store_safe => {
                    if (udata.bin_op.rhs != cur_ref or udata.bin_op.lhs == cur_ref) return false;
                    const alloc_inst = udata.bin_op.lhs.toIndex() orelse return false;
                    if (!self.isUnnamedSpillAllocReadOnly(alloc_inst, u_inst, .slice_val, visited, depth + 1)) return false;
                },
                .slice_ptr, .addrspace_cast, .array_to_slice => {
                    if (udata.ty_op.operand != cur_ref) return false;
                    if (!self.isSliceResultReadOnlyWalk(u_inst, visited, depth + 1)) return false;
                },
                .ptr_cast, .bit_cast, .bit_cast_safe => {
                    if (udata.ty_op.operand != cur_ref) return false;
                    const ures_ty = unwrapOptAndErr(self.air.typeOfIndex(u_inst, ip), self.zcu);
                    if (isPoisonOrNone(ures_ty) or ures_ty.zigTypeTag(self.zcu) != .pointer) return false;
                    if (!self.isSliceResultReadOnlyWalk(u_inst, visited, depth + 1)) return false;
                },
                .struct_field_ptr_index_0,
                .struct_field_ptr_index_1,
                .struct_field_ptr_index_2,
                .struct_field_ptr_index_3,
                .optional_payload_ptr,
                .unwrap_errunion_payload_ptr,
                .unwrap_errunion_err_ptr,
                .ptr_slice_len_ptr,
                .ptr_slice_ptr_ptr,
                => {
                    if (udata.ty_op.operand != cur_ref) return false;
                    if (!self.isSliceResultReadOnlyWalk(u_inst, visited, depth + 1)) return false;
                },
                .struct_field_ptr => {
                    const sf = self.air.extraData(Air.StructField, udata.ty_pl.payload).data;
                    if (sf.struct_operand != cur_ref) return false;
                    if (!self.isSliceResultReadOnlyWalk(u_inst, visited, depth + 1)) return false;
                },
                .slice_elem_ptr, .ptr_elem_ptr, .ptr_add, .ptr_sub, .slice => {
                    const bin = self.air.extraData(Air.Bin, udata.ty_pl.payload).data;
                    if (bin.lhs != cur_ref or bin.rhs == cur_ref) return false;
                    if (!self.isSliceResultReadOnlyWalk(u_inst, visited, depth + 1)) return false;
                },
                .call, .call_always_tail, .call_never_tail, .call_never_inline => {
                    const ucall = self.air.unwrapCall(u_inst);
                    if (ucall.callee == cur_ref) return false;
                    for (ucall.args) |arg| {
                        if (arg != cur_ref) continue;
                        const arg_ty = self.air.typeOf(arg, ip);
                        const u_arg_ty = unwrapOptAndErr(arg_ty, self.zcu);
                        if (!isTypedPtrOrSlice(arg_ty, self.zcu)) return false;
                        if (isMutablePtrOrSlice(arg_ty, self.zcu)) return false;
                        if (u_arg_ty.ptrSize(self.zcu) == .c) return false;
                        if (typeCanContainMutablePtrOrSlice(u_arg_ty.childType(self.zcu), self.zcu)) return false;
                    }
                },
                else => return false,
            }
        }
        visited.finish(cur);
        return true;
    }

    fn isMultiArrayListSliceResultReadOnly(
        self: *const Checker,
        mal_slice_inst: Air.Inst.Index,
    ) bool {
        var visited: UseWalkState = .{};
        defer visited.deinit(self.arena);
        return self.isMultiArrayListSliceResultReadOnlyWalk(mal_slice_inst, &visited, 0);
    }

    fn isMultiArrayListSliceResultReadOnlyWalk(
        self: *const Checker,
        cur: Air.Inst.Index,
        visited: *UseWalkState,
        depth: u8,
    ) bool {
        if (depth >= 16) return false;
        switch (visited.begin(self.arena, cur)) {
            .already_done => return true,
            .reject => return false,
            .enter => {},
        }
        const use_positions = self.instUsesAfterDef(cur) orelse return false;
        const cur_ref = cur.toRef();
        const ip = &self.zcu.intern_pool;
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);

        for (use_positions) |upos| {
            const u_inst = self.pos_to_inst[upos];
            const utag = tags[@backingInt(u_inst)];
            const udata = datas[@backingInt(u_inst)];
            switch (utag) {
                .store, .store_safe => {
                    if (udata.bin_op.rhs != cur_ref or udata.bin_op.lhs == cur_ref) return false;
                    const alloc_inst = udata.bin_op.lhs.toIndex() orelse return false;
                    if (!self.isUnnamedSpillAllocReadOnly(alloc_inst, u_inst, .mal_slice_val, visited, depth + 1)) return false;
                },
                .agg_field_val => {
                    const sf = self.air.extraData(Air.StructField, udata.ty_pl.payload).data;
                    if (sf.struct_operand != cur_ref) return false;
                    if (!self.isMalSliceHeaderField(self.air.typeOf(cur_ref, ip), sf.field_index)) return false;
                },
                .call, .call_always_tail, .call_never_tail, .call_never_inline => {
                    const ucall = self.air.unwrapCall(u_inst);
                    if (ucall.callee == cur_ref) return false;
                    if (ucall.args.len < 1 or ucall.args[0] != cur_ref) return false;
                    for (ucall.args[1..]) |arg| {
                        if (arg == cur_ref) return false;
                    }
                    if (self.getMultiArrayListItemsFieldIndex(ucall.callee, ucall.args) != null) {
                        if (!self.isSliceResultReadOnlyWalk(u_inst, visited, depth + 1)) return false;
                    } else if (self.classifyMultiArrayListValCall(ucall.callee, ucall.args) == .read) {
                        // `MultiArrayList.Slice.get(...)` only reads by value.
                        if (typeCanContainMutablePtrOrSlice(self.air.typeOfIndex(u_inst, ip), self.zcu)) return false;
                    } else if (self.isMultiArrayListSliceCall(ucall.callee, ucall.args, self.air.typeOfIndex(u_inst, ip))) {
                        if (!self.isMultiArrayListSliceResultReadOnlyWalk(u_inst, visited, depth + 1)) return false;
                    } else {
                        return false;
                    }
                },
                else => return false,
            }
        }
        visited.finish(cur);
        return true;
    }

    fn isTwoPhaseCandidate(self: *const Checker, inst: Air.Inst.Index, cur_pos: u32) bool {
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        var cur = inst;
        var pos = cur_pos;
        var depth: usize = 0;
        while (depth < 64) : (depth += 1) {
            if (self.dbg_val_named_insts.contains(cur)) return false;
            const idx = @backingInt(cur);
            if (idx >= self.use_offsets.len - 1) return false;
            const start = self.use_offsets[idx];
            const end = self.use_offsets[idx + 1];
            if (start == end) return false;
            const cur_ref = cur.toRef();

            if (end - start > 1) {
                const last_upos = self.use_positions[end - 1];
                if (last_upos <= pos or last_upos >= self.pos_to_inst.len) return false;
                const raw_cur_ty = self.air.typeOfIndex(cur, &self.zcu.intern_pool);
                const cur_ty = if (isPoisonOrNone(raw_cur_ty)) raw_cur_ty else unwrapOptAndErr(raw_cur_ty, self.zcu);
                if (!isPoisonOrNone(cur_ty) and cur_ty.isSlice(self.zcu)) {
                    var all_alias_checks = true;
                    for (self.use_positions[start .. end - 1]) |upos| {
                        if (upos <= pos or upos >= last_upos or upos >= self.pos_to_inst.len) {
                            all_alias_checks = false;
                            break;
                        }
                        if (!self.isAliasCheckOnly(self.pos_to_inst[upos], 0)) {
                            all_alias_checks = false;
                            break;
                        }
                    }
                    const last_inst = self.pos_to_inst[last_upos];
                    const last_tag = tags[@backingInt(last_inst)];
                    if (all_alias_checks and (last_tag == .slice_elem_ptr or last_tag == .ptr_elem_ptr)) {
                        const last_bin = self.air.extraData(Air.Bin, datas[@backingInt(last_inst)].ty_pl.payload).data;
                        if (last_bin.lhs == cur_ref and last_bin.rhs != cur_ref) {
                            cur = last_inst;
                            pos = last_upos;
                            continue;
                        }
                    }
                }
                for (self.use_positions[start .. end - 1]) |upos| {
                    if (upos <= pos or upos >= last_upos or upos >= self.pos_to_inst.len) return false;
                    const u_inst = self.pos_to_inst[upos];
                    const utag = tags[@backingInt(u_inst)];
                    if (utag != .load and utag != .atomic_load) return false;
                }
                const last_inst = self.pos_to_inst[last_upos];
                const last_tag = tags[@backingInt(last_inst)];
                const last_data = datas[@backingInt(last_inst)];
                return switch (last_tag) {
                    .store,
                    .store_safe,
                    .atomic_store_unordered,
                    .atomic_store_monotonic,
                    .atomic_store_release,
                    .atomic_store_seq_cst,
                    => last_data.bin_op.lhs == cur_ref and last_data.bin_op.rhs != cur_ref,
                    else => false,
                };
            }

            const upos = self.use_positions[start];
            if (upos <= pos or upos >= self.pos_to_inst.len) return false;
            const u_inst = self.pos_to_inst[upos];
            const utag = tags[@backingInt(u_inst)];
            const udata = datas[@backingInt(u_inst)];
            switch (utag) {
                .store,
                .store_safe,
                .atomic_store_unordered,
                .atomic_store_monotonic,
                .atomic_store_release,
                .atomic_store_seq_cst,
                => {
                    return udata.bin_op.lhs == cur_ref and udata.bin_op.rhs != cur_ref;
                },
                .call, .call_always_tail, .call_never_tail, .call_never_inline => {
                    const call = self.air.unwrapCall(u_inst);
                    if (call.args.len == 0 or call.args[0] != cur_ref) return false;
                    for (call.args[1..]) |arg| {
                        if (arg == cur_ref) return false;
                    }
                    return call.callee != cur_ref;
                },
                .load, .atomic_load => {
                    const u_ptr = if (utag == .load) udata.ty_op.operand else udata.atomic_load.ptr;
                    if (u_ptr != cur_ref) return false;
                    const raw_u_ty = self.air.typeOfIndex(u_inst, &self.zcu.intern_pool);
                    if (isPoisonOrNone(raw_u_ty)) return false;
                    const u_ty = unwrapOptAndErr(raw_u_ty, self.zcu);
                    if (isPoisonOrNone(u_ty) or !u_ty.isSlice(self.zcu)) return false;
                    cur = u_inst;
                    pos = upos;
                },
                .struct_field_ptr_index_0,
                .struct_field_ptr_index_1,
                .struct_field_ptr_index_2,
                .struct_field_ptr_index_3,
                .struct_field_ptr,
                .bit_cast,
                .bit_cast_safe,
                .ptr_cast,
                .addrspace_cast,
                => {
                    cur = u_inst;
                    pos = upos;
                },
                .ptr_elem_ptr, .slice_elem_ptr, .ptr_add, .ptr_sub => {
                    const bin = self.air.extraData(Air.Bin, udata.ty_pl.payload).data;
                    if (bin.lhs != cur_ref) return false;
                    cur = u_inst;
                    pos = upos;
                },
                else => return false,
            }
        }
        return false;
    }

    fn isImmediateProjectionChain(self: *const Checker, inst: Air.Inst.Index, cur_pos: u32) bool {
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        const ip = &self.zcu.intern_pool;
        const orig_is_mut = isMutablePtrOrSlice(self.air.typeOfIndex(inst, ip), self.zcu);
        var cur = inst;
        var pos = cur_pos;
        var depth: usize = 0;
        while (depth < 64) : (depth += 1) {
            const upos = self.singleImmediateChainUsePos(cur, pos) orelse return false;
            const u_inst = self.pos_to_inst[upos];
            const utag = tags[@backingInt(u_inst)];
            const udata = datas[@backingInt(u_inst)];
            const cur_ref = cur.toRef();
            const matches_op = switch (utag) {
                .struct_field_ptr_index_0,
                .struct_field_ptr_index_1,
                .struct_field_ptr_index_2,
                .struct_field_ptr_index_3,
                .bit_cast,
                .ptr_cast,
                .addrspace_cast,
                .array_to_slice,
                .slice_ptr,
                .optional_payload_ptr,
                .unwrap_errunion_payload_ptr,
                => udata.ty_op.operand == cur_ref,
                .struct_field_ptr => self.air.extraData(Air.StructField, udata.ty_pl.payload).data.struct_operand == cur_ref,
                .ptr_elem_ptr, .slice_elem_ptr, .ptr_add, .ptr_sub, .slice => blk: {
                    const bin = self.air.extraData(Air.Bin, udata.ty_pl.payload).data;
                    break :blk bin.lhs == cur_ref and bin.rhs != cur_ref;
                },
                else => false,
            };
            if (!matches_op) return false;
            if (utag != .slice_ptr and utag != .ptr_add and utag != .ptr_sub) {
                const ures_ty = self.air.typeOfIndex(u_inst, ip);
                const unwrapped = unwrapOptAndErr(ures_ty, self.zcu);
                if (isTypedPtrOrSlice(ures_ty, self.zcu) and unwrapped.ptrSize(self.zcu) != .many) {
                    if (orig_is_mut and !isMutablePtrOrSlice(ures_ty, self.zcu)) return false;
                    return true;
                }
            }
            cur = u_inst;
            pos = upos;
        }
        return false;
    }

    fn activateTwoPhaseChain(self: *const Checker, state: *AnalysisState, ref: Air.Inst.Ref) void {
        var cur_inst = ref.toIndex();
        var depth: u8 = 0;
        while (cur_inst) |ci| : (depth += 1) {
            if (depth >= 64) break;
            for (state.borrows.items) |*b| {
                if (b.is_two_phase and b.def_inst == ci) {
                    b.is_two_phase = false;
                }
            }
            cur_inst = self.getInstVal(ci).borrow_parent;
        }
    }

    fn bodyAlwaysReturns(self: *const Checker, body: []const Air.Inst.Index, depth: u8) bool {
        if (body.len == 0 or depth >= 8) return false;
        const tags = self.air.instructions.items(.tag);
        const last = body[body.len - 1];
        return switch (tags[@backingInt(last)]) {
            .ret, .ret_safe, .ret_load, .unreach, .trap => true,
            .cond_br => blk: {
                const cb = self.air.unwrapCondBr(last);
                break :blk self.bodyAlwaysReturns(cb.then_body, depth + 1) and
                    self.bodyAlwaysReturns(cb.else_body, depth + 1);
            },
            else => false,
        };
    }

    // -----------------------------------------------------------------------
    // Type & InternPool helpers
    // -----------------------------------------------------------------------

    const isPoisonOrNone = ZestCommon.isPoisonOrNone;
    const isStructNamed = ZestCommon.isStructNamed;
    const isStdModNav = ZestCommon.isStdModNav;

    fn isStdZestStructType(ty: Type, zcu: *Zcu, prefix: []const u8) bool {
        return ZestCommon.isStdZestStructType(ty, zcu, prefix, .{ .unwrap_opt_err = true, .require_layout = false });
    }

    const isArenaAllocatorType = ZestCommon.isArenaAllocatorType;

    fn typeContainsArenaAllocator(ty: Type, zcu: *const Zcu) bool {
        return typeContainsArenaAllocatorDepth(ty, zcu, 0);
    }

    fn typeContainsArenaAllocatorDepth(ty: Type, zcu: *const Zcu, depth: u8) bool {
        if (depth >= 32 or isPoisonOrNone(ty)) return false;
        if (isArenaAllocatorType(ty, zcu)) return true;
        return switch (ty.zigTypeTag(zcu)) {
            .optional => typeContainsArenaAllocatorDepth(ty.optionalChild(zcu), zcu, depth + 1),
            .error_union => typeContainsArenaAllocatorDepth(ty.errorUnionPayload(zcu), zcu, depth + 1),
            .array => typeContainsArenaAllocatorDepth(ty.childType(zcu), zcu, depth + 1),
            .@"struct" => {
                const ip = &zcu.intern_pool;
                if (ty.isTuple(zcu)) {
                    const tuple = ip.indexToKey(ty.toIntern()).tuple_type;
                    for (tuple.types.get(ip)) |fty_ip| {
                        if (typeContainsArenaAllocatorDepth(.fromInterned(fty_ip), zcu, depth + 1)) return true;
                    }
                    return false;
                }
                const st = ip.loadStructType(ty.toIntern());
                if (!ZestCommon.structFieldsAreResolved(st, ip)) return false;
                for (st.field_types.get(ip)) |fty_ip| {
                    if (typeContainsArenaAllocatorDepth(.fromInterned(fty_ip), zcu, depth + 1)) return true;
                }
                return false;
            },
            .@"union" => {
                const ip = &zcu.intern_pool;
                const un = ip.loadUnionType(ty.toIntern());
                if (!ZestCommon.unionFieldsAreResolved(un, ip)) return false;
                for (un.field_types.get(ip)) |fty_ip| {
                    if (typeContainsArenaAllocatorDepth(.fromInterned(fty_ip), zcu, depth + 1)) return true;
                }
                return false;
            },
            else => false,
        };
    }

    fn typeContainsMemAllocator(ty: Type, zcu: *const Zcu) bool {
        return typeContainsMemAllocatorDepth(ty, zcu, 0);
    }

    fn typeContainsMemAllocatorDepth(ty: Type, zcu: *const Zcu, depth: u8) bool {
        if (depth >= 32 or isPoisonOrNone(ty)) return false;
        const u = unwrapOptAndErr(ty, zcu);
        if (isPoisonOrNone(u)) return false;
        if (isMemAllocatorType(u, zcu)) return true;
        return switch (u.zigTypeTag(zcu)) {
            .array, .vector => typeContainsMemAllocatorDepth(u.childType(zcu), zcu, depth + 1),
            .@"struct" => {
                const ip = &zcu.intern_pool;
                if (u.isTuple(zcu)) {
                    const tuple = ip.indexToKey(u.toIntern()).tuple_type;
                    for (tuple.types.get(ip)) |fty_ip| {
                        if (typeContainsMemAllocatorDepth(.fromInterned(fty_ip), zcu, depth + 1)) return true;
                    }
                    return false;
                }
                const st = ip.loadStructType(u.toIntern());
                if (!ZestCommon.structFieldsAreResolved(st, ip)) return false;
                for (st.field_types.get(ip)) |fty_ip| {
                    if (typeContainsMemAllocatorDepth(.fromInterned(fty_ip), zcu, depth + 1)) return true;
                }
                return false;
            },
            .@"union" => {
                const ip = &zcu.intern_pool;
                const un = ip.loadUnionType(u.toIntern());
                if (!ZestCommon.unionFieldsAreResolved(un, ip)) return false;
                for (un.field_types.get(ip)) |fty_ip| {
                    if (typeContainsMemAllocatorDepth(.fromInterned(fty_ip), zcu, depth + 1)) return true;
                }
                return false;
            },
            else => false,
        };
    }

    const isMemAllocatorType = ZestCommon.isMemAllocatorType;

    fn isStdThreadType(ty: Type, zcu: *Zcu) bool {
        if (!isStructNamed(ty, zcu, "Thread")) return false;
        const ns = ty.getNamespace(zcu).unwrap() orelse return false;
        return zcu.namespacePtr(ns).fileScope(zcu).mod == zcu.std_mod;
    }

    const unwrapOptAndErr = ZestCommon.unwrapOptAndErr;

    fn isFnPtrType(ty: Type, zcu: *const Zcu) bool {
        const u = unwrapOptAndErr(ty, zcu);
        if (isPoisonOrNone(u)) return false;
        if (u.zigTypeTag(zcu) != .pointer) return false;
        const child = u.childType(zcu);
        return !isPoisonOrNone(child) and child.zigTypeTag(zcu) == .@"fn";
    }

    fn typeHasFnPtr(ty: Type, zcu: *const Zcu) bool {
        const u = unwrapOptAndErr(ty, zcu);
        if (isPoisonOrNone(u)) return false;
        switch (u.zigTypeTag(zcu)) {
            .@"struct" => {
                const ip = &zcu.intern_pool;
                if (u.isTuple(zcu)) {
                    const tuple = ip.indexToKey(u.toIntern()).tuple_type;
                    for (tuple.types.get(ip)) |fty_ip| {
                        if (isFnPtrType(.fromInterned(fty_ip), zcu)) return true;
                    }
                    return false;
                }
                const st = ip.loadStructType(u.toIntern());
                if (!ZestCommon.structFieldsAreResolved(st, ip)) return false;
                for (st.field_types.get(ip)) |fty_ip| {
                    if (isFnPtrType(.fromInterned(fty_ip), zcu)) return true;
                }
                return false;
            },
            else => return false,
        }
    }

    fn typeCanContainPtrOrSlice(ty: Type, zcu: *const Zcu) bool {
        return ZestCommon.typeCanContainPtrOrSlice(ty, zcu, 0, .{ .allow_opaque = true, .max_depth = 32 });
    }

    const typeCanContainMutablePtrOrSlice = ZestCommon.typeCanContainMutablePtrOrSlice;
    const isTypedPtrOrSlice = ZestCommon.isTypedPtrOrSlice;
    const isMutablePtrOrSlice = ZestCommon.isMutablePtrOrSlice;
    const getConstU64 = ZestCommon.getConstU64;

    fn appendProj(self: *const Checker, projs: []const Projection, p: Projection) Allocator.Error![]const Projection {
        return ZestPlace.appendProj(self.arena, projs, p);
    }

    fn concatProjs(self: *const Checker, a: []const Projection, b: []const Projection) Allocator.Error![]const Projection {
        return ZestPlace.concatProjs(self.arena, a, b);
    }

    fn setTrailingSubslice(self: *const Checker, projs: []const Projection, p: Projection) Allocator.Error![]const Projection {
        return ZestPlace.setTrailingSubslice(self.arena, projs, p);
    }

    fn cloneState(self: *const Checker, src: *const AnalysisState) Allocator.Error!AnalysisState {
        return ZestPlace.cloneState(self.arena, src);
    }

    fn mergeEscapeLists(self: *const Checker, a: []const EscapeSource, b: []const EscapeSource) Allocator.Error![]const EscapeSource {
        return ZestPlace.mergeEscapeLists(self.arena, a, b);
    }

    fn mergePlaceLists(self: *const Checker, a: []const Place, b: []const Place) Allocator.Error![]const Place {
        return ZestPlace.mergePlaceLists(self.arena, a, b);
    }

    fn mergeOpaquePlaceLists(self: *const Checker, a: []const OpaquePlace, b: []const OpaquePlace) Allocator.Error![]const OpaquePlace {
        return ZestPlace.mergeOpaquePlaceLists(self.arena, a, b);
    }

    fn mergeSplitPairs(self: *const Checker, a: ?SplitPair, b: ?SplitPair) Allocator.Error!?SplitPair {
        return ZestPlace.mergeSplitPairs(self.arena, a, b);
    }

    fn mergeStoredSplitPairs(
        self: *const Checker,
        a: []const StoredSplitPair,
        b: []const StoredSplitPair,
    ) Allocator.Error!ZestPlace.MergedStoredSplitPairs {
        return ZestPlace.mergeStoredSplitPairs(self.arena, a, b);
    }

    fn aggTypeArity(self: *const Checker, ty: Type, fallback: usize) usize {
        return ZestCommon.aggTypeArity(self.zcu, ty, fallback);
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

        try out.appendSlice(self.arena, b_chunks);
        return out.items;
    }

    fn mergeOutSlicePaths(self: *const Checker, a: []const ProjPath, b: []const ProjPath) Allocator.Error![]const ProjPath {
        return ZestPlace.mergeOutSlicePaths(self.arena, a, b);
    }

    fn mergeBorrowLists(self: *const Checker, a: []const Borrow, b: []const Borrow) Allocator.Error![]const Borrow {
        return ZestPlace.mergeBorrowLists(self.arena, a, b);
    }

    fn ptrTypeForcesReadonly(self: *const Checker, ty: Type) bool {
        return ZestPlace.ptrTypeForcesReadonly(self.zcu, ty);
    }

    fn getInstVal(self: *const Checker, inst: Air.Inst.Index) InstVal {
        return self.inst_vals.get(inst) orelse .{};
    }

    fn getOrCreateInstVal(self: *Checker, inst: Air.Inst.Index) Allocator.Error!*InstVal {
        const gop = try self.inst_vals.getOrPut(self.arena, inst);
        if (!gop.found_existing) gop.value_ptr.* = .{};
        return gop.value_ptr;
    }

    fn setInstVal(self: *Checker, inst: Air.Inst.Index, val: InstVal) Allocator.Error!void {
        if (val.isEmpty()) {
            _ = self.inst_vals.remove(inst);
            return;
        }
        try self.inst_vals.put(self.arena, inst, val);
    }

    fn singlePlaceSlice(self: *const Checker, p: Place) Allocator.Error![]const Place {
        return ZestPlace.singlePlaceSlice(self.arena, p);
    }

    fn mergeOpaqueAsPlaces(self: *const Checker, dst: []const Place, ops: []const OpaquePlace) Allocator.Error![]const Place {
        return ZestPlace.mergeOpaqueAsPlaces(self.arena, dst, ops);
    }

    fn getEscape(self: *const Checker, ref: Air.Inst.Ref) []const EscapeSource {
        const inst = ref.toIndex() orelse return &.{};
        return self.getInstVal(inst).escape;
    }

    fn setEscape(self: *Checker, inst: Air.Inst.Index, provs: []const EscapeSource) Allocator.Error!void {
        if (provs.len == 0) return;
        (try self.getOrCreateInstVal(inst)).escape = provs;
    }

    fn getOpaqueFieldPlaces(self: *const Checker, ref: Air.Inst.Ref) []const OpaquePlace {
        const inst = ref.toIndex() orelse return &.{};
        return self.getInstVal(inst).opaque_field_places;
    }

    fn appendMalAliasBorrows(
        self: *Checker,
        state: *AnalysisState,
        aidx: u32,
        parent_inst: ?Air.Inst.Index,
        projs: []const Projection,
        places: []const Place,
    ) Allocator.Error!void {
        if (places.len == 0) return;
        var new_sb: std.ArrayList(Borrow) = .empty;
        for (places) |p| {
            try new_sb.append(self.arena, .{
                .def_inst = null,
                .parent_inst = parent_inst,
                .place = p,
                .is_mut = true,
                .is_slice = false,
                .scope_inst = null,
                .has_been_used = true,
                .loc = self.currentLoc(),
                .stored_projs = projs,
                .is_opaque_composite = true,
                .is_mal_alias = true,
            });
        }
        state.allocs[aidx].stored_borrows = try self.mergeBorrowLists(
            state.allocs[aidx].stored_borrows,
            new_sb.items,
        );
    }

    fn typeContainsMultiArrayList(ty: Type, zcu: *Zcu) bool {
        return typeContainsMultiArrayListDepth(ty, zcu, 0);
    }

    fn typeContainsMultiArrayListDepth(ty: Type, zcu: *Zcu, depth: u8) bool {
        if (depth >= 32 or isPoisonOrNone(ty)) return false;
        const u = unwrapOptAndErr(ty, zcu);
        if (isPoisonOrNone(u)) return false;
        if (isMultiArrayListStruct(u, zcu) or isArrayListStruct(u, zcu)) return true;
        return switch (u.zigTypeTag(zcu)) {
            .array => typeContainsMultiArrayListDepth(u.childType(zcu), zcu, depth + 1),
            .@"struct" => {
                const ip = &zcu.intern_pool;
                if (u.isTuple(zcu)) {
                    const tuple = ip.indexToKey(u.toIntern()).tuple_type;
                    for (tuple.types.get(ip)) |fty_ip| {
                        if (typeContainsMultiArrayListDepth(.fromInterned(fty_ip), zcu, depth + 1)) return true;
                    }
                    return false;
                }
                const st = ip.loadStructType(u.toIntern());
                if (!ZestCommon.structFieldsAreResolved(st, ip)) return false;
                for (st.field_types.get(ip)) |fty_ip| {
                    if (typeContainsMultiArrayListDepth(.fromInterned(fty_ip), zcu, depth + 1)) return true;
                }
                return false;
            },
            .@"union" => {
                const ip = &zcu.intern_pool;
                const un = ip.loadUnionType(u.toIntern());
                if (!ZestCommon.unionFieldsAreResolved(un, ip)) return false;
                for (un.field_types.get(ip)) |fty_ip| {
                    if (typeContainsMultiArrayListDepth(.fromInterned(fty_ip), zcu, depth + 1)) return true;
                }
                return false;
            },
            else => false,
        };
    }

    fn collectMultiArrayListAliasBorrows(
        self: *const Checker,
        ty: Type,
        cur_place: Place,
        sb_projs: []const Projection,
        parent_inst: ?Air.Inst.Index,
        out: *std.ArrayList(Borrow),
        depth: u8,
    ) Allocator.Error!void {
        if (depth >= 32 or isPoisonOrNone(ty)) return;
        const u = unwrapOptAndErr(ty, self.zcu);
        if (isPoisonOrNone(u)) return;
        if (isMultiArrayListStruct(u, self.zcu) or isArrayListStruct(u, self.zcu)) {
            try out.append(self.arena, .{
                .def_inst = null,
                .parent_inst = parent_inst,
                .place = cur_place,
                .is_mut = true,
                .is_slice = false,
                .scope_inst = null,
                .has_been_used = true,
                .loc = self.currentLoc(),
                .stored_projs = sb_projs,
                .is_opaque_composite = true,
                .is_mal_alias = true,
            });
            return;
        }
        switch (u.zigTypeTag(self.zcu)) {
            .array => {
                const len = u.arrayLen(self.zcu);
                const child = u.childType(self.zcu);
                if (!typeContainsMultiArrayListDepth(child, self.zcu, depth + 1)) return;
                if (len <= 8) {
                    for (0..@intCast(len)) |idx| {
                        const sr: SliceRange = .{ .start = @intCast(idx), .end = @intCast(idx + 1) };
                        const proj: Projection = .{ .elem_subarray = sr };
                        const next_projs = try self.appendProj(sb_projs, proj);
                        const next_place = try ZestPlace.appendProjToPlace(self.arena, cur_place, proj);
                        try self.collectMultiArrayListAliasBorrows(child, next_place, next_projs, parent_inst, out, depth + 1);
                    }
                } else {
                    const next_place = try ZestPlace.appendProjToPlace(self.arena, cur_place, .{ .elem_subarray = .{ .start = null, .end = null } });
                    try out.append(self.arena, .{
                        .def_inst = null,
                        .parent_inst = parent_inst,
                        .place = next_place,
                        .is_mut = true,
                        .is_slice = false,
                        .scope_inst = null,
                        .has_been_used = true,
                        .loc = self.currentLoc(),
                        .stored_projs = sb_projs,
                        .is_opaque_composite = true,
                        .is_mal_alias = true,
                    });
                }
            },
            .@"struct" => {
                const ip = &self.zcu.intern_pool;
                if (u.isTuple(self.zcu)) {
                    const tuple = ip.indexToKey(u.toIntern()).tuple_type;
                    for (tuple.types.get(ip), 0..) |fty_ip, fi| {
                        const fty: Type = .fromInterned(fty_ip);
                        if (!typeContainsMultiArrayListDepth(fty, self.zcu, depth + 1)) continue;
                        const proj: Projection = .{ .field = @intCast(fi) };
                        const next_projs = try self.appendProj(sb_projs, proj);
                        const next_place = try ZestPlace.appendProjToPlace(self.arena, cur_place, proj);
                        try self.collectMultiArrayListAliasBorrows(fty, next_place, next_projs, parent_inst, out, depth + 1);
                    }
                    return;
                }
                const st = ip.loadStructType(u.toIntern());
                if (!ZestCommon.structFieldsAreResolved(st, ip)) return;
                for (st.field_types.get(ip), 0..) |fty_ip, fi| {
                    const fty: Type = .fromInterned(fty_ip);
                    if (!typeContainsMultiArrayListDepth(fty, self.zcu, depth + 1)) continue;
                    const proj: Projection = .{ .field = @intCast(fi) };
                    const next_projs = try self.appendProj(sb_projs, proj);
                    const next_place = try ZestPlace.appendProjToPlace(self.arena, cur_place, proj);
                    try self.collectMultiArrayListAliasBorrows(fty, next_place, next_projs, parent_inst, out, depth + 1);
                }
            },
            .@"union" => {
                const ip = &self.zcu.intern_pool;
                const un = ip.loadUnionType(u.toIntern());
                if (!ZestCommon.unionFieldsAreResolved(un, ip)) return;
                for (un.field_types.get(ip), 0..) |fty_ip, fi| {
                    const fty: Type = .fromInterned(fty_ip);
                    if (!typeContainsMultiArrayListDepth(fty, self.zcu, depth + 1)) continue;
                    const proj: Projection = .{ .field = @intCast(fi) };
                    const next_projs = try self.appendProj(sb_projs, proj);
                    const next_place = try ZestPlace.appendProjToPlace(self.arena, cur_place, proj);
                    try self.collectMultiArrayListAliasBorrows(fty, next_place, next_projs, parent_inst, out, depth + 1);
                }
            },
            else => {},
        }
    }

    fn collectArenaAllocatorEscapes(
        self: *const Checker,
        state: *const AnalysisState,
        ref: Air.Inst.Ref,
        ty: Type,
        out: *std.ArrayList(EscapeSource),
        depth: u8,
    ) Allocator.Error!void {
        if (depth >= 32 or isPoisonOrNone(ty)) return;
        const u_ty = unwrapOptAndErr(ty, self.zcu);
        if (isPoisonOrNone(u_ty)) return;
        if (typeContainsMemAllocator(u_ty, self.zcu)) {
            for (self.getEscape(ref)) |es| {
                if (es.kind == .arena_allocator) {
                    const converted: EscapeSource = .{ .alloc_idx = es.alloc_idx, .kind = .arena_alloc };
                    var found = false;
                    for (out.items) |ex| {
                        if (ex.alloc_idx == converted.alloc_idx and ex.kind == converted.kind) {
                            found = true;
                            break;
                        }
                    }
                    if (!found) try out.append(self.arena, converted);
                }
            }
            if (ref.toIndex()) |ri| {
                const iv = self.getInstVal(ri);
                if (iv.agg_elems.len > 0) {
                    const ip = &self.zcu.intern_pool;
                    for (iv.agg_elems) |el| {
                        try self.collectArenaAllocatorEscapes(state, el, self.air.typeOf(el, ip), out, depth + 1);
                    }
                }
            }
        } else if (isTypedPtrOrSlice(u_ty, self.zcu) and
            typeContainsMemAllocator(u_ty.childType(self.zcu), self.zcu))
        {
            for (self.getPlaces(ref)) |p| {
                if (p.root == .local_alloc and p.root.local_alloc < state.allocs.len) {
                    for (state.allocs[p.root.local_alloc].escape_provs) |es| {
                        if (es.kind == .arena_allocator) {
                            const converted: EscapeSource = .{ .alloc_idx = es.alloc_idx, .kind = .arena_alloc };
                            var found = false;
                            for (out.items) |ex| {
                                if (ex.alloc_idx == converted.alloc_idx and ex.kind == converted.kind) {
                                    found = true;
                                    break;
                                }
                            }
                            if (!found) try out.append(self.arena, converted);
                        }
                    }
                }
            }
        }
    }

    fn collectNonAllocArgEscapes(
        self: *const Checker,
        state: *const AnalysisState,
        ref: Air.Inst.Ref,
        ty: Type,
        out: *std.ArrayList(EscapeSource),
        depth: u8,
    ) Allocator.Error!void {
        if (depth >= 32 or isPoisonOrNone(ty)) return;
        for (self.getEscape(ref)) |es| {
            switch (es.kind) {
                .local_ref, .local_slice, .temporary, .arena_alloc => {
                    var found = false;
                    for (out.items) |ex| {
                        if (ex.alloc_idx == es.alloc_idx and ex.kind == es.kind) {
                            found = true;
                            break;
                        }
                    }
                    if (!found) try out.append(self.arena, es);
                },
                .arena_allocator => {},
            }
        }
        const u_ty = unwrapOptAndErr(ty, self.zcu);
        if (!isPoisonOrNone(u_ty) and isTypedPtrOrSlice(u_ty, self.zcu)) {
            for (self.getPlaces(ref)) |p| {
                if (p.root == .local_alloc and p.root.local_alloc < state.allocs.len) {
                    for (state.allocs[p.root.local_alloc].escape_provs) |es| {
                        switch (es.kind) {
                            .local_ref, .local_slice, .temporary, .arena_alloc => {
                                var found = false;
                                for (out.items) |ex| {
                                    if (ex.alloc_idx == es.alloc_idx and ex.kind == es.kind) {
                                        found = true;
                                        break;
                                    }
                                }
                                if (!found) try out.append(self.arena, es);
                            },
                            .arena_allocator => {},
                        }
                    }
                }
            }
        }
        if (ref.toIndex()) |ri| {
            const iv = self.getInstVal(ri);
            if (iv.agg_elems.len > 0) {
                const ip = &self.zcu.intern_pool;
                for (iv.agg_elems) |el| {
                    try self.collectNonAllocArgEscapes(state, el, self.air.typeOf(el, ip), out, depth + 1);
                }
            }
        }
    }

    fn propagateAllocatorArgEscape(self: *Checker, state: *const AnalysisState, inst: Air.Inst.Index, args: []const Air.Inst.Ref) Allocator.Error!void {
        const ip = &self.zcu.intern_pool;
        var out: std.ArrayList(EscapeSource) = .empty;
        for (args) |arg| {
            try self.collectArenaAllocatorEscapes(state, arg, self.air.typeOf(arg, ip), &out, 0);
        }
        if (out.items.len > 0) {
            const merged = try self.mergeEscapeLists(self.getEscape(inst.toRef()), out.items);
            try self.setEscape(inst, merged);
        }
    }

    fn getSplitPair(self: *const Checker, ref: Air.Inst.Ref) ?SplitPair {
        const inst = ref.toIndex() orelse return null;
        return self.getInstVal(inst).split_pair;
    }

    fn getNestedSplitPairs(self: *const Checker, ref: Air.Inst.Ref) []const StoredSplitPair {
        const inst = ref.toIndex() orelse return &.{};
        return self.getInstVal(inst).nested_split_pairs;
    }

    fn getFieldBorrows(self: *const Checker, ref: Air.Inst.Ref) []const Borrow {
        const inst = ref.toIndex() orelse return &.{};
        return self.getInstVal(inst).field_borrows;
    }

    fn getOutSlicePaths(self: *const Checker, ref: Air.Inst.Ref) []const ProjPath {
        const inst = ref.toIndex() orelse return &.{};
        return self.getInstVal(inst).out_slice_paths;
    }

    const ForwardOpts = struct {
        places: bool = false,
        global_ptr: bool = true,
        composite: bool = false,
        res_ty: ?Type = null,
    };

    fn propagateForwardVal(
        self: *Checker,
        inst: Air.Inst.Index,
        src: Air.Inst.Ref,
        opts: ForwardOpts,
    ) Allocator.Error!void {
        const src_val = if (src.toIndex()) |si| self.getInstVal(si) else InstVal{};
        var next: InstVal = .{
            .escape = src_val.escape,
            .arg_ptr = src_val.arg_ptr,
            .global_ptr = if (opts.global_ptr) self.getGlobalNav(src) else null,
            .borrow_parent = src.toIndex(),
            .places = if (opts.places) self.getPlaces(src) else &.{},
        };
        if (opts.composite) {
            next.opaque_field_places = src_val.opaque_field_places;
            next.split_pair = src_val.split_pair;
            next.nested_split_pairs = src_val.nested_split_pairs;
            next.field_borrows = src_val.field_borrows;
            next.out_slice_paths = src_val.out_slice_paths;
            next.agg_elems = src_val.agg_elems;
            if (opts.res_ty) |rt| {
                if (typeCanContainPtrOrSlice(rt, self.zcu)) {
                    next.alloc_borrow_src = src_val.alloc_borrow_src;
                    next.alloc_borrow_srcs = src_val.alloc_borrow_srcs;
                }
            }
        }
        try self.setInstVal(inst, next);
    }

    fn readRefValForJoin(
        self: *const Checker,
        ref: Air.Inst.Ref,
        borrow_parent_override: ?Air.Inst.Index,
    ) InstVal {
        var val = if (ref.toIndex()) |ri| self.getInstVal(ri) else InstVal{};
        val.places = self.getPlaces(ref);
        val.global_ptr = self.getGlobalNav(ref);
        val.borrow_parent = borrow_parent_override;
        val.spill_parents = &.{};
        return val;
    }

    fn mergeAllocBorrowSrcs(
        self: *const Checker,
        dst: *InstVal,
        src_one: ?u32,
        src_many: []const u32,
    ) Allocator.Error!void {
        var list: std.ArrayList(u32) = .empty;
        for (dst.alloc_borrow_srcs) |id| {
            try list.append(self.arena, id);
        }
        const addId = struct {
            fn f(arena: Allocator, d: *InstVal, l: *std.ArrayList(u32), id: u32) Allocator.Error!void {
                if (d.alloc_borrow_src == null) {
                    d.alloc_borrow_src = id;
                    return;
                }
                if (d.alloc_borrow_src.? == id) return;
                for (l.items) |ex| {
                    if (ex == id) return;
                }
                try l.append(arena, id);
            }
        }.f;
        if (src_one) |id| try addId(self.arena, dst, &list, id);
        for (src_many) |id| try addId(self.arena, dst, &list, id);
        dst.alloc_borrow_srcs = list.items;
    }

    fn joinInstVal(
        self: *Checker,
        dst: *InstVal,
        src: InstVal,
        agg_ty: Type,
    ) Allocator.Error!void {
        dst.escape = try self.mergeEscapeLists(dst.escape, src.escape);
        dst.places = try self.mergePlaceLists(dst.places, src.places);
        dst.opaque_field_places = try self.mergeOpaquePlaceLists(dst.opaque_field_places, src.opaque_field_places);
        dst.split_pair = try self.mergeSplitPairs(dst.split_pair, src.split_pair);
        const m_nsp = try self.mergeStoredSplitPairs(dst.nested_split_pairs, src.nested_split_pairs);
        dst.nested_split_pairs = m_nsp.items;
        dst.field_borrows = try self.mergeBorrowLists(dst.field_borrows, src.field_borrows);
        dst.out_slice_paths = try self.mergeOutSlicePaths(dst.out_slice_paths, src.out_slice_paths);
        if (dst.borrow_parent == null) dst.borrow_parent = src.borrow_parent;
        try self.mergeAllocBorrowSrcs(dst, src.alloc_borrow_src, src.alloc_borrow_srcs);
        dst.arg_ptr = dst.arg_ptr or src.arg_ptr;
        if (dst.global_ptr == null) dst.global_ptr = src.global_ptr;
        if (dst.agg_elems.len > 0 or src.agg_elems.len > 0) {
            const arity = self.aggTypeArity(agg_ty, @max(dst.agg_elems.len, src.agg_elems.len));
            dst.agg_elems = try self.mergeRefChunks(dst.agg_elems, src.agg_elems, arity);
        }
    }

    fn initBlockJoin(self: *Checker, inst: Air.Inst.Index, cur_pos: u32, end_pos: u32) Allocator.Error!void {
        try self.block_joins.put(self.arena, inst, .{});
        try self.scope_stack.append(self.arena, .{
            .kind = .block,
            .inst = inst,
            .start_pos = cur_pos,
            .end_pos = end_pos,
            .container_end_pos = end_pos,
            .never_resumes_parent = false,
        });
    }

    fn appendSpillParent(self: *const Checker, list: []const Air.Inst.Index, p_opt: ?Air.Inst.Index) Allocator.Error![]const Air.Inst.Index {
        const p = p_opt orelse return list;
        for (list) |ex| {
            if (ex == p) return list;
        }
        if (list.len >= 8) return list;
        const out = try self.arena.alloc(Air.Inst.Index, list.len + 1);
        @memcpy(out[0..list.len], list);
        out[list.len] = p;
        return out;
    }

    fn finishBlockJoin(
        self: *Checker,
        state: *AnalysisState,
        inst: Air.Inst.Index,
        cur_pos: u32,
        report_errors: bool,
    ) Zcu.SemaError!bool {
        const join = self.block_joins.fetchRemove(inst).?.value;
        const join_state = join.state orelse return false;
        state.* = join_state;
        ZestPlace.popScopeBorrows(state, inst);
        try self.setInstVal(inst, join.res);

        const end_pos = self.inst_end[@backingInt(inst)];
        if (self.isAliasCheckActive() and self.isLiveInFuture(inst, cur_pos) and
            !self.isUsedOnlyForMemcpyOrMemmove(inst, 0))
        {
            const blk_ty = self.air.typeOfIndex(inst, &self.zcu.intern_pool);
            if (join.res.places.len > 0 and isTypedPtrOrSlice(blk_ty, self.zcu)) {
                const copy_src_call = self.usedOnlyAsCopyOverlapSource(inst, 0);
                const skip_copy_dest_ref: ?Air.Inst.Ref = if (copy_src_call) |cc| self.air.unwrapCall(cc).args[0] else null;
                const is_mut = copy_src_call == null and isMutablePtrOrSlice(blk_ty, self.zcu);
                const skip_for_imm = self.isImmediateLoadChain(inst, end_pos) or
                    (is_mut and self.isImmediateReadOnlyCoercionChain(inst, end_pos));
                if (!skip_for_imm) {
                    const check_pos = if (end_pos > cur_pos) end_pos else cur_pos;
                    self.pruneDeadBorrows(state, check_pos);
                    for (join.res.places) |rp| {
                        if (ZestPlace.isUnadornedOwnedCallBuf(rp)) continue;
                        const is_slice = unwrapOptAndErr(blk_ty, self.zcu).isSlice(self.zcu) or ZestPlace.hasTrailingRange(rp);
                        try self.checkBorrowConflictEx(
                            state,
                            rp,
                            is_mut,
                            is_slice,
                            inst.toRef(),
                            false,
                            false,
                            false,
                            null,
                            skip_copy_dest_ref,
                            check_pos,
                            report_errors,
                        );
                    }
                    for (join.res.places) |rp| {
                        if (ZestPlace.isUnadornedOwnedCallBuf(rp)) continue;
                        const is_slice = unwrapOptAndErr(blk_ty, self.zcu).isSlice(self.zcu) or ZestPlace.hasTrailingRange(rp);
                        try state.borrows.append(self.arena, .{
                            .def_inst = inst,
                            .parent_inst = join.res.borrow_parent,
                            .place = rp,
                            .is_mut = is_mut,
                            .is_slice = is_slice,
                            .scope_inst = self.currentScopeInst(),
                            .has_been_used = true,
                            .loc = self.currentLoc(),
                        });
                    }
                }
            } else if (join.res.split_pair) |rsp| {
                for ([_][]const Place{ rsp.left, rsp.right }) |side_places| {
                    for (side_places) |sp_place| {
                        try state.borrows.append(self.arena, .{
                            .def_inst = inst,
                            .parent_inst = join.res.borrow_parent,
                            .place = sp_place,
                            .is_mut = rsp.is_mut,
                            .is_slice = true,
                            .scope_inst = self.currentScopeInst(),
                            .has_been_used = true,
                            .loc = self.currentLoc(),
                        });
                    }
                }
            } else if (join.res.opaque_field_places.len > 0 and
                isMultiArrayListSliceStruct(unwrapOptAndErr(blk_ty, self.zcu), self.zcu))
            {
                for (join.res.opaque_field_places) |op| {
                    if (ZestPlace.isUnadornedOwnedCallBuf(op.place)) continue;
                    try state.borrows.append(self.arena, .{
                        .def_inst = inst,
                        .parent_inst = join.res.borrow_parent,
                        .place = op.place,
                        .is_mut = op.is_mut,
                        .is_slice = true,
                        .scope_inst = self.currentScopeInst(),
                        .has_been_used = true,
                        .loc = self.currentLoc(),
                    });
                }
            }
        }
        return true;
    }

    fn mergeBlockJoin(
        self: *Checker,
        block_inst: Air.Inst.Index,
        state: *const AnalysisState,
        result_ref: Air.Inst.Ref,
    ) Allocator.Error!void {
        const slot = self.block_joins.getPtr(block_inst) orelse return;
        const res_ty = self.air.typeOf(result_ref, &self.zcu.intern_pool);
        const incoming = self.readRefValForJoin(result_ref, result_ref.toIndex());

        var cloned = try self.cloneState(state);
        var res_has_borrow = false;
        if (result_ref.toIndex() != null) {
            var target_idx: ?usize = null;
            for (self.scope_stack.items, 0..) |f, i| {
                if (f.inst == block_inst) {
                    target_idx = i;
                    break;
                }
            }
            for (cloned.borrows.items) |b| {
                if (ZestPlace.isUnadornedOwnedCallBuf(b.place)) continue;
                const di = b.def_inst orelse continue;
                if (!self.isAncestorBorrow(di, result_ref)) continue;
                if (target_idx) |ti| {
                    if (b.scope_inst) |si| {
                        for (self.scope_stack.items[ti..]) |f| {
                            if (f.inst == si) {
                                res_has_borrow = true;
                                break;
                            }
                        }
                    }
                } else if (b.scope_inst == block_inst) {
                    res_has_borrow = true;
                }
                if (res_has_borrow) break;
            }
        }
        self.popNestedScopeBorrows(&cloned, block_inst);

        if (slot.state) |*existing| {
            _ = try ZestPlace.joinStateInto(self.arena, existing, &cloned);
        } else {
            slot.state = cloned;
        }
        try self.joinInstVal(&slot.res, incoming, res_ty);
        slot.res.spill_parents = try self.appendSpillParent(slot.res.spill_parents, result_ref.toIndex());
        slot.has_borrow = slot.has_borrow or res_has_borrow;
    }

    fn mergeLoopRepeat(self: *Checker, loop_inst: Air.Inst.Index, state: *const AnalysisState) Allocator.Error!void {
        const slot = self.loop_repeats.getPtr(loop_inst) orelse return;
        if (slot.*) |*existing| {
            _ = try ZestPlace.joinStateInto(self.arena, existing, state);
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
            var cloned_join = entry.value_ptr.*;
            if (entry.value_ptr.state) |*sv| {
                cloned_join.state = try self.cloneState(sv);
            }
            try list.append(self.arena, .{
                .inst = entry.key_ptr.*,
                .join = cloned_join,
            });
        }
        return list.items;
    }

    fn restoreBlockJoins(self: *Checker, saved: []const SavedBlockJoin, clone_values: bool) Allocator.Error!void {
        for (saved) |sj| {
            var restored_join = sj.join;
            if (sj.join.state) |*sv| {
                restored_join.state = if (clone_values) try self.cloneState(sv) else sv.*;
            }
            self.block_joins.putAssumeCapacity(sj.inst, restored_join);
        }
    }

    // -----------------------------------------------------------------------
    // Place & Borrow Helpers
    // -----------------------------------------------------------------------

    fn getPlaces(self: *const Checker, ref: Air.Inst.Ref) []const Place {
        if (ref.toIndex()) |inst| {
            return self.getInstVal(inst).places;
        }
        if (ref.toInterned()) |ip_idx| {
            if (ZestPlace.ipPtrToPlace(self.arena, self.zcu, ip_idx, 0)) |p| {
                return self.singlePlaceSlice(p) catch return &.{};
            }
        }
        return &.{};
    }

    fn setInstPlace(self: *Checker, inst: Air.Inst.Index, p: Place) Allocator.Error!void {
        (try self.getOrCreateInstVal(inst)).places = try self.singlePlaceSlice(p);
    }

    fn setInstPlaces(self: *Checker, inst: Air.Inst.Index, ps: []const Place) Allocator.Error!void {
        if (ps.len == 0) return;
        (try self.getOrCreateInstVal(inst)).places = ps;
    }

    fn isArgPtr(self: *const Checker, ref: Air.Inst.Ref) bool {
        const inst = ref.toIndex() orelse return false;
        return self.getInstVal(inst).arg_ptr;
    }

    fn getGlobalNav(self: *const Checker, ref: Air.Inst.Ref) ?InternPool.Nav.Index {
        if (ref.toIndex()) |inst| {
            return self.getInstVal(inst).global_ptr;
        }
        if (ref.toInterned()) |ip_idx| {
            return ZestPlace.ipPtrRootNav(self.zcu, ip_idx);
        }
        return null;
    }

    fn isAncestorBorrow(self: *const Checker, ancestor_inst: Air.Inst.Index, child_ref: Air.Inst.Ref) bool {
        const start = child_ref.toIndex() orelse return false;
        var stack: [64]Air.Inst.Index = undefined;
        var visited: [64]Air.Inst.Index = undefined;
        var sp: usize = 1;
        var vis_len: usize = 0;
        stack[0] = start;

        while (sp > 0 and vis_len < visited.len) {
            sp -= 1;
            const cur = stack[sp];
            if (cur == ancestor_inst) return true;
            var seen = false;
            for (visited[0..vis_len]) |v| {
                if (v == cur) {
                    seen = true;
                    break;
                }
            }
            if (seen) continue;
            visited[vis_len] = cur;
            vis_len += 1;

            const iv = self.getInstVal(cur);
            if (iv.borrow_parent) |bp| {
                if (sp < stack.len) {
                    stack[sp] = bp;
                    sp += 1;
                }
            }
            for (iv.spill_parents) |sp_inst| {
                if (sp >= stack.len) break;
                stack[sp] = sp_inst;
                sp += 1;
            }
        }
        return false;
    }

    fn isIdentChar(c: u8) bool {
        return std.ascii.isAlphanumeric(c) or c == '_';
    }

    fn locSourceSlice(self: *const Checker, loc: DbgLoc) ?[]const u8 {
        if (!loc.has_dbg) return null;
        const ip = &self.zcu.intern_pool;
        const tracked = ip.getNav(loc.nav).srcInst(ip);
        const resolved = tracked.resolveFull(ip) orelse return null;
        const file = self.zcu.fileByIndex(resolved.file);
        const source = file.getSource(self.zcu) catch return null;
        const target_line = self.zcu.navSrcLine(loc.nav) + loc.line;
        var byte_off: usize = 0;
        var line_num: u32 = 0;
        while (line_num < target_line and byte_off < source.len) : (byte_off += 1) {
            if (source[byte_off] == '\n') line_num += 1;
        }
        byte_off += loc.column;
        if (byte_off >= source.len) return null;
        return source[byte_off..];
    }

    fn locStartsWithIdent(self: *const Checker, loc: DbgLoc, ident: []const u8) bool {
        const rest = self.locSourceSlice(loc) orelse return false;
        if (!std.mem.startsWith(u8, rest, ident)) return false;
        return rest.len == ident.len or !isIdentChar(rest[ident.len]);
    }

    fn locExprMentionsIdent(self: *const Checker, loc: DbgLoc, ident: []const u8) bool {
        const rest = self.locSourceSlice(loc) orelse return false;
        const limit = @min(rest.len, 256);
        const end = std.mem.indexOfScalar(u8, rest[0..limit], ';') orelse limit;
        const stmt = rest[0..end];
        var pos: usize = 0;
        while (std.mem.indexOfPos(u8, stmt, pos, ident)) |idx| {
            const left_ok = idx == 0 or !isIdentChar(stmt[idx - 1]);
            const right_idx = idx + ident.len;
            const right_ok = right_idx >= stmt.len or !isIdentChar(stmt[right_idx]);
            if (left_ok and right_ok) return true;
            pos = idx + 1;
        }
        return false;
    }

    fn isNamedDirectBorrowLive(self: *const Checker, b: Borrow, cur_pos: u32) bool {
        const alloc_inst = b.named_alloc_inst orelse return true;
        const name = b.named_borrow_name orelse return true;
        const idx = @backingInt(alloc_inst);
        const uses: []const u32 = if (idx < self.use_offsets.len - 1) blk: {
            const start = self.use_offsets[idx];
            const end = self.use_offsets[idx + 1];
            break :blk self.use_positions[start..end];
        } else &.{};
        const inline_uses: []const InlineArgUse = if (self.inline_arg_uses.getPtr(alloc_inst)) |l| l.items else &.{};
        if (uses.len == 0 and inline_uses.len == 0) return false;
        const def_pos = self.inst_pos[idx];

        var lo: u32 = cur_pos + 1;
        var i: usize = self.scope_stack.items.len;
        while (i > 0) {
            i -= 1;
            const frame = self.scope_stack.items[i];
            if (frame.kind == .loop and def_pos < frame.start_pos) {
                for (uses) |upos| {
                    if (upos >= frame.start_pos and upos <= frame.end_pos and upos < self.pos_to_inst.len) {
                        const u_inst = self.pos_to_inst[upos];
                        if (self.locExprMentionsIdent(self.inst_dbg[@backingInt(u_inst)], name)) return true;
                    }
                }
                for (inline_uses) |iau| {
                    if (iau.use_pos >= frame.start_pos and iau.use_pos <= frame.end_pos) {
                        if (self.locExprMentionsIdent(iau.callsite_loc, name)) return true;
                    }
                }
            } else {
                for (uses) |upos| {
                    if (upos >= lo and upos <= frame.end_pos and upos < self.pos_to_inst.len) {
                        const u_inst = self.pos_to_inst[upos];
                        if (self.locExprMentionsIdent(self.inst_dbg[@backingInt(u_inst)], name)) return true;
                    }
                }
                for (inline_uses) |iau| {
                    if (!self.locExprMentionsIdent(iau.callsite_loc, name)) continue;
                    if (iau.use_pos >= lo and iau.use_pos <= frame.end_pos) return true;
                    if (cur_pos >= iau.use_pos and cur_pos <= iau.blk_end) {
                        for (uses) |upos| {
                            if (upos >= lo and upos <= iau.blk_end and upos < self.pos_to_inst.len) {
                                const u_inst = self.pos_to_inst[upos];
                                if (self.locExprMentionsIdent(self.inst_dbg[@backingInt(u_inst)], iau.param_name)) return true;
                            }
                        }
                    }
                }
            }
            if (frame.never_resumes_parent) break;
            lo = frame.container_end_pos + 1;
        }
        return false;
    }

    fn pruneDeadBorrows(self: *const Checker, state: *AnalysisState, cur_pos: u32) void {
        var write_idx: usize = 0;
        for (state.borrows.items) |b| {
            if (b.def_inst) |di| {
                if (!self.isLiveInFuture(di, cur_pos)) continue;
            } else if (b.named_borrow_name != null) {
                if (!self.isNamedDirectBorrowLive(b, cur_pos)) continue;
            }
            state.borrows.items[write_idx] = b;
            write_idx += 1;
        }
        state.borrows.items.len = write_idx;
    }

    fn popNestedScopeBorrows(self: *const Checker, state: *AnalysisState, target_block: Air.Inst.Index) void {
        // Find target_block's position on scope_stack; pop any borrow whose scope_inst is strictly inside it.
        var target_idx: ?usize = null;
        for (self.scope_stack.items, 0..) |f, i| {
            if (f.inst == target_block) {
                target_idx = i;
                break;
            }
        }
        const ti = target_idx orelse {
            ZestPlace.popScopeBorrows(state, target_block);
            return;
        };
        var write_idx: usize = 0;
        for (state.borrows.items) |b| {
            var remove = false;
            if (b.scope_inst) |si| {
                for (self.scope_stack.items[ti..]) |f| {
                    if (f.inst == si) {
                        remove = true;
                        break;
                    }
                }
            }
            if (remove) continue;
            state.borrows.items[write_idx] = b;
            write_idx += 1;
        }
        state.borrows.items.len = write_idx;
    }

    const resolveOrigCalleeNav = ZestCommon.resolveOrigCalleeNav;

    fn isMemAllocatorFreeOrDestroy(self: *const Checker, callee: Air.Inst.Ref, args: []const Air.Inst.Ref) bool {
        if (args.len < 2) return false;
        const ip = &self.zcu.intern_pool;
        if (!isMemAllocatorType(self.air.typeOf(args[0], ip), self.zcu)) return false;
        const orig_nav = resolveOrigCalleeNav(self.zcu, callee) orelse return false;
        const orig_obj = ip.getNav(orig_nav);
        const fqn = orig_obj.fqn.toSlice(ip);
        const name = orig_obj.name.toSlice(ip);
        return std.mem.indexOf(u8, fqn, "mem.Allocator.") != null and
            (std.mem.eql(u8, name, "free") or std.mem.eql(u8, name, "destroy"));
    }

    fn isStdMemCopyCall(self: *const Checker, callee: Air.Inst.Ref, args: []const Air.Inst.Ref) bool {
        if (args.len < 2) return false;
        const orig_nav = resolveOrigCalleeNav(self.zcu, callee) orelse return false;
        if (!isStdModNav(self.zcu, orig_nav)) return false;
        const ip = &self.zcu.intern_pool;
        const fqn = ip.getNav(orig_nav).fqn.toSlice(ip);
        return std.mem.eql(u8, fqn, "mem.copyForwards") or
            std.mem.endsWith(u8, fqn, ".mem.copyForwards") or
            std.mem.eql(u8, fqn, "mem.copyBackwards") or
            std.mem.endsWith(u8, fqn, ".mem.copyBackwards");
    }

    fn isStdMemCopyOverlapSafeCall(self: *const Checker, callee: Air.Inst.Ref, args: []const Air.Inst.Ref) bool {
        if (!self.isStdMemCopyCall(callee, args)) return false;
        const ip = &self.zcu.intern_pool;
        const raw_dst_ty = self.air.typeOf(args[0], ip);
        if (isPoisonOrNone(raw_dst_ty)) return false;
        const dst_ty = unwrapOptAndErr(raw_dst_ty, self.zcu);
        if (isPoisonOrNone(dst_ty) or dst_ty.zigTypeTag(self.zcu) != .pointer) return false;
        return !typeCanContainMutablePtrOrSlice(dst_ty.childType(self.zcu), self.zcu);
    }

    const isZestSplitAt = ZestCommon.isZestSplitAt;
    const classifyOutSliceCall = ZestCommon.classifyOutSliceCall;
    const classifyBoundedArrayCall = ZestCommon.classifyBoundedArrayCall;

    const OutSliceBacking = struct {
        esc: []const EscapeSource,
        places: []const Place,
        arg_target: bool,
        global_target: ?InternPool.Nav.Index,
    };

    fn slotTypeAtProjs(self: *const Checker, aidx: u32, projs: []const Projection) ?Type {
        var cur_ty = self.allocChildType(aidx) orelse return null;
        const ip = &self.zcu.intern_pool;
        for (projs) |p| {
            cur_ty = unwrapOptAndErr(cur_ty, self.zcu);
            if (isPoisonOrNone(cur_ty)) return null;
            switch (p) {
                .field => |field_idx| switch (cur_ty.zigTypeTag(self.zcu)) {
                    .@"struct" => {
                        if (cur_ty.isTuple(self.zcu)) {
                            const tuple = ip.indexToKey(cur_ty.toIntern()).tuple_type;
                            if (field_idx >= tuple.types.len) return null;
                            cur_ty = .fromInterned(tuple.types.get(ip)[field_idx]);
                        } else {
                            if (ip.indexToKey(cur_ty.toIntern()) != .struct_type) return null;
                            const st = ip.loadStructType(cur_ty.toIntern());
                            if (!st.want_layout) return null;
                            const field_types = st.field_types.get(ip);
                            if (field_idx >= field_types.len) return null;
                            cur_ty = .fromInterned(field_types[field_idx]);
                        }
                    },
                    .@"union" => {
                        if (ip.indexToKey(cur_ty.toIntern()) != .union_type) return null;
                        const union_obj = ip.loadUnionType(cur_ty.toIntern());
                        if (!union_obj.want_layout) return null;
                        const field_types = union_obj.field_types.get(ip);
                        if (field_idx >= field_types.len) return null;
                        cur_ty = .fromInterned(field_types[field_idx]);
                    },
                    else => return null,
                },
                .subslice, .elem_subarray => switch (cur_ty.zigTypeTag(self.zcu)) {
                    .array, .vector => cur_ty = cur_ty.childType(self.zcu),
                    else => return null,
                },
                .soa_col => return null,
            }
        }
        if (isPoisonOrNone(cur_ty)) return null;
        return cur_ty;
    }

    fn collectOutSliceBacking(
        self: *const Checker,
        state: *const AnalysisState,
        recv: Air.Inst.Ref,
    ) Allocator.Error!OutSliceBacking {
        var out_esc = self.getEscape(recv);
        var out_places: []const Place = try ZestPlace.toPlaces(self.arena, self.getOpaqueFieldPlaces(recv));
        var out_arg = self.isArgPtr(recv);
        var out_global = self.getGlobalNav(recv);

        for (self.getPlaces(recv)) |pp| {
            if (pp.root == .local_alloc and pp.root.local_alloc < state.allocs.len) {
                const aidx = pp.root.local_alloc;
                const as = state.allocs[aidx];
                out_esc = try self.mergeEscapeLists(out_esc, as.escape_provs);
                if (as.arg_target) out_arg = true;
                if (out_global == null) out_global = as.global_target;
                if (pp.projs.len == 0) {
                    out_places = try self.mergePlaceLists(out_places, as.stored_places);
                    out_places = try self.mergeOpaqueAsPlaces(out_places, as.stored_opaque_field_places);
                } else if (ZestPlace.hasAnyRangeProj(pp.projs) and as.stored_opaque_field_places.len > 0) {
                    out_places = try self.mergeOpaqueAsPlaces(out_places, as.stored_opaque_field_places);
                }
                for (as.stored_field_places) |sfp| {
                    if (pp.projs.len == 0 or
                        ZestPlace.matchStoredProjs(sfp.projs, pp.projs, false, true).matched)
                    {
                        const single = [1]Place{sfp.place};
                        out_places = try self.mergePlaceLists(out_places, &single);
                    }
                }
                for (as.stored_borrows) |sb| {
                    if (pp.projs.len == 0 or
                        ZestPlace.matchStoredProjs(sb.stored_projs, pp.projs, sb.is_opaque_composite, true).matched)
                    {
                        const single = [1]Place{sb.place};
                        out_places = try self.mergePlaceLists(out_places, &single);
                    }
                }
            }
        }
        return .{
            .esc = out_esc,
            .places = out_places,
            .arg_target = out_arg,
            .global_target = out_global,
        };
    }

    const classifyPoolCall = ZestCommon.classifyPoolCall;
    const isMultiArrayListStruct = ZestCommon.isMultiArrayListStruct;
    const isArrayListStruct = ZestCommon.isArrayListStruct;
    const isMultiArrayListSliceStruct = ZestCommon.isMultiArrayListSliceStruct;

    fn isMultiArrayListSliceCall(self: *const Checker, callee: Air.Inst.Ref, args: []const Air.Inst.Ref, ret_ty: Type) bool {
        if (args.len < 1) return false;
        const orig_nav = resolveOrigCalleeNav(self.zcu, callee) orelse return false;
        if (!isStdModNav(self.zcu, orig_nav)) return false;
        const ip = &self.zcu.intern_pool;
        const name = ip.getNav(orig_nav).name.toSlice(ip);
        if (!std.mem.eql(u8, name, "slice") and !std.mem.eql(u8, name, "subslice")) return false;
        const recv_ty = unwrapOptAndErr(self.air.typeOf(args[0], ip), self.zcu);
        if (!isStdZestStructType(recv_ty, self.zcu, "multi_array_list.MultiArrayList(")) return false;
        return isMultiArrayListSliceStruct(unwrapOptAndErr(ret_ty, self.zcu), self.zcu);
    }

    const MultiArrayListValCallKind = enum { none, mut, read, clone };

    fn classifyMultiArrayListValCall(self: *const Checker, callee: Air.Inst.Ref, args: []const Air.Inst.Ref) MultiArrayListValCallKind {
        if (args.len < 1) return .none;
        const orig_nav = resolveOrigCalleeNav(self.zcu, callee) orelse return .none;
        if (!isStdModNav(self.zcu, orig_nav)) return .none;
        const ip = &self.zcu.intern_pool;
        const recv_ty = unwrapOptAndErr(self.air.typeOf(args[0], ip), self.zcu);
        if (isPoisonOrNone(recv_ty)) return .none;
        if (recv_ty.zigTypeTag(self.zcu) == .pointer and recv_ty.ptrSize(self.zcu) == .one) {
            if (isMutablePtrOrSlice(recv_ty, self.zcu) and
                isMultiArrayListSliceStruct(recv_ty.childType(self.zcu), self.zcu))
            {
                return .mut;
            }
            return .none;
        }
        if (!isStdZestStructType(recv_ty, self.zcu, "multi_array_list.MultiArrayList(")) return .none;
        const name = ip.getNav(orig_nav).name.toSlice(ip);
        if (std.mem.eql(u8, name, "swap") or
            std.mem.eql(u8, name, "sort") or
            std.mem.eql(u8, name, "sortSpan") or
            std.mem.eql(u8, name, "sortUnstable") or
            std.mem.eql(u8, name, "sortSpanUnstable"))
        {
            return .mut;
        }
        if (std.mem.eql(u8, name, "get")) return .read;
        if (std.mem.eql(u8, name, "clone")) return .clone;
        return .none;
    }

    fn getMultiArrayListItemsFieldIndex(self: *const Checker, callee: Air.Inst.Ref, args: []const Air.Inst.Ref) ?u32 {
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
        if (!isStdModNav(zcu, orig_nav)) return null;
        const orig_name = ip.getNav(orig_nav).name.toSlice(ip);
        if (!std.mem.eql(u8, orig_name, "items")) return null;
        const recv_ty = unwrapOptAndErr(self.air.typeOf(args[0], ip), zcu);
        if (!isStdZestStructType(recv_ty, zcu, "multi_array_list.MultiArrayList(")) return null;
        const comptime_args = func.comptime_args.get(ip);
        if (comptime_args.len < 2) return null;
        const field_ip = comptime_args[1];
        if (field_ip == .none or ip.isUndef(field_ip)) return null;
        const field_val = Value.fromInterned(field_ip).getUnsignedInt(zcu) orelse return null;
        return std.math.cast(u32, field_val);
    }

    /// Returns the SoA column index when `inst` is an unnamed `.load`/`.atomic_load` of a
    /// `std.MultiArrayList` value whose sole use is `args[0]` of a direct `.items(.col)` call
    /// with no intervening side-effecting instructions.
    fn getImmediateMultiArrayListItemsCol(self: *const Checker, inst: Air.Inst.Index, cur_pos: u32) ?u32 {
        if (self.dbg_val_named_insts.contains(inst)) return null;
        const ip = &self.zcu.intern_pool;
        const res_ty = self.air.typeOfIndex(inst, ip);
        if (isMultiArrayListSliceStruct(res_ty, self.zcu)) return null;

        const idx = @backingInt(inst);
        if (idx >= self.use_offsets.len - 1) return null;
        const start = self.use_offsets[idx];
        const end = self.use_offsets[idx + 1];
        if (end - start != 1) return null;
        const upos = self.use_positions[start];
        if (upos <= cur_pos or upos >= self.pos_to_inst.len) return null;

        const u_inst = self.pos_to_inst[upos];
        if (instBodyIndex(self.cur_body, u_inst) == null) return null;

        const tags = self.air.instructions.items(.tag);
        var p = cur_pos + 1;
        while (p < upos) {
            const mid_inst = self.pos_to_inst[p];
            const mid_tag = tags[@backingInt(mid_inst)];
            if (mid_tag == .block and self.isSafetyCheckBlock(mid_inst)) {
                const end_p = self.inst_end[@backingInt(mid_inst)];
                if (end_p < p or end_p >= upos) return null;
                p = end_p + 1;
                continue;
            }
            if (!isPureImmediateLoadInterveningTag(mid_tag)) return null;
            p += 1;
        }

        switch (tags[@backingInt(u_inst)]) {
            .call, .call_always_tail, .call_never_tail, .call_never_inline => {
                const ucall = self.air.unwrapCall(u_inst);
                if (ucall.args.len < 1 or ucall.args[0] != inst.toRef()) return null;
                for (ucall.args[1..]) |arg| {
                    if (arg == inst.toRef()) return null;
                }
                return self.getMultiArrayListItemsFieldIndex(ucall.callee, ucall.args);
            },
            else => return null,
        }
    }

    const ZirParamOrigin = union(enum) {
        none,
        self_ptr,
        self_slot,
        field_mask: u64,

        fn merge(a: ZirParamOrigin, b: ZirParamOrigin) ZirParamOrigin {
            return switch (a) {
                .none => b,
                .self_ptr => .self_ptr,
                .self_slot => switch (b) {
                    .none, .self_slot => .self_slot,
                    else => .self_ptr,
                },
                .field_mask => |ma| switch (b) {
                    .none => a,
                    .self_ptr, .self_slot => .self_ptr,
                    .field_mask => |mb| .{ .field_mask = ma | mb },
                },
            };
        }
    };

    const ZirParam0Summary = struct {
        ret_fields_mask: u64 = 0,
        ret_unknown: bool = false,
        mut_fields_mask: u64 = 0,
        read_fields_mask: u64 = 0,
        access_unknown: bool = false,
    };

    const ZirMethodTarget = struct {
        zir: *const Zir,
        fn_inst: Zir.Inst.Index,
    };

    const ZirParamCtx = struct {
        arena: Allocator,
        zcu: *Zcu,
        zir: *const Zir,
        struct_ty: Type,
        nfields: usize,
        field_can_ptr_mask: u64,
        origins: std.AutoHashMapUnmanaged(Zir.Inst.Index, ZirParamOrigin) = .empty,
        summary: ZirParam0Summary = .{},
        depth: u8,

        fn getOrigin(self: *const ZirParamCtx, ref: Zir.Inst.Ref) ZirParamOrigin {
            if (ref == .none) return .none;
            const inst = ref.toIndex() orelse return .none;
            return self.origins.get(inst) orelse .none;
        }

        fn putOrigin(self: *ZirParamCtx, inst: Zir.Inst.Index, orig: ZirParamOrigin) bool {
            if (orig == .none) return true;
            const gop = self.origins.getOrPut(self.arena, inst) catch return false;
            if (gop.found_existing) {
                gop.value_ptr.* = gop.value_ptr.merge(orig);
            } else {
                gop.value_ptr.* = orig;
            }
            return true;
        }

        fn resolveStructFieldIdx(self: *const ZirParamCtx, fname: []const u8) ?u6 {
            const ip = &self.zcu.intern_pool;
            for (0..self.nfields) |fi| {
                const fn_str = (self.struct_ty.structFieldName(fi, self.zcu).unwrap() orelse continue).toSlice(ip);
                if (std.mem.eql(u8, fn_str, fname)) return @intCast(fi);
            }
            return null;
        }

        fn walkArgSliceAndCheckNone(self: *ZirParamCtx, body: []const Zir.Inst.Index) bool {
            if (!self.walkBody(body)) return false;
            if (body.len == 0) return true;
            const last = body[body.len - 1];
            const tags = self.zir.instructions.items(.tag);
            const datas = self.zir.instructions.items(.data);
            if (tags[@backingInt(last)] == .break_inline or tags[@backingInt(last)] == .@"break") {
                return self.getOrigin(datas[@backingInt(last)].@"break".operand) == .none;
            }
            return self.getOrigin(last.toRef()) == .none;
        }

        fn lookupMethodZir(self: *const ZirParamCtx, method_name: []const u8) ?ZirMethodTarget {
            const ip = &self.zcu.intern_pool;
            const ns_idx = self.struct_ty.getNamespace(self.zcu).unwrap() orelse return null;
            const ns = self.zcu.namespacePtr(ns_idx);
            for ([_][]const InternPool.Nav.Index{ ns.pub_decls.keys(), ns.priv_decls.keys() }) |navs| {
                for (navs) |nav| {
                    const nav_obj = ip.getNav(nav);
                    if (!std.mem.eql(u8, nav_obj.name.toSlice(ip), method_name)) continue;
                    if (nav_obj.resolved) |resolved| {
                        if (resolved.value != .none and ip.indexToKey(resolved.value) == .func) {
                            const f_res = self.zcu.funcInfo(resolved.value).zir_body_inst.resolveFull(ip) orelse return null;
                            const mzir = &(self.zcu.fileByIndex(f_res.file).zir orelse return null);
                            return .{ .zir = mzir, .fn_inst = f_res.inst };
                        }
                    }
                    if (nav_obj.analysis) |an| {
                        const d_res = an.zir_index.resolveFull(ip) orelse return null;
                        const mzir = &(self.zcu.fileByIndex(d_res.file).zir orelse return null);
                        const mtags = mzir.instructions.items(.tag);
                        const mdatas = mzir.instructions.items(.data);
                        if (mtags[@backingInt(d_res.inst)] != .declaration) return null;
                        const decl = mzir.getDeclaration(d_res.inst);
                        const vb = decl.value_body orelse return null;
                        if (vb.len == 0) return null;
                        const last = vb[vb.len - 1];
                        const cand: Zir.Inst.Index = switch (mtags[@backingInt(last)]) {
                            .break_inline, .@"break" => blk: {
                                const op = mdatas[@backingInt(last)].@"break".operand;
                                if (op == .none) return null;
                                break :blk op.toIndex() orelse return null;
                            },
                            .func, .func_inferred, .func_fancy => last,
                            else => return null,
                        };
                        switch (mtags[@backingInt(cand)]) {
                            .func, .func_inferred, .func_fancy => return .{ .zir = mzir, .fn_inst = cand },
                            else => return null,
                        }
                    }
                    return null;
                }
            }
            return null;
        }

        fn walkBody(self: *ZirParamCtx, body: []const Zir.Inst.Index) bool {
            const tags = self.zir.instructions.items(.tag);
            const datas = self.zir.instructions.items(.data);
            for (body, 0..) |inst, b_i| {
                const idx = @backingInt(inst);
                const tag = tags[idx];
                const data = datas[idx];
                const fail_here = false;
                _ = .{ b_i, fail_here };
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
                    .@"unreachable",
                    .ret_err_value,
                    .ret_type,
                    .ret_ptr,
                    .int,
                    .int_big,
                    .float,
                    .float128,
                    .str,
                    .enum_literal,
                    .error_value,
                    .decl_val,
                    .decl_ref,
                    .typeof,
                    .int_type,
                    .ptr_type,
                    .optional_type,
                    .error_union_type,
                    .array_type,
                    .array_type_sentinel,
                    .vector_type,
                    .elem_type,
                    .indexable_ptr_elem_type,
                    .splat_op_result_ty,
                    .from_backing_int_arg_ty,
                    .alloc,
                    .alloc_mut,
                    .alloc_inferred,
                    .alloc_inferred_mut,
                    .resolve_inferred_alloc,
                    .struct_init_empty,
                    .struct_init_empty_result,
                    .struct_init_empty_ref_result,
                    .struct_init_field_type,
                    .param,
                    .param_comptime,
                    .param_anytype,
                    .param_anytype_comptime,
                    => {},

                    .extended => switch (data.extended.opcode) {
                        .this, .ret_addr, .in_comptime, .dbg_empty_stmt, .branch_hint, .std_lang_value, .inplace_arith_result_ty => {},
                        .restore_err_ret_index => {},
                        .ptr_cast_full => {
                            const extra = self.zir.extraData(Zir.Inst.BinNode, data.extended.operand).data;
                            if (!self.putOrigin(inst, self.getOrigin(extra.rhs))) return false;
                        },
                        .ptr_cast_no_dest => {
                            const extra = self.zir.extraData(Zir.Inst.UnNode, data.extended.operand).data;
                            if (!self.putOrigin(inst, self.getOrigin(extra.operand))) return false;
                        },
                        else => return false,
                    },

                    .as_node, .as_shift_operand => {
                        const extra = self.zir.extraData(Zir.Inst.As, data.pl_node.payload_index).data;
                        if (self.getOrigin(extra.dest_type) != .none) return false;
                        if (!self.putOrigin(inst, self.getOrigin(extra.operand))) return false;
                    },

                    .make_ptr_const,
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
                    .err_union_code,
                    .err_union_code_ptr,
                    => {
                        if (!self.putOrigin(inst, self.getOrigin(data.un_node.operand))) return false;
                    },

                    .validate_ref_ty => {
                        if (self.getOrigin(data.un_tok.operand) != .none) return false;
                    },

                    .load => {
                        switch (self.getOrigin(data.un_node.operand)) {
                            .none => {},
                            .self_slot => {
                                if (!self.putOrigin(inst, .self_ptr)) return false;
                            },
                            .self_ptr => return false,
                            .field_mask => |m| {
                                self.summary.read_fields_mask |= m;
                                if ((m & self.field_can_ptr_mask) != 0) return false;
                            },
                        }
                    },

                    .is_non_null, .is_non_null_ptr, .is_non_err, .is_non_err_ptr, .ret_is_non_err => {
                        switch (self.getOrigin(data.un_node.operand)) {
                            .none => {},
                            .self_ptr, .self_slot => return false,
                            .field_mask => |m| {
                                if (tag == .is_non_null_ptr or tag == .is_non_err_ptr) {
                                    self.summary.read_fields_mask |= m;
                                }
                            },
                        }
                    },

                    .bool_not, .bit_not, .negate, .negate_wrap, .typeof_log2_int_type => {
                        if (self.getOrigin(data.un_node.operand) != .none) return false;
                    },

                    .field_ptr, .field_ptr_load => {
                        const extra = self.zir.extraData(Zir.Inst.Field, data.pl_node.payload_index).data;
                        const fname = self.zir.nullTerminatedString(extra.field_name_start);
                        switch (self.getOrigin(extra.lhs)) {
                            .none => {},
                            .self_ptr, .self_slot => {
                                const fi = self.resolveStructFieldIdx(fname) orelse return false;
                                const bit = @as(u64, 1) << fi;
                                self.summary.read_fields_mask |= bit;
                                if (tag == .field_ptr) {
                                    if (!self.putOrigin(inst, .{ .field_mask = bit })) return false;
                                } else {
                                    if ((bit & self.field_can_ptr_mask) != 0) return false;
                                }
                            },
                            .field_mask => |m| {
                                self.summary.read_fields_mask |= m;
                                if (tag == .field_ptr) {
                                    if (!self.putOrigin(inst, .{ .field_mask = m })) return false;
                                } else {
                                    if ((m & self.field_can_ptr_mask) != 0) return false;
                                }
                            },
                        }
                    },

                    .elem_ptr, .elem_ptr_node, .elem_ptr_load => {
                        const extra = self.zir.extraData(Zir.Inst.Bin, data.pl_node.payload_index).data;
                        if (self.getOrigin(extra.rhs) != .none) return false;
                        switch (self.getOrigin(extra.lhs)) {
                            .none => {},
                            .self_ptr, .self_slot => return false,
                            .field_mask => |m| {
                                self.summary.read_fields_mask |= m;
                                if (tag == .elem_ptr_load) {
                                    if ((m & self.field_can_ptr_mask) != 0) return false;
                                } else {
                                    if (!self.putOrigin(inst, .{ .field_mask = m })) return false;
                                }
                            },
                        }
                    },

                    .elem_val => {
                        const extra = self.zir.extraData(Zir.Inst.Bin, data.pl_node.payload_index).data;
                        if (self.getOrigin(extra.rhs) != .none) return false;
                        switch (self.getOrigin(extra.lhs)) {
                            .none => {},
                            .self_ptr, .self_slot => return false,
                            .field_mask => |m| {
                                self.summary.read_fields_mask |= m;
                                if ((m & self.field_can_ptr_mask) != 0) return false;
                            },
                        }
                    },

                    .elem_val_imm => {
                        switch (self.getOrigin(data.elem_val_imm.operand)) {
                            .none => {},
                            .self_ptr, .self_slot => return false,
                            .field_mask => |m| {
                                self.summary.read_fields_mask |= m;
                                if ((m & self.field_can_ptr_mask) != 0) return false;
                            },
                        }
                    },

                    .slice_start => {
                        const extra = self.zir.extraData(Zir.Inst.SliceStart, data.pl_node.payload_index).data;
                        if (self.getOrigin(extra.start) != .none) return false;
                        switch (self.getOrigin(extra.lhs)) {
                            .none => {},
                            .self_ptr, .self_slot => return false,
                            .field_mask => |m| {
                                self.summary.read_fields_mask |= m;
                                if (!self.putOrigin(inst, .{ .field_mask = m })) return false;
                            },
                        }
                    },

                    .slice_end => {
                        const extra = self.zir.extraData(Zir.Inst.SliceEnd, data.pl_node.payload_index).data;
                        if (self.getOrigin(extra.start) != .none or self.getOrigin(extra.end) != .none) return false;
                        switch (self.getOrigin(extra.lhs)) {
                            .none => {},
                            .self_ptr, .self_slot => return false,
                            .field_mask => |m| {
                                self.summary.read_fields_mask |= m;
                                if (!self.putOrigin(inst, .{ .field_mask = m })) return false;
                            },
                        }
                    },

                    .slice_length => {
                        const extra = self.zir.extraData(Zir.Inst.SliceLength, data.pl_node.payload_index).data;
                        if (self.getOrigin(extra.start) != .none or self.getOrigin(extra.len) != .none or self.getOrigin(extra.sentinel) != .none) return false;
                        switch (self.getOrigin(extra.lhs)) {
                            .none => {},
                            .self_ptr, .self_slot => return false,
                            .field_mask => |m| {
                                self.summary.read_fields_mask |= m;
                                if (!self.putOrigin(inst, .{ .field_mask = m })) return false;
                            },
                        }
                    },

                    .slice_sentinel => {
                        const extra = self.zir.extraData(Zir.Inst.SliceSentinel, data.pl_node.payload_index).data;
                        if (self.getOrigin(extra.start) != .none or self.getOrigin(extra.end) != .none or self.getOrigin(extra.sentinel) != .none) return false;
                        switch (self.getOrigin(extra.lhs)) {
                            .none => {},
                            .self_ptr, .self_slot => return false,
                            .field_mask => |m| {
                                self.summary.read_fields_mask |= m;
                                if (!self.putOrigin(inst, .{ .field_mask = m })) return false;
                            },
                        }
                    },

                    .store_node, .store_to_inferred_ptr => {
                        const extra = self.zir.extraData(Zir.Inst.Bin, data.pl_node.payload_index).data;
                        if (self.getOrigin(extra.rhs) != .none) return false;
                        switch (self.getOrigin(extra.lhs)) {
                            .none => {},
                            .self_ptr, .self_slot => return false,
                            .field_mask => |m| {
                                self.summary.mut_fields_mask |= m;
                            },
                        }
                    },

                    .ret_node => {
                        switch (self.getOrigin(data.un_node.operand)) {
                            .none => {},
                            .self_ptr, .self_slot => return false,
                            .field_mask => |m| {
                                self.summary.ret_fields_mask |= m;
                            },
                        }
                    },

                    .ret_implicit => {
                        switch (self.getOrigin(data.un_tok.operand)) {
                            .none => {},
                            .self_ptr, .self_slot => return false,
                            .field_mask => |m| {
                                self.summary.ret_fields_mask |= m;
                            },
                        }
                    },

                    .ret_load => {
                        if (self.getOrigin(data.un_node.operand) != .none) return false;
                    },

                    .block, .block_inline, .loop => {
                        const extra = self.zir.extraData(Zir.Inst.Block, data.pl_node.payload_index);
                        const sub_body = self.zir.bodySlice(extra.end, extra.data.body_len);
                        if (!self.walkBody(sub_body)) return false;
                    },

                    .@"break", .break_inline => {
                        const extra = self.zir.extraData(Zir.Inst.Break, data.@"break".payload_index).data;
                        const orig = self.getOrigin(data.@"break".operand);
                        if (!self.putOrigin(extra.block_inst, orig)) return false;
                    },

                    .condbr, .condbr_inline => {
                        const extra = self.zir.extraData(Zir.Inst.CondBr, data.pl_node.payload_index);
                        if (self.getOrigin(extra.data.condition) != .none) return false;
                        const then_body = self.zir.bodySlice(extra.end, extra.data.then_body_len);
                        const else_body = self.zir.bodySlice(extra.end + then_body.len, extra.data.else_body_len);
                        if (!self.walkBody(then_body)) return false;
                        if (!self.walkBody(else_body)) return false;
                    },

                    .bool_br_and, .bool_br_or => {
                        const extra = self.zir.extraData(Zir.Inst.BoolBr, data.pl_node.payload_index);
                        if (self.getOrigin(extra.data.lhs) != .none) return false;
                        const sub_body = self.zir.bodySlice(extra.end, extra.data.body_len);
                        if (!self.walkBody(sub_body)) return false;
                    },

                    .@"try", .try_ptr => {
                        const extra = self.zir.extraData(Zir.Inst.Try, data.pl_node.payload_index);
                        const orig = self.getOrigin(extra.data.operand);
                        const err_body = self.zir.bodySlice(extra.end, extra.data.body_len);
                        if (!self.walkBody(err_body)) return false;
                        if (!self.putOrigin(inst, orig)) return false;
                    },

                    .switch_block, .switch_block_ref, .switch_block_err_union => {
                        const sw = self.zir.getSwitchBlock(inst);
                        const main_orig = self.getOrigin(sw.main_operand);
                        if (sw.payload_capture_placeholder.unwrap()) |ph| {
                            if (!self.putOrigin(ph, main_orig)) return false;
                        }
                        if (sw.non_err_case) |ne| {
                            if (ne.capture == .by_ref or ne.capture == .by_val) {
                                // Payload capture is tracked at `payload_capture_placeholder` above if present.
                            }
                            if (!self.walkBody(ne.body)) return false;
                        }
                        if (sw.else_case) |ec| {
                            if (!self.walkBody(ec.body)) return false;
                        }
                        var extra_index = sw.end;
                        var it = sw.iterateCases();
                        while (it.next()) |c| {
                            const prong_body = self.zir.bodySlice(extra_index, c.prong_info.body_len);
                            extra_index += prong_body.len;
                            for (c.item_infos) |ii| {
                                if (ii.kind == .body_len) {
                                    const ib = self.zir.bodySlice(extra_index, ii.data);
                                    extra_index += ib.len;
                                    if (!self.walkBody(ib)) return false;
                                }
                            }
                            for (c.range_infos) |ri| {
                                if (ri[0].kind == .body_len) {
                                    const fb = self.zir.bodySlice(extra_index, ri[0].data);
                                    extra_index += fb.len;
                                    if (!self.walkBody(fb)) return false;
                                }
                                if (ri[1].kind == .body_len) {
                                    const lb = self.zir.bodySlice(extra_index, ri[1].data);
                                    extra_index += lb.len;
                                    if (!self.walkBody(lb)) return false;
                                }
                            }
                            if (!self.walkBody(prong_body)) return false;
                        }
                    },

                    .for_len => {
                        const extra = self.zir.extraData(Zir.Inst.MultiOp, data.pl_node.payload_index);
                        const all_args = self.zir.refSlice(extra.end, extra.data.operands_len);
                        const arg_pairs: []const [2]Zir.Inst.Ref = @as([*]const [2]Zir.Inst.Ref, @ptrCast(all_args))[0..@divExact(all_args.len, 2)];
                        for (arg_pairs) |pair| {
                            if (pair[1] == .none and pair[0] != .none) {
                                switch (self.getOrigin(pair[0])) {
                                    .none => {},
                                    .self_ptr, .self_slot => return false,
                                    .field_mask => |m| self.summary.read_fields_mask |= m,
                                }
                            } else {
                                if (self.getOrigin(pair[0]) != .none or self.getOrigin(pair[1]) != .none) return false;
                            }
                        }
                    },

                    .cmp_lt,
                    .cmp_lte,
                    .cmp_eq,
                    .cmp_gte,
                    .cmp_gt,
                    .cmp_neq,
                    .add,
                    .addwrap,
                    .add_sat,
                    .add_unsafe,
                    .sub,
                    .subwrap,
                    .sub_sat,
                    .mul,
                    .mulwrap,
                    .mul_sat,
                    .div,
                    .div_exact,
                    .div_floor,
                    .div_ceil,
                    .div_trunc,
                    .mod,
                    .rem,
                    .mod_rem,
                    .shl,
                    .shl_exact,
                    .shl_sat,
                    .shr,
                    .shr_exact,
                    .bit_and,
                    .bit_or,
                    .xor,
                    => {
                        const extra = self.zir.extraData(Zir.Inst.Bin, data.pl_node.payload_index).data;
                        const lo = self.getOrigin(extra.lhs);
                        const ro = self.getOrigin(extra.rhs);
                        if (tag == .cmp_eq or tag == .cmp_neq) {
                            if (lo == .self_ptr or lo == .self_slot or ro == .self_ptr or ro == .self_slot) return false;
                        } else {
                            if (lo != .none or ro != .none) return false;
                        }
                    },

                    .struct_init => {
                        const extra = self.zir.extraData(Zir.Inst.StructInit, data.pl_node.payload_index);
                        const items: []const Zir.Inst.StructInit.Item = @ptrCast(self.zir.extra[extra.end..][0 .. extra.data.fields_len * 2]);
                        for (items) |item| {
                            if (self.getOrigin(item.init) != .none) return false;
                        }
                    },

                    .struct_init_anon, .struct_init_ref => {
                        const extra = self.zir.extraData(Zir.Inst.StructInitAnon, data.pl_node.payload_index);
                        const items: []const Zir.Inst.StructInitAnon.Item = @ptrCast(self.zir.extra[extra.end..][0 .. extra.data.fields_len * 2]);
                        for (items) |item| {
                            if (self.getOrigin(item.init) != .none) return false;
                        }
                    },

                    .field_call => {
                        const extra = self.zir.extraData(Zir.Inst.FieldCall, data.pl_node.payload_index);
                        const args_len = extra.data.flags.args_len;
                        const args_body: []const Zir.Inst.Index = @ptrCast(self.zir.extra[extra.end..]);
                        var arg_start: u32 = args_len;
                        for (0..args_len) |ai| {
                            const arg_end: u32 = @backingInt(args_body[ai]);
                            const arg_body = args_body[arg_start..arg_end];
                            if (!self.walkArgSliceAndCheckNone(arg_body)) return false;
                            arg_start = arg_end;
                        }
                        switch (self.getOrigin(extra.data.obj_ptr)) {
                            .none => {},
                            .self_ptr, .self_slot => {
                                const mname = self.zir.nullTerminatedString(extra.data.field_name_start);
                                const target = self.lookupMethodZir(mname) orelse return false;
                                const sub = summarizeZirBodyParam0(self.arena, self.zcu, target.zir, target.fn_inst, self.struct_ty, self.nfields, self.field_can_ptr_mask, self.depth + 1) orelse return false;
                                if (sub.access_unknown or sub.ret_unknown) return false;
                                self.summary.mut_fields_mask |= sub.mut_fields_mask;
                                self.summary.read_fields_mask |= sub.read_fields_mask;
                                if (sub.ret_fields_mask != 0) {
                                    if (!self.putOrigin(inst, .{ .field_mask = sub.ret_fields_mask })) return false;
                                }
                            },
                            .field_mask => |m| {
                                self.summary.mut_fields_mask |= m;
                                self.summary.read_fields_mask |= m;
                                if ((m & self.field_can_ptr_mask) != 0) return false;
                            },
                        }
                    },

                    .call => {
                        const extra = self.zir.extraData(Zir.Inst.Call, data.pl_node.payload_index);
                        if (self.getOrigin(extra.data.callee) != .none) return false;
                        const args_len = extra.data.flags.args_len;
                        const args_body: []const Zir.Inst.Index = @ptrCast(self.zir.extra[extra.end..]);
                        var arg_start: u32 = args_len;
                        for (0..args_len) |ai| {
                            const arg_end: u32 = @backingInt(args_body[ai]);
                            const arg_body = args_body[arg_start..arg_end];
                            if (!self.walkArgSliceAndCheckNone(arg_body)) return false;
                            arg_start = arg_end;
                        }
                    },

                    .ref => {
                        switch (self.getOrigin(data.un_tok.operand)) {
                            .none => {},
                            .self_ptr => {
                                if (!self.putOrigin(inst, .self_slot)) return false;
                            },
                            .self_slot => return false,
                            .field_mask => |m| {
                                if (!self.putOrigin(inst, .{ .field_mask = m })) return false;
                            },
                        }
                    },

                    else => return false,
                }
            }
            return true;
        }
    };

    fn summarizeZirBodyParam0(
        arena: Allocator,
        zcu: *Zcu,
        zir: *const Zir,
        fn_inst: Zir.Inst.Index,
        struct_ty: Type,
        nfields: usize,
        field_can_ptr_mask: u64,
        depth: u8,
    ) ?ZirParam0Summary {
        if (depth >= 4) return null;
        const fn_zir_info = zir.getFnInfo(fn_inst);
        const tags = zir.instructions.items(.tag);
        var param0_opt: ?Zir.Inst.Index = null;
        for (fn_zir_info.param_body) |pinst| {
            switch (tags[@backingInt(pinst)]) {
                .param, .param_comptime, .param_anytype, .param_anytype_comptime => {
                    param0_opt = pinst;
                    break;
                },
                else => {},
            }
        }
        const param0 = param0_opt orelse return null;
        var ctx: ZirParamCtx = .{
            .arena = arena,
            .zcu = zcu,
            .zir = zir,
            .struct_ty = struct_ty,
            .nfields = nfields,
            .field_can_ptr_mask = field_can_ptr_mask,
            .depth = depth,
        };
        if (!ctx.putOrigin(param0, .self_ptr)) return null;
        if (!ctx.walkBody(fn_zir_info.body)) return null;
        return ctx.summary;
    }

    fn summarizeZirFuncParam0(
        arena: Allocator,
        zcu: *Zcu,
        func_index: InternPool.Index,
        struct_ty: Type,
        nfields: usize,
        field_can_ptr_mask: u64,
        depth: u8,
    ) ?ZirParam0Summary {
        if (depth >= 4) return null;
        const ip = &zcu.intern_pool;
        const f_info = zcu.funcInfo(func_index);
        const resolved = f_info.zir_body_inst.resolveFull(ip) orelse return null;
        const file = zcu.fileByIndex(resolved.file);
        const zir = &(file.zir orelse return null);
        return summarizeZirBodyParam0(arena, zcu, zir, resolved.inst, struct_ty, nfields, field_can_ptr_mask, depth);
    }

    fn summarizeCalleeParam0Fields(
        self: *const Checker,
        callee: Air.Inst.Ref,
        arg0: Air.Inst.Ref,
    ) ?ZirParam0Summary {
        const ip = &self.zcu.intern_pool;
        const callee_ip = callee.toInterned() orelse return null;
        const func_index: InternPool.Index = switch (ip.indexToKey(callee_ip)) {
            .func => callee_ip,
            else => blk: {
                const nav = resolveOrigCalleeNav(self.zcu, callee) orelse return null;
                const resolved = ip.getNav(nav).resolved orelse return null;
                if (resolved.value == .none or ip.indexToKey(resolved.value) != .func) return null;
                break :blk resolved.value;
            },
        };
        const raw_arg0_ty = self.air.typeOf(arg0, ip);
        if (isPoisonOrNone(raw_arg0_ty)) return null;
        const u_arg0 = unwrapOptAndErr(raw_arg0_ty, self.zcu);
        if (isPoisonOrNone(u_arg0) or u_arg0.zigTypeTag(self.zcu) != .pointer or u_arg0.ptrSize(self.zcu) != .one) return null;
        const struct_ty = u_arg0.childType(self.zcu);
        if (isPoisonOrNone(struct_ty) or struct_ty.zigTypeTag(self.zcu) != .@"struct") return null;
        const st = ip.loadStructType(struct_ty.toIntern());
        if (!st.want_layout or !ZestCommon.structFieldsAreResolved(st, ip)) return null;
        const nfields = st.field_types.len;
        if (nfields == 0 or nfields > 64) return null;
        var field_can_ptr_mask: u64 = 0;
        for (st.field_types.get(ip), 0..) |fty_ip, fi| {
            const fty: Type = .fromInterned(fty_ip);
            if (typeCanContainPtrOrSlice(fty, self.zcu)) {
                field_can_ptr_mask |= (@as(u64, 1) << @intCast(fi));
            }
        }
        return summarizeZirFuncParam0(self.arena, self.zcu, func_index, struct_ty, nfields, field_can_ptr_mask, 0);
    }

    // -----------------------------------------------------------------------
    // Diagnostics
    // -----------------------------------------------------------------------

    fn reportEscape(
        self: *const Checker,
        code: []const u8,
        msg: []const u8,
        src: EscapeSource,
        loc: DbgLoc,
    ) Zcu.SemaError!void {
        if (!self.cur_is_zest and !self.caller_is_zest) return;
        const primary = ZestCommon.resolveLoc(self.zcu, loc);
        const note = self.allocToLoc(src.alloc_idx);
        return ZestCommon.reportError(
            self.zcu,
            self.anal_unit,
            primary,
            note,
            "{s}: {s}",
            .{ code, msg },
        );
    }

    fn checkEscapeProvsAgainstDest(
        self: *const Checker,
        state: *const AnalysisState,
        lhs: Air.Inst.Ref,
        provs: []const EscapeSource,
        report_errors: bool,
    ) Zcu.SemaError!void {
        if (!report_errors or (!self.cur_is_zest and !self.caller_is_zest) or provs.len == 0) return;

        const loc = self.currentLoc();

        if (self.getGlobalNav(lhs) != null) {
            return self.reportEscape(
                "zest.escape.global",
                "cannot store pointer or slice referencing local memory into global variable",
                provs[0],
                loc,
            );
        }

        if (self.isArgPtr(lhs)) {
            return self.reportEscape(
                "zest.escape.out_param",
                "cannot store pointer or slice referencing local memory into out-parameter",
                provs[0],
                loc,
            );
        }

        for (self.getPlaces(lhs)) |dst_place| {
            switch (dst_place.root) {
                .local_alloc => |dst_idx| {
                    if (dst_idx < state.allocs.len and dst_idx < self.allocs.items.len) {
                        const dst_depth = self.allocs.items[dst_idx].scope_depth;
                        for (provs) |p| {
                            if (p.alloc_idx < self.allocs.items.len and
                                self.allocs.items[p.alloc_idx].scope_depth > dst_depth)
                            {
                                return self.reportEscape(
                                    "zest.escape.block_scope",
                                    "pointer or slice to inner-block local variable escapes into outer scope",
                                    p,
                                    loc,
                                );
                            }
                        }
                    }
                },
                .call_buf => {
                    for (provs) |p| {
                        if (p.kind == .local_ref or p.kind == .local_slice or p.kind == .temporary) {
                            return self.reportEscape(
                                "zest.escape.local_ref",
                                "cannot store pointer or slice referencing local stack memory into heap allocation",
                                p,
                                loc,
                            );
                        }
                    }
                },
                else => {},
            }
        }
    }

    fn checkEscapeOnStore(
        self: *const Checker,
        state: *const AnalysisState,
        lhs: Air.Inst.Ref,
        rhs: Air.Inst.Ref,
        report_errors: bool,
    ) Zcu.SemaError!void {
        return self.checkEscapeProvsAgainstDest(state, lhs, self.getEscape(rhs), report_errors);
    }

    fn checkEscapeOnReturn(
        self: *const Checker,
        ret_ty: Type,
        provs: []const EscapeSource,
        report_errors: bool,
    ) Zcu.SemaError!void {
        if (!report_errors or !self.cur_is_zest or provs.len == 0) return;
        const loc = self.currentLoc();
        const src = provs[0];
        const payload_ty = unwrapOptAndErr(ret_ty, self.zcu);

        if (src.kind == .arena_alloc or src.kind == .arena_allocator) {
            return self.reportEscape(
                "zest.escape.arena",
                "returning pointer or slice allocated from local ArenaAllocator after arena deinit",
                src,
                loc,
            );
        }

        const tag = payload_ty.zigTypeTag(self.zcu);
        if (tag == .@"struct" or tag == .@"union") {
            if (typeHasFnPtr(payload_ty, self.zcu)) {
                return self.reportEscape(
                    "zest.escape.context",
                    "returning closure/callback context containing pointer to local stack variable",
                    src,
                    loc,
                );
            }
            return self.reportEscape(
                "zest.escape.struct_field",
                "returning struct containing pointer or slice to local stack memory",
                src,
                loc,
            );
        }

        if (payload_ty.isSlice(self.zcu)) {
            if (src.alloc_idx < self.allocs.items.len and self.allocs.items[src.alloc_idx].kind == .temporary) {
                return self.reportEscape(
                    "zest.escape.temporary",
                    "returning slice referencing temporary composite value",
                    src,
                    loc,
                );
            }
            return self.reportEscape(
                "zest.escape.local_slice",
                "returning slice referencing local stack array",
                src,
                loc,
            );
        }

        if (src.alloc_idx < self.allocs.items.len and
            self.allocs.items[src.alloc_idx].kind == .temporary and
            !self.allocs.items[src.alloc_idx].has_dbg_name)
        {
            return self.reportEscape(
                "zest.escape.temporary",
                "returning pointer referencing temporary value",
                src,
                loc,
            );
        }
        return self.reportEscape(
            "zest.escape.local_ref",
            "returning pointer to local stack variable",
            src,
            loc,
        );
    }

    fn reportAliasConflict(
        self: *const Checker,
        code: []const u8,
        msg: []const u8,
        primary_loc: DbgLoc,
        prev_loc: ?DbgLoc,
    ) Zcu.SemaError!void {
        if (!self.isAliasCheckActive()) return;
        const primary = ZestCommon.resolveLoc(self.zcu, primary_loc);
        const note: ?Note = if (prev_loc) |pl| .{
            .src_loc = ZestCommon.resolveLoc(self.zcu, pl),
            .msg = "conflicting borrow created here",
        } else null;
        return ZestCommon.reportError(
            self.zcu,
            self.anal_unit,
            primary,
            note,
            "{s}: {s}",
            .{ code, msg },
        );
    }

    fn isDerivedFromAllocBorrow(self: *const Checker, state: *const AnalysisState, child_ref: Air.Inst.Ref, aidx: u32) bool {
        if (aidx >= state.allocs.len) return false;
        const has_stored = state.allocs[aidx].stored_borrows.len > 0 or
            state.allocs[aidx].stored_opaque_field_places.len > 0 or
            state.allocs[aidx].stored_split_pairs.len > 0 or
            state.allocs[aidx].is_out_slice or
            state.allocs[aidx].out_slice_paths.len > 0;
        const tags = self.air.instructions.items(.tag);
        const ip = &self.zcu.intern_pool;

        var stack: [64]Air.Inst.Index = undefined;
        var visited: [64]Air.Inst.Index = undefined;
        var sp: usize = 0;
        var vis_len: usize = 0;
        if (child_ref.toIndex()) |start| {
            stack[0] = start;
            sp = 1;
        }
        while (sp > 0 and vis_len < visited.len) {
            sp -= 1;
            const cur = stack[sp];
            var seen = false;
            for (visited[0..vis_len]) |v| {
                if (v == cur) {
                    seen = true;
                    break;
                }
            }
            if (seen) continue;
            visited[vis_len] = cur;
            vis_len += 1;

            const iv = self.getInstVal(cur);
            if (iv.alloc_borrow_src) |src_aidx| {
                if (src_aidx == aidx) return true;
            }
            for (iv.alloc_borrow_srcs) |src_aidx| {
                if (src_aidx == aidx) return true;
            }
            if (has_stored) {
                if (self.alloc_indices.get(cur)) |ca| {
                    if (ca == aidx) return true;
                }
                const ctag = tags[@backingInt(cur)];
                if (ctag == .load or ctag == .atomic_load or ctag == .agg_field_val or ctag == .array_elem_val) {
                    const cur_ty = self.air.typeOfIndex(cur, ip);
                    if (isTypedPtrOrSlice(cur_ty, self.zcu)) {
                        for (self.getPlaces(cur.toRef())) |cp| {
                            if (cp.root == .local_alloc and cp.root.local_alloc == aidx) return true;
                        }
                    }
                }
            }
            if (iv.borrow_parent) |bp| {
                if (sp < stack.len) {
                    stack[sp] = bp;
                    sp += 1;
                }
            }
            for (iv.spill_parents) |sp_inst| {
                if (sp >= stack.len) break;
                stack[sp] = sp_inst;
                sp += 1;
            }
        }
        return false;
    }

    fn reportConflictForBorrow(
        self: *const Checker,
        b: Borrow,
        new_place: Place,
        new_is_mut: bool,
        new_is_slice: bool,
        is_direct_write: bool,
        is_call_arg: bool,
    ) Zcu.SemaError!void {
        const loc = self.currentLoc();
        if (b.place.is_container_slice and new_place.projs.len < b.place.projs.len and new_is_mut) {
            return self.reportAliasConflict(
                "zest.alias.container_mutated",
                "cannot mutate container while an element or slice of its items is borrowed",
                loc,
                b.loc,
            );
        }
        if (is_direct_write and new_place.projs.len < b.place.projs.len and ZestPlace.hasFieldProj(b.place.projs[new_place.projs.len..])) {
            return self.reportAliasConflict(
                "zest.alias.owner_mutated",
                "cannot overwrite owner value while one of its fields is borrowed",
                loc,
                b.loc,
            );
        }
        if (!is_call_arg and b.is_slice and new_is_slice and b.is_mut and new_is_mut) {
            return self.reportAliasConflict(
                "zest.alias.slice_overlap",
                "overlapping mutable slices of the same buffer cannot coexist",
                loc,
                b.loc,
            );
        }
        if (b.is_mut and new_is_mut) {
            return self.reportAliasConflict(
                "zest.alias.mut_mut",
                "cannot hold multiple live mutable borrows to overlapping memory",
                loc,
                b.loc,
            );
        }
        return self.reportAliasConflict(
            "zest.alias.mut_shared",
            "cannot mutably borrow or write while a shared const borrow is still live",
            loc,
            b.loc,
        );
    }

    const OverwriteTarget = struct {
        aidx: u32,
        projs: []const Projection = &.{},
        is_whole: bool = false,

        fn matchesStoredBorrow(self: OverwriteTarget, target_aidx: u32, sb: Borrow) bool {
            if (target_aidx != self.aidx) return false;
            if (self.is_whole) return true;
            return ZestPlace.projsHasPrefix(self.projs, sb.stored_projs);
        }
    };

    fn isInstOnChain(chain: []const Air.Inst.Index, target: Air.Inst.Index) bool {
        for (chain) |inst| {
            if (inst == target) return true;
        }
        return false;
    }

    fn refMentionsAlloc(self: *const Checker, state: *const AnalysisState, ref: Air.Inst.Ref, target_aidx: u32, depth: u8) bool {
        if (depth >= 6) return true;
        if (self.isDerivedFromAllocBorrow(state, ref, target_aidx)) return true;
        for (self.getPlaces(ref)) |p| {
            if (p.root == .local_alloc and p.root.local_alloc == target_aidx) return true;
        }
        const inst = ref.toIndex() orelse return false;
        if (self.alloc_indices.get(inst)) |ca| {
            if (ca == target_aidx) return true;
        }
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        const tag = tags[@backingInt(inst)];
        const data = datas[@backingInt(inst)];
        return switch (tag) {
            .load, .bit_cast, .ptr_cast, .addrspace_cast, .array_to_slice, .slice_ptr, .optional_payload, .unwrap_errunion_payload, .wrap_optional, .wrap_errunion_payload => self.refMentionsAlloc(state, data.ty_op.operand, target_aidx, depth + 1),
            .atomic_load => self.refMentionsAlloc(state, data.atomic_load.ptr, target_aidx, depth + 1),
            .struct_field_ptr_index_0, .struct_field_ptr_index_1, .struct_field_ptr_index_2, .struct_field_ptr_index_3 => self.refMentionsAlloc(state, data.ty_op.operand, target_aidx, depth + 1),
            .struct_field_ptr, .agg_field_val => self.refMentionsAlloc(state, self.air.extraData(Air.StructField, data.ty_pl.payload).data.struct_operand, target_aidx, depth + 1),
            .ptr_elem_ptr, .slice_elem_ptr, .ptr_add, .ptr_sub, .slice => self.refMentionsAlloc(state, self.air.extraData(Air.Bin, data.ty_pl.payload).data.lhs, target_aidx, depth + 1),
            .array_elem_val, .slice_elem_val, .ptr_elem_val => self.refMentionsAlloc(state, data.bin_op.lhs, target_aidx, depth + 1),
            .aggregate_init => blk: {
                const len = @as(usize, @intCast(data.ty_pl.ty.arrayLen(self.zcu)));
                const elems: []const Air.Inst.Ref = @ptrCast(self.air.extra.items[data.ty_pl.payload..][0..len]);
                for (elems) |el| {
                    if (self.refMentionsAlloc(state, el, target_aidx, depth + 1)) break :blk true;
                }
                break :blk false;
            },
            .union_init => self.refMentionsAlloc(state, self.air.extraData(Air.UnionInit, data.ty_pl.payload).data.init, target_aidx, depth + 1),
            else => false,
        };
    }

    fn instBodyIndex(body: []const Air.Inst.Index, target: Air.Inst.Index) ?usize {
        for (body, 0..) |inst, i| {
            if (inst == target) return i;
        }
        return null;
    }

    fn bodyInstMentionsAlloc(self: *const Checker, state: *const AnalysisState, inst: Air.Inst.Index, target_aidx: u32) bool {
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        const tag = tags[@backingInt(inst)];
        const data = datas[@backingInt(inst)];
        return switch (tag) {
            .dbg_stmt, .dbg_var_ptr, .dbg_var_val, .dbg_arg_inline, .dbg_empty_stmt => false,
            .store, .store_safe, .memset, .memset_safe, .memcpy, .memmove => self.refMentionsAlloc(state, data.bin_op.lhs, target_aidx, 0) or
                self.refMentionsAlloc(state, data.bin_op.rhs, target_aidx, 0),
            .atomic_store_unordered, .atomic_store_monotonic, .atomic_store_release, .atomic_store_seq_cst => self.refMentionsAlloc(state, data.bin_op.lhs, target_aidx, 0) or
                self.refMentionsAlloc(state, data.bin_op.rhs, target_aidx, 0),
            .call, .call_always_tail, .call_never_tail, .call_never_inline => blk: {
                const call = self.air.unwrapCall(inst);
                for (call.args) |arg| {
                    if (self.refMentionsAlloc(state, arg, target_aidx, 0)) break :blk true;
                }
                break :blk false;
            },
            .atomic_rmw => self.refMentionsAlloc(state, data.pl_op.operand, target_aidx, 0),
            .cmpxchg_weak, .cmpxchg_strong => blk: {
                const cx = self.air.extraData(Air.Cmpxchg, data.ty_pl.payload).data;
                break :blk self.refMentionsAlloc(state, cx.ptr, target_aidx, 0) or
                    self.refMentionsAlloc(state, cx.expected_value, target_aidx, 0) or
                    self.refMentionsAlloc(state, cx.new_value, target_aidx, 0);
            },
            else => self.refMentionsAlloc(state, inst.toRef(), target_aidx, 0),
        };
    }

    fn getImmediateOverwriteTargetForCall(
        self: *const Checker,
        state: *const AnalysisState,
        call_inst: Air.Inst.Index,
        call_pos: u32,
        earliest_pos: u32,
    ) ?OverwriteTarget {
        var val_ref = call_inst.toRef();
        var val_inst = call_inst;
        var val_pos = call_pos;
        var val_chain: [8]Air.Inst.Index = undefined;
        var val_chain_len: usize = 0;
        var store_inst: Air.Inst.Index = undefined;
        var store_pos: u32 = undefined;

        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);

        var wrap_steps: usize = 0;
        while (true) : (wrap_steps += 1) {
            if (wrap_steps >= 8) return null;
            const vidx = @backingInt(val_inst);
            if (vidx >= self.use_offsets.len - 1) return null;
            const c_start = self.use_offsets[vidx];
            const c_end = self.use_offsets[vidx + 1];
            if (c_end - c_start != 1) return null;
            const next_pos = self.use_positions[c_start];
            if (next_pos <= val_pos or next_pos >= self.pos_to_inst.len) return null;
            const next_inst = self.pos_to_inst[next_pos];
            if (instBodyIndex(self.cur_body, next_inst) == null) return null;
            const next_tag = tags[@backingInt(next_inst)];
            if (next_tag == .store or next_tag == .store_safe) {
                store_inst = next_inst;
                store_pos = next_pos;
                break;
            }
            switch (next_tag) {
                .wrap_optional,
                .wrap_errunion_payload,
                .bit_cast,
                .bit_cast_safe,
                .int_cast,
                .int_cast_safe,
                .float_from_int,
                .int_from_float,
                .int_from_float_safe,
                .trunc,
                .fptrunc,
                .fpext,
                .ptr_cast,
                .addrspace_cast,
                .array_to_slice,
                .error_cast,
                => {
                    if (datas[@backingInt(next_inst)].ty_op.operand != val_ref) return null;
                    if (val_chain_len >= val_chain.len) return null;
                    val_chain[val_chain_len] = next_inst;
                    val_chain_len += 1;
                    val_ref = next_inst.toRef();
                    val_inst = next_inst;
                    val_pos = next_pos;
                },
                else => return null,
            }
        }

        if (earliest_pos >= self.pos_to_inst.len) return null;
        const earliest_inst = self.pos_to_inst[earliest_pos];
        const earliest_bidx = instBodyIndex(self.cur_body, earliest_inst) orelse return null;
        const call_bidx = instBodyIndex(self.cur_body, call_inst) orelse return null;
        const store_bidx = instBodyIndex(self.cur_body, store_inst) orelse return null;
        if (earliest_bidx > call_bidx or call_bidx >= store_bidx) return null;

        const bin_op = datas[@backingInt(store_inst)].bin_op;
        if (bin_op.rhs != val_ref or bin_op.lhs == val_ref) return null;

        var rev_projs: std.ArrayList(Projection) = .empty;
        var chain: [64]Air.Inst.Index = undefined;
        var chain_len: usize = 0;

        var cur_ref = bin_op.lhs;
        var found_aidx: ?u32 = null;
        var steps: usize = 0;
        while (steps < 64) : (steps += 1) {
            const ci = cur_ref.toIndex() orelse return null;
            if (self.alloc_indices.get(ci)) |aidx| {
                found_aidx = aidx;
                break;
            }
            // Every intermediate instruction in lhs chain must have only 1 use (feeding the next link or store)
            const ci_idx = @backingInt(ci);
            if (ci_idx >= self.use_offsets.len - 1) return null;
            if (self.use_offsets[ci_idx + 1] - self.use_offsets[ci_idx] != 1) return null;
            if (chain_len >= chain.len) return null;
            chain[chain_len] = ci;
            chain_len += 1;

            const ctag = tags[ci_idx];
            const cdata = datas[ci_idx];
            switch (ctag) {
                .struct_field_ptr_index_0, .struct_field_ptr_index_1, .struct_field_ptr_index_2, .struct_field_ptr_index_3 => {
                    const fidx: u32 = switch (ctag) {
                        .struct_field_ptr_index_0 => 0,
                        .struct_field_ptr_index_1 => 1,
                        .struct_field_ptr_index_2 => 2,
                        .struct_field_ptr_index_3 => 3,
                        else => unreachable,
                    };
                    rev_projs.append(self.arena, .{ .field = fidx }) catch return null;
                    cur_ref = cdata.ty_op.operand;
                },
                .struct_field_ptr => {
                    const sf = self.air.extraData(Air.StructField, cdata.ty_pl.payload).data;
                    rev_projs.append(self.arena, .{ .field = sf.field_index }) catch return null;
                    cur_ref = sf.struct_operand;
                },
                .ptr_cast, .bit_cast, .addrspace_cast, .optional_payload_ptr, .unwrap_errunion_payload_ptr => {
                    cur_ref = cdata.ty_op.operand;
                },
                else => return null,
            }
        }
        const aidx = found_aidx orelse return null;
        if (aidx >= self.allocs.items.len) return null;
        const alloc_inst = self.allocs.items[aidx].inst;

        const call = self.air.unwrapCall(call_inst);
        for (call.args) |arg| {
            if (self.refMentionsAlloc(state, arg, aidx, 0)) return null;
        }

        // Reject if any control-flow or intervening alloc/alias use occurs between earliest_bidx and store_bidx in cur_body
        for (self.cur_body[earliest_bidx + 1 .. store_bidx]) |mid_inst| {
            switch (tags[@backingInt(mid_inst)]) {
                .cond_br,
                .switch_br,
                .loop,
                .loop_switch_br,
                .br,
                .repeat,
                .switch_dispatch,
                .ret,
                .ret_safe,
                .ret_load,
                .unreach,
                .trap,
                .@"try",
                .try_cold,
                .try_ptr,
                .try_ptr_cold,
                .block,
                .dbg_inline_block,
                => return null,
                else => {},
            }
            if (mid_inst != call_inst and !isInstOnChain(chain[0..chain_len], mid_inst) and !isInstOnChain(val_chain[0..val_chain_len], mid_inst)) {
                if (self.bodyInstMentionsAlloc(state, mid_inst, aidx)) return null;
            }
        }

        const a_idx_raw = @backingInt(alloc_inst);
        if (a_idx_raw < self.use_offsets.len - 1) {
            const a_start = self.use_offsets[a_idx_raw];
            const a_end = self.use_offsets[a_idx_raw + 1];
            for (self.use_positions[a_start..a_end]) |upos| {
                if (upos >= earliest_pos and upos < store_pos) {
                    if (upos >= self.pos_to_inst.len) return null;
                    const u_inst = self.pos_to_inst[upos];
                    if (!isInstOnChain(chain[0..chain_len], u_inst) and !isInstOnChain(val_chain[0..val_chain_len], u_inst)) return null;
                }
            }
        }

        const fwd_projs = self.arena.alloc(Projection, rev_projs.items.len) catch return null;
        for (0..rev_projs.items.len) |i| {
            fwd_projs[i] = rev_projs.items[rev_projs.items.len - 1 - i];
        }
        const out: OverwriteTarget = .{
            .aidx = aidx,
            .projs = fwd_projs,
            .is_whole = fwd_projs.len == 0,
        };

        const ot_place: Place = .{
            .root = .{ .local_alloc = aidx },
            .projs = out.projs,
        };
        for (state.borrows.items) |b| {
            if (b.def_inst) |di| {
                if (isInstOnChain(chain[0..chain_len], di) or isInstOnChain(val_chain[0..val_chain_len], di)) continue;
                if (!self.isLiveInFuture(di, earliest_pos)) continue;
            }
            if (ZestPlace.placesOverlap(b.place, ot_place)) return null;
        }
        for (state.allocs, 0..) |as, other_aidx| {
            if (other_aidx == aidx or other_aidx >= self.allocs.items.len) continue;
            if (!self.allocs.items[other_aidx].has_dbg_name) continue;
            if (!self.isLiveInFuture(self.allocs.items[other_aidx].inst, earliest_pos)) continue;
            for (as.stored_borrows) |sb| {
                if (ZestPlace.placesOverlap(sb.place, ot_place)) return null;
            }
        }

        return out;
    }

    fn checkBorrowConflict(
        self: *const Checker,
        state: *const AnalysisState,
        new_place: Place,
        new_is_mut: bool,
        new_is_slice: bool,
        new_ref: Air.Inst.Ref,
        is_direct_write: bool,
        is_call_arg: bool,
        cur_pos: u32,
        report_errors: bool,
    ) Zcu.SemaError!void {
        return self.checkBorrowConflictEx(
            state,
            new_place,
            new_is_mut,
            new_is_slice,
            new_ref,
            is_direct_write,
            is_call_arg,
            false,
            null,
            null,
            cur_pos,
            report_errors,
        );
    }

    fn checkBorrowConflictWithOverwrite(
        self: *const Checker,
        state: *const AnalysisState,
        new_place: Place,
        new_is_mut: bool,
        new_is_slice: bool,
        new_ref: Air.Inst.Ref,
        is_direct_write: bool,
        is_call_arg: bool,
        overwrite_target: ?OverwriteTarget,
        skip_copy_dest_ref: ?Air.Inst.Ref,
        cur_pos: u32,
        report_errors: bool,
    ) Zcu.SemaError!void {
        return self.checkBorrowConflictEx(
            state,
            new_place,
            new_is_mut,
            new_is_slice,
            new_ref,
            is_direct_write,
            is_call_arg,
            false,
            overwrite_target,
            skip_copy_dest_ref,
            cur_pos,
            report_errors,
        );
    }

    fn isBorrowOrSpillAncestor(
        self: *const Checker,
        b: Borrow,
        di: Air.Inst.Index,
        target_ref: Air.Inst.Ref,
        allow_same_type_spill: bool,
    ) bool {
        if (self.isAncestorBorrow(di, target_ref)) return true;
        if (!allow_same_type_spill) return false;
        const soi = b.spill_origin_inst orelse return false;
        return self.air.instructions.items(.tag)[@backingInt(soi)] != .alloc and
            self.isUnnamedSameTypeCompilerSpillCast(di) and
            self.isAncestorBorrow(soi, target_ref);
    }

    fn shouldSkipActiveBorrow(
        self: *const Checker,
        b: Borrow,
        new_place: Place,
        new_is_mut: bool,
        new_ref: Air.Inst.Ref,
        is_direct_write: bool,
        is_call_arg: bool,
        skip_copy_dest_ref: ?Air.Inst.Ref,
        cur_pos: u32,
    ) bool {
        if (b.def_inst) |di| {
            if (!self.isLiveInFuture(di, cur_pos)) return true;
            const allow_new_spill = !is_direct_write and
                (!new_is_mut or is_call_arg or self.isImmediateArrayToSliceCallArg(cur_pos));
            if (self.isBorrowOrSpillAncestor(b, di, new_ref, allow_new_spill)) return true;
            if (b.spill_origin_inst) |soi| {
                const di_ty = self.air.typeOfIndex(di, &self.zcu.intern_pool);
                if (((!new_is_mut and !is_call_arg and !is_direct_write) or
                    (!self.dbg_val_named_insts.contains(di) and !is_call_arg and !self.ptrTypeForcesReadonly(di_ty))) and
                    self.isReadOnlyBorrowSpill(di, soi) and
                    self.isAncestorBorrow(soi, new_ref))
                {
                    return true;
                }
            }
            if (skip_copy_dest_ref) |dest_ref| {
                if (!new_is_mut and self.isBorrowOrSpillAncestor(b, di, dest_ref, true)) return true;
            }
        } else {
            // NamedDirectBorrow: only allow accesses that go through the named pointer `p` itself,
            // never direct writes to the underlying variable `x` while `p` is still live.
            if (b.named_borrow_name) |bname| {
                if (!self.isNamedDirectBorrowLive(b, cur_pos)) return true;
                if (new_place.root == .local_alloc and b.place.root == .local_alloc and
                    new_place.root.local_alloc == b.place.root.local_alloc and
                    new_place.projs.len == 0 and b.place.projs.len == 0)
                {
                    if (is_direct_write and self.locStartsWithIdent(self.currentLoc(), bname)) return true;
                }
            }
        }
        return false;
    }

    fn checkBorrowConflictEx(
        self: *const Checker,
        state: *const AnalysisState,
        new_place: Place,
        new_is_mut: bool,
        new_is_slice: bool,
        new_ref: Air.Inst.Ref,
        is_direct_write: bool,
        is_call_arg: bool,
        is_two_phase_reserve: bool,
        overwrite_target: ?OverwriteTarget,
        skip_copy_dest_ref: ?Air.Inst.Ref,
        cur_pos: u32,
        report_errors: bool,
    ) Zcu.SemaError!void {
        return self.checkBorrowConflictEx2(
            state,
            new_place,
            new_is_mut,
            new_is_slice,
            new_ref,
            is_direct_write,
            is_call_arg,
            is_two_phase_reserve,
            overwrite_target,
            skip_copy_dest_ref,
            cur_pos,
            report_errors,
            false,
            false,
        );
    }

    fn checkBorrowConflictEx2(
        self: *const Checker,
        state: *const AnalysisState,
        new_place: Place,
        new_is_mut: bool,
        new_is_slice: bool,
        new_ref: Air.Inst.Ref,
        is_direct_write: bool,
        is_call_arg: bool,
        is_two_phase_reserve: bool,
        overwrite_target: ?OverwriteTarget,
        skip_copy_dest_ref: ?Air.Inst.Ref,
        cur_pos: u32,
        report_errors: bool,
        include_mal_aliases: bool,
        is_depth_overflow: bool,
    ) Zcu.SemaError!void {
        if (!report_errors or !self.isAliasCheckActive()) return;

        const new_effective_mut = if (is_two_phase_reserve) false else new_is_mut;

        // Check active SSA & NamedDirect borrows (direct overlaps first, then nested stored_borrows)
        for (state.borrows.items) |b| {
            if (!include_mal_aliases and b.is_mal_alias) continue;
            if (self.shouldSkipActiveBorrow(b, new_place, new_is_mut, new_ref, is_direct_write, is_call_arg, skip_copy_dest_ref, cur_pos)) continue;
            const b_effective_mut = if (b.is_two_phase) false else b.is_mut;
            if (is_depth_overflow and (b_effective_mut or new_effective_mut)) {
                return self.reportConflictForBorrow(b, new_place, new_is_mut, new_is_slice and !is_two_phase_reserve, is_direct_write, is_call_arg);
            }
            if (!ZestPlace.placesOverlapEx(b.place, b_effective_mut, new_place, new_effective_mut)) continue;
            if (!b_effective_mut and !new_effective_mut) continue;
            return self.reportConflictForBorrow(b, new_place, new_is_mut, new_is_slice and !is_two_phase_reserve, is_direct_write, is_call_arg);
        }

        for (state.borrows.items) |b| {
            if (!include_mal_aliases and b.is_mal_alias) continue;
            if (self.shouldSkipActiveBorrow(b, new_place, new_is_mut, new_ref, is_direct_write, is_call_arg, skip_copy_dest_ref, cur_pos)) continue;
            const b_effective_mut = if (b.is_two_phase) false else b.is_mut;
            if (ZestPlace.placesOverlapEx(b.place, b_effective_mut, new_place, new_effective_mut)) continue;
            if (b.place.root == .local_alloc) {
                const inner_aidx = b.place.root.local_alloc;
                if (inner_aidx < state.allocs.len and inner_aidx < self.allocs.items.len and
                    state.allocs[inner_aidx].stored_borrows.len > 0)
                {
                    var visited: std.ArrayList(VisitedAlloc) = .empty;
                    const outer_ro = if (b.is_two_phase) true else ZestPlace.borrowForcesReadonly(self.air, self.zcu, b);
                    if (try self.checkStoredBorrowConflictRec(
                        state,
                        inner_aidx,
                        b.place,
                        outer_ro,
                        new_place,
                        new_is_mut,
                        new_is_slice,
                        is_direct_write,
                        is_call_arg,
                        is_two_phase_reserve,
                        new_effective_mut,
                        !ZestPlace.placeHasSoaColumn(b.place),
                        overwrite_target,
                        null,
                        0,
                        &visited,
                    )) return;
                }
            }
        }

        // Check stored borrows in live named pointer variables (`var p: *T = &x;`)
        for (state.allocs, 0..) |as, aidx| {
            if (as.stored_borrows.len == 0) continue;
            if (aidx >= self.allocs.items.len) continue;
            if (!self.allocs.items[aidx].has_dbg_name) continue;
            if (!self.isLiveInFuture(self.allocs.items[aidx].inst, cur_pos)) continue;
            if (self.isDerivedFromAllocBorrow(state, new_ref, @intCast(aidx))) continue;

            const rec_skip_dest: ?Air.Inst.Ref = if (!new_is_mut) skip_copy_dest_ref else null;
            var visited: std.ArrayList(VisitedAlloc) = .empty;
            if (try self.checkStoredBorrowConflictRec(
                state,
                @intCast(aidx),
                null,
                false,
                new_place,
                new_is_mut,
                new_is_slice,
                is_direct_write,
                is_call_arg,
                is_two_phase_reserve,
                new_effective_mut,
                include_mal_aliases,
                overwrite_target,
                rec_skip_dest,
                0,
                &visited,
            )) return;
        }
    }

    fn skipCopyDestMatchesStoredBorrow(
        self: *const Checker,
        target_aidx: u32,
        sb: Borrow,
        dest_ref: Air.Inst.Ref,
    ) bool {
        if (sb.is_opaque_composite) return false;
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);
        var cur_ref = dest_ref;
        var ptr_ref: ?Air.Inst.Ref = null;
        var depth: u8 = 0;
        while (depth < 16) : (depth += 1) {
            const cur_inst = cur_ref.toIndex() orelse return false;
            const idx = @backingInt(cur_inst);
            switch (tags[idx]) {
                .load => {
                    ptr_ref = datas[idx].ty_op.operand;
                    break;
                },
                .atomic_load => {
                    ptr_ref = datas[idx].atomic_load.ptr;
                    break;
                },
                .slice, .ptr_add, .ptr_sub => {
                    cur_ref = self.air.extraData(Air.Bin, datas[idx].ty_pl.payload).data.lhs;
                },
                .bit_cast,
                .ptr_cast,
                .addrspace_cast,
                .array_to_slice,
                .slice_ptr,
                .optional_payload,
                .optional_payload_ptr,
                .unwrap_errunion_payload,
                .unwrap_errunion_payload_ptr,
                => {
                    cur_ref = datas[idx].ty_op.operand;
                },
                else => return false,
            }
        }
        const resolved_ptr = ptr_ref orelse return false;
        const dest_places = self.getPlaces(resolved_ptr);
        if (dest_places.len != 1) return false;
        const pp = dest_places[0];
        if (pp.root != .local_alloc or pp.root.local_alloc != target_aidx) return false;
        if (!ZestPlace.isExactStoredProjs(pp.projs)) return false;
        return ZestPlace.storedProjsEql(pp.projs, sb.stored_projs);
    }

    fn checkStoredBorrowConflictRec(
        self: *const Checker,
        state: *const AnalysisState,
        target_aidx: u32,
        filter_place: ?Place,
        outer_force_readonly: bool,
        new_place: Place,
        new_is_mut: bool,
        new_is_slice: bool,
        is_direct_write: bool,
        is_call_arg: bool,
        is_two_phase_reserve: bool,
        new_effective_mut: bool,
        include_mal_aliases: bool,
        overwrite_target: ?OverwriteTarget,
        skip_copy_dest_ref: ?Air.Inst.Ref,
        depth: u8,
        visited: *std.ArrayList(VisitedAlloc),
    ) Zcu.SemaError!bool {
        if (target_aidx >= state.allocs.len or target_aidx >= self.allocs.items.len) return false;
        if (depth >= 64) {
            if (outer_force_readonly and !new_effective_mut) return false;
            const err_code = if (!outer_force_readonly and new_effective_mut)
                "zest.alias.mut_mut"
            else
                "zest.alias.mut_shared";
            try self.reportAliasConflict(
                err_code,
                "pointer indirection depth exceeded analysis limit; failing closed",
                self.currentLoc(),
                filter_place_loc: {
                    for (state.allocs[target_aidx].stored_borrows) |sb| break :filter_place_loc sb.loc;
                    break :filter_place_loc null;
                },
            );
            return true;
        }
        if (!(try ZestPlace.markVisitedAlloc(self.arena, visited, target_aidx, filter_place, outer_force_readonly, false))) return false;

        for (state.allocs[target_aidx].stored_borrows) |sb| {
            if (depth == 0) {
                if (!include_mal_aliases and sb.is_mal_alias) continue;
                if (overwrite_target) |ot| {
                    if (ot.matchesStoredBorrow(target_aidx, sb)) continue;
                }
                if (skip_copy_dest_ref) |dest_ref| {
                    if (self.skipCopyDestMatchesStoredBorrow(target_aidx, sb, dest_ref)) continue;
                }
            }
            if (filter_place) |fp| {
                if (!ZestPlace.matchStoredProjs(sb.stored_projs, fp.projs, sb.is_opaque_composite, true).matched) {
                    continue;
                }
            }
            const sb_effective_mut = if (outer_force_readonly or sb.is_two_phase) false else sb.is_mut;
            if (ZestPlace.placesOverlapEx(sb.place, sb_effective_mut, new_place, new_effective_mut)) {
                if (sb_effective_mut or new_effective_mut) {
                    var reported = sb;
                    if (outer_force_readonly) reported.is_mut = false;
                    try self.reportConflictForBorrow(reported, new_place, new_is_mut, new_is_slice and !is_two_phase_reserve, is_direct_write, is_call_arg);
                    return true;
                }
            } else if (sb.place.root == .local_alloc) {
                const inner_aidx = sb.place.root.local_alloc;
                if (inner_aidx < state.allocs.len and inner_aidx < self.allocs.items.len and
                    state.allocs[inner_aidx].stored_borrows.len > 0)
                {
                    const sb_force_readonly = ZestPlace.storedBorrowForcesReadonly(self.air, self.zcu, sb);
                    if (try self.checkStoredBorrowConflictRec(
                        state,
                        inner_aidx,
                        sb.place,
                        outer_force_readonly or sb_force_readonly,
                        new_place,
                        new_is_mut,
                        new_is_slice,
                        is_direct_write,
                        is_call_arg,
                        is_two_phase_reserve,
                        new_effective_mut,
                        true,
                        null,
                        null,
                        depth + 1,
                        visited,
                    )) return true;
                }
            }
        }
        return false;
    }

    fn checkReadStoredBorrowConflictRec(
        self: *const Checker,
        state: *const AnalysisState,
        target_aidx: u32,
        filter_place: ?Place,
        outer_force_readonly: bool,
        read_place: Place,
        include_mal_aliases: bool,
        overwrite_target: ?OverwriteTarget,
        depth: u8,
        visited: *std.ArrayList(VisitedAlloc),
    ) Zcu.SemaError!bool {
        if (target_aidx >= state.allocs.len or target_aidx >= self.allocs.items.len) return false;
        if (depth >= 64) {
            if (outer_force_readonly) return false;
            try self.reportAliasConflict(
                "zest.alias.mut_shared",
                "pointer indirection depth exceeded analysis limit; failing closed",
                self.currentLoc(),
                filter_place_loc: {
                    for (state.allocs[target_aidx].stored_borrows) |sb| break :filter_place_loc sb.loc;
                    break :filter_place_loc null;
                },
            );
            return true;
        }
        if (!(try ZestPlace.markVisitedAlloc(self.arena, visited, target_aidx, filter_place, outer_force_readonly, false))) return false;

        for (state.allocs[target_aidx].stored_borrows) |sb| {
            if (depth == 0) {
                if (!include_mal_aliases and sb.is_mal_alias) continue;
                if (overwrite_target) |ot| {
                    if (ot.matchesStoredBorrow(target_aidx, sb)) continue;
                }
            }
            if (filter_place) |fp| {
                if (!ZestPlace.matchStoredProjs(sb.stored_projs, fp.projs, sb.is_opaque_composite, true).matched) {
                    continue;
                }
            }
            const sb_effective_mut = if (outer_force_readonly or sb.is_two_phase) false else sb.is_mut;
            if (ZestPlace.placesOverlapEx(sb.place, sb_effective_mut, read_place, false)) {
                if (sb_effective_mut) {
                    try self.reportAliasConflict(
                        "zest.alias.mut_shared",
                        "cannot read value while it is mutably borrowed",
                        self.currentLoc(),
                        sb.loc,
                    );
                    return true;
                }
            } else if (sb.place.root == .local_alloc) {
                const inner_aidx = sb.place.root.local_alloc;
                if (inner_aidx < state.allocs.len and inner_aidx < self.allocs.items.len and
                    state.allocs[inner_aidx].stored_borrows.len > 0)
                {
                    const sb_force_readonly = ZestPlace.storedBorrowForcesReadonly(self.air, self.zcu, sb);
                    if (try self.checkReadStoredBorrowConflictRec(
                        state,
                        inner_aidx,
                        sb.place,
                        outer_force_readonly or sb_force_readonly,
                        read_place,
                        true,
                        null,
                        depth + 1,
                        visited,
                    )) return true;
                }
            }
        }
        return false;
    }

    fn checkReadConflict(
        self: *const Checker,
        state: *AnalysisState,
        ref_for_ancestry: Air.Inst.Ref,
        read_place: Place,
        cur_pos: u32,
        report_errors: bool,
    ) Zcu.SemaError!void {
        return self.checkReadConflictWithOverwrite(state, ref_for_ancestry, read_place, null, cur_pos, report_errors);
    }

    fn checkReadConflictWithOverwrite(
        self: *const Checker,
        state: *AnalysisState,
        ref_for_ancestry: Air.Inst.Ref,
        read_place: Place,
        overwrite_target: ?OverwriteTarget,
        cur_pos: u32,
        report_errors: bool,
    ) Zcu.SemaError!void {
        if (!report_errors or !self.isAliasCheckActive()) return;
        if (read_place.root == .local_alloc and read_place.root.local_alloc < self.allocs.items.len and
            !self.allocs.items[read_place.root.local_alloc].has_dbg_name)
        {
            return;
        }

        self.pruneDeadBorrows(state, cur_pos);
        for (state.borrows.items) |*b| {
            if (b.is_two_phase) continue;
            if (b.def_inst) |di| {
                if (!self.isLiveInFuture(di, cur_pos)) continue;
                if (self.isAncestorBorrow(di, ref_for_ancestry)) continue;
                if (b.spill_origin_inst) |soi| {
                    if (!b.is_mut or self.isReadOnlyBorrowSpill(di, soi)) {
                        if (self.isAncestorBorrow(soi, ref_for_ancestry)) continue;
                    }
                }
            } else if (read_place.root == .local_alloc and b.place.root == .local_alloc and
                read_place.root.local_alloc == b.place.root.local_alloc and
                b.place.projs.len == 0 and read_place.projs.len == 0)
            {
                if (b.named_borrow_name) |bname| {
                    if (self.locStartsWithIdent(self.currentLoc(), bname)) {
                        b.has_been_used = true;
                        continue;
                    }
                }
            }
            if (ZestPlace.placesOverlapEx(b.place, b.is_mut, read_place, false)) {
                if (b.is_mut) {
                    return self.reportAliasConflict(
                        "zest.alias.mut_shared",
                        "cannot read value while it is mutably borrowed",
                        self.currentLoc(),
                        b.loc,
                    );
                }
            } else if (b.place.root == .local_alloc) {
                const inner_aidx = b.place.root.local_alloc;
                if (inner_aidx < state.allocs.len and inner_aidx < self.allocs.items.len and
                    state.allocs[inner_aidx].stored_borrows.len > 0)
                {
                    var visited: std.ArrayList(VisitedAlloc) = .empty;
                    if (try self.checkReadStoredBorrowConflictRec(
                        state,
                        inner_aidx,
                        b.place,
                        ZestPlace.borrowForcesReadonly(self.air, self.zcu, b.*),
                        read_place,
                        !ZestPlace.placeHasSoaColumn(b.place),
                        overwrite_target,
                        0,
                        &visited,
                    )) return;
                }
            }
        }

        for (state.allocs, 0..) |as, aidx| {
            if (as.stored_borrows.len == 0) continue;
            if (aidx >= self.allocs.items.len) continue;
            if (!self.allocs.items[aidx].has_dbg_name) continue;
            if (!self.isLiveInFuture(self.allocs.items[aidx].inst, cur_pos)) continue;
            if (self.isDerivedFromAllocBorrow(state, ref_for_ancestry, @intCast(aidx))) continue;

            var visited: std.ArrayList(VisitedAlloc) = .empty;
            if (try self.checkReadStoredBorrowConflictRec(
                state,
                @intCast(aidx),
                null,
                false,
                read_place,
                false,
                overwrite_target,
                0,
                &visited,
            )) return;
        }
    }

    const CallArgPlace = struct {
        place: Place,
        is_mut: bool,
        is_slice: bool,
        ref: Air.Inst.Ref,
        arg_pos: u16 = 0,
        chunk_root: ?Air.Inst.Index = null,
        chunk_idx: u16 = 0,
        is_inner_borrow: bool = false,
        can_interior_mut: bool = false,
        is_mal_alias: bool = false,
        is_depth_overflow: bool = false,
    };

    fn collectAllocInnerBorrows(
        self: *const Checker,
        state: *const AnalysisState,
        start_aidx: u32,
        filter_place: ?Place,
        ref: Air.Inst.Ref,
        arg_pos: u16,
        include_opaque_slice: bool,
        force_readonly: bool,
        preserve_inner_slice: bool,
        out: *std.ArrayList(CallArgPlace),
        depth: u8,
        visited: *std.ArrayList(VisitedAlloc),
    ) Allocator.Error!void {
        if (start_aidx >= state.allocs.len) return;
        if (depth >= 64) {
            const as = state.allocs[start_aidx];
            if (as.stored_borrows.len > 0 or as.stored_opaque_field_places.len > 0 or as.stored_split_pairs.len > 0) {
                try out.append(self.arena, .{
                    .place = .{ .root = .{ .local_alloc = start_aidx } },
                    .is_mut = !force_readonly,
                    .is_slice = preserve_inner_slice,
                    .ref = ref,
                    .arg_pos = arg_pos,
                    .is_inner_borrow = true,
                    .is_depth_overflow = true,
                });
            }
            return;
        }
        if (!(try ZestPlace.markVisitedAlloc(self.arena, visited, start_aidx, filter_place, force_readonly, preserve_inner_slice))) return;

        const direct_places = self.getPlaces(ref);
        for (state.allocs[start_aidx].stored_borrows) |sb| {
            if (ZestPlace.isUnadornedOwnedCallBuf(sb.place) and !sb.is_mal_alias) continue;
            if (filter_place) |fp| {
                if (!ZestPlace.matchStoredProjs(sb.stored_projs, fp.projs, sb.is_opaque_composite, true).matched) {
                    continue;
                }
            }
            const eff_mut = if (force_readonly) false else sb.is_mut;
            const inner_can_mut = !force_readonly and !eff_mut and !sb.is_opaque_composite and !ZestPlace.storedBorrowForcesReadonly(self.air, self.zcu, sb);
            var already_in_direct = false;
            for (direct_places) |dp| {
                if (ZestPlace.placeEql(dp, sb.place)) {
                    already_in_direct = true;
                    break;
                }
            }
            if (!already_in_direct) {
                try out.append(self.arena, .{
                    .place = sb.place,
                    .is_mut = eff_mut,
                    .is_slice = if (sb.is_opaque_composite or preserve_inner_slice) sb.is_slice else false,
                    .ref = ref,
                    .arg_pos = arg_pos,
                    .is_inner_borrow = true,
                    .can_interior_mut = inner_can_mut,
                    .is_mal_alias = sb.is_mal_alias,
                });
            }
            // Synthetic `is_mal_alias` entries point back to the source MultiArrayList value itself
            // rather than a stored pointer target; its transitive borrows are already copied/loaded.
            if (sb.place.root == .local_alloc and !sb.is_mal_alias) {
                const next_ro = force_readonly or ZestPlace.storedBorrowForcesReadonly(self.air, self.zcu, sb);
                try self.collectAllocInnerBorrows(
                    state,
                    sb.place.root.local_alloc,
                    sb.place,
                    ref,
                    arg_pos,
                    false,
                    next_ro,
                    preserve_inner_slice,
                    out,
                    depth + 1,
                    visited,
                );
            }
        }
        if (include_opaque_slice and (filter_place == null or !ZestPlace.hasFieldProj(filter_place.?.projs))) {
            for (state.allocs[start_aidx].stored_opaque_field_places) |op| {
                if (ZestPlace.isUnadornedOwnedCallBuf(op.place)) continue;
                const want_mut = !force_readonly and op.is_mut;
                var already_emitted = false;
                for (state.allocs[start_aidx].stored_borrows) |sb| {
                    if (sb.is_opaque_composite and ZestPlace.placeEql(sb.place, op.place)) {
                        if (filter_place) |fp| {
                            if (!ZestPlace.matchStoredProjs(sb.stored_projs, fp.projs, true, true).matched) continue;
                        }
                        if (sb.is_mut or !want_mut) {
                            already_emitted = true;
                            break;
                        }
                    }
                }
                if (!already_emitted) {
                    for (out.items) |*existing| {
                        if (existing.arg_pos == arg_pos and existing.ref == ref and ZestPlace.placeEql(existing.place, op.place)) {
                            if (want_mut and !existing.is_mut) existing.is_mut = true;
                            existing.is_slice = true;
                            already_emitted = true;
                            break;
                        }
                    }
                }
                if (already_emitted) continue;
                try out.append(self.arena, .{
                    .place = op.place,
                    .is_mut = want_mut,
                    .is_slice = true,
                    .ref = ref,
                    .arg_pos = arg_pos,
                    .is_inner_borrow = true,
                });
            }
        }
    }

    fn collectCallArgPlaces(
        self: *const Checker,
        state: *const AnalysisState,
        ref: Air.Inst.Ref,
        ty: Type,
        out: *std.ArrayList(CallArgPlace),
        depth: u8,
        arg_pos: u16,
    ) Allocator.Error!void {
        if (depth >= 64) {
            if (typeCanContainPtrOrSlice(ty, self.zcu)) {
                const can_mut = typeCanContainMutablePtrOrSlice(ty, self.zcu);
                try out.append(self.arena, .{
                    .place = .{ .root = .{ .call_buf = ref.toIndex() orelse @enumFromInt(0) } },
                    .is_mut = can_mut,
                    .is_slice = false,
                    .ref = ref,
                    .arg_pos = arg_pos,
                    .can_interior_mut = can_mut,
                    .is_depth_overflow = true,
                });
            }
            return;
        }
        const unwrapped_ty = unwrapOptAndErr(ty, self.zcu);
        if (isTypedPtrOrSlice(unwrapped_ty, self.zcu)) {
            const ptr_is_mut = isMutablePtrOrSlice(unwrapped_ty, self.zcu);
            const ptr_is_slice = unwrapped_ty.isSlice(self.zcu);
            const is_ptr_to_val = !ptr_is_slice and unwrapped_ty.zigTypeTag(self.zcu) == .pointer;
            const elem_ty = unwrapOptAndErr(unwrapped_ty.childType(self.zcu), self.zcu);
            const is_mal_slice_ptr = is_ptr_to_val and unwrapped_ty.ptrSize(self.zcu) == .one and
                (isMultiArrayListSliceStruct(elem_ty, self.zcu) or isMultiArrayListStruct(elem_ty, self.zcu) or isArrayListStruct(elem_ty, self.zcu));
            const can_interior_mut = !ptr_is_mut and typeCanContainMutablePtrOrSlice(elem_ty, self.zcu);
            const force_readonly = !ptr_is_mut and !can_interior_mut;
            var visited: std.ArrayList(VisitedAlloc) = .empty;
            if (ref.toIndex()) |ri| {
                const iv = self.getInstVal(ri);
                if (is_ptr_to_val and (typeCanContainPtrOrSlice(elem_ty, self.zcu) or is_mal_slice_ptr)) {
                    if (iv.alloc_borrow_src) |src_aidx| {
                        try self.collectAllocInnerBorrows(
                            state,
                            src_aidx,
                            null,
                            ref,
                            arg_pos,
                            is_mal_slice_ptr,
                            force_readonly,
                            false,
                            out,
                            0,
                            &visited,
                        );
                    }
                    for (iv.alloc_borrow_srcs) |src_aidx| {
                        try self.collectAllocInnerBorrows(
                            state,
                            src_aidx,
                            null,
                            ref,
                            arg_pos,
                            is_mal_slice_ptr,
                            force_readonly,
                            false,
                            out,
                            0,
                            &visited,
                        );
                    }
                }
                for (iv.field_borrows) |fb| {
                    const eff_mut = if (force_readonly) false else fb.is_mut;
                    try out.append(self.arena, .{
                        .place = fb.place,
                        .is_mut = eff_mut,
                        .is_slice = fb.is_slice,
                        .ref = ref,
                        .arg_pos = arg_pos,
                        .is_inner_borrow = true,
                        .can_interior_mut = !force_readonly and !eff_mut and !fb.is_opaque_composite and !ZestPlace.storedBorrowForcesReadonly(self.air, self.zcu, fb),
                        .is_mal_alias = fb.is_mal_alias,
                    });
                    if (fb.place.root == .local_alloc and !fb.is_mal_alias) {
                        const next_ro = force_readonly or ZestPlace.storedBorrowForcesReadonly(self.air, self.zcu, fb);
                        try self.collectAllocInnerBorrows(
                            state,
                            fb.place.root.local_alloc,
                            fb.place,
                            ref,
                            arg_pos,
                            false,
                            next_ro,
                            ptr_is_slice,
                            out,
                            0,
                            &visited,
                        );
                    }
                }
            }
            for (self.getPlaces(ref)) |p| {
                try out.append(self.arena, .{
                    .place = p,
                    .is_mut = ptr_is_mut,
                    .is_slice = ptr_is_slice or ZestPlace.hasTrailingRange(p),
                    .ref = ref,
                    .arg_pos = arg_pos,
                    .can_interior_mut = can_interior_mut,
                });
                if ((is_ptr_to_val or ptr_is_slice) and p.root == .local_alloc) {
                    try self.collectAllocInnerBorrows(
                        state,
                        p.root.local_alloc,
                        p,
                        ref,
                        arg_pos,
                        is_mal_slice_ptr,
                        force_readonly,
                        ptr_is_slice,
                        out,
                        0,
                        &visited,
                    );
                }
            }
            return;
        }
        if (ZestCommon.isOutSliceStructType(ty, self.zcu, .{})) {
            const out_ps = try self.mergeOpaqueAsPlaces(self.getPlaces(ref), self.getOpaqueFieldPlaces(ref));
            if (out_ps.len > 0) {
                for (out_ps) |p| {
                    try out.append(self.arena, .{
                        .place = p,
                        .is_mut = true,
                        .is_slice = true,
                        .ref = ref,
                        .arg_pos = arg_pos,
                    });
                }
                return;
            }
        }
        const inst = ref.toIndex() orelse return;
        const iv = self.getInstVal(inst);
        var handled_direct = false;
        if (iv.split_pair) |sp| {
            handled_direct = true;
            for (sp.left) |lp| {
                try out.append(self.arena, .{
                    .place = lp,
                    .is_mut = sp.is_mut,
                    .is_slice = true,
                    .ref = ref,
                    .arg_pos = arg_pos,
                });
            }
            for (sp.right) |rp| {
                try out.append(self.arena, .{
                    .place = rp,
                    .is_mut = sp.is_mut,
                    .is_slice = true,
                    .ref = ref,
                    .arg_pos = arg_pos,
                });
            }
        }
        if (iv.opaque_field_places.len > 0) {
            handled_direct = true;
            const is_readonly_mal = self.readonly_mal_insts.contains(inst);
            const has_mut = !is_readonly_mal and typeCanContainMutablePtrOrSlice(ty, self.zcu);
            const is_shallow_cont = isMultiArrayListStruct(ty, self.zcu) or isArrayListStruct(ty, self.zcu);
            for (iv.opaque_field_places) |op| {
                try out.append(self.arena, .{
                    .place = op.place,
                    .is_mut = has_mut and op.is_mut,
                    .is_slice = true,
                    .ref = ref,
                    .arg_pos = arg_pos,
                    .is_mal_alias = is_shallow_cont,
                });
            }
        }
        if (iv.nested_split_pairs.len > 0) {
            handled_direct = true;
            for (iv.nested_split_pairs) |nssp| {
                for (nssp.pair.left) |lp| {
                    try out.append(self.arena, .{
                        .place = lp,
                        .is_mut = nssp.pair.is_mut,
                        .is_slice = true,
                        .ref = ref,
                        .arg_pos = arg_pos,
                    });
                }
                for (nssp.pair.right) |rp| {
                    try out.append(self.arena, .{
                        .place = rp,
                        .is_mut = nssp.pair.is_mut,
                        .is_slice = true,
                        .ref = ref,
                        .arg_pos = arg_pos,
                    });
                }
            }
        }
        if (iv.field_borrows.len > 0) {
            handled_direct = true;
            var visited: std.ArrayList(VisitedAlloc) = .empty;
            for (iv.field_borrows) |fb| {
                try out.append(self.arena, .{
                    .place = fb.place,
                    .is_mut = fb.is_mut,
                    .is_slice = fb.is_slice,
                    .ref = ref,
                    .arg_pos = arg_pos,
                    .is_mal_alias = fb.is_mal_alias,
                });
                // Do not re-enter the loaded alloc for synthetic MultiArrayList value-copy aliases,
                // whose enclosing borrows are already collected into `ofp` / `fbs` during `.load`.
                if (fb.place.root == .local_alloc and !fb.is_mal_alias) {
                    try self.collectAllocInnerBorrows(
                        state,
                        fb.place.root.local_alloc,
                        fb.place,
                        ref,
                        arg_pos,
                        false,
                        ZestPlace.storedBorrowForcesReadonly(self.air, self.zcu, fb),
                        true,
                        out,
                        0,
                        &visited,
                    );
                }
            }
        }
        if (iv.agg_elems.len > 0) {
            const elems = iv.agg_elems;
            const ip = &self.zcu.intern_pool;
            const raw_arity = self.aggTypeArity(ty, elems.len);
            const arity: usize = if (raw_arity > 0 and elems.len % raw_arity == 0) raw_arity else elems.len;
            const is_multi_chunk = arity > 0 and elems.len > arity and elems.len % arity == 0;
            for (elems, 0..) |elem, ei| {
                const start_idx = out.items.len;
                try self.collectCallArgPlaces(state, elem, self.air.typeOf(elem, ip), out, depth + 1, arg_pos);
                if (is_multi_chunk) {
                    const cidx: u16 = @intCast(ei / arity + 1);
                    for (out.items[start_idx..]) |*cap| {
                        if (cap.chunk_root == null) {
                            cap.chunk_root = inst;
                            cap.chunk_idx = cidx;
                        }
                    }
                }
            }
            return;
        }
        if (handled_direct) return;
        if (typeCanContainPtrOrSlice(ty, self.zcu)) {
            if (iv.places.len > 0) {
                const can_mut = typeCanContainMutablePtrOrSlice(ty, self.zcu);
                for (iv.places) |p| {
                    try out.append(self.arena, .{
                        .place = p,
                        .is_mut = can_mut,
                        .is_slice = false,
                        .ref = ref,
                        .arg_pos = arg_pos,
                        .can_interior_mut = can_mut,
                    });
                }
            }
            var visited: std.ArrayList(VisitedAlloc) = .empty;
            if (iv.alloc_borrow_src) |src_aidx| {
                if (src_aidx < state.allocs.len) {
                    try self.collectAllocInnerBorrows(
                        state,
                        src_aidx,
                        null,
                        ref,
                        arg_pos,
                        true,
                        !typeCanContainMutablePtrOrSlice(ty, self.zcu),
                        true,
                        out,
                        0,
                        &visited,
                    );
                }
            }
            for (iv.alloc_borrow_srcs) |src_aidx| {
                if (src_aidx < state.allocs.len) {
                    try self.collectAllocInnerBorrows(
                        state,
                        src_aidx,
                        null,
                        ref,
                        arg_pos,
                        true,
                        !typeCanContainMutablePtrOrSlice(ty, self.zcu),
                        true,
                        out,
                        0,
                        &visited,
                    );
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Forward Flow-Sensitive Analysis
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

        const max_iters: usize = 8;
        var iter: usize = 0;
        while (iter < max_iters) : (iter += 1) {
            self.cur_split_epoch = saved_epoch *% 4 +% (if (iter == 0) @as(u64, 1) else 2);
            try self.restoreBlockJoins(saved_joins, true);
            self.cur_dbg = saved_dbg;
            try self.loop_repeats.put(self.arena, loop_inst, null);

            var iter_state = try self.cloneState(&header_state);
            _ = try self.analyzeBody(body, &iter_state, false);

            const repeat_opt = self.loop_repeats.fetchRemove(loop_inst).?.value;
            if (repeat_opt) |repeat_state| {
                if (!(try ZestPlace.joinStateInto(self.arena, &header_state, &repeat_state))) break;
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

    fn currentScopeInst(self: *const Checker) ?Air.Inst.Index {
        var i: usize = self.scope_stack.items.len;
        while (i > 0) {
            i -= 1;
            if (self.scope_stack.items[i].inst) |inst| return inst;
        }
        return null;
    }

    fn appendSplitSideBorrows(
        self: *Checker,
        out: *std.ArrayList(Borrow),
        places: []const Place,
        is_mut: bool,
        parent_inst: ?Air.Inst.Index,
        base_projs: []const Projection,
        side_idx: u32,
    ) Allocator.Error!void {
        const side_projs = try self.appendProj(base_projs, .{ .field = side_idx });
        for (places) |p| {
            try out.append(self.arena, .{
                .def_inst = null,
                .parent_inst = parent_inst,
                .place = p,
                .is_mut = is_mut,
                .is_slice = true,
                .scope_inst = null,
                .has_been_used = true,
                .loc = self.currentLoc(),
                .stored_projs = side_projs,
            });
        }
    }

    fn isWholeAllocPlace(self: *const Checker, aidx: u32, p: Place) bool {
        if (p.root != .local_alloc or p.root.local_alloc != aidx) return false;
        if (p.projs.len == 0) return true;
        if (p.projs.len > 1) return false;
        const sr = switch (p.projs[0]) {
            .subslice, .elem_subarray => |r| r,
            else => return false,
        };
        if (aidx >= self.allocs.items.len) return false;
        const alloc_ptr_ty = self.air.typeOfIndex(self.allocs.items[aidx].inst, &self.zcu.intern_pool);
        if (isPoisonOrNone(alloc_ptr_ty) or alloc_ptr_ty.zigTypeTag(self.zcu) != .pointer) return false;
        const child = unwrapOptAndErr(alloc_ptr_ty.childType(self.zcu), self.zcu);
        if (child.zigTypeTag(self.zcu) != .array and child.zigTypeTag(self.zcu) != .vector) return false;
        return sr.start != null and sr.end != null and sr.start.? == 0 and sr.end.? == child.arrayLen(self.zcu);
    }

    fn allocChildType(self: *const Checker, aidx: u32) ?Type {
        if (aidx >= self.allocs.items.len) return null;
        const alloc_ptr_ty = self.air.typeOfIndex(self.allocs.items[aidx].inst, &self.zcu.intern_pool);
        if (isPoisonOrNone(alloc_ptr_ty) or alloc_ptr_ty.zigTypeTag(self.zcu) != .pointer) return null;
        return alloc_ptr_ty.childType(self.zcu);
    }

    fn propagateMemcpyAllocState(
        self: *Checker,
        state: *AnalysisState,
        src_aidx: u32,
        src_state: AllocState,
        sp: Place,
        dst_aidx: u32,
        dp: Place,
        replace_whole: bool,
    ) Allocator.Error!void {
        const src_whole = self.isWholeAllocPlace(src_aidx, sp);
        const dst_whole = self.isWholeAllocPlace(dst_aidx, dp);

        if (src_whole and dst_whole) {
            if (replace_whole and dst_aidx != src_aidx) {
                state.allocs[dst_aidx].stored_places = src_state.stored_places;
                state.allocs[dst_aidx].stored_field_places = src_state.stored_field_places;
                state.allocs[dst_aidx].stored_opaque_field_places = src_state.stored_opaque_field_places;
                state.allocs[dst_aidx].stored_split_pairs = src_state.stored_split_pairs;
                state.allocs[dst_aidx].stored_borrows = src_state.stored_borrows;
                state.allocs[dst_aidx].out_slice_paths = src_state.out_slice_paths;
            } else {
                state.allocs[dst_aidx].stored_places = try self.mergePlaceLists(state.allocs[dst_aidx].stored_places, src_state.stored_places);
                state.allocs[dst_aidx].stored_field_places = try ZestPlace.mergeStoredFieldPlaces(self.arena, state.allocs[dst_aidx].stored_field_places, src_state.stored_field_places);
                state.allocs[dst_aidx].stored_opaque_field_places = try self.mergeOpaquePlaceLists(state.allocs[dst_aidx].stored_opaque_field_places, src_state.stored_opaque_field_places);
                const m_ssp = try self.mergeStoredSplitPairs(state.allocs[dst_aidx].stored_split_pairs, src_state.stored_split_pairs);
                state.allocs[dst_aidx].stored_split_pairs = m_ssp.items;
                state.allocs[dst_aidx].stored_borrows = try self.mergeBorrowLists(state.allocs[dst_aidx].stored_borrows, src_state.stored_borrows);
                state.allocs[dst_aidx].out_slice_paths = try self.mergeOutSlicePaths(state.allocs[dst_aidx].out_slice_paths, src_state.out_slice_paths);
            }
            if (self.allocChildType(src_aidx)) |src_ty| {
                if (typeContainsMultiArrayList(src_ty, self.zcu)) {
                    var mal_sb: std.ArrayList(Borrow) = .empty;
                    try self.collectMultiArrayListAliasBorrows(src_ty, sp, &.{}, null, &mal_sb, 0);
                    if (mal_sb.items.len > 0) {
                        state.allocs[dst_aidx].stored_borrows = try self.mergeBorrowLists(state.allocs[dst_aidx].stored_borrows, mal_sb.items);
                    }
                }
            }
            return;
        }

        var src_slot_ty: ?Type = if (src_whole)
            self.allocChildType(src_aidx)
        else if (ZestPlace.isExactStoredProjs(sp.projs))
            self.slotTypeAtProjs(src_aidx, sp.projs)
        else
            null;
        var dst_slot_ty: ?Type = if (dst_whole)
            self.allocChildType(dst_aidx)
        else if (ZestPlace.isExactStoredProjs(dp.projs))
            self.slotTypeAtProjs(dst_aidx, dp.projs)
        else
            null;

        const elem0_projs: []const Projection = &.{.{ .subslice = .{ .start = 0, .end = 1 } }};
        var src_match_whole = src_whole;
        var src_match_projs = sp.projs;
        var dst_projs: []const Projection = if (dst_whole) &.{} else dp.projs;

        if (src_slot_ty != null and dst_slot_ty != null) {
            const u_src = unwrapOptAndErr(src_slot_ty.?, self.zcu);
            const u_dst = unwrapOptAndErr(dst_slot_ty.?, self.zcu);
            if (!isPoisonOrNone(u_src) and !isPoisonOrNone(u_dst) and u_src.toIntern() != u_dst.toIntern()) {
                if (src_whole and u_src.zigTypeTag(self.zcu) == .array and u_src.arrayLen(self.zcu) == 1) {
                    const elem_ty = u_src.childType(self.zcu);
                    if (unwrapOptAndErr(elem_ty, self.zcu).toIntern() == u_dst.toIntern()) {
                        src_slot_ty = elem_ty;
                        src_match_whole = false;
                        src_match_projs = elem0_projs;
                    }
                } else if (dst_whole and u_dst.zigTypeTag(self.zcu) == .array and u_dst.arrayLen(self.zcu) == 1) {
                    const elem_ty = u_dst.childType(self.zcu);
                    if (unwrapOptAndErr(elem_ty, self.zcu).toIntern() == u_src.toIntern()) {
                        dst_slot_ty = elem_ty;
                        dst_projs = elem0_projs;
                    }
                }
            }
        }

        const same_slot_ty = if (src_slot_ty != null and dst_slot_ty != null)
            unwrapOptAndErr(src_slot_ty.?, self.zcu).toIntern() ==
                unwrapOptAndErr(dst_slot_ty.?, self.zcu).toIntern()
        else
            false;

        if (same_slot_ty) {
            var remapped_sb: std.ArrayList(Borrow) = .empty;
            for (src_state.stored_borrows) |sb| {
                const m = if (src_match_whole)
                    StoredPathMatch{ .matched = true, .rem_projs = sb.stored_projs }
                else
                    ZestPlace.matchStoredProjs(sb.stored_projs, src_match_projs, sb.is_opaque_composite, true);
                if (!m.matched) continue;
                var remapped = sb;
                remapped.stored_projs = m.rem_projs;
                if (sb.is_opaque_composite and m.rem_projs.len == 0) {
                    remapped.is_opaque_composite = true;
                }
                try self.appendRemappedPathBorrow(&remapped_sb, dst_projs, remapped, false);
            }
            if (src_whole) {
                for (src_state.stored_opaque_field_places) |op| {
                    try remapped_sb.append(self.arena, .{
                        .def_inst = null,
                        .parent_inst = null,
                        .place = op.place,
                        .is_mut = op.is_mut,
                        .is_slice = true,
                        .scope_inst = null,
                        .has_been_used = true,
                        .loc = self.currentLoc(),
                        .stored_projs = dst_projs,
                        .is_opaque_composite = true,
                    });
                }
            }
            if (src_slot_ty) |st| {
                if (typeContainsMultiArrayList(st, self.zcu)) {
                    try self.collectMultiArrayListAliasBorrows(st, sp, dst_projs, null, &remapped_sb, 0);
                }
            }
            if (remapped_sb.items.len > 0) {
                state.allocs[dst_aidx].stored_borrows = try self.mergeBorrowLists(
                    state.allocs[dst_aidx].stored_borrows,
                    remapped_sb.items,
                );
            }

            var remapped_fp: std.ArrayList(StoredPlace) = .empty;
            for (src_state.stored_field_places) |sfp| {
                const m = if (src_match_whole)
                    StoredPathMatch{ .matched = true, .rem_projs = sfp.projs }
                else
                    ZestPlace.matchStoredProjs(sfp.projs, src_match_projs, false, true);
                if (!m.matched) continue;
                try remapped_fp.append(self.arena, .{
                    .projs = try self.concatProjs(dst_projs, m.rem_projs),
                    .place = sfp.place,
                });
            }
            if (remapped_fp.items.len > 0) {
                state.allocs[dst_aidx].stored_field_places = try ZestPlace.mergeStoredFieldPlaces(self.arena, 
                    state.allocs[dst_aidx].stored_field_places,
                    remapped_fp.items,
                );
            }

            var remapped_ssp: std.ArrayList(StoredSplitPair) = .empty;
            for (src_state.stored_split_pairs) |ssp| {
                const m = if (src_match_whole)
                    StoredPathMatch{ .matched = true, .rem_projs = ssp.projs }
                else
                    ZestPlace.matchStoredProjs(ssp.projs, src_match_projs, false, true);
                if (!m.matched) continue;
                try remapped_ssp.append(self.arena, .{
                    .projs = try self.concatProjs(dst_projs, m.rem_projs),
                    .pair = ssp.pair,
                });
            }
            if (remapped_ssp.items.len > 0) {
                const m_ssp = try self.mergeStoredSplitPairs(state.allocs[dst_aidx].stored_split_pairs, remapped_ssp.items);
                state.allocs[dst_aidx].stored_split_pairs = m_ssp.items;
            }

            var remapped_osp: std.ArrayList(ProjPath) = .empty;
            for (src_state.out_slice_paths) |osp| {
                const m = if (src_match_whole)
                    StoredPathMatch{ .matched = true, .rem_projs = osp.projs }
                else
                    ZestPlace.matchStoredProjs(osp.projs, src_match_projs, false, true);
                if (!m.matched) continue;
                try remapped_osp.append(self.arena, .{
                    .projs = try self.concatProjs(dst_projs, m.rem_projs),
                });
            }
            if (remapped_osp.items.len > 0) {
                state.allocs[dst_aidx].out_slice_paths = try self.mergeOutSlicePaths(
                    state.allocs[dst_aidx].out_slice_paths,
                    remapped_osp.items,
                );
            }
            return;
        }

        var opaque_sb: std.ArrayList(Borrow) = .empty;
        for (src_state.stored_borrows) |sb| {
            const m = if (src_whole)
                StoredPathMatch{ .matched = true }
            else
                ZestPlace.matchStoredProjs(sb.stored_projs, sp.projs, sb.is_opaque_composite, true);
            if (!m.matched) continue;
            var copy = sb;
            copy.stored_projs = dst_projs;
            copy.is_opaque_composite = true;
            try opaque_sb.append(self.arena, copy);
        }
        for (src_state.stored_opaque_field_places) |op| {
            try opaque_sb.append(self.arena, .{
                .def_inst = null,
                .parent_inst = null,
                .place = op.place,
                .is_mut = op.is_mut,
                .is_slice = true,
                .scope_inst = null,
                .has_been_used = true,
                .loc = self.currentLoc(),
                .stored_projs = dst_projs,
                .is_opaque_composite = true,
            });
        }
        if (src_whole) {
            for (src_state.stored_places) |spl| {
                try opaque_sb.append(self.arena, .{
                    .def_inst = null,
                    .parent_inst = null,
                    .place = spl,
                    .is_mut = true,
                    .is_slice = true,
                    .scope_inst = null,
                    .has_been_used = true,
                    .loc = self.currentLoc(),
                    .stored_projs = dst_projs,
                    .is_opaque_composite = true,
                });
            }
        }
        if (opaque_sb.items.len > 0) {
            state.allocs[dst_aidx].stored_borrows = try self.mergeBorrowLists(
                state.allocs[dst_aidx].stored_borrows,
                opaque_sb.items,
            );
        }
        state.allocs[dst_aidx].stored_opaque_field_places = try self.mergeOpaquePlaceLists(
            state.allocs[dst_aidx].stored_opaque_field_places,
            src_state.stored_opaque_field_places,
        );
        if (src_whole) {
            state.allocs[dst_aidx].stored_opaque_field_places = try self.mergeOpaquePlaceLists(
                state.allocs[dst_aidx].stored_opaque_field_places,
                try ZestPlace.placesToOpaque(self.arena, src_state.stored_places, true),
            );
        }
    }

    fn propagatePtrBearingCopy(
        self: *Checker,
        state: *AnalysisState,
        lhs: Air.Inst.Ref,
        rhs: Air.Inst.Ref,
        report_errors: bool,
    ) Zcu.SemaError!void {
        const air = self.air;
        const ip = &self.zcu.intern_pool;
        const raw_src_ty = air.typeOf(rhs, ip);
        const raw_dst_ty = air.typeOf(lhs, ip);
        const src_ty = if (isPoisonOrNone(raw_src_ty)) raw_src_ty else unwrapOptAndErr(raw_src_ty, self.zcu);
        const dst_ty = if (isPoisonOrNone(raw_dst_ty)) raw_dst_ty else unwrapOptAndErr(raw_dst_ty, self.zcu);
        const src_elem_ty = if (!isPoisonOrNone(src_ty) and src_ty.zigTypeTag(self.zcu) == .pointer)
            src_ty.childType(self.zcu)
        else
            src_ty;
        const dst_elem_ty = if (!isPoisonOrNone(dst_ty) and dst_ty.zigTypeTag(self.zcu) == .pointer)
            dst_ty.childType(self.zcu)
        else
            dst_ty;
        const ptr_bearing_copy = typeCanContainPtrOrSlice(src_elem_ty, self.zcu) or
            typeCanContainPtrOrSlice(dst_elem_ty, self.zcu);
        if (!ptr_bearing_copy) return;

        const dst_places = self.getPlaces(lhs);
        const src_places = self.getPlaces(rhs);
        const copy_has_mut_ptr = typeCanContainMutablePtrOrSlice(src_elem_ty, self.zcu) or
            typeCanContainMutablePtrOrSlice(dst_elem_ty, self.zcu);
        for (src_places) |sp| {
            if (sp.root == .local_alloc and sp.root.local_alloc < state.allocs.len) {
                const src_aidx = sp.root.local_alloc;
                const src_snapshot = state.allocs[src_aidx];
                try self.checkEscapeProvsAgainstDest(state, lhs, src_snapshot.escape_provs, report_errors);
                for (dst_places) |dp| {
                    if (dp.root == .local_alloc and dp.root.local_alloc < state.allocs.len) {
                        const dst_aidx = dp.root.local_alloc;
                        state.allocs[dst_aidx].escape_provs = try self.mergeEscapeLists(
                            state.allocs[dst_aidx].escape_provs,
                            src_snapshot.escape_provs,
                        );
                        if (src_snapshot.arg_target) state.allocs[dst_aidx].arg_target = true;
                        if (state.allocs[dst_aidx].global_target == null) {
                            state.allocs[dst_aidx].global_target = src_snapshot.global_target;
                        }
                        try self.propagateMemcpyAllocState(
                            state,
                            src_aidx,
                            src_snapshot,
                            sp,
                            dst_aidx,
                            dp,
                            dst_places.len == 1 and src_places.len == 1,
                        );
                    }
                }
            } else {
                for (dst_places) |dp| {
                    if (dp.root == .local_alloc and dp.root.local_alloc < state.allocs.len) {
                        const dst_aidx = dp.root.local_alloc;
                        const single = [1]OpaquePlace{.{ .place = sp, .is_mut = copy_has_mut_ptr }};
                        state.allocs[dst_aidx].stored_opaque_field_places = try self.mergeOpaquePlaceLists(
                            state.allocs[dst_aidx].stored_opaque_field_places,
                            &single,
                        );
                        const sb = [1]Borrow{.{
                            .def_inst = null,
                            .parent_inst = rhs.toIndex(),
                            .place = sp,
                            .is_mut = copy_has_mut_ptr,
                            .is_slice = true,
                            .scope_inst = null,
                            .has_been_used = true,
                            .loc = self.currentLoc(),
                            .stored_projs = &.{},
                            .is_opaque_composite = true,
                        }};
                        state.allocs[dst_aidx].stored_borrows = try self.mergeBorrowLists(
                            state.allocs[dst_aidx].stored_borrows,
                            &sb,
                        );
                    }
                }
            }
        }
    }

    fn storeOpaqueCompositeRef(
        self: *Checker,
        state: *AnalysisState,
        aidx: u32,
        base_projs: []const Projection,
        ref: Air.Inst.Ref,
        ref_ty: Type,
        allow_top_ptr_store: bool,
    ) Allocator.Error!void {
        if (ZestCommon.isOutSliceStructType(ref_ty, self.zcu, .{})) {
            if (base_projs.len == 0) state.allocs[aidx].is_out_slice = true;
            const osp_entry = [1]ProjPath{.{ .projs = base_projs }};
            state.allocs[aidx].out_slice_paths = try self.mergeOutSlicePaths(state.allocs[aidx].out_slice_paths, &osp_entry);
        } else if (self.getOutSlicePaths(ref).len > 0) {
            const osp_entry = [1]ProjPath{.{ .projs = base_projs }};
            state.allocs[aidx].out_slice_paths = try self.mergeOutSlicePaths(state.allocs[aidx].out_slice_paths, &osp_entry);
        }

        if (!allow_top_ptr_store and base_projs.len == 0 and isTypedPtrOrSlice(ref_ty, self.zcu)) return;

        const ref_is_mal = isMultiArrayListStruct(ref_ty, self.zcu) or isArrayListStruct(ref_ty, self.zcu);
        var caps: std.ArrayList(CallArgPlace) = .empty;
        try self.collectCallArgPlaces(state, ref, ref_ty, &caps, 0, 0);
        if (caps.items.len > 0) {
            if (ref_is_mal) {
                var ps: std.ArrayList(Place) = .empty;
                for (caps.items) |cap| {
                    try ps.append(self.arena, cap.place);
                }
                try self.appendMalAliasBorrows(state, aidx, ref.toIndex(), base_projs, ps.items);
            } else {
                var new_sb: std.ArrayList(Borrow) = .empty;
                for (caps.items) |cap| {
                    try new_sb.append(self.arena, .{
                        .def_inst = null,
                        .parent_inst = cap.ref.toIndex() orelse ref.toIndex(),
                        .place = cap.place,
                        .is_mut = cap.is_mut or cap.can_interior_mut,
                        .is_slice = cap.is_slice,
                        .scope_inst = null,
                        .has_been_used = true,
                        .loc = self.currentLoc(),
                        .stored_projs = base_projs,
                        .is_opaque_composite = true,
                    });
                }
                state.allocs[aidx].stored_borrows = try self.mergeBorrowLists(
                    state.allocs[aidx].stored_borrows,
                    new_sb.items,
                );
            }
        }
    }

    fn appendRemappedPathBorrow(
        self: *Checker,
        out: *std.ArrayList(Borrow),
        base_projs: []const Projection,
        fb: Borrow,
        strip_first: bool,
    ) Allocator.Error!void {
        if (strip_first and (fb.stored_projs.len == 0 or !ZestPlace.isZeroIndexProj(fb.stored_projs[0]))) {
            if (!fb.is_opaque_composite) return;
        }
        const sub = if (strip_first and fb.stored_projs.len > 0) fb.stored_projs[1..] else fb.stored_projs;
        var copy = fb;
        copy.stored_projs = try self.concatProjs(base_projs, sub);
        try out.append(self.arena, copy);
    }

    fn storeSingleArrayElemRef(
        self: *Checker,
        state: *AnalysisState,
        aidx: u32,
        base_projs: []const Projection,
        ref: Air.Inst.Ref,
        elem_ty: Type,
        cur_pos: u32,
    ) Allocator.Error!void {
        if (ref.toIndex()) |ri| {
            const elems = self.getInstVal(ri).agg_elems;
            if (elems.len == 1) {
                return self.storeCompositeRef(
                    state,
                    aidx,
                    base_projs,
                    elems[0],
                    elem_ty,
                    true,
                    cur_pos,
                    0,
                );
            }
        }

        const elem_is_mal = isMultiArrayListStruct(elem_ty, self.zcu) or isArrayListStruct(elem_ty, self.zcu);
        const ofp = self.getOpaqueFieldPlaces(ref);
        if (ofp.len > 0) {
            if (elem_is_mal) {
                try self.appendMalAliasBorrows(state, aidx, ref.toIndex(), base_projs, try ZestPlace.toPlaces(self.arena, ofp));
            } else {
                const is_readonly_mal = if (ref.toIndex()) |ri| self.readonly_mal_insts.contains(ri) else false;
                const has_mut = !is_readonly_mal and typeCanContainMutablePtrOrSlice(elem_ty, self.zcu);
                var new_sb: std.ArrayList(Borrow) = .empty;
                for (ofp) |op| {
                    try new_sb.append(self.arena, .{
                        .def_inst = null,
                        .parent_inst = ref.toIndex(),
                        .place = op.place,
                        .is_mut = has_mut and op.is_mut,
                        .is_slice = true,
                        .scope_inst = null,
                        .has_been_used = true,
                        .loc = self.currentLoc(),
                        .stored_projs = base_projs,
                        .is_opaque_composite = true,
                    });
                }
                state.allocs[aidx].stored_borrows = try self.mergeBorrowLists(
                    state.allocs[aidx].stored_borrows,
                    new_sb.items,
                );
            }
        }

        const nsps = self.getNestedSplitPairs(ref);
        if (nsps.len > 0) {
            var remapped_nsps: std.ArrayList(StoredSplitPair) = .empty;
            for (nsps) |nssp| {
                if (nssp.projs.len == 0 or !ZestPlace.isZeroIndexProj(nssp.projs[0])) continue;
                try remapped_nsps.append(self.arena, .{
                    .projs = try self.concatProjs(base_projs, nssp.projs[1..]),
                    .pair = nssp.pair,
                });
            }
            if (remapped_nsps.items.len > 0) {
                const m_ssp = try self.mergeStoredSplitPairs(state.allocs[aidx].stored_split_pairs, remapped_nsps.items);
                state.allocs[aidx].stored_split_pairs = m_ssp.items;
            }
        }

        const fbs = self.getFieldBorrows(ref);
        if (fbs.len > 0) {
            var remapped_fbs: std.ArrayList(Borrow) = .empty;
            for (fbs) |fb| {
                try self.appendRemappedPathBorrow(&remapped_fbs, base_projs, fb, true);
            }
            if (remapped_fbs.items.len > 0) {
                state.allocs[aidx].stored_borrows = try self.mergeBorrowLists(
                    state.allocs[aidx].stored_borrows,
                    remapped_fbs.items,
                );
            }
        }

        const osps = self.getOutSlicePaths(ref);
        if (osps.len > 0) {
            var remapped_osps: std.ArrayList(ProjPath) = .empty;
            for (osps) |osp| {
                if (osp.projs.len == 0 or !ZestPlace.isZeroIndexProj(osp.projs[0])) continue;
                try remapped_osps.append(self.arena, .{
                    .projs = try self.concatProjs(base_projs, osp.projs[1..]),
                });
            }
            if (remapped_osps.items.len > 0) {
                state.allocs[aidx].out_slice_paths = try self.mergeOutSlicePaths(
                    state.allocs[aidx].out_slice_paths,
                    remapped_osps.items,
                );
            }
        }
    }

    fn storeCompositeRef(
        self: *Checker,
        state: *AnalysisState,
        aidx: u32,
        base_projs: []const Projection,
        ref: Air.Inst.Ref,
        ref_ty: Type,
        allow_top_ptr_store: bool,
        cur_pos: u32,
        depth: u8,
    ) Allocator.Error!void {
        if (depth >= 64) {
            return self.storeOpaqueCompositeRef(
                state,
                aidx,
                base_projs,
                ref,
                ref_ty,
                allow_top_ptr_store,
            );
        }
        const ip = &self.zcu.intern_pool;
        const alloc_inst = self.allocs.items[aidx].inst;

        if (self.getSplitPair(ref)) |sp| {
            const entry = [1]StoredSplitPair{.{
                .projs = base_projs,
                .pair = sp,
            }};
            const m_ssp = try self.mergeStoredSplitPairs(state.allocs[aidx].stored_split_pairs, &entry);
            state.allocs[aidx].stored_split_pairs = m_ssp.items;
            if (depth == 0 and base_projs.len == 0) {
                if (ref.toIndex()) |ri| {
                    (try self.getOrCreateInstVal(alloc_inst)).borrow_parent = ri;
                }
            }
            var new_sb: std.ArrayList(Borrow) = .empty;
            try self.appendSplitSideBorrows(&new_sb, sp.left, sp.is_mut, ref.toIndex(), base_projs, 0);
            try self.appendSplitSideBorrows(&new_sb, sp.right, sp.is_mut, ref.toIndex(), base_projs, 1);
            state.allocs[aidx].stored_borrows = try self.mergeBorrowLists(
                state.allocs[aidx].stored_borrows,
                new_sb.items,
            );
            if (depth == 0 and base_projs.len == 0 and self.isAliasCheckActive() and self.isLiveInFuture(alloc_inst, cur_pos)) {
                for (new_sb.items) |item| {
                    var live_b = item;
                    live_b.def_inst = alloc_inst;
                    live_b.scope_inst = self.currentScopeInst();
                    try state.borrows.append(self.arena, live_b);
                }
            }
        }

        if (ZestCommon.isOutSliceStructType(ref_ty, self.zcu, .{})) {
            if (base_projs.len == 0) state.allocs[aidx].is_out_slice = true;
            const osp_entry = [1]ProjPath{.{ .projs = base_projs }};
            state.allocs[aidx].out_slice_paths = try self.mergeOutSlicePaths(state.allocs[aidx].out_slice_paths, &osp_entry);

            const ref_places = try self.mergeOpaqueAsPlaces(self.getPlaces(ref), self.getOpaqueFieldPlaces(ref));
            if (ref_places.len > 0) {
                var new_fp: std.ArrayList(StoredPlace) = .empty;
                var new_sb: std.ArrayList(Borrow) = .empty;
                for (ref_places) |rp| {
                    try new_fp.append(self.arena, .{
                        .projs = base_projs,
                        .place = rp,
                    });
                    try new_sb.append(self.arena, .{
                        .def_inst = null,
                        .parent_inst = ref.toIndex(),
                        .place = rp,
                        .is_mut = true,
                        .is_slice = true,
                        .scope_inst = null,
                        .has_been_used = true,
                        .loc = self.currentLoc(),
                        .stored_projs = base_projs,
                        .is_opaque_composite = true,
                    });
                }
                state.allocs[aidx].stored_field_places = try ZestPlace.mergeStoredFieldPlaces(self.arena, 
                    state.allocs[aidx].stored_field_places,
                    new_fp.items,
                );
                state.allocs[aidx].stored_borrows = try self.mergeBorrowLists(
                    state.allocs[aidx].stored_borrows,
                    new_sb.items,
                );
            }
            return;
        }

        const ofp = self.getOpaqueFieldPlaces(ref);
        if (ofp.len > 0) {
            if (isMultiArrayListStruct(ref_ty, self.zcu) or isArrayListStruct(ref_ty, self.zcu)) {
                try self.appendMalAliasBorrows(state, aidx, ref.toIndex(), base_projs, try ZestPlace.toPlaces(self.arena, ofp));
            } else {
                const is_readonly_mal = if (ref.toIndex()) |ri| self.readonly_mal_insts.contains(ri) else false;
                const has_mut = !is_readonly_mal and typeCanContainMutablePtrOrSlice(ref_ty, self.zcu);
                var new_sb: std.ArrayList(Borrow) = .empty;
                for (ofp) |op| {
                    try new_sb.append(self.arena, .{
                        .def_inst = null,
                        .parent_inst = ref.toIndex(),
                        .place = op.place,
                        .is_mut = has_mut and op.is_mut,
                        .is_slice = true,
                        .scope_inst = null,
                        .has_been_used = true,
                        .loc = self.currentLoc(),
                        .stored_projs = base_projs,
                        .is_opaque_composite = true,
                    });
                }
                state.allocs[aidx].stored_borrows = try self.mergeBorrowLists(
                    state.allocs[aidx].stored_borrows,
                    new_sb.items,
                );
            }
        }

        const nsps = self.getNestedSplitPairs(ref);
        if (nsps.len > 0) {
            var remapped_nsps: std.ArrayList(StoredSplitPair) = .empty;
            for (nsps) |nssp| {
                try remapped_nsps.append(self.arena, .{
                    .projs = try self.concatProjs(base_projs, nssp.projs),
                    .pair = nssp.pair,
                });
            }
            if (remapped_nsps.items.len > 0) {
                const m_ssp = try self.mergeStoredSplitPairs(state.allocs[aidx].stored_split_pairs, remapped_nsps.items);
                state.allocs[aidx].stored_split_pairs = m_ssp.items;
            }
        }

        const fbs = self.getFieldBorrows(ref);
        if (fbs.len > 0) {
            var remapped_fbs: std.ArrayList(Borrow) = .empty;
            for (fbs) |fb| {
                try self.appendRemappedPathBorrow(&remapped_fbs, base_projs, fb, false);
            }
            if (remapped_fbs.items.len > 0) {
                state.allocs[aidx].stored_borrows = try self.mergeBorrowLists(
                    state.allocs[aidx].stored_borrows,
                    remapped_fbs.items,
                );
            }
        }

        const osps = self.getOutSlicePaths(ref);
        if (osps.len > 0) {
            var remapped_osps: std.ArrayList(ProjPath) = .empty;
            for (osps) |osp| {
                try remapped_osps.append(self.arena, .{
                    .projs = try self.concatProjs(base_projs, osp.projs),
                });
            }
            if (remapped_osps.items.len > 0) {
                state.allocs[aidx].out_slice_paths = try self.mergeOutSlicePaths(
                    state.allocs[aidx].out_slice_paths,
                    remapped_osps.items,
                );
            }
        }

        if (isTypedPtrOrSlice(ref_ty, self.zcu)) {
            if (depth > 0 or allow_top_ptr_store) {
                const is_readonly_mal = if (ref.toIndex()) |ri| self.readonly_mal_insts.contains(ri) else false;
                var new_sb: std.ArrayList(Borrow) = .empty;
                for (self.getPlaces(ref)) |rp| {
                    try new_sb.append(self.arena, .{
                        .def_inst = null,
                        .parent_inst = ref.toIndex(),
                        .place = rp,
                        .is_mut = !is_readonly_mal and isMutablePtrOrSlice(ref_ty, self.zcu),
                        .is_slice = unwrapOptAndErr(ref_ty, self.zcu).isSlice(self.zcu) or ZestPlace.hasTrailingRange(rp),
                        .scope_inst = null,
                        .has_been_used = true,
                        .loc = self.currentLoc(),
                        .stored_projs = base_projs,
                    });
                }
                state.allocs[aidx].stored_borrows = try self.mergeBorrowLists(
                    state.allocs[aidx].stored_borrows,
                    new_sb.items,
                );
            }
            return;
        }

        if (ref.toIndex()) |ri| {
            const raw_elems = self.getInstVal(ri).agg_elems;
            if (raw_elems.len > 0) {
                const ri_tag = self.air.instructions.items(.tag)[@backingInt(ri)];
                const is_union_init = ri_tag == .union_init;
                const union_field_idx: u32 = if (is_union_init)
                    self.air.extraData(Air.UnionInit, self.air.instructions.items(.data)[@backingInt(ri)].ty_pl.payload).data.field_index
                else
                    0;
                const u_ref_ty = unwrapOptAndErr(ref_ty, self.zcu);
                if (!is_union_init and !isPoisonOrNone(u_ref_ty) and u_ref_ty.zigTypeTag(self.zcu) == .@"union") {
                    const union_obj = ip.loadUnionType(u_ref_ty.toIntern());
                    const field_types = union_obj.field_types.get(ip);
                    for (raw_elems) |el| {
                        const el_ty = self.air.typeOf(el, ip);
                        var matched_any = false;
                        for (field_types, 0..) |fty_ip, fi| {
                            const fty: Type = .fromInterned(fty_ip);
                            if (!typeCanContainPtrOrSlice(fty, self.zcu)) continue;
                            if (!isPoisonOrNone(el_ty) and el_ty.toIntern() == fty.toIntern()) {
                                matched_any = true;
                                const sub_projs = try self.appendProj(base_projs, .{ .field = @intCast(fi) });
                                try self.storeCompositeRef(state, aidx, sub_projs, el, fty, allow_top_ptr_store, cur_pos, depth + 1);
                            }
                        }
                        if (!matched_any and (isPoisonOrNone(el_ty) or typeCanContainPtrOrSlice(el_ty, self.zcu))) {
                            for (field_types, 0..) |fty_ip, fi| {
                                const fty: Type = .fromInterned(fty_ip);
                                if (!typeCanContainPtrOrSlice(fty, self.zcu)) continue;
                                const sub_projs = try self.appendProj(base_projs, .{ .field = @intCast(fi) });
                                try self.storeCompositeRef(state, aidx, sub_projs, el, fty, allow_top_ptr_store, cur_pos, depth + 1);
                            }
                        }
                    }
                    return;
                }
                const is_array_agg = !is_union_init and !isPoisonOrNone(u_ref_ty) and
                    (u_ref_ty.zigTypeTag(self.zcu) == .array or u_ref_ty.zigTypeTag(self.zcu) == .vector);
                const raw_arity = self.aggTypeArity(ref_ty, raw_elems.len);
                const arity: usize = if (raw_arity > 0 and raw_elems.len % raw_arity == 0) raw_arity else raw_elems.len;
                const is_large_splat = ri_tag == .splat and is_array_agg and raw_arity > 64;
                const expand_splat = ri_tag == .splat and raw_elems.len == 1 and raw_arity > 1 and raw_arity <= 64;
                const loop_len: usize = if (is_large_splat) 1 else if (expand_splat) raw_arity else raw_elems.len;
                for (0..loop_len) |ei| {
                    const el = if (is_large_splat or expand_splat) raw_elems[0] else raw_elems[ei];
                    const field_idx: u32 = if (is_union_init)
                        union_field_idx
                    else if (arity > 0)
                        @intCast(ei % arity)
                    else
                        @intCast(ei);
                    const elem_ty: Type = blk: {
                        if (isPoisonOrNone(u_ref_ty)) break :blk self.air.typeOf(el, ip);
                        switch (u_ref_ty.zigTypeTag(self.zcu)) {
                            .array, .vector => break :blk u_ref_ty.childType(self.zcu),
                            .@"struct" => {
                                if (u_ref_ty.isTuple(self.zcu)) {
                                    const tuple = ip.indexToKey(u_ref_ty.toIntern()).tuple_type;
                                    if (field_idx < tuple.types.len) break :blk .fromInterned(tuple.types.get(ip)[field_idx]);
                                } else if (field_idx < u_ref_ty.structFieldCount(self.zcu)) {
                                    break :blk u_ref_ty.fieldType(field_idx, self.zcu);
                                }
                                break :blk self.air.typeOf(el, ip);
                            },
                            .@"union" => {
                                const union_obj = ip.loadUnionType(u_ref_ty.toIntern());
                                const field_types = union_obj.field_types.get(ip);
                                if (field_idx < field_types.len) break :blk .fromInterned(field_types[field_idx]);
                                break :blk self.air.typeOf(el, ip);
                            },
                            else => break :blk self.air.typeOf(el, ip),
                        }
                    };
                    const sub_proj: Projection = if (is_large_splat)
                        .{ .elem_subarray = .{ .start = 0, .end = raw_arity } }
                    else if (is_array_agg)
                        .{ .elem_subarray = .{ .start = field_idx, .end = field_idx + 1 } }
                    else
                        .{ .field = field_idx };
                    const sub_projs = try self.appendProj(base_projs, sub_proj);
                    try self.storeCompositeRef(
                        state,
                        aidx,
                        sub_projs,
                        el,
                        elem_ty,
                        allow_top_ptr_store,
                        cur_pos,
                        depth + 1,
                    );
                }
            }
        }
    }

    const ContainerElemInfo = struct {
        esc: []const EscapeSource = &.{},
        places: []const Place = &.{},
        borrows: []const Borrow = &.{},
        arg_target: bool = false,
        global_target: ?InternPool.Nav.Index = null,
    };

    fn collectSliceAllocElemInfo(
        self: *const Checker,
        state: *const AnalysisState,
        aidx: u32,
        ep_projs: []const Projection,
        is_container_slice: bool,
        info: *ContainerElemInfo,
        borrows: *std.ArrayList(Borrow),
        visited: *std.ArrayList(u32),
    ) Allocator.Error!void {
        if (aidx >= state.allocs.len) return;
        for (visited.items) |va| {
            if (va == aidx) return;
        }
        if (visited.items.len >= 32) return;
        try visited.append(self.arena, aidx);

        const as = state.allocs[aidx];
        info.esc = try self.mergeEscapeLists(info.esc, as.escape_provs);
        info.places = try self.mergePlaceLists(info.places, as.stored_places);
        if (as.arg_target) info.arg_target = true;
        if (info.global_target == null) info.global_target = as.global_target;
        for (as.stored_borrows) |sb| {
            if (sb.is_mal_alias) {
                if (sb.place.root == .local_alloc) {
                    try self.collectSliceAllocElemInfo(state, sb.place.root.local_alloc, sb.place.projs, true, info, borrows, visited);
                }
                continue;
            }
            if (is_container_slice or ZestPlace.matchStoredProjs(sb.stored_projs, ep_projs, sb.is_opaque_composite, true).matched) {
                var norm = sb;
                norm.stored_projs = &.{};
                norm.is_opaque_composite = true;
                try borrows.append(self.arena, norm);
            }
        }
    }

    fn collectContainerElemInfo(
        self: *const Checker,
        state: *const AnalysisState,
        elem_arg: Air.Inst.Ref,
        is_slice_arg: bool,
    ) Allocator.Error!ContainerElemInfo {
        var info: ContainerElemInfo = .{};
        var borrows: std.ArrayList(Borrow) = .empty;
        const ip = &self.zcu.intern_pool;

        if (is_slice_arg) {
            var visited: std.ArrayList(u32) = .empty;
            if (elem_arg.toIndex()) |ei| {
                const eiv = self.getInstVal(ei);
                if (eiv.alloc_borrow_src) |sa| {
                    try self.collectSliceAllocElemInfo(state, sa, &.{}, true, &info, &borrows, &visited);
                }
                for (eiv.alloc_borrow_srcs) |sa| {
                    try self.collectSliceAllocElemInfo(state, sa, &.{}, true, &info, &borrows, &visited);
                }
                for (eiv.field_borrows) |fb| {
                    if (fb.is_mal_alias) {
                        if (fb.place.root == .local_alloc) {
                            try self.collectSliceAllocElemInfo(state, fb.place.root.local_alloc, fb.place.projs, true, &info, &borrows, &visited);
                        }
                        continue;
                    }
                    var norm = fb;
                    norm.stored_projs = &.{};
                    norm.is_opaque_composite = true;
                    try borrows.append(self.arena, norm);
                }
            }
            for (self.getPlaces(elem_arg)) |ep| {
                if (ep.root == .local_alloc and ep.root.local_alloc < state.allocs.len) {
                    const act = self.allocChildType(ep.root.local_alloc);
                    const is_cont = ep.is_container_slice or (act != null and (isArrayListStruct(act.?, self.zcu) or isMultiArrayListStruct(act.?, self.zcu)));
                    if (is_cont or ep.projs.len == 0 or ZestPlace.hasAnyRangeProj(ep.projs)) {
                        try self.collectSliceAllocElemInfo(state, ep.root.local_alloc, ep.projs, is_cont, &info, &borrows, &visited);
                    }
                }
            }
            const ofp = self.getOpaqueFieldPlaces(elem_arg);
            info.places = try self.mergeOpaqueAsPlaces(info.places, ofp);
            for (ofp) |op| {
                try borrows.append(self.arena, .{
                    .def_inst = null,
                    .parent_inst = elem_arg.toIndex(),
                    .place = op.place,
                    .is_mut = op.is_mut,
                    .is_slice = true,
                    .scope_inst = null,
                    .has_been_used = true,
                    .loc = self.currentLoc(),
                    .stored_projs = &.{},
                    .is_opaque_composite = true,
                });
            }
            info.esc = try self.mergeEscapeLists(info.esc, self.getEscape(elem_arg));
        } else {
            info.esc = self.getEscape(elem_arg);
            info.places = self.getPlaces(elem_arg);
            info.arg_target = self.isArgPtr(elem_arg);
            info.global_target = self.getGlobalNav(elem_arg);
            var caps: std.ArrayList(CallArgPlace) = .empty;
            try self.collectCallArgPlaces(state, elem_arg, self.air.typeOf(elem_arg, ip), &caps, 0, 0);
            for (caps.items) |cap| {
                try borrows.append(self.arena, .{
                    .def_inst = null,
                    .parent_inst = cap.ref.toIndex() orelse elem_arg.toIndex(),
                    .place = cap.place,
                    .is_mut = cap.is_mut or cap.can_interior_mut,
                    .is_slice = cap.is_slice,
                    .scope_inst = null,
                    .has_been_used = true,
                    .loc = self.currentLoc(),
                    .stored_projs = &.{},
                    .is_opaque_composite = true,
                });
            }
        }
        if (borrows.items.len > 0) {
            info.borrows = try self.mergeBorrowLists(&.{}, borrows.items);
        }
        return info;
    }

    const ArrayListStoredInfo = struct {
        elem: ContainerElemInfo = .{},
        src_aidx: ?u32 = null,
    };

    fn collectArrayListStoredInfo(
        self: *const Checker,
        state: *const AnalysisState,
        recv: Air.Inst.Ref,
    ) Allocator.Error!ArrayListStoredInfo {
        var out: ArrayListStoredInfo = .{};
        var borrows: std.ArrayList(Borrow) = .empty;
        var visited: std.ArrayList(u32) = .empty;

        const addAlloc = struct {
            fn f(
                chk: *const Checker,
                st: *const AnalysisState,
                aidx: u32,
                res: *ArrayListStoredInfo,
                bs: *std.ArrayList(Borrow),
                vis: *std.ArrayList(u32),
            ) Allocator.Error!void {
                if (res.src_aidx == null) res.src_aidx = aidx;
                try chk.collectSliceAllocElemInfo(st, aidx, &.{}, true, &res.elem, bs, vis);
            }
        }.f;

        for (self.getPlaces(recv)) |pp| {
            if (pp.root == .local_alloc and pp.root.local_alloc < state.allocs.len) {
                try addAlloc(self, state, pp.root.local_alloc, &out, &borrows, &visited);
            }
        }
        for (self.getOpaqueFieldPlaces(recv)) |op| {
            if (op.place.root == .local_alloc and op.place.root.local_alloc < state.allocs.len) {
                try addAlloc(self, state, op.place.root.local_alloc, &out, &borrows, &visited);
            }
        }
        if (recv.toIndex()) |ri| {
            const riv = self.getInstVal(ri);
            if (riv.alloc_borrow_src) |sa| {
                try addAlloc(self, state, sa, &out, &borrows, &visited);
            }
            for (riv.alloc_borrow_srcs) |sa| {
                try addAlloc(self, state, sa, &out, &borrows, &visited);
            }
            for (riv.field_borrows) |fb| {
                if (fb.is_mal_alias) {
                    if (fb.place.root == .local_alloc) {
                        try addAlloc(self, state, fb.place.root.local_alloc, &out, &borrows, &visited);
                    }
                    continue;
                }
                var norm = fb;
                norm.stored_projs = &.{};
                norm.is_opaque_composite = true;
                try borrows.append(self.arena, norm);
            }
        }
        if (borrows.items.len > 0) {
            out.elem.borrows = try self.mergeBorrowLists(&.{}, borrows.items);
        }
        return out;
    }

    fn clearSingleWholeAllocContents(state: *AnalysisState, recv_places: []const Place) void {
        if (recv_places.len == 1 and recv_places[0].root == .local_alloc and
            recv_places[0].projs.len == 0 and
            recv_places[0].root.local_alloc < state.allocs.len)
        {
            const aidx = recv_places[0].root.local_alloc;
            state.allocs[aidx].escape_provs = &.{};
            state.allocs[aidx].stored_places = &.{};
            state.allocs[aidx].stored_borrows = &.{};
        }
    }

    fn recordContainerElemIntoPlaces(
        self: *const Checker,
        state: *AnalysisState,
        dest_places: []const Place,
        info: ContainerElemInfo,
    ) Allocator.Error!void {
        for (dest_places) |pp| {
            if (pp.root == .local_alloc and pp.root.local_alloc < state.allocs.len) {
                const aidx = pp.root.local_alloc;
                state.allocs[aidx].escape_provs = try self.mergeEscapeLists(state.allocs[aidx].escape_provs, info.esc);
                state.allocs[aidx].stored_places = try self.mergePlaceLists(state.allocs[aidx].stored_places, info.places);
                if (info.borrows.len > 0) {
                    state.allocs[aidx].stored_borrows = try self.mergeBorrowLists(state.allocs[aidx].stored_borrows, info.borrows);
                }
                if (info.arg_target) state.allocs[aidx].arg_target = true;
                if (state.allocs[aidx].global_target == null) state.allocs[aidx].global_target = info.global_target;
            }
        }
    }

    fn checkEscapeProvsAgainstBacking(
        self: *const Checker,
        backing: OutSliceBacking,
        provs: []const EscapeSource,
        report_errors: bool,
    ) Zcu.SemaError!void {
        if (!report_errors or (!self.cur_is_zest and !self.caller_is_zest) or provs.len == 0) return;
        const loc = self.currentLoc();
        if (backing.global_target != null) {
            return self.reportEscape(
                "zest.escape.global",
                "cannot store pointer or slice referencing local memory into global variable",
                provs[0],
                loc,
            );
        }
        if (backing.arg_target) {
            return self.reportEscape(
                "zest.escape.out_param",
                "cannot store pointer or slice referencing local memory into out-parameter",
                provs[0],
                loc,
            );
        }
        for (backing.places) |bp| {
            switch (bp.root) {
                .local_alloc => |dst_idx| {
                    if (dst_idx < self.allocs.items.len) {
                        const dst_depth = self.allocs.items[dst_idx].scope_depth;
                        for (provs) |p| {
                            if (p.alloc_idx < self.allocs.items.len and
                                self.allocs.items[p.alloc_idx].scope_depth > dst_depth)
                            {
                                return self.reportEscape(
                                    "zest.escape.block_scope",
                                    "pointer or slice to inner-block local variable escapes into outer scope",
                                    p,
                                    loc,
                                );
                            }
                        }
                    }
                },
                .call_buf => {
                    for (provs) |p| {
                        if (p.kind == .local_ref or p.kind == .local_slice or p.kind == .temporary) {
                            return self.reportEscape(
                                "zest.escape.local_ref",
                                "cannot store pointer or slice referencing local stack memory into heap allocation",
                                p,
                                loc,
                            );
                        }
                    }
                },
                else => {},
            }
        }
    }

    fn propagateArenaAllocToRecv(
        self: *const Checker,
        state: *AnalysisState,
        recv: Air.Inst.Ref,
        alloc_arg: Air.Inst.Ref,
    ) Allocator.Error!void {
        const ip = &self.zcu.intern_pool;
        var arena_provs: std.ArrayList(EscapeSource) = .empty;
        try self.collectArenaAllocatorEscapes(state, alloc_arg, self.air.typeOf(alloc_arg, ip), &arena_provs, 0);
        if (arena_provs.items.len == 0) return;
        for (self.getPlaces(recv)) |pp| {
            if (pp.root == .local_alloc and pp.root.local_alloc < state.allocs.len) {
                const aidx = pp.root.local_alloc;
                state.allocs[aidx].escape_provs = try self.mergeEscapeLists(state.allocs[aidx].escape_provs, arena_provs.items);
            }
        }
    }

    fn analyzeBody(
        self: *Checker,
        body: []const Air.Inst.Index,
        state: *AnalysisState,
        report_errors: bool,
    ) Zcu.SemaError!ExitKind {
        const saved_body = self.cur_body;
        self.cur_body = body;
        defer self.cur_body = saved_body;
        const air = self.air;
        const tags = air.instructions.items(.tag);
        const datas = air.instructions.items(.data);
        const ip = &self.zcu.intern_pool;

        for (body) |inst| {
            const idx = @backingInt(inst);
            const tag = tags[idx];
            const data = datas[idx];
            const cur_pos = self.inst_pos[idx];

            switch (tag) {
                .dbg_stmt => {
                    self.cur_dbg = .{
                        .line = data.dbg_stmt.line,
                        .column = data.dbg_stmt.column,
                    };
                },
                .dbg_var_val => {
                    if (self.isAliasCheckActive()) {
                        const op = data.pl_op.operand;
                        if (op.toIndex()) |op_inst| {
                            if (self.alloc_indices.get(op_inst)) |aidx| {
                                const op_ty = air.typeOf(op, ip);
                                if (isTypedPtrOrSlice(op_ty, self.zcu)) {
                                    const is_mut = isMutablePtrOrSlice(op_ty, self.zcu);
                                    const place: Place = .{ .root = .{ .local_alloc = aidx } };
                                    self.pruneDeadBorrows(state, cur_pos);
                                    try self.checkBorrowConflict(
                                        state,
                                        place,
                                        is_mut,
                                        op_ty.isSlice(self.zcu),
                                        op,
                                        false,
                                        false,
                                        cur_pos,
                                        report_errors,
                                    );
                                    const nts: Air.NullTerminatedString = @enumFromInt(data.pl_op.payload);
                                    try state.borrows.append(self.arena, .{
                                        .def_inst = null,
                                        .parent_inst = null,
                                        .place = place,
                                        .is_mut = is_mut,
                                        .is_slice = op_ty.isSlice(self.zcu),
                                        .scope_inst = self.currentScopeInst(),
                                        .has_been_used = false,
                                        .loc = self.currentLoc(),
                                        .named_borrow_name = nts.toSlice(air.*),
                                        .named_alloc_inst = op_inst,
                                    });
                                }
                            }
                        }
                    }
                },
                .arg => {
                    const ty = data.arg.ty;
                    if (isTypedPtrOrSlice(ty, self.zcu)) {
                        try self.setInstVal(inst, .{
                            .arg_ptr = true,
                            .places = try self.singlePlaceSlice(.{ .root = .{ .param = data.arg.zir_param_index } }),
                        });
                    } else if (isMultiArrayListStruct(ty, self.zcu) or
                        isArrayListStruct(ty, self.zcu) or
                        isMultiArrayListSliceStruct(unwrapOptAndErr(ty, self.zcu), self.zcu))
                    {
                        try self.setInstVal(inst, .{
                            .arg_ptr = true,
                            .opaque_field_places = try ZestPlace.singleOpaquePlaceSlice(self.arena, .{
                                .place = .{ .root = .{ .param = data.arg.zir_param_index } },
                                .is_mut = typeCanContainMutablePtrOrSlice(ty, self.zcu),
                            }),
                        });
                    } else if (typeCanContainMutablePtrOrSlice(ty, self.zcu)) {
                        try self.setInstVal(inst, .{
                            .arg_ptr = true,
                            .places = try self.singlePlaceSlice(.{ .root = .{ .param = data.arg.zir_param_index } }),
                        });
                    }
                },
                .runtime_nav_ptr => {
                    try self.setInstVal(inst, .{
                        .global_ptr = data.ty_nav.nav,
                        .places = try self.singlePlaceSlice(.{ .root = .{ .global_nav = data.ty_nav.nav } }),
                    });
                },
                .alloc, .ret_ptr => {
                    const aidx = self.alloc_indices.get(inst).?;
                    const info = self.allocs.items[aidx];
                    state.allocs[aidx] = .{};
                    try ZestPlace.clearBorrowsTargetingAlloc(self.arena, state, aidx);
                    const esc_kind: EscapeKind = switch (info.kind) {
                        .arena => .arena_allocator,
                        .temporary => .temporary,
                        .local_var => if (air.typeOfIndex(inst, ip).childType(self.zcu).zigTypeTag(self.zcu) == .array)
                            .local_slice
                        else
                            .local_ref,
                    };
                    var provs: []const EscapeSource = &.{};
                    if (!info.is_ret_ptr) {
                        const arr = try self.arena.alloc(EscapeSource, 1);
                        arr[0] = .{ .alloc_idx = aidx, .kind = esc_kind };
                        provs = arr;
                    }
                    try self.setInstVal(inst, .{
                        .escape = provs,
                        .places = try self.singlePlaceSlice(.{ .root = .{ .local_alloc = aidx } }),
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
                    try self.propagateForwardVal(inst, op, .{
                        .composite = true,
                        .res_ty = air.typeOfIndex(inst, ip),
                    });

                    const op_is_readonly_mal = if (op.toIndex()) |oi| self.readonly_mal_insts.contains(oi) else false;
                    if (op_is_readonly_mal and tag != .error_cast) {
                        try self.readonly_mal_insts.put(self.arena, inst, {});
                    } else {
                        _ = self.readonly_mal_insts.remove(inst);
                    }

                    const base_places = self.getPlaces(op);
                    if (base_places.len > 0) {
                        const op_ty = air.typeOf(op, ip);
                        const res_ty = air.typeOfIndex(inst, ip);
                        var out_places: std.ArrayList(Place) = .empty;
                        for (base_places) |base_place| {
                            var new_place = base_place;
                            if ((tag == .ptr_cast or tag == .bit_cast or tag == .addrspace_cast) and
                                op_ty.zigTypeTag(self.zcu) == .pointer and
                                res_ty.zigTypeTag(self.zcu) == .pointer)
                            {
                                const ptr_info = res_ty.ptrInfo(self.zcu);
                                if (ptr_info.flags.size == .many) {
                                    const res_child = Type.fromInterned(ptr_info.child);
                                    const op_ptr_info = op_ty.ptrInfo(self.zcu);
                                    const op_child = Type.fromInterned(op_ptr_info.child);
                                    const same_elem_array = op_ptr_info.flags.size == .one and
                                        op_child.zigTypeTag(self.zcu) == .array and
                                        res_child.zigTypeTag(self.zcu) == .array and
                                        op_child.arrayLen(self.zcu) == res_child.arrayLen(self.zcu);
                                    if (same_elem_array and new_place.projs.len > 0 and new_place.projs[new_place.projs.len - 1] == .elem_subarray) {
                                        const sr = new_place.projs[new_place.projs.len - 1].elem_subarray;
                                        const out = try self.arena.alloc(Projection, new_place.projs.len);
                                        @memcpy(out, new_place.projs);
                                        out[out.len - 1] = .{ .subslice = sr };
                                        new_place.projs = out;
                                    }
                                    if (!new_place.has_pending_offset) {
                                        new_place.has_pending_offset = true;
                                        new_place.pending_elem_offset = if (ZestPlace.trailingSubslice(new_place)) |sr| sr.start else 0;
                                    }
                                } else if (ptr_info.flags.size == .one) {
                                    const child = Type.fromInterned(ptr_info.child);
                                    if (child.zigTypeTag(self.zcu) == .array and new_place.has_pending_offset) {
                                        const arr_len = child.arrayLen(self.zcu);
                                        const s = new_place.pending_elem_offset;
                                        const sr: SliceRange = .{
                                            .start = s,
                                            .end = if (s) |sv| sv +| arr_len else null,
                                        };
                                        new_place.projs = try self.setTrailingSubslice(new_place.projs, .{ .subslice = sr });
                                        new_place.has_pending_offset = false;
                                    }
                                }
                            } else if (tag == .array_to_slice) {
                                if (ZestPlace.trailingSubslice(new_place) == null) {
                                    if (op_ty.zigTypeTag(self.zcu) == .pointer) {
                                        const child = op_ty.childType(self.zcu);
                                        if (child.zigTypeTag(self.zcu) == .array) {
                                            new_place.projs = try self.appendProj(new_place.projs, .{
                                                .subslice = .{ .start = 0, .end = child.arrayLen(self.zcu) },
                                            });
                                        }
                                    }
                                }
                            }
                            try out_places.append(self.arena, new_place);
                        }
                        try self.setInstPlaces(inst, out_places.items);

                        // Propagate stored borrows across compiler-generated const spill casts (`const s = list.items;`)
                        const unwrapped_res = unwrapOptAndErr(res_ty, self.zcu);
                        const first_base = base_places[0];
                        var entered_spill_prop = false;
                        if (self.isAliasCheckActive() and (tag == .ptr_cast or tag == .bit_cast or tag == .addrspace_cast) and
                            base_places.len == 1 and
                            first_base.root == .local_alloc and first_base.projs.len == 0 and
                            first_base.root.local_alloc < state.allocs.len and
                            first_base.root.local_alloc < self.allocs.items.len and
                            !self.allocs.items[first_base.root.local_alloc].has_dbg_name and
                            state.allocs[first_base.root.local_alloc].stored_borrows.len > 0 and
                            self.isLiveInFuture(inst, cur_pos))
                        {
                            entered_spill_prop = true;
                            const spill_aidx = first_base.root.local_alloc;
                            if (state.allocs[spill_aidx].spill_parent_insts.len > 0) {
                                (try self.getOrCreateInstVal(inst)).spill_parents = state.allocs[spill_aidx].spill_parent_insts;
                            }
                            if (self.isUnnamedCompilerParamSpillCast(inst, res_ty, spill_aidx, state.allocs[spill_aidx].stored_borrows)) {
                                const src_aidx = state.allocs[spill_aidx].spill_src_alloc orelse spill_aidx;
                                (try self.getOrCreateInstVal(inst)).alloc_borrow_src = src_aidx;
                            } else {
                                const forces_ro = self.ptrTypeForcesReadonly(res_ty);
                                var has_valid_sb = false;
                                for (state.allocs[spill_aidx].stored_borrows) |sb| {
                                    if (sb.is_mal_alias) continue;
                                    if (sb.place.root == .call_buf and sb.place.projs.len == 0) continue;
                                    has_valid_sb = true;
                                    break;
                                }
                                if (has_valid_sb) {
                                    const src_aidx = state.allocs[spill_aidx].spill_src_alloc orelse spill_aidx;
                                    (try self.getOrCreateInstVal(inst)).alloc_borrow_src = src_aidx;
                                    const check_spill_conflict = !self.isImmediateLoadChain(inst, cur_pos) and
                                        !self.isImmediateProjectionChain(inst, cur_pos) and
                                        !self.isUsedOnlyForMemcpyOrMemmove(inst, 0);
                                    if (check_spill_conflict) {
                                        self.pruneDeadBorrows(state, cur_pos);
                                        for (state.allocs[spill_aidx].stored_borrows) |sb| {
                                            if (sb.is_mal_alias) continue;
                                            if (sb.place.root == .call_buf and sb.place.projs.len == 0) continue;
                                            const eff_mut = if (forces_ro) false else sb.is_mut;
                                            try self.checkBorrowConflictEx(
                                                state,
                                                sb.place,
                                                eff_mut,
                                                sb.is_slice,
                                                inst.toRef(),
                                                false,
                                                false,
                                                false,
                                                null,
                                                null,
                                                cur_pos,
                                                report_errors,
                                            );
                                        }
                                    }
                                    for (state.allocs[spill_aidx].stored_borrows) |sb| {
                                        if (sb.is_mal_alias) continue;
                                        if (sb.place.root == .call_buf and sb.place.projs.len == 0) continue;
                                        try state.borrows.append(self.arena, .{
                                            .def_inst = inst,
                                            .parent_inst = op.toIndex(),
                                            .place = sb.place,
                                            .is_mut = if (forces_ro) false else sb.is_mut,
                                            .is_slice = sb.is_slice,
                                            .scope_inst = self.currentScopeInst(),
                                            .has_been_used = true,
                                            .loc = sb.loc,
                                            .spill_origin_inst = sb.parent_inst,
                                        });
                                    }
                                } else if (self.ptrTypeForcesReadonly(res_ty)) {
                                    entered_spill_prop = false;
                                }
                            }
                        }
                        if (!entered_spill_prop and self.isAliasCheckActive() and tag != .error_cast and
                            unwrapped_res.zigTypeTag(self.zcu) == .pointer and
                            unwrapped_res.ptrSize(self.zcu) != .many and
                            isTypedPtrOrSlice(res_ty, self.zcu) and
                            self.isLiveInFuture(inst, cur_pos) and
                            !self.isImmediateLoadChain(inst, cur_pos) and
                            !self.isImmediateProjectionChain(inst, cur_pos) and
                            !self.isUsedOnlyForMemcpyOrMemmove(inst, 0))
                        {
                            const copy_src_call = self.usedOnlyAsCopyOverlapSource(inst, 0);
                            const skip_copy_dest_ref: ?Air.Inst.Ref = if (copy_src_call) |cc| air.unwrapCall(cc).args[0] else null;
                            const is_mut = !op_is_readonly_mal and copy_src_call == null and isMutablePtrOrSlice(res_ty, self.zcu);
                            if (!(is_mut and self.isImmediateReadOnlyCoercionChain(inst, cur_pos))) {
                                self.pruneDeadBorrows(state, cur_pos);
                                for (out_places.items) |new_place| {
                                    if (ZestPlace.isUnadornedOwnedCallBuf(new_place)) continue;
                                    const is_slice = unwrapped_res.isSlice(self.zcu) or ZestPlace.hasTrailingRange(new_place);
                                    try self.checkBorrowConflictEx(
                                        state,
                                        new_place,
                                        is_mut,
                                        is_slice,
                                        op,
                                        false,
                                        false,
                                        false,
                                        null,
                                        skip_copy_dest_ref,
                                        cur_pos,
                                        report_errors,
                                    );
                                }
                                for (out_places.items) |new_place| {
                                    if (ZestPlace.isUnadornedOwnedCallBuf(new_place)) continue;
                                    const is_slice = unwrapped_res.isSlice(self.zcu) or ZestPlace.hasTrailingRange(new_place);
                                    try state.borrows.append(self.arena, .{
                                        .def_inst = inst,
                                        .parent_inst = op.toIndex(),
                                        .place = new_place,
                                        .is_mut = is_mut,
                                        .is_slice = is_slice,
                                        .scope_inst = self.currentScopeInst(),
                                        .has_been_used = true,
                                        .loc = self.currentLoc(),
                                    });
                                }
                            }
                        }
                    }
                },
                .slice_ptr => {
                    const op = data.ty_op.operand;
                    try self.propagateForwardVal(inst, op, .{});
                    const base_places = self.getPlaces(op);
                    if (base_places.len > 0) {
                        var out_places: std.ArrayList(Place) = .empty;
                        for (base_places) |base_place| {
                            var new_place = base_place;
                            new_place.has_pending_offset = true;
                            new_place.pending_elem_offset = if (ZestPlace.trailingSubslice(new_place)) |sr| sr.start else 0;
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

                    try self.propagateForwardVal(inst, op, .{});

                    const base_places = self.getPlaces(op);
                    if (base_places.len > 0) {
                        var out_places: std.ArrayList(Place) = .empty;
                        for (base_places) |base_place| {
                            var new_place = base_place;
                            new_place.projs = try self.appendProj(base_place.projs, .{ .field = field_idx });
                            new_place.has_pending_offset = false;
                            new_place.pending_elem_offset = null;
                            try out_places.append(self.arena, new_place);
                        }
                        try self.setInstPlaces(inst, out_places.items);

                        const res_ty = air.typeOfIndex(inst, ip);
                        const copy_src_call = self.usedOnlyAsCopyOverlapSource(inst, 0);
                        const skip_copy_dest_ref: ?Air.Inst.Ref = if (copy_src_call) |cc| air.unwrapCall(cc).args[0] else null;
                        const is_mut = isMutablePtrOrSlice(res_ty, self.zcu) and copy_src_call == null and !self.isUnnamedSliceFieldPtrReadOnly(inst);
                        if (self.isAliasCheckActive() and isTypedPtrOrSlice(res_ty, self.zcu) and
                            self.isLiveInFuture(inst, cur_pos) and
                            !self.isImmediateLoadChain(inst, cur_pos) and
                            !self.isImmediateProjectionChain(inst, cur_pos) and
                            !(is_mut and self.isImmediateReadOnlyCoercionChain(inst, cur_pos)) and
                            !self.isUsedOnlyForMemcpyOrMemmove(inst, 0))
                        {
                            const is_two_phase = is_mut and self.isTwoPhaseCandidate(inst, cur_pos);
                            self.pruneDeadBorrows(state, cur_pos);
                            for (out_places.items) |new_place| {
                                try self.checkBorrowConflictEx(
                                    state,
                                    new_place,
                                    is_mut,
                                    false,
                                    op,
                                    false,
                                    false,
                                    is_two_phase,
                                    null,
                                    skip_copy_dest_ref,
                                    cur_pos,
                                    report_errors,
                                );
                            }
                            for (out_places.items) |new_place| {
                                try state.borrows.append(self.arena, .{
                                    .def_inst = inst,
                                    .parent_inst = op.toIndex(),
                                    .place = new_place,
                                    .is_mut = is_mut,
                                    .is_slice = false,
                                    .scope_inst = self.currentScopeInst(),
                                    .has_been_used = true,
                                    .loc = self.currentLoc(),
                                    .is_two_phase = is_two_phase,
                                });
                            }
                        }
                    }
                },
                .ptr_add, .ptr_sub => {
                    const bin = air.extraData(Air.Bin, data.ty_pl.payload).data;
                    try self.propagateForwardVal(inst, bin.lhs, .{});
                    const base_places = self.getPlaces(bin.lhs);
                    if (base_places.len > 0) {
                        const delta = getConstU64(self.zcu, bin.rhs);
                        var out_places: std.ArrayList(Place) = .empty;
                        for (base_places) |base_place| {
                            var new_place = base_place;
                            const base_off: ?u64 = if (new_place.has_pending_offset)
                                new_place.pending_elem_offset
                            else if (ZestPlace.trailingSubslice(new_place)) |sr|
                                sr.start
                            else
                                0;
                            if (tag == .ptr_add) {
                                new_place.pending_elem_offset = if (base_off) |off| (if (delta) |d| off +| d else null) else null;
                            } else {
                                new_place.pending_elem_offset = if (base_off) |off| (if (delta) |d| (if (off >= d) off - d else null) else null) else null;
                            }
                            new_place.has_pending_offset = true;
                            try out_places.append(self.arena, new_place);
                        }
                        try self.setInstPlaces(inst, out_places.items);
                    }
                },
                .slice => {
                    const bin = air.extraData(Air.Bin, data.ty_pl.payload).data;
                    try self.propagateForwardVal(inst, bin.lhs, .{});
                    const base_places = self.getPlaces(bin.lhs);
                    if (base_places.len > 0) {
                        const len_const = getConstU64(self.zcu, bin.rhs);
                        var out_places: std.ArrayList(Place) = .empty;
                        for (base_places) |base_place| {
                            var new_place = base_place;
                            const s: ?u64 = if (new_place.has_pending_offset)
                                new_place.pending_elem_offset
                            else if (ZestPlace.trailingSubslice(new_place)) |sr|
                                sr.start
                            else
                                null;
                            const sr: SliceRange = .{
                                .start = s,
                                .end = if (s != null and len_const != null) s.? +| len_const.? else null,
                            };
                            new_place.projs = try self.setTrailingSubslice(new_place.projs, .{ .subslice = sr });
                            new_place.has_pending_offset = false;
                            new_place.pending_elem_offset = null;
                            try out_places.append(self.arena, new_place);
                        }
                        try self.setInstPlaces(inst, out_places.items);

                        const res_ty = air.typeOfIndex(inst, ip);
                        const copy_src_call = self.usedOnlyAsCopyOverlapSource(inst, 0);
                        const skip_copy_dest_ref: ?Air.Inst.Ref = if (copy_src_call) |cc| air.unwrapCall(cc).args[0] else null;
                        const is_mut = isMutablePtrOrSlice(res_ty, self.zcu) and copy_src_call == null;
                        if (self.isAliasCheckActive() and isTypedPtrOrSlice(res_ty, self.zcu) and
                            self.isLiveInFuture(inst, cur_pos) and
                            !self.isImmediateLoadChain(inst, cur_pos) and
                            !self.isImmediateProjectionChain(inst, cur_pos) and
                            !(is_mut and self.isImmediateReadOnlyCoercionChain(inst, cur_pos)) and
                            !self.isUsedOnlyForMemcpyOrMemmove(inst, 0))
                        {
                            self.pruneDeadBorrows(state, cur_pos);
                            for (out_places.items) |new_place| {
                                try self.checkBorrowConflictEx(
                                    state,
                                    new_place,
                                    is_mut,
                                    true,
                                    bin.lhs,
                                    false,
                                    false,
                                    false,
                                    null,
                                    skip_copy_dest_ref,
                                    cur_pos,
                                    report_errors,
                                );
                            }
                            for (out_places.items) |new_place| {
                                try state.borrows.append(self.arena, .{
                                    .def_inst = inst,
                                    .parent_inst = bin.lhs.toIndex(),
                                    .place = new_place,
                                    .is_mut = is_mut,
                                    .is_slice = true,
                                    .scope_inst = self.currentScopeInst(),
                                    .has_been_used = true,
                                    .loc = self.currentLoc(),
                                });
                            }
                        }
                    }
                },
                .ptr_elem_ptr, .slice_elem_ptr => {
                    const bin = air.extraData(Air.Bin, data.ty_pl.payload).data;
                    try self.propagateForwardVal(inst, bin.lhs, .{});

                    const res_ty = air.typeOfIndex(inst, ip);
                    const u_res_ty = unwrapOptAndErr(res_ty, self.zcu);
                    const is_subarray = isTypedPtrOrSlice(res_ty, self.zcu) and
                        u_res_ty.ptrSize(self.zcu) == .one and
                        u_res_ty.childType(self.zcu).zigTypeTag(self.zcu) == .array;
                    const base_places = self.getPlaces(bin.lhs);
                    if (base_places.len > 0) {
                        const idx_const = getConstU64(self.zcu, bin.rhs);
                        var has_cont_slice = false;
                        if (tag == .slice_elem_ptr) {
                            for (base_places) |bp| {
                                if (bp.is_container_slice) {
                                    has_cont_slice = true;
                                    break;
                                }
                            }
                        }
                        var out_places: std.ArrayList(Place) = .empty;
                        for (base_places) |bp| {
                            if (has_cont_slice and !bp.is_container_slice) continue;
                            var new_place = bp;
                            const base_start: ?u64 = if (bp.has_pending_offset)
                                bp.pending_elem_offset
                            else if (ZestPlace.trailingSubslice(bp)) |sr|
                                sr.start
                            else
                                0;
                            const sr: SliceRange = if (base_start != null and idx_const != null) blk: {
                                const elem = base_start.? +| idx_const.?;
                                break :blk .{ .start = elem, .end = elem +| 1 };
                            } else .{ .start = null, .end = null };
                            const proj: Projection = if (is_subarray) .{ .elem_subarray = sr } else .{ .subslice = sr };
                            new_place.projs = try self.setTrailingSubslice(bp.projs, proj);
                            new_place.has_pending_offset = false;
                            new_place.pending_elem_offset = null;
                            try out_places.append(self.arena, new_place);
                        }
                        try self.setInstPlaces(inst, out_places.items);

                        const is_mut = isMutablePtrOrSlice(res_ty, self.zcu);
                        if (self.isAliasCheckActive() and isTypedPtrOrSlice(res_ty, self.zcu) and
                            self.isLiveInFuture(inst, cur_pos) and
                            !self.isImmediateLoadChain(inst, cur_pos) and
                            !self.isImmediateProjectionChain(inst, cur_pos) and
                            !(is_mut and self.isImmediateReadOnlyCoercionChain(inst, cur_pos)) and
                            !self.isUsedOnlyForMemcpyOrMemmove(inst, 0))
                        {
                            const is_two_phase = is_mut and self.isTwoPhaseCandidate(inst, cur_pos);
                            self.pruneDeadBorrows(state, cur_pos);
                            for (out_places.items) |new_place| {
                                const is_slice = ZestPlace.hasTrailingRange(new_place);
                                try self.checkBorrowConflictEx(
                                    state,
                                    new_place,
                                    is_mut,
                                    is_slice,
                                    bin.lhs,
                                    false,
                                    false,
                                    is_two_phase,
                                    null,
                                    null,
                                    cur_pos,
                                    report_errors,
                                );
                            }
                            for (out_places.items) |new_place| {
                                const is_slice = ZestPlace.hasTrailingRange(new_place);
                                try state.borrows.append(self.arena, .{
                                    .def_inst = inst,
                                    .parent_inst = bin.lhs.toIndex(),
                                    .place = new_place,
                                    .is_mut = is_mut,
                                    .is_slice = is_slice,
                                    .scope_inst = self.currentScopeInst(),
                                    .has_been_used = true,
                                    .loc = self.currentLoc(),
                                    .is_two_phase = is_two_phase,
                                });
                            }
                        }
                    }
                },
                .select => {
                    const bin = air.extraData(Air.Bin, data.pl_op.payload).data;
                    const sel_ty = air.typeOfIndex(inst, ip);
                    var out: InstVal = .{};
                    try self.joinInstVal(&out, self.readRefValForJoin(bin.lhs, null), sel_ty);
                    try self.joinInstVal(&out, self.readRefValForJoin(bin.rhs, null), sel_ty);
                    out.spill_parents = try self.appendSpillParent(out.spill_parents, bin.lhs.toIndex());
                    out.spill_parents = try self.appendSpillParent(out.spill_parents, bin.rhs.toIndex());
                    try self.setInstVal(inst, out);

                    if (self.isAliasCheckActive() and isTypedPtrOrSlice(sel_ty, self.zcu) and
                        out.places.len > 0 and self.isLiveInFuture(inst, cur_pos) and
                        !self.isImmediateLoadChain(inst, cur_pos) and
                        !self.isUsedOnlyForMemcpyOrMemmove(inst, 0))
                    {
                        const copy_src_call = self.usedOnlyAsCopyOverlapSource(inst, 0);
                        const skip_copy_dest_ref: ?Air.Inst.Ref = if (copy_src_call) |cc| air.unwrapCall(cc).args[0] else null;
                        const is_mut = copy_src_call == null and isMutablePtrOrSlice(sel_ty, self.zcu);
                        if (!(is_mut and self.isImmediateReadOnlyCoercionChain(inst, cur_pos))) {
                            self.pruneDeadBorrows(state, cur_pos);
                            for (out.places) |rp| {
                                if (ZestPlace.isUnadornedOwnedCallBuf(rp)) continue;
                                const is_slice = unwrapOptAndErr(sel_ty, self.zcu).isSlice(self.zcu) or ZestPlace.hasTrailingRange(rp);
                                try self.checkBorrowConflictEx(
                                    state,
                                    rp,
                                    is_mut,
                                    is_slice,
                                    inst.toRef(),
                                    false,
                                    false,
                                    false,
                                    null,
                                    skip_copy_dest_ref,
                                    cur_pos,
                                    report_errors,
                                );
                            }
                            for (out.places) |rp| {
                                if (ZestPlace.isUnadornedOwnedCallBuf(rp)) continue;
                                const is_slice = unwrapOptAndErr(sel_ty, self.zcu).isSlice(self.zcu) or ZestPlace.hasTrailingRange(rp);
                                try state.borrows.append(self.arena, .{
                                    .def_inst = inst,
                                    .parent_inst = out.borrow_parent,
                                    .place = rp,
                                    .is_mut = is_mut,
                                    .is_slice = is_slice,
                                    .scope_inst = self.currentScopeInst(),
                                    .has_been_used = true,
                                    .loc = self.currentLoc(),
                                });
                            }
                        }
                    }
                },
                .aggregate_init => {
                    const agg_ty = data.ty_pl.ty;
                    const len = @as(usize, @intCast(agg_ty.arrayLen(self.zcu)));
                    const elems: []const Air.Inst.Ref = @ptrCast(air.extra.items[data.ty_pl.payload..][0..len]);
                    var acc: []const EscapeSource = &.{};
                    for (elems) |elem| {
                        acc = try self.mergeEscapeLists(acc, self.getEscape(elem));
                    }
                    try self.setInstVal(inst, .{
                        .escape = acc,
                        .agg_elems = elems,
                    });

                    if (self.isAliasCheckActive() and self.isLiveInFuture(inst, cur_pos)) {
                        var elem_caps: std.ArrayList(CallArgPlace) = .empty;
                        for (elems, 0..) |elem, elem_idx| {
                            try self.collectCallArgPlaces(state, elem, air.typeOf(elem, ip), &elem_caps, 0, @intCast(elem_idx));
                        }
                        if (report_errors) {
                            for (elem_caps.items, 0..) |ai, i| {
                                for (elem_caps.items[i + 1 ..]) |aj| {
                                    if (ai.arg_pos == aj.arg_pos) continue;
                                    if (ai.chunk_root != null and ai.chunk_root == aj.chunk_root and
                                        ai.chunk_idx != aj.chunk_idx) continue;
                                    if (!ai.is_mut and !aj.is_mut) continue;
                                    if (!ai.is_depth_overflow and !aj.is_depth_overflow and
                                        !ZestPlace.placesOverlapEx(ai.place, ai.is_mut, aj.place, aj.is_mut)) continue;
                                    if (ai.is_mut and aj.is_mut and ai.is_slice and aj.is_slice) {
                                        try self.reportAliasConflict(
                                            "zest.alias.slice_overlap",
                                            "overlapping mutable slices of the same buffer cannot coexist",
                                            self.currentLoc(),
                                            null,
                                        );
                                    }
                                    if (ai.is_mut and aj.is_mut) {
                                        try self.reportAliasConflict(
                                            "zest.alias.mut_mut",
                                            "cannot hold multiple live mutable borrows to overlapping memory",
                                            self.currentLoc(),
                                            null,
                                        );
                                    }
                                    try self.reportAliasConflict(
                                        "zest.alias.mut_shared",
                                        "cannot mutably borrow or write while a shared const borrow is still live",
                                        self.currentLoc(),
                                        null,
                                    );
                                }
                            }
                        }
                        for (elem_caps.items) |cap| {
                            try state.borrows.append(self.arena, .{
                                .def_inst = inst,
                                .parent_inst = cap.ref.toIndex(),
                                .place = cap.place,
                                .is_mut = cap.is_mut,
                                .is_slice = cap.is_slice,
                                .scope_inst = self.currentScopeInst(),
                                .has_been_used = true,
                                .loc = self.currentLoc(),
                            });
                        }
                    }
                },
                .union_init => {
                    const ui = air.extraData(Air.UnionInit, data.ty_pl.payload).data;
                    const single = try self.arena.alloc(Air.Inst.Ref, 1);
                    single[0] = ui.init;
                    try self.setInstVal(inst, .{
                        .escape = self.getEscape(ui.init),
                        .agg_elems = single,
                    });
                },
                .splat => {
                    const op = data.ty_op.operand;
                    const splat_ty = air.typeOfIndex(inst, ip);
                    const u_splat_ty = unwrapOptAndErr(splat_ty, self.zcu);
                    const agg_len: usize = if (!isPoisonOrNone(u_splat_ty) and
                        (u_splat_ty.zigTypeTag(self.zcu) == .array or u_splat_ty.zigTypeTag(self.zcu) == .vector))
                        (std.math.cast(usize, u_splat_ty.arrayLen(self.zcu)) orelse 1)
                    else
                        1;
                    const store_len: usize = if (agg_len > 0 and agg_len <= 64) agg_len else if (agg_len > 64) 2 else 1;
                    const elems = try self.arena.alloc(Air.Inst.Ref, store_len);
                    @memset(elems, op);
                    try self.setInstVal(inst, .{
                        .escape = self.getEscape(op),
                        .agg_elems = elems,
                        .arg_ptr = self.isArgPtr(op),
                        .global_ptr = self.getGlobalNav(op),
                    });
                },
                .array_elem_val => {
                    const lhs = data.bin_op.lhs;
                    const res_ty = air.typeOfIndex(inst, ip);
                    var out_esc: []const EscapeSource = &.{};
                    var out_places: []const Place = &.{};
                    var out_opaque_fp: []const OpaquePlace = &.{};
                    var out_split: ?SplitPair = null;
                    var out_nested_sp: []const StoredSplitPair = &.{};
                    var out_field_borrows: []const Borrow = &.{};
                    var out_out_slice_paths: []const ProjPath = &.{};
                    var opaque_mut = false;

                    const lhs_ofp = self.getOpaqueFieldPlaces(lhs);
                    if (lhs_ofp.len > 0) {
                        if (isTypedPtrOrSlice(res_ty, self.zcu)) {
                            out_places = try self.mergeOpaqueAsPlaces(out_places, lhs_ofp);
                            if (ZestPlace.opaquePlacesCanMutField(self.zcu, lhs_ofp, res_ty)) opaque_mut = true;
                        } else if (typeCanContainPtrOrSlice(res_ty, self.zcu)) {
                            out_opaque_fp = try self.mergeOpaquePlaceLists(
                                out_opaque_fp,
                                try ZestPlace.clampOpaquePlacesForType(self.arena, self.zcu, lhs_ofp, res_ty),
                            );
                        }
                    }

                    var out_arg = self.isArgPtr(lhs);
                    var out_global = self.getGlobalNav(lhs);
                    const idx_opt = getConstU64(self.zcu, data.bin_op.rhs);
                    if (lhs.toIndex()) |agg_inst| {
                        const agg_val = self.getInstVal(agg_inst);
                        if (agg_val.places.len > 0 and !isTypedPtrOrSlice(air.typeOf(lhs, ip), self.zcu) and
                            (isTypedPtrOrSlice(res_ty, self.zcu) or typeCanContainMutablePtrOrSlice(res_ty, self.zcu)))
                        {
                            const sr: SliceRange = if (idx_opt) |iv|
                                .{ .start = iv, .end = iv +| 1 }
                            else
                                .{ .start = null, .end = null };
                            for (agg_val.places) |ap| {
                                if (ap.root == .param) {
                                    const sub_p = try ZestPlace.appendProjToPlace(self.arena, ap, .{ .subslice = sr });
                                    const single = [1]Place{sub_p};
                                    out_places = try self.mergePlaceLists(out_places, &single);
                                }
                            }
                        }
                        if (agg_val.nested_split_pairs.len > 0) {
                            var shifted_nsps: std.ArrayList(StoredSplitPair) = .empty;
                            for (agg_val.nested_split_pairs) |nssp| {
                                if (nssp.projs.len > 0 and ZestPlace.projMatchesElemIndex(nssp.projs[0], idx_opt)) {
                                    if (nssp.projs.len == 1) {
                                        out_split = try self.mergeSplitPairs(out_split, nssp.pair);
                                    } else {
                                        try shifted_nsps.append(self.arena, .{
                                            .projs = nssp.projs[1..],
                                            .pair = nssp.pair,
                                        });
                                    }
                                }
                            }
                            if (shifted_nsps.items.len > 0) {
                                const m_nsp = try self.mergeStoredSplitPairs(out_nested_sp, shifted_nsps.items);
                                out_nested_sp = m_nsp.items;
                            }
                        }
                        if (agg_val.field_borrows.len > 0) {
                            var shifted_fbs: std.ArrayList(Borrow) = .empty;
                            for (agg_val.field_borrows) |fb| {
                                if (fb.stored_projs.len > 0 and ZestPlace.projMatchesElemIndex(fb.stored_projs[0], idx_opt)) {
                                    if (fb.stored_projs.len == 1) {
                                        if (fb.is_opaque_composite) {
                                            if (isTypedPtrOrSlice(res_ty, self.zcu)) {
                                                const single = [1]Place{fb.place};
                                                out_places = try self.mergePlaceLists(out_places, &single);
                                                if (!self.ptrTypeForcesReadonly(res_ty) and
                                                    (isMutablePtrOrSlice(res_ty, self.zcu) or fb.is_mut))
                                                {
                                                    opaque_mut = true;
                                                }
                                            } else if (typeCanContainPtrOrSlice(res_ty, self.zcu)) {
                                                const can_mut = typeCanContainMutablePtrOrSlice(res_ty, self.zcu);
                                                const single = [1]OpaquePlace{.{ .place = fb.place, .is_mut = fb.is_mut and can_mut }};
                                                out_opaque_fp = try self.mergeOpaquePlaceLists(out_opaque_fp, &single);
                                            }
                                        } else if (isTypedPtrOrSlice(res_ty, self.zcu) or
                                            ZestCommon.isOutSliceStructType(res_ty, self.zcu, .{}))
                                        {
                                            const single = [1]Place{fb.place};
                                            out_places = try self.mergePlaceLists(out_places, &single);
                                        }
                                    } else {
                                        var shifted = fb;
                                        shifted.stored_projs = fb.stored_projs[1..];
                                        try shifted_fbs.append(self.arena, shifted);
                                    }
                                }
                            }
                            if (shifted_fbs.items.len > 0) {
                                out_field_borrows = try self.mergeBorrowLists(out_field_borrows, shifted_fbs.items);
                            }
                        }
                        if (agg_val.out_slice_paths.len > 0) {
                            var shifted_osps: std.ArrayList(ProjPath) = .empty;
                            for (agg_val.out_slice_paths) |osp| {
                                if (osp.projs.len > 1 and ZestPlace.projMatchesElemIndex(osp.projs[0], idx_opt)) {
                                    try shifted_osps.append(self.arena, .{ .projs = osp.projs[1..] });
                                }
                            }
                            if (shifted_osps.items.len > 0) {
                                out_out_slice_paths = try self.mergeOutSlicePaths(out_out_slice_paths, shifted_osps.items);
                            }
                        }
                        if (agg_val.agg_elems.len > 0) {
                            const elems = agg_val.agg_elems;
                            const raw_arity = self.aggTypeArity(air.typeOf(lhs, ip), elems.len);
                            const arity: usize = if (raw_arity > 0 and elems.len % raw_arity == 0) raw_arity else elems.len;
                            if (idx_opt) |idx_u64| {
                                if (arity > 0 and idx_u64 < arity) {
                                    var k: usize = @intCast(idx_u64);
                                    while (k < elems.len) : (k += arity) {
                                        const elem = elems[k];
                                        out_esc = try self.mergeEscapeLists(out_esc, self.getEscape(elem));
                                        out_places = try self.mergePlaceLists(out_places, self.getPlaces(elem));
                                        out_opaque_fp = try self.mergeOpaquePlaceLists(out_opaque_fp, self.getOpaqueFieldPlaces(elem));
                                        out_split = try self.mergeSplitPairs(out_split, self.getSplitPair(elem));
                                        const m_nsp = try self.mergeStoredSplitPairs(out_nested_sp, self.getNestedSplitPairs(elem));
                                        out_nested_sp = m_nsp.items;
                                        out_field_borrows = try self.mergeBorrowLists(out_field_borrows, self.getFieldBorrows(elem));
                                        out_out_slice_paths = try self.mergeOutSlicePaths(out_out_slice_paths, self.getOutSlicePaths(elem));
                                        if (self.isArgPtr(elem)) out_arg = true;
                                        if (out_global == null) out_global = self.getGlobalNav(elem);
                                    }
                                }
                            } else {
                                for (elems) |elem| {
                                    out_esc = try self.mergeEscapeLists(out_esc, self.getEscape(elem));
                                    out_places = try self.mergePlaceLists(out_places, self.getPlaces(elem));
                                    out_opaque_fp = try self.mergeOpaquePlaceLists(out_opaque_fp, self.getOpaqueFieldPlaces(elem));
                                    out_split = try self.mergeSplitPairs(out_split, self.getSplitPair(elem));
                                    const m_nsp = try self.mergeStoredSplitPairs(out_nested_sp, self.getNestedSplitPairs(elem));
                                    out_nested_sp = m_nsp.items;
                                    out_field_borrows = try self.mergeBorrowLists(out_field_borrows, self.getFieldBorrows(elem));
                                    out_out_slice_paths = try self.mergeOutSlicePaths(out_out_slice_paths, self.getOutSlicePaths(elem));
                                    if (self.isArgPtr(elem)) out_arg = true;
                                    if (out_global == null) out_global = self.getGlobalNav(elem);
                                }
                            }
                        }
                    }

                    try self.setInstVal(inst, .{
                        .escape = if (out_esc.len > 0) out_esc else self.getEscape(lhs),
                        .places = out_places,
                        .opaque_field_places = out_opaque_fp,
                        .split_pair = out_split,
                        .nested_split_pairs = out_nested_sp,
                        .field_borrows = out_field_borrows,
                        .out_slice_paths = out_out_slice_paths,
                        .arg_ptr = out_arg,
                        .global_ptr = out_global,
                        .borrow_parent = lhs.toIndex(),
                    });
                    if (out_places.len > 0) {
                        try self.setInstPlaces(inst, out_places);
                        if (self.isAliasCheckActive() and isTypedPtrOrSlice(res_ty, self.zcu) and
                            self.isLiveInFuture(inst, cur_pos) and
                            !self.isUsedOnlyForMemcpyOrMemmove(inst, 0))
                        {
                            const is_mut = isMutablePtrOrSlice(res_ty, self.zcu) or opaque_mut;
                            self.pruneDeadBorrows(state, cur_pos);
                            for (out_places) |part_place| {
                                const is_slice = unwrapOptAndErr(res_ty, self.zcu).isSlice(self.zcu) or ZestPlace.hasTrailingRange(part_place);
                                try self.checkBorrowConflict(
                                    state,
                                    part_place,
                                    is_mut,
                                    is_slice,
                                    lhs,
                                    false,
                                    false,
                                    cur_pos,
                                    report_errors,
                                );
                            }
                            for (out_places) |part_place| {
                                const is_slice = unwrapOptAndErr(res_ty, self.zcu).isSlice(self.zcu) or ZestPlace.hasTrailingRange(part_place);
                                try state.borrows.append(self.arena, .{
                                    .def_inst = inst,
                                    .parent_inst = lhs.toIndex(),
                                    .place = part_place,
                                    .is_mut = is_mut,
                                    .is_slice = is_slice,
                                    .scope_inst = self.currentScopeInst(),
                                    .has_been_used = true,
                                    .loc = self.currentLoc(),
                                });
                            }
                        }
                    }
                },
                .agg_field_val => {
                    const sf = air.extraData(Air.StructField, data.ty_pl.payload).data;
                    if (sf.struct_operand.toIndex()) |agg_inst| {
                        const agg_val = self.getInstVal(agg_inst);
                        const res_ty = air.typeOfIndex(inst, ip);
                        var out_places: []const Place = &.{};
                        var out_opaque_fp: []const OpaquePlace = &.{};
                        var out_esc: []const EscapeSource = self.getEscape(sf.struct_operand);
                        var out_arg = self.isArgPtr(sf.struct_operand);
                        var out_global = self.getGlobalNav(sf.struct_operand);
                        var out_split: ?SplitPair = null;
                        var out_nested_sp: std.ArrayList(StoredSplitPair) = .empty;
                        var out_field_borrows: std.ArrayList(Borrow) = .empty;
                        var out_out_slice_paths: std.ArrayList(ProjPath) = .empty;
                        var out_alloc_borrow_src: ?u32 = null;
                        var saw_split_part = false;
                        var split_is_mut = false;
                        var opaque_mut = false;

                        if (agg_val.split_pair) |sp| {
                            if (sf.field_index == 0 or sf.field_index == 1) {
                                const part_places = if (sf.field_index == 0) sp.left else sp.right;
                                out_places = try self.mergePlaceLists(out_places, part_places);
                                saw_split_part = true;
                                split_is_mut = sp.is_mut;
                            }
                        }
                        const agg_ty = air.typeOf(sf.struct_operand, ip);
                        const is_al_items = isArrayListStruct(agg_ty, self.zcu) and sf.field_index == 0 and isTypedPtrOrSlice(res_ty, self.zcu) and res_ty.isSlice(self.zcu);
                        if (agg_val.places.len > 0 and !isTypedPtrOrSlice(agg_ty, self.zcu) and
                            (isTypedPtrOrSlice(res_ty, self.zcu) or typeCanContainMutablePtrOrSlice(res_ty, self.zcu)))
                        {
                            for (agg_val.places) |ap| {
                                if (ap.root == .param) {
                                    const sub_p = try ZestPlace.appendProjToPlace(self.arena, ap, .{ .field = sf.field_index });
                                    const single = [1]Place{sub_p};
                                    out_places = try self.mergePlaceLists(out_places, &single);
                                }
                            }
                        }
                        if (agg_val.opaque_field_places.len > 0) {
                            const ofp = agg_val.opaque_field_places;
                            if (is_al_items) {
                                for (ofp) |op| {
                                    var cont_p = try ZestPlace.appendProjToPlace(self.arena, op.place, .{ .field = 0 });
                                    cont_p.is_container_slice = true;
                                    const single = [1]Place{cont_p};
                                    out_places = try self.mergePlaceLists(out_places, &single);
                                    if (ZestPlace.opaquePlacesCanMutField(self.zcu, ofp, res_ty)) opaque_mut = true;
                                }
                            } else if (isTypedPtrOrSlice(res_ty, self.zcu)) {
                                out_places = try self.mergeOpaqueAsPlaces(out_places, ofp);
                                if (ZestPlace.opaquePlacesCanMutField(self.zcu, ofp, res_ty)) opaque_mut = true;
                            } else if (typeCanContainPtrOrSlice(res_ty, self.zcu)) {
                                out_opaque_fp = try self.mergeOpaquePlaceLists(
                                    out_opaque_fp,
                                    try ZestPlace.clampOpaquePlacesForType(self.arena, self.zcu, ofp, res_ty),
                                );
                            }
                        }
                        for (agg_val.nested_split_pairs) |nssp| {
                            if (nssp.projs.len > 0 and nssp.projs[0] == .field and nssp.projs[0].field == sf.field_index) {
                                if (nssp.projs.len == 1) {
                                    out_split = try self.mergeSplitPairs(out_split, nssp.pair);
                                } else {
                                    try out_nested_sp.append(self.arena, .{
                                        .projs = nssp.projs[1..],
                                        .pair = nssp.pair,
                                    });
                                }
                            }
                        }
                        for (agg_val.field_borrows) |fb| {
                            if (fb.stored_projs.len > 0 and fb.stored_projs[0] == .field and fb.stored_projs[0].field == sf.field_index) {
                                if (fb.stored_projs.len == 1) {
                                    if (fb.is_opaque_composite) {
                                        if (isTypedPtrOrSlice(res_ty, self.zcu)) {
                                            const single = [1]Place{fb.place};
                                            out_places = try self.mergePlaceLists(out_places, &single);
                                            if (!self.ptrTypeForcesReadonly(res_ty) and
                                                (isMutablePtrOrSlice(res_ty, self.zcu) or fb.is_mut))
                                            {
                                                opaque_mut = true;
                                            }
                                        } else if (typeCanContainPtrOrSlice(res_ty, self.zcu)) {
                                            const can_mut = typeCanContainMutablePtrOrSlice(res_ty, self.zcu);
                                            const single = [1]OpaquePlace{.{ .place = fb.place, .is_mut = fb.is_mut and can_mut }};
                                            out_opaque_fp = try self.mergeOpaquePlaceLists(out_opaque_fp, &single);
                                        }
                                    } else if (isTypedPtrOrSlice(res_ty, self.zcu) or
                                        ZestCommon.isOutSliceStructType(res_ty, self.zcu, .{}))
                                    {
                                        const single = [1]Place{fb.place};
                                        out_places = try self.mergePlaceLists(out_places, &single);
                                    }
                                } else {
                                    var shifted = fb;
                                    shifted.stored_projs = fb.stored_projs[1..];
                                    try out_field_borrows.append(self.arena, shifted);
                                }
                            }
                        }
                        for (agg_val.out_slice_paths) |osp| {
                            if (osp.projs.len > 0 and osp.projs[0] == .field and osp.projs[0].field == sf.field_index) {
                                try out_out_slice_paths.append(self.arena, .{ .projs = osp.projs[1..] });
                            }
                        }
                        if (agg_val.agg_elems.len > 0) {
                            const elems = agg_val.agg_elems;
                            const raw_arity = self.aggTypeArity(air.typeOf(sf.struct_operand, ip), elems.len);
                            const arity: usize = if (raw_arity > 0 and elems.len % raw_arity == 0) raw_arity else elems.len;
                            if (arity > 0) {
                                for (elems, 0..) |elem, k| {
                                    if (k % arity == sf.field_index) {
                                        out_esc = try self.mergeEscapeLists(out_esc, self.getEscape(elem));
                                        out_places = try self.mergePlaceLists(out_places, self.getPlaces(elem));
                                        out_opaque_fp = try self.mergeOpaquePlaceLists(out_opaque_fp, self.getOpaqueFieldPlaces(elem));
                                        out_split = try self.mergeSplitPairs(out_split, self.getSplitPair(elem));
                                        for (self.getNestedSplitPairs(elem)) |nssp| {
                                            try out_nested_sp.append(self.arena, nssp);
                                        }
                                        for (self.getFieldBorrows(elem)) |fb| {
                                            try out_field_borrows.append(self.arena, fb);
                                        }
                                        for (self.getOutSlicePaths(elem)) |osp| {
                                            try out_out_slice_paths.append(self.arena, osp);
                                        }
                                        if (self.isArgPtr(elem)) out_arg = true;
                                        if (out_global == null) out_global = self.getGlobalNav(elem);
                                        if (typeCanContainPtrOrSlice(res_ty, self.zcu)) {
                                            if (elem.toIndex()) |ei| {
                                                if (self.getInstVal(ei).alloc_borrow_src) |sa| {
                                                    out_alloc_borrow_src = sa;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        try self.setInstVal(inst, .{
                            .escape = out_esc,
                            .places = out_places,
                            .opaque_field_places = out_opaque_fp,
                            .split_pair = out_split,
                            .nested_split_pairs = out_nested_sp.items,
                            .field_borrows = out_field_borrows.items,
                            .out_slice_paths = out_out_slice_paths.items,
                            .arg_ptr = out_arg,
                            .global_ptr = out_global,
                            .borrow_parent = agg_inst,
                            .alloc_borrow_src = out_alloc_borrow_src,
                        });

                        if (out_places.len > 0) {
                            try self.setInstPlaces(inst, out_places);
                            if (self.isAliasCheckActive() and isTypedPtrOrSlice(res_ty, self.zcu) and
                                self.isLiveInFuture(inst, cur_pos) and
                                !self.isUsedOnlyForMemcpyOrMemmove(inst, 0))
                            {
                                const is_mut = isMutablePtrOrSlice(res_ty, self.zcu) or opaque_mut;
                                self.pruneDeadBorrows(state, cur_pos);
                                for (out_places) |part_place| {
                                    const is_slice = saw_split_part or unwrapOptAndErr(res_ty, self.zcu).isSlice(self.zcu) or ZestPlace.hasTrailingRange(part_place);
                                    try self.checkBorrowConflict(
                                        state,
                                        part_place,
                                        is_mut,
                                        is_slice,
                                        sf.struct_operand,
                                        false,
                                        false,
                                        cur_pos,
                                        report_errors,
                                    );
                                }
                                for (out_places) |part_place| {
                                    const is_slice = saw_split_part or unwrapOptAndErr(res_ty, self.zcu).isSlice(self.zcu) or ZestPlace.hasTrailingRange(part_place);
                                    try state.borrows.append(self.arena, .{
                                        .def_inst = inst,
                                        .parent_inst = agg_inst,
                                        .place = part_place,
                                        .is_mut = is_mut,
                                        .is_slice = is_slice,
                                        .scope_inst = self.currentScopeInst(),
                                        .has_been_used = true,
                                        .loc = self.currentLoc(),
                                    });
                                }
                            }
                        }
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
                    try self.checkEscapeOnStore(state, lhs, rhs, report_errors);

                    self.activateTwoPhaseChain(state, lhs);

                    const dst_places = self.getPlaces(lhs);
                    const is_may_alias = dst_places.len > 1;
                    self.pruneDeadBorrows(state, cur_pos);
                    for (dst_places) |dst_place| {
                        try self.checkBorrowConflict(
                            state,
                            dst_place,
                            true,
                            false,
                            lhs,
                            true,
                            false,
                            cur_pos,
                            report_errors,
                        );
                        // Mark any NamedDirectBorrow on this alloc as used
                        if (dst_place.root == .local_alloc) {
                            for (state.borrows.items) |*b| {
                                if (b.def_inst == null and b.place.root == .local_alloc and
                                    b.place.root.local_alloc == dst_place.root.local_alloc)
                                {
                                    b.has_been_used = true;
                                }
                            }
                        }

                        const is_al_elem_slot = dst_place.is_container_slice or
                            (dst_place.root == .local_alloc and dst_place.projs.len >= 1 and
                                dst_place.projs[0] == .field and dst_place.projs[0].field == 0 and
                                (if (self.allocChildType(dst_place.root.local_alloc)) |act| isArrayListStruct(act, self.zcu) else false));
                        // Before checking rhs borrow conflicts, retire the overwritten slot's own prior stored_borrow/split_pair
                        if (!is_may_alias and dst_place.root == .local_alloc and !is_al_elem_slot) {
                            const aidx = dst_place.root.local_alloc;
                            if (aidx < state.allocs.len and ZestPlace.isExactStoredProjs(dst_place.projs)) {
                                const alloc_inst = self.allocs.items[aidx].inst;
                                const dst_projs = dst_place.projs;
                                if (dst_projs.len == 0) {
                                    state.allocs[aidx].stored_borrows = &.{};
                                    state.allocs[aidx].stored_field_places = &.{};
                                    state.allocs[aidx].stored_opaque_field_places = &.{};
                                    state.allocs[aidx].stored_split_pairs = &.{};
                                    state.allocs[aidx].out_slice_paths = &.{};
                                    state.allocs[aidx].is_out_slice = false;
                                    var b_write: usize = 0;
                                    for (state.borrows.items) |b| {
                                        if (b.def_inst == alloc_inst) continue;
                                        state.borrows.items[b_write] = b;
                                        b_write += 1;
                                    }
                                    state.borrows.items.len = b_write;
                                } else {
                                    if (state.allocs[aidx].stored_borrows.len > 0) {
                                        var kept: std.ArrayList(Borrow) = .empty;
                                        for (state.allocs[aidx].stored_borrows) |sb| {
                                            if (ZestPlace.projsHasPrefix(dst_projs, sb.stored_projs)) continue;
                                            try kept.append(self.arena, sb);
                                        }
                                        state.allocs[aidx].stored_borrows = kept.items;
                                    }
                                    var b_write: usize = 0;
                                    for (state.borrows.items) |b| {
                                        if (b.def_inst == alloc_inst and ZestPlace.projsHasPrefix(dst_projs, b.stored_projs)) continue;
                                        state.borrows.items[b_write] = b;
                                        b_write += 1;
                                    }
                                    state.borrows.items.len = b_write;
                                    if (state.allocs[aidx].stored_field_places.len > 0) {
                                        var kept_fp: std.ArrayList(StoredPlace) = .empty;
                                        for (state.allocs[aidx].stored_field_places) |sfp| {
                                            if (ZestPlace.projsHasPrefix(dst_projs, sfp.projs)) continue;
                                            try kept_fp.append(self.arena, sfp);
                                        }
                                        state.allocs[aidx].stored_field_places = kept_fp.items;
                                    }
                                    if (state.allocs[aidx].out_slice_paths.len > 0) {
                                        var kept_osp: std.ArrayList(ProjPath) = .empty;
                                        for (state.allocs[aidx].out_slice_paths) |osp| {
                                            if (ZestPlace.projsHasPrefix(dst_projs, osp.projs)) continue;
                                            try kept_osp.append(self.arena, osp);
                                        }
                                        state.allocs[aidx].out_slice_paths = kept_osp.items;
                                    }
                                    if (state.allocs[aidx].stored_split_pairs.len > 0) {
                                        var kept_sp: std.ArrayList(StoredSplitPair) = .empty;
                                        var mat_sb: std.ArrayList(Borrow) = .empty;
                                        for (state.allocs[aidx].stored_split_pairs) |ssp| {
                                            if (ZestPlace.projsHasPrefix(dst_projs, ssp.projs)) continue;
                                            if (ssp.projs.len < dst_projs.len and ZestPlace.projsHasPrefix(ssp.projs, dst_projs)) {
                                                if (dst_projs[ssp.projs.len] == .field) {
                                                    const side_idx = dst_projs[ssp.projs.len].field;
                                                    if (side_idx == 0 or side_idx == 1) {
                                                        const other_side: u32 = 1 - side_idx;
                                                        const surviving = if (other_side == 0) ssp.pair.left else ssp.pair.right;
                                                        try self.appendSplitSideBorrows(&mat_sb, surviving, ssp.pair.is_mut, null, ssp.projs, other_side);
                                                        if (dst_projs.len > ssp.projs.len + 1) {
                                                            const partial = if (side_idx == 0) ssp.pair.left else ssp.pair.right;
                                                            try self.appendSplitSideBorrows(&mat_sb, partial, ssp.pair.is_mut, null, ssp.projs, side_idx);
                                                        }
                                                        continue;
                                                    }
                                                }
                                            }
                                            try kept_sp.append(self.arena, ssp);
                                        }
                                        state.allocs[aidx].stored_split_pairs = kept_sp.items;
                                        if (mat_sb.items.len > 0) {
                                            state.allocs[aidx].stored_borrows = try self.mergeBorrowLists(
                                                state.allocs[aidx].stored_borrows,
                                                mat_sb.items,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // If storing a typed pointer/slice into a named slot or partial field, check rhs for borrow conflicts
                    const rhs_ty = air.typeOf(rhs, ip);
                    if (isTypedPtrOrSlice(rhs_ty, self.zcu)) {
                        var should_check_rhs = dst_places.len == 0;
                        for (dst_places) |dp| {
                            if (dp.root != .local_alloc or
                                dp.projs.len > 0 or
                                (dp.root.local_alloc < self.allocs.items.len and
                                    self.allocs.items[dp.root.local_alloc].has_dbg_name))
                            {
                                should_check_rhs = true;
                                break;
                            }
                        }
                        if (should_check_rhs) {
                            self.pruneDeadBorrows(state, cur_pos);
                            for (self.getPlaces(rhs)) |rp| {
                                try self.checkBorrowConflict(
                                    state,
                                    rp,
                                    isMutablePtrOrSlice(rhs_ty, self.zcu),
                                    unwrapOptAndErr(rhs_ty, self.zcu).isSlice(self.zcu) or ZestPlace.hasTrailingRange(rp),
                                    rhs,
                                    false,
                                    false,
                                    cur_pos,
                                    report_errors,
                                );
                            }
                        }
                    }

                    // Update alloc stored escape provenance, place, global target, and stored borrows
                    const rhs_is_out_slice = ZestCommon.isOutSliceStructType(rhs_ty, self.zcu, .{});
                    const rhs_ofp = self.getOpaqueFieldPlaces(rhs);
                    for (dst_places) |dst_place| {
                        if (dst_place.root != .local_alloc) continue;
                        const aidx = dst_place.root.local_alloc;
                        if (aidx >= state.allocs.len) continue;
                        const rhs_esc = self.getEscape(rhs);
                        const is_whole = !is_may_alias and dst_place.projs.len == 0;
                        const has_name = aidx < self.allocs.items.len and self.allocs.items[aidx].has_dbg_name;
                        const rhs_places = self.getPlaces(rhs);

                        if (is_whole) {
                            state.allocs[aidx].escape_provs = rhs_esc;
                            state.allocs[aidx].arg_target = self.isArgPtr(rhs);
                            state.allocs[aidx].global_target = self.getGlobalNav(rhs);
                            state.allocs[aidx].stored_places = rhs_places;
                            state.allocs[aidx].stored_opaque_field_places = rhs_ofp;
                            state.allocs[aidx].is_out_slice = rhs_is_out_slice;
                            state.allocs[aidx].spill_parent_insts = if (!has_name) blk_sp: {
                                if (rhs.toIndex()) |ri| {
                                    const single_sp = try self.arena.alloc(Air.Inst.Index, 1);
                                    single_sp[0] = ri;
                                    break :blk_sp single_sp;
                                }
                                break :blk_sp &.{};
                            } else &.{};
                            state.allocs[aidx].spill_src_alloc = if (!has_name) blk: {
                                var cur_ref = rhs.toIndex();
                                var guard: usize = 0;
                                while (cur_ref) |ri| : (guard += 1) {
                                    const rv = self.getInstVal(ri);
                                    if (rv.alloc_borrow_src) |sa| break :blk sa;
                                    if (self.alloc_indices.get(ri)) |ca| {
                                        if (ca < state.allocs.len and
                                            (state.allocs[ca].is_out_slice or
                                                state.allocs[ca].out_slice_paths.len > 0 or
                                                state.allocs[ca].stored_split_pairs.len > 0))
                                        {
                                            break :blk ca;
                                        }
                                    }
                                    if (guard >= 16) break;
                                    cur_ref = rv.borrow_parent;
                                }
                                break :blk null;
                            } else null;
                        } else {
                            state.allocs[aidx].escape_provs = try self.mergeEscapeLists(
                                state.allocs[aidx].escape_provs,
                                rhs_esc,
                            );
                            if (self.isArgPtr(rhs)) state.allocs[aidx].arg_target = true;
                            if (state.allocs[aidx].global_target == null) {
                                state.allocs[aidx].global_target = self.getGlobalNav(rhs);
                            }
                            if (rhs_is_out_slice) state.allocs[aidx].is_out_slice = true;
                            if (is_may_alias and dst_place.projs.len == 0) {
                                state.allocs[aidx].stored_places = try self.mergePlaceLists(
                                    state.allocs[aidx].stored_places,
                                    rhs_places,
                                );
                                state.allocs[aidx].stored_opaque_field_places = try self.mergeOpaquePlaceLists(
                                    state.allocs[aidx].stored_opaque_field_places,
                                    rhs_ofp,
                                );
                            }
                        }

                        const is_al_elem_store = dst_place.is_container_slice or
                            (dst_place.projs.len >= 1 and dst_place.projs[0] == .field and dst_place.projs[0].field == 0 and
                                (if (self.allocChildType(aidx)) |act| isArrayListStruct(act, self.zcu) else false));
                        if (is_al_elem_store) {
                            if (typeCanContainPtrOrSlice(rhs_ty, self.zcu)) {
                                const elem_info = try self.collectContainerElemInfo(state, rhs, false);
                                const target = [1]Place{.{ .root = .{ .local_alloc = aidx } }};
                                try self.recordContainerElemIntoPlaces(state, &target, elem_info);
                            }
                        } else if (ZestPlace.isExactStoredProjs(dst_place.projs)) {
                            const slot_ty_opt = self.slotTypeAtProjs(aidx, dst_place.projs);
                            const is_single_subarray_store = if (slot_ty_opt) |st| blk: {
                                if (rhs_ty.zigTypeTag(self.zcu) != .array or rhs_ty.arrayLen(self.zcu) != 1) break :blk false;
                                const u_rhs = unwrapOptAndErr(rhs_ty, self.zcu);
                                const u_rhs_elem = unwrapOptAndErr(rhs_ty.childType(self.zcu), self.zcu);
                                const u_slot = unwrapOptAndErr(st, self.zcu);
                                break :blk u_rhs.toIntern() != u_slot.toIntern() and u_rhs_elem.toIntern() == u_slot.toIntern();
                            } else false;
                            if (is_single_subarray_store) {
                                try self.storeSingleArrayElemRef(
                                    state,
                                    aidx,
                                    dst_place.projs,
                                    rhs,
                                    slot_ty_opt.?,
                                    cur_pos,
                                );
                            } else {
                                try self.storeCompositeRef(
                                    state,
                                    aidx,
                                    dst_place.projs,
                                    rhs,
                                    rhs_ty,
                                    true,
                                    cur_pos,
                                    0,
                                );
                            }
                        } else {
                            try self.storeOpaqueCompositeRef(
                                state,
                                aidx,
                                dst_place.projs,
                                rhs,
                                rhs_ty,
                                true,
                            );
                        }
                    }
                },
                .memset, .memset_safe => {
                    const lhs = data.bin_op.lhs;
                    const rhs = data.bin_op.rhs;
                    try self.checkEscapeOnStore(state, lhs, rhs, report_errors);
                    self.pruneDeadBorrows(state, cur_pos);
                    for (self.getPlaces(lhs)) |dst_place| {
                        try self.checkBorrowConflict(
                            state,
                            dst_place,
                            true,
                            air.typeOf(lhs, ip).isSlice(self.zcu),
                            lhs,
                            true,
                            false,
                            cur_pos,
                            report_errors,
                        );
                        if (dst_place.root == .local_alloc and dst_place.root.local_alloc < state.allocs.len) {
                            const aidx = dst_place.root.local_alloc;
                            state.allocs[aidx].escape_provs = try self.mergeEscapeLists(
                                state.allocs[aidx].escape_provs,
                                self.getEscape(rhs),
                            );
                            if (self.isArgPtr(rhs)) state.allocs[aidx].arg_target = true;
                            if (state.allocs[aidx].global_target == null) {
                                state.allocs[aidx].global_target = self.getGlobalNav(rhs);
                            }
                        }
                    }
                },
                .memcpy, .memmove => {
                    const lhs = data.bin_op.lhs;
                    const rhs = data.bin_op.rhs;
                    const dst_places = self.getPlaces(lhs);
                    const src_places = self.getPlaces(rhs);
                    if (tag == .memcpy and report_errors and self.isAliasCheckActive()) {
                        for (dst_places) |dp| {
                            for (src_places) |sp| {
                                if (ZestPlace.placesOverlap(dp, sp)) {
                                    try self.reportAliasConflict(
                                        "zest.alias.memcpy_overlap",
                                        "@memcpy source and destination slices overlap",
                                        self.currentLoc(),
                                        null,
                                    );
                                }
                            }
                        }
                    }
                    // Escape propagation and destination escape check for pointer-bearing memcpy/memmove
                    self.pruneDeadBorrows(state, cur_pos);
                    for (dst_places) |dp| {
                        try self.checkBorrowConflict(state, dp, true, false, lhs, true, false, cur_pos, report_errors);
                    }
                    for (src_places) |sp| {
                        try self.checkBorrowConflict(
                            state,
                            sp,
                            false,
                            air.typeOf(rhs, ip).isSlice(self.zcu),
                            rhs,
                            false,
                            false,
                            cur_pos,
                            report_errors,
                        );
                    }
                    try self.propagatePtrBearingCopy(state, lhs, rhs, report_errors);
                },
                .set_union_tag => {
                    const lhs = data.bin_op.lhs;
                    if (report_errors and self.isAliasCheckActive()) {
                        self.pruneDeadBorrows(state, cur_pos);
                        for (self.getPlaces(lhs)) |dst_place| {
                            for (state.borrows.items) |b| {
                                if (b.def_inst) |di| {
                                    if (!self.isLiveInFuture(di, cur_pos)) continue;
                                }
                                if (ZestPlace.placesOverlap(b.place, dst_place) and
                                    b.place.projs.len > dst_place.projs.len)
                                {
                                    try self.reportAliasConflict(
                                        "zest.alias.union_tag_change",
                                        "cannot change active tag of union while its payload is borrowed",
                                        self.currentLoc(),
                                        b.loc,
                                    );
                                }
                            }
                            for (state.allocs, 0..) |as, aidx| {
                                if (as.stored_borrows.len == 0) continue;
                                if (aidx >= self.allocs.items.len) continue;
                                if (!self.allocs.items[aidx].has_dbg_name) continue;
                                if (!self.isLiveInFuture(self.allocs.items[aidx].inst, cur_pos)) continue;
                                for (as.stored_borrows) |sb| {
                                    if (ZestPlace.placesOverlap(sb.place, dst_place) and
                                        sb.place.projs.len > dst_place.projs.len)
                                    {
                                        try self.reportAliasConflict(
                                            "zest.alias.union_tag_change",
                                            "cannot change active tag of union while its payload is borrowed",
                                            self.currentLoc(),
                                            sb.loc,
                                        );
                                    }
                                }
                            }
                        }
                    }
                },
                .atomic_rmw => {
                    const ptr = data.pl_op.operand;
                    const rmw = air.extraData(Air.AtomicRmw, data.pl_op.payload).data;
                    try self.checkEscapeOnStore(state, ptr, rmw.operand, report_errors);
                    self.pruneDeadBorrows(state, cur_pos);
                    for (self.getPlaces(ptr)) |dst_place| {
                        try self.checkBorrowConflict(state, dst_place, true, false, ptr, true, false, cur_pos, report_errors);
                    }
                },
                .cmpxchg_weak, .cmpxchg_strong => {
                    const cx = air.extraData(Air.Cmpxchg, data.ty_pl.payload).data;
                    try self.checkEscapeOnStore(state, cx.ptr, cx.new_value, report_errors);
                    self.pruneDeadBorrows(state, cur_pos);
                    for (self.getPlaces(cx.ptr)) |dst_place| {
                        try self.checkBorrowConflict(state, dst_place, true, false, cx.ptr, true, false, cur_pos, report_errors);
                    }
                },

                // Memory reads
                .load, .atomic_load => {
                    const ptr = if (tag == .load) data.ty_op.operand else data.atomic_load.ptr;
                    const res_ty = air.typeOfIndex(inst, ip);
                    const ptr_places = self.getPlaces(ptr);
                    var load_val: InstVal = .{};
                    if (ptr.toIndex()) |p_inst| {
                        const ptr_ty = air.typeOf(ptr, ip);
                        var has_two_named_aliases = false;
                        if (self.dbg_val_named_insts.contains(p_inst) and
                            !isMutablePtrOrSlice(ptr_ty, self.zcu) and
                            self.isLiveInFuture(p_inst, cur_pos) and
                            typeCanContainMutablePtrOrSlice(res_ty, self.zcu))
                        {
                            for (ptr_places) |pp| {
                                if (pp.root == .local_alloc and pp.projs.len == 0 and pp.root.local_alloc < state.allocs.len) {
                                    const aidx = pp.root.local_alloc;
                                    const is_named = aidx < self.allocs.items.len and self.allocs.items[aidx].has_dbg_name;
                                    if (!is_named) {
                                        for (state.allocs[aidx].spill_parent_insts) |spi| {
                                            if (self.dbg_val_named_insts.contains(spi)) {
                                                has_two_named_aliases = true;
                                                break;
                                            }
                                        }
                                    }
                                }
                                if (has_two_named_aliases) break;
                            }
                        }
                        var skip_parent_for_spill_alias = false;
                        if (has_two_named_aliases and self.isReadOnlySliceVal(inst, 0)) {
                            const pidx = @backingInt(p_inst);
                            if (pidx < self.use_offsets.len - 1) {
                                const ustart = self.use_offsets[pidx];
                                const uend = self.use_offsets[pidx + 1];
                                for (self.use_positions[ustart..uend]) |upos| {
                                    if (upos <= cur_pos or upos >= self.pos_to_inst.len) continue;
                                    const u_inst = self.pos_to_inst[upos];
                                    const utag = tags[@backingInt(u_inst)];
                                    if ((utag == .load or utag == .atomic_load) and self.isReadOnlySliceVal(u_inst, 0)) {
                                        skip_parent_for_spill_alias = true;
                                    } else {
                                        skip_parent_for_spill_alias = false;
                                        break;
                                    }
                                }
                            }
                        }
                        if (!skip_parent_for_spill_alias) {
                            load_val.borrow_parent = p_inst;
                        }
                    }

                    var loaded_places: []const Place = &.{};
                    var loaded_opaque_fp: []const OpaquePlace = &.{};
                    var loaded_split_pair: ?SplitPair = null;
                    var loaded_nested_sp: std.ArrayList(StoredSplitPair) = .empty;
                    var loaded_field_borrows: std.ArrayList(Borrow) = .empty;
                    var loaded_out_slice_paths: std.ArrayList(ProjPath) = .empty;
                    var saw_split_part = false;
                    var saw_stored_slice = false;
                    var saw_stored_slice_mut = false;
                    var read_check_places: std.ArrayList(Place) = .empty;
                    var loaded_opaque_all_ro = true;
                    var loaded_opaque_saw_ro = false;

                    for (ptr_places) |pp| {
                        var pp_matched_split = false;
                        var pp_matched_stored = false;
                        var pp_confirmed_ro_opaque = false;
                        if (pp.root == .local_alloc) {
                            const aidx = pp.root.local_alloc;
                            if (aidx < state.allocs.len) {
                                const is_named = aidx < self.allocs.items.len and self.allocs.items[aidx].has_dbg_name;
                                if (!is_named and pp.projs.len == 0 and state.allocs[aidx].spill_parent_insts.len > 0) {
                                    load_val.spill_parents = state.allocs[aidx].spill_parent_insts;
                                }
                                if (typeCanContainPtrOrSlice(res_ty, self.zcu)) {
                                    if (!is_named and state.allocs[aidx].spill_src_alloc != null) {
                                        load_val.alloc_borrow_src = state.allocs[aidx].spill_src_alloc.?;
                                    } else if (state.allocs[aidx].stored_borrows.len > 0 or state.allocs[aidx].stored_split_pairs.len > 0) {
                                        load_val.alloc_borrow_src = aidx;
                                    }
                                    if (state.allocs[aidx].escape_provs.len > 0) {
                                        load_val.escape = state.allocs[aidx].escape_provs;
                                    }
                                    if (state.allocs[aidx].arg_target) {
                                        load_val.arg_ptr = true;
                                    }
                                    if (state.allocs[aidx].global_target) |gn| {
                                        load_val.global_ptr = gn;
                                    }
                                    if (pp.projs.len == 0) {
                                        loaded_places = try self.mergePlaceLists(loaded_places, state.allocs[aidx].stored_places);
                                        if (state.allocs[aidx].stored_opaque_field_places.len > 0) {
                                            loaded_opaque_fp = try self.mergeOpaquePlaceLists(loaded_opaque_fp, state.allocs[aidx].stored_opaque_field_places);
                                            if (ZestPlace.allOpaquePlacesReadOnly(state.allocs[aidx].stored_opaque_field_places) and
                                                !ZestPlace.hasMutOpaqueStoredBorrow(state.allocs[aidx].stored_borrows, null))
                                            {
                                                pp_confirmed_ro_opaque = true;
                                                loaded_opaque_saw_ro = true;
                                            } else {
                                                loaded_opaque_all_ro = false;
                                            }
                                        }
                                    }
                                }

                                if (tag == .atomic_load and !ZestPlace.hasAnyRangeProj(pp.projs)) {
                                    for (state.allocs[aidx].stored_split_pairs) |ssp| {
                                        if (ZestPlace.storedProjsEql(pp.projs, ssp.projs)) {
                                            loaded_split_pair = try self.mergeSplitPairs(loaded_split_pair, ssp.pair);
                                        }
                                    }
                                }
                                if (tag == .load and isTypedPtrOrSlice(res_ty, self.zcu)) {
                                    for (state.allocs[aidx].stored_split_pairs) |ssp| {
                                        if (pp.projs.len == ssp.projs.len + 1 and
                                            pp.projs[ssp.projs.len] == .field and
                                            ZestPlace.matchStoredProjs(pp.projs[0..ssp.projs.len], ssp.projs, false, false).matched)
                                        {
                                            const part_idx = pp.projs[ssp.projs.len].field;
                                            if (part_idx == 0 or part_idx == 1) {
                                                loaded_places = try self.mergePlaceLists(
                                                    loaded_places,
                                                    if (part_idx == 0) ssp.pair.left else ssp.pair.right,
                                                );
                                                saw_split_part = true;
                                                pp_matched_split = true;
                                            }
                                        }
                                    }
                                    if (pp.projs.len > 0 or (is_named and state.allocs[aidx].stored_borrows.len > 0)) {
                                        const res_forces_ro = self.ptrTypeForcesReadonly(res_ty);
                                        const res_is_direct_mut = isMutablePtrOrSlice(res_ty, self.zcu);
                                        const is_al_slice_load = res_ty.isSlice(self.zcu) and ZestPlace.hasFieldProj(pp.projs) and
                                            (if (self.allocChildType(aidx)) |act| isArrayListStruct(act, self.zcu) else false);
                                        if (is_al_slice_load and state.allocs[aidx].stored_borrows.len > 0) {
                                            var cont_place = pp;
                                            cont_place.is_container_slice = true;
                                            const single_cont = [1]Place{cont_place};
                                            loaded_places = try self.mergePlaceLists(loaded_places, &single_cont);
                                            saw_stored_slice = true;
                                            pp_matched_stored = true;
                                        }
                                        if (pp.projs.len > 0 and state.allocs[aidx].stored_opaque_field_places.len > 0) {
                                            if (res_ty.isSlice(self.zcu) and ZestPlace.hasFieldProj(pp.projs) and
                                                (if (self.allocChildType(aidx)) |act| isArrayListStruct(act, self.zcu) else false))
                                            {
                                                var al_places: std.ArrayList(Place) = .empty;
                                                for (state.allocs[aidx].stored_opaque_field_places) |op| {
                                                    var target_place = try ZestPlace.appendProjToPlace(self.arena, op.place, pp.projs[pp.projs.len - 1]);
                                                    target_place.is_container_slice = true;
                                                    try al_places.append(self.arena, target_place);
                                                }
                                                loaded_places = try self.mergePlaceLists(loaded_places, al_places.items);
                                            } else {
                                                loaded_places = try self.mergeOpaqueAsPlaces(loaded_places, state.allocs[aidx].stored_opaque_field_places);
                                            }
                                            saw_stored_slice = true;
                                            pp_matched_stored = true;
                                            if (!res_forces_ro) {
                                                if (res_is_direct_mut) {
                                                    saw_stored_slice_mut = true;
                                                } else {
                                                    for (state.allocs[aidx].stored_opaque_field_places) |op| {
                                                        if (op.is_mut) {
                                                            saw_stored_slice_mut = true;
                                                            break;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        for (state.allocs[aidx].stored_borrows) |sb| {
                                            const matched = if (pp.projs.len == 0)
                                                (sb.stored_projs.len == 0 and !sb.is_mal_alias)
                                            else blk_m: {
                                                const m = ZestPlace.matchStoredProjs(sb.stored_projs, pp.projs, sb.is_opaque_composite, false);
                                                break :blk_m m.matched and (m.rem_projs.len == 0 or sb.is_opaque_composite);
                                            };
                                            if (matched) {
                                                var target_place = sb.place;
                                                if (sb.is_mal_alias and res_ty.isSlice(self.zcu) and ZestPlace.hasFieldProj(pp.projs)) {
                                                    target_place = try ZestPlace.appendProjToPlace(self.arena, target_place, pp.projs[pp.projs.len - 1]);
                                                    target_place.is_container_slice = true;
                                                }
                                                const single = [1]Place{target_place};
                                                loaded_places = try self.mergePlaceLists(loaded_places, &single);
                                                saw_stored_slice = true;
                                                pp_matched_stored = true;
                                                const sb_eff_mut = if (sb.is_opaque_composite)
                                                    (!res_forces_ro and (res_is_direct_mut or sb.is_mut))
                                                else
                                                    sb.is_mut;
                                                if (sb_eff_mut) {
                                                    saw_stored_slice_mut = true;
                                                }
                                            }
                                        }
                                    }
                                } else if (tag == .load and !isTypedPtrOrSlice(res_ty, self.zcu) and typeCanContainPtrOrSlice(res_ty, self.zcu)) {
                                    for (state.allocs[aidx].stored_split_pairs) |ssp| {
                                        const m = ZestPlace.matchStoredProjs(ssp.projs, pp.projs, false, false);
                                        if (!m.matched) continue;
                                        const adj = try ZestPlace.adjustSubarraySliceLoadRemProjs(self.arena, self.zcu, pp, res_ty, ssp.projs, m.rem_projs);
                                        if (adj.projs.len == 0) {
                                            loaded_split_pair = try self.mergeSplitPairs(loaded_split_pair, ssp.pair);
                                        } else {
                                            try loaded_nested_sp.append(self.arena, .{
                                                .projs = adj.projs,
                                                .pair = ssp.pair,
                                            });
                                        }
                                    }
                                    if (state.allocs[aidx].stored_opaque_field_places.len > 0) {
                                        const add_ofp = if (ZestPlace.hasFieldProj(pp.projs) and (isMultiArrayListStruct(res_ty, self.zcu) or isArrayListStruct(res_ty, self.zcu)))
                                            try ZestPlace.stripUnadornedCallBufsOpaque(self.arena, state.allocs[aidx].stored_opaque_field_places)
                                        else
                                            state.allocs[aidx].stored_opaque_field_places;
                                        if (add_ofp.len > 0) {
                                            loaded_opaque_fp = try self.mergeOpaquePlaceLists(loaded_opaque_fp, add_ofp);
                                            if (ZestPlace.allOpaquePlacesReadOnly(add_ofp) and
                                                !ZestPlace.hasMutOpaqueStoredBorrow(state.allocs[aidx].stored_borrows, pp))
                                            {
                                                pp_confirmed_ro_opaque = true;
                                                loaded_opaque_saw_ro = true;
                                            } else {
                                                loaded_opaque_all_ro = false;
                                            }
                                        }
                                    }
                                    for (state.allocs[aidx].stored_field_places) |sfp| {
                                        const m = ZestPlace.matchStoredProjs(sfp.projs, pp.projs, false, false);
                                        if (m.matched and m.rem_projs.len == 0 and
                                            ZestCommon.isOutSliceStructType(res_ty, self.zcu, .{}))
                                        {
                                            const single = [1]Place{sfp.place};
                                            loaded_places = try self.mergePlaceLists(loaded_places, &single);
                                        }
                                    }
                                    for (state.allocs[aidx].stored_borrows) |sb| {
                                        const m = ZestPlace.matchStoredProjs(sb.stored_projs, pp.projs, sb.is_opaque_composite, false);
                                        if (!m.matched) continue;
                                        const adj = try ZestPlace.adjustSubarraySliceLoadRemProjs(self.arena, self.zcu, pp, res_ty, sb.stored_projs, m.rem_projs);
                                        if (adj.projs.len == 0) {
                                            if (sb.is_opaque_composite) {
                                                if (ZestPlace.hasFieldProj(pp.projs) and (isMultiArrayListStruct(res_ty, self.zcu) or isArrayListStruct(res_ty, self.zcu)) and
                                                    sb.stored_projs.len == 0 and ZestPlace.isUnadornedOwnedCallBuf(sb.place))
                                                {
                                                    continue;
                                                }
                                                const single = [1]OpaquePlace{.{ .place = sb.place, .is_mut = sb.is_mut }};
                                                loaded_opaque_fp = try self.mergeOpaquePlaceLists(loaded_opaque_fp, &single);
                                                if (sb.is_mut) {
                                                    loaded_opaque_all_ro = false;
                                                } else {
                                                    pp_confirmed_ro_opaque = true;
                                                    loaded_opaque_saw_ro = true;
                                                }
                                            } else if (ZestCommon.isOutSliceStructType(res_ty, self.zcu, .{})) {
                                                const single = [1]Place{sb.place};
                                                loaded_places = try self.mergePlaceLists(loaded_places, &single);
                                            }
                                        } else {
                                            var remapped = sb;
                                            remapped.stored_projs = adj.projs;
                                            if (adj.became_opaque) remapped.is_opaque_composite = true;
                                            try loaded_field_borrows.append(self.arena, remapped);
                                        }
                                    }
                                    for (state.allocs[aidx].out_slice_paths) |osp| {
                                        const m = ZestPlace.matchStoredProjs(osp.projs, pp.projs, false, false);
                                        if (m.matched) {
                                            const adj = try ZestPlace.adjustSubarraySliceLoadRemProjs(self.arena, self.zcu, pp, res_ty, osp.projs, m.rem_projs);
                                            try loaded_out_slice_paths.append(self.arena, .{
                                                .projs = adj.projs,
                                            });
                                        }
                                    }
                                }
                            }
                        } else if (pp.root == .param and self.isArgPtr(ptr) and isTypedPtrOrSlice(res_ty, self.zcu)) {
                            load_val.arg_ptr = true;
                        } else if (self.getGlobalNav(ptr)) |gnav| {
                            if (isTypedPtrOrSlice(res_ty, self.zcu)) {
                                load_val.global_ptr = gnav;
                            }
                        }

                        if (isMultiArrayListStruct(res_ty, self.zcu) or isArrayListStruct(res_ty, self.zcu)) {
                            const single = [1]OpaquePlace{.{ .place = pp, .is_mut = true }};
                            loaded_opaque_fp = try self.mergeOpaquePlaceLists(loaded_opaque_fp, &single);
                        } else if (tag == .load and typeContainsMultiArrayList(res_ty, self.zcu)) {
                            try self.collectMultiArrayListAliasBorrows(res_ty, pp, &.{}, inst, &loaded_field_borrows, 0);
                        }
                        if (!pp_confirmed_ro_opaque) {
                            loaded_opaque_all_ro = false;
                        }
                        if (!pp_matched_split and !pp_matched_stored) {
                            try read_check_places.append(self.arena, pp);
                            if (isMutablePtrOrSlice(res_ty, self.zcu)) {
                                saw_stored_slice_mut = true;
                            }
                        }
                    }

                    if (loaded_opaque_fp.len > 0) {
                        load_val.opaque_field_places = loaded_opaque_fp;
                    }
                    if (loaded_opaque_fp.len > 0 and loaded_opaque_all_ro and loaded_opaque_saw_ro and
                        isMultiArrayListSliceStruct(unwrapOptAndErr(res_ty, self.zcu), self.zcu))
                    {
                        try self.readonly_mal_insts.put(self.arena, inst, {});
                    } else {
                        _ = self.readonly_mal_insts.remove(inst);
                    }
                    load_val.split_pair = loaded_split_pair;
                    if (loaded_nested_sp.items.len > 0) {
                        load_val.nested_split_pairs = (try self.mergeStoredSplitPairs(&.{}, loaded_nested_sp.items)).items;
                    }
                    if (loaded_field_borrows.items.len > 0) {
                        load_val.field_borrows = try self.mergeBorrowLists(&.{}, loaded_field_borrows.items);
                    }
                    if (loaded_out_slice_paths.items.len > 0) {
                        load_val.out_slice_paths = try self.mergeOutSlicePaths(&.{}, loaded_out_slice_paths.items);
                    }
                    try self.setInstVal(inst, load_val);

                    if ((saw_split_part or saw_stored_slice) and loaded_places.len > 0) {
                        try self.setInstPlaces(inst, loaded_places);
                        for (read_check_places.items) |rcp| {
                            try self.checkReadConflictWithOverwrite(state, ptr, rcp, null, cur_pos, report_errors);
                        }
                        const copy_src_call = self.usedOnlyAsCopyOverlapSource(inst, 0);
                        const skip_copy_dest_ref: ?Air.Inst.Ref = if (copy_src_call) |cc| air.unwrapCall(cc).args[0] else null;
                        const is_mut = copy_src_call == null and if (!saw_split_part and saw_stored_slice)
                            saw_stored_slice_mut
                        else
                            isMutablePtrOrSlice(res_ty, self.zcu);
                        if (self.isAliasCheckActive() and self.isLiveInFuture(inst, cur_pos) and
                            !self.isImmediateLoad(inst, cur_pos) and
                            !self.isImmediateStructFieldLoadChain(inst, cur_pos) and
                            !(is_mut and self.isUnnamedSingleAllocImmediateLoadChain(inst, ptr_places, cur_pos)) and
                            !(is_mut and self.isImmediateReadOnlyCoercionChain(inst, cur_pos)) and
                            !self.isUsedOnlyForMemcpyOrMemmove(inst, 0))
                        {
                            const is_slice_ro = res_ty.isSlice(self.zcu) and self.isSliceResultReadOnly(inst);
                            const cont_is_mut = isMutablePtrOrSlice(res_ty, self.zcu) and copy_src_call == null and !is_slice_ro;
                            self.pruneDeadBorrows(state, cur_pos);
                            for (loaded_places) |part_place| {
                                const part_is_mut = if (saw_stored_slice and !saw_split_part and part_place.is_container_slice)
                                    cont_is_mut
                                else
                                    is_mut;
                                const is_two_phase = part_is_mut and self.isTwoPhaseCandidate(inst, cur_pos);
                                const is_slice = saw_split_part or part_place.is_container_slice or unwrapOptAndErr(res_ty, self.zcu).isSlice(self.zcu) or ZestPlace.hasTrailingRange(part_place);
                                try self.checkBorrowConflictEx(
                                    state,
                                    part_place,
                                    part_is_mut,
                                    is_slice,
                                    inst.toRef(),
                                    false,
                                    false,
                                    is_two_phase,
                                    null,
                                    skip_copy_dest_ref,
                                    cur_pos,
                                    report_errors,
                                );
                            }
                            for (loaded_places) |part_place| {
                                const part_is_mut = if (saw_stored_slice and !saw_split_part and part_place.is_container_slice)
                                    cont_is_mut
                                else
                                    is_mut;
                                const is_two_phase = part_is_mut and self.isTwoPhaseCandidate(inst, cur_pos);
                                const is_slice = saw_split_part or part_place.is_container_slice or unwrapOptAndErr(res_ty, self.zcu).isSlice(self.zcu) or ZestPlace.hasTrailingRange(part_place);
                                try state.borrows.append(self.arena, .{
                                    .def_inst = inst,
                                    .parent_inst = ptr.toIndex(),
                                    .place = part_place,
                                    .is_mut = part_is_mut,
                                    .is_slice = is_slice,
                                    .scope_inst = self.currentScopeInst(),
                                    .has_been_used = true,
                                    .loc = self.currentLoc(),
                                    .is_two_phase = is_two_phase,
                                });
                            }
                        }
                    } else if (tag == .load and isTypedPtrOrSlice(res_ty, self.zcu) and
                        ptr_places.len > 0 and blk: {
                        if (res_ty.isSlice(self.zcu)) {
                            for (ptr_places) |pp| {
                                if (ZestPlace.hasFieldProj(pp.projs)) break :blk true;
                            }
                        }
                        if (isMutablePtrOrSlice(res_ty, self.zcu)) {
                            for (ptr_places) |pp| {
                                if (pp.root == .param or pp.root == .call_buf) break :blk true;
                            }
                        }
                        break :blk false;
                    }) {
                        const is_slice_ty = unwrapOptAndErr(res_ty, self.zcu).isSlice(self.zcu);
                        var cont_places: std.ArrayList(Place) = .empty;
                        for (ptr_places) |pp| {
                            var cont_place = pp;
                            if (is_slice_ty and ZestPlace.hasFieldProj(pp.projs)) cont_place.is_container_slice = true;
                            try cont_places.append(self.arena, cont_place);
                        }
                        try self.setInstPlaces(inst, cont_places.items);
                        const copy_src_call = self.usedOnlyAsCopyOverlapSource(inst, 0);
                        const skip_copy_dest_ref: ?Air.Inst.Ref = if (copy_src_call) |cc| air.unwrapCall(cc).args[0] else null;
                        const is_mut = isMutablePtrOrSlice(res_ty, self.zcu) and copy_src_call == null and
                            !(is_slice_ty and self.isSliceResultReadOnly(inst));
                        const will_check_borrow = self.isAliasCheckActive() and self.isLiveInFuture(inst, cur_pos) and
                            !self.isImmediateLoad(inst, cur_pos) and
                            !self.isImmediateStructFieldLoadChain(inst, cur_pos) and
                            !(is_mut and self.isUnnamedSingleAllocImmediateLoadChain(inst, ptr_places, cur_pos)) and
                            !(is_mut and self.isImmediateReadOnlyCoercionChain(inst, cur_pos)) and
                            !self.isUsedOnlyForMemcpyOrMemmove(inst, 0);
                        if (!will_check_borrow and !self.isImmediateProjectionChain(inst, cur_pos)) {
                            for (read_check_places.items) |rcp| {
                                try self.checkReadConflictWithOverwrite(state, ptr, rcp, null, cur_pos, report_errors);
                            }
                        }
                        if (will_check_borrow) {
                            const is_two_phase = is_mut and self.isTwoPhaseCandidate(inst, cur_pos);
                            self.pruneDeadBorrows(state, cur_pos);
                            for (cont_places.items) |cont_place| {
                                const is_slice = is_slice_ty or ZestPlace.hasTrailingRange(cont_place);
                                try self.checkBorrowConflictEx(
                                    state,
                                    cont_place,
                                    is_mut,
                                    is_slice,
                                    inst.toRef(),
                                    false,
                                    false,
                                    is_two_phase,
                                    null,
                                    skip_copy_dest_ref,
                                    cur_pos,
                                    report_errors,
                                );
                            }
                            for (cont_places.items) |cont_place| {
                                const is_slice = is_slice_ty or ZestPlace.hasTrailingRange(cont_place);
                                try state.borrows.append(self.arena, .{
                                    .def_inst = inst,
                                    .parent_inst = ptr.toIndex(),
                                    .place = cont_place,
                                    .is_mut = is_mut,
                                    .is_slice = is_slice,
                                    .scope_inst = self.currentScopeInst(),
                                    .has_been_used = true,
                                    .loc = self.currentLoc(),
                                    .is_two_phase = is_two_phase,
                                });
                            }
                        }
                    } else {
                        if (loaded_places.len > 0) {
                            try self.setInstPlaces(inst, loaded_places);
                        }
                        const is_mal_items_load = self.getImmediateMultiArrayListItemsCol(inst, cur_pos) != null;
                        const skip_load_read = !is_mal_items_load and blk: {
                            const uidx = @backingInt(inst);
                            if (uidx >= self.use_offsets.len - 1) break :blk false;
                            const ustart = self.use_offsets[uidx];
                            const uend = self.use_offsets[uidx + 1];
                            if (uend - ustart != 1) break :blk false;
                            const upos = self.use_positions[ustart];
                            if (upos <= cur_pos or upos >= self.pos_to_inst.len) break :blk false;
                            const u_inst = self.pos_to_inst[upos];
                            const utag = tags[@backingInt(u_inst)];
                            switch (utag) {
                                .call, .call_always_tail, .call_never_tail, .call_never_inline => {
                                    const ucall = air.unwrapCall(u_inst);
                                    break :blk ucall.args.len >= 1 and ucall.args[0] == inst.toRef() and
                                        self.classifyMultiArrayListValCall(ucall.callee, ucall.args) == .mut;
                                },
                                else => break :blk false,
                            }
                        };
                        if (!skip_load_read) {
                            var overwrite_target: ?OverwriteTarget = null;
                            const uidx = @backingInt(inst);
                            if (uidx < self.use_offsets.len - 1) {
                                const ustart = self.use_offsets[uidx];
                                const uend = self.use_offsets[uidx + 1];
                                if (uend - ustart == 1) {
                                    const upos = self.use_positions[ustart];
                                    if (upos > cur_pos and upos < self.pos_to_inst.len) {
                                        const u_inst = self.pos_to_inst[upos];
                                        switch (tags[@backingInt(u_inst)]) {
                                            .call, .call_always_tail, .call_never_tail, .call_never_inline => {
                                                overwrite_target = self.getImmediateOverwriteTargetForCall(state, u_inst, upos, cur_pos);
                                            },
                                            else => {},
                                        }
                                    }
                                }
                            }
                            if (is_mal_items_load) {
                                const u_res_ty = unwrapOptAndErr(res_ty, self.zcu);
                                var header_places: std.ArrayList(Place) = .empty;
                                if (!isPoisonOrNone(u_res_ty) and u_res_ty.zigTypeTag(self.zcu) == .@"struct") {
                                    const nfields = u_res_ty.structFieldCount(self.zcu);
                                    for (read_check_places.items) |pp| {
                                        for (0..nfields) |fi| {
                                            const fname = (u_res_ty.structFieldName(fi, self.zcu).unwrap() orelse continue).toSlice(ip);
                                            if (!std.mem.eql(u8, fname, "len") and !std.mem.eql(u8, fname, "capacity")) continue;
                                            var hp = pp;
                                            hp.projs = try self.appendProj(pp.projs, .{ .field = @intCast(fi) });
                                            hp.has_pending_offset = false;
                                            hp.pending_elem_offset = null;
                                            try header_places.append(self.arena, hp);
                                        }
                                    }
                                }
                                const check_places = if (header_places.items.len > 0) header_places.items else read_check_places.items;
                                for (check_places) |hp| {
                                    try self.checkReadConflictWithOverwrite(state, ptr, hp, overwrite_target, cur_pos, report_errors);
                                }
                            } else {
                                for (read_check_places.items) |pp| {
                                    try self.checkReadConflictWithOverwrite(state, ptr, pp, overwrite_target, cur_pos, report_errors);
                                }
                            }
                        }
                    }

                    if (tag == .load and (isMultiArrayListStruct(res_ty, self.zcu) or isArrayListStruct(res_ty, self.zcu)) and
                        self.isAliasCheckActive() and self.isLiveInFuture(inst, cur_pos) and
                        !self.isStoredOnlyIntoLocalAlloc(inst))
                    {
                        for (ptr_places) |pp| {
                            if (ZestPlace.isUnadornedOwnedCallBuf(pp)) continue;
                            try state.borrows.append(self.arena, .{
                                .def_inst = inst,
                                .parent_inst = ptr.toIndex(),
                                .place = pp,
                                .is_mut = true,
                                .is_slice = false,
                                .scope_inst = self.currentScopeInst(),
                                .has_been_used = true,
                                .loc = self.currentLoc(),
                                .is_mal_alias = true,
                            });
                        }
                    }
                },
                .slice_elem_val, .ptr_elem_val => {
                    const base = data.bin_op.lhs;
                    const index = data.bin_op.rhs;
                    const res_ty = air.typeOfIndex(inst, ip);
                    const idx_opt = getConstU64(self.zcu, index);
                    var elem_val: InstVal = .{ .borrow_parent = base.toIndex() };
                    var tracked_places: std.ArrayList(Place) = .empty;
                    const res_is_mut_ptr = isTypedPtrOrSlice(res_ty, self.zcu) and isMutablePtrOrSlice(res_ty, self.zcu);
                    const emit_elem_borrow = self.isAliasCheckActive() and res_is_mut_ptr and
                        self.isLiveInFuture(inst, cur_pos) and
                        !self.isImmediateLoad(inst, cur_pos) and
                        !self.isImmediateReadOnlyCoercionChain(inst, cur_pos) and
                        !self.isUsedOnlyForMemcpyOrMemmove(inst, 0);

                    for (self.getPlaces(base)) |bp| {
                        if (bp.root == .local_alloc and bp.root.local_alloc < state.allocs.len and
                            typeCanContainPtrOrSlice(res_ty, self.zcu))
                        {
                            const aidx = bp.root.local_alloc;
                            if (state.allocs[aidx].escape_provs.len > 0) elem_val.escape = state.allocs[aidx].escape_provs;
                            if (state.allocs[aidx].arg_target) elem_val.arg_ptr = true;
                            if (state.allocs[aidx].global_target) |gn| elem_val.global_ptr = gn;
                        }
                        var elem_place = bp;
                        const base_start: ?u64 = if (bp.has_pending_offset)
                            bp.pending_elem_offset
                        else if (ZestPlace.trailingSubslice(bp)) |sr|
                            sr.start
                        else if (tag == .ptr_elem_val)
                            0
                        else
                            null;
                        const sr: SliceRange = if (idx_opt) |iv| (if (base_start) |bs|
                            .{ .start = bs +| iv, .end = bs +| iv +| 1 }
                        else
                            .{ .start = null, .end = null }) else .{
                            .start = base_start,
                            .end = if (ZestPlace.trailingSubslice(bp)) |tsr| tsr.end else null,
                        };
                        elem_place.projs = try self.setTrailingSubslice(bp.projs, .{ .subslice = sr });
                        elem_place.has_pending_offset = false;
                        elem_place.pending_elem_offset = null;
                        elem_place.is_container_slice = false;
                        if (res_is_mut_ptr) {
                            var matched_stored = false;
                            if (bp.root == .local_alloc and bp.root.local_alloc < state.allocs.len) {
                                for (state.allocs[bp.root.local_alloc].stored_borrows) |sb| {
                                    if (sb.is_mal_alias) continue;
                                    if (ZestPlace.matchStoredProjs(sb.stored_projs, elem_place.projs, sb.is_opaque_composite, false).matched) {
                                        try tracked_places.append(self.arena, sb.place);
                                        matched_stored = true;
                                    }
                                }
                            } else if (bp.root == .call_buf) {
                                for (self.getFieldBorrows(base)) |fb| {
                                    if (fb.is_mal_alias) continue;
                                    try tracked_places.append(self.arena, fb.place);
                                    matched_stored = true;
                                }
                            }
                            if (!bp.is_container_slice or !matched_stored) {
                                try tracked_places.append(self.arena, elem_place);
                            }
                            if (!emit_elem_borrow) {
                                try self.checkReadConflict(state, base, elem_place, cur_pos, report_errors);
                            }
                        } else {
                            try self.checkReadConflict(state, base, elem_place, cur_pos, report_errors);
                        }
                    }
                    if (tracked_places.items.len > 0) {
                        elem_val.places = tracked_places.items;
                    }
                    try self.setInstVal(inst, elem_val);
                    if (emit_elem_borrow and tracked_places.items.len > 0) {
                        self.pruneDeadBorrows(state, cur_pos);
                        for (tracked_places.items) |ep| {
                            const is_slice = unwrapOptAndErr(res_ty, self.zcu).isSlice(self.zcu) or ZestPlace.hasTrailingRange(ep);
                            try self.checkBorrowConflict(
                                state,
                                ep,
                                true,
                                is_slice,
                                inst.toRef(),
                                false,
                                false,
                                cur_pos,
                                report_errors,
                            );
                        }
                        for (tracked_places.items) |ep| {
                            const is_slice = unwrapOptAndErr(res_ty, self.zcu).isSlice(self.zcu) or ZestPlace.hasTrailingRange(ep);
                            try state.borrows.append(self.arena, .{
                                .def_inst = inst,
                                .parent_inst = base.toIndex(),
                                .place = ep,
                                .is_mut = true,
                                .is_slice = is_slice,
                                .scope_inst = self.currentScopeInst(),
                                .has_been_used = true,
                                .loc = self.currentLoc(),
                            });
                        }
                    }
                },

                // Function calls (ArenaAllocator tracking + argument aliasing + active borrow checks)
                .call, .call_always_tail, .call_never_tail, .call_never_inline => {
                    const call = air.unwrapCall(inst);
                    const ret_ty = air.typeOfIndex(inst, ip);

                    if (call.args.len >= 1) {
                        self.activateTwoPhaseChain(state, call.args[0]);
                    }

                    // 1. ArenaAllocator & std.zest (splitAt / OutSlice / Pool / MultiArrayList) provenance propagation
                    const unwrapped_ret = unwrapOptAndErr(ret_ty, self.zcu);
                    const out_slice_kind = classifyOutSliceCall(self.zcu, air, call.callee, call.args, ret_ty);
                    const pool_kind = classifyPoolCall(self.zcu, air, call.callee, call.args);
                    const ba_kind = classifyBoundedArrayCall(self.zcu, air, call.callee, call.args);
                    const al_kind = ZestCommon.classifyArrayListCall(self.zcu, air, call.callee, call.args, ret_ty);
                    const mal_field_idx = self.getMultiArrayListItemsFieldIndex(call.callee, call.args);
                    const mal_val_kind = self.classifyMultiArrayListValCall(call.callee, call.args);
                    var is_mal_slice_call = false;
                    var mal_items_places: []const Place = &.{};
                    var pending_borrow_places: []const Place = &.{};
                    var pending_borrow_ref: Air.Inst.Ref = .none;
                    var pending_borrow_is_mut = false;
                    var pending_borrow_is_slice = false;
                    var out_slice_mut_backing: []const Place = &.{};
                    var out_slice_mut_is_mut = true;
                    var al_read_val_arg0 = false;
                    var pending_store_info: ?ContainerElemInfo = null;
                    var pending_store_dests_a: []const Place = &.{};
                    var pending_store_dests_b: []const Place = &.{};

                    if (isZestSplitAt(self.zcu, call.callee) and call.args.len >= 1) {
                        const slice_arg = call.args[0];
                        const fallback = [1]Place{.{ .root = .{ .call_buf = inst } }};
                        const base_places = self.getPlaces(slice_arg);
                        const srcs = if (base_places.len > 0) base_places else &fallback;
                        const mid_const = if (call.args.len >= 2) getConstU64(self.zcu, call.args[1]) else null;
                        var left_list: std.ArrayList(Place) = .empty;
                        var right_list: std.ArrayList(Place) = .empty;

                        for (srcs) |bp| {
                            var left_place = try ZestPlace.pushSplit(self.arena, bp, inst, 0, self.cur_split_epoch);
                            var right_place = try ZestPlace.pushSplit(self.arena, bp, inst, 1, self.cur_split_epoch);

                            var anchored_right = false;
                            if (mid_const) |mid_val| {
                                if (ZestPlace.trailingSubslice(bp)) |sr| {
                                    if (sr.start) |bs| {
                                        const split_pt = if (sr.end) |be| @min(be, bs +| mid_val) else bs +| mid_val;
                                        left_place.projs = try self.setTrailingSubslice(bp.projs, .{ .subslice = .{
                                            .start = bs,
                                            .end = split_pt,
                                        } });
                                        right_place.projs = try self.setTrailingSubslice(bp.projs, .{ .subslice = .{
                                            .start = split_pt,
                                            .end = sr.end,
                                        } });
                                        anchored_right = true;
                                    }
                                }
                            }
                            if (!anchored_right) {
                                right_place.projs = try self.setTrailingSubslice(bp.projs, .{ .subslice = .{
                                    .start = null,
                                    .end = null,
                                } });
                                right_place.has_pending_offset = false;
                                right_place.pending_elem_offset = null;
                            }
                            try left_list.append(self.arena, left_place);
                            try right_list.append(self.arena, right_place);
                        }

                        try self.setInstVal(inst, .{
                            .escape = self.getEscape(slice_arg),
                            .arg_ptr = self.isArgPtr(slice_arg),
                            .global_ptr = self.getGlobalNav(slice_arg),
                            .borrow_parent = slice_arg.toIndex(),
                            .split_pair = .{
                                .left = left_list.items,
                                .right = right_list.items,
                                .is_mut = isMutablePtrOrSlice(air.typeOf(slice_arg, ip), self.zcu),
                            },
                        });
                    } else if (out_slice_kind != .none) {
                        switch (out_slice_kind) {
                            .init => {
                                const buf_arg = call.args[0];
                                try self.setInstVal(inst, .{
                                    .escape = self.getEscape(buf_arg),
                                    .arg_ptr = self.isArgPtr(buf_arg),
                                    .global_ptr = self.getGlobalNav(buf_arg),
                                    .places = self.getPlaces(buf_arg),
                                    .borrow_parent = buf_arg.toIndex(),
                                });
                            },
                            .written, .written_mut => {
                                const recv = call.args[0];
                                const backing = try self.collectOutSliceBacking(state, recv);
                                const fallback = [1]Place{.{ .root = .{ .call_buf = inst } }};
                                const out_ps = if (backing.places.len > 0) backing.places else &fallback;
                                var borrow_src: ?u32 = null;
                                for (self.getPlaces(recv)) |rp| {
                                    if (rp.root == .local_alloc and rp.root.local_alloc < state.allocs.len) {
                                        const as = state.allocs[rp.root.local_alloc];
                                        var is_os = as.is_out_slice;
                                        if (!is_os) {
                                            for (as.out_slice_paths) |osp| {
                                                if (rp.projs.len == 0 or
                                                    ZestPlace.storedProjsEql(rp.projs, osp.projs))
                                                {
                                                    is_os = true;
                                                    break;
                                                }
                                            }
                                        }
                                        if (is_os) {
                                            borrow_src = rp.root.local_alloc;
                                            break;
                                        }
                                    }
                                }
                                try self.setInstVal(inst, .{
                                    .escape = backing.esc,
                                    .arg_ptr = backing.arg_target,
                                    .global_ptr = backing.global_target,
                                    .places = out_ps,
                                    .borrow_parent = recv.toIndex(),
                                    .alloc_borrow_src = borrow_src,
                                });
                                pending_borrow_places = out_ps;
                                pending_borrow_ref = recv;
                                pending_borrow_is_mut = (out_slice_kind == .written_mut);
                                pending_borrow_is_slice = true;
                            },
                            .mut_method => {
                                const recv = call.args[0];
                                const backing = try self.collectOutSliceBacking(state, recv);
                                out_slice_mut_backing = backing.places;
                                const callee_nav = resolveOrigCalleeNav(self.zcu, call.callee);
                                const mname = if (callee_nav) |cn| ip.getNav(cn).name.toSlice(ip) else "";
                                const is_append = std.mem.eql(u8, mname, "append");
                                const is_append_slice = std.mem.eql(u8, mname, "appendSlice");
                                if ((is_append or is_append_slice) and call.args.len >= 2) {
                                    const elem_arg = call.args[1];
                                    const raw_elem_ty = air.typeOf(elem_arg, ip);
                                    const u_raw = unwrapOptAndErr(raw_elem_ty, self.zcu);
                                    const elem_ty = if (is_append_slice and !isPoisonOrNone(u_raw) and u_raw.isSlice(self.zcu))
                                        u_raw.childType(self.zcu)
                                    else
                                        raw_elem_ty;
                                    if (typeCanContainPtrOrSlice(elem_ty, self.zcu)) {
                                        const info = try self.collectContainerElemInfo(state, elem_arg, is_append_slice);
                                        try self.checkEscapeProvsAgainstDest(state, recv, info.esc, report_errors);
                                        try self.checkEscapeProvsAgainstBacking(backing, info.esc, report_errors);
                                        pending_store_info = info;
                                        pending_store_dests_a = self.getPlaces(recv);
                                        pending_store_dests_b = backing.places;
                                    }
                                }
                            },
                            .none => unreachable,
                        }
                    } else if (pool_kind == .insert) {
                        const recv = call.args[0];
                        const val_arg = call.args[1];
                        if (typeCanContainPtrOrSlice(air.typeOf(val_arg, ip), self.zcu)) {
                            const info = try self.collectContainerElemInfo(state, val_arg, false);
                            try self.checkEscapeProvsAgainstDest(state, recv, info.esc, report_errors);
                            pending_store_info = info;
                            pending_store_dests_a = self.getPlaces(recv);
                        }
                    } else if (pool_kind == .get or pool_kind == .get_mut or ba_kind == .slice or ba_kind == .const_slice) {
                        const recv = call.args[0];
                        const fallback = [1]Place{.{ .root = .{ .call_buf = inst } }};
                        const recv_ps = self.getPlaces(recv);
                        const out_ps = if (recv_ps.len > 0) recv_ps else &fallback;
                        try self.setInstVal(inst, .{
                            .escape = self.getEscape(recv),
                            .arg_ptr = self.isArgPtr(recv),
                            .global_ptr = self.getGlobalNav(recv),
                            .places = out_ps,
                            .borrow_parent = recv.toIndex(),
                        });
                        pending_borrow_places = out_ps;
                        pending_borrow_ref = recv;
                        pending_borrow_is_mut = if (pool_kind != .none) (pool_kind == .get_mut) else (ba_kind == .slice);
                        pending_borrow_is_slice = (ba_kind != .none);
                    } else if (ba_kind == .get or ba_kind == .pop or ba_kind == .ordered_remove or ba_kind == .swap_remove) {
                        const recv = call.args[0];
                        if (typeCanContainPtrOrSlice(ret_ty, self.zcu)) {
                            var elem_esc: []const EscapeSource = &.{};
                            var elem_places: []const Place = &.{};
                            var elem_arg_target = false;
                            var elem_global_target: ?InternPool.Nav.Index = null;
                            for (self.getPlaces(recv)) |pp| {
                                if (pp.root == .local_alloc and pp.root.local_alloc < state.allocs.len) {
                                    const as = state.allocs[pp.root.local_alloc];
                                    elem_esc = try self.mergeEscapeLists(elem_esc, as.escape_provs);
                                    elem_places = try self.mergePlaceLists(elem_places, as.stored_places);
                                    if (as.arg_target) elem_arg_target = true;
                                    if (elem_global_target == null) elem_global_target = as.global_target;
                                }
                            }
                            try self.setInstVal(inst, .{
                                .escape = elem_esc,
                                .arg_ptr = elem_arg_target,
                                .global_ptr = elem_global_target,
                                .places = if (elem_places.len > 0) elem_places else try self.singlePlaceSlice(.{ .root = .{ .call_buf = inst } }),
                            });
                        }
                    } else if (ba_kind == .append or ba_kind == .append_assume_capacity or ba_kind == .append_slice or ba_kind == .set) {
                        const recv = call.args[0];
                        const elem_arg_opt: ?Air.Inst.Ref = if (ba_kind == .set)
                            (if (call.args.len >= 3) call.args[2] else null)
                        else
                            (if (call.args.len >= 2) call.args[1] else null);
                        if (elem_arg_opt) |elem_arg| {
                            const raw_elem_ty = air.typeOf(elem_arg, ip);
                            const u_raw = unwrapOptAndErr(raw_elem_ty, self.zcu);
                            const elem_ty = if (ba_kind == .append_slice and !isPoisonOrNone(u_raw) and u_raw.isSlice(self.zcu))
                                u_raw.childType(self.zcu)
                            else
                                raw_elem_ty;
                            if (typeCanContainPtrOrSlice(elem_ty, self.zcu)) {
                                const info = try self.collectContainerElemInfo(state, elem_arg, ba_kind == .append_slice);
                                try self.checkEscapeProvsAgainstDest(state, recv, info.esc, report_errors);
                                pending_store_info = info;
                                pending_store_dests_a = self.getPlaces(recv);
                            }
                        }
                    } else if (ba_kind == .clear) {
                        const recv_ps = self.getPlaces(call.args[0]);
                        if (recv_ps.len == 1 and recv_ps[0].root == .local_alloc and
                            recv_ps[0].projs.len == 0 and
                            recv_ps[0].root.local_alloc < state.allocs.len)
                        {
                            const aidx = recv_ps[0].root.local_alloc;
                            state.allocs[aidx].escape_provs = &.{};
                            state.allocs[aidx].stored_places = &.{};
                            state.allocs[aidx].stored_borrows = &.{};
                        }
                    } else if (al_kind != .none) {
                        switch (al_kind) {
                            .init_ret => {
                                try self.propagateAllocatorArgEscape(state, inst, call.args);
                            },
                            .init_from_slice => {
                                if (call.args.len >= 1) {
                                    const slice_arg = call.args[call.args.len - 1];
                                    const ofp = try ZestPlace.placesToOpaque(self.arena, self.getPlaces(slice_arg), true);
                                    try self.setInstVal(inst, .{
                                        .escape = self.getEscape(slice_arg),
                                        .arg_ptr = self.isArgPtr(slice_arg),
                                        .global_ptr = self.getGlobalNav(slice_arg),
                                        .opaque_field_places = try self.mergeOpaquePlaceLists(ofp, self.getOpaqueFieldPlaces(slice_arg)),
                                        .borrow_parent = slice_arg.toIndex(),
                                    });
                                }
                            },
                            .clone => {
                                al_read_val_arg0 = true;
                                try self.propagateAllocatorArgEscape(state, inst, call.args);
                                if (call.args.len >= 1) {
                                    var arg_escs: std.ArrayList(EscapeSource) = .empty;
                                    try self.collectNonAllocArgEscapes(state, call.args[0], air.typeOf(call.args[0], ip), &arg_escs, 0);
                                    const al_info = try self.collectArrayListStoredInfo(state, call.args[0]);
                                    const merged_esc = try self.mergeEscapeLists(
                                        try self.mergeEscapeLists(self.getEscape(inst.toRef()), arg_escs.items),
                                        al_info.elem.esc,
                                    );
                                    try self.setInstVal(inst, .{
                                        .escape = merged_esc,
                                        .places = al_info.elem.places,
                                        .field_borrows = al_info.elem.borrows,
                                        .arg_ptr = al_info.elem.arg_target,
                                        .global_ptr = al_info.elem.global_target,
                                        .alloc_borrow_src = al_info.src_aidx,
                                    });
                                }
                            },
                            .mut_store_item, .mut_store_ntimes, .mut_store_slice => {
                                const recv = call.args[0];
                                if (call.args.len >= 2 and
                                    isMemAllocatorType(unwrapOptAndErr(air.typeOf(call.args[1], ip), self.zcu), self.zcu))
                                {
                                    try self.propagateArenaAllocToRecv(state, recv, call.args[1]);
                                }
                                const elem_arg_opt: ?Air.Inst.Ref = if (al_kind == .mut_store_ntimes)
                                    (if (call.args.len >= 3) call.args[call.args.len - 2] else null)
                                else if (call.args.len >= 2)
                                    call.args[call.args.len - 1]
                                else
                                    null;
                                if (elem_arg_opt) |elem_arg| {
                                    const raw_elem_ty = air.typeOf(elem_arg, ip);
                                    const u_raw = unwrapOptAndErr(raw_elem_ty, self.zcu);
                                    const elem_ty = if (al_kind == .mut_store_slice and !isPoisonOrNone(u_raw) and u_raw.isSlice(self.zcu))
                                        u_raw.childType(self.zcu)
                                    else
                                        raw_elem_ty;
                                    if (typeCanContainPtrOrSlice(elem_ty, self.zcu)) {
                                        const info = try self.collectContainerElemInfo(state, elem_arg, al_kind == .mut_store_slice);
                                        try self.checkEscapeProvsAgainstDest(state, recv, info.esc, report_errors);
                                        pending_store_info = info;
                                        pending_store_dests_a = self.getPlaces(recv);
                                    }
                                }
                            },
                            .mut_clear => {
                                const recv = call.args[0];
                                const recv_ps = self.getPlaces(recv);
                                if (recv_ps.len == 1 and recv_ps[0].root == .local_alloc and
                                    recv_ps[0].projs.len == 0 and
                                    recv_ps[0].root.local_alloc < state.allocs.len)
                                {
                                    const aidx = recv_ps[0].root.local_alloc;
                                    const callee_nav = resolveOrigCalleeNav(self.zcu, call.callee);
                                    const mname = if (callee_nav) |cn| ip.getNav(cn).name.toSlice(ip) else "";
                                    if (std.mem.eql(u8, mname, "clearRetainingCapacity")) {
                                        var kept_esc: std.ArrayList(EscapeSource) = .empty;
                                        for (state.allocs[aidx].escape_provs) |es| {
                                            if (es.kind == .arena_alloc or es.kind == .arena_allocator) {
                                                try kept_esc.append(self.arena, es);
                                            }
                                        }
                                        state.allocs[aidx].escape_provs = kept_esc.items;
                                    } else {
                                        state.allocs[aidx].escape_provs = &.{};
                                    }
                                    state.allocs[aidx].stored_places = &.{};
                                    state.allocs[aidx].stored_borrows = &.{};
                                }
                            },
                            .mut_other, .read_val => {
                                const recv = call.args[0];
                                if (al_kind == .read_val) al_read_val_arg0 = true;
                                if (al_kind == .mut_other and call.args.len >= 2 and
                                    isMemAllocatorType(unwrapOptAndErr(air.typeOf(call.args[1], ip), self.zcu), self.zcu))
                                {
                                    try self.propagateArenaAllocToRecv(state, recv, call.args[1]);
                                }
                                const callee_nav = resolveOrigCalleeNav(self.zcu, call.callee);
                                const mname = if (callee_nav) |cn| ip.getNav(cn).name.toSlice(ip) else "";
                                const is_to_owned = std.mem.startsWith(u8, mname, "toOwnedSlice");
                                const is_to_managed = std.mem.eql(u8, mname, "toManaged");
                                const is_elem_val_ret = std.mem.eql(u8, mname, "pop") or
                                    std.mem.eql(u8, mname, "orderedRemove") or
                                    std.mem.eql(u8, mname, "swapRemove") or
                                    std.mem.eql(u8, mname, "getLast") or
                                    std.mem.eql(u8, mname, "last");
                                if (typeCanContainPtrOrSlice(ret_ty, self.zcu)) {
                                    const al_info = try self.collectArrayListStoredInfo(state, recv);
                                    if (is_to_managed) {
                                        try self.setInstVal(inst, .{
                                            .escape = al_info.elem.esc,
                                            .places = al_info.elem.places,
                                            .field_borrows = al_info.elem.borrows,
                                            .arg_ptr = al_info.elem.arg_target,
                                            .global_ptr = al_info.elem.global_target,
                                            .alloc_borrow_src = al_info.src_aidx,
                                        });
                                        try self.propagateAllocatorArgEscape(state, inst, call.args);
                                        clearSingleWholeAllocContents(state, self.getPlaces(recv));
                                    } else if (isTypedPtrOrSlice(ret_ty, self.zcu)) {
                                        if (is_to_owned) {
                                            try ZestPlace.clearBorrowsForRoot(self.arena, state, .{ .call_buf = inst });
                                            try self.setInstVal(inst, .{
                                                .escape = al_info.elem.esc,
                                                .places = try self.singlePlaceSlice(.{ .root = .{ .call_buf = inst } }),
                                                .field_borrows = al_info.elem.borrows,
                                                .arg_ptr = al_info.elem.arg_target,
                                                .global_ptr = al_info.elem.global_target,
                                                .alloc_borrow_src = al_info.src_aidx,
                                            });
                                            try self.propagateAllocatorArgEscape(state, inst, call.args);
                                            clearSingleWholeAllocContents(state, self.getPlaces(recv));
                                            if (al_info.elem.borrows.len > 0) {
                                                var owned_b_places: std.ArrayList(Place) = .empty;
                                                var any_mut = false;
                                                for (al_info.elem.borrows) |sb| {
                                                    try owned_b_places.append(self.arena, sb.place);
                                                    if (sb.is_mut) any_mut = true;
                                                }
                                                pending_borrow_places = owned_b_places.items;
                                                pending_borrow_ref = inst.toRef();
                                                pending_borrow_is_mut = any_mut;
                                                pending_borrow_is_slice = false;
                                            }
                                        } else if (is_elem_val_ret) {
                                            const recv_esc = try self.mergeEscapeLists(self.getEscape(recv), al_info.elem.esc);
                                            const fallback = [1]Place{.{ .root = .{ .call_buf = inst } }};
                                            const out_ps = if (al_info.elem.places.len > 0) al_info.elem.places else &fallback;
                                            try self.setInstVal(inst, .{
                                                .escape = recv_esc,
                                                .arg_ptr = self.isArgPtr(recv) or al_info.elem.arg_target,
                                                .global_ptr = self.getGlobalNav(recv) orelse al_info.elem.global_target,
                                                .places = out_ps,
                                                .field_borrows = al_info.elem.borrows,
                                                .borrow_parent = recv.toIndex(),
                                                .alloc_borrow_src = al_info.src_aidx,
                                            });
                                            if (al_info.elem.places.len > 0) {
                                                pending_borrow_places = out_ps;
                                                pending_borrow_ref = recv;
                                                pending_borrow_is_mut = isMutablePtrOrSlice(ret_ty, self.zcu);
                                                pending_borrow_is_slice = false;
                                            }
                                        } else {
                                            const recv_esc = try self.mergeEscapeLists(self.getEscape(recv), al_info.elem.esc);
                                            try self.setEscape(inst, recv_esc);
                                            var backing_ps = try self.mergeOpaqueAsPlaces(self.getPlaces(recv), self.getOpaqueFieldPlaces(recv));
                                            if (backing_ps.len == 0) {
                                                if (recv.toIndex()) |ri| {
                                                    if (tags[@backingInt(ri)] == .load) {
                                                        backing_ps = self.getPlaces(datas[@backingInt(ri)].ty_op.operand);
                                                    }
                                                }
                                            }
                                            var cont_ps: std.ArrayList(Place) = .empty;
                                            for (backing_ps) |bp| {
                                                var p = try ZestPlace.appendProjToPlace(self.arena, bp, .{ .field = 0 });
                                                p.is_container_slice = true;
                                                try cont_ps.append(self.arena, p);
                                            }
                                            const fallback = [1]Place{.{ .root = .{ .call_buf = inst } }};
                                            const out_ps = if (cont_ps.items.len > 0) cont_ps.items else &fallback;
                                            try self.setInstVal(inst, .{
                                                .escape = recv_esc,
                                                .arg_ptr = self.isArgPtr(recv),
                                                .global_ptr = self.getGlobalNav(recv),
                                                .places = out_ps,
                                                .borrow_parent = recv.toIndex(),
                                                .alloc_borrow_src = al_info.src_aidx,
                                            });
                                            pending_borrow_places = out_ps;
                                            pending_borrow_ref = recv;
                                            const ret_ro = isMutablePtrOrSlice(ret_ty, self.zcu) and unwrapped_ret.isSlice(self.zcu) and self.isSliceResultReadOnly(inst);
                                            pending_borrow_is_mut = isMutablePtrOrSlice(ret_ty, self.zcu) and !ret_ro;
                                            pending_borrow_is_slice = unwrapped_ret.isSlice(self.zcu);
                                        }
                                    } else {
                                        try self.setEscape(inst, try self.mergeEscapeLists(self.getEscape(recv), al_info.elem.esc));
                                    }
                                } else if (is_to_owned or is_to_managed) {
                                    clearSingleWholeAllocContents(state, self.getPlaces(recv));
                                }
                            },
                            .none => unreachable,
                        }
                    } else if (mal_field_idx) |field_idx| {
                        const recv = call.args[0];
                        var backing_ps = try self.mergeOpaqueAsPlaces(self.getPlaces(recv), self.getOpaqueFieldPlaces(recv));
                        if (backing_ps.len == 0) {
                            if (recv.toIndex()) |ri| {
                                if (tags[@backingInt(ri)] == .load) {
                                    backing_ps = self.getPlaces(datas[@backingInt(ri)].ty_op.operand);
                                }
                            }
                        }
                        const fallback = [1]Place{.{ .root = .{ .call_buf = inst } }};
                        const srcs = if (backing_ps.len > 0) backing_ps else &fallback;
                        var out_ps: std.ArrayList(Place) = .empty;
                        for (srcs) |bp| {
                            var p = bp;
                            p.projs = try self.appendProj(bp.projs, .{ .soa_col = field_idx });
                            p.has_pending_offset = false;
                            p.pending_elem_offset = null;
                            try out_ps.append(self.arena, p);
                        }
                        mal_items_places = out_ps.items;
                        try self.setInstVal(inst, .{
                            .escape = self.getEscape(recv),
                            .arg_ptr = self.isArgPtr(recv),
                            .global_ptr = self.getGlobalNav(recv),
                            .places = mal_items_places,
                            .borrow_parent = recv.toIndex(),
                        });
                        pending_borrow_places = mal_items_places;
                        pending_borrow_ref = recv;
                        const mal_slice_readonly = isMutablePtrOrSlice(ret_ty, self.zcu) and self.isSliceResultReadOnly(inst);
                        if (mal_slice_readonly) {
                            try self.readonly_mal_insts.put(self.arena, inst, {});
                        }
                        pending_borrow_is_mut = isMutablePtrOrSlice(ret_ty, self.zcu) and !mal_slice_readonly;
                        pending_borrow_is_slice = true;
                    } else if (self.isMultiArrayListSliceCall(call.callee, call.args, ret_ty)) {
                        is_mal_slice_call = true;
                        const recv = call.args[0];
                        var src_ref = recv;
                        var backing_ps = try self.mergeOpaqueAsPlaces(self.getPlaces(recv), self.getOpaqueFieldPlaces(recv));
                        if (backing_ps.len == 0) {
                            if (recv.toIndex()) |ri| {
                                if (tags[@backingInt(ri)] == .load) {
                                    src_ref = datas[@backingInt(ri)].ty_op.operand;
                                    backing_ps = self.getPlaces(src_ref);
                                }
                            }
                        }
                        if (backing_ps.len == 0) {
                            backing_ps = try self.singlePlaceSlice(.{ .root = .{ .call_buf = inst } });
                        }
                        const mal_val_readonly = self.isMultiArrayListSliceResultReadOnly(inst);
                        if (mal_val_readonly) {
                            try self.readonly_mal_insts.put(self.arena, inst, {});
                        }
                        try self.setInstVal(inst, .{
                            .escape = try self.mergeEscapeLists(self.getEscape(recv), self.getEscape(src_ref)),
                            .arg_ptr = self.isArgPtr(recv) or self.isArgPtr(src_ref),
                            .global_ptr = self.getGlobalNav(recv) orelse self.getGlobalNav(src_ref),
                            .opaque_field_places = try ZestPlace.placesToOpaque(self.arena, backing_ps, !mal_val_readonly),
                            .borrow_parent = recv.toIndex(),
                        });
                        pending_borrow_places = backing_ps;
                        pending_borrow_ref = recv;
                        pending_borrow_is_mut = !mal_val_readonly;
                        pending_borrow_is_slice = true;
                    } else if (mal_val_kind != .none) {
                        const recv = call.args[0];
                        var backing_ps = (try self.collectOutSliceBacking(state, recv)).places;
                        if (backing_ps.len == 0) {
                            if (recv.toIndex()) |ri| {
                                if (tags[@backingInt(ri)] == .load) {
                                    backing_ps = self.getPlaces(datas[@backingInt(ri)].ty_op.operand);
                                }
                            }
                        }
                        out_slice_mut_backing = backing_ps;
                        out_slice_mut_is_mut = (mal_val_kind == .mut);
                        if (mal_val_kind == .clone and typeCanContainPtrOrSlice(ret_ty, self.zcu)) {
                            try self.propagateAllocatorArgEscape(state, inst, call.args);
                            (try self.getOrCreateInstVal(inst)).opaque_field_places = try ZestPlace.singleOpaquePlaceSlice(self.arena, .{
                                .place = .{ .root = .{ .call_buf = inst } },
                                .is_mut = true,
                            });
                        }
                    } else if (isMemAllocatorType(unwrapped_ret, self.zcu)) {
                        for (call.args) |arg| {
                            for (self.getEscape(arg)) |es| {
                                if (es.kind == .arena_allocator) {
                                    const provs = try self.arena.alloc(EscapeSource, 1);
                                    provs[0] = .{ .alloc_idx = es.alloc_idx, .kind = .arena_allocator };
                                    try self.setEscape(inst, provs);
                                    break;
                                }
                            }
                        }
                    } else if (typeCanContainPtrOrSlice(ret_ty, self.zcu)) {
                        try self.propagateAllocatorArgEscape(state, inst, call.args);
                        if (!ZestCommon.isStdMemAllocatorDupeScalar(self.zcu, air, call.callee, call.args)) {
                            var arg_escs: std.ArrayList(EscapeSource) = .empty;
                            for (call.args) |arg| {
                                try self.collectNonAllocArgEscapes(state, arg, air.typeOf(arg, ip), &arg_escs, 0);
                            }
                            if (arg_escs.items.len > 0) {
                                const merged = try self.mergeEscapeLists(self.getEscape(inst.toRef()), arg_escs.items);
                                try self.setEscape(inst, merged);
                            }
                        }
                        if (isTypedPtrOrSlice(ret_ty, self.zcu)) {
                            var has_allocator_arg = false;
                            for (call.args) |arg| {
                                const arg_ty = air.typeOf(arg, ip);
                                const u_arg_ty = unwrapOptAndErr(arg_ty, self.zcu);
                                if (typeContainsMemAllocator(arg_ty, self.zcu) or
                                    (!isPoisonOrNone(u_arg_ty) and isTypedPtrOrSlice(u_arg_ty, self.zcu) and
                                        typeContainsMemAllocator(u_arg_ty.childType(self.zcu), self.zcu)))
                                {
                                    has_allocator_arg = true;
                                    break;
                                }
                            }
                            if (!has_allocator_arg) {
                                const ret_is_mut = isMutablePtrOrSlice(ret_ty, self.zcu);
                                const ret_is_slice = unwrapped_ret.isSlice(self.zcu);
                                var out_ps: []const Place = &.{};
                                {
                                    var non_alloc_caps: std.ArrayList(CallArgPlace) = .empty;
                                    var arg_spills: []const Air.Inst.Index = &.{};
                                    for (call.args, 0..) |arg, arg_idx| {
                                        const arg_ty = air.typeOf(arg, ip);
                                        if (isMemAllocatorType(unwrapOptAndErr(arg_ty, self.zcu), self.zcu)) continue;
                                        try self.collectCallArgPlaces(state, arg, arg_ty, &non_alloc_caps, 0, @intCast(arg_idx));
                                        arg_spills = try self.appendSpillParent(arg_spills, arg.toIndex());
                                    }
                                    if (non_alloc_caps.items.len > 0) {
                                        var chosen: std.ArrayList(Place) = .empty;
                                        if (ret_is_mut) {
                                            for (non_alloc_caps.items) |cap| {
                                                if (cap.is_mut or cap.can_interior_mut) {
                                                    try chosen.append(self.arena, cap.place);
                                                }
                                            }
                                        }
                                        if (chosen.items.len == 0) {
                                            for (non_alloc_caps.items) |cap| {
                                                try chosen.append(self.arena, cap.place);
                                            }
                                        }
                                        var narrowed = false;
                                        const ret_child_ty = unwrapOptAndErr(unwrapped_ret.childType(self.zcu), self.zcu);
                                        if (!isPoisonOrNone(ret_child_ty) and
                                            !typeCanContainMutablePtrOrSlice(ret_child_ty, self.zcu) and
                                            call.args.len >= 1)
                                        {
                                            var only_direct_arg0 = true;
                                            for (non_alloc_caps.items) |cap| {
                                                if (cap.arg_pos != 0 or cap.is_inner_borrow) {
                                                    only_direct_arg0 = false;
                                                    break;
                                                }
                                            }
                                            if (only_direct_arg0) {
                                                if (self.summarizeCalleeParam0Fields(call.callee, call.args[0])) |sum| {
                                                    if (!sum.ret_unknown and sum.ret_fields_mask != 0) {
                                                        var proj_list: std.ArrayList(Place) = .empty;
                                                        for (chosen.items) |cp| {
                                                            var m = sum.ret_fields_mask;
                                                            while (m != 0) {
                                                                const fi: u32 = @intCast(@ctz(m));
                                                                m &= m - 1;
                                                                try proj_list.append(self.arena, try ZestPlace.appendProjToPlace(self.arena, cp, .{ .field = fi }));
                                                            }
                                                        }
                                                        out_ps = try self.mergePlaceLists(&.{}, proj_list.items);
                                                        narrowed = true;
                                                    }
                                                }
                                            }
                                        }
                                        if (!narrowed) {
                                            out_ps = try self.mergePlaceLists(&.{}, chosen.items);
                                        }
                                    }
                                    if (arg_spills.len > 0 and out_ps.len > 0) {
                                        (try self.getOrCreateInstVal(inst)).spill_parents = arg_spills;
                                    }
                                }
                                if (out_ps.len > 0) {
                                    try self.setInstPlaces(inst, out_ps);
                                    const ret_ro = ret_is_mut and ret_is_slice and self.isSliceResultReadOnly(inst);
                                    const eff_mut = ret_is_mut and !ret_ro and self.usedOnlyAsCopyOverlapSource(inst, 0) == null;
                                    if (!(eff_mut and self.isImmediateReadOnlyCoercionChain(inst, cur_pos)) and
                                        !self.isImmediateLoad(inst, cur_pos) and
                                        !self.isStoredOnlyIntoLocalAlloc(inst))
                                    {
                                        pending_borrow_places = out_ps;
                                        pending_borrow_ref = inst.toRef();
                                        pending_borrow_is_mut = eff_mut;
                                        pending_borrow_is_slice = ret_is_slice;
                                    }
                                } else {
                                    try ZestPlace.clearBorrowsForRoot(self.arena, state, .{ .call_buf = inst });
                                    try self.setInstPlace(inst, .{ .root = .{ .call_buf = inst } });
                                }
                            } else {
                                // Give heap-allocated slices/ptrs their own PlaceRoot so @memcpy/sub-slicing works,
                                // and retire any stale borrows from earlier loop iterations of this call site.
                                try ZestPlace.clearBorrowsForRoot(self.arena, state, .{ .call_buf = inst });
                                try self.setInstPlace(inst, .{
                                    .root = .{ .call_buf = inst },
                                });
                            }
                        } else if (!isStdThreadType(unwrapped_ret, self.zcu)) {
                            // Non-splitAt call returning a composite value containing pointers/slices:
                            // conservatively track pointer/slice args (or call_buf) so distinct fields of a
                            // spoofed or opaque return struct cannot silently alias each other.
                            const ret_can_mut = typeCanContainMutablePtrOrSlice(ret_ty, self.zcu);
                            var opaque_ps: []const OpaquePlace = &.{};
                            var arg_caps: std.ArrayList(CallArgPlace) = .empty;
                            var comp_iv: InstVal = .{};
                            for (call.args, 0..) |arg, arg_idx| {
                                const arg_ty = air.typeOf(arg, ip);
                                if (isMemAllocatorType(unwrapOptAndErr(arg_ty, self.zcu), self.zcu)) continue;
                                arg_caps.clearRetainingCapacity();
                                try self.collectCallArgPlaces(state, arg, arg_ty, &arg_caps, 0, @intCast(arg_idx));
                                for (arg_caps.items) |cap| {
                                    const single = [1]OpaquePlace{.{
                                        .place = cap.place,
                                        .is_mut = (cap.is_mut or cap.can_interior_mut) and ret_can_mut,
                                    }};
                                    opaque_ps = try self.mergeOpaquePlaceLists(opaque_ps, &single);
                                }
                                if (arg.toIndex()) |ai| {
                                    const aiv = self.getInstVal(ai);
                                    try self.mergeAllocBorrowSrcs(&comp_iv, aiv.alloc_borrow_src, aiv.alloc_borrow_srcs);
                                }
                                if (isTypedPtrOrSlice(arg_ty, self.zcu)) {
                                    for (self.getPlaces(arg)) |ap| {
                                        if (ap.root == .local_alloc and ap.projs.len == 0 and ap.root.local_alloc < state.allocs.len) {
                                            const as = state.allocs[ap.root.local_alloc];
                                            if (as.stored_borrows.len > 0 or as.is_out_slice) {
                                                try self.mergeAllocBorrowSrcs(&comp_iv, ap.root.local_alloc, &.{});
                                            }
                                        }
                                    }
                                }
                            }
                            if (opaque_ps.len == 0) {
                                opaque_ps = try ZestPlace.singleOpaquePlaceSlice(self.arena, .{
                                    .place = .{ .root = .{ .call_buf = inst } },
                                    .is_mut = ret_can_mut,
                                });
                            }
                            const iv_ptr = try self.getOrCreateInstVal(inst);
                            iv_ptr.opaque_field_places = opaque_ps;
                            try self.mergeAllocBorrowSrcs(iv_ptr, comp_iv.alloc_borrow_src, comp_iv.alloc_borrow_srcs);
                        }
                    }

                    // 2. Check aliasing between arguments of the call AND against active live borrows
                    const call_include_mal = al_kind == .mut_clear or al_kind == .mut_other or
                        al_kind == .mut_store_item or al_kind == .mut_store_ntimes or
                        al_kind == .mut_store_slice or mal_val_kind == .mut;
                    if (self.isAliasCheckActive()) {
                        self.pruneDeadBorrows(state, cur_pos);
                        const call_overwrite_target = self.getImmediateOverwriteTargetForCall(state, inst, cur_pos, cur_pos);
                        if (report_errors and !self.isMemAllocatorFreeOrDestroy(call.callee, call.args)) {
                            var arg_places: std.ArrayList(CallArgPlace) = .empty;
                            for (call.args, 0..) |arg, arg_idx| {
                                if (arg_idx == 0 and mal_items_places.len > 0) {
                                    for (mal_items_places) |mp| {
                                        try arg_places.append(self.arena, .{
                                            .place = mp,
                                            .is_mut = pending_borrow_is_mut,
                                            .is_slice = true,
                                            .ref = arg,
                                            .arg_pos = 0,
                                        });
                                    }
                                } else if (arg_idx == 0 and mal_val_kind != .none) {
                                    const arg0_ty = unwrapOptAndErr(air.typeOf(arg, ip), self.zcu);
                                    if (arg0_ty.zigTypeTag(self.zcu) == .pointer) {
                                        const arg0_is_mut = isMutablePtrOrSlice(arg0_ty, self.zcu);
                                        for (self.getPlaces(arg)) |p| {
                                            var dup = false;
                                            for (out_slice_mut_backing) |bp| {
                                                if (ZestPlace.placeEql(bp, p)) {
                                                    dup = true;
                                                    break;
                                                }
                                            }
                                            if (dup) continue;
                                            try arg_places.append(self.arena, .{
                                                .place = p,
                                                .is_mut = arg0_is_mut,
                                                .is_slice = false,
                                                .ref = arg,
                                                .arg_pos = 0,
                                            });
                                        }
                                    }
                                    for (out_slice_mut_backing) |bp| {
                                        try arg_places.append(self.arena, .{
                                            .place = bp,
                                            .is_mut = out_slice_mut_is_mut,
                                            .is_slice = true,
                                            .ref = arg,
                                            .arg_pos = 0,
                                        });
                                    }
                                } else if (arg_idx == 0 and is_mal_slice_call and !isMultiArrayListSliceStruct(unwrapOptAndErr(air.typeOf(arg, ip), self.zcu), self.zcu)) {
                                    // `MultiArrayList.slice()` borrow-checking uses `pending_borrow_places` with `!mal_val_readonly`.
                                } else if (arg_idx == 0 and al_read_val_arg0) {
                                    const start_cap_idx = arg_places.items.len;
                                    try self.collectCallArgPlaces(state, arg, air.typeOf(arg, ip), &arg_places, 0, @intCast(arg_idx));
                                    for (arg_places.items[start_cap_idx..]) |*cap| {
                                        cap.is_mut = false;
                                    }
                                } else if (arg_idx == 0) {
                                    const start_cap_idx = arg_places.items.len;
                                    try self.collectCallArgPlaces(state, arg, air.typeOf(arg, ip), &arg_places, 0, @intCast(arg_idx));
                                    var has_inner = false;
                                    for (arg_places.items[start_cap_idx..]) |cap| {
                                        if (cap.is_inner_borrow or cap.is_depth_overflow) {
                                            has_inner = true;
                                            break;
                                        }
                                    }
                                    if (!has_inner) {
                                        if (self.summarizeCalleeParam0Fields(call.callee, arg)) |sum| {
                                            if (!sum.access_unknown) {
                                                const touched_mask = sum.mut_fields_mask | sum.read_fields_mask;
                                                var narrowed_caps: std.ArrayList(CallArgPlace) = .empty;
                                                for (arg_places.items[start_cap_idx..]) |cap| {
                                                    var m = touched_mask;
                                                    while (m != 0) {
                                                        const fi: u32 = @intCast(@ctz(m));
                                                        const bit = @as(u64, 1) << @intCast(fi);
                                                        m &= m - 1;
                                                        var ncap = cap;
                                                        ncap.place = try ZestPlace.appendProjToPlace(self.arena, cap.place, .{ .field = fi });
                                                        ncap.is_mut = cap.is_mut and ((sum.mut_fields_mask & bit) != 0);
                                                        try narrowed_caps.append(self.arena, ncap);
                                                    }
                                                }
                                                arg_places.items.len = start_cap_idx;
                                                try arg_places.appendSlice(self.arena, narrowed_caps.items);
                                            }
                                        }
                                    }
                                } else {
                                    try self.collectCallArgPlaces(state, arg, air.typeOf(arg, ip), &arg_places, 0, @intCast(arg_idx));
                                }
                            }

                            const is_copy_overlap_safe = self.isStdMemCopyOverlapSafeCall(call.callee, call.args);
                            const is_do_not_optimize_away = blk_dnoa: {
                                const nav = resolveOrigCalleeNav(self.zcu, call.callee) orelse break :blk_dnoa false;
                                if (!ZestCommon.isStdModNav(self.zcu, nav)) break :blk_dnoa false;
                                const obj = ip.getNav(nav);
                                break :blk_dnoa std.mem.indexOf(u8, obj.fqn.toSlice(ip), "mem.") != null and
                                    std.mem.eql(u8, obj.name.toSlice(ip), "doNotOptimizeAway");
                            };
                            for (arg_places.items, 0..) |ai, i| {
                                for (arg_places.items[i + 1 ..]) |aj| {
                                    if (is_do_not_optimize_away and ai.arg_pos == aj.arg_pos) continue;
                                    if (ai.arg_pos == aj.arg_pos and
                                        ai.chunk_root != null and ai.chunk_root == aj.chunk_root and
                                        ai.chunk_idx != aj.chunk_idx) continue;
                                    if (is_copy_overlap_safe and !ai.is_inner_borrow and !aj.is_inner_borrow and
                                        ((ai.arg_pos == 0 and aj.arg_pos == 1) or
                                            (ai.arg_pos == 1 and aj.arg_pos == 0))) continue;
                                    if (!ai.is_mut and !aj.is_mut) continue;
                                    if (!ai.is_depth_overflow and !aj.is_depth_overflow and
                                        !ZestPlace.placesOverlapEx(ai.place, ai.is_mut, aj.place, aj.is_mut)) continue;

                                    if (ai.is_mut and aj.is_mut and ai.is_slice and aj.is_slice) {
                                        try self.reportAliasConflict(
                                            "zest.alias.slice_overlap",
                                            "cannot pass overlapping mutable slices to the same call",
                                            self.currentLoc(),
                                            null,
                                        );
                                    }
                                    if (ai.is_mut and aj.is_mut) {
                                        try self.reportAliasConflict(
                                            "zest.alias.mut_mut",
                                            "cannot pass overlapping mutable pointers to the same call",
                                            self.currentLoc(),
                                            null,
                                        );
                                    }
                                    try self.reportAliasConflict(
                                        "zest.alias.mut_shared",
                                        "cannot pass overlapping mutable and shared pointers to the same call",
                                        self.currentLoc(),
                                        null,
                                    );
                                }

                                // Check against existing live borrows (e.g. `list.append` while `list.items` is live).
                                // `MultiArrayList.items(.col)` produces a new slice borrow rather than passing an
                                // existing borrow as a call arg, so overlapping slices report `zest.alias.slice_overlap`.
                                const skip_copy_dest_ref: ?Air.Inst.Ref = if (is_copy_overlap_safe and ai.arg_pos == 1 and call.args.len >= 1)
                                    call.args[0]
                                else
                                    null;
                                try self.checkBorrowConflictEx2(
                                    state,
                                    ai.place,
                                    ai.is_mut,
                                    ai.is_slice,
                                    ai.ref,
                                    false,
                                    !(ai.arg_pos == 0 and mal_items_places.len > 0),
                                    false,
                                    call_overwrite_target,
                                    skip_copy_dest_ref,
                                    cur_pos,
                                    report_errors,
                                    call_include_mal,
                                    ai.is_depth_overflow,
                                );
                            }

                            if (mal_val_kind == .none) {
                                for (out_slice_mut_backing) |bp| {
                                    try self.checkBorrowConflictEx2(
                                        state,
                                        bp,
                                        out_slice_mut_is_mut,
                                        true,
                                        call.args[0],
                                        false,
                                        true,
                                        false,
                                        call_overwrite_target,
                                        null,
                                        cur_pos,
                                        report_errors,
                                        call_include_mal,
                                        false,
                                    );
                                }
                            }
                        }

                        if (self.isStdMemCopyCall(call.callee, call.args)) {
                            try self.propagatePtrBearingCopy(state, call.args[0], call.args[1], report_errors);
                        }

                        if (pending_store_info) |psi| {
                            if (pending_store_dests_a.len > 0) {
                                try self.recordContainerElemIntoPlaces(state, pending_store_dests_a, psi);
                            }
                            if (pending_store_dests_b.len > 0) {
                                try self.recordContainerElemIntoPlaces(state, pending_store_dests_b, psi);
                            }
                        }

                        if (pending_borrow_places.len > 0 and self.isLiveInFuture(inst, cur_pos) and
                            !self.isUsedOnlyForMemcpyOrMemmove(inst, 0))
                        {
                            for (pending_borrow_places) |bp| {
                                try self.checkBorrowConflictEx2(
                                    state,
                                    bp,
                                    pending_borrow_is_mut,
                                    pending_borrow_is_slice,
                                    pending_borrow_ref,
                                    false,
                                    false,
                                    false,
                                    call_overwrite_target,
                                    null,
                                    cur_pos,
                                    report_errors,
                                    call_include_mal,
                                    false,
                                );
                            }
                            for (pending_borrow_places) |bp| {
                                try state.borrows.append(self.arena, .{
                                    .def_inst = inst,
                                    .parent_inst = pending_borrow_ref.toIndex(),
                                    .place = bp,
                                    .is_mut = pending_borrow_is_mut,
                                    .is_slice = pending_borrow_is_slice,
                                    .scope_inst = self.currentScopeInst(),
                                    .has_been_used = true,
                                    .loc = self.currentLoc(),
                                });
                            }
                        }
                    }
                },

                // Returns
                .ret, .ret_safe => {
                    const op = data.un_op;
                    const ret_ty = air.typeOf(op, ip);
                    try self.checkEscapeOnReturn(ret_ty, self.getEscape(op), report_errors);
                    return .terminated;
                },
                .ret_load => {
                    const ptr = data.un_op;
                    const ptr_ty = air.typeOf(ptr, ip);
                    const ret_ty = if (ptr_ty.zigTypeTag(self.zcu) == .pointer) ptr_ty.childType(self.zcu) else ptr_ty;
                    for (self.getPlaces(ptr)) |p| {
                        if (p.root == .local_alloc and p.root.local_alloc < state.allocs.len) {
                            try self.checkEscapeOnReturn(ret_ty, state.allocs[p.root.local_alloc].escape_provs, report_errors);
                        }
                    }
                    return .terminated;
                },

                // Control flow
                .block => {
                    const blk = air.unwrapBlock(inst);
                    const saved_dbg = self.cur_dbg;
                    try self.initBlockJoin(inst, cur_pos, self.inst_end[idx]);
                    _ = try self.analyzeBody(blk.body, state, report_errors);
                    _ = self.scope_stack.pop();
                    self.cur_dbg = saved_dbg;

                    ZestPlace.popScopeBorrows(state, inst);
                    if (!(try self.finishBlockJoin(state, inst, cur_pos, report_errors))) {
                        return .terminated;
                    }
                },
                .dbg_inline_block => {
                    const dbg_blk = air.unwrapDbgBlock(inst);
                    const saved_nav = self.cur_nav;
                    const saved_dbg = self.cur_dbg;
                    const saved_is_zest = self.cur_is_zest;
                    const saved_caller_is_zest = self.caller_is_zest;
                    const saved_skip_inline = self.skip_inline_container_borrows;
                    const inline_nav = self.zcu.funcInfo(dbg_blk.func).owner_nav;
                    const is_handled_container = ZestCommon.isHandledStdContainerNav(self.zcu, inline_nav);

                    var inline_store_info: ?ContainerElemInfo = null;
                    var inline_store_dests: []const Place = &.{};
                    if (is_handled_container and self.isAliasCheckActive()) {
                        var inline_args: std.ArrayList(Air.Inst.Ref) = .empty;
                        for (dbg_blk.body) |sub_inst| {
                            const sidx = @backingInt(sub_inst);
                            if (tags[sidx] != .dbg_arg_inline) continue;
                            try inline_args.append(self.arena, datas[sidx].pl_op.operand);
                        }
                        const ret_ty = air.typeOfIndex(inst, ip);
                        const inl_al_kind = ZestCommon.classifyArrayListNav(self.zcu, air, inline_nav, inline_args.items, ret_ty);
                        if (inl_al_kind != .none and inline_args.items.len >= 1) {
                            const recv = inline_args.items[0];
                            if (inl_al_kind == .mut_store_item or inl_al_kind == .mut_store_ntimes or inl_al_kind == .mut_store_slice) {
                                if (inline_args.items.len >= 2 and
                                    isMemAllocatorType(unwrapOptAndErr(air.typeOf(inline_args.items[1], ip), self.zcu), self.zcu))
                                {
                                    try self.propagateArenaAllocToRecv(state, recv, inline_args.items[1]);
                                }
                                const elem_arg_opt: ?Air.Inst.Ref = if (inl_al_kind == .mut_store_ntimes)
                                    (if (inline_args.items.len >= 3) inline_args.items[inline_args.items.len - 2] else null)
                                else if (inline_args.items.len >= 2)
                                    inline_args.items[inline_args.items.len - 1]
                                else
                                    null;
                                if (elem_arg_opt) |elem_arg| {
                                    const raw_elem_ty = air.typeOf(elem_arg, ip);
                                    const u_raw = unwrapOptAndErr(raw_elem_ty, self.zcu);
                                    const elem_ty = if (inl_al_kind == .mut_store_slice and !isPoisonOrNone(u_raw) and u_raw.isSlice(self.zcu))
                                        u_raw.childType(self.zcu)
                                    else
                                        raw_elem_ty;
                                    if (typeCanContainPtrOrSlice(elem_ty, self.zcu)) {
                                        const info = try self.collectContainerElemInfo(state, elem_arg, inl_al_kind == .mut_store_slice);
                                        try self.checkEscapeProvsAgainstDest(state, recv, info.esc, report_errors);
                                        inline_store_info = info;
                                        inline_store_dests = self.getPlaces(recv);
                                    }
                                }
                            }
                            if (report_errors) {
                                self.pruneDeadBorrows(state, cur_pos);
                                var arg_places: std.ArrayList(CallArgPlace) = .empty;
                                for (inline_args.items, 0..) |arg, arg_idx| {
                                    if (arg_idx == 0 and inl_al_kind == .read_val) {
                                        const start_cap_idx = arg_places.items.len;
                                        try self.collectCallArgPlaces(state, arg, air.typeOf(arg, ip), &arg_places, 0, @intCast(arg_idx));
                                        for (arg_places.items[start_cap_idx..]) |*cap| {
                                            cap.is_mut = false;
                                        }
                                    } else {
                                        try self.collectCallArgPlaces(state, arg, air.typeOf(arg, ip), &arg_places, 0, @intCast(arg_idx));
                                    }
                                }
                                const inl_include_mal = inl_al_kind == .mut_clear or inl_al_kind == .mut_other or
                                    inl_al_kind == .mut_store_item or inl_al_kind == .mut_store_ntimes or inl_al_kind == .mut_store_slice;
                                for (arg_places.items, 0..) |ai, i| {
                                    for (arg_places.items[i + 1 ..]) |aj| {
                                        if (!ai.is_mut and !aj.is_mut) continue;
                                        if (!ai.is_depth_overflow and !aj.is_depth_overflow and
                                            !ZestPlace.placesOverlapEx(ai.place, ai.is_mut, aj.place, aj.is_mut)) continue;
                                        if (ai.is_mut and aj.is_mut) {
                                            try self.reportAliasConflict("zest.alias.mut_mut", "cannot pass overlapping mutable pointers to the same call", self.currentLoc(), null);
                                        }
                                        try self.reportAliasConflict("zest.alias.mut_shared", "cannot pass overlapping mutable and shared pointers to the same call", self.currentLoc(), null);
                                    }
                                    try self.checkBorrowConflictEx2(
                                        state,
                                        ai.place,
                                        ai.is_mut,
                                        ai.is_slice,
                                        ai.ref,
                                        false,
                                        true,
                                        false,
                                        null,
                                        null,
                                        cur_pos,
                                        report_errors,
                                        inl_include_mal,
                                        ai.is_depth_overflow,
                                    );
                                }
                            }
                        }
                    }

                    self.cur_nav = inline_nav;
                    self.cur_dbg = null;
                    self.caller_is_zest = saved_caller_is_zest or saved_is_zest;
                    self.cur_is_zest = self.zcu.fileByIndex(self.zcu.navFileScopeIndex(inline_nav)).isZest();
                    self.skip_inline_container_borrows = saved_skip_inline or is_handled_container;

                    try self.initBlockJoin(inst, cur_pos, self.inst_end[idx]);
                    const exit = try self.analyzeBody(dbg_blk.body, state, report_errors);
                    _ = self.scope_stack.pop();

                    self.cur_nav = saved_nav;
                    self.cur_dbg = saved_dbg;
                    self.cur_is_zest = saved_is_zest;
                    self.caller_is_zest = saved_caller_is_zest;
                    self.skip_inline_container_borrows = saved_skip_inline;

                    if (!(try self.finishBlockJoin(state, inst, cur_pos, report_errors)) and exit == .terminated) {
                        return .terminated;
                    }
                    if (inline_store_info) |isi| {
                        if (inline_store_dests.len > 0) {
                            try self.recordContainerElemIntoPlaces(state, inline_store_dests, isi);
                        }
                    }
                },
                .@"try", .try_cold => {
                    const tr = air.unwrapTry(inst);
                    try self.propagateForwardVal(inst, tr.error_union, .{
                        .places = true,
                        .global_ptr = false,
                        .composite = true,
                        .res_ty = air.typeOfIndex(inst, ip),
                    });

                    var err_state = try self.cloneState(state);
                    const saved_dbg = self.cur_dbg;
                    const arm_start: u32 = if (tr.else_body.len > 0) self.inst_pos[@backingInt(tr.else_body[0])] else cur_pos;
                    const arm_end: u32 = if (tr.else_body.len > 0) self.inst_end[@backingInt(tr.else_body[tr.else_body.len - 1])] else cur_pos;
                    try self.scope_stack.append(self.arena, .{
                        .kind = .arm,
                        .inst = null,
                        .start_pos = arm_start,
                        .end_pos = arm_end,
                        .container_end_pos = self.inst_end[idx],
                        .never_resumes_parent = true,
                    });
                    _ = try self.analyzeBody(tr.else_body, &err_state, report_errors);
                    _ = self.scope_stack.pop();
                    self.cur_dbg = saved_dbg;
                },
                .try_ptr, .try_ptr_cold => {
                    const tp = air.unwrapTryPtr(inst);
                    try self.propagateForwardVal(inst, tp.error_union_ptr, .{
                        .places = true,
                        .global_ptr = false,
                    });

                    var err_state = try self.cloneState(state);
                    const saved_dbg = self.cur_dbg;
                    const arm_start: u32 = if (tp.else_body.len > 0) self.inst_pos[@backingInt(tp.else_body[0])] else cur_pos;
                    const arm_end: u32 = if (tp.else_body.len > 0) self.inst_end[@backingInt(tp.else_body[tp.else_body.len - 1])] else cur_pos;
                    try self.scope_stack.append(self.arena, .{
                        .kind = .arm,
                        .inst = null,
                        .start_pos = arm_start,
                        .end_pos = arm_end,
                        .container_end_pos = self.inst_end[idx],
                        .never_resumes_parent = true,
                    });
                    _ = try self.analyzeBody(tp.else_body, &err_state, report_errors);
                    _ = self.scope_stack.pop();
                    self.cur_dbg = saved_dbg;
                },
                .cond_br => {
                    const cb = air.unwrapCondBr(inst);
                    const saved_dbg = self.cur_dbg;
                    var then_state = try self.cloneState(state);

                    if (cb.then_body.len > 0) {
                        const ts = self.inst_pos[@backingInt(cb.then_body[0])];
                        const te = self.inst_end[@backingInt(cb.then_body[cb.then_body.len - 1])];
                        try self.scope_stack.append(self.arena, .{
                            .kind = .arm,
                            .inst = null,
                            .start_pos = ts,
                            .end_pos = te,
                            .container_end_pos = self.inst_end[idx],
                            .never_resumes_parent = self.bodyAlwaysReturns(cb.then_body, 0),
                        });
                        _ = try self.analyzeBody(cb.then_body, &then_state, report_errors);
                        _ = self.scope_stack.pop();
                    }

                    self.cur_dbg = saved_dbg;
                    if (cb.else_body.len > 0) {
                        const es = self.inst_pos[@backingInt(cb.else_body[0])];
                        const ee = self.inst_end[@backingInt(cb.else_body[cb.else_body.len - 1])];
                        try self.scope_stack.append(self.arena, .{
                            .kind = .arm,
                            .inst = null,
                            .start_pos = es,
                            .end_pos = ee,
                            .container_end_pos = self.inst_end[idx],
                            .never_resumes_parent = self.bodyAlwaysReturns(cb.else_body, 0),
                        });
                        _ = try self.analyzeBody(cb.else_body, state, report_errors);
                        _ = self.scope_stack.pop();
                    }
                    return .terminated;
                },
                .switch_br => {
                    const sw = air.unwrapSwitch(inst);
                    const saved_dbg = self.cur_dbg;
                    var it = sw.iterateCases();
                    while (it.next()) |c| {
                        self.cur_dbg = saved_dbg;
                        var case_state = try self.cloneState(state);
                        if (c.body.len > 0) {
                            const cs = self.inst_pos[@backingInt(c.body[0])];
                            const ce = self.inst_end[@backingInt(c.body[c.body.len - 1])];
                            try self.scope_stack.append(self.arena, .{
                                .kind = .arm,
                                .inst = null,
                                .start_pos = cs,
                                .end_pos = ce,
                                .container_end_pos = self.inst_end[idx],
                                .never_resumes_parent = self.bodyAlwaysReturns(c.body, 0),
                            });
                            _ = try self.analyzeBody(c.body, &case_state, report_errors);
                            _ = self.scope_stack.pop();
                        }
                    }
                    const else_body = it.elseBody();
                    if (else_body.len > 0) {
                        self.cur_dbg = saved_dbg;
                        const es = self.inst_pos[@backingInt(else_body[0])];
                        const ee = self.inst_end[@backingInt(else_body[else_body.len - 1])];
                        try self.scope_stack.append(self.arena, .{
                            .kind = .arm,
                            .inst = null,
                            .start_pos = es,
                            .end_pos = ee,
                            .container_end_pos = self.inst_end[idx],
                            .never_resumes_parent = self.bodyAlwaysReturns(else_body, 0),
                        });
                        _ = try self.analyzeBody(else_body, state, report_errors);
                        _ = self.scope_stack.pop();
                    }
                    return .terminated;
                },
                .loop => {
                    const blk = air.unwrapBlock(inst);
                    try self.scope_stack.append(self.arena, .{
                        .kind = .loop,
                        .inst = inst,
                        .start_pos = cur_pos,
                        .end_pos = self.inst_end[idx],
                        .container_end_pos = self.inst_end[idx],
                        .never_resumes_parent = false,
                    });
                    try self.analyzeLoop(inst, blk.body, state, report_errors);
                    _ = self.scope_stack.pop();
                    return .terminated;
                },
                .loop_switch_br => {
                    const sw = air.unwrapSwitch(inst);
                    try self.scope_stack.append(self.arena, .{
                        .kind = .loop,
                        .inst = inst,
                        .start_pos = cur_pos,
                        .end_pos = self.inst_end[idx],
                        .container_end_pos = self.inst_end[idx],
                        .never_resumes_parent = false,
                    });
                    defer _ = self.scope_stack.pop();

                    var header_state = try self.cloneState(state);
                    const saved_joins = try self.saveBlockJoins();
                    const saved_dbg = self.cur_dbg;
                    const saved_epoch = self.cur_split_epoch;
                    defer self.cur_split_epoch = saved_epoch;
                    const max_iters: usize = 8;
                    var iter: usize = 0;
                    while (iter < max_iters) : (iter += 1) {
                        self.cur_split_epoch = saved_epoch *% 4 +% (if (iter == 0) @as(u64, 1) else 2);
                        try self.restoreBlockJoins(saved_joins, true);
                        try self.loop_repeats.put(self.arena, inst, null);
                        var it = sw.iterateCases();
                        while (it.next()) |c| {
                            self.cur_dbg = saved_dbg;
                            var case_state = try self.cloneState(&header_state);
                            if (c.body.len > 0) {
                                const cs = self.inst_pos[@backingInt(c.body[0])];
                                const ce = self.inst_end[@backingInt(c.body[c.body.len - 1])];
                                try self.scope_stack.append(self.arena, .{
                                    .kind = .arm,
                                    .inst = null,
                                    .start_pos = cs,
                                    .end_pos = ce,
                                    .container_end_pos = self.inst_end[idx],
                                    .never_resumes_parent = self.bodyAlwaysReturns(c.body, 0),
                                });
                                _ = try self.analyzeBody(c.body, &case_state, false);
                                _ = self.scope_stack.pop();
                            }
                        }
                        const else_body = it.elseBody();
                        if (else_body.len > 0) {
                            self.cur_dbg = saved_dbg;
                            var else_state = try self.cloneState(&header_state);
                            const es = self.inst_pos[@backingInt(else_body[0])];
                            const ee = self.inst_end[@backingInt(else_body[else_body.len - 1])];
                            try self.scope_stack.append(self.arena, .{
                                .kind = .arm,
                                .inst = null,
                                .start_pos = es,
                                .end_pos = ee,
                                .container_end_pos = self.inst_end[idx],
                                .never_resumes_parent = self.bodyAlwaysReturns(else_body, 0),
                            });
                            _ = try self.analyzeBody(else_body, &else_state, false);
                            _ = self.scope_stack.pop();
                        }
                        const repeat_opt = self.loop_repeats.fetchRemove(inst).?.value;
                        if (repeat_opt) |repeat_state| {
                            if (!(try ZestPlace.joinStateInto(self.arena, &header_state, &repeat_state))) break;
                        } else break;
                    }

                    self.cur_split_epoch = saved_epoch *% 4 +% 3;
                    try self.restoreBlockJoins(saved_joins, false);
                    try self.loop_repeats.put(self.arena, inst, null);
                    var it = sw.iterateCases();
                    while (it.next()) |c| {
                        self.cur_dbg = saved_dbg;
                        var case_state = try self.cloneState(&header_state);
                        if (c.body.len > 0) {
                            const cs = self.inst_pos[@backingInt(c.body[0])];
                            const ce = self.inst_end[@backingInt(c.body[c.body.len - 1])];
                            try self.scope_stack.append(self.arena, .{
                                .kind = .arm,
                                .inst = null,
                                .start_pos = cs,
                                .end_pos = ce,
                                .container_end_pos = self.inst_end[idx],
                                .never_resumes_parent = self.bodyAlwaysReturns(c.body, 0),
                            });
                            _ = try self.analyzeBody(c.body, &case_state, report_errors);
                            _ = self.scope_stack.pop();
                        }
                    }
                    const else_body = it.elseBody();
                    if (else_body.len > 0) {
                        self.cur_dbg = saved_dbg;
                        const es = self.inst_pos[@backingInt(else_body[0])];
                        const ee = self.inst_end[@backingInt(else_body[else_body.len - 1])];
                        try self.scope_stack.append(self.arena, .{
                            .kind = .arm,
                            .inst = null,
                            .start_pos = es,
                            .end_pos = ee,
                            .container_end_pos = self.inst_end[idx],
                            .never_resumes_parent = self.bodyAlwaysReturns(else_body, 0),
                        });
                        _ = try self.analyzeBody(else_body, &header_state, report_errors);
                        _ = self.scope_stack.pop();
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

    const main_body = air.getMainBody();
    const end_pos: u32 = if (main_body.len > 0)
        checker.inst_end[@backingInt(main_body[main_body.len - 1])]
    else
        0;

    try checker.scope_stack.append(arena, .{
        .kind = .main,
        .inst = null,
        .start_pos = 1,
        .end_pos = end_pos,
        .container_end_pos = end_pos,
        .never_resumes_parent = true,
    });

    const alloc_states = try arena.alloc(AllocState, checker.allocs.items.len);
    @memset(alloc_states, .{});
    var state: AnalysisState = .{
        .allocs = alloc_states,
        .borrows = .empty,
    };

    _ = try checker.analyzeBody(main_body, &state, true);
}
