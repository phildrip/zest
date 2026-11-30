//! Zest Pass 2: Escape analysis (~Escapable lifetimes) and mutable aliasing / borrow checking.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Air = @import("Air.zig");
const InternPool = @import("InternPool.zig");
const Type = @import("Type.zig");
const Zcu = @import("Zcu.zig");
const ZestCheck = @import("ZestCheck.zig");
const DbgLoc = ZestCheck.DbgLoc;
const Note = ZestCheck.Note;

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

const EscapeKind = enum {
    local_ref,
    local_slice,
    temporary,
    arena_allocator,
    arena_alloc,
};

const EscapeSource = struct {
    alloc_idx: u32,
    kind: EscapeKind,
};

const PlaceRoot = union(enum) {
    local_alloc: u32,
    param: u32,
    call_buf: Air.Inst.Index,
    global_nav: InternPool.Nav.Index,
};

const SliceRange = struct {
    start: ?u64,
    end: ?u64,
};

const Place = struct {
    root: PlaceRoot,
    field_path: [8]u32 = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
    field_len: u8 = 0,
    field_truncated: bool = false,
    slice_range: ?SliceRange = null,
    is_container_slice: bool = false,
    pending_elem_offset: ?u64 = null,
    has_pending_offset: bool = false,
};

const Borrow = struct {
    def_inst: ?Air.Inst.Index,
    parent_inst: ?Air.Inst.Index,
    place: Place,
    is_mut: bool,
    is_slice: bool,
    scope_inst: ?Air.Inst.Index,
    has_been_used: bool,
    loc: DbgLoc,
    stored_field_idx: ?u32 = null,
};

const AllocState = struct {
    escape_provs: []const EscapeSource = &.{},
    stored_place: ?Place = null,
    stored_borrows: []const Borrow = &.{},
    arg_target: bool = false,
    global_target: ?InternPool.Nav.Index = null,
    spill_src_alloc: ?u32 = null,
};

const AnalysisState = struct {
    allocs: []AllocState,
    borrows: std.ArrayList(Borrow),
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

const DbgPos = struct {
    line: u32,
    column: u32,
};

const Checker = struct {
    arena: Allocator,
    zcu: *Zcu,
    air: *const Air,
    anal_unit: InternPool.AnalUnit,
    cur_nav: InternPool.Nav.Index,
    cur_dbg: ?DbgPos = null,
    cur_is_zest: bool,

    allocs: std.ArrayList(AllocInfo) = .empty,
    alloc_indices: std.AutoHashMapUnmanaged(Air.Inst.Index, u32) = .empty,

    // Pre-pass CFG & liveness tables indexed by `@backingInt(inst)`
    inst_pos: []u32 = &.{},
    inst_end: []u32 = &.{},
    pos_to_inst: []Air.Inst.Index = &.{},
    use_offsets: []u32 = &.{},
    use_counts: []u32 = &.{},
    use_positions: []u32 = &.{},
    next_pos: u32 = 1,

    // Per-SSA value tracked properties
    inst_escape: std.AutoHashMapUnmanaged(Air.Inst.Index, []const EscapeSource) = .empty,
    inst_place: std.AutoHashMapUnmanaged(Air.Inst.Index, Place) = .empty,
    inst_arg_ptr: std.AutoHashMapUnmanaged(Air.Inst.Index, bool) = .empty,
    inst_global_ptr: std.AutoHashMapUnmanaged(Air.Inst.Index, InternPool.Nav.Index) = .empty,
    inst_borrow_parent: std.AutoHashMapUnmanaged(Air.Inst.Index, Air.Inst.Index) = .empty,
    inst_alloc_borrow_src: std.AutoHashMapUnmanaged(Air.Inst.Index, u32) = .empty,
    inst_agg_elems: std.AutoHashMapUnmanaged(Air.Inst.Index, []const Air.Inst.Ref) = .empty,

    // Block/loop join state for flow-sensitive escape & borrow propagation
    block_joins: std.AutoHashMapUnmanaged(Air.Inst.Index, ?AnalysisState) = .empty,
    block_res_escape: std.AutoHashMapUnmanaged(Air.Inst.Index, []const EscapeSource) = .empty,
    block_res_place: std.AutoHashMapUnmanaged(Air.Inst.Index, ?Place) = .empty,
    block_res_arg_ptr: std.AutoHashMapUnmanaged(Air.Inst.Index, bool) = .empty,
    block_res_global_ptr: std.AutoHashMapUnmanaged(Air.Inst.Index, ?InternPool.Nav.Index) = .empty,
    loop_repeats: std.AutoHashMapUnmanaged(Air.Inst.Index, ?AnalysisState) = .empty,

    scope_stack: std.ArrayList(ScopeFrame) = .empty,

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
            .src_loc = ZestCheck.resolveLoc(self.zcu, dl),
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
        self.use_counts = try self.arena.alloc(u32, n);
        @memset(self.inst_pos, 0);
        @memset(self.inst_end, 0);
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
                .dbg_var_val, .dbg_arg_inline => {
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
                    const loc: ?DbgLoc = if (cur_dbg.*) |d| .{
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
                    const sub_end = try self.prePassBody(blk.body, scope_depth + 1, cur_nav, cur_dbg, count_only);
                    end_pos = @max(end_pos, sub_end);
                },
                .loop => {
                    const blk = air.unwrapBlock(inst);
                    const sub_end = try self.prePassBody(blk.body, scope_depth + 1, cur_nav, cur_dbg, count_only);
                    end_pos = @max(end_pos, sub_end);
                },
                .dbg_inline_block => {
                    const dbg_blk = air.unwrapDbgBlock(inst);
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

    fn isAliasCheckOnly(self: *const Checker, inst: Air.Inst.Index, depth: u8) bool {
        if (depth >= 4) return false;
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

    fn isStructNamed(ty: Type, zcu: *const Zcu, suffix: []const u8) bool {
        const ip = &zcu.intern_pool;
        if (ip.indexToKey(ty.toIntern()) != .struct_type) return false;
        const fqn = ip.loadStructType(ty.toIntern()).fqn.toSlice(ip);
        return std.mem.eql(u8, fqn, suffix) or
            (fqn.len > suffix.len and fqn[fqn.len - suffix.len - 1] == '.' and std.mem.endsWith(u8, fqn, suffix));
    }

    fn isArenaAllocatorType(ty: Type, zcu: *const Zcu) bool {
        return isStructNamed(ty, zcu, "heap.ArenaAllocator");
    }

    fn typeContainsArenaAllocator(ty: Type, zcu: *const Zcu) bool {
        if (isArenaAllocatorType(ty, zcu)) return true;
        return switch (ty.zigTypeTag(zcu)) {
            .optional => typeContainsArenaAllocator(ty.optionalChild(zcu), zcu),
            .error_union => typeContainsArenaAllocator(ty.errorUnionPayload(zcu), zcu),
            .array => typeContainsArenaAllocator(ty.childType(zcu), zcu),
            .@"struct" => {
                if (ty.isTuple(zcu)) {
                    const tuple = zcu.intern_pool.indexToKey(ty.toIntern()).tuple_type;
                    for (tuple.types.get(&zcu.intern_pool)) |fty_ip| {
                        if (typeContainsArenaAllocator(.fromInterned(fty_ip), zcu)) return true;
                    }
                    return false;
                }
                const n = ty.structFieldCount(zcu);
                for (0..n) |i| {
                    if (typeContainsArenaAllocator(ty.fieldType(i, zcu), zcu)) return true;
                }
                return false;
            },
            else => false,
        };
    }

    fn isMemAllocatorType(ty: Type, zcu: *const Zcu) bool {
        return isStructNamed(ty, zcu, "mem.Allocator");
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

    fn isFnPtrType(ty: Type, zcu: *const Zcu) bool {
        const u = unwrapOptAndErr(ty, zcu);
        return u.zigTypeTag(zcu) == .pointer and u.childType(zcu).zigTypeTag(zcu) == .@"fn";
    }

    fn typeHasFnPtr(ty: Type, zcu: *const Zcu) bool {
        const u = unwrapOptAndErr(ty, zcu);
        switch (u.zigTypeTag(zcu)) {
            .@"struct" => {
                if (u.isTuple(zcu)) {
                    const tuple = zcu.intern_pool.indexToKey(u.toIntern()).tuple_type;
                    for (tuple.types.get(&zcu.intern_pool)) |fty_ip| {
                        if (isFnPtrType(.fromInterned(fty_ip), zcu)) return true;
                    }
                    return false;
                }
                const n = u.structFieldCount(zcu);
                for (0..n) |i| {
                    if (isFnPtrType(u.fieldType(i, zcu), zcu)) return true;
                }
                return false;
            },
            else => return false,
        }
    }

    fn typeCanContainPtrOrSlice(ty: Type, zcu: *const Zcu) bool {
        return switch (ty.zigTypeTag(zcu)) {
            .pointer => ty.childType(zcu).zigTypeTag(zcu) != .@"fn",
            .optional => typeCanContainPtrOrSlice(ty.optionalChild(zcu), zcu),
            .error_union => typeCanContainPtrOrSlice(ty.errorUnionPayload(zcu), zcu),
            .array, .vector => typeCanContainPtrOrSlice(ty.childType(zcu), zcu),
            .@"struct" => {
                if (ty.isTuple(zcu)) {
                    const tuple = zcu.intern_pool.indexToKey(ty.toIntern()).tuple_type;
                    for (tuple.types.get(&zcu.intern_pool)) |fty_ip| {
                        if (typeCanContainPtrOrSlice(.fromInterned(fty_ip), zcu)) return true;
                    }
                    return false;
                }
                const n = ty.structFieldCount(zcu);
                for (0..n) |i| {
                    if (typeCanContainPtrOrSlice(ty.fieldType(i, zcu), zcu)) return true;
                }
                return false;
            },
            .@"union" => {
                const union_obj = zcu.intern_pool.loadUnionType(ty.toIntern());
                for (union_obj.field_types.get(&zcu.intern_pool)) |fty_ip| {
                    if (typeCanContainPtrOrSlice(.fromInterned(fty_ip), zcu)) return true;
                }
                return false;
            },
            else => false,
        };
    }

    fn isTypedPtrOrSlice(ty: Type, zcu: *const Zcu) bool {
        const u = unwrapOptAndErr(ty, zcu);
        if (u.zigTypeTag(zcu) != .pointer) return false;
        const child = u.childType(zcu);
        const ctag = child.zigTypeTag(zcu);
        return ctag != .@"fn" and ctag != .@"opaque";
    }

    fn isMutablePtrOrSlice(ty: Type, zcu: *const Zcu) bool {
        const u = unwrapOptAndErr(ty, zcu);
        if (u.zigTypeTag(zcu) != .pointer) return false;
        return u.ptrIsMutable(zcu);
    }

    fn getConstU64(zcu: *const Zcu, ref: Air.Inst.Ref) ?u64 {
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

    fn ipPtrToPlace(zcu: *const Zcu, ip_idx: InternPool.Index, depth: u8) ?Place {
        if (depth >= 16) return null;
        const ip = &zcu.intern_pool;
        switch (ip.indexToKey(ip_idx)) {
            .ptr => |ptr| switch (ptr.base_addr) {
                .nav => |nav| return .{ .root = .{ .global_nav = nav } },
                .field => |f| {
                    var p = ipPtrToPlace(zcu, f.base, depth + 1) orelse return null;
                    if (p.field_len < p.field_path.len) {
                        p.field_path[p.field_len] = @intCast(f.index);
                        p.field_len += 1;
                    } else {
                        p.field_truncated = true;
                    }
                    return p;
                },
                .arr_elem => |e| {
                    var p = ipPtrToPlace(zcu, e.base, depth + 1) orelse return null;
                    p.slice_range = .{ .start = e.index, .end = e.index +| 1 };
                    return p;
                },
                .eu_payload => |base| return ipPtrToPlace(zcu, base, depth + 1),
                .opt_payload => |base| return ipPtrToPlace(zcu, base, depth + 1),
                else => return null,
            },
            .slice => |sl| {
                var p = ipPtrToPlace(zcu, sl.ptr, depth + 1) orelse return null;
                const len_c = getConstU64(zcu, .fromIntern(sl.len));
                const s: u64 = if (p.slice_range) |sr| (sr.start orelse 0) else 0;
                p.slice_range = .{
                    .start = s,
                    .end = if (len_c) |l| s +| l else null,
                };
                return p;
            },
            .opt => |opt| if (opt.val != .none) {
                return ipPtrToPlace(zcu, opt.val, depth + 1);
            } else return null,
            .error_union => |eu| switch (eu.val) {
                .payload => |pl| return ipPtrToPlace(zcu, pl, depth + 1),
                .err_name => return null,
            },
            else => return null,
        }
    }

    fn ipPtrRootNav(zcu: *const Zcu, ip_idx: InternPool.Index) ?InternPool.Nav.Index {
        const p = ipPtrToPlace(zcu, ip_idx, 0) orelse return null;
        return switch (p.root) {
            .global_nav => |nav| nav,
            else => null,
        };
    }

    // -----------------------------------------------------------------------
    // State helpers (EscapeSource & AnalysisState)
    // -----------------------------------------------------------------------

    fn cloneState(self: *Checker, src: *const AnalysisState) Allocator.Error!AnalysisState {
        const allocs_copy = try self.arena.alloc(AllocState, src.allocs.len);
        @memcpy(allocs_copy, src.allocs);
        var borrows_copy: std.ArrayList(Borrow) = .empty;
        try borrows_copy.appendSlice(self.arena, src.borrows.items);
        return .{
            .allocs = allocs_copy,
            .borrows = borrows_copy,
        };
    }

    fn mergeEscapeLists(self: *Checker, a: []const EscapeSource, b: []const EscapeSource) Allocator.Error![]const EscapeSource {
        if (a.len == 0) return b;
        if (b.len == 0) return a;
        var list: std.ArrayList(EscapeSource) = .empty;
        try list.appendSlice(self.arena, a);
        for (b) |item| {
            var found = false;
            for (list.items) |existing| {
                if (existing.alloc_idx == item.alloc_idx and existing.kind == item.kind) {
                    found = true;
                    break;
                }
            }
            if (!found) try list.append(self.arena, item);
        }
        return list.items;
    }

    fn escapeListEql(a: []const EscapeSource, b: []const EscapeSource) bool {
        if (a.len != b.len) return false;
        for (a) |ea| {
            var found = false;
            for (b) |eb| {
                if (ea.alloc_idx == eb.alloc_idx and ea.kind == eb.kind) {
                    found = true;
                    break;
                }
            }
            if (!found) return false;
        }
        return true;
    }

    fn borrowSameKey(a: Borrow, b: Borrow) bool {
        if (a.def_inst != b.def_inst or a.is_mut != b.is_mut or a.is_slice != b.is_slice or
            a.scope_inst != b.scope_inst or a.stored_field_idx != b.stored_field_idx) return false;
        if (!rootsEqual(a.place.root, b.place.root)) return false;
        if (a.place.field_len != b.place.field_len) return false;
        for (0..a.place.field_len) |i| {
            if (a.place.field_path[i] != b.place.field_path[i]) return false;
        }
        return std.meta.eql(a.place.slice_range, b.place.slice_range);
    }

    fn mergeBorrowLists(self: *Checker, a: []const Borrow, b: []const Borrow) Allocator.Error![]const Borrow {
        if (b.len == 0) return a;
        if (a.len == 0) return b;
        var list: std.ArrayList(Borrow) = .empty;
        try list.appendSlice(self.arena, a);
        for (b) |item| {
            var found = false;
            for (list.items) |existing| {
                if (borrowSameKey(existing, item)) {
                    found = true;
                    break;
                }
            }
            if (!found) try list.append(self.arena, item);
        }
        return list.items;
    }

    fn joinStateInto(self: *Checker, dst: *AnalysisState, src: *const AnalysisState) Allocator.Error!bool {
        var changed = false;
        const n = @min(dst.allocs.len, src.allocs.len);
        for (dst.allocs[0..n], src.allocs[0..n]) |*d, s| {
            const merged = try self.mergeEscapeLists(d.escape_provs, s.escape_provs);
            if (!escapeListEql(d.escape_provs, merged)) {
                d.escape_provs = merged;
                changed = true;
            }
            if (s.arg_target and !d.arg_target) {
                d.arg_target = true;
                changed = true;
            }
            if (d.global_target == null and s.global_target != null) {
                d.global_target = s.global_target;
                changed = true;
            }
            if (d.stored_place == null and s.stored_place != null) {
                d.stored_place = s.stored_place;
                changed = true;
            }
            if (d.spill_src_alloc == null and s.spill_src_alloc != null) {
                d.spill_src_alloc = s.spill_src_alloc;
                changed = true;
            }
            const merged_sb = try self.mergeBorrowLists(d.stored_borrows, s.stored_borrows);
            if (merged_sb.len != d.stored_borrows.len) {
                d.stored_borrows = merged_sb;
                changed = true;
            }
        }
        for (src.borrows.items) |sb| {
            var found = false;
            for (dst.borrows.items) |db| {
                if (borrowSameKey(db, sb)) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                try dst.borrows.append(self.arena, sb);
                changed = true;
            }
        }
        return changed;
    }

    fn getEscape(self: *const Checker, ref: Air.Inst.Ref) []const EscapeSource {
        const inst = ref.toIndex() orelse return &.{};
        return self.inst_escape.get(inst) orelse &.{};
    }

    fn setEscape(self: *Checker, inst: Air.Inst.Index, provs: []const EscapeSource) Allocator.Error!void {
        if (provs.len == 0) return;
        try self.inst_escape.put(self.arena, inst, provs);
    }

    fn mergeBlockJoin(
        self: *Checker,
        block_inst: Air.Inst.Index,
        state: *const AnalysisState,
        result_ref: Air.Inst.Ref,
    ) Allocator.Error!void {
        const slot = self.block_joins.getPtr(block_inst) orelse return;
        const res_esc = self.getEscape(result_ref);
        const res_place = self.getPlace(result_ref);
        const res_arg = self.isArgPtr(result_ref);
        const res_global = self.getGlobalNav(result_ref);

        if (slot.*) |*existing| {
            var cloned = try self.cloneState(state);
            self.popNestedScopeBorrows(&cloned, block_inst);
            _ = try self.joinStateInto(existing, &cloned);
            if (self.block_res_escape.getPtr(block_inst)) |ep| {
                ep.* = try self.mergeEscapeLists(ep.*, res_esc);
            }
            if (self.block_res_place.getPtr(block_inst)) |pp| {
                if (pp.* == null) pp.* = res_place;
            }
            if (self.block_res_arg_ptr.getPtr(block_inst)) |ap| {
                ap.* = ap.* or res_arg;
            }
            if (self.block_res_global_ptr.getPtr(block_inst)) |gp| {
                if (gp.* == null) gp.* = res_global;
            }
        } else {
            var cloned = try self.cloneState(state);
            self.popNestedScopeBorrows(&cloned, block_inst);
            slot.* = cloned;
            try self.block_res_escape.put(self.arena, block_inst, res_esc);
            try self.block_res_place.put(self.arena, block_inst, res_place);
            try self.block_res_arg_ptr.put(self.arena, block_inst, res_arg);
            try self.block_res_global_ptr.put(self.arena, block_inst, res_global);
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
        res_escape: []const EscapeSource,
        res_place: ?Place,
        res_arg: bool,
        res_global: ?InternPool.Nav.Index,
    };

    fn saveBlockJoins(self: *Checker) Allocator.Error![]SavedBlockJoin {
        var list: std.ArrayList(SavedBlockJoin) = .empty;
        var it = self.block_joins.iterator();
        while (it.next()) |entry| {
            const inst = entry.key_ptr.*;
            try list.append(self.arena, .{
                .inst = inst,
                .state = if (entry.value_ptr.*) |*sv| try self.cloneState(sv) else null,
                .res_escape = self.block_res_escape.get(inst) orelse &.{},
                .res_place = self.block_res_place.get(inst) orelse null,
                .res_arg = self.block_res_arg_ptr.get(inst) orelse false,
                .res_global = self.block_res_global_ptr.get(inst) orelse null,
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
            try self.block_res_escape.put(self.arena, sj.inst, sj.res_escape);
            try self.block_res_place.put(self.arena, sj.inst, sj.res_place);
            try self.block_res_arg_ptr.put(self.arena, sj.inst, sj.res_arg);
            try self.block_res_global_ptr.put(self.arena, sj.inst, sj.res_global);
        }
    }

    // -----------------------------------------------------------------------
    // Place & Borrow Helpers
    // -----------------------------------------------------------------------

    fn getPlace(self: *const Checker, ref: Air.Inst.Ref) ?Place {
        if (ref.toIndex()) |inst| {
            return self.inst_place.get(inst);
        }
        if (ref.toInterned()) |ip_idx| {
            return ipPtrToPlace(self.zcu, ip_idx, 0);
        }
        return null;
    }

    fn isArgPtr(self: *const Checker, ref: Air.Inst.Ref) bool {
        const inst = ref.toIndex() orelse return false;
        return self.inst_arg_ptr.get(inst) orelse false;
    }

    fn getGlobalNav(self: *const Checker, ref: Air.Inst.Ref) ?InternPool.Nav.Index {
        if (ref.toIndex()) |inst| {
            return self.inst_global_ptr.get(inst);
        }
        if (ref.toInterned()) |ip_idx| {
            return ipPtrRootNav(self.zcu, ip_idx);
        }
        return null;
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
        };
    }

    fn rangesOverlap(a: SliceRange, b: SliceRange) bool {
        if (a.start != null and a.end != null and a.start.? >= a.end.?) return false;
        if (b.start != null and b.end != null and b.start.? >= b.end.?) return false;
        if (a.end != null and b.start != null and a.end.? <= b.start.?) return false;
        if (b.end != null and a.start != null and b.end.? <= a.start.?) return false;
        return true;
    }

    fn placesOverlap(a: Place, b: Place) bool {
        if (!rootsEqual(a.root, b.root)) return false;
        const common = @min(a.field_len, b.field_len);
        for (0..common) |i| {
            if (a.field_path[i] != b.field_path[i]) return false;
        }
        if (a.field_len != b.field_len) return true;

        const ra = a.slice_range orelse return true;
        const rb = b.slice_range orelse return true;
        return rangesOverlap(ra, rb);
    }

    fn isAncestorBorrow(self: *const Checker, ancestor_inst: Air.Inst.Index, child_ref: Air.Inst.Ref) bool {
        var cur_opt = child_ref.toIndex();
        var guard: usize = 0;
        while (cur_opt) |cur| : (guard += 1) {
            if (cur == ancestor_inst) return true;
            if (guard >= 32) break;
            cur_opt = self.inst_borrow_parent.get(cur);
        }
        return false;
    }

    fn pruneDeadBorrows(self: *const Checker, state: *AnalysisState, cur_pos: u32) void {
        var write_idx: usize = 0;
        for (state.borrows.items) |b| {
            if (b.def_inst) |di| {
                if (!self.isLiveInFuture(di, cur_pos)) continue;
            }
            state.borrows.items[write_idx] = b;
            write_idx += 1;
        }
        state.borrows.items.len = write_idx;
    }

    fn popScopeBorrows(state: *AnalysisState, scope_inst: Air.Inst.Index) void {
        var write_idx: usize = 0;
        for (state.borrows.items) |b| {
            if (b.scope_inst == scope_inst) continue;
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
            popScopeBorrows(state, target_block);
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

    fn clearBorrowsForRoot(self: *Checker, state: *AnalysisState, target_root: PlaceRoot) Allocator.Error!void {
        var write_idx: usize = 0;
        for (state.borrows.items) |b| {
            if (rootsEqual(b.place.root, target_root)) continue;
            state.borrows.items[write_idx] = b;
            write_idx += 1;
        }
        state.borrows.items.len = write_idx;

        for (state.allocs) |*as| {
            if (as.stored_borrows.len == 0) continue;
            var has_target = false;
            for (as.stored_borrows) |sb| {
                if (rootsEqual(sb.place.root, target_root)) {
                    has_target = true;
                    break;
                }
            }
            if (!has_target) continue;
            var kept: std.ArrayList(Borrow) = .empty;
            for (as.stored_borrows) |sb| {
                if (rootsEqual(sb.place.root, target_root)) continue;
                try kept.append(self.arena, sb);
            }
            as.stored_borrows = kept.items;
        }
    }

    fn clearBorrowsTargetingAlloc(self: *Checker, state: *AnalysisState, target_aidx: u32) Allocator.Error!void {
        return self.clearBorrowsForRoot(state, .{ .local_alloc = target_aidx });
    }

    fn isMemAllocatorFreeOrDestroy(self: *const Checker, callee: Air.Inst.Ref, args: []const Air.Inst.Ref) bool {
        if (args.len < 2) return false;
        const ip = &self.zcu.intern_pool;
        if (!isMemAllocatorType(self.air.typeOf(args[0], ip), self.zcu)) return false;
        const ip_idx = callee.toInterned() orelse return false;
        const Value = @import("Value.zig");
        const nav = Value.fromInterned(ip_idx).pointerNav(self.zcu) orelse return false;
        const nav_obj = ip.getNav(nav);
        const orig_nav = blk: {
            if (nav_obj.resolved) |r| {
                if (r.value != .none and ip.indexToKey(r.value) == .func) {
                    const f = ip.indexToKey(r.value).func;
                    if (f.generic_owner != .none) break :blk ip.funcDeclInfo(f.generic_owner).owner_nav;
                }
            }
            break :blk nav;
        };
        const orig_obj = ip.getNav(orig_nav);
        const fqn = orig_obj.fqn.toSlice(ip);
        const name = orig_obj.name.toSlice(ip);
        return std.mem.indexOf(u8, fqn, "mem.Allocator.") != null and
            (std.mem.eql(u8, name, "free") or std.mem.eql(u8, name, "destroy"));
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
        if (!self.cur_is_zest) return;
        const primary = ZestCheck.resolveLoc(self.zcu, loc);
        const note = self.allocToLoc(src.alloc_idx);
        return ZestCheck.reportError(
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
        if (!report_errors or !self.cur_is_zest or provs.len == 0) return;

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

        if (self.getPlace(lhs)) |dst_place| {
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
        if (!self.cur_is_zest) return;
        const primary = ZestCheck.resolveLoc(self.zcu, primary_loc);
        const note: ?Note = if (prev_loc) |pl| .{
            .src_loc = ZestCheck.resolveLoc(self.zcu, pl),
            .msg = "conflicting borrow created here",
        } else null;
        return ZestCheck.reportError(
            self.zcu,
            self.anal_unit,
            primary,
            note,
            "{s}: {s}",
            .{ code, msg },
        );
    }

    fn isDerivedFromAllocBorrow(self: *const Checker, child_ref: Air.Inst.Ref, aidx: u32) bool {
        var cur_opt = child_ref.toIndex();
        var guard: usize = 0;
        while (cur_opt) |cur| : (guard += 1) {
            if (self.inst_alloc_borrow_src.get(cur)) |src_aidx| {
                if (src_aidx == aidx) return true;
            }
            if (guard >= 32) break;
            cur_opt = self.inst_borrow_parent.get(cur);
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
        if (b.place.is_container_slice and new_place.field_len < b.place.field_len and new_is_mut) {
            return self.reportAliasConflict(
                "zest.alias.container_mutated",
                "cannot mutate container while an element or slice of its items is borrowed",
                loc,
                b.loc,
            );
        }
        if (is_direct_write and new_place.field_len < b.place.field_len) {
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
        if (!report_errors or !self.cur_is_zest) return;

        // Check active SSA & NamedDirect borrows
        for (state.borrows.items) |b| {
            if (b.def_inst) |di| {
                if (!self.isLiveInFuture(di, cur_pos)) continue;
                if (self.isAncestorBorrow(di, new_ref)) continue;
            } else {
                // NamedDirectBorrow: if this is a direct write through the same alloc (no other borrows), allow it.
                if (is_direct_write and new_place.root == .local_alloc and b.place.root == .local_alloc and
                    new_place.root.local_alloc == b.place.root.local_alloc and new_place.field_len == 0 and b.place.field_len == 0)
                {
                    continue;
                }
            }
            if (!placesOverlap(b.place, new_place)) continue;
            if (!b.is_mut and !new_is_mut) continue;
            return self.reportConflictForBorrow(b, new_place, new_is_mut, new_is_slice, is_direct_write, is_call_arg);
        }

        // Check stored borrows in live named pointer variables (`var p: *T = &x;`)
        for (state.allocs, 0..) |as, aidx| {
            if (as.stored_borrows.len == 0) continue;
            if (aidx >= self.allocs.items.len) continue;
            if (!self.allocs.items[aidx].has_dbg_name) continue;
            if (!self.isLiveInFuture(self.allocs.items[aidx].inst, cur_pos)) continue;
            if (self.isDerivedFromAllocBorrow(new_ref, @intCast(aidx))) continue;

            for (as.stored_borrows) |sb| {
                if (!placesOverlap(sb.place, new_place)) continue;
                if (!sb.is_mut and !new_is_mut) continue;
                return self.reportConflictForBorrow(sb, new_place, new_is_mut, new_is_slice, is_direct_write, is_call_arg);
            }
        }
    }

    fn checkReadConflict(
        self: *const Checker,
        state: *AnalysisState,
        ref_for_ancestry: Air.Inst.Ref,
        read_place: Place,
        cur_pos: u32,
        report_errors: bool,
    ) Zcu.SemaError!void {
        if (!report_errors or !self.cur_is_zest) return;
        if (read_place.root == .local_alloc and read_place.root.local_alloc < self.allocs.items.len and
            !self.allocs.items[read_place.root.local_alloc].has_dbg_name)
        {
            return;
        }

        self.pruneDeadBorrows(state, cur_pos);
        for (state.borrows.items) |*b| {
            if (b.def_inst) |di| {
                if (!self.isLiveInFuture(di, cur_pos)) continue;
                if (self.isAncestorBorrow(di, ref_for_ancestry)) continue;
            } else if (read_place.root == .local_alloc and b.place.root == .local_alloc and
                read_place.root.local_alloc == b.place.root.local_alloc and
                b.place.field_len == 0 and read_place.field_len == 0)
            {
                // Reading through `p.*` (NamedDirectBorrow) or after `p`'s last write
                b.has_been_used = true;
                continue;
            }
            if (b.is_mut and placesOverlap(b.place, read_place)) {
                return self.reportAliasConflict(
                    "zest.alias.mut_shared",
                    "cannot read value while it is mutably borrowed",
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
            if (self.isDerivedFromAllocBorrow(ref_for_ancestry, @intCast(aidx))) continue;

            for (as.stored_borrows) |sb| {
                if (sb.is_mut and placesOverlap(sb.place, read_place)) {
                    return self.reportAliasConflict(
                        "zest.alias.mut_shared",
                        "cannot read value while it is mutably borrowed",
                        self.currentLoc(),
                        sb.loc,
                    );
                }
            }
        }
    }

    const CallArgPlace = struct {
        place: Place,
        is_mut: bool,
        is_slice: bool,
        ref: Air.Inst.Ref,
    };

    fn collectCallArgPlaces(
        self: *const Checker,
        state: *const AnalysisState,
        ref: Air.Inst.Ref,
        ty: Type,
        out: *std.ArrayList(CallArgPlace),
        depth: u8,
    ) Allocator.Error!void {
        if (depth >= 8) return;
        if (isTypedPtrOrSlice(ty, self.zcu)) {
            if (self.getPlace(ref)) |p| {
                try out.append(self.arena, .{
                    .place = p,
                    .is_mut = isMutablePtrOrSlice(ty, self.zcu),
                    .is_slice = ty.isSlice(self.zcu) or p.slice_range != null,
                    .ref = ref,
                });
            }
            return;
        }
        const inst = ref.toIndex() orelse return;
        if (self.inst_agg_elems.get(inst)) |elems| {
            const ip = &self.zcu.intern_pool;
            for (elems) |elem| {
                try self.collectCallArgPlaces(state, elem, self.air.typeOf(elem, ip), out, depth + 1);
            }
            return;
        }
        if (self.inst_alloc_borrow_src.get(inst)) |src_aidx| {
            if (src_aidx < state.allocs.len) {
                for (state.allocs[src_aidx].stored_borrows) |sb| {
                    try out.append(self.arena, .{
                        .place = sb.place,
                        .is_mut = sb.is_mut,
                        .is_slice = sb.is_slice,
                        .ref = ref,
                    });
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

        const max_iters: usize = 8;
        var iter: usize = 0;
        while (iter < max_iters) : (iter += 1) {
            try self.restoreBlockJoins(saved_joins, true);
            self.cur_dbg = saved_dbg;
            try self.loop_repeats.put(self.arena, loop_inst, null);

            var iter_state = try self.cloneState(&header_state);
            _ = try self.analyzeBody(body, &iter_state, false);

            const repeat_opt = self.loop_repeats.fetchRemove(loop_inst).?.value;
            if (repeat_opt) |repeat_state| {
                if (!(try self.joinStateInto(&header_state, &repeat_state))) break;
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

    fn currentScopeInst(self: *const Checker) ?Air.Inst.Index {
        var i: usize = self.scope_stack.items.len;
        while (i > 0) {
            i -= 1;
            if (self.scope_stack.items[i].inst) |inst| return inst;
        }
        return null;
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
                    if (self.cur_is_zest) {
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
                                    try state.borrows.append(self.arena, .{
                                        .def_inst = null,
                                        .parent_inst = null,
                                        .place = place,
                                        .is_mut = is_mut,
                                        .is_slice = op_ty.isSlice(self.zcu),
                                        .scope_inst = self.currentScopeInst(),
                                        .has_been_used = false,
                                        .loc = self.currentLoc(),
                                    });
                                }
                            }
                        }
                    }
                },
                .arg => {
                    const ty = data.arg.ty;
                    if (isTypedPtrOrSlice(ty, self.zcu)) {
                        try self.inst_arg_ptr.put(self.arena, inst, true);
                        try self.inst_place.put(self.arena, inst, .{
                            .root = .{ .param = data.arg.zir_param_index },
                        });
                    }
                },
                .runtime_nav_ptr => {
                    try self.inst_global_ptr.put(self.arena, inst, data.ty_nav.nav);
                    try self.inst_place.put(self.arena, inst, .{
                        .root = .{ .global_nav = data.ty_nav.nav },
                    });
                },
                .alloc, .ret_ptr => {
                    const aidx = self.alloc_indices.get(inst).?;
                    const info = self.allocs.items[aidx];
                    state.allocs[aidx] = .{};
                    try self.clearBorrowsTargetingAlloc(state, aidx);
                    const esc_kind: EscapeKind = switch (info.kind) {
                        .arena => .arena_allocator,
                        .temporary => .temporary,
                        .local_var => if (air.typeOfIndex(inst, ip).childType(self.zcu).zigTypeTag(self.zcu) == .array)
                            .local_slice
                        else
                            .local_ref,
                    };
                    if (!info.is_ret_ptr) {
                        const provs = try self.arena.alloc(EscapeSource, 1);
                        provs[0] = .{ .alloc_idx = aidx, .kind = esc_kind };
                        try self.setEscape(inst, provs);
                    }
                    try self.inst_place.put(self.arena, inst, .{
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
                    try self.setEscape(inst, self.getEscape(op));
                    if (self.isArgPtr(op)) try self.inst_arg_ptr.put(self.arena, inst, true);
                    if (self.getGlobalNav(op)) |nav| try self.inst_global_ptr.put(self.arena, inst, nav);
                    if (op.toIndex()) |op_inst| {
                        try self.inst_borrow_parent.put(self.arena, inst, op_inst);
                    }

                    if (self.getPlace(op)) |base_place| {
                        var new_place = base_place;
                        const res_ty = air.typeOfIndex(inst, ip);
                        if (tag == .ptr_cast) {
                            if (res_ty.zigTypeTag(self.zcu) == .pointer) {
                                const ptr_info = res_ty.ptrInfo(self.zcu);
                                if (ptr_info.flags.size == .many) {
                                    if (!new_place.has_pending_offset) {
                                        new_place.has_pending_offset = true;
                                        new_place.pending_elem_offset = if (new_place.slice_range) |sr| sr.start else 0;
                                    }
                                } else if (ptr_info.flags.size == .one) {
                                    const child = Type.fromInterned(ptr_info.child);
                                    if (child.zigTypeTag(self.zcu) == .array and new_place.has_pending_offset) {
                                        const arr_len = child.arrayLen(self.zcu);
                                        const s = new_place.pending_elem_offset;
                                        new_place.slice_range = .{
                                            .start = s,
                                            .end = if (s) |sv| sv +| arr_len else null,
                                        };
                                        new_place.has_pending_offset = false;
                                    }
                                }
                            }
                        } else if (tag == .array_to_slice) {
                            if (new_place.slice_range == null) {
                                const op_ty = air.typeOf(op, ip);
                                if (op_ty.zigTypeTag(self.zcu) == .pointer) {
                                    const child = op_ty.childType(self.zcu);
                                    if (child.zigTypeTag(self.zcu) == .array) {
                                        new_place.slice_range = .{
                                            .start = 0,
                                            .end = child.arrayLen(self.zcu),
                                        };
                                    }
                                }
                            }
                        }
                        try self.inst_place.put(self.arena, inst, new_place);

                        // Propagate stored borrows across compiler-generated const spill casts (`const s = list.items;`)
                        const unwrapped_res = unwrapOptAndErr(res_ty, self.zcu);
                        if (self.cur_is_zest and (tag == .ptr_cast or tag == .bit_cast or tag == .addrspace_cast) and
                            base_place.root == .local_alloc and base_place.field_len == 0 and
                            base_place.root.local_alloc < state.allocs.len and
                            base_place.root.local_alloc < self.allocs.items.len and
                            !self.allocs.items[base_place.root.local_alloc].has_dbg_name and
                            state.allocs[base_place.root.local_alloc].stored_borrows.len > 0 and
                            self.isLiveInFuture(inst, cur_pos))
                        {
                            const spill_aidx = base_place.root.local_alloc;
                            var propagated = false;
                            for (state.allocs[spill_aidx].stored_borrows) |sb| {
                                if (sb.place.root == .call_buf and sb.place.field_len == 0 and sb.place.slice_range == null) continue;
                                if (!propagated) {
                                    const src_aidx = state.allocs[spill_aidx].spill_src_alloc orelse spill_aidx;
                                    try self.inst_alloc_borrow_src.put(self.arena, inst, src_aidx);
                                    propagated = true;
                                }
                                try state.borrows.append(self.arena, .{
                                    .def_inst = inst,
                                    .parent_inst = op.toIndex(),
                                    .place = sb.place,
                                    .is_mut = sb.is_mut,
                                    .is_slice = sb.is_slice,
                                    .scope_inst = self.currentScopeInst(),
                                    .has_been_used = true,
                                    .loc = sb.loc,
                                });
                            }
                        } else if (self.cur_is_zest and tag != .error_cast and
                            unwrapped_res.zigTypeTag(self.zcu) == .pointer and
                            unwrapped_res.ptrSize(self.zcu) != .many and
                            isTypedPtrOrSlice(res_ty, self.zcu) and
                            self.isLiveInFuture(inst, cur_pos) and
                            !self.isUsedOnlyForMemcpyOrMemmove(inst, 0))
                        {
                            const is_mut = isMutablePtrOrSlice(res_ty, self.zcu);
                            const is_slice = unwrapped_res.isSlice(self.zcu) or new_place.slice_range != null;
                            self.pruneDeadBorrows(state, cur_pos);
                            try self.checkBorrowConflict(
                                state,
                                new_place,
                                is_mut,
                                is_slice,
                                op,
                                false,
                                false,
                                cur_pos,
                                report_errors,
                            );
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
                },
                .slice_ptr => {
                    const op = data.ty_op.operand;
                    try self.setEscape(inst, self.getEscape(op));
                    if (self.isArgPtr(op)) try self.inst_arg_ptr.put(self.arena, inst, true);
                    if (self.getGlobalNav(op)) |nav| try self.inst_global_ptr.put(self.arena, inst, nav);
                    if (op.toIndex()) |op_inst| try self.inst_borrow_parent.put(self.arena, inst, op_inst);
                    if (self.getPlace(op)) |base_place| {
                        var new_place = base_place;
                        new_place.has_pending_offset = true;
                        new_place.pending_elem_offset = if (base_place.slice_range) |sr| sr.start else 0;
                        try self.inst_place.put(self.arena, inst, new_place);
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

                    try self.setEscape(inst, self.getEscape(op));
                    if (self.isArgPtr(op)) try self.inst_arg_ptr.put(self.arena, inst, true);
                    if (self.getGlobalNav(op)) |nav| try self.inst_global_ptr.put(self.arena, inst, nav);
                    if (op.toIndex()) |op_inst| try self.inst_borrow_parent.put(self.arena, inst, op_inst);

                    if (self.getPlace(op)) |base_place| {
                        var new_place = base_place;
                        if (new_place.field_len < new_place.field_path.len) {
                            new_place.field_path[new_place.field_len] = field_idx;
                            new_place.field_len += 1;
                        } else {
                            new_place.field_truncated = true;
                        }
                        try self.inst_place.put(self.arena, inst, new_place);

                        const res_ty = air.typeOfIndex(inst, ip);
                        if (self.cur_is_zest and isTypedPtrOrSlice(res_ty, self.zcu) and
                            self.isLiveInFuture(inst, cur_pos) and
                            !self.isImmediateLoad(inst, cur_pos) and
                            !self.isUsedOnlyForMemcpyOrMemmove(inst, 0))
                        {
                            const is_mut = isMutablePtrOrSlice(res_ty, self.zcu);
                            self.pruneDeadBorrows(state, cur_pos);
                            try self.checkBorrowConflict(
                                state,
                                new_place,
                                is_mut,
                                false,
                                op,
                                false,
                                false,
                                cur_pos,
                                report_errors,
                            );
                            try state.borrows.append(self.arena, .{
                                .def_inst = inst,
                                .parent_inst = op.toIndex(),
                                .place = new_place,
                                .is_mut = is_mut,
                                .is_slice = false,
                                .scope_inst = self.currentScopeInst(),
                                .has_been_used = true,
                                .loc = self.currentLoc(),
                            });
                        }
                    }
                },
                .ptr_add, .ptr_sub => {
                    const bin = air.extraData(Air.Bin, data.ty_pl.payload).data;
                    try self.setEscape(inst, self.getEscape(bin.lhs));
                    if (self.isArgPtr(bin.lhs)) try self.inst_arg_ptr.put(self.arena, inst, true);
                    if (self.getGlobalNav(bin.lhs)) |nav| try self.inst_global_ptr.put(self.arena, inst, nav);
                    if (bin.lhs.toIndex()) |lhs_inst| try self.inst_borrow_parent.put(self.arena, inst, lhs_inst);
                    if (self.getPlace(bin.lhs)) |base_place| {
                        var new_place = base_place;
                        const delta = getConstU64(self.zcu, bin.rhs);
                        if (tag == .ptr_add) {
                            if (new_place.pending_elem_offset) |off| {
                                new_place.pending_elem_offset = if (delta) |d| off +| d else null;
                            }
                        } else {
                            if (new_place.pending_elem_offset) |off| {
                                new_place.pending_elem_offset = if (delta) |d| (if (off >= d) off - d else null) else null;
                            }
                        }
                        new_place.has_pending_offset = true;
                        try self.inst_place.put(self.arena, inst, new_place);
                    }
                },
                .slice => {
                    const bin = air.extraData(Air.Bin, data.ty_pl.payload).data;
                    try self.setEscape(inst, self.getEscape(bin.lhs));
                    if (self.isArgPtr(bin.lhs)) try self.inst_arg_ptr.put(self.arena, inst, true);
                    if (self.getGlobalNav(bin.lhs)) |nav| try self.inst_global_ptr.put(self.arena, inst, nav);
                    if (bin.lhs.toIndex()) |lhs_inst| try self.inst_borrow_parent.put(self.arena, inst, lhs_inst);
                    if (self.getPlace(bin.lhs)) |base_place| {
                        var new_place = base_place;
                        const s = if (new_place.has_pending_offset)
                            new_place.pending_elem_offset
                        else if (new_place.slice_range) |sr|
                            sr.start
                        else
                            null;
                        const len_const = getConstU64(self.zcu, bin.rhs);
                        new_place.slice_range = .{
                            .start = s,
                            .end = if (s != null and len_const != null) s.? +| len_const.? else null,
                        };
                        new_place.has_pending_offset = false;
                        try self.inst_place.put(self.arena, inst, new_place);

                        const res_ty = air.typeOfIndex(inst, ip);
                        if (self.cur_is_zest and isTypedPtrOrSlice(res_ty, self.zcu) and
                            self.isLiveInFuture(inst, cur_pos) and
                            !self.isImmediateLoad(inst, cur_pos) and
                            !self.isUsedOnlyForMemcpyOrMemmove(inst, 0))
                        {
                            const is_mut = isMutablePtrOrSlice(res_ty, self.zcu);
                            self.pruneDeadBorrows(state, cur_pos);
                            try self.checkBorrowConflict(
                                state,
                                new_place,
                                is_mut,
                                true,
                                bin.lhs,
                                false,
                                false,
                                cur_pos,
                                report_errors,
                            );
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
                },
                .ptr_elem_ptr, .slice_elem_ptr => {
                    const bin = air.extraData(Air.Bin, data.ty_pl.payload).data;
                    try self.setEscape(inst, self.getEscape(bin.lhs));
                    if (self.isArgPtr(bin.lhs)) try self.inst_arg_ptr.put(self.arena, inst, true);
                    if (self.getGlobalNav(bin.lhs)) |nav| try self.inst_global_ptr.put(self.arena, inst, nav);
                    if (bin.lhs.toIndex()) |lhs_inst| try self.inst_borrow_parent.put(self.arena, inst, lhs_inst);

                    if (self.getPlace(bin.lhs)) |base_place| {
                        var new_place = base_place;
                        const idx_const = getConstU64(self.zcu, bin.rhs);
                        const base_start: ?u64 = if (base_place.slice_range) |sr|
                            sr.start
                        else if (base_place.has_pending_offset)
                            base_place.pending_elem_offset
                        else
                            0;
                        if (base_start != null and idx_const != null) {
                            const elem = base_start.? +| idx_const.?;
                            new_place.slice_range = .{ .start = elem, .end = elem +| 1 };
                        } else {
                            new_place.slice_range = .{ .start = null, .end = null };
                        }
                        new_place.has_pending_offset = false;
                        try self.inst_place.put(self.arena, inst, new_place);

                        const res_ty = air.typeOfIndex(inst, ip);
                        if (self.cur_is_zest and isTypedPtrOrSlice(res_ty, self.zcu) and
                            self.isLiveInFuture(inst, cur_pos) and
                            !self.isImmediateLoad(inst, cur_pos) and
                            !self.isUsedOnlyForMemcpyOrMemmove(inst, 0))
                        {
                            const is_mut = isMutablePtrOrSlice(res_ty, self.zcu);
                            self.pruneDeadBorrows(state, cur_pos);
                            try self.checkBorrowConflict(
                                state,
                                new_place,
                                is_mut,
                                false,
                                bin.lhs,
                                false,
                                false,
                                cur_pos,
                                report_errors,
                            );
                            try state.borrows.append(self.arena, .{
                                .def_inst = inst,
                                .parent_inst = bin.lhs.toIndex(),
                                .place = new_place,
                                .is_mut = is_mut,
                                .is_slice = false,
                                .scope_inst = self.currentScopeInst(),
                                .has_been_used = true,
                                .loc = self.currentLoc(),
                            });
                        }
                    }
                },
                .select => {
                    const bin = air.extraData(Air.Bin, data.pl_op.payload).data;
                    const merged = try self.mergeEscapeLists(self.getEscape(bin.lhs), self.getEscape(bin.rhs));
                    try self.setEscape(inst, merged);
                    if (self.getPlace(bin.lhs) orelse self.getPlace(bin.rhs)) |p| {
                        try self.inst_place.put(self.arena, inst, p);
                    }
                    if (self.isArgPtr(bin.lhs) or self.isArgPtr(bin.rhs)) {
                        try self.inst_arg_ptr.put(self.arena, inst, true);
                    }
                    if (self.getGlobalNav(bin.lhs) orelse self.getGlobalNav(bin.rhs)) |nav| {
                        try self.inst_global_ptr.put(self.arena, inst, nav);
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
                    try self.setEscape(inst, acc);
                    try self.inst_agg_elems.put(self.arena, inst, elems);
                },
                .union_init => {
                    const ui = air.extraData(Air.UnionInit, data.ty_pl.payload).data;
                    try self.setEscape(inst, self.getEscape(ui.init));
                    const single = try self.arena.alloc(Air.Inst.Ref, 1);
                    single[0] = ui.init;
                    try self.inst_agg_elems.put(self.arena, inst, single);
                },
                .splat => {
                    const op = data.ty_op.operand;
                    try self.setEscape(inst, self.getEscape(op));
                    if (self.isArgPtr(op)) try self.inst_arg_ptr.put(self.arena, inst, true);
                    if (self.getGlobalNav(op)) |nav| try self.inst_global_ptr.put(self.arena, inst, nav);
                },
                .array_elem_val => {
                    const lhs = data.bin_op.lhs;
                    try self.setEscape(inst, self.getEscape(lhs));
                    if (lhs.toIndex()) |agg_inst| {
                        if (self.inst_agg_elems.get(agg_inst)) |elems| {
                            if (getConstU64(self.zcu, data.bin_op.rhs)) |idx_u64| {
                                if (idx_u64 < elems.len) {
                                    const elem = elems[@intCast(idx_u64)];
                                    try self.inst_escape.put(self.arena, inst, self.getEscape(elem));
                                    if (self.getPlace(elem)) |ep| try self.inst_place.put(self.arena, inst, ep);
                                }
                            }
                        }
                    }
                },
                .agg_field_val => {
                    const sf = air.extraData(Air.StructField, data.ty_pl.payload).data;
                    if (sf.struct_operand.toIndex()) |agg_inst| {
                        if (self.inst_agg_elems.get(agg_inst)) |elems| {
                            if (sf.field_index < elems.len) {
                                const elem = elems[sf.field_index];
                                try self.setEscape(inst, self.getEscape(elem));
                                if (self.getPlace(elem)) |ep| try self.inst_place.put(self.arena, inst, ep);
                                if (self.isArgPtr(elem)) try self.inst_arg_ptr.put(self.arena, inst, true);
                                if (self.getGlobalNav(elem)) |nav| try self.inst_global_ptr.put(self.arena, inst, nav);
                            }
                        } else {
                            try self.setEscape(inst, self.getEscape(sf.struct_operand));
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

                    const dst_opt = self.getPlace(lhs);
                    if (dst_opt) |dst_place| {
                        self.pruneDeadBorrows(state, cur_pos);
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
                    }

                    // Before checking rhs borrow conflicts, retire the overwritten slot's own prior stored_borrow
                    if (dst_opt) |dst_place| {
                        if (dst_place.root == .local_alloc) {
                            const aidx = dst_place.root.local_alloc;
                            if (aidx < state.allocs.len) {
                                const is_whole = dst_place.field_len == 0 and dst_place.slice_range == null;
                                if (is_whole) {
                                    state.allocs[aidx].stored_borrows = &.{};
                                } else if (dst_place.field_len == 1 and state.allocs[aidx].stored_borrows.len > 0) {
                                    const fidx = dst_place.field_path[0];
                                    var kept: std.ArrayList(Borrow) = .empty;
                                    for (state.allocs[aidx].stored_borrows) |sb| {
                                        if (sb.stored_field_idx != fidx) try kept.append(self.arena, sb);
                                    }
                                    state.allocs[aidx].stored_borrows = kept.items;
                                }
                            }
                        }
                    }

                    // If storing a typed pointer/slice into a named slot or partial field, check rhs for borrow conflicts
                    const rhs_ty = air.typeOf(rhs, ip);
                    if (isTypedPtrOrSlice(rhs_ty, self.zcu)) {
                        const should_check_rhs = if (dst_opt) |dp|
                            (dp.root != .local_alloc or
                                dp.field_len > 0 or
                                dp.slice_range != null or
                                (dp.root.local_alloc < self.allocs.items.len and
                                    self.allocs.items[dp.root.local_alloc].has_dbg_name))
                        else
                            true;
                        if (should_check_rhs) {
                            if (self.getPlace(rhs)) |rp| {
                                self.pruneDeadBorrows(state, cur_pos);
                                try self.checkBorrowConflict(
                                    state,
                                    rp,
                                    isMutablePtrOrSlice(rhs_ty, self.zcu),
                                    unwrapOptAndErr(rhs_ty, self.zcu).isSlice(self.zcu) or rp.slice_range != null,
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
                    if (dst_opt) |dst_place| {
                        if (dst_place.root == .local_alloc) {
                            const aidx = dst_place.root.local_alloc;
                            if (aidx < state.allocs.len) {
                                const rhs_esc = self.getEscape(rhs);
                                const is_whole = dst_place.field_len == 0 and dst_place.slice_range == null;
                                const has_name = aidx < self.allocs.items.len and self.allocs.items[aidx].has_dbg_name;
                                if (is_whole) {
                                    state.allocs[aidx].escape_provs = rhs_esc;
                                    state.allocs[aidx].arg_target = self.isArgPtr(rhs);
                                    state.allocs[aidx].global_target = self.getGlobalNav(rhs);
                                    state.allocs[aidx].stored_place = self.getPlace(rhs);
                                    state.allocs[aidx].spill_src_alloc = if (!has_name) blk: {
                                        var cur_ref = rhs.toIndex();
                                        var guard: usize = 0;
                                        while (cur_ref) |ri| : (guard += 1) {
                                            if (self.inst_alloc_borrow_src.get(ri)) |sa| break :blk sa;
                                            if (guard >= 16) break;
                                            cur_ref = self.inst_borrow_parent.get(ri);
                                        }
                                        break :blk null;
                                    } else null;
                                    if (isTypedPtrOrSlice(rhs_ty, self.zcu)) {
                                        if (self.getPlace(rhs)) |rp| {
                                            const sb = try self.arena.alloc(Borrow, 1);
                                            sb[0] = .{
                                                .def_inst = null,
                                                .parent_inst = rhs.toIndex(),
                                                .place = rp,
                                                .is_mut = isMutablePtrOrSlice(rhs_ty, self.zcu),
                                                .is_slice = unwrapOptAndErr(rhs_ty, self.zcu).isSlice(self.zcu),
                                                .scope_inst = null,
                                                .has_been_used = true,
                                                .loc = self.currentLoc(),
                                            };
                                            state.allocs[aidx].stored_borrows = sb;
                                        }
                                    }
                                } else {
                                    state.allocs[aidx].escape_provs = try self.mergeEscapeLists(
                                        state.allocs[aidx].escape_provs,
                                        rhs_esc,
                                    );
                                    if (self.isArgPtr(rhs)) state.allocs[aidx].arg_target = true;
                                    if (state.allocs[aidx].global_target == null) {
                                        state.allocs[aidx].global_target = self.getGlobalNav(rhs);
                                    }
                                    if (has_name and isTypedPtrOrSlice(rhs_ty, self.zcu)) {
                                        if (self.getPlace(rhs)) |rp| {
                                            const sb = [1]Borrow{.{
                                                .def_inst = null,
                                                .parent_inst = rhs.toIndex(),
                                                .place = rp,
                                                .is_mut = isMutablePtrOrSlice(rhs_ty, self.zcu),
                                                .is_slice = unwrapOptAndErr(rhs_ty, self.zcu).isSlice(self.zcu),
                                                .scope_inst = null,
                                                .has_been_used = true,
                                                .loc = self.currentLoc(),
                                                .stored_field_idx = if (dst_place.field_len == 1) dst_place.field_path[0] else null,
                                            }};
                                            state.allocs[aidx].stored_borrows = try self.mergeBorrowLists(
                                                state.allocs[aidx].stored_borrows,
                                                &sb,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                },
                .memset, .memset_safe => {
                    const lhs = data.bin_op.lhs;
                    const rhs = data.bin_op.rhs;
                    try self.checkEscapeOnStore(state, lhs, rhs, report_errors);
                    if (self.getPlace(lhs)) |dst_place| {
                        self.pruneDeadBorrows(state, cur_pos);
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
                    const dst_place = self.getPlace(lhs);
                    const src_place = self.getPlace(rhs);
                    if (tag == .memcpy and report_errors and self.cur_is_zest) {
                        if (dst_place != null and src_place != null and placesOverlap(dst_place.?, src_place.?)) {
                            try self.reportAliasConflict(
                                "zest.alias.memcpy_overlap",
                                "@memcpy source and destination slices overlap",
                                self.currentLoc(),
                                null,
                            );
                        }
                    }
                    // Escape propagation and destination escape check for pointer-bearing memcpy/memmove
                    if (src_place) |sp| {
                        if (sp.root == .local_alloc and sp.root.local_alloc < state.allocs.len) {
                            const src_ty = air.typeOf(rhs, ip);
                            const elem_ty = if (src_ty.zigTypeTag(self.zcu) == .pointer)
                                src_ty.childType(self.zcu)
                            else
                                src_ty;
                            if (typeCanContainPtrOrSlice(elem_ty, self.zcu)) {
                                const src_aidx = sp.root.local_alloc;
                                const src_provs = state.allocs[src_aidx].escape_provs;
                                try self.checkEscapeProvsAgainstDest(state, lhs, src_provs, report_errors);
                                if (dst_place) |dp| {
                                    if (dp.root == .local_alloc and dp.root.local_alloc < state.allocs.len) {
                                        const dst_aidx = dp.root.local_alloc;
                                        state.allocs[dst_aidx].escape_provs = try self.mergeEscapeLists(
                                            state.allocs[dst_aidx].escape_provs,
                                            src_provs,
                                        );
                                        if (state.allocs[src_aidx].arg_target) state.allocs[dst_aidx].arg_target = true;
                                        if (state.allocs[dst_aidx].global_target == null) {
                                            state.allocs[dst_aidx].global_target = state.allocs[src_aidx].global_target;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    self.pruneDeadBorrows(state, cur_pos);
                    if (dst_place) |dp| {
                        try self.checkBorrowConflict(state, dp, true, false, lhs, true, false, cur_pos, report_errors);
                    }
                    if (src_place) |sp| {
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
                },
                .set_union_tag => {
                    const lhs = data.bin_op.lhs;
                    if (self.getPlace(lhs)) |dst_place| {
                        if (report_errors and self.cur_is_zest) {
                            self.pruneDeadBorrows(state, cur_pos);
                            for (state.borrows.items) |b| {
                                if (b.def_inst) |di| {
                                    if (!self.isLiveInFuture(di, cur_pos)) continue;
                                }
                                if (placesOverlap(b.place, dst_place) and
                                    (b.place.field_len > dst_place.field_len or b.place.field_truncated))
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
                                    if (placesOverlap(sb.place, dst_place) and
                                        (sb.place.field_len > dst_place.field_len or sb.place.field_truncated))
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
                    if (self.getPlace(ptr)) |dst_place| {
                        self.pruneDeadBorrows(state, cur_pos);
                        try self.checkBorrowConflict(state, dst_place, true, false, ptr, true, false, cur_pos, report_errors);
                    }
                },
                .cmpxchg_weak, .cmpxchg_strong => {
                    const cx = air.extraData(Air.Cmpxchg, data.ty_pl.payload).data;
                    try self.checkEscapeOnStore(state, cx.ptr, cx.new_value, report_errors);
                    if (self.getPlace(cx.ptr)) |dst_place| {
                        self.pruneDeadBorrows(state, cur_pos);
                        try self.checkBorrowConflict(state, dst_place, true, false, cx.ptr, true, false, cur_pos, report_errors);
                    }
                },

                // Memory reads
                .load, .atomic_load => {
                    const ptr = if (tag == .load) data.ty_op.operand else data.atomic_load.ptr;
                    const res_ty = air.typeOfIndex(inst, ip);
                    const ptr_place = self.getPlace(ptr);
                    if (ptr.toIndex()) |p_inst| {
                        try self.inst_borrow_parent.put(self.arena, inst, p_inst);
                    }

                    if (ptr_place) |pp| {
                        if (pp.root == .local_alloc) {
                            const aidx = pp.root.local_alloc;
                            if (aidx < state.allocs.len) {
                                const is_named = aidx < self.allocs.items.len and self.allocs.items[aidx].has_dbg_name;
                                if (!is_named and state.allocs[aidx].spill_src_alloc != null) {
                                    try self.inst_alloc_borrow_src.put(self.arena, inst, state.allocs[aidx].spill_src_alloc.?);
                                } else if (state.allocs[aidx].stored_borrows.len > 0) {
                                    try self.inst_alloc_borrow_src.put(self.arena, inst, aidx);
                                }
                                if (typeCanContainPtrOrSlice(res_ty, self.zcu)) {
                                    try self.setEscape(inst, state.allocs[aidx].escape_provs);
                                    if (state.allocs[aidx].arg_target) {
                                        try self.inst_arg_ptr.put(self.arena, inst, true);
                                    }
                                    if (state.allocs[aidx].global_target) |gn| {
                                        try self.inst_global_ptr.put(self.arena, inst, gn);
                                    }
                                    if (state.allocs[aidx].stored_place) |sp| {
                                        try self.inst_place.put(self.arena, inst, sp);
                                    }
                                }
                            }
                        } else if (pp.root == .param and self.isArgPtr(ptr) and isTypedPtrOrSlice(res_ty, self.zcu)) {
                            try self.inst_arg_ptr.put(self.arena, inst, true);
                        } else if (self.getGlobalNav(ptr)) |gnav| {
                            if (isTypedPtrOrSlice(res_ty, self.zcu)) {
                                try self.inst_global_ptr.put(self.arena, inst, gnav);
                            }
                        }
                    }

                    // Loading a slice from a struct field (e.g. `list.items`) creates a container-slice borrow
                    if (tag == .load and isTypedPtrOrSlice(res_ty, self.zcu) and res_ty.isSlice(self.zcu) and
                        ptr_place != null and ptr_place.?.field_len > 0)
                    {
                        var cont_place = ptr_place.?;
                        cont_place.is_container_slice = true;
                        try self.inst_place.put(self.arena, inst, cont_place);
                        if (self.cur_is_zest and self.isLiveInFuture(inst, cur_pos)) {
                            const is_mut = isMutablePtrOrSlice(res_ty, self.zcu);
                            self.pruneDeadBorrows(state, cur_pos);
                            try self.checkBorrowConflict(
                                state,
                                cont_place,
                                is_mut,
                                true,
                                ptr,
                                false,
                                false,
                                cur_pos,
                                report_errors,
                            );
                            try state.borrows.append(self.arena, .{
                                .def_inst = inst,
                                .parent_inst = ptr.toIndex(),
                                .place = cont_place,
                                .is_mut = is_mut,
                                .is_slice = true,
                                .scope_inst = self.currentScopeInst(),
                                .has_been_used = true,
                                .loc = self.currentLoc(),
                            });
                        }
                    } else if (ptr_place) |pp| {
                        try self.checkReadConflict(state, ptr, pp, cur_pos, report_errors);
                    }
                },
                .slice_elem_val, .ptr_elem_val => {
                    const base = data.bin_op.lhs;
                    const index = data.bin_op.rhs;
                    const res_ty = air.typeOfIndex(inst, ip);
                    if (self.getPlace(base)) |bp| {
                        if (bp.root == .local_alloc and bp.root.local_alloc < state.allocs.len and
                            typeCanContainPtrOrSlice(res_ty, self.zcu))
                        {
                            const aidx = bp.root.local_alloc;
                            try self.setEscape(inst, state.allocs[aidx].escape_provs);
                            if (state.allocs[aidx].arg_target) try self.inst_arg_ptr.put(self.arena, inst, true);
                            if (state.allocs[aidx].global_target) |gn| try self.inst_global_ptr.put(self.arena, inst, gn);
                        }
                        var elem_place = bp;
                        const idx_opt = getConstU64(self.zcu, index);
                        const base_start: ?u64 = if (bp.has_pending_offset)
                            bp.pending_elem_offset
                        else if (bp.slice_range) |sr|
                            sr.start
                        else if (tag == .ptr_elem_val)
                            0
                        else
                            null;
                        if (idx_opt) |iv| {
                            if (base_start) |bs| {
                                elem_place.slice_range = .{ .start = bs +| iv, .end = bs +| iv +| 1 };
                            } else {
                                elem_place.slice_range = .{ .start = null, .end = null };
                            }
                        } else {
                            elem_place.slice_range = .{ .start = base_start, .end = if (bp.slice_range) |sr| sr.end else null };
                        }
                        try self.checkReadConflict(state, base, elem_place, cur_pos, report_errors);
                    }
                },

                // Function calls (ArenaAllocator tracking + argument aliasing + active borrow checks)
                .call, .call_always_tail, .call_never_tail, .call_never_inline => {
                    const call = air.unwrapCall(inst);
                    const ret_ty = air.typeOfIndex(inst, ip);

                    // 1. ArenaAllocator provenance propagation
                    const unwrapped_ret = unwrapOptAndErr(ret_ty, self.zcu);
                    if (isMemAllocatorType(unwrapped_ret, self.zcu)) {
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
                        var mem_alloc_arg_count: usize = 0;
                        var arena_src: ?EscapeSource = null;
                        for (call.args) |arg| {
                            const arg_ty = unwrapOptAndErr(air.typeOf(arg, ip), self.zcu);
                            if (isMemAllocatorType(arg_ty, self.zcu)) {
                                mem_alloc_arg_count += 1;
                                for (self.getEscape(arg)) |es| {
                                    if (es.kind == .arena_allocator) {
                                        arena_src = .{ .alloc_idx = es.alloc_idx, .kind = .arena_alloc };
                                        break;
                                    }
                                }
                            }
                        }
                        if (arena_src != null and mem_alloc_arg_count == 1) {
                            const provs = try self.arena.alloc(EscapeSource, 1);
                            provs[0] = arena_src.?;
                            try self.setEscape(inst, provs);
                        }
                        if (isTypedPtrOrSlice(ret_ty, self.zcu)) {
                            // Give heap-allocated slices/ptrs their own PlaceRoot so @memcpy/sub-slicing works,
                            // and retire any stale borrows from earlier loop iterations of this call site.
                            try self.clearBorrowsForRoot(state, .{ .call_buf = inst });
                            try self.inst_place.put(self.arena, inst, .{
                                .root = .{ .call_buf = inst },
                            });
                        }
                    }

                    // 2. Check aliasing between arguments of the call AND against active live borrows
                    if (self.cur_is_zest) {
                        self.pruneDeadBorrows(state, cur_pos);
                        if (report_errors and !self.isMemAllocatorFreeOrDestroy(call.callee, call.args)) {
                            var arg_places: std.ArrayList(CallArgPlace) = .empty;
                            for (call.args) |arg| {
                                try self.collectCallArgPlaces(state, arg, air.typeOf(arg, ip), &arg_places, 0);
                            }

                            for (arg_places.items, 0..) |ai, i| {
                                for (arg_places.items[i + 1 ..]) |aj| {
                                    if (!ai.is_mut and !aj.is_mut) continue;
                                    if (!placesOverlap(ai.place, aj.place)) continue;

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

                                // Check against existing live borrows (e.g. `list.append` while `list.items` is live)
                                try self.checkBorrowConflict(
                                    state,
                                    ai.place,
                                    ai.is_mut,
                                    ai.is_slice,
                                    ai.ref,
                                    false,
                                    true,
                                    cur_pos,
                                    report_errors,
                                );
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
                    if (self.getPlace(ptr)) |p| {
                        if (p.root == .local_alloc and p.root.local_alloc < state.allocs.len) {
                            try self.checkEscapeOnReturn(ret_ty, state.allocs[p.root.local_alloc].escape_provs, report_errors);
                        }
                    }
                    return .terminated;
                },

                // Control flow
                .block => {
                    const blk = air.unwrapBlock(inst);
                    try self.block_joins.put(self.arena, inst, null);
                    try self.block_res_escape.put(self.arena, inst, &.{});
                    try self.block_res_place.put(self.arena, inst, null);
                    try self.block_res_arg_ptr.put(self.arena, inst, false);
                    try self.block_res_global_ptr.put(self.arena, inst, null);

                    try self.scope_stack.append(self.arena, .{
                        .kind = .block,
                        .inst = inst,
                        .start_pos = cur_pos,
                        .end_pos = self.inst_end[idx],
                        .container_end_pos = self.inst_end[idx],
                        .never_resumes_parent = false,
                    });
                    _ = try self.analyzeBody(blk.body, state, report_errors);
                    _ = self.scope_stack.pop();

                    popScopeBorrows(state, inst);

                    const res_esc = self.block_res_escape.fetchRemove(inst).?.value;
                    const res_place = self.block_res_place.fetchRemove(inst).?.value;
                    const res_arg = self.block_res_arg_ptr.fetchRemove(inst).?.value;
                    const res_global = self.block_res_global_ptr.fetchRemove(inst).?.value;
                    const join_opt = self.block_joins.fetchRemove(inst).?.value;
                    if (join_opt) |join_state| {
                        state.* = join_state;
                        popScopeBorrows(state, inst);
                        try self.setEscape(inst, res_esc);
                        if (res_place) |rp| try self.inst_place.put(self.arena, inst, rp);
                        if (res_arg) try self.inst_arg_ptr.put(self.arena, inst, true);
                        if (res_global) |rg| try self.inst_global_ptr.put(self.arena, inst, rg);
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
                    try self.block_res_escape.put(self.arena, inst, &.{});
                    try self.block_res_place.put(self.arena, inst, null);
                    try self.block_res_arg_ptr.put(self.arena, inst, false);
                    try self.block_res_global_ptr.put(self.arena, inst, null);

                    try self.scope_stack.append(self.arena, .{
                        .kind = .block,
                        .inst = inst,
                        .start_pos = cur_pos,
                        .end_pos = self.inst_end[idx],
                        .container_end_pos = self.inst_end[idx],
                        .never_resumes_parent = false,
                    });
                    const exit = try self.analyzeBody(dbg_blk.body, state, report_errors);
                    _ = self.scope_stack.pop();

                    const res_esc = self.block_res_escape.fetchRemove(inst).?.value;
                    const res_place = self.block_res_place.fetchRemove(inst).?.value;
                    const res_arg = self.block_res_arg_ptr.fetchRemove(inst).?.value;
                    const res_global = self.block_res_global_ptr.fetchRemove(inst).?.value;
                    const join_opt = self.block_joins.fetchRemove(inst).?.value;
                    if (join_opt) |join_state| {
                        state.* = join_state;
                        popScopeBorrows(state, inst);
                        try self.setEscape(inst, res_esc);
                        if (res_place) |rp| try self.inst_place.put(self.arena, inst, rp);
                        if (res_arg) try self.inst_arg_ptr.put(self.arena, inst, true);
                        if (res_global) |rg| try self.inst_global_ptr.put(self.arena, inst, rg);
                    } else if (exit == .terminated) {
                        return .terminated;
                    }
                },
                .@"try", .try_cold => {
                    const tr = air.unwrapTry(inst);
                    try self.setEscape(inst, self.getEscape(tr.error_union));
                    if (self.getPlace(tr.error_union)) |p| try self.inst_place.put(self.arena, inst, p);
                    if (self.isArgPtr(tr.error_union)) try self.inst_arg_ptr.put(self.arena, inst, true);
                    if (tr.error_union.toIndex()) |eu_inst| try self.inst_borrow_parent.put(self.arena, inst, eu_inst);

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
                    try self.setEscape(inst, self.getEscape(tp.error_union_ptr));
                    if (self.getPlace(tp.error_union_ptr)) |p| try self.inst_place.put(self.arena, inst, p);
                    if (self.isArgPtr(tp.error_union_ptr)) try self.inst_arg_ptr.put(self.arena, inst, true);
                    if (tp.error_union_ptr.toIndex()) |eu_inst| try self.inst_borrow_parent.put(self.arena, inst, eu_inst);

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
                    const max_iters: usize = 8;
                    var iter: usize = 0;
                    while (iter < max_iters) : (iter += 1) {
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
                            if (!(try self.joinStateInto(&header_state, &repeat_state))) break;
                        } else break;
                    }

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
